# -*- coding: utf-8 -*-
"""APAL 分解与扫参：把"非对称"和"峰值加权"两个旋钮拆开，并给出 λu / λp / τ 的敏感性。

在 A 层（22 通道、掩码训练）的同一批测试缺口上跑，与 `run_compare.py` 完全可比。

运行： python run_apal_decomp.py
输出： 输出/05_APAL分解/分解_扫参_逐缺口.csv、分解_扫参.csv、表_分解与扫参.md、图_Pareto.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C                                    # noqa: E402
import metrics                                        # noqa: E402
import step1_data_check as s1                         # noqa: E402
import step2_masks as s2                              # noqa: E402
from run_compare import build_masked_tree_training    # noqa: E402
from fair_lstm import FeatureBuilder                  # noqa: E402
from step3_models import TreeModel                    # noqa: E402

OUT = C.OUT_APAL
OUT.mkdir(parents=True, exist_ok=True)


def peak_weights(y_slice: pd.Series, rows_rel: np.ndarray, lam_p: float, tau: float):
    ymax = y_slice.rolling(window=2 * C.PEAK_WINDOW + 1, center=True, min_periods=1).max()
    yv = y_slice.to_numpy(dtype=float)
    keep = yv[rows_rel] >= tau * ymax.to_numpy()[rows_rel]
    return np.where(keep, lam_p, 1.0)


def main():
    df = s1.load_station(C.DATA_CSV)
    fb = FeatureBuilder(df)
    idx = df.index
    m_tr = (idx >= pd.Timestamp(C.TRAIN[0])) & (idx <= pd.Timestamp(C.TRAIN[1]))
    m_va = (idx >= pd.Timestamp(C.VAL[0])) & (idx <= pd.Timestamp(C.VAL[1]))
    m_te = (idx >= pd.Timestamp(C.TEST[0])) & (idx <= pd.Timestamp(C.TEST[1]))
    yv = fb.y
    tr_rows = np.flatnonzero(m_tr & np.isfinite(yv))
    te_rows = np.flatnonzero(m_te)
    thr = float(np.nanquantile(yv[tr_rows], C.PEAK_QUANTILE))
    fb.fit(tr_rows)

    Xtr, ytr, rows_cat, tr_lo = build_masked_tree_training(fb, yv, tr_rows)
    y_slice = pd.Series(yv[tr_lo:tr_rows.max() + 1])
    rel = rows_cat - tr_lo
    print(f"掩码训练集 {Xtr.shape[0]} × {Xtr.shape[1]}，阈值 {thr:.1f}")

    # (名称, loss, quantile, lam_p, tau, 说明)
    Q2 = C.QUANTILE
    cfg = [
        ("base_sq", "squared_error", None, None, None, "普通平方损失树（基线）"),
        ("base_abs", "absolute_error", None, None, None, "普通绝对损失树"),
        ("asym_q60", "quantile", 0.60, None, None, "只开非对称（λu=1.5, q=0.60）"),
        ("asym_q667", "quantile", Q2, None, None, "只开非对称（λu=2, q=0.667）"),
        ("asym_q75", "quantile", 0.75, None, None, "只开非对称（λu=3, q=0.75）"),
        ("peak_w2", "quantile", 0.50, 2.0, 0.9, "只开峰值加权（q=0.5, λp=2）"),
        ("peak_w3", "quantile", 0.50, 3.0, 0.9, "只开峰值加权（q=0.5, λp=3）"),
        ("apal_w2_t90", "quantile", Q2, 2.0, 0.9, "APAL 完整（λu=2, λp=2, τ=0.9）"),
        ("apal_w3_t90", "quantile", Q2, 3.0, 0.9, "λp=3"),
        ("apal_w5_t90", "quantile", Q2, 5.0, 0.9, "λp=5"),
        ("apal_w2_t80", "quantile", Q2, 2.0, 0.8, "τ=0.80"),
        ("apal_w2_t95", "quantile", Q2, 2.0, 0.95, "τ=0.95"),
    ]

    # ---- 同一批测试缺口 ----
    te_lo, te_hi = te_rows.min(), te_rows.max()
    obs = np.isfinite(yv[te_lo:te_hi + 1])
    truth_seg = yv[te_lo:te_hi + 1]
    blocks = []
    for mech in ("peak", "random"):
        for L in C.GAPS:
            for seed in C.SEEDS:
                bl = (s2.sample_peak_blocks(truth_seg, obs, thr, L, C.N_BLOCKS, seed)
                      if mech == "peak" else
                      s2.sample_random_blocks(obs, L, C.N_BLOCKS, seed))
                for bid, (s, ln) in enumerate(bl):
                    blocks.append((mech, L, seed, bid, te_lo + s, ln))
    print(f"测试缺口 {len(blocks)} 个")

    rows_out = []
    for name, loss, q, lam_p, tau, note in cfg:
        params = dict(loss=loss)
        if q is not None:
            params["quantile"] = q
        model = TreeModel(name, **params)
        w = None
        share = np.nan
        if lam_p is not None:
            w = peak_weights(y_slice, rel, lam_p, tau)
            share = float((w > 1).mean())
        model.fit(Xtr, ytr, sample_weight=w)
        # 一次性建好每个缺口对应的 22 通道（每块语义不同，必须逐块构建）
        for mech, L, seed, bid, s, ln in blocks:
            g = np.arange(s, s + ln)
            pred = model.predict(fb.build_tree(g)[g])
            m = metrics.block_metrics(yv[g], pred, thr)
            rows_out.append(dict(config=name, note=note, loss=loss, quantile=q,
                                 lam_p=lam_p, tau=tau, weighted_share=share,
                                 mechanism=mech, gap=L, seed=seed, block=bid, **m))
        print(f"[done] {name:14s} fit={model.fit_seconds:4.1f}s  加权占比={share:.3f}",
              flush=True)

    raw = pd.DataFrame(rows_out)
    raw.to_csv(OUT / "分解_扫参_逐缺口.csv", index=False, encoding="utf-8-sig")

    mean = raw.groupby(["config", "note", "mechanism", "gap"])[
        ["mae", "rmse", "peak_max_abs", "peak_max_signed", "peak_at_truth_abs",
         "peak_time_err"]].mean().reset_index()
    mean.to_csv(OUT / "分解_扫参.csv", index=False, encoding="utf-8-sig")

    # ---- 表 ----
    order = [c[0] for c in cfg]
    lines = ["# APAL 分解与扫参（A 层：22 通道、掩码训练、同一批测试缺口）\n"]
    for mech, nm in (("peak", "峰值居中缺口"), ("random", "随机连续缺口")):
        lines.append(f"\n## {nm}\n")
        sub = mean[mean.mechanism == mech]
        p = sub.pivot_table(index="gap", columns="config", values="peak_max_abs")[order]
        q = sub.pivot_table(index="gap", columns="config", values="mae")[order]
        lines.append("\n### 峰值幅度误差（μg/m³）\n")
        lines.append("| 缺口 | " + " | ".join(order) + " |")
        lines.append("|---:|" + "---:|" * len(order))
        for i, r in p.iterrows():
            lines.append(f"| {int(i)} | " + " | ".join(f"{r[c]:.2f}" for c in order) + " |")
        lines.append("\n### 逐小时 MAE（μg/m³）\n")
        lines.append("| 缺口 | " + " | ".join(order) + " |")
        lines.append("|---:|" + "---:|" * len(order))
        for i, r in q.iterrows():
            lines.append(f"| {int(i)} | " + " | ".join(f"{r[c]:.2f}" for c in order) + " |")
    lines.append("\n## 配置说明\n")
    for name, loss, q, lam_p, tau, note in cfg:
        lines.append(f"- `{name}`：{note}（loss={loss}"
                     + (f", q={q}" if q is not None else "")
                     + (f", λp={lam_p}, τ={tau}" if lam_p is not None else "") + "）")
    (OUT / "表_分解与扫参.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- Pareto 图：MAE vs 峰值误差 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mech, nm in zip(axes, ("peak", "random"),
                            ("峰值居中缺口", "随机连续缺口")):
        sub = mean[mean.mechanism == mech].groupby("config")[
            ["mae", "peak_max_abs"]].mean()
        for k in order:
            if k not in sub.index:
                continue
            x, y = sub.loc[k, "mae"], sub.loc[k, "peak_max_abs"]
            color = "#2f855a" if k.startswith("apal") else (
                "#4299e1" if k.startswith("asym") else (
                    "#dd6b20" if k.startswith("peak") else "#a0aec0"))
            ax.scatter(x, y, s=70, color=color, zorder=3)
            ax.annotate(k, (x, y), fontsize=7, xytext=(4, 3),
                        textcoords="offset points")
        ax.set_xlabel("逐小时 MAE（μg/m³）")
        ax.set_ylabel("峰值幅度误差（μg/m³）")
        ax.set_title(f"{nm}：误差权衡（越左下越好）", fontsize=10)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "图_Pareto.png", dpi=150)
    plt.close(fig)

    print("\n== 四档平均：峰值幅度误差 / MAE ==")
    for mech in ("peak", "random"):
        sub = mean[mean.mechanism == mech].groupby("config")[
            ["peak_max_abs", "mae"]].mean().loc[order]
        print(f"\n[{mech}]")
        print(sub.round(2).to_string())
    print(f"\n已保存到 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
