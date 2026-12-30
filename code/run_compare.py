# -*- coding: utf-8 -*-
"""公平对比实验：强化版 BiLSTM vs 同信息量的树 vs 主实验原配置。

三层对照：
  A. 同信息量（22 通道：16 辅助 + PM2.5 观测 + 标记 + 左右距离 + 左右边界）
     BiLSTM-公平(α=1.5/2.5) / HGB-22 / APAL-22      ← 这一层才是"公平"
  B. 主实验原配置（16 通道、仅当前时刻辅助变量）
     BiLSTM-原始 / HGB / APAL-Tree
  A 与 B 的差 = "多给目标历史"带来的收益。

运行：
  python run_compare.py            # 全量
  python run_compare.py --quick    # 冒烟
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C                     # noqa: E402
import metrics                         # noqa: E402
import step1_data_check as s1          # noqa: E402
import step2_masks as s2               # noqa: E402
from fair_lstm import FairBiLSTM, FeatureBuilder, sample_train_mask   # noqa: E402
from step3_models import TreeModel, peak_sample_weights                # noqa: E402

OUT = C.OUT_FAIR
OUT.mkdir(parents=True, exist_ok=True)
# B 层（16 通道原配置）的逐缺口结果，来自上一轮主实验；本目录自带这份产物。
MAIN_RAW = HERE / "数据" / "results_raw_16ch.csv"

LABEL = {"BiLSTM-原始": "BiLSTM 原始(16ch)",
         "BiLSTM-公平A15": "BiLSTM 公平 α=1.5(22ch)",
         "BiLSTM-公平A25": "BiLSTM 公平 α=2.5(22ch)",
         "HGB": "HGB 原配置(16ch)",
         "APAL-Tree": "APAL 树 原配置(16ch)",
         "HGB-22": "HGB 同信息量(22ch)",
         "APAL-22": "APAL 树 同信息量(22ch)"}
GROUP_SAME = ["BiLSTM-公平A15", "BiLSTM-公平A25", "HGB-22", "APAL-22"]
GROUP_ORIG = ["BiLSTM-原始", "HGB", "APAL-Tree"]
COLOR = {"BiLSTM-原始": "#cbd5e0", "BiLSTM-公平A15": "#4299e1",
         "BiLSTM-公平A25": "#2b6cb0", "HGB": "#f6ad55", "APAL-Tree": "#68d391",
         "HGB-22": "#dd6b20", "APAL-22": "#2f855a"}


def build_masked_tree_training(fb, yv, tr_rows, n_copies=5, coverage=0.2, seed=123):
    """给树模型造"带缺口"的训练集：5 份不同掩码拼起来，与 BiLSTM 的掩码训练同形态。"""
    tr_lo, tr_hi = tr_rows.min(), tr_rows.max()
    obs_tr = np.isfinite(yv[tr_lo:tr_hi + 1])
    rng = np.random.default_rng(seed)
    Xs, ys, rows_all = [], [], []
    for _ in range(n_copies):
        rel = sample_train_mask(obs_tr, list(C.GAPS), coverage, rng)
        rows = tr_lo + rel
        Xt = fb.build_tree(rows)
        Xs.append(Xt[rows])
        ys.append(yv[rows])
        rows_all.append(rows)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(rows_all), tr_lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gaps", type=str, default=None)
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    gaps = [int(x) for x in args.gaps.split(",")] if args.gaps else list(C.GAPS)
    n_blocks = args.blocks or C.N_BLOCKS
    if args.quick:
        gaps, n_blocks, args.epochs = [6], 5, 3

    t_all = time.perf_counter()
    df = s1.load_station(C.DATA_CSV)
    fb = FeatureBuilder(df)
    idx = df.index
    m_tr = (idx >= pd.Timestamp(C.TRAIN[0])) & (idx <= pd.Timestamp(C.TRAIN[1]))
    m_va = (idx >= pd.Timestamp(C.VAL[0])) & (idx <= pd.Timestamp(C.VAL[1]))
    m_te = (idx >= pd.Timestamp(C.TEST[0])) & (idx <= pd.Timestamp(C.TEST[1]))
    yv = fb.y
    tr_rows = np.flatnonzero(m_tr & np.isfinite(yv))
    va_rows = np.flatnonzero(m_va & np.isfinite(yv))
    te_rows = np.flatnonzero(m_te)
    thr = float(np.nanquantile(yv[tr_rows], C.PEAK_QUANTILE))
    fb.fit(tr_rows)
    print(f"特征通道 {fb.N_CH}（16 辅助 + 6 目标历史/边界），高值阈值 {thr:.1f} ug/m3")
    print(f"训练 {len(tr_rows)} h / 验证 {len(va_rows)} h")

    # ---------------- A 层：BiLSTM 公平版（两个 α） ----------------
    models = {}
    for name, alpha in (("BiLSTM-公平A15", 1.5), ("BiLSTM-公平A25", 2.5)):
        m = FairBiLSTM(fb.N_CH, alpha=alpha, w_high=5.0, thresh=thr,
                       seed=0, epochs=args.epochs, patience=10)
        m.fit(fb, tr_rows, va_rows, log_every=args.log_every)
        print(f"[fit] {name}: best val_MAE={m.best_val_mae:.3f} @epoch {m.best_epoch} "
              f"（{len(m.history)} 轮, {m.fit_seconds:.1f}s, {m.n_params} 参数）", flush=True)
        pd.DataFrame(m.history).to_csv(OUT / f"{name}_训练曲线.csv",
                                       index=False, encoding="utf-8-sig")
        models[name] = m

    # ---------------- A 层：同信息量的树 ----------------
    print("[fit] HGB-22 / APAL-22（同 22 通道，含边界；原生吃 NaN）...", flush=True)
    Xtr, ytr, rows_cat, tr_lo = build_masked_tree_training(fb, yv, tr_rows)
    y_slice = pd.Series(yv[tr_lo:tr_rows.max() + 1])
    w_slice = peak_sample_weights(y_slice)
    w_tr = w_slice[rows_cat - tr_lo]
    print(f"      掩码训练集 {Xtr.shape[0]} 样本 × {Xtr.shape[1]} 特征，"
          f"其中峰值加权占 {float((w_tr > 1).mean()) * 100:.1f}%")
    hgb22 = TreeModel("HGB-22", "squared_error").fit(Xtr, ytr)
    apal22 = TreeModel("APAL-22", "quantile", quantile=C.QUANTILE).fit(
        Xtr, ytr, sample_weight=w_tr)
    print(f"      HGB-22 {hgb22.fit_seconds:.1f}s, APAL-22 {apal22.fit_seconds:.1f}s")
    models["HGB-22"] = hgb22
    models["APAL-22"] = apal22

    # ---------------- 同一批测试缺口 ----------------
    te_lo, te_hi = te_rows.min(), te_rows.max()
    obs = np.isfinite(yv[te_lo:te_hi + 1])
    truth_seg = yv[te_lo:te_hi + 1]
    rows_out = []
    for mech in ("peak", "random"):
        for L in gaps:
            for seed in C.SEEDS:
                blocks = (s2.sample_peak_blocks(truth_seg, obs, thr, L, n_blocks, seed)
                          if mech == "peak" else
                          s2.sample_random_blocks(obs, L, n_blocks, seed))
                for bid, (s, ln) in enumerate(blocks):
                    g = np.arange(te_lo + s, te_lo + s + ln)
                    for name, m in models.items():
                        if isinstance(m, FairBiLSTM):
                            pred = m.predict_gap(fb, g)
                        else:
                            pred = m.predict(fb.build_tree(g)[g])
                        met = metrics.block_metrics(yv[g], pred, thr)
                        rows_out.append(dict(mechanism=mech, gap=L, seed=seed, block=bid,
                                             method=name, n_rows=ln, **met))
            print(f"[done] {mech} {L}h", flush=True)

    new = pd.DataFrame(rows_out)
    new.to_csv(OUT / "fair_raw.csv", index=False, encoding="utf-8-sig")

    main = pd.read_csv(MAIN_RAW)
    main = main[main.method.isin(["BiLSTM", "HGB-L2", "APAL-Tree"])].copy()
    main["method"] = main["method"].map({"BiLSTM": "BiLSTM-原始", "HGB-L2": "HGB",
                                        "APAL-Tree": "APAL-Tree"})
    merged = pd.concat([main.drop(columns=["predict_seconds"], errors="ignore"),
                        new], ignore_index=True)
    merged.to_csv(OUT / "raw_merged.csv", index=False, encoding="utf-8-sig")

    # ---------------- 表 ----------------
    def pivot(value, mech, group):
        sub = merged[(merged.mechanism == mech) & (merged.method.isin(group))]
        p = sub.pivot_table(index="gap", columns="method", values=value, aggfunc="mean")
        sd = sub.pivot_table(index="gap", columns="method", values=value, aggfunc="std")
        cols = [m for m in group if m in p.columns]
        return p[cols], sd[cols]

    def md(p, sd, digits=2, unit=""):
        cols = list(p.columns)
        lines = ["| 缺口(h) | " + " | ".join(LABEL[c] for c in cols) + " |",
                 "|---:|" + "---:|" * len(cols)]
        for i, row in p.iterrows():
            cells = []
            for c in cols:
                v, s = row[c], sd.loc[i, c]
                cells.append(f"{v:.{digits}f} ± {s:.{digits}f}" if np.isfinite(s)
                             else f"{v:.{digits}f}")
            lines.append(f"| {int(i)} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + (f"\n\n单位：{unit}" if unit else "")

    parts = ["# 公平对比实验结果（同一批测试缺口，150 块/档）\n",
             "A 层（同信息量，22 通道）：BiLSTM 与树都能看到缺口两侧的 PM2.5 边界；",
             "B 层（主实验原配置，16 通道）：树只看当前时刻辅助变量、BiLSTM 无目标历史。\n"]
    for value, title, unit in (
        ("peak_max_abs", "峰值幅度误差（主指标）", "μg/m³，越小越好"),
        ("mae", "缺口内逐小时 MAE", "μg/m³"),
        ("peak_max_signed", "有符号峰值偏差（负=低估）", "μg/m³"),
        ("peak_time_err", "峰值时间误差", "小时"),
    ):
        parts.append(f"\n## {title}\n")
        for mech, nm in (("peak", "峰值居中缺口"), ("random", "随机连续缺口")):
            parts.append(f"\n### {nm}｜A 层：同信息量（22 通道）\n\n"
                         + md(*pivot(value, mech, GROUP_SAME), unit=unit))
            parts.append(f"\n### {nm}｜B 层：主实验原配置（16 通道）\n\n"
                         + md(*pivot(value, mech, GROUP_ORIG), unit=unit))
    text = "\n".join(parts)
    (OUT / "对比_主表.md").write_text(text, encoding="utf-8")
    merged.groupby(["mechanism", "gap", "method"])[
        ["mae", "rmse", "bias", "peak_max_abs", "peak_max_signed",
         "peak_at_truth_abs", "peak_time_err", "high_hours_err"]].mean(
    ).to_csv(OUT / "对比_汇总.csv", encoding="utf-8-sig")

    # ---------------- 控制台速览 ----------------
    print("\n== 峰值幅度误差总览（μg/m³）==")
    for mech in ("peak", "random"):
        p, _ = pivot("peak_max_abs", mech, GROUP_SAME + GROUP_ORIG)
        print(f"\n[{mech}]")
        print(p.round(2).to_string())

    # ---------------- 图 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for value, fname, ylabel, title in (
        ("peak_max_abs", "图1_峰值误差.png", "峰值幅度误差（μg/m³）",
         "同一批缺口下的峰值幅度误差：同信息量(22ch) vs 原配置(16ch)"),
        ("mae", "图2_逐小时MAE.png", "逐小时 MAE（μg/m³）",
         "同一批缺口下的逐小时 MAE：同信息量(22ch) vs 原配置(16ch)"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
        handles = {}
        for ax, mech, nm in zip(axes, ("peak", "random"),
                                ("峰值居中缺口（压力测试）", "随机连续缺口（主实验）")):
            p, _ = pivot(value, mech, GROUP_SAME + GROUP_ORIG)
            for m in p.columns:
                fair = m in GROUP_SAME
                h, = ax.plot(p.index, p[m], marker="o", ms=5,
                             lw=2.0 if fair else 1.2,
                             ls="-" if fair else "--",
                             color=COLOR[m], label=LABEL[m])
                handles[m] = h
            ax.set_title(nm, fontsize=10)
            ax.set_xlabel("缺口长度（小时）")
            ax.set_xticks(list(p.index))
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        fig.legend([handles[k] for k in GROUP_SAME + GROUP_ORIG],
                   [LABEL[k] for k in GROUP_SAME + GROUP_ORIG],
                   loc="lower center", ncol=4, fontsize=7.2, frameon=False)
        fig.suptitle(title + "（实线=A层同信息量22通道，虚线=B层原配置16通道）", fontsize=10)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(OUT / fname, dpi=150)
        plt.close(fig)
        print("图已保存:", OUT / fname)

    cost = [dict(model=k, type=type(v).__name__,
                 fit_seconds=getattr(v, "fit_seconds", np.nan),
                 best_val_mae=getattr(v, "best_val_mae", np.nan),
                 best_epoch=getattr(v, "best_epoch", np.nan),
                 n_params=getattr(v, "n_params", np.nan),
                 alpha=getattr(v, "alpha", np.nan)) for k, v in models.items()]
    pd.DataFrame(cost).to_csv(OUT / "训练成本.csv", index=False, encoding="utf-8-sig")
    print(f"\n总耗时 {time.perf_counter() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
