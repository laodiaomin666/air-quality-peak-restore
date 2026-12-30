# -*- coding: utf-8 -*-
"""最终实验（三站）：BiLSTM(对称Huber) vs HGB vs HGB+APAL

流程（每个站点独立走一遍）：
  1. 验证集选参：树超参(Stage A) → APAL 损失超参(Stage B)
  2. 用选定参数在测试集上评估三种方法（测试集只跑一次）
  3. 同一批缺口上做配对 bootstrap 区间（按块起始日期聚类）

运行： python run_final3.py
输出： 输出/02_主实验/<站点>/... 与 汇总*、表_主结果.md、图_三站对比.png
"""
import argparse
import sys
import traceback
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
from fair_lstm import FairBiLSTM, FeatureBuilder      # noqa: E402
from step3_models import TreeModel                    # noqa: E402

RULE = "1se"
OUT = C.OUT_MAIN
mkdir_done = False

# 保守优先顺序（1-SE 规则下在这两个列表里取"排在前面且合格"的配置）
TREE_PREF = [(31, 0.06), (15, 0.06), (63, 0.06), (31, 0.12), (15, 0.12), (63, 0.12)]
LOSS_PREF = [(C.QUANTILE, 0.90, 2.0), (0.75, 0.90, 2.0), (C.QUANTILE, 0.80, 2.0),
             (C.QUANTILE, 0.90, 3.0), (0.75, 0.80, 2.0), (0.80, 0.80, 2.0),
             (0.80, 0.90, 2.0), (C.QUANTILE, 0.80, 3.0), (0.75, 0.90, 3.0),
             (0.75, 0.80, 3.0), (0.80, 0.80, 3.0), (0.80, 0.90, 3.0)]


def pick(cands, pref_order, rule, keyfn):
    """cands: [(score, se, cfg)]；rule=best 取最低分，rule=1se 取 1SE 内最靠前的保守配置。"""
    cands = sorted(cands, key=lambda x: x[0])
    best_score, best_se, _ = cands[0]
    if rule == "best":
        return cands[0][2], cands[0][0], cands[0][1]
    thr = best_score + best_se
    ok = [c for c in cands if c[0] <= thr]
    for want in pref_order:
        for sc, se, cfg in ok:
            if keyfn(cfg) == want:
                return cfg, sc, se
    return cands[0][2], cands[0][0], cands[0][1]

SRC = C.STATION_CSV_DIR
STATIONS = {"Aotizhongxin": "奥体中心", "Wanliu": "万柳", "Huairou": "怀柔"}
METHODS = ["BiLSTM", "HGB", "HGB+APAL"]


def csv_of(station: str) -> Path:
    p = SRC / f"PRSA_Data_{station}_20130301-20170228.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def peak_weights(y_slice, rel, lam_p, tau):
    ymax = y_slice.rolling(window=2 * C.PEAK_WINDOW + 1, center=True,
                           min_periods=1).max()
    yv = y_slice.to_numpy(dtype=float)
    keep = yv[rel] >= tau * ymax.to_numpy()[rel]
    return np.where(keep, lam_p, 1.0)


def make_blocks(lo, hi, yv, thr, n_blocks, seeds, gaps, index):
    obs = np.isfinite(yv[lo:hi + 1])
    truth = yv[lo:hi + 1]
    out = []
    for mech in ("peak", "random"):
        for L in gaps:
            for seed in seeds:
                bl = (s2.sample_peak_blocks(truth, obs, thr, L, n_blocks, seed)
                      if mech == "peak" else
                      s2.sample_random_blocks(obs, L, n_blocks, seed))
                for bid, (s, ln) in enumerate(bl):
                    out.append((mech, L, seed, bid, lo + s, ln,
                                str(index[lo + s])))
    return out


def eval_blocks(model, kind, fb, yv, thr, blocks):
    rows = []
    for mech, L, seed, bid, s, ln, start in blocks:
        g = np.arange(s, s + ln)
        if kind == "lstm":
            pred = model.predict_gap(fb, g)
        else:
            pred = model.predict(fb.build_tree(g)[g])
        m = metrics.block_metrics(yv[g], pred, thr)
        rows.append(dict(mechanism=mech, gap=L, seed=seed, block=bid,
                         start=start, **m))
    return pd.DataFrame(rows)


def score(df):
    """选参判据：两种机制 × 四档长度的峰值幅度误差平均；块少的档按块数加权。"""
    g = df.groupby(["mechanism", "gap"])["peak_max_abs"].agg(["mean", "size"])
    s = float(np.average(g["mean"], weights=g["size"]))
    se = float(df["peak_max_abs"].std(ddof=1) / np.sqrt(max(len(df), 1)))
    return s, se


def paired_ci(raw, a, b, metric="peak_max_abs", n_boot=2000, seed=0):
    """配对 bootstrap（按块起始日期聚类）：返回 差值均值 与 95% 区间。"""
    keys = ["mechanism", "gap", "seed", "block"]
    da = raw[raw.method == a][keys + [metric, "start"]].rename(columns={metric: "a"})
    db = raw[raw.method == b][keys + [metric]].rename(columns={metric: "b"})
    m = da.merge(db, on=keys, how="inner")
    if not len(m):
        return np.nan, np.nan, np.nan
    m["diff"] = m.a - m.b
    m["cluster"] = pd.to_datetime(m["start"]).dt.date.astype(str)
    groups = {c: g["diff"].to_numpy() for c, g in m.groupby("cluster")}
    cl = list(groups)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(len(cl), size=len(cl), replace=True)
        vals = np.concatenate([groups[cl[i]] for i in pick])
        means.append(vals.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(m["diff"].mean()), float(lo), float(hi)


def run_station(station: str, name_cn: str, log: list, epochs: int = 60):
    print(f"\n{'='*70}\n站点 {name_cn} ({station})\n{'='*70}")
    df = s1.load_station(csv_of(station))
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
    print(f"  有效小时: 训练 {len(tr_rows)} / 验证 {len(va_rows)} / 测试 {len(te_rows)}；"
          f"高值阈值 {thr:.1f}")

    Xtr, ytr, rows_cat, tr_lo = build_masked_tree_training(fb, yv, tr_rows)
    y_slice = pd.Series(yv[tr_lo:tr_rows.max() + 1])
    rel = rows_cat - tr_lo

    # ---------- 验证缺口 ----------
    va_blocks = make_blocks(va_rows.min(), va_rows.max(), yv, thr, 15,
                            [11, 22], C.GAPS, idx)
    if not va_blocks:
        raise RuntimeError("验证期无可用缺口")
    print(f"  验证缺口 {len(va_blocks)} 个")

    # ---------- Stage A：树超参 ----------
    grid_A = [(leaf, lr) for leaf in (15, 31, 63) for lr in (0.06, 0.12)]
    best = {}
    for method in ("HGB", "HGB+APAL"):
        cands = []
        for leaf, lr in grid_A:
            tm = TreeModel(f"{method}", "squared_error" if method == "HGB" else "quantile")
            if method != "HGB":
                tm.model.set_params(quantile=C.QUANTILE)
            tm.model.set_params(max_leaf_nodes=leaf, learning_rate=lr)
            w = (peak_weights(y_slice, rel, 2.0, 0.90) if method != "HGB" else None)
            tm.fit(Xtr, ytr, sample_weight=w)
            s, se = score(eval_blocks(tm, "tree", fb, yv, thr, va_blocks))
            log.append(dict(station=name_cn, stage="A", method=method, leaf=leaf,
                            lr=lr, q=None, tau=None, lam_p=None, val_score=s,
                            val_se=se))
            cands.append((s, se, dict(leaf=leaf, lr=lr)))
        cfg, s, se = pick(cands, TREE_PREF, RULE, lambda c: (c["leaf"], c["lr"]))
        best[method] = (s, cfg)
        print(f"  [A] {method}: {cfg}  验证峰值误差={s:.3f}±{se:.3f}（{RULE}）")

    # ---------- Stage B：APAL 损失超参 ----------
    hp = best["HGB+APAL"][1]
    cands = []
    for q in (C.QUANTILE, 0.75, 0.80):
        for tau in (0.80, 0.90):
            for lam_p in (2.0, 3.0):
                tm = TreeModel("APAL", "quantile")
                tm.model.set_params(quantile=q, max_leaf_nodes=hp["leaf"],
                                    learning_rate=hp["lr"])
                w = peak_weights(y_slice, rel, lam_p, tau)
                tm.fit(Xtr, ytr, sample_weight=w)
                s, se = score(eval_blocks(tm, "tree", fb, yv, thr, va_blocks))
                log.append(dict(station=name_cn, stage="B", method="HGB+APAL",
                                leaf=hp["leaf"], lr=hp["lr"], q=q, tau=tau,
                                lam_p=lam_p, val_score=s, val_se=se))
                cands.append((s, se, dict(q=q, tau=tau, lam_p=lam_p)))
    loss_hp, lb_score, lb_se = pick(cands, LOSS_PREF, RULE, lambda c: (c["q"], c["tau"], c["lam_p"]))
    bl = (lb_score, loss_hp)
    print(f"  [B] 损失超参 {loss_hp}  验证峰值误差={lb_score:.3f}±{lb_se:.3f}（{RULE}）")

    # ---------- 训练最终三个模型 ----------
    models = {}
    for method in ("HGB", "HGB+APAL"):
        p = best[method][1]
        tm = TreeModel(method, "squared_error" if method == "HGB" else "quantile")
        if method != "HGB":
            tm.model.set_params(quantile=loss_hp["q"])
        tm.model.set_params(max_leaf_nodes=p["leaf"], learning_rate=p["lr"])
        w = (peak_weights(y_slice, rel, loss_hp["lam_p"], loss_hp["tau"])
             if method != "HGB" else None)
        tm.fit(Xtr, ytr, sample_weight=w)
        models[method] = tm
        print(f"  [fit] {method}: {tm.fit_seconds:.1f}s")

    lstm = FairBiLSTM(fb.N_CH, alpha=1.0, w_high=5.0, thresh=thr, seed=0,
                      epochs=epochs, patience=10)
    lstm.fit(fb, tr_rows, va_rows)
    models["BiLSTM"] = lstm
    print(f"  [fit] BiLSTM(对称Huber): val_MAE={lstm.best_val_mae:.2f} "
          f"@epoch {lstm.best_epoch}（{len(lstm.history)} 轮, {lstm.fit_seconds:.1f}s）")

    # ---------- 测试集 ----------
    te_blocks = make_blocks(te_rows.min(), te_rows.max(), yv, thr, C.N_BLOCKS,
                            C.SEEDS, C.GAPS, idx)
    cnt = pd.Series([b[1] for b in te_blocks]).value_counts().sort_index()
    print(f"  测试缺口 {len(te_blocks)} 个；各长度块数 {dict(cnt)}")

    parts = []
    for method in METHODS:
        d = eval_blocks(models[method], "lstm" if method == "BiLSTM" else "tree",
                        fb, yv, thr, te_blocks)
        d["method"] = method
        parts.append(d)
    raw = pd.concat(parts, ignore_index=True)

    d = OUT / name_cn
    d.mkdir(parents=True, exist_ok=True)
    raw.to_csv(d / "逐缺口.csv", index=False, encoding="utf-8-sig")
    summ = raw.groupby(["mechanism", "gap", "method"])[
        ["mae", "rmse", "bias", "peak_max_abs", "peak_max_signed",
         "peak_at_truth_abs", "peak_time_err", "high_hours_err"]].mean().reset_index()
    summ.to_csv(d / "汇总.csv", index=False, encoding="utf-8-sig")

    # 配对区间
    rows = []
    for mech in ("peak", "random"):
        for L in C.GAPS:
            sub = raw[(raw.mechanism == mech) & (raw.gap == L)]
            if sub.empty:
                continue
            m1 = sub.pivot_table(index=["seed", "block"], columns="method",
                                 values="peak_max_abs")
            if not {"HGB+APAL", "HGB"}.issubset(m1.columns):
                continue
            diff_h, lo_h, hi_h = paired_ci(sub.assign(n=1), "HGB+APAL", "HGB")
            diff_b, lo_b, hi_b = paired_ci(sub.assign(n=1), "HGB+APAL", "BiLSTM")
            rows.append(dict(mechanism=mech, gap=L,
                             apal_minus_hgb=diff_h, hgb_lo=lo_h, hgb_hi=hi_h,
                             apal_minus_bilstm=diff_b, lstm_lo=lo_b, lstm_hi=hi_b,
                             n_blocks=len(sub) // 3))
    ci = pd.DataFrame(rows)
    ci.to_csv(d / "配对区间.csv", index=False, encoding="utf-8-sig")
    print(ci.round(2).to_string(index=False))
    return dict(station=station, name_cn=name_cn, thr=thr, n_tr=len(tr_rows),
                n_va=len(va_rows), n_te=len(te_rows), n_blocks=len(te_blocks),
                blocks=cnt.to_dict(), hp=best, loss_hp=loss_hp,
                val_score=bl[0], summ=summ, ci=ci,
                lstm_val=lstm.best_val_mae, lstm_epoch=lstm.best_epoch)


def main():
    global OUT, RULE
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["best", "1se"], default="1se",
                    help="验证集选参规则：best=取最低分；1se=1-SE 内取最保守配置")
    ap.add_argument("--stations", type=str, default=None,
                    help="只跑指定站点，逗号分隔，如 Aotizhongxin；默认三站全跑")
    ap.add_argument("--quick", action="store_true",
                    help="冒烟测试：只跑 6 h 缺口、5 块、3 轮（数字不可用于报告）")
    args = ap.parse_args()
    RULE = args.rule
    OUT = C.OUT_MAIN
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stations:
        want = [s.strip() for s in args.stations.split(",") if s.strip()]
        STATIONS_LOCAL = {k: v for k, v in STATIONS.items() if k in want}
    else:
        STATIONS_LOCAL = STATIONS
    if args.quick:
        C.GAPS, C.N_BLOCKS, C.SEEDS, EPOCHS = [6], 5, [0], 3
    else:
        EPOCHS = 60
    print(f"选参规则 = {RULE}；站点 = {list(STATIONS_LOCAL)}；输出目录 = {OUT}")

    log, results, errors = [], [], []
    for station, cn in STATIONS_LOCAL.items():
        try:
            results.append(run_station(station, cn, log, epochs=EPOCHS))
        except Exception as exc:
            errors.append((cn, repr(exc)))
            print(f"!! {cn} 失败：{exc}")
            traceback.print_exc()
    pd.DataFrame(log).to_csv(OUT / "选参日志.csv", index=False, encoding="utf-8-sig")
    if errors:
        pd.DataFrame(errors, columns=["station", "error"]).to_csv(
            OUT / "失败记录.csv", index=False, encoding="utf-8-sig")

    if not results:
        print("全部站点失败")
        return 1

    allsum = pd.concat([r["summ"].assign(station=r["name_cn"]) for r in results],
                       ignore_index=True)
    allsum.to_csv(OUT / "汇总_三站.csv", index=False, encoding="utf-8-sig")
    allci = pd.concat([r["ci"].assign(station=r["name_cn"]) for r in results
                       if len(r["ci"])], ignore_index=True)
    allci.to_csv(OUT / "配对区间_三站.csv", index=False, encoding="utf-8-sig")

    # ---------- 报表 ----------
    lines = ["# 最终实验结果（三站）", "",
             "三种方法：BiLSTM（对称 Huber，22 通道，掩码训练）/ HGB（平方损失）/"
             "HGB+APAL（加权绝对损失）。",
             "树超参与 APAL 损失超参**在验证集上选定**，测试集只评估一次。",
             "配对区间＝同一批缺口上逐块求差，按块起始日期聚类做 2000 次 bootstrap，95% 区间。", ""]
    for r in results:
        lines.append(f"\n## {r['name_cn']}（{r['station']}）\n")
        lines.append(f"- 有效小时：训练 {r['n_tr']}，验证 {r['n_va']}，测试 {r['n_te']}；"
                     f"高值阈值 {r['thr']:.1f} μg/m³；测试缺口 {r['n_blocks']} 个"
                     f"（各长度 {r['blocks']}）")
        lines.append(f"- 选定树超参：HGB {r['hp']['HGB'][1]}；"
                     f"HGB+APAL {r['hp']['HGB+APAL'][1]}")
        lines.append(f"- 选定损失超参：q={r['loss_hp']['q']:.3f}, "
                     f"τ={r['loss_hp']['tau']:.2f}, λp={r['loss_hp']['lam_p']:.0f}"
                     f"（验证峰值误差 {r['val_score']:.3f}）")
        lines.append(f"- BiLSTM 验证 MAE={r['lstm_val']:.2f} @epoch {r['lstm_epoch']}\n")
        for mech, nm in (("peak", "峰值居中缺口"), ("random", "随机连续缺口")):
            sub = r["summ"][r["summ"].mechanism == mech]
            p = sub.pivot_table(index="gap", columns="method",
                                values="peak_max_abs")[METHODS]
            c = r["ci"][r["ci"].mechanism == mech]
            lines.append(f"\n### {nm}｜峰值幅度误差（μg/m³）\n")
            lines.append("| 缺口 | BiLSTM | HGB | HGB+APAL | APAL−HGB（95%区间） | APAL−BiLSTM（95%区间） |")
            lines.append("|---:|---:|---:|---:|---|---|")
            for gap, row in p.iterrows():
                cc = c[c.gap == gap]
                if len(cc):
                    cc = cc.iloc[0]
                    d1 = f"{cc.apal_minus_hgb:+.2f} [{cc.hgb_lo:+.2f}, {cc.hgb_hi:+.2f}]"
                    d2 = f"{cc.apal_minus_bilstm:+.2f} [{cc.lstm_lo:+.2f}, {cc.lstm_hi:+.2f}]"
                else:
                    d1 = d2 = "—"
                lines.append(f"| {int(gap)} | " + " | ".join(f"{row[m]:.2f}" for m in METHODS)
                             + f" | {d1} | {d2} |")
            ma = sub.pivot_table(index="gap", columns="method", values="mae")[METHODS]
            lines.append(f"\n同组逐小时 MAE：")
            lines.append("\n| 缺口 | BiLSTM | HGB | HGB+APAL |")
            lines.append("|---:|---:|---:|---:|")
            for gap, row in ma.iterrows():
                lines.append(f"| {int(gap)} | " + " | ".join(f"{row[m]:.2f}" for m in METHODS) + " |")
    (OUT / "表_主结果.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    color = {"BiLSTM": "#4299e1", "HGB": "#dd6b20", "HGB+APAL": "#2f855a"}
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.6 * n, 7.2), sharey="row")
    for j, r in enumerate(results):
        for i, mech in enumerate(("peak", "random")):
            ax = axes[i][j] if n > 1 else axes[i]
            sub = r["summ"][r["summ"].mechanism == mech]
            p = sub.pivot_table(index="gap", columns="method", values="peak_max_abs")[METHODS]
            for m in METHODS:
                ax.plot(p.index, p[m], marker="o", lw=2, ms=5, color=color[m], label=m)
            ax.set_title(f"{r['name_cn']}｜{'峰值缺口' if mech=='peak' else '随机缺口'}", fontsize=10)
            ax.set_xlabel("缺口长度（小时）")
            ax.set_xticks(list(p.index))
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel("峰值幅度误差（μg/m³）")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.suptitle("三站对比：峰值幅度误差（APAL 参数在验证集选定）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "图_三站对比.png", dpi=150)
    plt.close(fig)

    print("\n== 已完成 ==")
    for r in results:
        print(f"  {r['name_cn']}: 块数 {r['n_blocks']}, 损失超参 {r['loss_hp']}")
    print(f"失败：{errors if errors else '无'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
