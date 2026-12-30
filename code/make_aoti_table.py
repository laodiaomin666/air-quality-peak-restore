# -*- coding: utf-8 -*-
"""奥体中心四方法对比：BiLSTM(对称Huber) / BiLSTM(非对称Huber) / HGB / HGB+APAL

数据来源（同一批测试缺口，可按 mechanism+gap+seed+block 精确配对）：
  A. 输出/02_主实验/奥体中心/逐缺口.csv   → BiLSTM(对称), HGB, HGB+APAL（run_final3.py 产出）
  B. 输出/03_公平对比/raw_merged.csv      → BiLSTM-公平A15（非对称 α=1.5，run_compare.py 产出）
块的起始时间按同一套抽样器重算，用于按日期聚类。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C                 # noqa: E402
import step1_data_check as s1      # noqa: E402
import step2_masks as s2           # noqa: E402

# 输入：run_final3 的三方法逐缺口 + run_compare 的非对称 BiLSTM（α=1.5）
CUR = C.OUT_MAIN / "奥体中心" / "逐缺口.csv"
ARC = C.OUT_FAIR / "raw_merged.csv"
OUT = C.OUT_FOUR
NAME = {"BiLSTM": "BiLSTM 对称Huber", "BiLSTM-公平A15": "BiLSTM 非对称Huber(α=1.5)",
        "HGB": "HGB", "HGB+APAL": "HGB+APAL"}
ORDER = ["BiLSTM", "BiLSTM-公平A15", "HGB", "HGB+APAL"]


def block_starts():
    df = s1.load_station(C.DATA_CSV)
    y = pd.to_numeric(df[C.TARGET], errors="coerce").to_numpy(float)
    idx = df.index
    tr = (idx >= pd.Timestamp(C.TRAIN[0])) & (idx <= pd.Timestamp(C.TRAIN[1]))
    te = (idx >= pd.Timestamp(C.TEST[0])) & (idx <= pd.Timestamp(C.TEST[1]))
    tr_rows = np.flatnonzero(tr & np.isfinite(y))
    te_rows = np.flatnonzero(te)
    thr = float(np.nanquantile(y[tr_rows], C.PEAK_QUANTILE))
    lo, hi = te_rows.min(), te_rows.max()
    obs = np.isfinite(y[lo:hi + 1])
    truth = y[lo:hi + 1]
    m = {}
    for mech in ("peak", "random"):
        for L in C.GAPS:
            for seed in C.SEEDS:
                bl = (s2.sample_peak_blocks(truth, obs, thr, L, C.N_BLOCKS, seed)
                      if mech == "peak" else
                      s2.sample_random_blocks(obs, L, C.N_BLOCKS, seed))
                for bid, (s, ln) in enumerate(bl):
                    m[(mech, L, seed, bid)] = str(idx[lo + s])
    return m


def paired_ci(raw, a, b, metric="peak_max_abs", n_boot=2000, seed=0):
    keys = ["mechanism", "gap", "seed", "block"]
    da = raw[raw.method == a][keys + [metric, "start"]].rename(columns={metric: "a"})
    db = raw[raw.method == b][keys + [metric]].rename(columns={metric: "b"})
    m = da.merge(db, on=keys, how="inner").dropna(subset=["a", "b", "start"])
    if not len(m):
        return np.nan, np.nan, np.nan
    m["diff"] = m.a - m.b
    m["cl"] = pd.to_datetime(m["start"]).dt.date.astype(str)
    g = {c: x["diff"].to_numpy() for c, x in m.groupby("cl")}
    key = list(g)
    rng = np.random.default_rng(seed)
    means = [np.concatenate([g[key[i]] for i in rng.choice(len(key), len(key), True)]).mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(m["diff"].mean()), float(lo), float(hi)


def main():
    cur = pd.read_csv(CUR)
    arc = pd.read_csv(ARC)
    arc = arc[arc.method == "BiLSTM-公平A15"].copy()
    smap = block_starts()
    for df in (cur, arc):
        df["start"] = [smap.get((r.mechanism, r.gap, r.seed, r.block))
                       for r in df.itertuples()]
    raw = pd.concat([cur, arc], ignore_index=True)
    raw = raw[raw.method.isin(ORDER)]
    raw.to_csv(OUT / "奥体中心_四方法_逐缺口.csv", index=False, encoding="utf-8-sig")

    metrics = [("peak_max_abs", "峰值幅度误差（主指标）", "μg/m³，越小越好"),
               ("mae", "缺口内逐小时 MAE", "μg/m³"),
               ("peak_max_signed", "有符号峰值偏差（负=低估）", "μg/m³"),
               ("peak_time_err", "峰值时间误差", "小时")]
    lines = ["# 奥体中心 · 四方法对比\n",
             "同一批测试缺口（5 种子 × 30 块 × 4 长度 × 2 机制 = 每档 150 块）。",
             "BiLSTM 两组只差损失：对称 Huber（α=1）vs 非对称 Huber（α=1.5）；",
             "输入完全相同（22 通道）、训练预算相同（60 轮上限、patience=10）。",
             "树模型超参由验证集选定（31 叶、lr 0.06）；APAL 用 q=2/3、τ=0.9、λp=2。\n"]
    for key, title, unit in metrics:
        lines.append(f"\n## {title}\n")
        for mech, nm in (("peak", "峰值居中缺口"), ("random", "随机连续缺口")):
            sub = raw[(raw.mechanism == mech)]
            p = sub.pivot_table(index="gap", columns="method", values=key)[ORDER]
            lines.append(f"\n### {nm}\n")
            lines.append("| 缺口 | " + " | ".join(NAME[m] for m in ORDER) + " |")
            lines.append("|---:|" + "---:|" * len(ORDER))
            for i, r in p.iterrows():
                lines.append(f"| {int(i)} | " + " | ".join(f"{r[m]:.2f}" for m in ORDER) + " |")
        lines.append(f"\n单位：{unit}")
    # 配对对比
    lines.append("\n## 关键配对差（95% 区间，按块起始日期聚类 bootstrap）\n")
    lines.append("| 场景 | 缺口 | 非对称−对称 (BiLSTM) | APAL−HGB | APAL−对称BiLSTM |")
    lines.append("|---|---:|---|---|---|")
    for mech, nm in (("peak", "峰值缺口"), ("random", "随机缺口")):
        for L in C.GAPS:
            sub = raw[(raw.mechanism == mech) & (raw.gap == L)]
            a = paired_ci(sub, "BiLSTM-公平A15", "BiLSTM")
            b = paired_ci(sub, "HGB+APAL", "HGB")
            c = paired_ci(sub, "HGB+APAL", "BiLSTM")
            lines.append(f"| {nm} | {L} | {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}] | "
                         f"{b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | "
                         f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] |")
    lines.append("\n读法：负值表示**前者比后者误差更小**。")
    (OUT / "奥体中心_四方法对比.md").write_text("\n".join(lines), encoding="utf-8")

    # 图：两个场景分开画，各自独立纵轴（同轴会把随机缺口压成一条线）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    color = {"BiLSTM": "#90cdf4", "BiLSTM-公平A15": "#2b6cb0",
             "HGB": "#dd6b20", "HGB+APAL": "#2f855a"}
    marker = {"BiLSTM": "o", "BiLSTM-公平A15": "s", "HGB": "^", "HGB+APAL": "D"}
    PANELS = [("peak", "峰值居中缺口（压力测试）", "图_奥体中心_峰值缺口.png"),
              ("random", "随机连续缺口（主实验）", "图_奥体中心_随机缺口.png")]
    for mech, nm, fname in PANELS:
        sub = raw[raw.mechanism == mech]
        p = sub.pivot_table(index="gap", columns="method",
                            values="peak_max_abs")[ORDER]
        fig, ax = plt.subplots(figsize=(7.6, 4.8))
        for m in ORDER:
            ax.plot(p.index, p[m], marker=marker[m], lw=2.2, ms=6,
                    color=color[m], label=NAME[m], zorder=3)
        # 每档标出最优
        for g, row in p.iterrows():
            best = row.idxmin()
            ax.annotate(f"{row[best]:.2f}", (g, row[best]), fontsize=8,
                        color=color[best], ha="center", va="bottom",
                        xytext=(0, 7), textcoords="offset points")
        lo, hi = float(p.to_numpy().min()), float(p.to_numpy().max())
        pad = (hi - lo) * 0.18 + 0.5
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("缺口长度（小时）")
        ax.set_ylabel("峰值幅度误差（μg/m³，越小越好）")
        ax.set_title(f"奥体中心 · {nm}", fontsize=11)
        ax.set_xticks(list(p.index))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=170)
        plt.close(fig)
        print("图已保存:", OUT / fname)

    print("\n== 峰值幅度误差 ==")
    for mech in ("peak", "random"):
        sub = raw[raw.mechanism == mech]
        p = sub.pivot_table(index="gap", columns="method", values="peak_max_abs")[ORDER]
        print(f"\n[{mech}]"); print(p.round(2).to_string())
    print("\n== 逐小时 MAE ==")
    for mech in ("peak", "random"):
        sub = raw[raw.mechanism == mech]
        p = sub.pivot_table(index="gap", columns="method", values="mae")[ORDER]
        print(f"\n[{mech}]"); print(p.round(2).to_string())
    print(f"\n已保存：{OUT/'奥体中心_四方法对比.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
