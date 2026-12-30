# -*- coding: utf-8 -*-
"""APAL 分解的配对检验：把 run_apal_decomp.py 的四种配置逐块配对比较。

对应 PPT 第 13、14 页的配对区间（原稿是在对话里现算的，没落成脚本，这里补上）。
逐块配对 + 按缺口起始日期聚类 bootstrap 2000 次，与主实验的配对区间口径完全一致。

配置（= run_apal_decomp.py 里的 cfg）：
  A  base_abs      仅 MAE（绝对损失）
  B  asym_q667     MAE + 低估加权（分位数 q=2/3，即 λu=2）
  C  peak_w2       MAE + 峰值加权（q=0.5，λp=2，τ=0.9）
  D  apal_w2_t90   完整 APAL（λu=2，λp=2，τ=0.9）

运行： python paired_decomp.py
读：   输出/05_APAL分解/分解_扫参_逐缺口.csv（先跑 run_apal_decomp.py）
写：   输出/05_APAL分解/配对检验_分解.csv 与 表_配对检验_分解.md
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

RAW = C.OUT_APAL / "分解_扫参_逐缺口.csv"
ABBR = {"base_abs": "A", "asym_q667": "B", "peak_w2": "C", "apal_w2_t90": "D"}
NAME = {"A": "仅 MAE", "B": "MAE＋低估加权", "C": "MAE＋峰值加权", "D": "完整 APAL"}
PAIRS = [("B", "A", "低估加权"), ("C", "A", "峰值加权"),
         ("D", "C", "再加低估权重"), ("D", "B", "再加峰值权重"),
         ("D", "A", "双重加权")]


def block_starts() -> dict:
    """按同一套抽样器重算每个缺口的起始时间（聚类变量）。"""
    df = s1.load_station(C.DATA_CSV)
    y = pd.to_numeric(df[C.TARGET], errors="coerce").to_numpy(float)
    idx = df.index
    m_tr = (idx >= pd.Timestamp(C.TRAIN[0])) & (idx <= pd.Timestamp(C.TRAIN[1]))
    m_te = (idx >= pd.Timestamp(C.TEST[0])) & (idx <= pd.Timestamp(C.TEST[1]))
    tr_rows = np.flatnonzero(m_tr & np.isfinite(y))
    te_rows = np.flatnonzero(m_te)
    thr = float(np.nanquantile(y[tr_rows], C.PEAK_QUANTILE))
    lo, hi = te_rows.min(), te_rows.max()
    obs = np.isfinite(y[lo:hi + 1])
    truth = y[lo:hi + 1]
    out = {}
    for mech in ("peak", "random"):
        for L in C.GAPS:
            for seed in C.SEEDS:
                bl = (s2.sample_peak_blocks(truth, obs, thr, L, C.N_BLOCKS, seed)
                      if mech == "peak" else
                      s2.sample_random_blocks(obs, L, C.N_BLOCKS, seed))
                for bid, (s, _ln) in enumerate(bl):
                    out[(mech, L, seed, bid)] = str(idx[lo + s])
    return out


def paired_ci(sub, a, b, metric="peak_max_abs", n_boot=2000, seed=0):
    keys = ["mechanism", "gap", "seed", "block"]
    da = sub[sub.cfg == a][keys + [metric, "start"]].rename(columns={metric: "a"})
    db = sub[sub.cfg == b][keys + [metric]].rename(columns={metric: "b"})
    m = da.merge(db, on=keys, how="inner").dropna(subset=["a", "b", "start"])
    if not len(m):
        return np.nan, np.nan, np.nan, 0
    m["diff"] = m.a - m.b
    cl = pd.to_datetime(m["start"]).dt.date.astype(str)
    groups = {c: g["diff"].to_numpy() for c, g in m.groupby(cl)}
    ks = list(groups)
    rng = np.random.default_rng(seed)
    means = [np.concatenate([groups[ks[i]] for i in rng.choice(len(ks), len(ks), True)]).mean()
             for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(m["diff"].mean()), float(lo), float(hi), len(m)


def main():
    if not RAW.exists():
        raise SystemExit(f"缺少 {RAW}，请先运行 run_apal_decomp.py")
    d = pd.read_csv(RAW)
    smap = block_starts()
    d["start"] = [smap.get((r.mechanism, r.gap, r.seed, r.block)) for r in d.itertuples()]
    d = d[d.config.isin(ABBR)].copy()
    d["cfg"] = d.config.map(ABBR)

    rows = []
    for mech in ("peak", "random"):
        for gap in C.GAPS:
            sub = d[(d.mechanism == mech) & (d.gap == gap)]
            for a, b, note in PAIRS:
                m, lo, hi, n = paired_ci(sub, a, b)
                rows.append(dict(mechanism=mech, gap=gap, pair=f"{a}-{b}",
                                 a=NAME[a], b=NAME[b], note=note,
                                 diff=m, ci_lo=lo, ci_hi=hi, n_blocks=n))
            # 四档合并（跨长度的总体配对差）
    for mech in ("peak", "random"):
        sub = d[d.mechanism == mech]
        for a, b, note in PAIRS:
            m, lo, hi, n = paired_ci(sub, a, b)
            rows.append(dict(mechanism=mech, gap=0, pair=f"{a}-{b}",
                             a=NAME[a], b=NAME[b], note=note,
                             diff=m, ci_lo=lo, ci_hi=hi, n_blocks=n))

    out = pd.DataFrame(rows)
    out.to_csv(C.OUT_APAL / "配对检验_分解.csv", index=False, encoding="utf-8-sig")

    lines = ["# APAL 分解的配对检验（峰值幅度误差，μg/m³）\n",
             "逐块配对；按缺口起始日期聚类做 2000 次 bootstrap，95% 区间；",
             "差值＝前者−后者，负值表示前者误差更小；gap=0 表示四档合并。\n"]
    for mech, nm in (("peak", "峰值居中缺口"), ("random", "随机连续缺口")):
        lines.append(f"\n## {nm}\n")
        lines.append("| 缺口 | 配对 | 差值 | 95% 下限 | 95% 上限 | 变化因素 |")
        lines.append("|---|---|---:|---:|---:|---|")
        sub = out[out.mechanism == mech]
        for gap in C.GAPS + [0]:
            for _, r in sub[sub.gap == gap].iterrows():
                tag = f"{int(gap)} h" if gap else "四档合并"
                lines.append(f"| {tag} | {r.pair} | {r['diff']:+.2f} | "
                             f"{r.ci_lo:+.2f} | {r.ci_hi:+.2f} | {r.note} |")
    (C.OUT_APAL / "表_配对检验_分解.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n== 峰值居中缺口：配对差（负=前者误差更小）==")
    p = out[(out.mechanism == "peak")]
    for gap in C.GAPS:
        print(f"\n[{gap} h]")
        s = p[p.gap == gap]
        print(s[["pair", "diff", "ci_lo", "ci_hi"]].round(2).to_string(index=False))
    print(f"\n已保存：{C.OUT_APAL / '表_配对检验_分解.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
