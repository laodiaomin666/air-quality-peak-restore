# -*- coding: utf-8 -*-
"""成段缺口下补跑 Hua 论文的经典插补方法（Mean / Median / kNNI / MICE）。

目的：回答"原论文的方法在成段缺口下表现如何"，与 HGB / HGB+APAL 在同一批缺口上对比。

做法：对每个 (机制, 长度, 种子)，把该组的 30 个不重叠缺口全部遮盖，
在测试期矩阵上运行 4 种插补器，再按缺口逐块算指标。
指标在原始 μg/m³ 尺度上计算（与主实验一致）。

运行： python run_classic_blockgap.py
输出： 输出/06_经典方法对照/成段缺口_经典方法_逐缺口_{mode}.csv、成段缺口_经典方法_汇总_{mode}.csv
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C                 # noqa: E402
import metrics                     # noqa: E402
import step1_data_check as s1      # noqa: E402
import step2_masks as s2           # noqa: E402

OUT = C.OUT_CLASSIC
OUT.mkdir(parents=True, exist_ok=True)
BASE_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
             "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
WIND_DEG = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
METHODS = ["Mean", "Median", "kNNI", "MICE"]


def build_base(df):
    x = pd.DataFrame(index=df.index)
    for c in BASE_COLS:
        x[c] = pd.to_numeric(df[c], errors="coerce")
    deg = df["wd"].map({k: i * 22.5 for i, k in enumerate(WIND_DEG)}).astype(float)
    rad = np.deg2rad(deg)
    x["wd_sin"], x["wd_cos"] = np.sin(rad), np.cos(rad)
    h, d = df.index.hour.to_numpy(), df.index.dayofyear.to_numpy()
    x["hour_sin"], x["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    x["doy_sin"], x["doy_cos"] = np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-on", choices=["train", "test"], default="test",
                    help="插补器拟合数据：test=transductive（有利基线）；train=仅训练期（公平）")
    args = ap.parse_args()
    mode = args.fit_on
    print(f"拟合数据 = {mode}")
    t0 = time.perf_counter()
    df = s1.load_station(C.DATA_CSV)
    base = build_base(df)
    idx = df.index
    m_tr = (idx >= pd.Timestamp(C.TRAIN[0])) & (idx <= pd.Timestamp(C.TRAIN[1]))
    m_te = (idx >= pd.Timestamp(C.TEST[0])) & (idx <= pd.Timestamp(C.TEST[1]))
    tr_rows = np.flatnonzero(m_tr)
    te_rows = np.flatnonzero(m_te)
    y = pd.to_numeric(df[C.TARGET], errors="coerce").to_numpy(float)

    vmin = base.iloc[tr_rows].min()
    vmax = base.iloc[tr_rows].max()
    rng = (vmax - vmin).replace(0, 1.0)
    Xn = ((base - vmin) / rng).to_numpy(float)
    pm_min, pm_rng = float(vmin["PM2.5"]), float(rng["PM2.5"])
    thr = float(np.nanquantile(y[tr_rows], C.PEAK_QUANTILE))
    print(f"训练 {len(tr_rows)} / 测试 {len(te_rows)} 行；阈值 {thr:.1f} μg/m³")

    te_lo, te_hi = te_rows.min(), te_rows.max()
    obs = np.isfinite(y[te_lo:te_hi + 1])
    truth = y[te_lo:te_hi + 1]
    col = BASE_COLS.index("PM2.5")
    Xte0 = Xn[te_lo:te_hi + 1].copy()
    Xtrain = Xn[tr_rows.min():tr_rows.max() + 1].copy()   # 训练期（仅自然缺失）
    pm_idx = np.arange(len(te_rows))

    rows = []
    for mech in ("peak", "random"):
        for L in C.GAPS:
            for seed in C.SEEDS:
                blocks = (s2.sample_peak_blocks(truth, obs, thr, L, C.N_BLOCKS, seed)
                          if mech == "peak" else
                          s2.sample_random_blocks(obs, L, C.N_BLOCKS, seed))
                if not blocks:
                    continue
                mask = np.zeros(len(te_rows), dtype=bool)
                for s, ln in blocks:
                    mask[s:s + ln] = True
                Xte = Xte0.copy()
                Xte[mask, col] = np.nan
                preds, cost = {}, {}
                for name, est in (
                    ("Mean", SimpleImputer(strategy="mean")),
                    ("Median", SimpleImputer(strategy="median")),
                    ("kNNI", KNNImputer(n_neighbors=5)),
                    ("MICE", IterativeImputer(max_iter=10, random_state=0)),
                ):
                    tt = time.perf_counter()
                    if mode == "train":
                        filled = est.fit(Xtrain).transform(Xte)
                    else:
                        filled = est.fit_transform(Xte)
                    cost[name] = time.perf_counter() - tt
                    preds[name] = filled[:, col] * pm_rng + pm_min
                for bid, (s, ln) in enumerate(blocks):
                    g = slice(s, s + ln)
                    t = truth[g]
                    for name in METHODS:
                        m = metrics.block_metrics(t, preds[name][g], thr)
                        rows.append(dict(mechanism=mech, gap=L, seed=seed, block=bid,
                                         method=name, seconds=cost[name], **m))
            print(f"[done] {mech} {L}h", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / f"成段缺口_经典方法_逐缺口_{mode}.csv", index=False, encoding="utf-8-sig")
    agg = raw.groupby(["mechanism", "gap", "method"])[
        ["mae", "rmse", "bias", "peak_max_abs", "peak_max_signed",
         "peak_at_truth_abs", "peak_time_err"]].mean().reset_index()
    agg.to_csv(OUT / f"成段缺口_经典方法_汇总_{mode}.csv", index=False, encoding="utf-8-sig")

    print("\n== 成段缺口｜经典方法 峰值幅度误差（μg/m³）==")
    for mech in ("peak", "random"):
        p = agg[agg.mechanism == mech].pivot_table(
            index="gap", columns="method", values="peak_max_abs")[METHODS]
        print(f"\n[{mech}]"); print(p.round(2).to_string())
    print("\n== 逐小时 MAE ==")
    for mech in ("peak", "random"):
        p = agg[agg.mechanism == mech].pivot_table(
            index="gap", columns="method", values="mae")[METHODS]
        print(f"\n[{mech}]"); print(p.round(2).to_string())
    print(f"\n总耗时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
