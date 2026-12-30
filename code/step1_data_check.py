# -*- coding: utf-8 -*-
"""step1 数据检查：时间轴、自然缺失、连续缺口长度分布、各档缺口可用块数。

运行： python step1_data_check.py
输出： 输出/01_数据检查/01_缺失统计.csv, 01_可用缺口计数.csv, 01_PM25_曲线.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


def load_station(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(
        dict(year=df.year, month=df.month, day=df.day, hour=df.hour)
    )
    df = df.sort_values("datetime").drop_duplicates("datetime", keep="first")
    # 重建完整小时索引，露出来的空档仍然是缺失，不补值
    full = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
    df = df.set_index("datetime").reindex(full)
    df.index.name = "datetime"
    return df


def run_lengths(mask: pd.Series) -> pd.Series:
    """连续 True 的长度序列（mask 的每个游程一个值）。"""
    m = mask.to_numpy(dtype=bool)
    if m.size == 0:
        return pd.Series(dtype=int)
    # 游程拐点
    idx = np.flatnonzero(np.diff(np.r_[False, m, False]))
    return pd.Series(idx[1::2] - idx[0::2])


def local_maxima_idx(v: pd.Series) -> np.ndarray:
    """局部极大值位置（要求严格大于左右邻居）。"""
    a = v.to_numpy(dtype=float)
    out = []
    for i in range(1, len(a) - 1):
        if np.isfinite(a[i]) and np.isfinite(a[i - 1]) and np.isfinite(a[i + 1]):
            if a[i] >= a[i - 1] and a[i] >= a[i + 1]:
                out.append(i)
    return np.array(out, dtype=int)


def window_ok(obs: np.ndarray, center: int, length: int) -> bool:
    """以 center 为峰值位置、长度 length 的窗口是否完全落在观测到的小时上。"""
    start = center - (length - 1) // 2
    stop = start + length
    if start < 0 or stop > len(obs):
        return False
    return bool(obs[start:stop].all())


def count_random_blocks(obs: np.ndarray, length: int) -> int:
    """随机机制下可用的起始位置数（窗口完全观测）。"""
    if length > len(obs):
        return 0
    win = np.convolve(obs.astype(int), np.ones(length, dtype=int), mode="valid")
    return int((win == length).sum())


def main() -> None:
    df = load_station(C.DATA_CSV)
    print(f"载入 {C.STATION}: {len(df)} 行, {df.index.min()} -> {df.index.max()}")

    # 1) 时间轴与重复检查
    n_expect = len(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    print(f"完整小时数 {n_expect}, 实际索引 {len(df)}, 行内空档 {n_expect - len(df)}")

    seg = {
        "train": C.TRAIN, "val": C.VAL, "test": C.TEST,
    }
    rows = []
    for name, (a, b) in seg.items():
        s = df.loc[a:b, C.TARGET]
        na = s.isna()
        rows.append(
            dict(
                split=name,
                start=str(s.index.min()),
                end=str(s.index.max()),
                hours=len(s),
                observed=int((~na).sum()),
                missing=int(na.sum()),
                missing_rate=round(float(na.mean()), 4),
                pm25_mean=round(float(s.mean()), 2),
                pm25_p90=round(float(s.quantile(0.90)), 2),
                pm25_max=round(float(s.max()), 2),
            )
        )
    stat = pd.DataFrame(rows)
    stat.to_csv(C.OUT_DATA / "01_缺失统计.csv", index=False, encoding="utf-8-sig")
    print("\n== 分时段 PM2.5 缺失统计 ==")
    print(stat.to_string(index=False))

    # 2) 连续缺失游程分布（全期 + 测试期）
    for tag, sl in (("全期", slice(None)), ("测试期", slice(C.TEST[0], C.TEST[1]))):
        na = df.loc[sl, C.TARGET].isna()
        rl = run_lengths(na)
        if len(rl) == 0:
            print(f"\n[{tag}] 无自然缺失")
            continue
        print(f"\n== [{tag}] 自然缺失连续长度分布：共 {len(rl)} 段，最长 {rl.max()} h，合计 {rl.sum()} h ==")
        print(rl.value_counts().sort_index().head(25).to_string())

    # 3) 高值阈值（只用训练期）
    thr = float(df.loc[C.TRAIN[0]:C.TRAIN[1], C.TARGET].quantile(C.PEAK_QUANTILE))
    print(f"\n训练期 PM2.5 的 {int(C.PEAK_QUANTILE*100)}% 分位数（高值阈值）= {thr:.1f} ug/m3")

    # 4) 两种机制下各档长度可用块数
    obs_all = df[C.TARGET].notna().to_numpy()
    test_a, test_b = C.TEST
    t0, t1 = df.index.get_indexer([pd.Timestamp(test_a), pd.Timestamp(test_b)])
    test_obs = obs_all[t0:t1 + 1]
    test_val = df.loc[test_a:test_b, C.TARGET]
    peaks = local_maxima_idx(test_val)
    peak_idx = peaks[test_val.to_numpy()[peaks] >= thr] if len(peaks) else peaks
    print(f"测试期局部极大值 {len(peaks)} 个，其中 >= {thr:.1f} 的 {len(peak_idx)} 个")

    cnt = []
    for L in C.GAPS:
        n_rand = count_random_blocks(test_obs, L)
        n_peak = int(sum(window_ok(test_obs, int(p), L) for p in peak_idx))
        # 单种子内不重叠：能塞下的上限
        cap_rand = n_rand // L * 1
        cnt.append(dict(gap=L, random_start_positions=n_rand,
                        random_max_nonoverlap=cap_rand,
                        peak_candidates_ok=n_peak,
                        peak_max_nonoverlap=max(1, n_peak // 2) if n_peak else 0))
    tab = pd.DataFrame(cnt)
    tab.to_csv(C.OUT_DATA / "01_可用缺口计数.csv", index=False, encoding="utf-8-sig")
    print("\n== 测试期可用缺口计数（单种子内不重叠的粗略上限）==")
    print(tab.to_string(index=False))

    # 5) 图：测试期 PM2.5 曲线（缺失处断开）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=False)
        s = df.loc[C.TRAIN[0]:C.VAL[1], C.TARGET]
        ax[0].plot(s.index, s.to_numpy(), lw=0.5, color="#2b6cb0")
        ax[0].set_title(f"{C.STATION} PM2.5 (train+val) ug/m3")
        s = df.loc[test_a:test_b, C.TARGET]
        ax[1].plot(s.index, s.to_numpy(), lw=0.5, color="#c53030")
        ax[1].axhline(thr, ls="--", lw=0.8, color="k",
                      label=f"p90(train)={thr:.0f}")
        ax[1].set_title("test period")
        ax[1].legend(loc="upper right", fontsize=8)
        for a in ax:
            a.set_ylabel("PM2.5 ug/m3")
            a.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(C.OUT_DATA / "01_PM25_曲线.png", dpi=140)
        plt.close(fig)
        print(f"\n图已保存: {C.OUT_DATA / '01_PM25_曲线.png'}")
    except Exception as exc:  # 绘图失败不影响数据检查结论
        print(f"[warn] 绘图跳过: {exc}")


if __name__ == "__main__":
    sys.exit(main())
