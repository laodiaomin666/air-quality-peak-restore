# -*- coding: utf-8 -*-
"""step0 趋势检查：2013–2017 北京多站点 PM2.5 有没有大幅变化？

这是给报告"数据概况"一节用的一次性分析，不参与主实验流程。
默认读 `数据/原始站点CSV/` 下的站点 CSV；只读，不修改原始数据。
注意：PPT 第 3 页的趋势图用了 12 个站；本目录默认只放主实验用到的 3 站，
要完整复现那张图请把其余 9 站 CSV 放进 `数据/原始站点CSV/`（3 站也能跑，只是图会标 3 站）。

输出： 输出/01_数据检查/00_年度均值.csv, 00_同月对比_3-12月.csv,
       00_月度气候态.csv, 00_高值统计.csv, 00_PM25趋势.png
"""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

SRC = C.STATION_CSV_DIR


def load_all() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(SRC, "*.csv")))
    if not files:
        raise SystemExit(f"没找到 CSV：{SRC}")
    frames = []
    for f in files:
        d = pd.read_csv(f, usecols=["year", "month", "day", "hour",
                                    "PM2.5", "station"])
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(
        dict(year=df.year, month=df.month, day=df.day, hour=df.hour))
    return df


def main() -> None:
    df = load_all()
    print(f"记录 {len(df)} 行，站点 {df.station.nunique()} 个，"
          f"时间 {df.datetime.min()} → {df.datetime.max()}")
    df["date"] = df.datetime.dt.date
    pm = df[["station", "datetime", "year", "month", "date", "PM2.5"]].dropna(
        subset=["PM2.5"])

    # 1) 逐年各站均值（2013 只从 3 月起，2017 只到 2 月，必须标注不完整）
    piv = pm.pivot_table(index="station", columns="year", values="PM2.5", aggfunc="mean")
    piv.round(1).to_csv(C.OUT_DATA / "00_年度均值.csv", encoding="utf-8-sig")
    print("\n== 逐年各站 PM2.5 均值（μg/m³）——2013 只有 3–12 月，2017 只有 1–2 月 ==")
    print(piv.round(1).to_string())
    print("\n== 各站平均 ==")
    print(piv.mean().round(1).to_string())

    # 2) 可比窗口：只比 3–12 月（2013 与之后几年都覆盖）
    sub = pm[pm.month >= 3]
    same = sub.pivot_table(index="station", columns="year",
                           values="PM2.5", aggfunc="mean")
    same.round(1).to_csv(C.OUT_DATA / "00_同月对比_3-12月.csv", encoding="utf-8-sig")
    print("\n== 同月可比窗口（3–12 月）各站均值 ==")
    print(same.round(1).to_string())
    base = same[2013].mean()
    print("\n以 2013 年 3–12 月为基准的 各站平均变化：")
    for y in [2014, 2015, 2016]:
        v = same[y].mean()
        print(f"  {y}: {v:.1f} μg/m³  ({100*(v-base)/base:+.1f}%)")

    # 3) 完整年（2014/2015/2016）之间的变化
    full = {y: piv[y].mean() for y in [2014, 2015, 2016]}
    print("\n== 完整年份（各站平均）==")
    prev = None
    for y, v in full.items():
        extra = "" if prev is None else f"  同比 {100*(v-prev)/prev:+.1f}%"
        print(f"  {y}: {v:.1f}{extra}")
        prev = v
    print(f"  2014→2016 累计：{100*(full[2016]-full[2014])/full[2014]:+.1f}%")

    # 4) 月度气候态（多年平均），看季节性幅度
    mon = pm.groupby("month")["PM2.5"].mean().round(1)
    mon.to_csv(C.OUT_DATA / "00_月度气候态.csv", encoding="utf-8-sig")
    print("\n== 月度气候态（μg/m³）==")
    print(mon.to_string())
    print(f"  冬季峰值 {mon.max():.1f}（{mon.idxmax()} 月） vs "
          f"夏季低谷 {mon.min():.1f}（{mon.idxmin()} 月），"
          f"比值 {mon.max()/mon.min():.2f}")

    # 5) 高值统计：小时超阈值、日均超国标、逐年最高小时值
    rows = []
    for y in sorted(pm.year.unique()):
        s = pm[pm.year == y]
        daily = pm[pm.year == y].groupby(["station", "date"])["PM2.5"].mean()
        rows.append(dict(
            year=y,
            hours=int(len(s)),
            hours_gt190=int((s["PM2.5"] > 190).sum()),
            hours_gt250=int((s["PM2.5"] > 250).sum()),
            share_gt190=round(float((s["PM2.5"] > 190).mean()) * 100, 2),
            days_gt75=int((daily > 75).sum()),
            max_hourly=float(s["PM2.5"].max()),
        ))
    hi = pd.DataFrame(rows)
    hi.to_csv(C.OUT_DATA / "00_高值统计.csv", index=False, encoding="utf-8-sig")
    print("\n== 高值统计（190=本人实验研究阈值；75=国标日均二级限值）==")
    print(hi.to_string(index=False))

    # 6) 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for st in piv.index:
        ax[0].plot(piv.columns, piv.loc[st], lw=0.8, alpha=0.55, marker="o", ms=3)
    ax[0].plot(piv.columns, piv.mean(), lw=2.6, color="k", marker="s", label="各站平均")
    ax[0].set_title("逐年均值的站点间差异\n(2013 仅 3–12 月，2017 仅 1–2 月)", fontsize=9)
    ax[0].set_xlabel("year"); ax[0].set_ylabel("PM2.5 (μg/m³)")
    ax[0].set_xticks(list(piv.columns))
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.25)

    ax[1].plot(same.columns, same.mean(), lw=2.4, marker="o", color="#c53030")
    ax[1].fill_between(same.columns, same.min(), same.max(), alpha=0.15, color="#c53030")
    ax[1].set_title("同月可比窗口（3–12 月）各站平均\n阴影=站点最小/最大", fontsize=9)
    ax[1].set_xlabel("year"); ax[1].set_ylabel("PM2.5 (μg/m³)")
    ax[1].set_xticks(list(same.columns))
    ax[1].grid(alpha=0.25)

    ax[2].bar(mon.index, mon.values, color="#2b6cb0")
    ax[2].set_title("月度气候态（2013–2017 全期平均）", fontsize=9)
    ax[2].set_xlabel("month"); ax[2].set_ylabel("PM2.5 (μg/m³)")
    ax[2].set_xticks(range(1, 13)); ax[2].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(C.OUT_DATA / "00_PM25趋势.png", dpi=150)
    print(f"\n图已保存: {C.OUT_DATA / '00_PM25趋势.png'}")


if __name__ == "__main__":
    main()
