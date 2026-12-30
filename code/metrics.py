# -*- coding: utf-8 -*-
"""逐缺口评价指标。只对被人工遮盖、且原本有真值的小时评分。"""
import numpy as np


def block_metrics(truth: np.ndarray, pred: np.ndarray, threshold: float) -> dict:
    """truth / pred 都是缺口内逐小时数组，长度 = 缺口长度。

    峰值指标同时给两种口径：
      peak_max_abs   ： max(pred) 与 max(truth) 之差的绝对值（讲稿用的口径）
      peak_at_truth  ： 真值峰值那一小时上 pred 与 truth 之差的绝对值
      peak_time_err  ： 两条曲线最大值位置之差（小时，并列取第一个）
    """
    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    e = pred - truth
    t_peak = int(np.argmax(truth))
    p_peak = int(np.argmax(pred))
    return dict(
        mae=float(np.mean(np.abs(e))),
        rmse=float(np.sqrt(np.mean(e ** 2))),
        bias=float(np.mean(e)),
        peak_max_abs=float(abs(pred[p_peak] - truth[t_peak])),
        peak_max_signed=float(pred[p_peak] - truth[t_peak]),
        peak_at_truth_abs=float(abs(pred[t_peak] - truth[t_peak])),
        peak_time_err=float(abs(p_peak - t_peak)),
        high_hours_err=float(int((pred > threshold).sum()) - int((truth > threshold).sum())),
        high_hours_true=int((truth > threshold).sum()),
    )


def summarize(raw, by=("mechanism", "gap", "method")):
    """均值/标准差汇总，并报告每组块数。"""
    keys = list(by)
    metrics = ["mae", "rmse", "bias", "peak_max_abs", "peak_max_signed",
               "peak_at_truth_abs", "peak_time_err", "high_hours_err"]
    g = raw.groupby(keys, sort=False)
    out = g[metrics].mean().add_suffix("_mean").join(
        g[metrics].std().add_suffix("_sd").iloc[:, :]
    ).join(g.size().rename("n_blocks"))
    return out.reset_index()
