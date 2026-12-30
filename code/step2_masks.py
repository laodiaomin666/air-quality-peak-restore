# -*- coding: utf-8 -*-
"""step2 缺口抽样：随机连续缺口 与 峰值居中缺口。

规则（写进报告的口径）：
1. 缺口只从“原本有真值”的完整片段里抽，因此可以把真值当作答案来评分。
2. 同一 (机制, 长度, 种子) 内窗口互不重叠；不同种子之间可以重叠，
   所以 5 个种子 x 30 块 = 150 次评分不是 150 个独立污染事件。
3. 峰值居中机制用测试期真值来挑窗口，仅用于离线压力测试；
   预测器输入里不含任何被遮盖的真值。
"""
from typing import List, Tuple

import numpy as np
import pandas as pd


def _window_slice(peak: int, length: int) -> Tuple[int, int]:
    start = peak - (length - 1) // 2
    return start, start + length


def count_random_starts(obs: np.ndarray, length: int) -> int:
    if length > len(obs):
        return 0
    win = np.convolve(obs.astype(int), np.ones(length, dtype=int), mode="valid")
    return int((win == length).sum())


def sample_random_blocks(
    obs: np.ndarray, length: int, n: int, seed: int
) -> List[Tuple[int, int]]:
    """随机连续缺口：在测试段内均匀抽起始位置，窗口全观测且互不重叠。

    返回 [(start, length), ...]，start 是测试段内的相对下标。
    """
    n_start = len(obs) - length + 1
    if n_start <= 0:
        return []
    starts = np.flatnonzero(
        np.convolve(obs.astype(int), np.ones(length, dtype=int), mode="valid") == length
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(starts)
    taken = np.zeros(len(obs), dtype=bool)
    blocks: List[Tuple[int, int]] = []
    for s in starts:
        if taken[s:s + length].any():
            continue
        taken[s:s + length] = True
        blocks.append((int(s), length))
        if len(blocks) >= n:
            break
    return blocks


def local_maxima_idx(values: np.ndarray) -> np.ndarray:
    a = values.astype(float)
    out = []
    for i in range(1, len(a) - 1):
        if np.isfinite(a[i]) and np.isfinite(a[i - 1]) and np.isfinite(a[i + 1]):
            if a[i] >= a[i - 1] and a[i] >= a[i + 1]:
                out.append(i)
    return np.array(out, dtype=int)


def sample_peak_blocks(
    values: np.ndarray, obs: np.ndarray, threshold: float,
    length: int, n: int, seed: int,
) -> List[Tuple[int, int]]:
    """峰值居中缺口：挑选 >= 阈值 的局部极大值，把缺口窗口以它为中心。

    注意：这里读了测试期真值，属于离线压力测试的场景构造。
    """
    peaks = local_maxima_idx(values)
    if peaks.size == 0:
        return []
    peaks = peaks[values[peaks] >= threshold]
    cands = []
    for p in peaks:
        s, e = _window_slice(int(p), length)
        if s < 0 or e > len(obs):
            continue
        if obs[s:e].all():
            cands.append((int(p), s))
    rng = np.random.default_rng(seed + 1000)
    order = rng.permutation(len(cands))
    taken = np.zeros(len(obs), dtype=bool)
    blocks: List[Tuple[int, int]] = []
    for k in order:
        _, s = cands[k]
        if taken[s:s + length].any():
            continue
        taken[s:s + length] = True
        blocks.append((int(s), length))
        if len(blocks) >= n:
            break
    return blocks


def block_rows(index: pd.DatetimeIndex, test_start: int,
               blocks: List[Tuple[int, int]]) -> List[np.ndarray]:
    """把相对下标（相对测试段）转成全局行号数组。"""
    return [np.arange(test_start + s, test_start + s + L) for s, L in blocks]
