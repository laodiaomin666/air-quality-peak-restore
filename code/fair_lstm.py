# -*- coding: utf-8 -*-
"""公平版 BiLSTM：把基线做到尽可能强，再与 HGB / APAL 树对比。

相对主实验里那个"原始 BiLSTM"，本版本有四处强化（对应 C1 论文的做法）：
  1. **补上目标历史**：输入通道加入 PM2.5 自身的已观测值 + 观测标记 +
     到左右最近观测的小时距离 + 左右边界值（缺口内被置为缺失，不泄漏答案）。
  2. **掩码训练**：训练期随机造出 3/6/12/24 h 成段缺口再让模型重建，
     使训练与测试的输入形态一致（主实验用"全观测训练、缺口测试"，存在分布差）。
  3. **非对称 Huber 损失**：低估惩罚 α 倍（C1 的 α=1.5 折中配置）。
  4. **超限样本加权 + 充足训练预算**：w_high=5，最多 60 轮、patience 10。

刻意保留一致的：隐层 24×2、Adam、batch 512、同一批测试缺口、同一套指标。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                      # noqa: E402
import step2_masks as s2                # noqa: E402
from step3_models import BiLSTMNet, build_features   # noqa: E402

WIN = C.WIN                             # 前后各 12 小时
CAP = WIN + 1                           # 距离上限：超过 12 h 视为"看不到"


# ----------------------------------------------------------------- 特征构造
def _forward_dist(obs: np.ndarray, vals: np.ndarray, cap: int):
    """到"严格位于之前"的最近观测的距离与取值（向量化）。"""
    n = obs.size
    idx = np.arange(n)
    last = np.maximum.accumulate(np.where(obs, idx, -1))
    last_prev = np.concatenate(([-1], last[:-1]))
    has = last_prev >= 0
    d = np.minimum(idx - np.where(has, last_prev, idx), cap).astype(np.float32)
    v = np.where(has, vals[np.maximum(last_prev, 0)], 0.0).astype(np.float32)
    return d, v


def _backward_dist(obs: np.ndarray, vals: np.ndarray, cap: int):
    n = obs.size
    idx = np.arange(n)
    nxt = np.minimum.accumulate(np.where(obs, idx, 10 ** 9)[::-1])[::-1]
    nxt_next = np.concatenate((nxt[1:], [10 ** 9]))
    has = nxt_next < 10 ** 9
    d = np.minimum(np.where(has, nxt_next, idx) - idx, cap).astype(np.float32)
    v = np.where(has, vals[np.minimum(nxt_next, n - 1)], 0.0).astype(np.float32)
    return d, v


class FeatureBuilder:
    """22 个通道：16 辅助 + PM2.5 已观测值 + 观测标记 + 左/右距离 + 左/右边界值。"""

    N_AUX = len(C.AUX_FEATURES)
    N_CH = N_AUX + 6

    def __init__(self, df: pd.DataFrame, target: str = C.TARGET):
        self.index = df.index
        self.y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        self.aux = build_features(df).to_numpy(dtype=float)
        self.cap = CAP
        self.fitted = False

    def fit(self, train_rows: np.ndarray):
        A = self.aux[train_rows]
        self.aux_med = np.nanmedian(A, axis=0)
        A2 = np.where(np.isfinite(A), A, self.aux_med)
        self.aux_mu, self.aux_sd = A2.mean(0), A2.std(0) + 1e-8
        y = self.y[train_rows]
        self.y_mu, self.y_sd = float(np.nanmean(y)), float(np.nanstd(y) + 1e-8)
        self.fitted = True
        return self

    def build(self, masked: np.ndarray | None = None) -> np.ndarray:
        obs = np.isfinite(self.y)
        if masked is not None and len(masked):
            obs = obs.copy()
            obs[masked] = False
        vals_n = np.where(obs, (self.y - self.y_mu) / self.y_sd, 0.0)
        A = np.where(np.isfinite(self.aux), self.aux, self.aux_med)
        A = (A - self.aux_mu) / self.aux_sd
        dL, vL = _forward_dist(obs, vals_n, self.cap)
        dR, vR = _backward_dist(obs, vals_n, self.cap)
        X = np.concatenate(
            [A, vals_n[:, None], obs.astype(np.float32)[:, None],
             dL[:, None], dR[:, None], vL[:, None], vR[:, None]], axis=1)
        return X.astype(np.float32)

    def build_tree(self, masked: np.ndarray | None = None) -> np.ndarray:
        """同一套 22 通道，但保留 NaN（树模型原生支持缺失），供树模型使用。

        - 辅助变量：保留原样（含 NaN）
        - PM2.5 观测值：未观测/被遮盖 → NaN
        - 观测标记：0/1
        - 左右距离：小时数（上限 cap）
        - 左右边界值：没有则 NaN
        """
        obs = np.isfinite(self.y)
        if masked is not None and len(masked):
            obs = obs.copy()
            obs[masked] = False
        vals_n = np.where(obs, (self.y - self.y_mu) / self.y_sd, np.nan)
        dL, vL = _forward_dist(obs, np.nan_to_num(vals_n, nan=0.0), self.cap)
        dR, vR = _backward_dist(obs, np.nan_to_num(vals_n, nan=0.0), self.cap)
        vL = np.where(dL < self.cap, vL, np.nan).astype(np.float32)
        vR = np.where(dR < self.cap, vR, np.nan).astype(np.float32)
        X = np.concatenate(
            [self.aux, vals_n[:, None], obs.astype(np.float32)[:, None],
             dL[:, None], dR[:, None], vL[:, None], vR[:, None]], axis=1)
        return X.astype(np.float32)

    def norm_y(self, rows):
        return (self.y[rows] - self.y_mu) / self.y_sd

    def denorm(self, v):
        return v * self.y_sd + self.y_mu


def make_windows(X: np.ndarray, rows: np.ndarray, win: int = WIN) -> np.ndarray:
    idx = rows[:, None] + np.arange(-win, win + 1)[None, :]
    return X[np.clip(idx, 0, len(X) - 1)]


# ----------------------------------------------------------------- 掩码抽样
def sample_train_mask(obs: np.ndarray, lengths, coverage: float, rng,
                      attempts: int = 20000) -> np.ndarray:
    """在训练段内随机挖出成段缺口，覆盖率达到 coverage 后停止。返回被遮盖的绝对下标。"""
    n = obs.size
    target = int(coverage * int(obs.sum()))
    taken = np.zeros(n, dtype=bool)
    covered = 0
    tries = 0
    while covered < target and tries < attempts:
        tries += 1
        L = int(rng.choice(lengths))
        if L >= n:
            continue
        s = int(rng.integers(0, n - L))
        if not obs[s:s + L].all() or taken[s:s + L].any():
            continue
        taken[s:s + L] = True
        covered += L
    return np.flatnonzero(taken)


# ----------------------------------------------------------------- 模型
class FairBiLSTM:
    def __init__(self, in_dim: int, alpha: float = 1.5, w_high: float = 5.0,
                 thresh: float = 190.0, seed: int = 0, epochs: int = 60,
                 patience: int = 10, batch: int = 512, lr: float = 1e-3,
                 delta: float = 0.25, coverage: float = 0.20):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = BiLSTMNet(in_dim).to(self.device)
        self.alpha, self.w_high, self.thresh = alpha, w_high, thresh
        self.epochs, self.patience, self.batch, self.lr = epochs, patience, batch, lr
        self.delta, self.coverage = delta, coverage
        self.rng = np.random.default_rng(seed)
        self.history = []

    # -- 非对称 Huber：低估（e<0）乘 alpha ---------------------------------
    def _loss(self, pred, target, weight):
        e = pred - target
        a = e.abs()
        hub = torch.where(a <= self.delta, 0.5 * e * e,
                          self.delta * (a - 0.5 * self.delta))
        mult = torch.where(e < 0, self.alpha, 1.0)
        return (hub * mult * weight).mean()

    def _predict(self, X, rows):
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 2048):
                b = rows[i:i + 2048]
                xb = torch.from_numpy(make_windows(X, b)).float().to(self.device)
                out.append(self.net(xb).cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def fit(self, fb: FeatureBuilder, train_rows: np.ndarray,
            val_rows: np.ndarray, log_every: int = 0):
        import time
        t0 = time.perf_counter()
        lengths = C.GAPS
        # 训练/验证段内的相对下标 → 绝对下标
        tr_lo, tr_hi = train_rows.min(), train_rows.max()
        va_lo, va_hi = val_rows.min(), val_rows.max()
        obs_tr = np.isfinite(fb.y[tr_lo:tr_hi + 1])
        obs_va = np.isfinite(fb.y[va_lo:va_hi + 1])

        # 固定的验证缺口（整轮不变，保证早停可比）
        val_mask = va_lo + sample_train_mask(obs_va, lengths, 0.2,
                                            np.random.default_rng(7))
        X_val = fb.build(val_mask)
        y_val = fb.norm_y(val_mask)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best = (np.inf, None, 0)
        bad = 0
        for ep in range(self.epochs):
            mask = tr_lo + sample_train_mask(obs_tr, lengths, self.coverage, self.rng)
            X = fb.build(mask)
            y = fb.norm_y(mask)
            w = np.where(fb.y[mask] >= self.thresh, self.w_high, 1.0)
            self.net.train()
            perm = self.rng.permutation(len(mask))
            tot = 0.0
            for i in range(0, len(mask), self.batch):
                b = perm[i:i + self.batch]
                rows = mask[b]
                xb = torch.from_numpy(make_windows(X, rows)).float().to(self.device)
                yb = torch.from_numpy(y[b]).float().to(self.device)
                wb = torch.from_numpy(w[b]).float().to(self.device)
                opt.zero_grad()
                loss = self._loss(self.net(xb), yb, wb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                tot += float(loss.detach()) * len(b)
            pred = self._predict(X_val, val_mask)
            vmae = float(np.mean(np.abs(fb.denorm(pred) - fb.y[val_mask])))
            self.history.append(dict(epoch=ep + 1, train_loss=tot / len(mask), val_mae=vmae))
            if log_every and (ep + 1) % log_every == 0:
                print(f"    epoch {ep+1:3d}  loss={tot/len(mask):.4f}  val_MAE={vmae:.3f}",
                      flush=True)
            if vmae < best[0] - 1e-3:
                best = (vmae, {k: v.detach().clone() for k, v in
                               self.net.state_dict().items()}, ep + 1)
                bad = 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        self.best_val_mae, self.best_epoch = best[0], best[2]
        self.fit_seconds = time.perf_counter() - t0
        self.n_params = sum(p.numel() for p in self.net.parameters())
        return self

    def predict_gap(self, fb: FeatureBuilder, rows: np.ndarray) -> np.ndarray:
        X = fb.build(rows)
        return fb.denorm(self._predict(X, rows))
