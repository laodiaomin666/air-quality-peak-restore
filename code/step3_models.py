# -*- coding: utf-8 -*-
"""step3 四个预测器：BiLSTM、普通平方误差树、绝对误差树（消融）、APAL 树。

公平性口径：
- 树模型只用“当前时刻”的辅助变量；BiLSTM 用 t-12..t+12 的同一组辅助变量。
  => BiLSTM 与树的差异同时包含模型结构与可用的时间信息量，汇报时必须说清。
- APAL 树与普通树共享输入变量、树容量、测试缺口，只改训练损失与样本权重。
- 所有模型只用训练期数据拟合；高值阈值、标准化参数、峰值权重全部来自训练期。
"""
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

import config as C

WIND_DIR_DEG = {
    "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5,
    "SE": 135, "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
    "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5,
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """构造 16 个辅助通道（见 config.AUX_FEATURES）。"""
    out = pd.DataFrame(index=df.index)
    for col in ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    deg = df["wd"].map(WIND_DIR_DEG).astype(float)
    rad = np.deg2rad(deg)
    out["wd_sin"] = np.sin(rad)
    out["wd_cos"] = np.cos(rad)
    hour = df.index.hour.to_numpy()
    doy = df.index.dayofyear.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return out[C.AUX_FEATURES].astype(float)


# 邻域对照用的关键通道（也只取已观测的辅助变量，不含 PM2.5）
NEIGHBOR_CHANNELS = ["PM10", "CO", "NO2", "O3", "WSPM"]


def build_neighbor_features(feat: pd.DataFrame) -> pd.DataFrame:
    """可选对照：给树模型补上 ±12h 邻域统计量，用来隔离“信息量不等”这个混杂因素。

    只用辅助变量的滚动统计，不含 PM2.5 本身，所以不构成目标泄漏。
    """
    win = 2 * C.WIN + 1
    out = {}
    for col in NEIGHBOR_CHANNELS:
        s = feat[col]
        r = s.rolling(window=win, center=True, min_periods=1)
        out[f"{col}_nbr_mean"] = r.mean()
        out[f"{col}_nbr_min"] = r.min()
        out[f"{col}_nbr_max"] = r.max()
    return pd.DataFrame(out, index=feat.index).astype(float)


# ---------------------------------------------------------------- 树模型
class TreeModel:
    """HistGradientBoostingRegressor 的薄封装，支持三种训练目标。"""

    def __init__(self, name: str, loss: str, quantile: Optional[float] = None):
        params = dict(C.HGB_PARAMS)
        params["loss"] = loss
        if quantile is not None:
            params["quantile"] = quantile
        self.name = name
        self.model = HistGradientBoostingRegressor(**params)
        self.fit_seconds = np.nan

    def fit(self, X, y, sample_weight=None):
        t0 = time.perf_counter()
        self.model.fit(X, y, sample_weight=sample_weight)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X):
        return self.model.predict(X)


def peak_sample_weights(y_train: pd.Series) -> np.ndarray:
    """APAL 的 w_peak：y_t >= tau * (训练期 t±12h 窗口内最大值) 的位置权重为 lambda_p。

    只使用训练期已观测目标，不用任何测试期真值。
    """
    ymax = y_train.rolling(window=2 * C.PEAK_WINDOW + 1, center=True,
                           min_periods=1).max()
    yv = y_train.to_numpy(dtype=float)
    w = np.where(yv >= C.TAU * ymax.to_numpy(), C.LAMBDA_P, 1.0)
    w = np.where(np.isfinite(yv), w, 1.0)
    return w


def peak_weight_share(y_train: pd.Series, w: np.ndarray) -> float:
    """被加权的位置占有效训练样本的比例，报告用。"""
    m = np.isfinite(y_train.to_numpy(dtype=float))
    return float((w[m] > 1).mean())


# ---------------------------------------------------------------- BiLSTM
class BiLSTMNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = C.HIDDEN, dropout: float = C.DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        center = h[:, x.shape[1] // 2, :]   # 窗口中心那一小时的双向隐状态
        return self.head(center).squeeze(-1)


class BiLSTMModel:
    """缺口重建用 BiLSTM：输入 t-12..t+12 的辅助变量窗口，输出 t 时刻 PM2.5。"""

    def __init__(self, n_features: int, seed: int = 0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = BiLSTMNet(n_features).to(self.device)
        self.fit_seconds = np.nan
        self.epochs_run = 0
        self.best_val_mae = np.nan
        self.best_epoch = 0
        self.y_mean = 0.0
        self.y_std = 1.0

    def _windows(self, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """以 rows 为中心的窗口堆叠，越界处复制边缘行。"""
        w = C.WIN
        n = len(X)
        idx = rows[:, None] + np.arange(-w, w + 1)[None, :]
        return X[np.clip(idx, 0, n - 1)]

    def _val_mae(self, X, y, rows) -> float:
        self.net.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(rows), 2048):
                b = rows[i:i + 2048]
                xb = torch.from_numpy(self._windows(X, b)).float().to(self.device)
                preds.append(self.net(xb).cpu().numpy())
        pred = np.concatenate(preds) * self.y_std + self.y_mean
        return float(np.mean(np.abs(pred - y[rows])))

    def fit(self, X, y, train_rows, val_X, val_y, val_rows,
            log_every: int = 0) -> "BiLSTMModel":
        t0 = time.perf_counter()
        opt = torch.optim.Adam(self.net.parameters(), lr=C.LR)
        loss_fn = nn.SmoothL1Loss(beta=1.0)          # 对称 Huber，与讲稿一致
        self.y_mean = float(np.mean(y[train_rows]))
        self.y_std = float(np.std(y[train_rows]) + 1e-8)
        n = len(train_rows)
        best = (np.inf, None, 0)
        bad = 0
        for epoch in range(C.EPOCHS):
            self.net.train()
            perm = np.random.permutation(n)
            for i in range(0, n, C.BATCH):
                b = train_rows[perm[i:i + C.BATCH]]
                xb = torch.from_numpy(self._windows(X, b)).float().to(self.device)
                yb = torch.from_numpy((y[b] - self.y_mean) / self.y_std).float().to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
            self.epochs_run = epoch + 1
            val_mae = self._val_mae(val_X, val_y, val_rows)
            if log_every and (epoch + 1) % log_every == 0:
                print(f"    epoch {epoch+1:2d}  val_MAE={val_mae:.3f}", flush=True)
            if val_mae < best[0] - 1e-4:
                best = (val_mae, {k: v.detach().clone() for k, v in
                                  self.net.state_dict().items()}, epoch + 1)
                bad = 0
            else:
                bad += 1
                if bad >= C.PATIENCE:
                    break
        if best[1] is not None:
            self.net.load_state_dict(best[1])
        self.best_val_mae, self.best_epoch = best[0], best[2]
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict_rows(self, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 2048):
                b = rows[i:i + 2048]
                xb = torch.from_numpy(self._windows(X, b)).float().to(self.device)
                out.append(self.net(xb).cpu().numpy())
        raw = np.concatenate(out) if out else np.array([])
        return raw * self.y_std + self.y_mean
