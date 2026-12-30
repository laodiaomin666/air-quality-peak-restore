# -*- coding: utf-8 -*-
"""全局配置：数据、时间切分、缺口设定、APAL 超参、BiLSTM 结构。

改这里，不要改实验脚本里的硬编码。

【本文件说明】这是「项目报告/代码」整理版：数值与 `最终版本/04_实验过程/代码/config.py`
完全一致，只改了**路径**——原先指向固定绝对路径/旧目录，这里全部改成相对本目录，
所以整个 `代码/` 文件夹可以拷到任意位置直接跑。
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent        # .../项目报告/代码
ROOT = HERE

# ---- 路径 ----
DATA_DIR = ROOT / "数据"
STATION_CSV_DIR = DATA_DIR / "原始站点CSV"     # 原始 CSV，只读
DATA_CSV = STATION_CSV_DIR / "PRSA_Data_Aotizhongxin_20130301-20170228.csv"
OUT = ROOT / "输出"                           # 所有运行结果都写到这里
OUT.mkdir(parents=True, exist_ok=True)

# 各实验的输出子目录（README 里有对照表）
OUT_DATA = OUT / "01_数据检查"                 # step0 / step1
OUT_MAIN = OUT / "02_主实验"                   # run_final3 → 四方法表（3 方法）
OUT_FAIR = OUT / "03_公平对比"                 # run_compare → BiLSTM 非对称(α=1.5)
OUT_FOUR = OUT / "04_四方法对比"               # make_aoti_table → 合并表 + 主图
OUT_APAL = OUT / "05_APAL分解"                 # run_apal_decomp → 消融
OUT_CLASSIC = OUT / "06_经典方法对照"          # run_classic_blockgap
for _d in (OUT_DATA, OUT_MAIN, OUT_FAIR, OUT_FOUR, OUT_APAL, OUT_CLASSIC):
    _d.mkdir(parents=True, exist_ok=True)

STATION = "Aotizhongxin"
TARGET = "PM2.5"

# ---- 时间切分 ----
TRAIN = ("2013-03-01 00:00", "2015-12-31 23:00")
VAL = ("2016-01-01 00:00", "2016-06-30 23:00")
TEST = ("2016-07-01 00:00", "2017-02-28 23:00")

# ---- 缺口场景 ----
GAPS = [3, 6, 12, 24]        # 连续缺口长度（小时）
SEEDS = [0, 1, 2, 3, 4]      # 遮盖重复：只衡量场景抽样，不是独立污染事件
N_BLOCKS = 30                # 每个种子每档长度抽 30 个 -> 5 x 30 = 150 次评分
PEAK_QUANTILE = 0.90         # 高值阈值取训练期 PM2.5 的 90% 分位数

# ---- APAL（Hari et al. 2026）----
# L = (1/HC) * sum |e| * w_asym * w_peak
#   w_asym = 1 + (lambda_u - 1) * 1[e < 0]
#   w_peak = 1 + (lambda_p - 1) * 1[y >= tau * y_max]
LAMBDA_U = 2.0               # 低估惩罚倍数（论文建议保守起点 2）
LAMBDA_P = 2.0               # 峰值区域权重
TAU = 0.9                    # 峰值区域判定比例
# 加权绝对误差与分位数损失等价：q = lambda_u / (1 + lambda_u)
QUANTILE = LAMBDA_U / (1.0 + LAMBDA_U)
PEAK_WINDOW = 12             # 计算 y_max 的局部窗口：t +/- 12 h（训练期内部）

# ---- BiLSTM ----
WIN = 12                     # 前后各 12 小时辅助特征窗口
HIDDEN = 24                  # 每个方向 24 个单元
DROPOUT = 0.1
EPOCHS = 30
BATCH = 512
LR = 1e-3
PATIENCE = 5                 # 验证集早停

# ---- 树模型（scikit-learn HistGradientBoostingRegressor）----
HGB_PARAMS = dict(
    max_iter=300,
    learning_rate=0.06,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
)

# ---- 辅助变量通道（每小时的截面特征，共 16 通道）----
AUX_FEATURES = [
    "PM10", "SO2", "NO2", "CO", "O3",          # 其他污染物（5）
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM",    # 气象（5）
    "wd_sin", "wd_cos",                        # 风向（2）
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",  # 时间编码（4）
]

# 输出文件（沿用旧名，供 step4 时代脚本使用）
RESULT_RAW = OUT_DATA / "results_raw.csv"        # 逐缺口逐方法
RESULT_SUM = OUT_DATA / "results_summary.csv"    # 机制 x 长度 x 方法
