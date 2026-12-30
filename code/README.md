# 代码｜展示 PPT 里用到的实验

本目录是**项目全部可运行代码**，下面对应展示 PPT《演示PPT_张鑫煜_李鹏.pptx》的每一页：

- 模型、损失、缺口抽样、选参规则、指标、随机种子都与最终结果一致；
- 路径全部写成相对本目录，**整个文件夹可以拷到任何位置直接跑**；
- 新增两个脚本：`paired_decomp.py`（PPT 第 14 页的配对检验，原先是现算的、没落成文件）和 `run_all.py`（按顺序跑全部）。

---

## 1. PPT 每一页用的是哪段代码

| PPT 页 | 这页在讲什么 | 数字/图从哪来 | 对应脚本 | 要看的结果文件 |
|---|---|---|---|---|
| 1 | 封面 | — | — | — |
| 2 | 研究问题（散点协议不适合峰值） | 文献 + 协议论证 | `step2_masks.py`、`config.py` | `04_实验过程/实验方案_v2.md` |
| 3 | 数据：35,064 条、三段切分、缺失率、趋势图 | 缺失统计 / 趋势图 | **`step1_data_check.py`**、**`step0_trend_check.py`** | `输出/01_数据检查/` |
| 4 | 缺口区间：3/6/12/24 h、5 种子 × 30 块 = 150、两种机制 | 抽样与评分口径 | `step2_masks.py`（`sample_peak_blocks` / `sample_random_blocks`）、`metrics.py` | `输出/01_数据检查/01_可用缺口计数.csv` |
| 5 | 方法：BiLSTM / HGB / HGB+APAL；16 → 22 个特征 | 特征与模型 | `step3_models.py`（16 通道 `build_features`）、`fair_lstm.py`（22 通道 `FeatureBuilder`） | — |
| 6 | 损失函数比较（5 种损失，24 h 峰值居中） | 37.36 / 39.66 / 41.70 / 38.00 / 31.89 | **`run_final3.py`**（HGB 均方、BiLSTM 对称）+ **`run_apal_decomp.py`**（HGB 绝对损失 `base_abs`、APAL `apal_w2_t90`）+ **`run_compare.py`**（BiLSTM 非对称 α=1.5） | `输出/04_四方法对比/`、`输出/05_APAL分解/` |
| 7 | APAL 损失公式与三个参数 | λu=2、λp=2、τ=0.9 | `step3_models.peak_sample_weights`、`config.py`、`APAL损失推导与实现.md` | — |
| 8 | 实现：分位数损失 q=2/3 + 样本权重；掩码训练；1-SE 选参；聚类 bootstrap | 怎么落地 | `step3_models.TreeModel`、`run_final3.py`（`pick` / `paired_ci`） | `输出/02_主实验/选参日志.csv`、`配对区间_三站.csv` |
| 9 | **主表**：四方法峰值幅度误差，APAL 相对 HGB 降 4.5%–14.6% | 26.32 / 22.92 / 21.05 / 20.11 … | **`make_aoti_table.py`**（合并 3 方法 + 非对称 BiLSTM） | `输出/04_四方法对比/奥体中心_四方法对比.md` |
| 10 | 随机连续缺口（主实验）+ 配对检验 | 9.39 / 12.44 / 15.47 / 18.44；24 h −5.48 [−10.12,−1.01] | `make_aoti_table.py`（图）、`run_final3.py`（`配对区间.csv`） | `输出/04_四方法对比/图_奥体中心_随机缺口.png`、`输出/02_主实验/奥体中心/配对区间.csv` |
| 11 | 压力试验：缺口越长越难 | 37.36 → 31.89；12 h 两种非对称近乎持平 | `make_aoti_table.py` | `输出/04_四方法对比/图_奥体中心_峰值缺口.png` |
| 12 | **消融**（峰值居中）：A 仅 MAE / B +低估加权 / C +峰值加权 / D 完整 APAL | 20.51/23.35/33.62/39.66 … | **`run_apal_decomp.py`** | `输出/05_APAL分解/分解_扫参.csv`、`表_分解与扫参.md` |
| 13 | 消融（随机连续）+ "B 与 D 四档区间均含零" | 9.66/9.15/9.33/9.39 … | `run_apal_decomp.py` + **`paired_decomp.py`** | 同上 + `输出/05_APAL分解/配对检验_分解.csv` |
| 14 | 24 h 配对比较（B−A、C−A、D−C、D−B、D−A） | −7.59 [−12.37,−3.34] 等 5 行 | **`paired_decomp.py`** | `输出/05_APAL分解/表_配对检验_分解.md` |
| 15 | 经典方法对照（Mean / KNNI / MICE） | 210.90 / 43.77 / 38.90 / 28.44 / 24.28；同期拟合 27.75 / 34.46 | **`run_classic_blockgap.py`** | `输出/06_经典方法对照/` |
| 16 | 结论与边界 | 汇总上面各页 | — | — |

> 第 9 页"BiLSTM 非对称"那一列来自 `run_compare.py`（α=1.5、22 通道、掩码训练、60 轮）；
> 第 9 页的"BiLSTM 对称 / HGB / HGB+APAL"三列来自 `run_final3.py --rule 1se`。
> `make_aoti_table.py` 按 (机制, 长度, 种子, 块号) 把两者**逐块对齐**后再出表出图。

---

## 2. 目录结构

```
代码/
├─ README.md                 ← 你在这里
├─ requirements.txt
├─ run_all.py                一键按顺序跑完（新增）
├─ config.py                 全部参数：切分、缺口、APAL 超参、树超参、路径
├─ metrics.py                指标定义（peak_max_abs 主指标、MAE、有符号偏差、峰值时间误差…）
├─ step0_trend_check.py      多站 PM2.5 趋势与高值统计              → 输出/01_数据检查/
├─ step1_data_check.py       缺失统计、自然缺失段分布、可用缺口计数  → 输出/01_数据检查/
├─ step2_masks.py            缺口抽样（peak / random 两种机制）
├─ step3_models.py           BiLSTM 与树模型、APAL 峰值样本权重 peak_sample_weights
├─ fair_lstm.py              22 通道 FeatureBuilder、FairBiLSTM（非对称 Huber α）
├─ run_compare.py            公平对比：非对称 BiLSTM + 22 通道树            → 输出/03_公平对比/
├─ run_final3.py             主实验：1-SE 选参 + BiLSTM对称/HGB/APAL        → 输出/02_主实验/
├─ make_aoti_table.py        合并四方法出表出图 + 配对区间                  → 输出/04_四方法对比/
├─ run_apal_decomp.py        APAL 分解与扫参（A/B/C/D）                     → 输出/05_APAL分解/
├─ paired_decomp.py          APAL 分解的配对检验（新增，对应 PPT 第 13、14 页）
├─ run_classic_blockgap.py   经典插补对照（Mean/Median/kNNI/MICE）          → 输出/06_经典方法对照/
├─ 数据/
│   ├─ 原始站点CSV/          奥体中心、万柳、怀柔 3 站原始 CSV（只读，未修改）
│   └─ results_raw_16ch.csv  B 层（16 通道原配置）逐缺口结果，来自上一轮主实验
└─ 输出/                     运行结果（**已预置**目录中自带的产物，见下）
```

**输出/** 里预置了当时的运行结果，所以像 `make_aoti_table.py`、`paired_decomp.py`
这种"读结果再出表出图"的脚本可以**立刻跑**；要**从零复现**就删掉 `输出/` 再跑 `run_all.py`。

---

## 3. 怎么跑

```powershell
cd E:\study_y1\大模型计算基础\项目报告\代码

python step1_data_check.py             # 数据检查（几秒）
python run_apal_decomp.py              # 消融 A/B/C/D（只有树，几分钟）
python paired_decomp.py                # 第 13、14 页的配对检验（几十秒）
python run_compare.py                  # 非对称 BiLSTM（BiLSTM 训练，十几分钟）
python run_final3.py --rule 1se        # 主实验（三站；只想跑奥体加 --stations Aotizhongxin）
python make_aoti_table.py              # 四方法表 + 两张主图
python run_classic_blockgap.py --fit-on train   # 经典方法（训练期拟合）
python run_classic_blockgap.py --fit-on test    # 经典方法（同期拟合）
```

或者一条命令：

```powershell
python run_all.py              # 全量，约 20–40 分钟（CPU）
python run_all.py --quick      # 冒烟，只跑小规模，数字不可用于报告
python run_all.py --skip-heavy # 跳过 BiLSTM 训练
```

**本次整理时实际验证过的**（都在 2026-12-30 于本目录跑通）：
`step1_data_check.py`（数字与报告第三章一致）、`step0_trend_check.py`、
`paired_decomp.py`（复现 PPT 第 14 页 5 行配对差，逐位一致）、
`make_aoti_table.py`（复现第 9 页主表与第 10 页四个数）、
`run_compare.py --quick`、`run_final3.py --quick --stations Aotizhongxin`、`run_classic_blockgap.py --fit-on train`。

依赖见 `requirements.txt`：`numpy pandas scikit-learn torch matplotlib`（CPU 即可，无需 GPU）。

**两处小差异（如实记录）**

1. `step0_trend_check.py` 原来读**12 个站**的 CSV（PPT 第 3 页的图是 12 站口径）。
   本目录只放了主实验用到的 3 站；把其余 9 站 CSV 放进 `数据/原始站点CSV/` 即可完全一致，
   否则跑出来是 3 站图（图标题已改成"各站平均"，不会写着 12 站）。
2. `run_final3.py` 原本固定跑三站；这里加了 `--stations` 与 `--quick` 两个**只是方便调试**的参数，
   默认行为不变（三站、1-SE、60 轮）。

---

## 4. 这次没有放进来的脚本

| 脚本 | 为什么没放 |
|---|---|
| `run_scatter_protocol.py`、`plot_scatter.py` | 散点缺失协议，只用于流程与趋势核对，**已从最终结果里移除**，PPT 没用到 |
| `run_final.py` | `run_final3.py` 的前一版（只到"最终实验"阶段），已被取代 |
| `step4_run_experiments.py`、`step5_report.py` | 早期 16 通道主实验；PPT 没用它的表图（它的逐缺口结果以 `数据/results_raw_16ch.csv` 形式保留，供 `run_compare.py` 拼 B 层用） |
| `diag_transductive_trees.py` | 报告 7.3 节用的诊断（同期拟合的树），PPT 没有 |
| `run_apal_decomp.py` 里的扫参网格 | 代码在，但 λu/λp/τ 的**扫参结果**不是 PPT 主体（PPT 只讲 A/B/C/D 四种配置） |

这些脚本随课程提交包保留，**未放入本仓库**（散点协议的逐次明细、三站对比的逐缺口明细也只在课程提交包里）。

---

## 5. 与仓库其他目录的对应

| 本目录 | 仓库里对应位置 |
|---|---|
| `输出/01_数据检查/` | `docs/图表/00_PM25趋势.png`、`docs/图表/01_PM25_曲线.png`；数值见 `docs/项目报告.md` 第三章 |
| `输出/02_主实验/奥体中心/` | 结论写进根目录 `README.md`；三站过程结果见 `experiments/08`、`09` |
| `输出/04_四方法对比/` | `docs/图表/图_奥体中心_*.png`；表被 `docs/项目报告.md`、PPT 第 9–11 页引用 |
| `输出/05_APAL分解/` | `experiments/10_APAL分解_结果解读.md`、`experiments/11_APAL分解_表.md` |
| `输出/06_经典方法对照/` | `docs/项目报告.md` 5.6 节那张经典方法对比表 |
