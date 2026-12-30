# 环境污染峰值数据缺失的恢复：模型比较与损失优化

> 以 APAL（Asymmetric Peak-Aware Loss）损失改进直方图梯度提升树的实验研究

课程大作业项目。用北京奥体中心站 2013–2017 年的逐小时 PM2.5 做**连续成段缺失**的插补，
评价目标是**被遮住的污染峰值恢复得准不准**，而不是平均误差。

---

## 一句话结论

在同一批测试缺口上，**只改训练目标**（把平方损失换成 APAL 加权绝对损失）、模型与输入都不变，
峰值幅度误差下降 **4.5%–14.6%**（3/6/12/24 h 四档），且逐小时 MAE 同步改善；
24 h 档的配对差为 **−5.48 μg/m³**（95% CI [−10.12, −1.01]）。

---

## 研究问题

监测站停测造成的是**连续成段**缺失，而被遮住的往往是污染峰值。
既有插补研究用**随机散点缺失 + 平均误差（MAE）**评价，测不出峰值是否被恢复：
散点缺失下峰值点左右邻点都在、插值即可猜对，非对称惩罚也失去作用对象。
本项目改用**成段缺口 + 峰值幅度误差**作为协议。

| 项 | 设定 |
|---|---|
| 任务 | 事后修复 / 离线重建（可用缺口两端已观测信息） |
| 数据 | UCI *Beijing Multi-Site Air Quality*（ID 501），奥体中心，35,064 小时 |
| 切分 | 训练 2013-03—2015-12 / 验证 2016-01—06 / 测试 2016-07—2017-02 |
| 缺口 | 3 / 6 / 12 / 24 小时连续成段；峰值居中（压力测试）与随机连续（主实验） |
| 规模 | 每机制每档 5 种子 × 30 块 = 150 块，逐块评分 |
| 主指标 | 峰值幅度误差 = \|缺口内估计最大值 − 真值最大值\|（μg/m³） |
| 高值阈值 | 190 μg/m³ = 训练期 PM2.5 第 90 百分位（研究阈值，非国家标准） |

---

## 结果（峰值居中缺口，峰值幅度误差 μg/m³，越小越好）

| 缺口 | BiLSTM 对称 Huber | BiLSTM 非对称 Huber | HGB | **HGB+APAL** |
|---:|---:|---:|---:|---:|
| 3 h | 26.32 | 22.92 | 21.05 | **20.11** |
| 6 h | 27.38 | 23.46 | 23.64 | **21.43** |
| 12 h | 30.23 | **27.01** | 30.53 | 27.06 |
| 24 h | 41.70 | 38.00 | 37.36 | **31.89** |

对照组：同样只用训练期拟合时，HGB+APAL 优于 MICE（24.28 vs 38.90 @3 h；30.35 vs 45.80 @24 h）。
若让 MICE 用测试期同期拟合（信息条件更好），短缺口可反超 —— 见 `experiments/12_结果整理稿.md`。

消融（24 h，峰值居中）：仅 MAE 39.66 → 加低估加权 32.07 → 再加峰值加权 31.89，
说明**收益主要来自低估方向加权**，峰值加权的额外收益在奥体中心站不显著（−0.18，区间含 0）。

---

## 仓库结构

```
.
├─ code/            与实验直接对应的可运行代码（自包含：脚本 + 数据 + 输出）
│  ├─ README.md     ★ 每一页 PPT / 每个数字对应哪个脚本，看这里
│  ├─ config.py     全部参数：切分、缺口、APAL 超参、树超参、路径
│  ├─ step0_trend_check.py / step1_data_check.py     数据与缺失检查
│  ├─ step2_masks.py / step3_models.py / metrics.py  抽样、模型、指标
│  ├─ fair_lstm.py / run_compare.py                  22 通道特征、非对称 BiLSTM
│  ├─ run_final3.py                                  1-SE 选参 + 主实验
│  ├─ run_apal_decomp.py / paired_decomp.py          APAL 分解与配对检验
│  ├─ run_classic_blockgap.py                        经典插补对照（Mean/Median/kNNI/MICE）
│  ├─ make_aoti_table.py                             合并出表出图
│  ├─ run_all.py                                     一键复现
│  ├─ 数据/                                          3 站原始 CSV（只读）+ 旧版 B 层结果
│  └─ 输出/                                          运行结果（已预置，可直接重跑下游脚本）
├─ experiments/     实验记录：方案、损失推导、选参与分解结果、过程说明
│  ├─ 实验记录说明.md   ★ 这些文件各是什么
│  └─ AI使用记录.md     用了哪些工具、关键指令、怎么改与怎么查
├─ docs/            项目报告（md + pdf）、展示 PPT、交互看板、图表、文献清单与精读卡
├─ requirements.txt
├─ .gitignore
└─ 上传说明.md      上传范围、未上传的内容、如何推送到 GitHub
```

---

## 怎么跑

```bash
cd code
pip install -r ../requirements.txt

python step1_data_check.py        # 数据检查（几秒）
python run_final3.py --rule 1se   # 主实验（三站；只跑奥体加 --stations Aotizhongxin）
python run_apal_decomp.py         # APAL 分解 A/B/C/D
python paired_decomp.py           # 分解的配对检验
python make_aoti_table.py         # 四方法表 + 两张主图
python run_classic_blockgap.py --fit-on train   # 经典方法（训练期拟合）
```

或者 `python run_all.py`（全量约 20–40 分钟，CPU 即可；`--quick` 冒烟，`--skip-heavy` 跳过 BiLSTM）。

环境：Python 3.13 / numpy 2.3 / pandas 2.3 / scikit-learn 1.7 / torch 2.13 / matplotlib 3.10（CPU）。

**可复现性**：划分、缺口抽样、树模型都固定随机种子；`code/输出/` 里预置了当时跑出的结果，
所以像 `make_aoti_table.py`、`paired_decomp.py` 这种"读结果再出表"的脚本可以立刻跑。
从零复现请先清空 `code/输出/` 再 `python run_all.py`。

---

## 数据来源与许可

- 数据集：UCI Machine Learning Repository, *Beijing Multi-Site Air Quality Data Set*（ID 501）
  <https://archive.ics.uci.edu/dataset/501/beijing>
- 仓库内 `code/数据/原始站点CSV/` 放了主实验用到的 3 个站（奥体中心、万柳、怀柔）的原始 CSV，
  **未做任何修改**；其余 9 站可从上面的链接下载。
- 数据原有许可为 CC BY 4.0（以 UCI 页面为准）。论文原文 PDF 因版权原因**未放入**本仓库，
  只在 `docs/参考文献清单.md` 里给出出处与链接。

## 引用

若用到本项目的代码或结果，请引用（并同时引用原始数据与方法来源）：

```
张鑫煜, 李鹏. 环境污染峰值数据缺失的恢复：模型比较与损失优化（课程大作业），2026.
```

方法来源：
- Otálvaro & Meneses Velosa. *Atmosphere* **2026**, 17(9), 871（BiLSTM + 非对称 Huber）
- Ke et al. LightGBM. *NeurIPS* **2017**（梯度提升树）
- Hari et al. Asymmetric Peak-Aware Loss. *arXiv:2607.14871* **2026**（APAL）
- Hua et al. The impact of data imputation on air quality prediction. *PLOS ONE* **2024**（插补基准）

## 已知边界

- 单站点（奥体中心）、单城市、单一污染物；三站对比（万柳 +1.34、怀柔 +3.70、奥体 −3.02）属过程材料，
  **未**作为最终结论。
- **未**与深度插补网络（SAITS、BRITS 等）对比。
- 150 块来自 5 个种子且窗口可跨种子重叠，不构成 150 个独立样本（统计用按起始日期聚类的 bootstrap）。
- APAL 超参直接采用原文推荐值（λu=2、λp=2、τ=0.9），未做重调。
- 峰值居中缺口**用测试期真值挑选窗口**，仅作离线压力测试，不代表部署时能定位峰值。
- 随机散点协议是早期探索、**已弃用**，记录见 `experiments/14_已弃用_散点协议_结果说明.md`。

## 致谢与说明

本项目为课程大作业，使用了 AI 辅助编程与分析工具，过程记录见 `experiments/AI使用记录.md`
（包含工具、关键指令、我们如何否决与修正 AI 的建议、以及如何核对结果）。
