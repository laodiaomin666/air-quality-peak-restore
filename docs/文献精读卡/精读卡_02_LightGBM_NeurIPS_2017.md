# 精读卡 C2 · LightGBM（NeurIPS 2017）

## 书目

Ke, G.; Meng, Q.; Finley, T.; Wang, T.; Chen, W.; Ma, W.; Ye, Q.; Liu, T.-Y.  
*LightGBM: A Highly Efficient Gradient Boosting Decision Tree.*  
**Advances in Neural Information Processing Systems 30 (NeurIPS 2017), pp. 3146–3154.**

## 一句话

用**直方图分箱 + 叶子生长 + GOSS + EFB** 把 GBDT 的训练速度和内存降下来，  
精度基本不损失；它不是“更好的模型”，而是“同样模型的高效实现”。

## 研究问题

GBDT 的训练代价主要花在“为每个特征找最优切分点”上：预排序算法复杂度 O(#data×#feature)。  
在**大数据 + 高维稀疏**场景下，这个代价不可接受。能否在不损失精度的前提下加速？

## 方法要点（四件事，按顺序）

1. **直方图算法**：把连续特征分箱，构建特征直方图，  
   直方图构建 O(#data×#feature)、切分查找 O(#bin×#feature)，而 #bin ≪ #data  
   → 直方图构建成为主要开销，但总体远低于预排序。
2. **叶子生长（leaf-wise）**：每次只分裂增益最大的叶子，同叶数下比 level-wise 精度更高，  
   代价是更容易过拟合（需限制 `max_depth` / `num_leaves`）。  
   —— 我们在 sklearn 里对应 `max_leaf_nodes=31`。
3. **GOSS（Gradient-based One-Side Sampling）**：梯度大的样本更重要，  
   保留全部大梯度实例 + 对小梯度实例随机采样（并乘一个常数放大系数以保持增益无偏）。
4. **EFB（Exclusive Feature Bundling）**：把互斥的稀疏特征（如 one-hot）捆绑成更少的稠密特征，  
   把直方图构建复杂度从 O(#data×#feature) 降到 O(#data×#bundle)。

## 主要结果（数字）

- 与优化过的 `lgb_baseline`（同实现但不含 GOSS/EFB）相比，LightGBM 在多个大数据集上  
  加速 **21×、6×、1.6× …**；在剩余数据集上也都更快，最高 **9×**。
- 单独 GOSS 就能带来接近 **2×** 加速（只用 10%–20% 的数据）。
- 精度：在 LETOR 等数据集上，GOSS 与 EFB **都没有明显掉点**；  
  同等采样率下 GOSS 精度**优于**随机采样（SGB）。

## 局限

- 速度优势主要在大数据/高维稀疏场景；**小数据上差异很小**。  
  → 我们的训练集约 24,000 行、16 个特征，属于“小数据”，  
  所以选直方图树**不是**为了速度，而是为了“稳健的低维非线性参照”。
- GOSS 的采样比 a、b 是超参；EFB 依赖稀疏性假设。
- 论文不涉及时间序列结构：GBDT 本身**不看时间顺序**，时间信息必须显式做成特征。

## 与本项目的关系

**借来的**：

1. “直方图 + 叶子生长的梯度提升树”作为**对比方法**的方法学出处。
2. **分箱**这件事对我们的缺失值处理很关键：`HistGradientBoostingRegressor` **原生支持 NaN**，  
   辅助变量缺失不需要填补，也不需要额外构造缺失指示通道  
   → 这是树模型相对 BiLSTM（必须中位数填补）的一个真实优势，报告里值得写一句。
3. 论文的“加速不损精度”思路，对应我们做“只换损失、不动容量”的严格对照。

**必须说清的**：

1. **本实验跑的不是 LightGBM**，是 scikit-learn 的 `HistGradientBoostingRegressor`：
   - 相同点：直方图分箱、叶子生长、支持 NaN、支持样本权重；
   - 不同点：没有 GOSS/EFB，不支持自定义目标函数（所以我们才要把 APAL 化成分位数损失）。
   - **官方的原话可以引**：sklearn 文档在 `HistGradientBoostingRegressor` 的说明里写着
     “This implementation is inspired by **LightGBM**”（并标注 `versionadded:: 0.21`）。
     所以两者是“同一思路的两个实现”，不是同一个东西。
2. 因此引用 C2 只能写“方法来源/理论背景”，**不能**写“使用 LightGBM 实现”。
3. 为什么要用 GOSS/EFB 增益有限的定量理由：论文 Table 2 里，
   即便是 **200 万样本 × 136 特征的稠密数据集 LETOR**，相对同实现的加速也只有 **1.6x**；
   本实验训练集是 **24,132 × 16**（小两个数量级），直方图每轮构建量约 3.9×10⁵ 次单元格操作，
   加速收益可忽略 —— 而实测 HGB 拟合只用 2.8 秒（`输出/fit_cost.csv`）。
4. 如果要真正用 LightGBM 再跑一组（可选扩展），`objective="quantile"` + `alpha=2/3`  
   也能直接实现我们的 APAL 树，可作为**实现层面的稳健性检查**。

## 可引用的句子（报告用）

> 梯度提升树通过直方图分箱与逐轮拟合残差获得对低维表格特征稳健的非线性拟合能力，  
> 且天然支持缺失值（Ke et al., NeurIPS 2017）。

## 答辩预判问题 + 答案

**Q：为什么不用 LightGBM 而用 sklearn？**  
A：本项目数据量只有 2.4 万行、16 个特征，处于小数据区间，LightGBM 的 GOSS/EFB 加速优势  
不明显；选择 sklearn 的直方图实现是为了**少一个依赖、结果可复现**，  
并且它的 `loss="quantile"` 恰好能严格等价实现 APAL 的加权绝对误差。  
若要检验实现稳健性，可以再用真正的 LightGBM（`objective="quantile", alpha=2/3`）跑一组对照。
