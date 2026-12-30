# 三方法原理 · 中英对照

> 用途：报告“实验原理”一节 + 答辩备查。  
> 排列方式：**每段先中文（译），后英文（原文）**，英文全部摘自对应来源，未改写。  
> 原文来自本包 PDF 的文本抽取，公式为纯文本写法；译文由 AI 完成，术语采用本项目叫法，  
> 引用前建议对照 PDF 原版再核一遍。

---

## 0. 三种方法各自的“原理出处”

| 方法                                | 原理出处在哪                                                                                                                                                        | 有没有正式论文 |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| **HGB**（直方图梯度提升树，scikit-learn 实现） | **没有论文**。出处是 scikit-learn 官方文档（`HistGradientBoostingRegressor` 的 docstring + User Guide）。其**算法原理**来自 LightGBM 论文 §2.1 的直方图算法                                  | ❌ 无     |
| **LightGBM**                      | Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, **NeurIPS 2017**（本包 `01_文献/核心文献/02_LightGBM_NeurIPS_2017.pdf`）                     | ✅ 有     |
| **APAL**                          | Hari et al., *Asymmetric Peak-Aware Loss for Peak-Critical Time Series Forecasting*, **arXiv:2607.14871**, §3.3（本包 `01_文献/核心文献/03_APAL_arXiv_2607.14871.pdf`） | ⚠ 预印本   |

**一句话关系**：HGB 就是 LightGBM 的“骨架”（直方图 + 叶子生长），去掉了两个加速模块；  
APAL 是挂在两者之上的**训练目标**，与模型结构无关。

```
直方图 GBDT 的骨架（LightGBM §2.1）
        │
        ├── scikit-learn 的 HGB：只保留骨架（无 GOSS / 无 EFB）
        │        └── 平方损失 → 普通树   |   APAL 加权绝对损失 → APAL 树
        │
        └── LightGBM 本体：骨架 + GOSS（少用样本）+ EFB（少用特征）
```

---

# 一、HGB（直方图梯度提升树）

## 1.1 它比传统梯度提升树快在哪

**中**：对于大数据集（样本数 ≥ 10 000），这个估计器比 `GradientBoostingRegressor` 快得多。

**EN**（scikit-learn `HistGradientBoostingRegressor` docstring）：

> This estimator is much faster than :class:`GradientBoostingRegressor` for big datasets (n_samples >= 10 000).

## 1.2 它怎么处理缺失值（这是本项目用它而不给 BiLSTM 做填补的原因）

**中**：这个估计器原生支持缺失值（NaN）。训练时，树在每一个切分点处学习“含缺失值的样本应该进入左子节点还是右子节点”，依据是这么做能带来多大的增益。预测时，含缺失值的样本就按学到的方向进入相应子节点。如果某个特征在训练时从未出现过缺失值，那么该特征上的缺失样本会被分配到样本数较多的那一侧子节点。

**EN**：

> This estimator has native support for missing values (NaNs). During training, the tree grower learns at each split point whether samples with missing values should go to the left or right child, based on the potential gain. When predicting, samples with missing values are assigned to the left or right child consequently. If no missing values were encountered for a given feature during training, then samples with missing values are mapped to whichever child has the most samples.

## 1.3 它与 LightGBM 的关系（引用纪律的关键）

**中**：本实现受 LightGBM 启发。（该估计器自 scikit-learn 0.21 起加入。）

**EN**：

> This implementation is inspired by `LightGBM <https://github.com/Microsoft/LightGBM>`_. Read more in the :ref:`User Guide <histogram_based_gradient_boosting>`. .. versionadded:: 0.21

**中**：可用损失函数只限于五个：平方误差、绝对误差、Gamma、Poisson、分位数；分箱上限由 `max_bins` 控制（默认 255）。

**EN**：

> loss : {'squared_error', 'absolute_error', 'gamma', 'poisson', 'quantile'}, default='squared_error'

> max_bins : int, default=255

## 1.4 直方图分箱的原理（引自 LightGBM §2.1）

见下一节 2.1–2.4——**HGB 与 LightGBM 共享同一套分箱原理**，差别只在 LightGBM 多了两个加速模块。

---

# 二、LightGBM

## 2.1 GBDT 是什么、慢在哪

**中**：GBDT 是决策树的集成模型，这些树是**按顺序**训练的。在每一轮迭代中，GBDT 通过拟合负梯度（也就是残差）来学习一棵决策树。GBDT 的主要开销在于学习决策树，而学习决策树中最耗时的部分是**寻找最优切分点**。

**EN**（§2.1）：

> GBDT is an ensemble model of decision trees, which are trained in sequence [1]. In each iteration, GBDT learns the decision trees by fitting the negative gradients (also known as residual errors). The main cost in GBDT lies in learning the decision trees, and the most time-consuming part in learning a decision tree is to find the best split points.

## 2.2 两种找切分点的算法

**中**：最常见的方法之一是**预排序算法**：它在排好序的特征值上枚举所有可能的切分点。这个算法简单，且能找到最优切分点，但**训练速度和内存消耗都很差**。

**EN**：

> One of the most popular algorithms to find split points is the pre-sorted algorithm [8, 9], which enumerates all possible split points on the pre-sorted feature values. This algorithm is simple and can find the optimal split points, however, it is inefficient in both training speed and memory consumption.

## 2.3 直方图算法（HGB 与 LightGBM 共用的骨架）

**中**：另一种常用方法是**直方图算法**。它不在排好序的特征值上寻找切分点，而是把连续的特征值**装进离散的桶（bin）**，并在训练时用这些桶构建特征直方图。

**EN**：

> Another popular algorithm is the histogram-based algorithm [10, 11, 12], as shown in Alg. 1. Instead of finding the split points on the sorted feature values, histogram-based algorithm buckets continuous feature values into discrete bins and uses these bins to construct feature histograms during training.

## 2.4 复杂度：为什么“分箱”能把训练变快

**中**：直方图算法基于特征直方图来寻找最优切分点。它的代价是：**构建直方图**为 O(#data × #feature)，**查找切分点**为 O(#bin × #feature)。由于 #bin（桶数）通常远小于 #data（样本数），所以**瓶颈在直方图构建**。因此，只要能减少样本数 #data 或特征数 #feature，就能显著加快 GBDT 的训练——这正是全文两个技巧的出发点。

**EN**：

> As shown in Alg. 1, the histogram-based algorithm finds the best split points based on the feature histograms. It costs O(#data × #feature) for histogram building and O(#bin × #feature) for split point finding. Since #bin is usually much smaller than #data, histogram building will dominate the computational complexity. If we can reduce #data or #feature, we will be able to substantially speed up the training of GBDT.

## 2.5 技巧一：GOSS（少用样本）——本项目**没有使用**

**中**：GOSS 保留**所有大梯度**的样本，只对**小梯度**样本做随机采样。为了补偿对数据分布的影响，在计算信息增益时，GOSS 给这些小梯度样本乘上一个**常数放大系数**。

**EN**（§3.1）：

> GOSS keeps all the instances with large gradients and performs random sampling on the instances with small gradients. In order to compensate the influence to the data distribution, when computing the information gain, GOSS introduces a constant multiplier for the data instances with small gradients (see Alg. 2).

**中**：具体做法是：先按梯度绝对值对样本排序，选出前 a×100% 的样本；再从剩下的样本里随机抽 b×100%；然后在计算信息增益时，给抽中的小梯度样本乘上常数 (1−a)/b。

**EN**：

> Specifically, GOSS firstly sorts the data instances according to the absolute value of their gradients and selects the top a × 100% instances. Then it randomly samples b × 100% instances from the rest of the data. After that, GOSS amplifies the sampled data with small gradients by a constant (1−a)/b when calculating the information gain. By doing so, we put more focus on the under-trained instances without changing the original data distribution by much.

## 2.6 技巧二：EFB（少用特征）——本项目**没有使用**

**中**：高维数据通常非常稀疏。在稀疏特征空间中，许多特征是（几乎）**互斥**的，即它们极少同时取非零值。我们可以安全地把这些互斥特征**捆绑**成一个特征。通过一个精心设计的特征扫描算法，从捆绑后的特征上可以构建出与原来**完全相同的特征直方图**。这样一来，直方图构建的复杂度就从 O(#data × #feature) 变成 O(#data × #bundle)，而 #bundle 远小于 #feature。

**EN**（§4）：

> High-dimensional data are usually very sparse. The sparsity of the feature space provides us a possibility of designing a nearly lossless approach to reduce the number of features. Specifically, in a sparse feature space, many features are mutually exclusive, i.e., they never take nonzero values simultaneously. We can safely bundle exclusive features into a single feature (which we call an exclusive feature bundle). By a carefully designed feature scanning algorithm, we can build the same feature histograms from the feature bundles as those from individual features. In this way, the complexity of histogram building changes from O(#data × #feature) to O(#data × #bundle), while #bundle << #feature.

## 2.7 为什么本项目用 HGB 而不用 LightGBM

**中**（本项目说明，非原文）：GOSS 与 EFB 的收益来自特征数与样本数达百万量级的场景；本实验训练集只有 24,132 小时 × 22 通道，加速收益可忽略，且 sklearn 实现**零额外依赖、原生支持 NaN、提供分位数损失**，足以严格实现 APAL。

---

# 三、APAL（非对称峰值感知损失）

## 3.1 它的构造思路：两个相乘的项

**中**：沿着 2.2 节的动机，我们把 APAL 提出为一个用于**点预测的加权目标函数**，包含两个**相乘**的项：一个**非对称项**（惩罚低估）和一个**峰值强调项**（给高幅度区域加权）。

**EN**（§3.3）：

> Building on the motivation in Section 2.2, we present APAL as a weighted point-forecast objective with two multiplicative terms: an asymmetric term penalizing under-predictions and a peak-emphasis term upweighting high-magnitude regions.

## 3.2 非对称项：低估要付更多代价

**中**：我们用乘性方式给低估加权：

**EN**：

> **Asymmetric under-prediction penalty.** We upweight under-predictions multiplicatively:

```
w_asym(h,c) = 1 + (λu − 1) · I[e(h,c) < 0]            (1)
```

**中**：其中 e = ŷ − y（误差），λu ≥ 1 控制惩罚强度。

**EN**：

> where λu ≥ 1 controls the strength of the penalty.

## 3.3 峰值项：只在“高峰区”加重

**中**：对每一个训练样本和每一个通道，我们定义**视野内真值最大值** y_max = max_h y_h，并把**超过该最大值某个比例 τ ∈ (0,1) 的位置**标记为峰值区：

**EN**：

> **Peak-region emphasis.** For each training sample and channel, we define the within-horizon ground-truth maximum y_max_c = max_h y_h,c and mark peak regions as values exceeding a fraction τ ∈ (0, 1) of this maximum:

```
w_peak(h,c) = 1 + (λp − 1) · I[y(h,c) ≥ τ · y_max(c)]   (2)
```

**中**：其中 λp ≥ 1 控制峰值强调的强度。**按每个窗口归一化**使得这个掩码能自适应不同的通道，并保证即使在平坦窗口里也至少有一个点被强调。

**EN**：

> where λp ≥ 1 controls peak emphasis. Per-window normalisation makes the mask adaptive across heterogeneous channels and ensures at least one point is emphasised even in flat windows.

## 3.4 最终目标函数

**中**：APAL 是**在视野与通道上取平均的加权绝对误差**：

**EN**：

> **Final objective.** APAL is the weighted absolute error averaged over the horizon and channels:

```
L_APAL(Ŷ, Y) = (1/HC) · Σ_h Σ_c |e(h,c)| · w_asym(h,c) · w_peak(h,c)   (3)
```

## 3.5 特例与解释（**这是理解“为什么要这么设计”最重要的一段**）

**中**：当 λu = λp = 1 时，APAL **退化为 MAE**。增大 λu 就编码了非对称的业务风险：低估的权重是 λu，而高估的权重保持为 1，从而**把模型偏置向上**，以避免更重的惩罚。增大 λp 则把学习信号集中到峰值区域，**减少峰值被抹平**。由于 w_peak 只依赖真值，APAL 是一个**即插即用（drop-in）**&#x7684;目标函数。

**EN**：

> **Special cases and interpretation.** When λu = λp = 1, APAL reduces to MAE. Increasing λu encodes asymmetric operational risk by giving under-predictions weight λu while over-predictions retain weight 1, biasing the model upward to avoid the heavier penalty. Increasing λp concentrates the learning signal on peak regions and reduces peak smoothing. Since w_peak depends only on ground truth, APAL is a drop-in objective. The indicator-based weights are piecewise constant and yield well-defined subgradients almost everywhere, sufficient for standard first-order optimisation. We use weighted absolute error to retain stable gradients on large-magnitude targets and to avoid disproportionate sensitivity to outliers under squared error.

**中**：为什么基础误差用绝对值而不是平方？原文的解释是：**加权绝对误差能在大幅值目标上保持稳定的梯度，并避免平方误差下对离群点的过度敏感**。把 APAL 与平方误差结合会过度放大大稀有样本、导致优化不稳，因此作者把系统比较基础误差函数留作未来工作。

**EN**（承接上段）：

> Combining APAL with squared error can over-amplify rare points and destabilise optimisation, so we leave systematic comparison of base error functions to future work.


## 3.6 梯度视角：峰值处的低估被放大 λu·λp 倍

**中**：从梯度角度看，对单条样本，设 p 是峰值指示、u 是低估指示，则

**EN**：

> From a gradient perspective, for a single sample with peak indicator p = I[y ≥ τ y_max] and under-prediction indicator u = I[ŷ < y]:

```
∂L_APAL/∂ŷ = sign(ŷ − y) · [1 + (λu − 1)u] · [1 + (λp − 1)p]     (4)
```

**中**：因此，**峰值处的低估所获得的梯度被放大了 λu·λp 倍**，从而把优化集中到业务上最受关注的区域。与 focal loss 不同，APAL 不是按预测置信度加权，而是按**真值结构与预测方向**加权。

**EN**：

> Peak under-predictions thus receive gradients scaled by λuλp, focusing optimisation on the regions of highest operational concern. Unlike focal loss [28], which reweights by prediction confidence, APAL reweights by ground-truth structure and prediction direction, suiting it for asymmetric peak-critical settings.

## 3.7 作者推荐的取值（本项目直接采用）

**中**：基于峰值关键场景的消融实验，作者推荐把**λu = 2、λp = 2、τ = 0.9** 作为一个**起点**，而不是当作普适最优解。在行人客流相关的消融中，这组设置能带来有用的尾部改善，同时整体误差的代价适中；但跨域网格显示，这组默认值在 Exchange 或部分 ETT 变体上并非普遍更优。

**EN**（§5.3）：

> Based on our peak-critical ablations, we recommend the conservative setting λu = 2, λp = 2, τ = 0.9 as a starting point rather than as a universal optimum. On the pedestrian-focused ablations this setting gives useful tail improvements with a moderate aggregate-error cost, while the cross-domain grids show that the same default is not uniformly preferable on Exchange or all ETT variants.

---

# 四、三者关系（一段话讲清）

**中**：LightGBM 与 HGB 解决的是“**树怎么长得快、怎么处理缺失**”，属于**模型结构**层面；  
其中 HGB 只保留了直方图 + 叶子生长这套骨架。APAL 解决的是“**模型学错了要付多少钱**”，  
属于**训练目标**层面，与模型结构无关——正因如此，它既能挂在一棵树上，也能挂在 LSTM 上。  
本项目把 APAL 挂在 HGB 上，就得到第三组方法 `HGB + APAL`：  
**同一个模型、同一批特征、同一批测试缺口，唯一变化是训练目标**。

# 五、术语对照

| 中文       | English                                     | 说明              |
| -------- | ------------------------------------------- | --------------- |
| 梯度提升决策树  | Gradient Boosting Decision Tree (GBDT)      | 串行训练多棵树、每棵拟合负梯度 |
| 预排序算法    | Pre-sorted algorithm                        | 枚举排序后所有切分点，精确但慢 |
| 直方图分箱    | Histogram binning                           | 连续值离散到有限个桶      |
| 桶 / 分箱数  | bin / `max_bins`                            | HGB 默认 255      |
| 梯度单边采样   | Gradient-based One-Side Sampling (GOSS)     | 保留大梯度、采样小梯度     |
| 互斥特征捆绑   | Exclusive Feature Bundling (EFB)            | 把几乎不同时非零的特征合并   |
| 叶生长      | Leaf-wise tree growth                       | 每次分裂增益最大的叶子     |
| 视野内真值最大值 | within-horizon ground-truth maximum (y_max) | APAL 峰值区的参照     |
| 非对称惩罚    | asymmetric penalty (λu)                     | 低估罚得更重          |
| 峰值强调     | peak emphasis (λp, τ)                       | 高值区加权           |
| 即插即用的目标  | drop-in objective                           | 不需改模型结构         |
| 加权绝对误差   | weighted absolute error                     | APAL 的基础误差形式    |
