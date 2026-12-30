# TA_hyb 方法说明

> 来源：`rapt_V0_3` 的当前确认配置（Group 1：host=Qwen2-VL-7B-Instruct，donor=LLaVA-OneVision-Qwen2-7B，anchor=Qwen2-7B）。
> 对应代码：`ta_hyb.py`（单文件实现，无 `rapt_V0_3` 内部模块依赖）。

## 1. 一句话定位

**TA_hyb 是"donor 任务方向引导的各向异性插值"**：先做小幅稠密插值 `(1-ia)·W_A + ia·W_B`，再在 **donor 自己的任务基**（`τ_B = W_B - W_0` 的前 r 个奇异向量）中，对 **donor 相对 host 的正对角差额**追加一个 rank-r 低秩强调项，模块级强度由 `λ = 1/(1+c)` 缩放。

它借用 APT 的 rank-r 受限 / 非负对角结构，但基底、盈余定义与对应方式均已改写，因此**不称为"APT 的实现"**，也不声称"保对齐"（见第 7 节）。

## 2. 记号

| 符号 | 含义 |
|---|---|
| `W_A` | host 模型的语言侧线性层权重（2D） |
| `W_B` | donor 模型对应权重（2D） |
| `W_0` | 共同预训练锚点权重（task vector 零点） |
| `τ_A = W_A - W_0` | host 任务向量 |
| `τ_B = W_B - W_0` | donor 任务向量 |
| `D = W_B - W_A = τ_B - τ_A` | 稠密差分 |
| `U_A, Σ_A, V_A` | `τ_A` 的 top-r 精确截断 SVD 左奇异向量等 |
| `U_B, Σ_B, V_B` | `τ_B` 的 top-r 精确截断 SVD；`Vh_B = V_B^T` |
| `r` | 截断秩（默认 128） |
| `ia` (`interp_alpha`) | 稠密插值系数（默认 0.1） |
| `α` (`alpha`) | band 注入强度（默认 0.5） |
| `λ_m` | 第 m 个模块的标量可靠性门（由 `c_m` 闭式导出） |

## 3. 完整算法（逐模块）

对每个语言侧线性层 `m`（仅 2D 权重，1D bias 保留 host 值）：

```text
1. 任务向量
       τ_A = W_A − W_0
       τ_B = W_B − W_0

2. 精确截断 SVD（U_A 仅用于对齐度，U_B/Vh_B 为注入基）
       (U_A, Σ_A, Vh_A) = SVD_r(τ_A)
       (U_B, Σ_B, Vh_B) = SVD_r(τ_B)

3. 闭式结构失配与标量门（identity mapping，不需要 Sinkhorn/OT）
       c   = ‖U_A^T orth(U_B) − I‖_F² / r
       λ   = 1 / (1 + c)                  λ ∈ [0.2, 1]

4. task_delta 盈余与正部投影
       h   = diag(U_B^T (W_B − W_A) V_B)        (长度 r, 逐方向)
       d   = [h]_+ = max(h, 0)                  (ReLU, 非负截断)

5. 正对角注入项与最终权重
       Δ   = α · λ · U_B diag(d) V_B^T
       W*  = (1 − ia) · W_A + ia · W_B + Δ
           = W_A + ia·D + Δ
```

等价展开（当某模块所有 `h_i ≥ 0` 时，ReLU 不改变数值）：

```text
W* = W_A + (ia + α·λ_m) · P_B(D) + ia · (D − P_B(D))
其中 P_B(D) = Σ_i ⟨D, Q_i⟩_F Q_i，Q_i = u_i v_i^T 为 U_B 的对角原子基。
```

即：沿 donor 任务主方向多走 `α·λ_m`，其余方向只走 `ia`。默认 `ia=0.1`、`α=0.5`、模块平均 `λ≈0.46`，选中方向系数约 `0.1+0.23≈0.33`。

### 3.1 三加项的理论来源：相关工作调研与闭式推导

> 本节先梳理与闭式模型合并直接相关的论文，再给出与 TA_hyb 公式**严格对应**的闭式推导。结论先行：
> **前两项来自"精度加权高斯后验合并"（Fisher Merging / DF-Merge / CMM 类闭式解）的各向同性基准；第三项来自把 donor 精度在 donor 任务谱带的正差额原子上调高后，后验权重从 `ia` 抬到 `ia + αλ_m` 所产生的闭式位移。** 三项不是三个独立操作，而是同一个二次目标在正交谱原子分解下的闭式解按分量展开的结果。

#### 3.1.1 相关闭式解工作梳理

| 方向 | 代表工作 | 核心目标与闭式解 | 对 TA_hyb 的作用 | 不能直接等同的地方 |
|---|---|---|---|---|
| 任务向量二次干扰 + 谱滤波 | WUDI-Merging (Cheng et al., ICML 2025, arXiv:2503.08099)；OptMerge (Wei et al., ICLR 2026, arXiv:2505.19892)；Closed-Form Spectral Regularization (Wei et al., arXiv:2606.07289) | $L(\tau)=\sum_i \frac{1}{\|\tau_i\|_F^2}\|(\tau-\tau_i)\tau_i^\top\|_F^2$，写为 $\tau C=D$；闭式 $\tau_{cf}=DC^+$；谱滤波闭式 $\tau_h=\tau_{init}+(D-\tau_{init}C)C_h$，$C_h=Q\,\mathrm{diag}(h_k/\lambda_k)Q^\top$，含 soft 指数滤波与 hard top-K 截断；OptMerge 另对 task vector 做 SVD top-k 去噪 | 提供**任务向量 SVD 截断、只保留主谱带、压制谱尾噪声**的理论来源；也是"二次目标 → 正规方程/闭式解"范式的直接出处 | 其算子 $C=\sum_i \tau_i^\top\tau_i/\|\tau_i\|_F^2$ 作用在输入（右）协方差侧；对两个 task vector 直接解出的权重是矩阵耦合的，**不等于**简单标量插值 $(1-ia)\tau_A+ia\tau_B$，也不含正差额投影。TA_hyb 的权重结构不是该正规方程的逐字代入 |
| 输出匹配/协方差闭式回归 | RegMean (Jin et al., ICLR 2023)；ACTMat / Model Merging via Data-Free Covariance Estimation (arXiv:2604.01329)；ACE-Merging (Xu et al., CVPR 2026, arXiv:2603.02945) | RegMean：$\min_W\sum_t\|(W-W_t)X_t\|_F^2$ → $W^*=(\sum_t W_t\Sigma_t)(\sum_t\Sigma_t)^{-1}$；无数据时用 task vector 估计 $\hat\Sigma_t\propto\tilde\tau_t^\top\tilde\tau_t$，ACE 再加自适应协方差归一、集体结构先验与谱精炼 | 说明**闭式合并本质是二阶统计量加权平均**；task vector 可作协方差代理；SVD 谱精炼可作为合并后的结构化修正 | 这些方法的权重是逐输入方向/协方差矩阵逆，作用于右侧；TA_hyb 用左右联合原子 $u_iv_i^\top$ 与正差额选择，且核心是 host/donor 两源置信度加权，不是 RegMean 的协方差求逆 |
| Fisher/精度加权后验合并 | Fisher Merging (Matena & Raffel, NeurIPS 2022, arXiv:2111.9832)；DF-Merge (Lee et al., NAACL 2025, arXiv:2504.18992)；CMM/连续模型合并 (arXiv:2509.23592) | 两源 Gaussian 后验/二次目标 $ \min_W (1-\lambda)\|W-W_1\|_{F_1}^2+\lambda\|W-W_2\|_{F_2}^2$ 的闭式解 $W^*=((1-\lambda)F_1+\lambda F_2)^{-1}((1-\lambda)F_1W_1+\lambda F_2W_2)$；逐坐标形式 $W^*_j=\frac{\sum_i \lambda_i F_{ij}W_{ij}}{\sum_i\lambda_i F_{ij}}$ | **与 TA_hyb 代数结构最贴近**：两源精度加权闭式解在正交谱分解下自然出现"基准权重项 + 某子空间权重变化项"；本文推导的主线 | 真实 Fisher 需要数据/梯度；TA_hyb 的"精度"不是数据 Fisher，而是由 checkpoints 构造的解析置信度（host 各向同性 + donor 在自身任务谱带正差额原子上加置信度）。该推导只在 $ia+\alpha\lambda_m<1$ 时对应概率/凸权重 |
| 输出空间投影/QP | Model Merging by Output-Space Projection (Evans et al., arXiv:2605.29101) | 对残差更新设对角/一般正交基 QP；一般基无约束闭式为 $d^*=-H^+f$；最优子空间由残差能量矩阵前 p 特征向量张成 | 提供"**把差分投影到任务基/基本方向**"与正锥/约束投影的结构视角 | 依赖校准输入/输出且约束对角 QP 无显式闭式（文中用 Adam 近似）；TA_hyb 无需数据，且投影由闭式精度权重直接给出 |
| 谱分解分头处理 | TSV-Merging (Gargiulo et al., CVPR 2025)；ResMerge (Sun et al., arXiv:2606.02252)；ACE spectral refinement | 把任务向量拆成主谱头/残差，分别合并，再只对主谱头做门控/能量修正 | 与 TA_hyb "**base 合并 + donor 任务谱带修正**"的架构同型；支持"主方向承担 task 信息、谱尾需压低/分别处理"的设计直觉 | 均不以我们的"正差额原子提升 donor 后验权重"为形式；ResMerge 面向 RL 任务向量，ACE 是后处理谱重标定 |

**小结**：上述工作中，**只有 Fisher/精度加权闭式合并**给出与 TA_hyb 完全同型的逐方向权重公式；WUDI/OptMerge/SWUDI 提供的是 donor 任务向量 SVD top-r 截断与谱滤波的合理性；RegMean/ACE/ACTMat 与 OSP/ResMerge 分别提供"二阶协方差的闭式权重"与"谱带修正/投影"的旁证。下面据此给出严格推导。

#### 3.1.2 建立两源精度加权二次目标

固定一个线性层。记 $W_A$ 为 host，$W_B$ 为 donor，$W_0$ 为共同锚点。取 donor 任务向量前 r 项 SVD：

$
\tau_B=W_B-W_0\approx U_B\Sigma_B V_B^\top,\qquad
Q_i=u_iv_i^\top\quad(i=1,\dots,r).
$

$Q_i$ 在矩阵的 Frobenius 内积下两两正交：$\langle Q_i,Q_j\rangle_F=\delta_{ij}$。令 $D=W_B-W_A$，定义

$
a_i=\langle W_A,Q_i\rangle_F,\quad
b_i=\langle W_B,Q_i\rangle_F,\quad
h_i=b_i-a_i=\langle D,Q_i\rangle_F=u_i^\top Dv_i.
$

取 $S_+=\{i\in[1,r]\,:\,h_i>0\}$（donor 在该任务谱原子上的系数高于 host）。定义矩阵空间上的正交投影算子 $\mathcal P_i(X)=\langle X,Q_i\rangle_FQ_i$。构造 host / donor 两源二次目标（两源高斯后验的 Laplace/Fisher 形式）：

$
\mathcal J(W)=\frac12\langle W-W_A,\mathcal H_A(W-W_A)\rangle_F
+\frac12\langle W-W_B,\mathcal H_B(W-W_B)\rangle_F,
$

其中精度算子为

$
\mathcal H_A=c_A\mathcal I,\qquad
\mathcal H_B=c_B\left(\mathcal I+\kappa\sum_{i\in S_+}\mathcal P_i\right),
$

$\mathcal I$ 为单位算子，$c_A,c_B>0$，$\kappa\ge0$ 是 donor 在其正差额任务谱原子上的**额外精度（置信度）系数**。该目标是一般 Fisher/DF-Merge 二次目标的各向同性+选择性谱增强版本：host 对所有方向置信度相同，donor 只在其自身任务向量的主谱方向且正差额原子上被赋予更高置信度。

#### 3.1.3 闭式解

对二次目标求梯度并令零：

$
\mathcal H_A(W-W_A)+\mathcal H_B(W-W_B)=0
\Longrightarrow
W^*=(\mathcal H_A+\mathcal H_B)^{-1}
\bigl(\mathcal H_AW_A+\mathcal H_BW_B\bigr).
$

由于 $\mathcal H_A,\mathcal H_B$ 在正交分解
$\mathbb R^{d_o\times d_i}=\mathrm{span}\{Q_1,\dots,Q_r\}\oplus\mathrm{span}\{Q_1,\dots,Q_r\}^{\perp}$
下同时对角化，上式逐分量可解。设

$
\beta=\frac{c_B}{c_A+c_B}\in(0,1)
\quad(\text{即 } ia),
\qquad
g:=\alpha\lambda_m\in[0,1).
$

**（a）带外与未选原子。** 对所有与 $Q_i$ 正交的分量以及 $i\notin S_+$ 的原子，两算子均为标量 $c_A,c_B$，闭式权重为

$
(1-\beta)W_A+\beta W_B
$

（在原子 $Q_i$ 上等价于系数 $w_i=a_i+\beta h_i$）。

**（b）被选原子 $i\in S_+$。** 该原子的目标为

$
\frac{c_A}{2}(w_i-a_i)^2+\frac{c_B(1+\kappa)}{2}(w_i-b_i)^2,
$

驻点给出

$
w_i=\frac{c_Aa_i+c_B(1+\kappa)b_i}{c_A+c_B(1+\kappa)}
=a_i+\beta_\kappa h_i,\qquad
\beta_\kappa=\frac{\beta(1+\kappa)}{1+\beta\kappa}
$
（取 $c_A=1-\beta,c_B=\beta$，整体精度缩放不改变解）。

令 $\beta_\kappa=\beta+g$，解得唯一的精度增强系数

$
\kappa=\frac{g}{\beta(1-\beta-g)},
\qquad\text{要求 }0\le g<1-\beta.
$

此时被选原子的 donor 权重从 $\beta$ 提升到 $\beta+g$，相对基准多走
$g\,h_iQ_i$。

#### 3.1.4 合并所有分量即得三项公式

把带外/未选原子的基准权重和被选原子的提升项相加：

$
\begin{aligned}
W^*
&=(1-\beta)W_A+\beta W_B
+g\sum_{i\in S_+}h_iQ_i .
\end{aligned}
$

由于 $h_i>0$ 当且仅当 $i\in S_+$，有 $h_i=[h_i]_+$（对 $i\in S_+$），且不在 $S_+$ 的项贡献为 0，所以

$
\Delta^*
=g\sum_{i=1}^{r}[h_i]_+Q_i
=\alpha\lambda_m\,U_B\operatorname{diag}([h]_+)V_B^\top.
$

代回 $\beta=ia$、$g=\alpha\lambda_m$ 即得 TA_hyb 公式：

$
\boxed{
W^*=(1-ia)W_A+iaW_B
+\alpha\lambda_m\,U_B\operatorname{diag}([h]_+)V_B^\top
}
$

这就是三项加项的闭式来源：**前两项是两源精度后验在各向同性基准下的加权平均；第三项是 donor 在自己任务谱带的正差额原子上置信度提高后，后验权重从 `ia` 抬到 `ia+αλ_m` 所产生的逐原子增量。** 它等价于如下逐原子权重写法：

$$
W^* = \sum_{i\notin S_+} \bigl(a_i + ia\,h_i\bigr)Q_i
+ \sum_{i\in S_+}\bigl(a_i + (ia+\alpha\lambda_m)h_i\bigr)Q_i
+ \Bigl((1-ia)W_{A,\perp}+iaW_{B,\perp}\Bigr).
$$

#### 3.1.5 边界与解释

| 情形 | 闭式结果 | 说明 |
|---|---|---|
| $\alpha=0$（或 $g=0$） | $\kappa=0,\ W^*=(1-ia)W_A+iaW_B$ | 退化为各向同性精度后验/AdaMMS 式插值；对应 Fisher 合并等权精度基准 |
| $g>0,\ ia+g<1$ | donor 在 $S_+$ 上的权重 $ia\to ia+g$ | 默认配方 $ia=0.1,\alpha=0.5,\lambda_m\approx0.46$，$ia+g\approx0.33<1$，是合法凸权重后验 |
| $D=0$（$W_B=W_A$） | $h=0,S_+=\varnothing,W^*=W_A$ | 自合并不变 |
| $h_i\le0$ | 不进入 $S_+$，不提升 donor 权重 | 只对 donor 更强的主谱原子加置信度；ReLU 是选择集合 $S_+$ 的等价表达 |
| $ia+g\ge1$ | 概率权重饱和到 1，公式的"凸后验"解释失效 | 此时 $\kappa\to\infty$，TA_hyb 公式成为形式上的外推；实际配方满足严格不等式 |
| $r$ 取满/变小 | top-r 谱带增减 | 对应 OptMerge/SWUDI 的 top-K 谱截断：去掉弱支撑方向，避免噪声被逆放大 |

**与 WUDI/OptMerge/SWUDI 的准确关系**：

- 它们的目标 $L(\tau)= \sum_i \|\left(\tau-\tau_i\right)\tau_i^\top\|_F^2/\|\tau_i\|_F^2$ 是**任务向量二次干扰**；其正规方程算子为 $C=\sum_i\tau_i^\top\tau_i/\|\tau_i\|_F^2$，闭式 $DC^+$ 或谱滤波 $D C_h$；对两任务直接解得到的是右协方差加权的矩阵耦合解，与 TA_hyb 的标量插值+原子正差额项**不是同一个式子**。我们继承的是：①二次目标→闭式/谱滤波的方法论；②用任务向量 SVD 的 top-r 主谱带做低秩约束并压制谱尾（OptMerge Eq.2–3；SWUDI hard top-K）；③"以基准点 init 加谱滤波更新"的分解（SWUDI Eq.11）。
- **真正给出 TA_hyb 逐项权重形式的是 Fisher/精度加权合并路线**（Fisher Merging 的逐坐标公式、DF-Merge/CMM 的二次目标闭式）：当 donor 的精度只在某个任务谱子空间被抬高时，闭式解自然变成"基准插值 + 该子空间上的权重提升项"。在默认配方范围 $ia+g<1$ 内，TA_hyb 就是这个二次目标的精确全局最小点。
- 与 RegMean/ACE/ACTMat 的关系：它们对应 $\hat\Sigma_t\propto\tau_t^\top\tau_t$ 的输入协方差闭式合并，其闭式是右加权平均 $W^*=(\sum W_t\hat\Sigma_t)(\sum\hat\Sigma_t)^{-1}$；TA_hyb 用的是左右联合原子 $Q_i=u_iv_i^\top$ 和选择性置信度增强，并非 RegMean 逆。ACE 的谱精炼（对合并权重做 SVD 平能量）与 TA_hyb 的谱带修正同属"合并后结构化谱修正"，但数学操作不同。
- 与 Output-Space Projection 的关系：OSP 的 QP 投影视角可把 $\Delta^*$ 看作差分割影到 donor 任务谱锥的闭式解，但其框架需要校准数据且约束 QP 无通用闭式；TA_hyb 的闭式完全由 checkpoints 的 SVD/内积给出，无需数据。

#### 3.1.6 理论边界（闭式 ≠ 泛化保证）

1. $\mathcal H_B$ 的"精度"不是由数据 Fisher 估计的统计量，而是由 donor 任务向量 SVD 与正差额构造的**解析置信度代理**；它给出确定的闭式合并器，但不保证对应真实任务损失下降。
2. $h_i>0$ 只表示 donor 在该原子上的系数高于 host，不代表该方向对 host 有用；若 host/donor 任务方向高度重叠（如 Group 3 正向 `cos(τ_A,τ_B)=0.493`），提高 donor 置信度可能只是重复放大既有位移，已有实验显示该组落后于 AdaMMS 曲线峰。
3. $\lambda_m=1/(1+c_m)$ 来自左右任务基的结构失配，是模块级软缩放（$c_m\in[0,4]\Rightarrow\lambda_m\in[0.2,1]$），不是旋转不变的功能保持度量。
4. 闭式解只最小化所设的二次目标；下游任务收益受基底选择（donor 任务基 top-r）、秩 r、$ia$、$\alpha$ 与模型对互补性的影响，性能边界以实验文档为准。

## 4. 伪代码

```text
输入: anchor W_0, host W_A, donor W_B, rank r, alpha α, interp_alpha ia
输出: merged state dict (以 W_A 为骨架)

for key in W_A:
    if not need_merge(key):            # 仅 language layers 内 weight/bias
        continue
    canon = canon_key(key)             # 去 language_model./transformer./multiway 前缀
    find anchor keys, donor keys by canon
    if missing or shape mismatch or non-2D:  keep W_A, count & continue
    if donor has multiple branches (multiway collision):
        if mode == mean:   W_B_list = [mean(branches)]
        else:              W_B_list = branches   # output_sum
    for each donor branch b in W_B_list:
        τ_A = W_A − W_0
        τ_B = W_B_b − W_0
        U_A, _, _   = truncated_svd(τ_A, r)
        U_B, S_B, V_B = truncated_svd(τ_B, r)   # V_B = Vh_B^T
        c = ||U_A^T QR_orth(U_B) − I||_F² / r
        λ = 1 / (1 + c)
        h = diag(U_B^T (W_B_b − W_A) V_B)
        d = max(h, 0)
        Δ_b = α · λ · U_B diag(d) V_B^T
    Δ = sum_b Δ_b
    W_B_eff = mean(branches) or single W_B
    W* = (1 − ia) · W_A + ia · W_B_eff + Δ
    merged[key] = W* (cast to W_A.dtype)
save merged with host's sharded format + meta json
```

## 5. 实现约定（`ta_hyb.py`）

| 项 | 约定 |
|---|---|
| 合并范围 | 仅 transformer 语言层内 `need_merge` 命中的 weight/bias；2D 权重走更新，1D bias 保留 host 值；视觉塔、projector、norm、rotary_emb 不参与 |
| 模块覆盖率 | Group 1：196/196；Group 3 正向：224/224；反向（host=mPLUG-Owl2）：288/288 |
| 缺失/形状不匹配 | 保留 host 值，并在 meta 中计数（`n_missing_anchor` / `n_missing_donor` / `n_shape_mismatch`） |
| 数值精度 | 全程 fp32 计算，结果按 host dtype 写回 |
| SVD | 精确截断 SVD（`torch.linalg.svd`），非随机/近似 SVD；联合符号规范（最大绝对坐标为正） |
| 锚点 | `W_0` 需与 host、donor 语言侧结构可对齐；`Qwen2-7B` 为 Group 1 使用的共同锚点；Group 3 使用 `Llama-2-7b-hf` |
| Mapping | `identity_mapping`：不做 Sinkhorn / 学习映射；`λ` 仅由 `c` 闭式计算 |
| Multiway 碰撞 | 默认 `output_sum`：每个 donor 分支各自走完整流水线后 `Δ` 相加，插值项 `W_B` 取分支均值；另支持 `mean`：先输入端平均成单一 `W_B` 再走单分支流水线（与 AdaMMS 的 `combine_multiway(mode=mean)` 同口径） |
| 设备 | `auto`（CUDA 可用且空闲显存 ≥ 8GiB 用 GPU，否则 CPU）/ `cpu` / `cuda`；GPU OOM 时自动回退 CPU |
| 可选消融开关 | `--conflict-filter`（逐方向按 `1-|cos(u_i, τ_A)|` 降权）、`--ortho-scale`（模块级乘 `1-cos(τ_A, τ_B)`）；默认关闭，不影响主配方 |
| 分支过滤 | 无 `--donor-subs` 依赖；不依赖三阶段缓存文件，直接从三模型权重计算 |

## 6. 与 APT、AdaMMS 的关系

### 6.1 与 APT 的逐阶段差异

| 阶段 | APT 原始设计 | TA_hyb |
|---|---|---|
| Stage-1 分解对象 | host 绝对权重 `W_A` 的主子空间 | host / donor 相对共同锚点的**任务向量** `τ_A, τ_B` |
| Stage-1 注入基底 | `U_{W_A}`（host 权重主基） | **`U_{τ_B}`（donor 任务基）** |
| Stage-2 对应 | 描述符 + Sinkhorn 动态映射 | **identity mapping**（无 OT）；只保留闭式标量门 `λ=1/(1+c)` |
| Stage-2 可靠性门控 | 逐组件 / 模块级 | **模块级标量 `λ_m`**；逐组件门控在 τ 空间退化为常量 1/3 |
| Stage-3 盈余 | `[Pσ_B - σ_A]_+` 运输盈余 | **`h = diag(U_B^T (W_B-W_A) V_B)`，取正部 `[h]_+`** |
| Stage-3 更新形式 | 受限子空间注入 | **rank-r 非负对角注入 + 小幅稠密插值（hybrid）** |

TA_hyb 保留了 APT 的 **rank-r 受限结构**（改为 donor 任务基）、**非负对角投影**；放弃了动态对应（τ 空间下退化）与逐组件门控；并额外叠加了类似 AdaMMS 的稠密插值项。

### 6.2 与 AdaMMS 的关系

```text
AdaMMS(α)     : W* = (1−α)W_A + αW_B = W_A + α(W_B − W_A)
TA_hyb        : W* = (1−ia)W_A + ia·W_B + α·λ_m·E_B(W_B − W_A)
```

- 稠密部分 `(1-ia)W_A + ia·W_B` 与 AdaMMS 同口径（`ia` 对应 AdaMMS 的 `α`）。
- 额外项 `Δ` 只在 donor 任务基的 r 个对角方向上、且仅对 `W_B - W_A` 的正对角响应做强调。
- 因此 TA_hyb **不是纯 APT 注入**，也不是"保对齐"方法；其已测效果与定位见实验分析文档。

## 7. 已知性质与边界（公式层面）

1. `h` 在自合并 `W_B = W_A` 时精确为 0，不依赖基是否匹配；Group 1 上 `h_i > 0` 比例实测为 **1.0000**（全部 196 模块），即 ReLU 通常不截断任何方向。
2. `λ = 1/(1+c)` 中 `c ∈ [0,4]`（正交列条件下），因此 `λ ∈ [0.2,1]`，不是拒绝门；它是逐模块标量，模块内不区分方向。
3. `λ` 只依赖左右奇异基的对齐，具有基底/符号规范依赖；不是功能保持或可迁移性的度量。
4. `Δ` 必然增加相对同 `ia` 纯插值的更新预算（`‖W* - W_A‖` 增大）；"方向好"与"多走一步"需用等预算对照区分。
5. `TA_hyb` 的 `sinΘ(U_A, U*)/dense = 1.153 > 1`，比稠密插值更旋转 host 主基，**不能声称保对齐**。
6. 合并范围仅限语言侧 2D affine 权重；`embed_tokens`/`lm_head`/LN/视觉侧保持 host 值。

## 8. 默认超参数（TA_hyb 确认配方）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `rank` | `128` | τ_B 截断秩 |
| `alpha` | `0.5` | band 注入强度 |
| `interp_alpha` (`ia`) | `0.1` | 稠密插值系数 |
| `target` | `task_delta` | 盈余 `h = diag(U_B^T (W_B-W_A) V_B)` |
| `gate` | `apt` (identity) | 标量门 `λ = 1/(1+c)` |
| `mode` | `hybrid` | 插值 + 注入 |
| `injection` | `diag` | 对角非负注入 |
| `inject_budget` | `raw` | 不做逐模块相对范数归一 |
| `multiway_combine` | `output_sum` | 碰撞分支独立算 Δ 后相加（G1 无碰撞；G3 实验显示 `mean` 在该组 SUM8 更高，见实验文档） |

各超参数的已有消融与对照结果见 `TA_hyb_实验分析_消融与基线.md`。

## 9. 使用

```bash
python ta_hyb.py \
    --anchor-model downloaded_models/Qwen2-7B \
    --host-model   downloaded_models/Qwen2-VL-7B-Instruct \
    --donor-model  downloaded_models/llava-onevision-qwen2-7b-si-hf \
    --output-dir   output \
    --rank 128 --alpha 0.5 --interp-alpha 0.1
```

输出目录命名：`<output-dir>/<host_basename>/ta_hyb_r{rank}_a{alpha}_ia{interp_alpha}[_{tag_suffix}]/`，并写入 `merge_meta_ta_hyb.json`（含合并数量、缺失统计、`mean_lambda_apt`、`mean_positive_surplus_ratio` 等）。

### 9.1 流式 I/O 与 metadata 修复（2026-12-30）

- **流式路径**：三个模型都是 safetensors 时默认按 host 输出 shard 逐个处理：`safe_open`（mmap）按 key 取权重 → 算完一个 shard 立刻 `save_file` 写出并释放，不再把 3 个模型（约 46GB）整份读进内存（匿名内存峰值约 1 个输出 shard，约 3–4GB）。与旧全量路径共用 `_merge_one_key`，数值逐位一致（合成模型对比 maxdiff=0.0，meta 除 `io_mode` 外一致）。含 `pytorch_model.bin` 的模型自动回退旧路径；`--legacy-io` 可强制旧路径。
- **safetensors metadata**：保存分片/单文件时必须带 `metadata={"format": "pt"}`。此前 `save_file` 未传 metadata，transformers 4.45 的 `modeling_utils.load_state_dict` 执行 `metadata.get("format")` 时读到 `None`，抛 `AttributeError: 'NoneType' object has no attribute 'get'`，导致 lmms-eval 无法加载合并产物。现 legacy 与 streaming 两条路径都已写入 `metadata={"format": "pt"}`，保存后调用 `verify_safetensors_metadata()` 自检（缺 format 立即报错）。
- **流水线口径**（`run_adamms.sh`）：`--multiway-combine mean`（当前 G1 无碰撞两种等价；G3 有碰撞实验 mean 的 SUM8 更高 420.27 vs 418.40）；`--interp-alpha` 对齐统一 α=0.3；`--rank 128 --alpha 0.5` 保持方法默认。
