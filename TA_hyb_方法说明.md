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
