# Qwen2-VL 合并代码流式化改造说明（前后对照）

> 日期：2026-12-29
> 模型对：`LLaVA-OneVision-Qwen` → `Qwen2-VL`
> 环境：`/root/autodl-fs/envs/qwen2vl-merge`
> 涉及代码：`merge/ties_merging.py`、`merge/llava-qwen2qwenvl_ties_merging.py`、`merge/llava-qwen2qwenvl.py`

---

## 1. 结论摘要

- **改动目标**：解决 baseline 合并（`task_arith` / `ties` / `dare_ties` / `dare_linear`）在 92GiB 容器内存限制下被 OOM Killer `Killed` 的问题；不改变任何方法的数学结果。
- **方案**：`ties_merging.py` 新增按张量流式合并引擎（接受普通 `dict` 或惰性 mapping），核心策略函数签名/返回值保持不变；`llava-qwen2qwenvl_ties_merging.py` 改为基于 safetensors mmap 的惰性读取 + 惰性 task vector + 逐 shard 流式写出，并加入 `tqdm` 进度条。
- **实测效果**（真实 7B 权重跑通，`memory.events oom_kill=0`）：

| 方法 | 耗时（page cache 预热后） | 峰值匿名内存 (anon) | 峰值 file/page-cache | 输出 |
|---|---|---|---|---|
| `task_arithmetic` | 55.6s（冷启动约 204s） | 18.8 GB | 78 GB（可回收） | 16 GB，5 个真实 shard 文件 |
| `ties` | 160.6s | 19.4 GB | 84 GB（可回收） | 16 GB，5 个真实 shard 文件 |

- **额外发现并修复了一个严重 bug**：此前工作树中 `create_soft_link` 会先删除已写出的合并 shard，再软链回原始 `Qwen2-VL-7B-Instruct` 权重，导致合并产物实际不是合并结果。现已修复，详见 §4.3；**此前生成的 adamms 评测结果建议重跑**。

---

## 2. 上游基线与版本核对

| 项目 | 上游/版本 | 本地核对结果 |
|---|---|---|
| AdaMMS 合并代码 | https://github.com/THUNLP-MT/AdaMMS | 本地仓库 `AdaMMS-b` 基线提交 `f630e47`；`merge/ties_merging.py`、`merge/llava-qwen2qwenvl_ties_merging.py` 与上游 `main` 原始文件逐字节一致（改动前） |
| lmms-eval | https://github.com/EvolvingLMMs-Lab/lmms-eval | 环境实际导入路径 `/autodl-fs/data/lmms-eval`；`pyproject.toml` 版本 `0.2.3`；commit `f0b6a8ea485c32048f4eface4eaa7413cec0ea0a`（`git describe` = `v0.2.3.post1-64-gf0b6a8ea`，2024-09-22 `[Model] support Qwen2 VL (#268)`）；`git status` 干净，**lmms-eval 本身未被修改** |
| transformers | `4.45.0`（qwen2vl-merge 环境） | **环境内被修改过**：`site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py::smart_resize` 对小于 `factor=28` 的图片从抛异常改为 clamp 到 28（详见 §4.4）；这是唯一针对 lmms-eval 依赖链的修改点 |
| 其它依赖 | torch `2.5.1+cu121`、flash_attn `2.7.4.post1`、safetensors `0.8.0`、tqdm `4.70.2` | flash_attn 已安装且可导入，Qwen2-VL 的 `Qwen2VLModel._supports_flash_attn_2 = True`，`run_adamms.sh` 中 `use_flash_attention_2=True` 保持不变；`.ipynb_checkpoints/RUN_ADAMMS-checkpoint.md` 的 `False` 是旧快照，不要参考 |

---

## 3. 问题根因回顾

1. **VizWiz 小图触发 `smart_resize` ValueError**
   `height:30 or width:23 must be larger than factor:28`，发生在 transformers 4.45.0 的 `Qwen2VLImageProcessor.smart_resize`：它要求图像高宽都 ≥ 28 像素（Qwen2-VL 一个 patch 为 28×28），而 VizWiz 中存在极小图。
2. **baseline 合并进程被 `Killed`**
   不是磁盘/kill 信号误报，而是容器 **cgroup 内存上限**：`/sys/fs/cgroup/memory.max = 98784247808`（约 92 GiB），`free` 显示的 754GB 是宿主机内存。上游实现会把 3 个 7B bf16 模型（约 45.6GB）加载进内存，再生成 2 份 task vector 字典（约 30.4GB），随后 `state_dict_to_vector` 的 `copy.deepcopy` + `parameters_to_vector` + `torch.vstack` 继续分配数十 GB，峰值超过 120GB，必然触发 OOM。
3. **`use_flash_attention_2=True` 并不是错误**
   `flash_attn 2.7.4.post1` 已装好且 Qwen2-VL 支持 FlashAttention-2；此前“应改为 False”的判断来自过期的 `.ipynb_checkpoints` 快照，已更正，保持不变。
4. **（本次新发现）`create_soft_link` 覆盖合并 shard 的严重 bug**
   此前本地未提交修改里 `create_soft_link` 对已存在的 `link_item` 执行 `os.remove` 后再 `os.symlink` 回源模型 `qwen2_vl`。而写 shard 在软链之前执行，因此最终输出目录里的 `model-0000x-of-00005.safetensors` 全部变成了指向原始 Qwen2-VL 的软链——评测实际评的是原始 Qwen2-VL，不是合并模型。`task_arithmetic` 等 baseline 合并后若同样执行该函数也会受影响。

---

## 4. 代码修改前后对照

### 4.1 `merge/ties_merging.py`

**修改前（上游原始实现，保留为 legacy helper）**

```python
def state_dict_to_vector(state_dict, remove_keys=[]):
    shared_state_dict = copy.deepcopy(state_dict)
    ...
    return torch.nn.utils.parameters_to_vector(
        [value.reshape(-1) for key, value in sorted_shared_state_dict.items()]
    )

def do_merging(ft_checks, K=20, merge_func="dis-mean", lamda=1, alpha=0.5):
    tv_flat_checks = torch.vstack(
        [state_dict_to_vector(check, remove_keys) for check in ft_checks]
    )
    merged_tv = ties_merging(tv_flat_checks, reset_thresh=K, merge_func=merge_func, alpha=alpha)
    merged_check = lamda * merged_tv
    merged_state_dict = vector_to_state_dict(merged_check, ft_checks[0], remove_keys=remove_keys)
    return merged_state_dict
```

- 每个 task vector 都要 `deepcopy` 一份完整 state dict，再拼成一个 `(n_tasks, d)` 的扁平大矩阵。
- TIES 的 `topk_values_mask` 在扁平矩阵上按行做 `abs().kthvalue()`；DARE 在扁平矩阵上做 `bernoulli`；最终再 `vector_to_state_dict` 深拷贝还原。
- 7B 权重下 2 个 task vector 的扁平矩阵约 30GB，叠加 deepcopy / 中间张量峰值轻松超过 100GB。

**修改后（`merge/ties_merging.py`）**

- 上游 `state_dict_to_vector`、`vector_to_state_dict`、`topk_values_mask`、`resolve_zero_signs`、`resolve_sign`、`disjoint_merge`、`ties_merging`、`add_ptm_to_tv` 等 **legacy 辅助函数原样保留**（不删除、不改语义，避免影响其它脚本或外部调用）。
- `do_merging` / `do_merging_strategy` / `do_merging_metagpt` 三个公共函数**签名不变**，内部改为按 key 逐张量计算，新增：
  - `_stack_rows` / `_masked_rows` / `_drop_rows`：逐 key 取各 task vector 张量并做与上游相同的 mask / DARE 操作；
  - `_kth_smallest_abs_values`：**流式求全局 kth-value 阈值**——利用 bf16/fp16 非负位模式的单调性做 32768 桶直方图；fp32 采用高 16 位 + 低 16 位两级直方图；大张量按 `2^25` 元素分块避免临时内存尖峰；
  - `_majority_sign`：流式累加 `sign(sum_tasks)` 的正/负计数，得到与上游 `resolve_sign -> resolve_zero_signs (majority)` 一致的全局多数符号；
  - `_disjoint_merge_key`：复用上游 `disjoint_merge` 的逐元素规则（sum / mean / max）；
  - `_streaming_metagpt`：流式累计 `(tv**2).sum(dim=1)` 求 norm 比例。
- 结果保持为按 key 排序的 `OrderedDict`，key 集合、shape、dtype 与上游一致；不再出现整模型 `vstack`。
- DARE-TIES 的 `bernoulli(K)` mask 需要“投票趟”和“合并趟”使用同一批随机数：通过 `torch.random.get_rng_state()` 保存 / `set_rng_state()` 重放实现，最终全局 RNG 消耗与单趟等价。
- 所有策略均加 `tqdm` 进度条（`TIES threshold (pass 1/2)`、`sign vote`、`merge`、各策略 `merge`）。
- 输入支持普通 `dict` 或仅实现 `keys()` / `__getitem__` 的惰性 mapping，因此其它脚本无需改动即可继续调用。

**等价性验证（随机小张量，与从 git HEAD 还原的上游实现逐元素比较）**

- `task_arithmetic` / `average` / `ties` / `do_merging`（`sum`、`dis-sum`、`dis-mean`、`dis-max`、`lamda`）：在 bf16 / fp16 / fp32 与 K=0.5 / 0.3 / 20 下 **完全 bit-exact**；
- 惰性 mapping 路径与 dict 路径 **完全 bit-exact**；
- `dare_ties` / `dare_linear` / `drop_linear`：K=1.0（全保留）时 bit-exact；K<1 时因逐张量 `bernoulli` 的随机数消耗切分与整矩阵调用不同，mask 序列不同（仍为同分布 Bernoulli(K) 语义，不影响算法定义）；
- `metagpt`：bf16 / fp16 exact；fp32 下因全局归约顺序差异有末位舍入差异（AdaMMS baseline 不使用该策略）。

### 4.2 `merge/llava-qwen2qwenvl_ties_merging.py`

**修改前**

```python
print("Loading...")
llava = load_qwenvl_weights(CKPT_PATH["qwen2_vl"])          # 约 15GB
sharegpt = load_minicpm_weights(CKPT_PATH["llava-onevision-qwen"])  # 约 15GB
...
vicuna = load_qwen_weights(CKPT_PATH["qwen2-7B"], file_list=qwen_file_list)  # 约 15GB
llava_merge, sharegpt_merge = {}, {}
for key in llava:
    if need_merge_llava(key):
        llava_merge[key] = llava[key] - vicuna[key]
        sharegpt_merge[key] = sharegpt[key] - vicuna[key]   # 两份新字典，约 30GB
...
merged = do_merging(...) / do_merging_strategy(...)
for key in llava:
    if need_merge_llava(key):
        llava[key] = merged[key] + vicuna[key]
...
# 保存时按 qwenvl_file_list 全部写盘
```

**修改后**

- 新增 3 个辅助类：
  - `LazySafetensorsCheckpoint`：解析 `model.safetensors.index.json`，用 `safetensors.safe_open` 按需 `get_tensor`，不整模型加载；
  - `SingleKeyCache`：缓存当前 key 的 base 张量（合并引擎对同一 key 连续访问各 task vector，base 只读一次）；
  - `LazyTaskVector`：`model[key] - base[key]` 惰性求值，对外提供 `keys()` / `__getitem__`。
- `convert()` 的 `if args.strategy:` 分支：
  1. 用 `with LazySafetensorsCheckpoint(...)` 同时打开 `qwen2_vl`、`llava-onevision-qwen`、`qwen2-7B` 三个 checkpoint 的 mmap 视图（`qwen2-7B` 使用 4 个 safetensors shard 索引）；
  2. 用 `need_merge_llava` 筛出 339 个语言模型张量 key（与上游相同）；
  3. 构造两个 `LazyTaskVector` 传给原 `do_merging` / `do_merging_strategy`（策略分发逻辑不变：`ties` → `do_merging(merge_func="sum")`，其余 → `do_merging_strategy`，`K` / `alpha=tiesalpha` 参数不变）；
  4. 节省内存的流式保存：按 `qwen2_vl` 的 `weight_map` 将 key 分到 5 个 shard；对合并 key 计算 `merged.pop(key) + base[key]`，非合并 key（视觉塔等）直接从 `qwen2_vl` 复制；每个 shard 处理完立即 `save_file` 并释放，避免常驻完整 merged dict；
  5. 写出前若目标路径存在旧文件/软链则先删除，防止写入指向源模型的软链目标。
- `elif interpolation:` 兼容分支保留原有整模型加载逻辑（默认 `--strategy` 非空时不会走到；不改变上游行为）。

**内存对比（7B 权重）**：修改前峰值 >120GB（cgroup 92GiB 下被 OOM）；修改后实测峰值 anon ≈ 18.8~19.4GB（主要是当前 shard 缓冲与少量中间张量），峰值 file cache 78~84GB 属于 mmap/page cache，可被内核回收，`memory.events` 中 `oom_kill=0`。

### 4.3 `create_soft_link` / 写出保护（`llava-qwen2qwenvl_ties_merging.py` 与 `llava-qwen2qwenvl.py`）

**问题代码（此前本地修改，已删除）**

```python
if os.path.lexists(link_item):
    os.remove(link_item)          # ← 会把刚写好的合并 shard 删掉
os.symlink(source_item, link_item)  # ← 再链回 qwen2_vl 原始权重
```

**修复后**

```python
if os.path.lexists(link_item):
    # Never replace already-written merged shards (or any existing file).
    print(f"Keeping existing '{link_item}' (not re-linking to '{source_item}')")
    continue
os.symlink(source_item, link_item)
```

- 对 `source_path` 里与合并 shard 同名的文件，跳过创建软链，保留合并产物；
- 两个脚本保存 shard 前均增加：`if os.path.lexists(save_path): os.remove(save_path)`，避免旧软链被 `save_file` 穿透写坏源模型文件；
- `llava-qwen2qwenvl.py` 中的其它既有本地修改（`CKPT_PATH` 环境变量、`qwen2-7B` 的 safetensors shard 列表、`create_soft_link`）保留；AdaMMS 主方法（`--interpolation` 线性插值）计算逻辑未改。

### 4.4 环境侧改动与合理性判断

**改动位置**：`/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py::smart_resize`（transformers 4.45.0，**不在 lmms-eval 仓库内**）

**修改前（上游 transformers 4.45.0）**

```python
if height < factor or width < factor:
    raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
if max(height, width) / min(height, width) > 200:
    raise ValueError(f"absolute aspect ratio must be smaller than 200, ...")
```

**修改后**

```python
if height < factor or width < factor:
    logger.warning(f"height:{height} or width:{width} is smaller than factor:{factor}, clamping to factor")
    height = max(height, factor)
    width = max(width, factor)
if max(height, width) / min(height, width) > 200:
    logger.warning(...)
    if height > width:
        height = int(width * 200)
    else:
        width = int(height * 200)
```

- 效果：`(30, 23) -> (84, 56)`，不再抛异常；正常尺寸图片结果不变。
- **是否合理**：作为**当前专用环境的临时修复是可行的**（VizWiz 小图只是极少数样本，且该环境是专用 conda env），但存在两个问题：
  1. 直接改 `site-packages` 的修改不受 git 追踪，重建环境或升级 transformers 后会丢失；必须在文档/脚本中固化（建议提取为 patch 文件或在环境初始化脚本中重放）；
  2. 更“干净”的替代方案是在 lmms-eval 的 qwen2_vl 处理器调用前对过小图片等比放大/填充，或给固定版本的 transformers 打 patch 并在 `SETUP_GUIDE.md` 里记录。
- 建议保留当前 patch 并补充到环境初始化流程；本次未改动 lmms-eval 源码。

---

## 5. 真实数据验证记录

### 5.1 `task_arithmetic` 全量合并

命令：

```bash
python3 llava-qwen2qwenvl_ties_merging.py \
  --output /root/autodl-tmp/stream-test-task_arith \
  --alpha 0.3 --strategy task_arithmetic -K 0.5 --tiesalpha 0.3
```

结果：exit 0；耗时 55.6s（page cache 已预热；首次冷读约 204s）；峰值 anon 18.8GB；输出 5 个 shard 共 16GB，均为真实文件（非软链）；`index.json` 的 key 集合与 shard 分布和 `Qwen2-VL-7B-Instruct` 完全一致。

抽样核对（`input_layernorm`、`layers.5.mlp.down_proj`、`embed_tokens`、`lm_head`）：输出与 `mean([vl-base, ov-base], dim=0) + base`（bf16 逐元素）**完全一致**；`visual.*` 权重与 `qwen2_vl` 完全一致。

### 5.2 `ties` 全量合并

```bash
python3 llava-qwen2qwenvl_ties_merging.py \
  --output /root/autodl-tmp/stream-test-ties \
  --alpha 0.3 --strategy ties -K 0.5 --tiesalpha 0.3
```

结果：exit 0；耗时 160.6s（3 趟流式扫描）；峰值 anon 19.4GB；输出 16GB 真实 shard；`memory.events` 中 `oom_kill=0`；语言层权重与 `qwen2_vl` 不同，视觉层保持一致。

> 测试产物（`stream-test-task_arith`、`stream-test-ties`）已清理，`/root/autodl-tmp` 已恢复空间。

---

## 6. 后续运行建议

1. 因为 §4.3 的软链 bug 曾存在于工作树，**此前 `run_adamms.sh` 跑出的合并产物/评测结果不要直接使用**：
   - 建议把 `/root/autodl-fs/results/adamms/adamms/` 中旧结果备份更名为 `*_invalid_symlink_bug`，然后重跑；
   - 至少重跑 `bash run_adamms.sh --only adamms`（AdaMMS 主方法）以及 4 个 baseline。
2. 首次重跑前确认 `/root/autodl-tmp` 空间充足（每次合并产物约 16GB，脚本评测后会删除）。
3. 运行命令不变（`run_adamms.sh`、`RUN_ADAMMS.md` 中的 5 个方法、8 个数据集、α=0.3、K=0.5、`use_flash_attention_2=True`）；合并阶段现在会显示 `tqdm` 进度条。
4. 如重建 conda 环境，记得重新应用 §4.4 的 `smart_resize` clamp 修改（或改为在 lmms-eval 侧处理小图）。

---

## 7. 已知限制

- `dare_ties` / `dare_linear` / `drop_linear` 的随机 mask 抽样从“整矩阵一次 `bernoulli`”变为“逐张量 `bernoulli`”，K<1 时随机序列与旧实现不同（同分布、同算法语义；固定 seed 不可逐 bit 复现旧实现，K=1 时一致）。
- `metagpt` 在 fp32 输入下因求和顺序不同可能有末位舍入差异（bf16/fp16 与上游一致）；AdaMMS baseline 未使用该策略。
- 流式路径通过多次 mmap 扫描换取低内存：`ties`/`dare_ties` 需 3 趟扫描（阈值/符号投票/合并），在 `/root/autodl-fs` 网络盘冷读时耗时高于纯内存读取，但远低于重新跑一次完整评测的时间。
- 峰值 page cache 可能接近 cgroup 上限，这是可回收的内核缓存，不是进程内存泄漏；若同时运行其它大内存进程，内核会自动回收缓存，如出现压力可调低 `TIES threshold` 分块或关闭其它任务。

---

## 8. 数据集预下载与在线评测支持（2026-12-29 追加）

### 8.1 `preload_datasets.py` 修改前后

**修改前**（`DATASETS` 与 lmms-eval 任务 yaml 不一致）：

```python
DATASETS = [
    ("lmms-lab/OK-VQA", "validation", "ok_vqa"),   # ❌ OK-VQA 只有 val2014 split
    ("lmms-lab/GQA", None, "gqa"),                 # ❌ 缺 config，GQA 有 22 个 config
    ...
]
```

报错：

- `Unknown split "validation". Should be one of ['val2014'].`
- `Config name is missing. Please pick one among ... testdev_balanced_images ...`

**修改后**（每项对齐 `lmms_eval/tasks/*/*.yaml` 的 `dataset_path` / `dataset_name` / `test_split`）：

| 任务 | HF 仓库 | config | split | yaml 是否带 `token: True` |
|---|---|---|---|---|
| `mmmu_val` | `lmms-lab/MMMU` | default | `validation` | 否 |
| `mme` | `lmms-lab/MME` | default | 全部 | 是 |
| `mmstar` | `Lin-Chen/MMStar` | default | `val` | 是 |
| `ocrbench` | `echo840/OCRBench` | default | `test` | 是 |
| `textvqa_val` | `lmms-lab/textvqa` | default | `validation` | 否 |
| `ok_vqa_val2014` | `lmms-lab/OK-VQA` | default | **`val2014`** | 否 |
| `gqa` | `lmms-lab/GQA` | **`testdev_balanced_instructions`** | `testdev` | 是 |
| `gqa`（图片） | `lmms-lab/GQA` | **`testdev_balanced_images`** | `testdev` | 是 |
| `vizwiz_vqa_val` | `lmms-lab/VizWiz-VQA` | default | `val` | 否 |

其他改进：设置 `HF_HUB_DOWNLOAD_TIMEOUT=60`、从 `huggingface/token` 读取 `HF_TOKEN`、每个条目失败重试 3 次（5s/10s 退避）、末尾打印汇总表并在有失败时返回非 0。GQA 的图片在评测时由 `gqa/utils.py::gqa_doc_to_visual` 动态调用 `load_dataset("lmms-lab/GQA", "testdev_balanced_images", split="testdev", token=True)` 加载，所以两个 config 都要预下。

### 8.2 `preload_datasets.sh` 修改前后

- **修改前**：先对 8 个仓库跑 `huggingface-cli download <repo> --repo-type dataset`。对 `lmms-lab/GQA` 这会下载**全部 22 个 config**（体积巨大，30GB 剩余空间会被撑爆），且 `huggingface-cli` 不会构建 arrow 缓存，随后 `preload_datasets.py` 还得再下一次。
- **修改后**：改为直接调用 `preload_datasets.py`；支持 `--proxy`（或先 `proxy_on` 继承代理）；解除离线环境变量；前后打印镜像、代理、HF 缓存目录和磁盘剩余空间。
- 实测结果（2026-12-29 13:39，直连 hf-mirror）：9 个条目全部 ✅（MMMU 900、MME 1、SEED-Bench 17990、OCRBench 1000、TextVQA 5000、OK-VQA 5046、GQA instructions 12578、GQA images 398、VizWiz 4319），HF 缓存共 93GB。
  - 2026-12-29 晚：`seedbench` 条目已替换为 `mmstar`（`Lin-Chen/MMStar`，default，`val`，token True；实测 1500 条，arrow 缓存约 42MB 下载量）。重下后条目数为 MMMU 900、MME 1、**MMStar 1500**、OCRBench 1000、TextVQA 5000、OK-VQA 5046、GQA instructions 12578、GQA images 398、VizWiz 4319；SEED-Bench 的 26GB 缓存不再被引用。

### 8.3 `run_adamms.sh` 修改前后

| 项 | 修改前 | 修改后 |
|---|---|---|
| 离线模式 | `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，缓存缺失时直接报 `ConnectionError` / `LocalTokenNotFoundError` | 删除上述离线变量（`unset`），评测时缓存缺失/指纹变化会走 `HF_ENDPOINT=https://hf-mirror.com` 在线补下 |
| 代理 | 无 | 新增 `--proxy` 参数，等价于终端 `proxy_on`（`127.0.0.1:7890`）；也可先在终端 `proxy_on` 再运行脚本（环境变量会继承） |
| 模型校验 | 只检查目录存在 | `check_model_dir`：检查 `model.safetensors.index.json` 非空且可解析、所有 shard 存在且非 0 字节；损坏时给出明确报错 |
| 磁盘校验 | 无 | 合并前检查 `/root/autodl-tmp` ≥ 40GB，数据集缓存盘 < 5GB 时告警 |
| 合并产物校验 | 无 | 合并后检查 5 个 shard 存在且非空，否则判定失败、不进入评测 |
| 失败汇总 | 合并失败也打印“全部完成！” | 记录失败方法列表，结束时红色列出并以非 0 退出码标识 |

运行示例：

```bash
# 推荐：数据集已缓存，直接跑（需要时自动联网补下）
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh

# 如果直连 hf-mirror 不稳定，先在终端 proxy_on，或：
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --proxy
```

### 8.4 关于“qwen 环境已修改”的版本核对

- `lmms_eval` 安装来源：`/autodl-fs/data/lmms-eval`（editable），版本 `0.2.3`，commit `f0b6a8ea485c32048f4eface4eaa7413cec0ea0a`（`v0.2.3.post1-64-gf0b6a8ea`），`git status` 干净 → **lmms-eval 本身没有被改**。
- qwen2vl-merge 环境中真正被修改的是 `transformers 4.45.0` 的 `transformers/models/qwen2_vl/image_processing_qwen2_vl.py::smart_resize`（§4.4 的 clamp 补丁），lmms-eval 的 `qwen2_vl` 模型封装通过 `AutoProcessor` 间接调用它。

---

## 9. 模型目录损坏事件与防护（2026-12-29）

- 现象：运行 `run_adamms.sh` 时 `adamms` 在 `load_safetensors_weights` 报错；其余 4 个 baseline 在 `LazySafetensorsCheckpoint.__init__` 报 `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`。检查发现 `/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct/` 下所有文件（index、5 个 shard、config/tokenizer）均为 0 字节（mtime 2026-12-29 13:25:30）。
- 根因：本机终端/工具环境里的 `rm` 是 safe-delete 包装（删除的目录被移入 `*.Trash-0`，跨盘时进入 `/root/.local/share/Trash`）。此前清理测试产物时，trash 里残留了指向 `Qwen2-VL-7B-Instruct` 的**软链接**（来自旧 `create_soft_link` bug 产生的输出），清理脚本对这些条目执行了 `open(path, "r+b").truncate(0)`，沿软链接把源模型文件截断为 0。其它模型目录（`llava-onevision-qwen2-7b-si`、`Qwen2-7B-Instruct` 等）已核对未受影响。
- 修复：清空该目录后通过代理从 HuggingFace 重新下载 `Qwen/Qwen2-VL-7B-Instruct` 到原路径（`hf_transfer` 加速），并用 `run_adamms.sh` 新增的 `check_model_dir` 与 `LazySafetensorsCheckpoint` 的非空/JSON 校验做前置防呆；`create_soft_link` 不再删除/覆盖已存在文件，写 shard 前先移除旧软链，避免再次出现“软链指向源权重”。
- 教训/注意：
  1. 清理带软链接的目录/trash 时，不要使用跟随软链的写入/截断操作；确认 `ls -l` 不是 `->` 软链后再处理；
  2. 在 CodeBuddy 终端里删除大文件会进 trash，需要同时清理 `*.Trash-0` / `~/.local/share/Trash` 才会真正释放空间（普通终端里的 `rm -rf` 不受此影响）；
  3. 如果之后又遇到模型目录文件为 0 字节，可直接重下：
     ```bash
     source /opt/conda/etc/profile.d/conda.sh && conda activate /root/autodl-fs/envs/qwen2vl-merge
     http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 \
     HF_ENDPOINT=https://huggingface.co HF_HUB_ENABLE_HF_TRANSFER=0 \
     huggingface-cli download Qwen/Qwen2-VL-7B-Instruct \
       --local-dir /root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct
     ```
  4. 当前磁盘：系统盘 `/` 约 29GB 可用，`/root/autodl-tmp` 200GB 可用，`/root/autodl-fs` 在重下 Qwen2-VL 后约 30GB 可用。若后续紧张，可删除 `/root/autodl-fs/huggingface/datasets/downloads`（约 44GB 原始 parquet 副本，arrow 缓存已建好；删后如再需要会在线重下）。

---

## 10. 最新检查与 4 个 baseline 合并实测（2026-12-29 15:00 后）

### 10.1 新发现并修复的 bug

1. **`run_adamms.sh` 的 `--only` 参数完全失效（严重 bug，上游自带）**

   **修改前**：

   ```bash
   --only) shift-next=true ;;
   ...
   if [ "${shift_next:-}" = true ]; then ONLY_METHOD="$arg"; shift_next=false; fi
   ```

   原因：bash 变量名不能含连字符，`shift-next=true` 并不是合法的变量赋值（被当成命令执行，找不到该命令），因此 `ONLY_METHOD` 永远不会被赋值，`--only task_arith` 会**跑全部 5 个方法**。
   **修改后**：改为标准的 `while [ "$#" -gt 0 ]; do ... shift ... shift 2` 解析，并在启动时校验 `--only` 值只能是 `adamms|task_arith|ties|dare_ties|dare_linear`，非法直接报错退出。

2. **`run_adamms.sh` 无法识别评测失败（上游自带）**
   实测发现：本机 lmms-eval 在内部捕获异常后打印 `Error during evaluation` 但**退出码仍为 0**。因此原脚本的 `python3 -m lmms_eval ... || { warn ... }` 不会触发，表面显示“完成”但没有结果文件。
   **修改后**：
   - 每个任务以“是否新产出 `*results.json` 文件”判定成功（`find ... -newer marker`）；
   - 失败时先**在线重试 3 次**（间隔 15s），仍失败则**离线模式兜底**一次（`HF_HUB_OFFLINE=1` 读本地缓存）——兼顾“保持线上下载”与缓存已就绪时的网络抖动容错；
   - 若某方法存在失败任务，自动**保留该方法的合并权重**（不删除），便于重跑；脚本末尾汇总列出失败方法与失败任务并以退出码 1 结束。

3. **新增 `--dry-run`**
   只做参数、模型文件完整性、合并产物空间（`/root/autodl-tmp` ≥ 40GB）和脚本存在性检查，通过后退出，不执行合并或评测。已实测 `--dry-run`、`--only task_arith --proxy --dry-run`、非法 `--only` 拒绝退出。

### 10.2 模型与 token 状态

- `Qwen2-VL-7B-Instruct` 源模型文件已全部重新下载并验证：index 730 个 key、5 个 shard（共 16.58GB），`AutoConfig`（`qwen2_vl`）与 `AutoProcessor` 加载正常。
- `Qwen2-7B-Instruct`（base）和 `llava-onevision-qwen2-7b-si`（源模型）文件完整未受影响。
- HF token 已写入 `/root/autodl-fs/huggingface/token`（权限 `600`）。`run_adamms.sh` / `preload_datasets.py` 均会自动读取该 token。

### 10.3 4 个 baseline 已合并一次并通过检查

已按 `run_adamms.sh` 的命名合并到 `/root/autodl-tmp/<method>-llava2qwen-alpha0.3`，并**保留在磁盘上**：

| baseline | 合并脚本参数 | 耗时（本次） | 峰值匿名内存 | shard / 大小 | 结构检查 | 冒烟评测 |
|---|---|---|---|---|---|---|
| `task_arith` | `--strategy task_arithmetic -K 0.5 --tiesalpha 0.3` | 55.6s | 18.8 GB | 5 真实文件，16.58GB | 730 keys 匹配、0 shape 异常、391/391 非合并权重与源一致、339/339 语言权重更新 | `ok_vqa_val2014 --limit 2` 产出结果 ✅ |
| `ties` | `--strategy ties -K 0.5 --tiesalpha 0.3` | 166.7s | 19.4 GB | 同上 | 同上（338/339 与源不同，余下为 `model.norm.weight` 数值量化相同） | 同上 ✅ |
| `dare_ties` | `--strategy dare_ties -K 0.5 --tiesalpha 0.3` | 563.1s | 20.3 GB | 同上 | 同上（339/339 更新） | 同上 ✅ |
| `dare_linear` | `--strategy dare_linear -K 0.5 --tiesalpha 0.3` | 284.6s | 19.2 GB | 同上 | 同上（339/339 更新） | 首次因在线拉元数据 `ConnectionError` 未产出结果（正是上面 §10.1-2 的原因），重测 ✅ |

另外在原始 `Qwen2-VL-7B-Instruct` 上实测 `ok_vqa_val2014,gqa`（`--limit 4`，`use_flash_attention_2=True`）均正常出结果（gqa exact_match 0.75、ok_vqa 0.50），证明数据集在线加载、token、smart_resize 补丁、flash_attn 都可用。

### 10.4 当前磁盘状态（测试清理后）

| 挂载点 | 用途 | 总量 | 当前已用 | 可用 |
|---|---|---|---|---|
| `/`（overlay） | 系统 / 临时文件 | 30GB | 1.5GB | 29GB |
| `/root/autodl-tmp` | 合并产物 | 200GB | 62GB（4 个 baseline 权重） | 139GB |
| `/root/autodl-fs` | 模型 / HF 数据集缓存 / 评测结果 | 200GB | 182GB | 19GB |

> 注意：`/root/autodl-fs` 只剩 19GB，但 8 个数据集已全部缓存好（HF 缓存 93GB）、合并产物放在 `/root/autodl-tmp`、结果日志体积很小，足够使用；若后续空间告警，可清理 `/root/autodl-fs/huggingface/datasets/downloads`（约 44GB 原始 parquet 副本）。

### 10.5 后续你自己运行 `run_adamms.sh` 时的注意事项

- **直接跑**：`bash run_adamms.sh` 会发现 4 个 baseline 的 `model-00001-of-00005.safetensors` 已存在而**跳过合并直接评测**，每个 baseline 评完自动删除对应权重（当前脚本逻辑）。`adamms` 不存在，会先合并再评。
- **如果你想亲自重新跑合并**：先删除这 4 个目录再运行：
  ```bash
  rm -rf /root/autodl-tmp/{task_arith,ties,dare_ties,dare_linear}-llava2qwen-alpha0.3
  bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh
  ```
- **只想跑某一个方法**：现在 `--only` 已修好，可放心使用，例如 `bash run_adamms.sh --only task_arith`。
- **想用代理**：`bash run_adamms.sh --proxy` 或先执行 `proxy_on` 再运行（注意 `proxy_on` 只对**当前终端**有效，若用 `screen` 在代理开启后启动会话也会继承环境变量）。
- 之前的旧评测结果（`lmms_eval_logs/adamms` 中软链 bug 期间生成的结果）不建议混用；可按时间戳区分或先备份目录。
