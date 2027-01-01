# AdaMMS + Baselines 复现指南（G3: LLaVA-v1.5-7B → mPLUG-Owl2-7B）

> **模型对**: `mplug-owl2-llama2-7b` (host / 输出骨架) ←→ `llava-v1.5-7b` (donor)
> **base/anchor**: `Llama-2-7b-hf`（task vector 零点，仅 task_arith/ties/dare/svd/iso/wudi/wudi2/ta_hyb 需要）
> **统一插值系数**: α=0.3 / K=0.5 / tiesalpha=0.3
> **评测框架**: 全部 lmms-eval（`--model mplug_owl2`，8 数据集，与 qwen2vl 组一致）
> **环境**: `/root/autodl-fs/envs/lmms-mplug`
> **主脚本**: `/root/autodl-fs/HYM/run/mplugowl/run_adamms.sh`
> **合并脚本**: `/root/autodl-fs/HYM/baseline/adamms/`（`llava2mplugowl.py`、`llava2mplugowl_ties_merging.py`、`baseline_methods.py`、`ties_merging.py`、`lazy_weights.py`）与 `/root/autodl-fs/HYM/ta_hyb.py`

---

## 一、方法列表

| 方法 | 合并脚本 | 参数 | 需要 base |
|------|----------|------|-----------|
| **adamms** | `llava2mplugowl.py` | `--interpolation --alpha 0.3 --base-mplug ... --base-llava ...` | 否 |
| **task_arith** | `llava2mplugowl_ties_merging.py` | `--strategy task_arithmetic --alpha 0.3 --tiesalpha 0.3 -K 0.5` | 是 |
| **ties** | `llava2mplugowl_ties_merging.py` | `--strategy ties ...` | 是 |
| **dare_ties** | `llava2mplugowl_ties_merging.py` | `--strategy dare_ties ...` | 是 |
| **dare_linear** | `llava2mplugowl_ties_merging.py` | `--strategy dare_linear ...` | 是 |
| **svd** | `baseline_methods.py` | `--method svd --anchor-model Llama-2-7b-hf --host-model mPLUG-Owl2 --donor-model LLaVA-v1.5 --alpha 0.3` | 是 |
| **iso** | `baseline_methods.py` | `--method iso ... --alpha 0.3` | 是 |
| **wudi** | `baseline_methods.py` | `--method wudi ... --alpha 0.3 --iter-num 300 --wudi-lr 1e-5` | 是 |
| **wudi2** | `baseline_methods.py` | `--method wudi2 ... --alpha 0.3 --iter-num 300 --wudi2-lr 1e-4` | 是 |
| **ta_hyb** | `/root/autodl-fs/HYM/ta_hyb.py` | `--rank 128 --alpha 0.5 --interp-alpha 0.3 --multiway-combine mean` | 是 |

- 所有方法声明在 `run_adamms.sh` 的 `METHODS` 表（`名称|合并脚本|是否需要base|out_rel|args`），`--only` 合法值自动从表生成。
- **adamms**：对 `need_merge` 的 key（embed/lm_head/model.norm + 32 层 transformer 权重，`--noLN` 可关掉 LN）做 `(1-α)·W_mplug + α·W_llava`；mplug 的 `multiway.0/1` 分支（k/v/layernorm）同时映射到 llava 同名 key；vision/visual_abstractor/rotary 保留 mplug 原值。
- **task_arith/ties/dare_***：基于 `Llama-2-7b-hf` 的 task vector，mplug 每个 key（含 multiway 分支）去掉 `multiway.*` 段映射到 llava/llama2 同名 key；`ties_merging.py` 新增 `keys_order` 参数按 host shard 层序遍历，避免 .bin 分片反复换入换出。
- **baseline_methods.py**（svd/iso/wudi/wudi2）：模型池 `anchor=Llama-2-7b-hf`，`host=mPLUG-Owl2`，`donor=LLaVA-v1.5`，`W*=W0+α·merged_delta`；合并范围是语言侧 2D 线性层（32 层 × 9 个分支 = 288 个模块，含 mplug k/v multiway 两个分支），其余 host 键（vision/visual_abstractor/embed/lm_head/norm/bias/rotary）原样保留。
- **ta_hyb**：rank=128，band alpha=0.5（方法默认注入强度），interp_alpha=0.3（对齐统一 α）；mplug host 的每个 multiway 分支独立走流水线；输出目录 `<host basename>/ta_hyb_r128_a0p5_ia0p3/`。

---

## 二、惰性加载与内存说明（重要）

原版 `llava2mplugowl*.py` 用 `torch.load` 一次性加载 llava (13.5GB) + mplug (15.5GB) + llama2 (13.5GB)，合并时还会构造多份 task vector / merged 字典，内存峰值很高。本次已改为：

- 新增 `baseline/adamms/lazy_weights.py`：`LazyCheckpoint` 统一支持 **safetensors (mmap)** 与 **PyTorch .bin 分片**（按 shard 惰性 `torch.load` + 有字节上限的 LRU 缓存，默认 2GB；单个大 shard 允许独占缓存）。`llava2mplugowl.py` / `llava2mplugowl_ties_merging.py` / `baseline_methods.py` / `ta_hyb.py` 均已接入。
- 合并按 host 输出 shard 顺序（mplug 的 `pytorch_model-1..33-of-33.bin`，每 shard 一层；shard 33 为 vision/embed/norm/lm_head）逐个写出 `.bin`，写完立即释放该 shard，峰值约 = 最大单个输入 shard + 当前输出 shard（ties 需保留 merged 字典，约 13GB，可接受）；不再整份驻留三个模型。
- `llava2mplugowl_ties_merging.py` 默认 `--donor-cache-gb 16`（llava 两个 shard 共 13.5GB 全部命中，避免多 pass 重复读）；`--host-cache-gb` 默认 2。
- 输出保持 mplug 原格式：33 个 `.bin` shard + `pytorch_model.bin.index.json` 等 side files 软链；dtype 统一按 host (bfloat16) 写回，计算在 fp32 进行。
- 注意 GPU：`baseline_methods.py`（svd/iso/wudi/wudi2）与 `ta_hyb.py` 的 SVD/优化计算默认 `--device auto`，空闲显存 <8GB 会回退 CPU（很慢），建议 GPU 空闲时跑。

---

## 三、模型与目录

| 模型 | 路径 | 用途 |
|------|------|------|
| mPLUG-Owl2-llama2-7B | `~/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b` | host / 目标架构 |
| LLaVA-v1.5-7B | `~/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b` | donor |
| Llama-2-7b-hf | `~/autodl-fs/AdaMMS_downloaded_models/Llama-2-7b-hf` | anchor/base（当前使用官方 `meta-llama/Llama-2-7b-hf` 经 hf-mirror + 有权限 token 下载；亦可用同权重开源镜像 `NousResearch/Llama-2-7b-hf`）。`lazy_weights.LazyCheckpoint` 同时支持 safetensors 与 `.bin` 两种格式，**下载 safetensors 即为完整权重**，`--exclude "*.bin"` 只是避免重复下载约 27GB 的 `.bin` 副本（数据盘仅 ~40GB 余量）；若确实需要 `.bin` 去掉该 exclude 即可 |

```bash
# 官方 meta-llama/Llama-2-7b-hf（gated，需已接受 Llama-2 协议的 token）
# 本机直连 huggingface.co 不可达，必须设置 HF_ENDPOINT=https://hf-mirror.com；
# 不加 --exclude "*.bin" 会额外下载约 27GB bin 权重，容易占满数据盘
cd /root/autodl-fs/AdaMMS_downloaded_models
export HF_ENDPOINT=https://hf-mirror.com
unset HF_HUB_ENABLE_HF_TRANSFER          # 本机 hf_transfer 会报 Io ENOENT
/root/autodl-fs/envs/qwen2vl-merge/bin/huggingface-cli download \
  --token <HF_TOKEN> --resume-download \
  meta-llama/Llama-2-7b-hf --local-dir Llama-2-7b-hf --exclude "*.bin"

# 备选：同权重开源镜像 NousResearch/Llama-2-7b-hf（无需 gated 权限，同样走 hf-mirror）
cd /root/autodl-fs/AdaMMS_downloaded_models
export HF_ENDPOINT=https://hf-mirror.com
unset HF_HUB_ENABLE_HF_TRANSFER
/root/autodl-fs/envs/qwen2vl-merge/bin/huggingface-cli download --resume-download \
  NousResearch/Llama-2-7b-hf --local-dir Llama-2-7b-hf --exclude "*.bin"
```

> 2026-12-31 排查记录 / 2027-01-01 状态：
> - 直连 `huggingface.co` 会报 `FileMetadataError / LocalEntryNotFoundError`（需设置 `HF_ENDPOINT=https://hf-mirror.com`）。
> - 旧 token `hf_uJk...` 在 hf-mirror 访问 gated 仓库返回 401 GatedRepoError；换用具备权限的 token 后 `config.json` 返回 200。
> - 开启 `HF_HUB_ENABLE_HF_TRANSFER=1` 时实测报 `Io: No such file or directory (os error 2)`，故关闭。
> - **已完成**：`~/autodl-fs/AdaMMS_downloaded_models/Llama-2-7b-hf` 已下载完整（safetensors 2 shard：9.3G + 3.3G，config/index/tokenizer 齐全）；`run_adamms.sh --dry-run` 通过。G3 实验尚未启动，待 G1（qwen2vl）`wudi2` 跑完/GPU 空闲后执行。
> - 使用开源镜像 `NousResearch/Llama-2-7b-hf` 时两者 safetensors 权重一致，文档已同步两种方式。

输出与日志（与 qwen2vl 组分开存放，避免方法目录冲突）：

```
/root/autodl-tmp/                                   # 合并产物（评测后默认删除）
  adamms-llava2mplug-alpha0.3/
  task_arith-llava2mplug-alpha0.3/
  ...
  mplug-owl2-llama2-7b/ta_hyb_r128_a0p5_ia0p3/      # ta_hyb 嵌套目录

/root/autodl-fs/results/mplugowl/
  lmms_eval_logs/{method}/{timestamp}_results.json + samples
  logs/latest -> <timestamp>/
    run.log
    merge/{method}.log
    eval/{method}/{task}.attempt{1..3}.log / .offline.log
```

> 如需与 qwen2vl 组结果放一起，可改 `run_adamms.sh` 里的 `RESULT_DIR`（注意 `lmms_eval_logs/{method}` 会与 G1 同名方法冲突，建议保持独立）。

评测数据集（lmms-eval 任务名）：`mmmu_val mme mmstar ocrbench textvqa_val ok_vqa_val2014 gqa vizwiz_vqa_val`。与原需求里的 `seedbench` 对齐说明同 qwen2vl 组：SEED-Bench 因 17,990 条 / 26GB / 约 14 小时改为 `mmstar`；如必须 seedbench，将 `LMMS_DATASETS` 中的 `mmstar` 替换为 `seedbench` 并预下载数据。

---

## 四、运行

```bash
# 全量 10 方法（已完成的 (方法,8 数据集) 会直接跳过并打印已有结果目录）
screen -S adamms_mplug
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh

# 只跑某个方法
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only adamms
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only ties
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only svd

# 前置检查（不合并/不评测）
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --dry-run
# 保留合并权重 / 强制重评 / 数据集走代理
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --keep-weights
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --force
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --proxy
```

断点续跑：脚本先扫描 `lmms_eval_logs/{method}/*/*_results.json`，若 8 个任务都已有结果则跳过合并与评测并打印 `已有结果位置: ...`；只缺部分任务时保留合并流程、只补跑缺的任务。`--force` 强制全部重评。

### 查看日志

```bash
tail -f /root/autodl-fs/results/mplugowl/logs/latest/run.log
ls -t /root/autodl-fs/results/mplugowl/logs/ | head
tail -f /root/autodl-fs/results/mplugowl/logs/latest/merge/adamms.log
tail -f /root/autodl-fs/results/mplugowl/logs/latest/eval/adamms/mmmu_val.attempt1.log
ls -t /root/autodl-fs/results/mplugowl/logs/latest/eval/adamms/
screen -r adamms_mplug
```

### 单独运行合并脚本（调试用）

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-fs/envs/lmms-mplug
cd /root/autodl-fs/HYM/baseline/adamms

# adamms
python3 llava2mplugowl.py --output /root/autodl-tmp/adamms-llava2mplug-alpha0.3 \
  --alpha 0.3 --interpolation \
  --base-mplug /root/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b \
  --base-llava /root/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b

# ties / task_arith / dare_*
python3 llava2mplugowl_ties_merging.py --output /root/autodl-tmp/ties-llava2mplug-alpha0.3 \
  --alpha 0.3 --strategy ties -K 0.5 --tiesalpha 0.3 \
  --base-mplug ... --base-llava ... --base-llama2 .../Llama-2-7b-hf

# svd / iso / wudi / wudi2
python3 baseline_methods.py --method svd \
  --anchor-model .../Llama-2-7b-hf --host-model .../mplug-owl2-llama2-7b \
  --donor-model .../llava-v1.5-7b \
  --output /root/autodl-tmp/svd-llava2mplug-alpha0.3 --alpha 0.3
```

---

## 五、关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| α | 0.3 | 统一插值系数 |
| K | 0.5 | TIES/DARE 保留比例 |
| tiesalpha | 0.3 | baseline 合并强度 |
| wudi / wudi2 | iter=300, lr=1e-5 (Adam) / lr=1e-4 (SGD, mom=0.9) | 同 qwen2vl 组 |
| ta_hyb | rank=128 / alpha=0.5 / interp_alpha=0.3 / combine=mean | 同 qwen2vl 组 |
| batch_size | 1 | 7B 模型 + 4090 |
| 评测框架 | lmms-eval (`mplug_owl2`) | 不使用 flash_attn（lmms-mplug 未装，model_args 仅 `pretrained=...`） |
| 磁盘策略 | 合并→评测→删除 | 每个产物 ~15.5GB；`--keep-weights` 可保留 |
