# Task Arithmetic 合并 + 评测 一键运行指南

> **模型对**: LLaVA-OneVision-Qwen → Qwen2-VL
> **合并方法**: Task Arithmetic（`llava-qwen2qwenvl_ties_merging.py`）
> **评测**: 论文 §4.3 的 8 个数据集（Qwen2-VL 架构口径）

## 快速开始

```bash
# 1. 确保环境已安装（见 SETUP_GUIDE.md）
conda activate /root/autodl-fs/envs/qwen2vl-merge

# 2. 确保 Qwen2-7B-Instruct 已下载（Task Arithmetic 的 base 模型）
ls ~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct/model-*.safetensors
# 如果不存在：
huggingface-cli download Qwen/Qwen2-7B-Instruct --local-dir ~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct

# 3. 一键运行
cd /root/autodl-fs/HYM/run/qwen2vl
bash run_task_arithmetic.sh
```

## 查看进度

脚本运行时日志同时输出到终端和日志文件：

```bash
# 实时查看日志
tail -f /root/autodl-fs/results/adamms/task_arithmetic/run.log

# 查看最后 50 行
tail -50 /root/autodl-fs/results/adamms/task_arithmetic/run.log
```

日志中关键字：
- `[STEP] 0/3` — 前置检查
- `[STEP] 1/3` — Task Arithmetic 合并中
- `[STEP] 2/3` — VLMEvalKit 评测中（MMMU → MME → MMStar → OCRBench → TextVQA）
- `[STEP] 3/3` — lmms-eval 评测中（OK-VQA → GQA → VizWiz）
- `全部完成！` — 全部结束

## 脚本流程

```
run_task_arithmetic.sh
│
├── Step 0: 前置检查
│   ├── 检查 Qwen2-VL-7B-Instruct 路径
│   ├── 检查 llava-onevision-qwen2-7b-si 路径
│   ├── 检查 Qwen2-7B-Instruct 路径（base 模型）
│   └── 检查 ties_merging.py
│
├── Step 1: Task Arithmetic 合并
│   ├── 加载 Qwen2-VL-7B-Instruct（目标架构）
│   ├── 加载 llava-onevision-qwen2-7b-si（源模型）
│   ├── 加载 Qwen2-7B-Instruct（base 语言模型）
│   ├── 计算两个模型的 task vector（模型 - base）
│   ├── Task Arithmetic 合并：mean(task_vectors)
│   ├── 合并结果 + base → 最终权重
│   ├── 保存为 safetensors 分片
│   └── 软链接 config/tokenizer/preprocessor
│   → 产物: /root/autodl-tmp/task_arithmetic-K-0.5-llava2qwen/
│
├── Step 2: VLMEvalKit 评测（5 个数据集，逐个运行）
│   ├── MMMU_DEV_VAL    — 认知与推理
│   ├── MME             — 综合评测
│   ├── MMStar          — 综合评测
│   ├── OCRBench        — 文字密集型 VQA
│   └── TextVQA_VAL     — 文字密集型 VQA
│   → 结果: /root/autodl-fs/results/adamms/task_arithmetic/vlmevalkit/
│
└── Step 3: lmms-eval 评测（3 个数据集，逐个运行）
    ├── ok_vqa_val2014   — 认知与推理
    ├── gqa              — 认知与推理
    └── vizwiz_vqa_val   — 综合评测
    → 结果: /root/autodl-fs/results/adamms/task_arithmetic/lmms_eval/
```

## 合并参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `--strategy` | `task_arithmetic` | 合并策略：对两个模型的 task vector 取均值 |
| `--alpha` | `0.5` | 插值系数（strategy 模式下不直接生效） |
| `-K` | `0.5` | Top-K 比例（task_arithmetic 不使用，仅 ties/dare 生效） |
| `--tiesalpha` | `0.5` | 合并缩放系数 |

## 输入模型

| 模型 | 路径 | 用途 |
|------|------|------|
| Qwen2-VL-7B-Instruct | `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct` | 目标架构（合并产物继承此架构） |
| llava-onevision-qwen2-7b-si | `~/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si` | 源模型（被合并进目标） |
| Qwen2-7B-Instruct | `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct` | Base 语言模型（计算 task vector 的基准） |

## 输出

| 类型 | 路径 |
|------|------|
| 合并模型 | `/root/autodl-tmp/task_arithmetic-K-0.5-llava2qwen/` |
| VLMEvalKit 结果 | `/root/autodl-fs/results/adamms/task_arithmetic/vlmevalkit/` |
| lmms-eval 结果 | `/root/autodl-fs/results/adamms/task_arithmetic/lmms_eval/` |
| 完整日志 | `/root/autodl-fs/results/adamms/task_arithmetic/run.log` |

## 评测框架选择依据

论文附录 C「Evaluation Details」原文口径：Qwen2-VL 架构下，MMMU、MME、SEEDBench、OCRBench、TextVQA 用 VLMEvalKit；OK-VQA、GQA、VizWiz 用 LMMs-Eval。本仓库已把 SEEDBench 替换为 MMStar（`SEEDBench_IMG` → `MMStar`，与 `run_adamms.sh` 的 `seedbench` → `mmstar` 替换保持一致）。

| 数据集 | 能力分类 | 评测框架 | 框架内名称 |
|--------|----------|----------|-----------|
| MMMU | 认知与推理 | VLMEvalKit | `MMMU_DEV_VAL` |
| MME | 综合评测 | VLMEvalKit | `MME` |
| MMStar | 综合评测 | VLMEvalKit | `MMStar` |
| OCRBench | 文字密集型 VQA | VLMEvalKit | `OCRBench` |
| TextVQA | 文字密集型 VQA | VLMEvalKit | `TextVQA_VAL` |
| OK-VQA | 认知与推理 | lmms-eval | `ok_vqa_val2014` |
| GQA | 认知与推理 | lmms-eval | `gqa` |
| VizWiz | 综合评测 | lmms-eval | `vizwiz_vqa_val` |

## 后台运行

如果不想在终端等待，可以后台运行：

```bash
nohup bash run_task_arithmetic.sh > /dev/null 2>&1 &
echo $!  # 记录 PID

# 查看进度
tail -f /root/autodl-fs/results/adamms/task_arithmetic/run.log
```

## 查看评测结果

### VLMEvalKit 结果

VLMEvalKit 会生成 `.xlsx` 文件（推理记录）和 `_结果.xlsx`（评测分数）：

```bash
ls /root/autodl-fs/results/adamms/task_arithmetic/vlmevalkit/
# 例如: AdaMMS-Qwen2VL-Merged_MMMU_DEV_VAL.xlsx
#       AdaMMS-Qwen2VL-Merged_MME.xlsx
```

### lmms-eval 结果

lmms-eval 生成 JSON 格式的结果文件：

```bash
ls /root/autodl-fs/results/adamms/task_arithmetic/lmms_eval/
# 结果在 JSON 文件中，包含每个样本的预测和分数
```
