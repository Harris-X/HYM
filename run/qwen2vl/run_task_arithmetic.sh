#!/bin/bash
###############################################################################
# AdaMMS: LLaVA-OneVision-Qwen → Qwen2-VL
# Task Arithmetic 合并 + 8 数据集评测 一键脚本
#
# 合并方法: Task Arithmetic (ties_merging.py 的 do_merging_strategy)
#   strategy=task_arithmetic, K=0.5, tiesalpha=0.5
#
# 评测数据集（论文 §4.3, Qwen2-VL 架构）:
#   VLMEvalKit: MMMU_DEV_VAL, MME, MMStar, OCRBench, TextVQA_VAL
#   lmms-eval:  ok_vqa_val2014, gqa, vizwiz_vqa_val
#
# 用法:
#   bash run_task_arithmetic.sh
#
# 查看进度:
#   tail -f /root/autodl-fs/results/adamms/task_arithmetic/run.log
###############################################################################
set -euo pipefail

# ========================= 配置区 =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_DIR="${HYM_ROOT}"
MERGE_DIR="${HYM_ROOT}/baseline/adamms"
ENV_PATH="/root/autodl-fs/envs/qwen2vl-merge"
VLMEVAL_REPO="/root/autodl-fs/VLMEvalKit-full"

# 模型路径
QWEN2_VL_PATH="/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct"
LLAVA_OV_PATH="/root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si"
QWEN2_7B_PATH="/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct"

# 合并参数
STRATEGY="task_arithmetic"
ALPHA=0.5
K=0.5
TIESALPHA=0.5

# 输出路径
MERGED_MODEL="/root/autodl-tmp/task_arithmetic-K-0.5-llava2qwen"
RESULT_DIR="/root/autodl-fs/results/adamms/task_arithmetic"
VLMEVAL_RESULT_DIR="${RESULT_DIR}/vlmevalkit"
LMMS_EVAL_RESULT_DIR="${RESULT_DIR}/lmms_eval"
LOG_FILE="${RESULT_DIR}/run.log"

# GPU
export CUDA_VISIBLE_DEVICES=0

# 数据集/环境 (与 run_adamms.sh 对齐: 缓存复用 + 实时日志)
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-fs/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
export HF_TOKEN=$(cat /root/autodl-fs/huggingface/token 2>/dev/null || echo "")
export PYTHONUNBUFFERED=1
# VLMEvalKit 的数据/图片落大容量盘 (默认 $HOME/LMUData 在 30G 系统盘上)
export LMUData=/root/autodl-tmp/LMUData

# 颜色
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $(date '+%H:%M:%S') $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $(date '+%H:%M:%S') $*"; }
error() { echo -e "${RED}[ERROR]${NC} $(date '+%H:%M:%S') $*"; }
step()  { echo -e "${BLUE}[STEP]${NC} $(date '+%H:%M:%S') $*"; }

# ========================= 初始化 =========================
mkdir -p "${VLMEVAL_RESULT_DIR}" "${LMMS_EVAL_RESULT_DIR}"
LOG_FILE_REDIRECT="${LOG_FILE}"

# 激活环境
CONDA_BASE="$(conda info --base 2>/dev/null || echo '/root/miniconda3')"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$ENV_PATH"

# 同时输出到终端和日志文件 (stdbuf -o0 让 tee 不攒缓冲, 日志实时落盘)
exec > >(stdbuf -o0 tee -a "$LOG_FILE_REDIRECT") 2>&1

info "========================================"
info "AdaMMS: Task Arithmetic 合并 + 评测"
info "========================================"
info "Strategy: ${STRATEGY}, K=${K}, alpha=${ALPHA}"
info "合并产物: ${MERGED_MODEL}"
info "结果目录: ${RESULT_DIR}"
info "日志文件: ${LOG_FILE}"
echo ""

# ========================= 前置检查 =========================
step "0/3: 前置检查"

for p in "$QWEN2_VL_PATH" "$LLAVA_OV_PATH" "$QWEN2_7B_PATH"; do
    if [ ! -d "$p" ]; then
        error "模型路径不存在: $p"
        if [ "$p" == "$QWEN2_7B_PATH" ]; then
            error "Qwen2-7B-Instruct 是 Task Arithmetic 的 base 模型（用于计算 task vector），必须先下载："
            error "  huggingface-cli download Qwen/Qwen2-7B-Instruct --local-dir $p"
        fi
        exit 1
    fi
    info "  ✓ $p"
done

if [ ! -f "${MERGE_DIR}/ties_merging.py" ]; then
    error "ties_merging.py 不存在: ${MERGE_DIR}/ties_merging.py"
    exit 1
fi
info "  ✓ ties_merging.py"

# ========================= Step 1: 合并模型 =========================
step "1/3: Task Arithmetic 合并 (strategy=${STRATEGY}, K=${K})"

if [ -f "${MERGED_MODEL}/model-00001-of-00005.safetensors" ]; then
    info "合并产物已存在，跳过合并: ${MERGED_MODEL}"
else
    info "开始合并..."
    cd "$MERGE_DIR"

    export QWEN2_VL_PATH QWEN2_7B_PATH LLAVA_OV_PATH

    python3 -u llava-qwen2qwenvl_ties_merging.py \
        --output "$MERGED_MODEL" \
        --strategy "$STRATEGY" \
        --alpha "$ALPHA" \
        -K "$K" \
        --tiesalpha "$TIESALPHA"

    info "合并完成: ${MERGED_MODEL}"
    ls -lh "${MERGED_MODEL}"/*.safetensors 2>/dev/null | head -5
fi
echo ""

# ========================= Step 2: VLMEvalKit 评测 =========================
step "2/3: VLMEvalKit 评测 (MMMU, MME, MMStar, OCRBench, TextVQA)"

VLMEVAL_DATASETS="MMMU_DEV_VAL MME MMStar OCRBench TextVQA_VAL"

cd "$VLMEVAL_REPO"
export MERGED_MODEL_PATH="$MERGED_MODEL"

for dataset in $VLMEVAL_DATASETS; do
    info "  VLMEvalKit: ${dataset} ..."

    python3 -u run.py \
        --data "$dataset" \
        --model AdaMMS-Qwen2VL-Merged \
        --work-dir "$VLMEVAL_RESULT_DIR" \
        --verbose 2>&1 || {
            warn "  ${dataset} 评测出错，继续下一个"
        }

    info "  ${dataset} 完成"
done

info "VLMEvalKit 评测完成，结果在: ${VLMEVAL_RESULT_DIR}"
echo ""

# ========================= Step 3: lmms-eval 评测 =========================
step "3/3: lmms-eval 评测 (OK-VQA, GQA, VizWiz)"

LMMS_DATASETS="ok_vqa_val2014 gqa vizwiz_vqa_val"

cd "$REPO_DIR"

for task in $LMMS_DATASETS; do
    info "  lmms-eval: ${task} ..."

    python3 -u -m lmms_eval \
        --model qwen2_vl \
        --model_args "pretrained=${MERGED_MODEL}" \
        --tasks "$task" \
        --batch_size 1 \
        --log_samples \
        --log_samples_suffix "task_arithmetic_${task}" \
        --output_path "$LMMS_EVAL_RESULT_DIR" 2>&1 || {
            warn "  ${task} 评测出错，继续下一个"
        }

    info "  ${task} 完成"
done

info "lmms-eval 评测完成，结果在: ${LMMS_EVAL_RESULT_DIR}"
echo ""

# ========================= 汇总 =========================
info "========================================"
info "全部完成！"
info "========================================"
echo ""
echo "合并模型: ${MERGED_MODEL}"
echo ""
echo "VLMEvalKit 结果: ${VLMEVAL_RESULT_DIR}"
ls -la "${VLMEVAL_RESULT_DIR}"/ 2>/dev/null | grep -E "\.xlsx|\.csv|\.json" | head -10
echo ""
echo "lmms-eval 结果: ${LMMS_EVAL_RESULT_DIR}"
ls -la "${LMMS_EVAL_RESULT_DIR}"/ 2>/dev/null | head -10
echo ""
echo "完整日志: ${LOG_FILE}"
