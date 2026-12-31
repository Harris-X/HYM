#!/bin/bash
###############################################################################
# 预下载 lmms-eval 8 个任务所需的数据集并构建 arrow 缓存
# 实际工作由 preload_datasets.py 完成（只下载需要的 config，参数与任务 yaml 对齐）
#
# 用法:
#   bash /root/autodl-fs/HYM/run/qwen2vl/preload_datasets.sh          # 直连 hf-mirror
#   bash /root/autodl-fs/HYM/run/qwen2vl/preload_datasets.sh --proxy   # 走本机 clash
#   或先在终端执行 proxy_on 再运行（已设置的 http_proxy/https_proxy 会被继承）
###############################################################################
set -uo pipefail

USE_PROXY=false
for arg in "$@"; do
    case "$arg" in
        --proxy) USE_PROXY=true ;;
        -h|--help)
            echo "用法: bash preload_datasets.sh [--proxy]"
            exit 0 ;;
    esac
done

# HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-fs/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_TOKEN=$(cat "${HF_HOME}/token" 2>/dev/null || echo "")
# 保持线上下载（不设置 HF_HUB_OFFLINE / HF_DATASETS_OFFLINE）
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE

if [ "$USE_PROXY" = true ]; then
    export CLASH_HTTP_PORT="${CLASH_HTTP_PORT:-7890}"
    export http_proxy="http://127.0.0.1:${CLASH_HTTP_PORT}"
    export https_proxy="http://127.0.0.1:${CLASH_HTTP_PORT}"
    export all_proxy="socks5://127.0.0.1:${CLASH_HTTP_PORT}"
    export no_proxy="localhost,127.0.0.1,localaddress,.localdomain.com,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
fi

# 激活环境
CONDA_BASE="$(conda info --base 2>/dev/null || echo '/root/miniconda3')"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate /root/autodl-fs/envs/qwen2vl-merge

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[INFO] HF_ENDPOINT=${HF_ENDPOINT}"
echo "[INFO] 代理: ${https_proxy:-未设置(直连镜像)}"
echo "[INFO] 磁盘: $(df -h "${HF_HOME}" | tail -1 | awk '{print $4 " 可用 / " $2 " 总量"}')"

python3 "${SCRIPT_DIR}/preload_datasets.py"
rc=$?

echo ""
echo "[INFO] HF 缓存目录: ${HF_HOME}/datasets ($(du -sh "${HF_HOME}/datasets" 2>/dev/null | awk '{print $1}'))"
echo "[INFO] 磁盘: $(df -h "${HF_HOME}" | tail -1 | awk '{print $4 " 可用 / " $2 " 总量"}')"
exit ${rc}
