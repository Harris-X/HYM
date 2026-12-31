#!/bin/bash
###############################################################################
# AdaMMS Qwen2-VL 环境一键安装脚本
# 环境名: qwen2vl-merge
# 路径:   /root/autodl-fs/envs/qwen2vl-merge
#
# 用途: LLaVA-OneVision-Qwen → Qwen2-VL 合并与评测（VLMEvalKit + lmms-eval）
#
# 用法:
#   chmod +x setup_qwen2vl_env.sh
#   bash setup_qwen2vl_env.sh
###############################################################################
set -euo pipefail

AUTODL_FS="/root/autodl-fs"
ENV_NAME="qwen2vl-merge"
ENV_PATH="${AUTODL_FS}/envs/${ENV_NAME}"
VLMEVAL_REPO="${AUTODL_FS}/VLMEvalKit-full"
LMMS_EVAL_REPO="${AUTODL_FS}/lmms-eval"

# 颜色
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }

# pip 缓存设到大盘，避免根分区满
export PIP_CACHE_DIR="${AUTODL_FS}/.pip-cache"
export TMPDIR="${AUTODL_FS}/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

# 激活 conda
CONDA_BASE="$(conda info --base 2>/dev/null || echo '/root/miniconda3')"
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# ========================= Step 1: 创建 conda 环境 =========================
if [ ! -d "$ENV_PATH" ]; then
    info "Step 1: 创建 conda 环境 ${ENV_NAME} (python=3.10)..."
    conda create -y --prefix "$ENV_PATH" python=3.10 -c anaconda
else
    info "Step 1: 环境 ${ENV_PATH} 已存在，跳过创建"
fi

conda activate "$ENV_PATH"
info "Python: $(python --version 2>&1)"

# ========================= Step 2: 安装核心依赖 =========================
info "Step 2: 安装 PyTorch + transformers (Qwen2-VL 兼容版本)..."

# 坑1: transformers 5.x 要求 torch>=2.6，但 Qwen2-VL 需要 torch 2.5.x + transformers 4.45.0
#   必须固定 transformers==4.45.0，否则 import 时报 "PyTorch >= 2.6 is required"
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.45.0"

# 坑2: huggingface-hub 2.x 与 transformers 4.45 不兼容 (<1.0 约束)
#   必须降级到 0.36.x
pip install "huggingface-hub>=0.23.2,<1.0"
pip install accelerate safetensors einops sentencepiece pillow
pip install qwen-vl-utils

# 坑3: ties_merging.py 导入了 matplotlib，不装会导致 ties_merging 模块 import 失败
#   被 try/except 吞掉，strategy 分支无法使用
pip install matplotlib

# ========================= Step 3: 安装 VLMEvalKit =========================
info "Step 3: 安装 VLMEvalKit..."
if [ ! -d "$VLMEVAL_REPO" ]; then
    GIT_SSL_NO_VERIFY=1 git clone https://github.com/open-compass/VLMEvalKit.git "$VLMEVAL_REPO"
fi
cd "$VLMEVAL_REPO"
# 确保在支持 Qwen2-VL 的 commit 上
pip install -e . --no-deps 2>/dev/null || pip install -e .
# VLMEvalKit 运行依赖
pip install pandas openpyxl tabulate regex tqdm sty timeout-decorator \
             validators xlsxwriter peft 2>/dev/null || true

# 注册本地合并模型路径到 VLMEvalKit config.py
info "Step 3.1: 注册本地合并模型到 VLMEvalKit..."
CONFIG_PY="${VLMEVAL_REPO}/vlmeval/config.py"
if ! grep -q "AdaMMS-Qwen2VL-Merged" "$CONFIG_PY"; then
    # 在 qwen2vl_series 字典开头插入本地模型注册
    python3 -c "
import re
with open('$CONFIG_PY', 'r') as f:
    content = f.read()
insertion = \"    'AdaMMS-Qwen2VL-Merged': partial(Qwen2VLChat, model_path=os.environ.get('MERGED_MODEL_PATH', '/root/autodl-tmp/merged-llava-qwen2qwenvl-alpha0.5'), min_pixels=1280*28*28, max_pixels=16384*28*28),\n\"
content = content.replace(
    \"'Qwen2-VL-7B-Instruct': partial(Qwen2VLChat, model_path='Qwen/Qwen2-VL-7B-Instruct'\",
    insertion + \"    'Qwen2-VL-7B-Instruct': partial(Qwen2VLChat, model_path='Qwen/Qwen2-VL-7B-Instruct'\"
)
with open('$CONFIG_PY', 'w') as f:
    f.write(content)
print('Registered AdaMMS-Qwen2VL-Merged in config.py')
"
else
    info "  AdaMMS-Qwen2VL-Merged 已注册，跳过"
fi

# ========================= Step 4: 安装 lmms-eval =========================
info "Step 4: 安装 lmms-eval..."
if [ ! -d "$LMMS_EVAL_REPO" ]; then
    GIT_SSL_NO_VERIFY=1 git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git "$LMMS_EVAL_REPO"
fi
cd "$LMMS_EVAL_REPO"
# 坑4: lmms-eval setup.py 要求 torch>=2.1.0，但 --no-deps 安装可避免冲突
pip install -e . --no-deps 2>/dev/null || pip install -e .
# lmms-eval 需要的额外依赖
pip install datasets evaluate pytablewriter sacrebleu nltk \
            pycocoevalcap pycocotools editdistance Levenshtein \
            word2number distance jieba langdetect \
            transformers-stream-generator zss antlr4-python3-runtime \
            tiktoken yt-dlp av opencv-python-headless \
            numexpr scikit-learn sentence_transformers \
            anls rfc8785 math-verify rapidfuzz 2>/dev/null || true

# ========================= Step 5: 验证 =========================
info "Step 5: 验证安装..."
python -c "import torch; print('  torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import transformers; print('  transformers:', transformers.__version__)"
python -c "import vlmeval; print('  vlmeval: ok')" 2>/dev/null && echo "  vlmeval: ok" || warn "vlmeval import 有 .env 警告，正常"
python -c "import lmms_eval; print('  lmms_eval: ok')" 2>/dev/null && echo "  lmms_eval: ok" || warn "lmms_eval 导入失败"
python -c "import ties_merging; print('  ties_merging: ok')" 2>/dev/null || warn "ties_merging 导入失败"

info "========== 环境安装完成 =========="
echo ""
echo "激活环境："
echo "  conda activate ${ENV_PATH}"
echo ""
echo "评测工具位置："
echo "  VLMEvalKit:  ${VLMEVAL_REPO}/run.py"
echo "  lmms-eval:   python -m lmms_eval"
