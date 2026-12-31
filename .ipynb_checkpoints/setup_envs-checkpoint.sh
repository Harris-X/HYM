#!/usr/bin/env bash
###############################################################################
# AutoDL 多模态模型融合/评测环境一键安装与适配脚本
#
# 覆盖两个环境：
#   1) qwen2vl-merge : torch 2.5.1+cu121, transformers 4.45.0
#                      用于 Qwen2-VL / LLaVA-OneVision-Qwen2 合并与评测
#   2) lmms-mplug    : torch 2.0.1+cu117, torchvision 0.15.2, transformers 4.31.0
#                      用于 mPLUG-Owl2 / LLaVA-v1.5 评测（含 mplug_owl2 适配器）
#
# 主要修复/适配（详见同目录 ENV_SETUP_GUIDE.md）：
#   - pip 缓存/临时目录重定向到 /root/autodl-fs，避免根分区 30GB 被撑满
#   - 固定 numpy==1.26.4、huggingface_hub==0.25.2、datasets==2.16.1 等版本
#   - qwen2vl-merge: transformers 4.45 smart_resize 小图 clamp 补丁
#   - qwen2vl-merge: lmms-eval build_all_requests 流式化补丁（避免长任务 OOM）
#   - lmms-eval: 新增 mplug_owl2 模型适配器（mPLUG-Owl2 评测）
#   - lmms-mplug: transformers 4.31 兼容 LLaVA-NeXT（忽略 attn_implementation）
#   - lmms-mplug: 清理历史误装的 torch 2.14/cu13 栈，恢复 torch 2.0.1+cu117
#   - VLMEvalKit: config.py 缺 import os 修复 + 本地合并模型注册
#
# 用法：
#   bash setup_envs.sh [选项]
# 选项：
#   --skip-qwen2vl         不安装/修改 qwen2vl-merge 环境（正在跑实验时建议使用）
#   --skip-mplug           不安装/修改 lmms-mplug 环境
#   --proxy                安装/下载时走本机 Clash/Mihomo 代理 127.0.0.1:7890
#   --with-proxy           启动/更新本机 Clash 代理（先执行 setup_proxy.sh）
#   --preload-datasets     预下载 lmms-eval 8 个任务的数据集（约 93GB，可选）
#   --must-preload-datasets 预下载数据集失败时退出（默认仅告警）
#   --force-qwen           即使检测到 qwen2vl-merge 正在被进程使用也继续（慎用）
#   --validate-only        只做环境检查，不安装/修改
#   --dry-run              只打印将要执行的操作，不做任何修改
#   -h, --help             显示帮助
###############################################################################
set -euo pipefail

# ============================ 路径与版本配置 ============================
AUTODL_FS="${AUTODL_FS:-/root/autodl-fs}"
AUTODL_TMP="${AUTODL_TMP:-/root/autodl-tmp}"
HYM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ENVS_DIR="${AUTODL_FS}/envs"
QWEN_ENV="${ENVS_DIR}/qwen2vl-merge"
MPLUG_ENV="${ENVS_DIR}/lmms-mplug"

LLAVA_SRC="${AUTODL_FS}/LLaVA-NeXT"
LLAVA_MPLUG_SRC="${AUTODL_FS}/LLaVA-NeXT-mplug"
LMMS_EVAL_SRC="${AUTODL_FS}/lmms-eval"
LMMS_EVAL_MPLUG_SRC="${AUTODL_FS}/lmms-eval-mplug"
VLMEVAL_SRC="${AUTODL_FS}/VLMEvalKit-full"
MPLUG_OWL_SRC="${AUTODL_FS}/mPLUG-Owl"

HF_HOME="${AUTODL_FS}/huggingface"
HF_TOKEN_FILE="${HF_HOME}/token"
PIP_CACHE="${AUTODL_FS}/tmp/pip_cache"
PIP_TMP="${AUTODL_FS}/tmp/pip_tmp"
CONSTRAINTS_QWEN="${AUTODL_FS}/tmp/constraints-qwen2vl.txt"
CONSTRAINTS_MPLUG="${AUTODL_FS}/tmp/constraints-lmms-mplug.txt"

PROXY_PORT="${CLASH_HTTP_PORT:-7890}"
SETUP_PROXY_SCRIPT="${AUTODL_FS}/setup_proxy.sh"

# qwen2vl-merge 固定版本
QWEN_TORCH="2.5.1"
QWEN_TORCHVISION="0.20.1"
QWEN_TRANSFORMERS="4.45.0"
QWEN_ACCELERATE="0.34.0"
QWEN_NUMPY="1.26.4"
QWEN_HUB="0.25.2"
QWEN_OPENCV="4.10.0.84"
QWEN_MOVIEPY="1.0.3"
QWEN_DATASETS="2.16.1"
QWEN_SENTENCE_TRANSFORMERS="2.7.0"
QWEN_FLASH_ATTN="2.7.4.post1"

# lmms-mplug 固定版本
MPLUG_TORCH="2.0.1"
MPLUG_TORCHVISION="0.15.2"
MPLUG_TRANSFORMERS="4.31.0"
MPLUG_ACCELERATE="0.21.0"
MPLUG_TOKENIZERS="0.13.3"
MPLUG_BITSANDBYTES="0.41.0"
MPLUG_NUMPY="1.26.4"
MPLUG_HUB="0.25.2"
MPLUG_TIMM="0.6.13"
MPLUG_SENTENCEPIECE="0.1.99"

# 代码基线 commit
LMMS_EVAL_COMMIT="f0b6a8ea"   # 2024-09-22 [Model] support Qwen2 VL
VLMEVAL_COMMIT="c83968e"      # 2024-09-24 [Fix] Fix Qwen2-VL
LLAVA_COMMIT="bce12e4"        # LLaVA-NeXT 1.7.0.dev0

# ============================ 选项解析 ============================
DRY_RUN=false
VALIDATE_ONLY=false
SKIP_QWEN=false
SKIP_MPLUG=false
USE_PROXY=false
WITH_PROXY=false
PRELOAD_DATASETS=false
MUST_PRELOAD=false
FORCE_QWEN=false

usage() {
    sed -n '2,45p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --skip-qwen2vl) SKIP_QWEN=true ;;
        --skip-mplug) SKIP_MPLUG=true ;;
        --proxy) USE_PROXY=true ;;
        --with-proxy) WITH_PROXY=true; USE_PROXY=true ;;
        --preload-datasets) PRELOAD_DATASETS=true ;;
        --must-preload-datasets) PRELOAD_DATASETS=true; MUST_PRELOAD=true ;;
        --force-qwen) FORCE_QWEN=true ;;
        --validate-only) VALIDATE_ONLY=true ;;
        --dry-run) DRY_RUN=true ;;
        -h|--help) usage; exit 0 ;;
        *) echo "未知参数: $1（使用 --help 查看用法）" >&2; exit 1 ;;
    esac
    shift
done

# ============================ 基础工具 ============================
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }
info2() { echo -e "${BLUE}[INFO]${NC} $*"; }

run() {
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] $*"
    else
        "$@"
    fi
}

info "HYM_ROOT=${HYM_ROOT}"
info "AUTODL_FS=${AUTODL_FS}  AUTODL_TMP=${AUTODL_TMP}"

if [ ! -d "$AUTODL_FS" ]; then
    error "${AUTODL_FS} 不存在，请在 AutoDL 实例中运行本脚本"
    exit 1
fi

# ---------- 代理与 HF 环境变量 ----------
if [ "$WITH_PROXY" = true ]; then
    if [ -x "$SETUP_PROXY_SCRIPT" ] || [ -f "$SETUP_PROXY_SCRIPT" ]; then
        info "执行 ${SETUP_PROXY_SCRIPT} 配置 Clash 代理..."
        if [ "$DRY_RUN" = false ]; then
            bash "$SETUP_PROXY_SCRIPT" || warn "代理配置脚本返回非 0，继续尝试后续步骤"
        else
            echo "[dry-run] bash $SETUP_PROXY_SCRIPT"
        fi
    else
        warn "未找到 ${SETUP_PROXY_SCRIPT}；请在当前机器配置好 Clash（127.0.0.1:${PROXY_PORT}）后重试"
    fi
fi

if [ "$USE_PROXY" = true ]; then
    export http_proxy="http://127.0.0.1:${PROXY_PORT}"
    export https_proxy="http://127.0.0.1:${PROXY_PORT}"
    export all_proxy="socks5://127.0.0.1:${PROXY_PORT}"
    export no_proxy="localhost,127.0.0.1,localaddress,.localdomain.com,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
    info "已启用本机代理 127.0.0.1:${PROXY_PORT}"
fi

# 有代理时默认走 huggingface.co，否则走 hf-mirror（可被已有环境变量覆盖）
if [ -n "${https_proxy:-}${HTTPS_PROXY:-}" ]; then
    DEFAULT_HF_ENDPOINT="https://huggingface.co"
else
    DEFAULT_HF_ENDPOINT="https://hf-mirror.com"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-$DEFAULT_HF_ENDPOINT}"
export HF_HOME="$(readlink -f "$HF_HOME" 2>/dev/null || echo "$HF_HOME")"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE || true
if [ -z "${HF_TOKEN:-}" ] && [ -f "$HF_TOKEN_FILE" ]; then
    export HF_TOKEN="$(cat "$HF_TOKEN_FILE")"
fi
info "HF_ENDPOINT=${HF_ENDPOINT}  HF_HOME=${HF_HOME}  HF_TOKEN=$([ -n "${HF_TOKEN:-}" ] && echo 已设置 || echo 未设置)"

# ---------- 磁盘/缓存重定向（关键：根分区只有 30G） ----------
if [ "$DRY_RUN" = false ]; then
    mkdir -p "$PIP_CACHE" "$PIP_TMP" "$HF_HOME"
fi
export TMPDIR="$PIP_TMP"
export PIP_CACHE_DIR="$PIP_CACHE"
export GIT_SSL_NO_VERIFY=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

# ---------- conda ----------
CONDA_BASE="$(conda info --base 2>/dev/null || echo /root/miniconda3)"
if [ ! -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
    error "未找到 conda（尝试 ${CONDA_BASE}/etc/profile.d/conda.sh 失败）"
    exit 1
fi
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# ============================ 通用辅助函数 ============================
ensure_repo() {
    local url="$1" dir="$2" commit="${3:-}" label="${4:-$2}"
    if [ ! -d "$dir/.git" ]; then
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] git clone $url $dir"
            return 0
        fi
        info "克隆 ${label} -> ${dir}"
        mkdir -p "$(dirname "$dir")"
        git clone "$url" "$dir"
    else
        info "${label} 已存在: ${dir}（跳过 clone）"
    fi

    if [ "$DRY_RUN" = true ] && [ ! -d "$dir/.git" ]; then
        return 0
    fi

    if [ -n "$commit" ]; then
        if ! git -C "$dir" rev-parse --verify "${commit}^{commit}" >/dev/null 2>&1; then
            warn "${label} 未找到 commit ${commit}，尝试 fetch..."
            if [ "$DRY_RUN" = false ]; then
                git -C "$dir" fetch --tags origin || true
            fi
        fi
        if git -C "$dir" rev-parse --verify "${commit}^{commit}" >/dev/null 2>&1; then
            local cur target
            cur="$(git -C "$dir" rev-parse HEAD)"
            target="$(git -C "$dir" rev-parse "${commit}^{commit}")"
            if [ "$cur" != "$target" ]; then
                info "${label}: 切换到 ${commit}"
                if [ "$DRY_RUN" = false ]; then
                    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
                        warn "${label} 有未提交修改，跳过 git checkout 以免覆盖本地改动"
                    else
                        git -C "$dir" checkout "$commit"
                    fi
                else
                    echo "[dry-run] git -C $dir checkout $commit"
                fi
            else
                info "${label}: 已在 ${commit}"
            fi
        else
            warn "${label} 无法定位 commit ${commit}，保持当前 HEAD"
        fi
    fi
}

write_file_if_missing() {
    local path="$1" content="$2"
    if [ -f "$path" ]; then
        return 1
    fi
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 写入文件 $path"
        return 0
    fi
    mkdir -p "$(dirname "$path")"
    printf '%s' "$content" > "$path"
    return 0
}

# ============================ lmms-eval 补丁（流式化 + mplug_owl2 适配器） ============================
patch_lmms_eval_task_streaming() {
    local repo="$1"
    local task_py="$repo/lmms_eval/api/task.py"
    if [ "$DRY_RUN" = true ] && [ ! -f "$task_py" ]; then
        echo "[dry-run] 给 $task_py 应用 build_all_requests 流式化补丁"
        return 0
    fi
    if [ ! -f "$task_py" ]; then
        error "找不到 $task_py"
        return 1
    fi
    if grep -q "Stream docs one at a time" "$task_py"; then
        info "lmms-eval task.py 流式化补丁已存在: $repo"
        return 0
    fi
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 给 $task_py 应用 build_all_requests 流式化补丁"
        return 0
    fi
    python3 - "$task_py" <<'PY'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = """        doc_id_docs = list(self.doc_iterator(rank=rank, limit=limit, world_size=world_size))

        num_docs = len(doc_id_docs)
"""
new = """        # Stream docs one at a time instead of materialising the whole split with
        # `list(self.doc_iterator(...))`. Iterating a HF Dataset decodes the image
        # column into PIL objects, so materialising keeps every image/video frame of
        # the split alive at once (SEED-Bench: 17,990 docs / 44,289 images -> ~100GB,
        # which blows the container cgroup memory limit and gets OOM killed).
        doc_id_docs = self.doc_iterator(rank=rank, limit=limit, world_size=world_size)

        num_docs = None
        try:
            n_total = len(self.eval_docs)
        except TypeError:
            n_total = None
        if n_total is not None and (limit is None or int(limit) >= 0):
            stop = n_total if limit is None else min(int(limit), n_total)
            num_docs = max(0, -(-(stop - rank) // world_size)) if stop > rank else 0
"""
if "Stream docs one at a time" in s:
    print("already patched")
    sys.exit(0)
if old not in s:
    print("ERROR: 未匹配到 build_all_requests 旧代码片段，跳过（请检查 lmms-eval 版本）", file=sys.stderr)
    sys.exit(2)
s = s.replace(old, new, 1)
open(p, "w", encoding="utf-8").write(s)
print("patched build_all_requests streaming")
PY
}

write_mplug_owl2_adapter() {
    local repo="$1"
    local target="$repo/lmms_eval/models/mplug_owl2.py"
    if [ "$DRY_RUN" = true ] && [ ! -d "$repo" ]; then
        echo "[dry-run] 写入 $target 并在 $repo/lmms_eval/models/__init__.py 注册 mplug_owl2"
        return 0
    fi
    if [ -f "$target" ]; then
        info "mplug_owl2 适配器已存在: $target"
    else
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] 写入 $target"
        else
            cat > "$target" <<'MPLUG_ADAPTER_EOF'
import warnings
from datetime import timedelta
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

warnings.filterwarnings("ignore")

try:
    from mplug_owl2.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from mplug_owl2.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from mplug_owl2.model.builder import load_pretrained_model
    from mplug_owl2.conversation import conv_templates
except Exception as e:
    eval_logger.debug("mPLUG-Owl2 is not installed. Please install mplug_owl2 to use this model.\nError: %s" % e)


@register_model("mplug_owl2")
class MplugOwl2(lmms):
    def __init__(
        self,
        pretrained: str = "MAGAer13/mplug-owl2-llama2-7b",
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        device_map: Optional[str] = "cuda:0",
        conv_template: Optional[str] = "mplug_owl2",
        use_cache: Optional[bool] = True,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        self.pretrained = pretrained
        self.conv_template = conv_template
        self.use_cache = use_cache
        self.batch_size_per_gpu = int(batch_size)

        model_name = get_model_name_from_path(pretrained)
        self._tokenizer, self._model, self._image_processor, self._max_length = load_pretrained_model(
            pretrained, None, model_name, load_8bit=False, load_4bit=False, device_map=self.device_map, device=str(self._device)
        )
        self._config = self._model.config
        self._model.eval()
        self._model.to(self._device)

        self._rank = 0
        self._world_size = 1
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def tok_decode(self, tokens):
        try:
            return self.tokenizer.decode(tokens)
        except Exception:
            return self.tokenizer.decode([tokens])

    def flatten(self, inputs):
        out = []
        for i in inputs:
            for j in i:
                out.append(j)
        return out

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for mplug_owl2")

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        for req in requests:
            contexts, gen_kwargs, doc_to_visual, doc_id, task, split = req.args
            if isinstance(contexts, list):
                contexts = contexts[0]

            visual = doc_to_visual(self.task_dict[task][split][doc_id])
            if visual is None:
                visual = []
            elif not isinstance(visual, list):
                visual = [visual]
            visual = [v.convert("RGB") if hasattr(v, "convert") else v for v in visual]

            if len(visual) > 0:
                image_tensor = process_images(visual, self._image_processor)
                if isinstance(image_tensor, list):
                    image_tensor = [img.to(device=self.device, dtype=self.model.dtype) for img in image_tensor]
                else:
                    image_tensor = image_tensor.to(device=self.device, dtype=self.model.dtype)
            else:
                image_tensor = None

            prompt_input = contexts
            if image_tensor is not None and DEFAULT_IMAGE_TOKEN not in prompt_input:
                image_tokens = [DEFAULT_IMAGE_TOKEN] * len(visual)
                prompt_input = " ".join(image_tokens) + prompt_input

            conv = conv_templates[self.conv_template].copy()
            conv.append_message(conv.roles[0], prompt_input)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)

            kwargs = dict(gen_kwargs)
            until = kwargs.pop("until", [])
            if isinstance(until, str):
                until = [until]
            max_new_tokens = kwargs.pop("max_new_tokens", kwargs.pop("max_length", 128))
            temperature = kwargs.pop("temperature", 0.0)
            top_p = kwargs.pop("top_p", None)
            num_beams = kwargs.pop("num_beams", 1)
            do_sample = kwargs.pop("do_sample", bool(temperature and temperature > 0))
            kwargs.pop("image_aspect_ratio", None)

            generate_kwargs = {
                "images": image_tensor,
                "do_sample": do_sample,
                "num_beams": num_beams,
                "max_new_tokens": max_new_tokens,
                "use_cache": self.use_cache,
            }
            if do_sample:
                if temperature is not None:
                    generate_kwargs["temperature"] = temperature
                if top_p is not None:
                    generate_kwargs["top_p"] = top_p

            with torch.inference_mode():
                output_ids = self.model.generate(input_ids, **generate_kwargs)
            text = self.tokenizer.decode(output_ids[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
            for term in until:
                if term:
                    text = text.split(term)[0]

            res.append(text)
            self.cache_hook.add_partial("generate_until", (contexts, gen_kwargs), text)
            pbar.update(1)
        pbar.close()
        return res
MPLUG_ADAPTER_EOF
            info "写入 mplug_owl2 适配器: $target"
        fi
    fi

    local init_py="$repo/lmms_eval/models/__init__.py"
    if [ -f "$init_py" ] && ! grep -q '"mplug_owl2"' "$init_py"; then
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] 在 $init_py 注册 mplug_owl2"
        else
            python3 - "$init_py" <<'PY'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = '    "mplug_owl_video": "mplug_Owl",\n'
new = old + '    "mplug_owl2": "MplugOwl2",\n'
if '"mplug_owl2"' not in s:
    if old not in s:
        raise SystemExit("ERROR: 未找到 mplug_owl_video 注册行")
    s = s.replace(old, new, 1)
    open(p, "w", encoding="utf-8").write(s)
print("registered mplug_owl2")
PY
        fi
    fi
}

patch_lmms_eval_repo() {
    local repo="$1"
    write_mplug_owl2_adapter "$repo"
    patch_lmms_eval_task_streaming "$repo"
}

# ============================ LLaVA-NeXT 补丁（transformers 4.31 兼容） ============================
patch_llava_builder_compat() {
    local repo="$1"
    local builder="$repo/llava/model/builder.py"
    if [ "$DRY_RUN" = true ] && [ ! -f "$builder" ]; then
        echo "[dry-run] 给 $builder 应用 transformers 4.31 attn_implementation 兼容补丁"
        return 0
    fi
    if [ ! -f "$builder" ]; then
        error "找不到 $builder"
        return 1
    fi
    if grep -q "_SUPPORTS_ATTN_IMPLEMENTATION" "$builder"; then
        info "LLaVA-NeXT builder transformers 兼容补丁已存在: $repo"
        return 0
    fi
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 给 $builder 应用 transformers 4.31 attn_implementation 兼容补丁"
        return 0
    fi
    python3 - "$builder" <<'PY'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "_SUPPORTS_ATTN_IMPLEMENTATION" in s:
    print("already patched")
    sys.exit(0)
old_header = "from llava.utils import rank0_print\n\n\ndef load_pretrained_model("
new_header = '''from llava.utils import rank0_print

import transformers
from packaging import version

_SUPPORTS_ATTN_IMPLEMENTATION = version.parse(transformers.__version__) >= version.parse("4.36.0")


def _attn_kwargs(attn_implementation):
    if _SUPPORTS_ATTN_IMPLEMENTATION and attn_implementation is not None:
        return {"attn_implementation": attn_implementation}
    return {}


def load_pretrained_model('''
if old_header not in s:
    raise SystemExit("ERROR: 未找到 builder.py 头部模板")
s = s.replace(old_header, new_header, 1)
n = s.count(", attn_implementation=attn_implementation")
s = s.replace(", attn_implementation=attn_implementation", ", **_attn_kwargs(attn_implementation)")
open(p, "w", encoding="utf-8").write(s)
print(f"patched builder.py ({n} call sites)")
PY
}

# ============================ transformers 4.45 smart_resize 补丁 ============================
patch_qwen_smart_resize() {
    local env="$1"
    local py="$env/bin/python"
    if [ ! -x "$py" ]; then
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] 给 $env 中 transformers qwen2_vl smart_resize 打 clamp 补丁"
            return 0
        fi
        error "找不到 $py"
        return 1
    fi
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 给 transformers/models/qwen2_vl/image_processing_qwen2_vl.py 打 smart_resize clamp 补丁"
        return 0
    fi
    "$py" - <<'PY'
import os
import re
import transformers
from transformers import __version__ as tf_ver

if not tf_ver.startswith("4.45"):
    print(f"WARN: transformers={tf_ver}, 预期 4.45.x，跳过 smart_resize 补丁")
    raise SystemExit(0)
p = os.path.join(os.path.dirname(transformers.__file__), "models/qwen2_vl/image_processing_qwen2_vl.py")
s = open(p, encoding="utf-8").read()
if "clamping to factor" in s and "clamping" in s:
    print("smart_resize clamp patch already present")
    raise SystemExit(0)
new_func = '''def smart_resize(
    height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280
):
    """Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.

    """
    if height < factor or width < factor:
        logger.warning(
            f"height:{height} or width:{width} is smaller than factor:{factor}, clamping to factor"
        )
        height = max(height, factor)
        width = max(width, factor)
    if max(height, width) / min(height, width) > 200:
        logger.warning(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}, clamping"
        )
        if height > width:
            height = int(width * 200)
        else:
            width = int(height * 200)
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar
'''
new_s, n = re.subn(r"def smart_resize\(.*?\n    return h_bar, w_bar\n", new_func, s, count=1, flags=re.S)
if n != 1:
    raise SystemExit("ERROR: 未能定位 smart_resize 函数，未修改")
open(p, "w", encoding="utf-8").write(new_s)
print("patched qwen2_vl smart_resize clamp")
PY
}

# ============================ qwen2vl-merge 环境 ============================
qwen_env_in_use() {
    local pid exe
    for pid in $(pgrep -f "lmms_eval|run_adamms|run_task_arithmetic|search_alpha" 2>/dev/null || true); do
        exe="$(readlink -f "/proc/${pid}/exe" 2>/dev/null || true)"
        case "$exe" in
            "${QWEN_ENV}"*) return 0 ;;
        esac
    done
    return 1
}

write_constraints_qwen() {
    local content
    content="torch==${QWEN_TORCH}
torchvision==${QWEN_TORCHVISION}
transformers==${QWEN_TRANSFORMERS}
accelerate==${QWEN_ACCELERATE}
numpy==${QWEN_NUMPY}
huggingface-hub==${QWEN_HUB}
datasets==${QWEN_DATASETS}
opencv-python-headless==${QWEN_OPENCV}
moviepy==${QWEN_MOVIEPY}
sentence-transformers==${QWEN_SENTENCE_TRANSFORMERS}
"
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 写约束文件 $CONSTRAINTS_QWEN"
    else
        printf '%s' "$content" > "$CONSTRAINTS_QWEN"
    fi
}

install_qwen2vl() {
    info "================ 安装/更新 qwen2vl-merge 环境 ================"
    if [ "$DRY_RUN" = false ] && qwen_env_in_use && [ "$FORCE_QWEN" != true ]; then
        error "检测到 qwen2vl-merge 环境正被进程使用（可能在跑实验）。"
        error "为避免打断实验已中止。请等待实验结束，或仅更新 mplug：bash $0 --skip-qwen2vl"
        error "确认要强制修改可加 --force-qwen（风险自负）"
        exit 2
    fi

    if [ ! -d "$QWEN_ENV" ]; then
        info "Step 1: 创建 conda 环境 ${QWEN_ENV} (python=3.10)"
        run conda create -y --prefix "$QWEN_ENV" python=3.10 -c anaconda
    else
        info "Step 1: 环境已存在: ${QWEN_ENV}"
    fi

    local PIP="$QWEN_ENV/bin/pip"
    local PY="$QWEN_ENV/bin/python"

    write_constraints_qwen

    info "Step 2: 安装 PyTorch ${QWEN_TORCH}+cu121 / torchvision ${QWEN_TORCHVISION}"
    run "$PIP" install "torch==${QWEN_TORCH}" "torchvision==${QWEN_TORCHVISION}" \
        --index-url https://download.pytorch.org/whl/cu121

    info "Step 3: 安装 transformers / 基础依赖（版本固定）"
    run "$PIP" install -c "$CONSTRAINTS_QWEN" \
        "transformers==${QWEN_TRANSFORMERS}" "accelerate==${QWEN_ACCELERATE}" \
        safetensors einops sentencepiece pillow qwen-vl-utils matplotlib \
        shortuuid ftfy "httpx==0.24.0" \
        "numpy==${QWEN_NUMPY}" "huggingface-hub==${QWEN_HUB}" setuptools wheel

    if [ "$DRY_RUN" = true ] || ! "$PY" -c "import flash_attn" >/dev/null 2>&1; then
        info "Step 3.1: 安装 flash-attn ${QWEN_FLASH_ATTN}（编译可能耗时较长）"
        if ! command -v nvcc >/dev/null 2>&1; then
            warn "未找到 nvcc，flash-attn 可能无法安装；qwen2_vl 评测默认 use_flash_attention_2=True 需要它"
        fi
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] $PIP install --no-build-isolation flash-attn==${QWEN_FLASH_ATTN}"
        else
            "$PIP" install --no-build-isolation "flash-attn==${QWEN_FLASH_ATTN}" || \
                warn "flash-attn 安装失败；请手动安装后再评测（或调整 model_args）"
        fi
    else
        info "flash_attn 已安装，跳过"
    fi

    info "Step 4: LLaVA-NeXT"
    ensure_repo "https://github.com/LLaVA-VL/LLaVA-NeXT.git" "$LLAVA_SRC" "$LLAVA_COMMIT" "LLaVA-NeXT"
    run "$PIP" install --no-deps --no-build-isolation -e "$LLAVA_SRC"
    run "$PIP" install -c "$CONSTRAINTS_QWEN" shortuuid einops ftfy "httpx==0.24.0"

    info "Step 5: lmms-eval (commit ${LMMS_EVAL_COMMIT})"
    ensure_repo "https://github.com/EvolvingLMMs-Lab/lmms-eval.git" "$LMMS_EVAL_SRC" "$LMMS_EVAL_COMMIT" "lmms-eval"
    patch_lmms_eval_repo "$LMMS_EVAL_SRC"
    run "$PIP" install --no-deps --no-build-isolation -e "$LMMS_EVAL_SRC"
    run "$PIP" install -c "$CONSTRAINTS_QWEN" \
        loguru numexpr pybind11 pytablewriter dataproperty tabledata sacrebleu scikit-learn \
        sqlitedict timm nltk pycocoevalcap pycocotools tqdm-multiprocess \
        transformers-stream-generator zstandard latex2sympy2 openpyxl \
        tenacity tiktoken pydantic packaging python-dotenv portalocker \
        "evaluate>=0.4.0" "datasets==${QWEN_DATASETS}" pyarrow-hotfix \
        imageio validators xlsxwriter sty timeout-decorator \
        peft omegaconf rich tabulate pandas decord proglog imageio-ffmpeg decorator \
        "moviepy==${QWEN_MOVIEPY}" "opencv-python-headless==${QWEN_OPENCV}" \
        "sentence-transformers==${QWEN_SENTENCE_TRANSFORMERS}"

    info "Step 6: VLMEvalKit (commit ${VLMEVAL_COMMIT})"
    ensure_repo "https://github.com/open-compass/VLMEvalKit.git" "$VLMEVAL_SRC" "$VLMEVAL_COMMIT" "VLMEvalKit"
    if [ "$DRY_RUN" = false ] && [ -f "$VLMEVAL_SRC/vlmeval/config.py" ]; then
        if ! grep -q "^import os" "$VLMEVAL_SRC/vlmeval/config.py"; then
            sed -i '1i import os' "$VLMEVAL_SRC/vlmeval/config.py"
            info "已修复 VLMEvalKit config.py 缺少 import os"
        fi
        if ! grep -q "AdaMMS-Qwen2VL-Merged" "$VLMEVAL_SRC/vlmeval/config.py"; then
            python3 - "$VLMEVAL_SRC/vlmeval/config.py" <<'PY' || true
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = "'Qwen2-VL-7B-Instruct': partial(Qwen2VLChat, model_path='Qwen/Qwen2-VL-7B-Instruct'"
new = "    'AdaMMS-Qwen2VL-Merged': partial(Qwen2VLChat, model_path=os.environ.get('MERGED_MODEL_PATH', '/root/autodl-tmp/merged-llava-qwen2qwenvl-alpha0.5'), min_pixels=1280*28*28, max_pixels=16384*28*28),\n" + old
if old in s and "AdaMMS-Qwen2VL-Merged" not in s:
    s = s.replace(old, new, 1)
    open(p, "w", encoding="utf-8").write(s)
    print("registered AdaMMS-Qwen2VL-Merged in VLMEvalKit config.py")
PY
        fi
    elif [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 修复 VLMEvalKit config.py import os + 注册 AdaMMS-Qwen2VL-Merged"
    fi
    run "$PIP" install --no-deps --no-build-isolation -e "$VLMEVAL_SRC"

    info "Step 7: transformers 4.45 qwen2_vl smart_resize 小图 clamp 补丁"
    patch_qwen_smart_resize "$QWEN_ENV"

    if [ "$DRY_RUN" = false ]; then
        info "qwen2vl-merge 环境安装完成"
    fi
}

preload_datasets_qwen() {
    local PY="$QWEN_ENV/bin/python"
    if [ ! -x "$PY" ]; then
        warn "qwen2vl-merge 不存在，无法预下载数据集"
        return 1
    fi
    info "预下载 lmms-eval 数据集（约 93GB，缓存到 ${HF_HOME}）..."
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 使用 $PY 预下载 8 个任务数据集"
        return 0
    fi
    local rc=0
    "$PY" - <<'PY' || rc=$?
import os
import time

from datasets import load_dataset

DATASETS = [
    ("mmmu_val", "lmms-lab/MMMU", None, "validation", False),
    ("mme", "lmms-lab/MME", None, None, True),
    ("mmstar", "Lin-Chen/MMStar", None, "val", True),
    ("ocrbench", "echo840/OCRBench", None, "test", True),
    ("textvqa_val", "lmms-lab/textvqa", None, "validation", False),
    ("ok_vqa_val2014", "lmms-lab/OK-VQA", None, "val2014", False),
    ("gqa", "lmms-lab/GQA", "testdev_balanced_instructions", "testdev", True),
    ("gqa", "lmms-lab/GQA", "testdev_balanced_images", "testdev", True),
    ("vizwiz_vqa_val", "lmms-lab/VizWiz-VQA", None, "val", False),
]

print(f"HF_ENDPOINT={os.environ.get('HF_ENDPOINT')} HF_HOME={os.environ.get('HF_HOME')}")
failed = 0
for task, repo, config, split, need_token in DATASETS:
    kwargs = {"token": True} if need_token else {}
    label = f"{repo}[{config}]" if config else repo
    ok = False
    err = None
    for attempt in range(1, 4):
        try:
            if config:
                ds = load_dataset(repo, config, split=split, **kwargs) if split else load_dataset(repo, config, **kwargs)
            else:
                ds = load_dataset(repo, split=split, **kwargs) if split else load_dataset(repo, **kwargs)
            if hasattr(ds, "__len__"):
                desc = f"{len(ds)} 条"
            else:
                desc = ", ".join(f"{k}={len(v)}" for k, v in ds.items())
            print(f"  OK  {task:16s} {label} ({split}) {desc}")
            ok = True
            break
        except Exception as e:
            err = e
            time.sleep(5 * attempt)
    if not ok:
        failed += 1
        print(f"  FAIL {task:16s} {label}: {str(err)[:200]}")
print("全部成功" if failed == 0 else f"有 {failed} 项失败")
raise SystemExit(1 if failed else 0)
PY
    if [ "$PRELOAD_DATASETS" = true ]; then
        if [ "$rc" -ne 0 ]; then
            if [ "$MUST_PRELOAD" = true ]; then
                error "数据集预下载失败"
                exit 1
            else
                warn "数据集预下载部分失败（可稍后重跑：$0 --preload-datasets）"
            fi
        fi
    fi
    return 0
}

# ============================ lmms-mplug 环境 ============================
write_constraints_mplug() {
    local content
    content="torch==${MPLUG_TORCH}
torchvision==${MPLUG_TORCHVISION}
transformers==${MPLUG_TRANSFORMERS}
accelerate==${MPLUG_ACCELERATE}
tokenizers==${MPLUG_TOKENIZERS}
bitsandbytes==${MPLUG_BITSANDBYTES}
numpy==${MPLUG_NUMPY}
huggingface-hub==${MPLUG_HUB}
timm==${MPLUG_TIMM}
sentencepiece==${MPLUG_SENTENCEPIECE}
"
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 写约束文件 $CONSTRAINTS_MPLUG"
    else
        printf '%s' "$content" > "$CONSTRAINTS_MPLUG"
    fi
}

repair_mplug_torch_if_needed() {
    local env="$1"
    local PIP="$env/bin/pip"
    local site="$env/lib/python3.10/site-packages"
    [ -d "$env" ] || return 0

    local ver="" dup=0 cu13=0
    if [ -x "$env/bin/python" ]; then
        ver="$("$env/bin/python" -c "import torch; print(torch.__version__)" 2>/dev/null || true)"
    fi
    if [ -d "$site" ]; then
        dup="$(find "$site" -maxdepth 1 -name 'torch-*.dist-info' 2>/dev/null | wc -l | tr -d ' ')"
        if "$PIP" list 2>/dev/null | grep -qE '^(nvidia-.*-cu13|cuda-toolkit|triton[[:space:]]+3\.)'; then
            cu13=1
        fi
    fi
    if [ -n "$ver" ] && [[ "$ver" == 2.0.1* ]] && [ "$dup" -le 1 ] && [ "$cu13" -eq 0 ]; then
        return 0
    fi
    if [ -z "$ver" ] && [ "$dup" -eq 0 ]; then
        return 0
    fi

    warn "检测到 lmms-mplug 的 torch/CUDA 栈不是目标状态（torch=${ver:-none}, dist-info数=${dup}, cu13标记=${cu13}），执行清理修复..."
    if [ "$DRY_RUN" = true ]; then
        echo "[dry-run] 卸载误装的 torch/torchvision/triton/cu13 nvidia 包并重装 torch==${MPLUG_TORCH} torchvision==${MPLUG_TORCHVISION}"
        return 0
    fi
    "$PIP" uninstall -y torch torchvision triton cuda-toolkit cuda-bindings cuda-pathfinder \
        nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cudnn-cu13 \
        nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-cusparselt-cu13 \
        nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx >/dev/null 2>&1 || true
    find "$site" -maxdepth 1 -name 'torch-*.dist-info' -exec rm -rf {} + 2>/dev/null || true
    find "$site" -maxdepth 1 -name 'torchvision-*.dist-info' -exec rm -rf {} + 2>/dev/null || true
}

install_mplug() {
    info "================ 安装/更新 lmms-mplug 环境 ================"
    if [ ! -d "$MPLUG_ENV" ]; then
        info "Step 1: 创建 conda 环境 ${MPLUG_ENV} (python=3.10, openjdk=8)"
        run conda create -y --prefix "$MPLUG_ENV" -c anaconda python=3.10 openjdk=8
    else
        info "Step 1: 环境已存在: ${MPLUG_ENV}"
    fi

    local PIP="$MPLUG_ENV/bin/pip"
    local PY="$MPLUG_ENV/bin/python"

    write_constraints_mplug
    repair_mplug_torch_if_needed "$MPLUG_ENV"

    info "Step 2: 安装 PyTorch ${MPLUG_TORCH}+cu117 / torchvision ${MPLUG_TORCHVISION}（低版本栈）"
    run "$PIP" install -c "$CONSTRAINTS_MPLUG" "torch==${MPLUG_TORCH}" "torchvision==${MPLUG_TORCHVISION}"

    info "Step 3: 安装 transformers 4.31.0 等固定版本依赖"
    run "$PIP" install -c "$CONSTRAINTS_MPLUG" \
        "transformers==${MPLUG_TRANSFORMERS}" "accelerate==${MPLUG_ACCELERATE}" \
        "tokenizers==${MPLUG_TOKENIZERS}" "bitsandbytes==${MPLUG_BITSANDBYTES}" \
        "numpy==${MPLUG_NUMPY}" "huggingface-hub==${MPLUG_HUB}" \
        "timm==${MPLUG_TIMM}" "sentencepiece==${MPLUG_SENTENCEPIECE}" \
        pillow einops shortuuid ftfy "httpx==0.24.0" setuptools wheel

    info "Step 4: mPLUG-Owl2"
    if [ ! -d "$MPLUG_OWL_SRC/.git" ]; then
        run git clone --depth 1 https://github.com/X-PLUG/mPLUG-Owl.git "$MPLUG_OWL_SRC"
    fi
    if [ -d "$MPLUG_OWL_SRC/mPLUG-Owl2" ]; then
        run "$PIP" install --no-deps --no-build-isolation -e "$MPLUG_OWL_SRC/mPLUG-Owl2"
    else
        error "未找到 ${MPLUG_OWL_SRC}/mPLUG-Owl2"
        exit 1
    fi

    info "Step 5: 准备/复制 LLaVA-NeXT 隔离副本并兼容 transformers 4.31"
    if [ ! -d "$LLAVA_SRC/.git" ]; then
        ensure_repo "https://github.com/LLaVA-VL/LLaVA-NeXT.git" "$LLAVA_SRC" "$LLAVA_COMMIT" "LLaVA-NeXT"
    fi
    if [ ! -d "$LLAVA_MPLUG_SRC" ]; then
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] cp -a $LLAVA_SRC $LLAVA_MPLUG_SRC"
        else
            cp -a "$LLAVA_SRC" "$LLAVA_MPLUG_SRC"
        fi
    fi
    patch_llava_builder_compat "$LLAVA_MPLUG_SRC"
    run "$PIP" install --no-deps --no-build-isolation -e "$LLAVA_MPLUG_SRC"

    info "Step 6: 准备/复制 lmms-eval 隔离副本（含 mplug_owl2 适配器与流式化补丁）"
    if [ ! -d "$LMMS_EVAL_SRC/.git" ]; then
        ensure_repo "https://github.com/EvolvingLMMs-Lab/lmms-eval.git" "$LMMS_EVAL_SRC" "$LMMS_EVAL_COMMIT" "lmms-eval"
    fi
    if [ ! -d "$LMMS_EVAL_MPLUG_SRC" ]; then
        if [ "$DRY_RUN" = true ]; then
            echo "[dry-run] cp -a $LMMS_EVAL_SRC $LMMS_EVAL_MPLUG_SRC"
        else
            cp -a "$LMMS_EVAL_SRC" "$LMMS_EVAL_MPLUG_SRC"
        fi
    fi
    patch_lmms_eval_repo "$LMMS_EVAL_SRC"
    patch_lmms_eval_repo "$LMMS_EVAL_MPLUG_SRC"
    run "$PIP" install --no-deps --no-build-isolation -e "$LMMS_EVAL_MPLUG_SRC"

    info "Step 7: 安装 lmms-eval / llava 运行依赖（--no-deps 之外的包使用约束保护核心版本）"
    run "$PIP" install -c "$CONSTRAINTS_MPLUG" \
        "datasets==2.16.1" "evaluate>=0.4.0" pytablewriter dataproperty tabledata \
        sacrebleu nltk pycocoevalcap pycocotools editdistance Levenshtein \
        sqlitedict imageio "moviepy==1.0.3" validators xlsxwriter sty \
        timeout-decorator transformers-stream-generator latex2sympy2 openpyxl \
        tenacity tiktoken pydantic python-dotenv portalocker decord proglog \
        imageio-ffmpeg decorator pyarrow-hotfix \
        loguru numexpr pybind11 tqdm-multiprocess zstandard \
        "scikit-learn==1.2.2" "opencv-python-headless==4.10.0.84" \
        munch jsonschema

    if [ "$DRY_RUN" = false ]; then
        info "lmms-mplug 环境安装完成"
    fi
}

# ============================ 验证 ============================
validate_qwen2vl() {
    info "================ 验证 qwen2vl-merge ================"
    local PY="$QWEN_ENV/bin/python"
    if [ ! -x "$PY" ]; then
        error "环境不存在: $QWEN_ENV"
        return 1
    fi
    "$PY" - <<'PY'
import os
import sys

import torch
import transformers
import numpy as np

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
print(f"torchvision={__import__('torchvision').__version__}")
print(f"transformers={transformers.__version__}")
print(f"numpy={np.__version__}")

assert torch.__version__.startswith("2.5.1"), torch.__version__
assert transformers.__version__ == "4.45.0", transformers.__version__
assert np.__version__ == "1.26.4", np.__version__

from lmms_eval.models.qwen2_vl import Qwen2_VL
print("lmms_eval.models.qwen2_vl OK")

from llava.model.language_model.llava_qwen import LlavaQwenForCausalLM
print("llava LLavaQwenForCausalLM OK")

try:
    import vlmeval
    from vlmeval.vlm.qwen2_vl import Qwen2VLChat
    print(f"vlmeval={getattr(vlmeval, '__version__', 'ok')} Qwen2VLChat OK")
except Exception as e:
    print(f"WARN vlmeval import failed: {e}")

try:
    import flash_attn
    print(f"flash_attn={getattr(flash_attn, '__version__', 'ok')}")
except Exception as e:
    print(f"WARN flash_attn import failed: {e}")

import lmms_eval
from lmms_eval.api.task import Task
import inspect
src = inspect.getsource(Task.build_all_requests)
assert "Stream docs one at a time" in src, "lmms-eval task.py 流式化补丁缺失"
print("lmms-eval streaming patch OK")

import transformers.models.qwen2_vl.image_processing_qwen2_vl as qip
qpath = qip.__file__
qsrc = open(qpath, encoding="utf-8").read()
assert "clamping to factor" in qsrc, "smart_resize clamp 补丁缺失"
print("transformers smart_resize clamp patch OK")

if torch.cuda.is_available():
    try:
        t = torch.ones(1, device="cuda", dtype=torch.float16) + 1
        torch.cuda.synchronize()
        print("CUDA tiny op OK")
    except Exception as e:
        print(f"WARN CUDA tiny op failed: {e}")
print("qwen2vl-merge VALIDATION PASSED")
PY
}

validate_mplug() {
    info "================ 验证 lmms-mplug ================"
    local PY="$MPLUG_ENV/bin/python"
    if [ ! -x "$PY" ]; then
        error "环境不存在: $MPLUG_ENV"
        return 1
    fi
    "$PY" - <<'PY'
import torch
import torchvision
import transformers
import accelerate
import numpy as np

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
print(f"torchvision={torchvision.__version__}")
print(f"transformers={transformers.__version__} accelerate={accelerate.__version__}")
print(f"numpy={np.__version__}")

assert torch.__version__.startswith("2.0.1"), torch.__version__
assert torchvision.__version__.startswith("0.15.2"), torchvision.__version__
assert transformers.__version__ == "4.31.0", transformers.__version__
assert accelerate.__version__ == "0.21.0", accelerate.__version__
assert np.__version__ == "1.26.4", np.__version__

import bitsandbytes
print("bitsandbytes OK")
import mplug_owl2
from mplug_owl2.model import MPLUGOwl2LlamaForCausalLM
print("mplug_owl2 OK")

import lmms_eval
from lmms_eval.models import get_model
m = get_model("mplug_owl2")
print(f"lmms_eval mplug_owl2 adapter OK: {m}")
from lmms_eval.models.llava import Llava
print("lmms_eval llava adapter OK")

import llava
print(f"llava path={llava.__file__}")
from llava.model.builder import load_pretrained_model
import llava.model.builder as lb
assert "_SUPPORTS_ATTN_IMPLEMENTATION" in open(lb.__file__, encoding="utf-8").read(), "builder 兼容补丁缺失"
print("llava builder transformers 4.31 compat patch OK")

try:
    import cv2
    import datasets
    import pytablewriter
    print(f"datasets={datasets.__version__} pytablewriter OK cv2={cv2.__version__}")
except Exception as e:
    print(f"WARN optional import failed: {e}")

if torch.cuda.is_available():
    try:
        t = torch.ones(1, device="cuda") + 1
        torch.cuda.synchronize()
        print("CUDA tiny op OK")
    except Exception as e:
        print(f"WARN CUDA tiny op failed: {e}")
print("lmms-mplug VALIDATION PASSED")
PY
}

validate_envs() {
    local failed=0
    if [ "$SKIP_QWEN" = false ]; then
        validate_qwen2vl || failed=1
    fi
    if [ "$SKIP_MPLUG" = false ]; then
        validate_mplug || failed=1
    fi
    return "$failed"
}

# ============================ 主流程 ============================
if [ "$VALIDATE_ONLY" = true ]; then
    validate_envs
    exit $?
fi

if [ "$SKIP_QWEN" = false ]; then
    install_qwen2vl
fi
if [ "$SKIP_MPLUG" = false ]; then
    install_mplug
fi

if [ "$DRY_RUN" = true ]; then
    info "dry-run 完成（未实际修改环境）。"
    exit 0
fi

if ! validate_envs; then
    error "环境验证失败，请查看上方输出进行排查"
    exit 1
fi

if [ "$PRELOAD_DATASETS" = true ]; then
    preload_datasets_qwen || true
fi

echo ""
info "================ 全部完成 ================"
echo "激活环境："
echo "  conda activate ${QWEN_ENV}"
echo "  conda activate ${MPLUG_ENV}"
echo ""
echo "常用评测命令："
echo "  # mplug-owl2"
echo "  ${MPLUG_ENV}/bin/python -m lmms_eval --model mplug_owl2 --model_args pretrained=${AUTODL_FS}/AdaMMS_downloaded_models/mplug-owl2-llama2-7b --tasks mme --batch_size 1"
echo "  # llava-v1.5"
echo "  ${MPLUG_ENV}/bin/python -m lmms_eval --model llava --model_args pretrained=${AUTODL_FS}/AdaMMS_downloaded_models/llava-v1.5-7b,conv_template=llava_v1 --tasks mme --batch_size 1"
echo "  # llava-onevision-qwen2"
echo "  ${QWEN_ENV}/bin/python -m lmms_eval --model llava_onevision --model_args pretrained=${AUTODL_FS}/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si,conv_template=qwen_1_5 --tasks mme --batch_size 1"
echo ""
echo "详细说明见：${HYM_ROOT}/ENV_SETUP_GUIDE.md"
