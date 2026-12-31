#!/bin/bash
###############################################################################
# AdaMMS + Baselines: LLaVA-v1.5-7B → mPLUG-Owl2-7B (G3 模型对)
# 统一 α=0.3, 全部用 lmms-eval 评测 8 数据集, conda 环境: lmms-mplug
#
# 方法列表 (METHODS 表):
#   1. adamms        — 线性插值 (llava2mplugowl.py --interpolation)
#   2. task_arith    — Task Arithmetic (llava2mplugowl_ties_merging.py --strategy task_arithmetic)
#   3. ties          — TIES Merging (--strategy ties)
#   4. dare_ties     — DARE-TIES (--strategy dare_ties)
#   5. dare_linear   — DARE-Linear (--strategy dare_linear)
#   6. svd           — TSV(svd) Merging   (baseline_methods.py --method svd)
#   7. iso           — Iso-C              (baseline_methods.py --method iso)
#   8. wudi          — WUDI Merging v1    (baseline_methods.py --method wudi, 300 iters)
#   9. wudi2         — OptMerge / WUDI v2 (baseline_methods.py --method wudi2, 300 iters)
#  10. ta_hyb        — 用户方法 TA_hyb (HYM/ta_hyb.py, rank=128, alpha=0.5, ia=0.3)
#
# 模型对:
#   host  (输出骨架) : mplug-owl2-llama2-7b
#   donor            : llava-v1.5-7b
#   anchor/base      : Llama-2-7b-hf (task vector 零点; 仅 task_arith/ties/dare/svd/iso/wudi/wudi2/ta_hyb 需要)
#
# 合并内存: 所有合并脚本已改为惰性读取 (.bin 分片 LRU + safetensors mmap)，
#   按 mplug 33 个 shard 顺序流式写出，不再整份加载 ~40GB 权重。
#
# 磁盘策略: 合并一个 → 评测一个 → 删除权重 (每个 ~15.5GB); --keep-weights 可保留
# 断点续跑: 已完成的 (方法,8 任务) 直接跳过并打印已有结果路径; 缺任务只补缺的
#           加 --force 强制重评全部
#
# 8 数据集 (lmms-eval 任务名, 与 qwen2vl 组一致):
#   mmmu_val, mme, mmstar, ocrbench, textvqa_val, ok_vqa_val2014, gqa, vizwiz_vqa_val
#   (mmstar = 原 seedbench 的替代; 若需 seedbench 请改 LMMS_DATASETS)
#
# 用法:
#   screen -S adamms_mplug
#     bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh
#   bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only adamms
#   bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --dry-run
###############################################################################

set -uo pipefail

# ========================= 解析参数 =========================
KEEP_WEIGHTS=false
ONLY_METHOD=""
USE_PROXY=false
DRY_RUN=false
FORCE=false

usage() {
    echo "用法: bash run_adamms.sh [--keep-weights] [--only METHOD] [--proxy] [--dry-run] [--force]"
    echo ""
    echo "  默认: 跑全部方法 (adamms, task_arith, ties, dare_ties, dare_linear,"
    echo "        svd, iso, wudi, wudi2, ta_hyb);"
    echo "        已有 8 个任务结果的 (方法) 自动跳过并打印结果目录"
    echo "  --only METHOD:  只跑指定方法 (如 adamms / svd / wudi2 / ta_hyb)"
    echo "  --keep-weights: 评测后保留合并权重 (默认删除)"
    echo "  --proxy:        数据集下载走本机 clash:7890"
    echo "  --dry-run:      只做前置检查(参数/模型文件/磁盘/脚本)，通过后退出"
    echo "  --force:        忽略已有评测结果，已评测过的任务也重新评测"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --keep-weights) KEEP_WEIGHTS=true; shift ;;
        --proxy) USE_PROXY=true; shift ;;
        --force) FORCE=true; shift ;;
        --only)
            if [ "$#" -lt 2 ]; then echo "[ERROR] --only 后必须跟一个方法名" >&2; exit 1; fi
            ONLY_METHOD="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "[ERROR] 未知参数: $1" >&2; usage; exit 1 ;;
    esac
done

# ========================= 配置区 =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_DIR="${HYM_ROOT}"
MERGE_DIR="${HYM_ROOT}/baseline/adamms"
ENV_PATH="/root/autodl-fs/envs/lmms-mplug"

# G3 模型路径
MPLUG_OWL_PATH="/root/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b"
LLAVA_V15_PATH="/root/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b"
LLAMA2_PATH="/root/autodl-fs/AdaMMS_downloaded_models/Llama-2-7b-hf"

# 统一插值系数
ALPHA="0.3"
K="0.5"

# TA_hyb 参数 (与 qwen2vl 组同口径: rank=128, band alpha=0.5, ia=0.3 对齐统一 α)
TA_HYB_SCRIPT="${HYM_ROOT}/ta_hyb.py"
TA_HYB_RANK=128
TA_HYB_ALPHA=0.5
TA_HYB_IA=0.3
TA_HYB_MULTIWAY_COMBINE="mean"

# MLLM baseline 参数
WUDI_ITER_NUM=300
WUDI_LR=1e-5
WUDI2_LR=1e-4

_ta_hyb_fmt() { printf '%g' "$1" | sed 's/\./p/g; s/-/m/g'; }
TA_HYB_OUT_REL="$(basename "${MPLUG_OWL_PATH%/}")/ta_hyb_r${TA_HYB_RANK}_a$(_ta_hyb_fmt "${TA_HYB_ALPHA}")_ia$(_ta_hyb_fmt "${TA_HYB_IA}")"

MERGED_BASE="/root/autodl-tmp"
# mplug 输出 33 个 .bin shard; 全部非空才算合并完成
MP_SHARDS=""
for _i in $(seq 1 33); do MP_SHARDS="${MP_SHARDS} pytorch_model-${_i}-of-33.bin"; done

# 结果目录 (G3 独立目录，避免与 qwen2vl 组方法名冲突)
RESULT_DIR="/root/autodl-fs/results/mplugowl"
LMMS_EVAL_LOGS_DIR="${RESULT_DIR}/lmms_eval_logs"
LOG_ROOT="${RESULT_DIR}/logs"
RUN_ID="$(date '+%Y%m%d_%H%M%S')"
if [ -e "${LOG_ROOT}/${RUN_ID}" ]; then RUN_ID="${RUN_ID}_$$"; fi
RUN_LOG_DIR="${LOG_ROOT}/${RUN_ID}"
LOG_FILE="${RUN_LOG_DIR}/run.log"
MERGE_LOG_DIR="${RUN_LOG_DIR}/merge"
EVAL_LOG_DIR="${RUN_LOG_DIR}/eval"

# 评测数据集 (lmms-eval)
LMMS_DATASETS="mmmu_val mme mmstar ocrbench textvqa_val ok_vqa_val2014 gqa vizwiz_vqa_val"

# GPU
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# HuggingFace 镜像 + 缓存 (与 qwen2vl 组共用缓存盘)
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-fs/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
if [ "$USE_PROXY" = true ]; then
    export http_proxy="http://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export https_proxy="http://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export all_proxy="socks5://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export no_proxy="localhost,127.0.0.1,localaddress,.localdomain.com,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
fi
export HF_TOKEN=$(cat /root/autodl-fs/huggingface/token 2>/dev/null || echo "")
export PYTHONUNBUFFERED=1

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
LOG_READY=false
_log_append() { if [ "$LOG_READY" = true ]; then printf '%s\n' "$1" >> "$LOG_FILE"; fi; }
info()  { local m="${GREEN}[INFO]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
warn()  { local m="${YELLOW}[WARN]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
error() { local m="${RED}[ERROR]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
step()  { local m="${BLUE}[STEP]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
say()   { printf '%s\n' "$*"; _log_append "$*"; }
show_tail() {
    local out
    out=$(tr '\r' '\n' < "$1" | tail -n 30)
    printf '%s\n' "$out"
    _log_append "$out"
}

# ========================= 方法定义 =========================
# 名称|合并脚本|是否需要base|产物相对目录 out_rel|合并参数模板 args
declare -a METHODS=(
    "adamms|llava2mplugowl.py|no|{name}-llava2mplug-alpha{alpha}|--output {merged} --alpha {alpha} --interpolation --base-mplug {mplug} --base-llava {llava15}"
    "task_arith|llava2mplugowl_ties_merging.py|yes|{name}-llava2mplug-alpha{alpha}|--output {merged} --alpha {alpha} --strategy task_arithmetic -K {K} --tiesalpha {alpha} --base-mplug {mplug} --base-llava {llava15} --base-llama2 {llama2}"
    "ties|llava2mplugowl_ties_merging.py|yes|{name}-llava2mplug-alpha{alpha}|--output {merged} --alpha {alpha} --strategy ties -K {K} --tiesalpha {alpha} --base-mplug {mplug} --base-llava {llava15} --base-llama2 {llama2}"
    "dare_ties|llava2mplugowl_ties_merging.py|yes|{name}-llava2mplug-alpha{alpha}|--output {merged} --alpha {alpha} --strategy dare_ties -K {K} --tiesalpha {alpha} --base-mplug {mplug} --base-llava {llava15} --base-llama2 {llama2}"
    "dare_linear|llava2mplugowl_ties_merging.py|yes|{name}-llava2mplug-alpha{alpha}|--output {merged} --alpha {alpha} --strategy dare_linear -K {K} --tiesalpha {alpha} --base-mplug {mplug} --base-llava {llava15} --base-llama2 {llama2}"
    "svd|baseline_methods.py|yes|{name}-llava2mplug-alpha{alpha}|--method svd --anchor-model {llama2} --host-model {mplug} --donor-model {llava15} --output {merged} --alpha {alpha}"
    "iso|baseline_methods.py|yes|{name}-llava2mplug-alpha{alpha}|--method iso --anchor-model {llama2} --host-model {mplug} --donor-model {llava15} --output {merged} --alpha {alpha}"
    "wudi|baseline_methods.py|yes|{name}-llava2mplug-alpha{alpha}|--method wudi --anchor-model {llama2} --host-model {mplug} --donor-model {llava15} --output {merged} --alpha {alpha} --iter-num ${WUDI_ITER_NUM} --wudi-lr ${WUDI_LR}"
    "wudi2|baseline_methods.py|yes|{name}-llava2mplug-alpha{alpha}|--method wudi2 --anchor-model {llama2} --host-model {mplug} --donor-model {llava15} --output {merged} --alpha {alpha} --iter-num ${WUDI_ITER_NUM} --wudi2-lr ${WUDI2_LR}"
    "ta_hyb|${TA_HYB_SCRIPT}|yes|${TA_HYB_OUT_REL}|--anchor-model {llama2} --host-model {mplug} --donor-model {llava15} --output-dir {merged_base} --rank ${TA_HYB_RANK} --alpha ${TA_HYB_ALPHA} --interp-alpha ${TA_HYB_IA} --multiway-combine ${TA_HYB_MULTIWAY_COMBINE}"
)

if [ -n "$ONLY_METHOD" ]; then
    _valid=false
    _names=""
    for m in "${METHODS[@]}"; do
        IFS='|' read -r _name _rest <<< "$m"
        _names="${_names:+${_names} }${_name}"
        if [ "$_name" = "$ONLY_METHOD" ]; then _valid=true; fi
    done
    if [ "$_valid" != true ]; then
        echo "[ERROR] 未知方法: '${ONLY_METHOD}'，可选: ${_names}" >&2
        exit 1
    fi
fi

expand_tpl() {
    local t="$1" name="$2" merged_path="$3"
    t="${t//\{merged_base\}/$MERGED_BASE}"
    t="${t//\{merged\}/$merged_path}"
    t="${t//\{name\}/$name}"
    t="${t//\{alpha\}/$ALPHA}"
    t="${t//\{K\}/$K}"
    t="${t//\{mplug\}/$MPLUG_OWL_PATH}"
    t="${t//\{llava15\}/$LLAVA_V15_PATH}"
    t="${t//\{llama2\}/$LLAMA2_PATH}"
    printf '%s' "$t"
}

scan_done_tasks() {
    local task_out="$1"
    python3 - "${task_out}" <<'PY'
import glob, json, os, sys
out = set()
for f in glob.glob(os.path.join(sys.argv[1], "*", "*_results.json")):
    if os.path.basename(os.path.dirname(f)) == ".ipynb_checkpoints":
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for k, v in (d.get("results") or {}).items():
        if isinstance(v, dict) and v:
            out.add(k)
print(" ".join(sorted(out)))
PY
}

# ========================= 函数: 合并 → 评测 → 删除 =========================
process_method() {
    local method_name="$1"
    local script="$2"
    local needs_base="$3"
    local out_rel="$4"
    local args_tpl="$5"

    local merged="${MERGED_BASE%/}/$(expand_tpl "$out_rel" "$method_name" "")"
    info "========== 方法: ${method_name} =========="

    local task_out="${LMMS_EVAL_LOGS_DIR}/${method_name}"
    local done_tasks=""
    if [ "$FORCE" != true ] && [ -d "${task_out}" ]; then
        done_tasks=$(scan_done_tasks "${task_out}")
    fi

    # 若全部 8 个数据集都有结果，直接跳过合并与评测，并说明结果位置
    local all_done=true
    for task in $LMMS_DATASETS; do
        if [[ " ${done_tasks} " != *" ${task} "* ]]; then all_done=false; break; fi
    done
    if [ "$FORCE" != true ] && [ "$all_done" = true ]; then
        info "${method_name}: 已有全部 8 个数据集评测结果，跳过合并与评测"
        info "  已有结果位置: ${task_out}  (历次日志: ${LOG_ROOT}/<时间戳>/)"
        say ""
        return 0
    fi

    # ---- 合并 ----
    local merged_complete=true
    for f in ${MP_SHARDS}; do
        if [ ! -s "${merged}/${f}" ]; then merged_complete=false; break; fi
    done
    if [ "$merged_complete" = true ]; then
        info "${method_name}: 合并产物已存在，跳过合并"
    else
        if [ -d "${merged}" ] && [ -e "${merged}/pytorch_model-1-of-33.bin" ]; then
            warn "${method_name}: 检测到不完整的合并产物 ${merged}，重新合并覆盖"
        fi
        info "${method_name}: 开始合并..."
        cd "$MERGE_DIR"

        local script_path="$script"
        if [[ "$script_path" != /* ]]; then
            script_path="${MERGE_DIR}/${script_path}"
        fi
        local extra_args
        extra_args="$(expand_tpl "$args_tpl" "$method_name" "$merged")"
        local cmd="python3 -u ${script_path} ${extra_args}"
        local merge_log="${MERGE_LOG_DIR}/${method_name}.log"
        mkdir -p "${MERGE_LOG_DIR}"
        info "  运行: ${cmd}  (日志: ${merge_log})"
        if ! eval "$cmd" > "${merge_log}" 2>&1; then
            error "${method_name} 合并失败 (详见 ${merge_log})"
            show_tail "${merge_log}"
            return 1
        fi
        info "${method_name}: 合并完成 → ${merged} ($(du -sh "${merged}" 2>/dev/null | awk '{print $1}'))"
    fi

    for f in ${MP_SHARDS}; do
        if [ ! -s "${merged}/${f}" ]; then
            error "${method_name}: 合并产物缺失或为空: ${merged}/${f}"
            return 1
        fi
    done
    say ""

    # ---- lmms-eval 评测 8 数据集 ----
    info "${method_name}: lmms-eval 评测开始 (8 数据集, 在线模式优先)"
    cd "$REPO_DIR"
    local failed_here=()

    run_one_task() {
        local task="$1" offline="$2" logf="$3"
        mkdir -p "$(dirname "$logf")"
        if [ "$offline" = "yes" ]; then
            HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -u -m lmms_eval \
                --model mplug_owl2 \
                --model_args "pretrained=${merged}" \
                --tasks "$task" --batch_size 1 --log_samples \
                --log_samples_suffix "${method_name}_alpha${ALPHA}_${task}" \
                --output_path "${task_out}" > "$logf" 2>&1
        else
            python3 -u -m lmms_eval \
                --model mplug_owl2 \
                --model_args "pretrained=${merged}" \
                --tasks "$task" --batch_size 1 --log_samples \
                --log_samples_suffix "${method_name}_alpha${ALPHA}_${task}" \
                --output_path "${task_out}" > "$logf" 2>&1
        fi
    }

    for task in $LMMS_DATASETS; do
        if [ "$FORCE" != true ] && [[ " ${done_tasks} " == *" ${task} "* ]]; then
            info "  ${method_name} ${task}: 已有评测结果，跳过 (结果位于 ${task_out}; 加 --force 可重评)"
            continue
        fi
        info "  ${method_name} lmms-eval: ${task} ..."
        info "   实时日志: tail -f ${EVAL_LOG_DIR}/${method_name}/${task}.attempt1.log"
        local ok=false
        local logf=""
        local marker="${TMPDIR:-/tmp}/lmms_marker_${method_name}_${task}.$$"
        : > "$marker"
        for attempt in 1 2 3; do
            logf="${EVAL_LOG_DIR}/${method_name}/${task}.attempt${attempt}.log"
            run_one_task "$task" "no" "$logf"
            if [ -n "$(find "${task_out}" -type f -name '*results.json' -newer "${marker}" 2>/dev/null | head -n 1)" ]; then
                ok=true
                break
            fi
            warn "  ${method_name} ${task} 第 ${attempt}/3 次在线评测未产出结果文件, 15s 后重试 (日志: ${logf})..."
            sleep 15
        done
        if [ "$ok" != true ]; then
            logf="${EVAL_LOG_DIR}/${method_name}/${task}.offline.log"
            warn "  ${method_name} ${task} 在线评测仍失败, 尝试离线模式(本地缓存, 日志: ${logf})..."
            : > "$marker"
            run_one_task "$task" "yes" "$logf"
            if [ -n "$(find "${task_out}" -type f -name '*results.json' -newer "${marker}" 2>/dev/null | head -n 1)" ]; then
                ok=true
            fi
        fi
        rm -f "${marker}" 2>/dev/null || true
        if [ "$ok" = true ]; then
            info "  ${method_name} ${task} 完成 (结果: ${task_out})"
        else
            error "  ${method_name} ${task} 评测失败(未产出结果文件, 最后日志: ${logf}), 记录并继续下一个"
            show_tail "$logf"
            failed_here+=("$task")
        fi
    done
    info "${method_name}: lmms-eval 评测完成"
    say ""

    if [ "${#failed_here[@]}" -gt 0 ]; then
        FAILED_TASKS+=("${method_name}:${failed_here[*]}")
        warn "${method_name} 有失败任务 (${failed_here[*]}), 保留合并权重 ${merged} 便于排查/重跑"
    elif [ "$KEEP_WEIGHTS" = true ]; then
        info "${method_name}: --keep-weights 已启用，保留合并权重 ${merged}"
    else
        info "${method_name}: 评测完成，删除合并权重释放磁盘..."
        rm -rf "$merged"
        info "${method_name}: 已删除 ${merged}"
    fi
    say ""
    info "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"
    say ""
}

# ========================= 初始化 =========================
if [ "$DRY_RUN" != true ]; then
    mkdir -p "${LMMS_EVAL_LOGS_DIR}"
fi

CONDA_BASE="$(conda info --base 2>/dev/null || echo '/root/miniconda3')"
# lmms-mplug 环境 activate.d 含依赖未设置变量的脚本 (java_home.sh)，临时关闭 nounset
set +u
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$ENV_PATH"
set -u

if [ "$DRY_RUN" != true ]; then
    mkdir -p "${RUN_LOG_DIR}" "${MERGE_LOG_DIR}" "${EVAL_LOG_DIR}"
    ln -sfn "${RUN_LOG_DIR}" "${LOG_ROOT}/latest"
    LOG_READY=true
fi

info "========================================"
info "AdaMMS + Baselines (G3: LLaVA-v1.5 → mPLUG-Owl2): α=${ALPHA}, lmms-eval 8 数据集"
info "========================================"
if [ -n "$ONLY_METHOD" ]; then
    info "只跑方法: ${ONLY_METHOD}"
else
    info "方法列表:"
    for m in "${METHODS[@]}"; do
        IFS='|' read -r name rest <<< "$m"
        info "  - ${name}"
    done
fi
if [ "$KEEP_WEIGHTS" = true ]; then
    info "磁盘策略: 保留权重 (--keep-weights)"
else
    info "磁盘策略: 评测后删除权重 (合并→评测→删除, 每个 ~15.5GB)"
fi
info "评测框架: lmms-eval (8 数据集): ${LMMS_DATASETS}"
info "结果目录: ${RESULT_DIR}"
info "日志目录: ${RUN_LOG_DIR}$([ "$DRY_RUN" = true ] && echo ' (dry-run 仅打印到终端)')"
info "环境: ${ENV_PATH}"
info "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"
say ""

# ========================= 前置检查 =========================
step "0: 前置检查"

check_model_dir() {
    local name="$1" dir="$2"
    if [ ! -d "$dir" ]; then error "${name} 模型路径不存在: $dir"; return 1; fi
    local idx="${dir}/model.safetensors.index.json"
    if [ ! -s "$idx" ]; then idx="${dir}/pytorch_model.bin.index.json"; fi
    if [ ! -s "$idx" ]; then
        if [ -s "${dir}/model.safetensors" ] || [ -s "${dir}/pytorch_model.bin" ]; then
            info "  ✓ ${name}: ${dir} (单文件权重)"
            return 0
        fi
        error "${name} 缺少索引文件: ${dir}"; return 1
    fi
    local bad
    bad=$(python3 - "$idx" "$dir" <<'PY'
import json, os, sys
idx, d = sys.argv[1], sys.argv[2]
try:
    wm = json.load(open(idx))["weight_map"]
except Exception as e:
    print(f"index_json_invalid:{e}"); raise SystemExit
bad = []
for f in sorted(set(wm.values())):
    p = os.path.join(d, f)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        bad.append(f)
print(",".join(bad))
PY
)
    if [ -n "$bad" ]; then error "${name} 分片缺失或 0 字节: ${bad}"; return 1; fi
    info "  ✓ ${name}: ${dir}"
    return 0
}

check_model_dir "mPLUG-Owl2 (host)" "$MPLUG_OWL_PATH" || exit 1
check_model_dir "LLaVA-v1.5 (donor)" "$LLAVA_V15_PATH" || exit 1

NEEDS_BASE=false
for m in "${METHODS[@]}"; do
    IFS='|' read -r name script needs_base out_rel args <<< "$m"
    if [ -z "$ONLY_METHOD" ] || [ "$name" = "$ONLY_METHOD" ]; then
        if [ "$needs_base" = "yes" ]; then NEEDS_BASE=true; fi
    fi
done
if [ "$NEEDS_BASE" = true ]; then
    check_model_dir "Llama-2-7b-hf (base)" "$LLAMA2_PATH" || exit 1
fi

for m in "${METHODS[@]}"; do
    IFS='|' read -r _name _script _needs_base _out_rel _args <<< "${m}"
    if [ -n "$ONLY_METHOD" ] && [ "$_name" != "$ONLY_METHOD" ]; then continue; fi
    if [[ "$_script" == /* ]]; then _sp="$_script"; else _sp="${MERGE_DIR}/${_script}"; fi
    if [ ! -f "$_sp" ]; then error "${_name}: 合并脚本不存在: $_sp"; exit 1; fi
done
info "  ✓ 合并脚本就绪"

MERGED_FREE_GB=$(df -BG --output=avail "${MERGED_BASE}" | tail -1 | tr -dc '0-9')
HF_FREE_GB=$(df -BG --output=avail "${HF_HOME}" | tail -1 | tr -dc '0-9')
if [ "${MERGED_FREE_GB}" -lt 40 ]; then
    error "${MERGED_BASE} 剩余 ${MERGED_FREE_GB}G < 40G, 无法存放合并权重"
    exit 1
fi
if [ "${HF_FREE_GB}" -lt 5 ]; then
    warn "${HF_HOME} 剩余 ${HF_FREE_GB}G < 5G, 数据集在线补下载可能失败"
fi
info "  ✓ 磁盘: ${MERGED_BASE} 剩余 ${MERGED_FREE_GB}G, 数据集缓存盘剩余 ${HF_FREE_GB}G"
info "  ✓ 网络: HF_ENDPOINT=${HF_ENDPOINT}, 代理=${https_proxy:-未设置(直连镜像)}, 在线下载=开启"
say ""
if [ "$DRY_RUN" = true ]; then
    info "--dry-run 通过：参数 / 模型文件 / 磁盘 / 脚本检查均正常，未执行合并或评测"
    exit 0
fi

# ========================= 逐个方法 =========================
step "1: 逐个方法合并 + 评测"

FAILED_METHODS=()
FAILED_TASKS=()
for m in "${METHODS[@]}"; do
    IFS='|' read -r name script needs_base out_rel args <<< "$m"
    if [ -n "$ONLY_METHOD" ] && [ "$name" != "$ONLY_METHOD" ]; then
        info "跳过方法: ${name} (--only ${ONLY_METHOD})"
        say ""
        continue
    fi
    if ! process_method "$name" "$script" "$needs_base" "$out_rel" "$args"; then
        FAILED_METHODS+=("$name")
    fi
done

# ========================= 汇总 =========================
info "========================================"
if [ "${#FAILED_METHODS[@]}" -eq 0 ] && [ "${#FAILED_TASKS[@]}" -eq 0 ]; then
    info "全部完成！"
else
    [ "${#FAILED_METHODS[@]}" -gt 0 ] && error "以下方法合并失败: ${FAILED_METHODS[*]}"
    [ "${#FAILED_TASKS[@]}" -gt 0 ] && error "以下任务未产出结果: ${FAILED_TASKS[*]}"
    error "存在失败项 (详见上方报错与 ${LOG_FILE})"
fi
info "========================================"
say ""
if [ "$KEEP_WEIGHTS" = true ]; then
    say "合并模型保留在: ${MERGED_BASE} (产物目录见 METHODS 表 out_rel)"
else
    say "合并权重已删除 (评测后自动清理)"
fi
say ""
say "lmms-eval 结果: ${LMMS_EVAL_LOGS_DIR}/"
say "本次运行日志目录: ${RUN_LOG_DIR}"
say "  摘要日志: ${LOG_FILE}"
say "  合并日志: ${MERGE_LOG_DIR}/{method}.log"
say "  评测日志: ${EVAL_LOG_DIR}/{method}/{task}.attempt{1..3}.log (及 .offline.log)"
say ""
say "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"

if [ "${#FAILED_METHODS[@]}" -gt 0 ] || [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
    exit 1
fi
