#!/bin/bash
###############################################################################
# AdaMMS + Baselines: LLaVA-OneVision-Qwen → Qwen2-VL
# 统一 α=0.3, 全部用 lmms-eval 评测 8 数据集
#
# 方法列表 (全部在下面 METHODS 表里定义, 新增方法只加一行):
#   1. adamms        — 线性插值 (llava-qwen2qwenvl.py --interpolation)
#   2. task_arith    — Task Arithmetic (llava-qwen2qwenvl_ties_merging.py --strategy task_arithmetic)
#   3. ties          — TIES Merging (--strategy ties)
#   4. dare_ties     — DARE-TIES (--strategy dare_ties)
#   5. dare_linear   — DARE-Linear (--strategy dare_linear)
#   6. svd           — TSV(svd) Merging   (baseline/adamms/baseline_methods.py --method svd)
#   7. iso           — Iso-C              (baseline_methods.py --method iso)
#   8. wudi          — WUDI Merging v1    (baseline_methods.py --method wudi, 300 iters)
#   9. wudi2         — OptMerge / WUDI v2 (baseline_methods.py --method wudi2, 300 iters)
#  10. ta_hyb        — 用户方法 TA_hyb (/root/autodl-fs/HYM/ta_hyb.py, rank=128, band alpha=0.5, 插值 ia=0.3 对齐统一 α)
#
# svd/iso/wudi/wudi2 是从 MLLMerging/LLaMA-Factory 适配到本模型对 (anchor=Qwen2-7B,
# workspace experts=[Qwen2-VL host, LLaVA-OneVision donor], 统一 alpha=0.3) 的单文件实现:
#   /root/autodl-fs/HYM/baseline/adamms/baseline_methods.py
#
# 全局统一插值系数 α=0.3 (AdaMMS: 0.7·Qwen2VL+0.3·OneVision; baselines: tiesalpha=0.3;
#   ta_hyb: interp_alpha ia=0.3, 其余超参见下方 TA_HYB_* 变量), 输出目录为
#   ${MERGED_BASE}/Qwen2-VL-7B-Instruct/ta_hyb_r128_a0p5_ia0p3
# 全部用 lmms-eval 评测 (不用 VLMEvalKit)
#
# 磁盘策略: 合并一个 → 评测一个 → 删除权重 (每个 ~16GB)
#   加 --keep-weights 可保留
#
# 8 数据集 (lmms-eval 任务名):
#   mmmu_val, mme, mmstar, ocrbench, textvqa_val, ok_vqa_val2014, gqa, vizwiz_vqa_val
#   (mmstar = 原 seedbench; seedbench 8 帧/行且 17,990 条, batch=1 推理约 14 小时, 已替换)
#
# 环境: /root/autodl-fs/envs/qwen2vl-merge
#
# 用法 (推荐 screen；脚本自身已按运行/方法/任务分文件落盘日志，无需 screen -L):
#   screen -S adamms
#     bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh
# 若仍要 screen 录像，用每次运行独立的时间戳文件：
#   screen -S adamms -L -Logfile /root/autodl-fs/results/adamms/logs/screen_$(date +%Y%m%d_%H%M%S).log \
#     bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh
###############################################################################

set -uo pipefail

# ========================= 解析参数 =========================
KEEP_WEIGHTS=false
ONLY_METHOD=""     # 可指定只跑某个方法: --only adamms
USE_PROXY=false    # --proxy: 数据集走本机 clash 代理 (等价于终端先执行 proxy_on)
DRY_RUN=false      # --dry-run: 只跑参数/模型/磁盘/脚本前置检查，不合并、不评测
FORCE=false        # --force: 忽略已有评测结果, 全部任务重跑

usage() {
    echo "用法: bash run_adamms.sh [--keep-weights] [--only METHOD] [--proxy] [--dry-run] [--force]"
    echo ""
    echo "  默认: 跑全部方法 (见 METHODS 表: adamms, task_arith, ties, dare_ties, dare_linear,"
    echo "        svd, iso, wudi, wudi2, ta_hyb);"
    echo "        已有 *_results.json 的 (方法, 任务) 自动跳过, 不重复评测"
    echo "  --only METHOD:  只跑指定方法 (如 adamms / svd / wudi2 / ta_hyb, 合法值以 METHODS 表为准)"
    echo "  --keep-weights: 评测后保留合并权重 (默认删除)"
    echo "  --proxy:        数据集下载走本机 clash:7890 (或先在终端执行 proxy_on 再运行)"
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
# 本脚本位于 <HYM>/run/qwen2vl/；baseline 合并脚本在 <HYM>/baseline/adamms/；
# 自己的方法在 <HYM>/ta_hyb.py。用脚本自身位置推导路径，整个 HYM 目录可搬家。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HYM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_DIR="${HYM_ROOT}"
MERGE_DIR="${HYM_ROOT}/baseline/adamms"
SEARCH_DIR="${SCRIPT_DIR}"
ENV_PATH="/root/autodl-fs/envs/qwen2vl-merge"

# 模型路径
QWEN2_VL_PATH="/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct"
LLAVA_OV_PATH="/root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si"
QWEN2_7B_PATH="/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct"

# 统一插值系数
ALPHA="0.3"
K="0.5"  # TIES/DARE 的保留比例参数

# ---------- 用户方法 TA_hyb (/root/autodl-fs/HYM/ta_hyb.py) ----------
# 配方与对齐口径 (见 HYM/TA_hyb_方法说明.md、TA_hyb_实验分析_消融与基线.md):
#   - ta_hyb 的 interp_alpha (ia) 与 AdaMMS 的 α 公式角色相同:
#       W* = W_A + ia*(W_B - W_A) + Δ,   AdaMMS(α): W* = W_A + α*(W_B - W_A)
#     因此 ia 取统一的 α=0.3, 与 adamms/task_arith/ties/dare_* 同 α 横向对比;
#     (ta_hyb 自己归档的最优配方是 ia=0.1, 需要复现最优可改 TA_HYB_IA=0.1)
#   - ta_hyb 的 alpha (band 注入强度, 默认 0.5) 是方法独有的强度超参,
#     其它 baseline 没有对应项, 保持方法默认值 0.5。
#   - rank=128 为确认配方。
# 输出目录固定为 <output-dir>/<host_model basename>/ta_hyb_r<rank>_a<alpha>_ia<ia>
# (小数点写成 p, 见 ta_hyb.py 的 _fmt/_output_root); 这里用同样规则推出预期产物路径,
# 用于跳过合并/完整性检查/评测/清理。改参数时只改这几个变量即可同时改 args 和路径。
TA_HYB_SCRIPT="${HYM_ROOT}/ta_hyb.py"
TA_HYB_RANK=128
TA_HYB_ALPHA=0.5
TA_HYB_IA=0.3    # = 统一 α=0.3 (与 baseline 同 α 对比; ta_hyb 自评最优为 0.1)
# multiway 碰撞合并方式: 当前 G1 无碰撞, 两种等价; G3 有碰撞实验中 mean 的 SUM8 更高
# (420.27 vs 418.40, 见 HYM/TA_hyb_实验分析_消融与基线.md §2.2), 故流水线统一取 mean
TA_HYB_MULTIWAY_COMBINE="mean"

# ---------- MLLM baseline (baseline/adamms/baseline_methods.py: svd/iso/wudi/wudi2) ----------
# alpha 统一走全局 ALPHA=0.3 (W* = W_base + alpha * merged_delta);
# wudi 用 Adam(iter=300, lr=1e-5, chunks=2), wudi2 用 SGD(iter=300, lr=1e-4, momentum=0.9)
WUDI_ITER_NUM=300
WUDI_LR=1e-5
WUDI2_LR=1e-4
_ta_hyb_fmt() { printf '%g' "$1" | sed 's/\./p/g; s/-/m/g'; }   # 对齐 ta_hyb.py::_fmt
TA_HYB_OUT_REL="$(basename "${QWEN2_VL_PATH%/}")/ta_hyb_r${TA_HYB_RANK}_a$(_ta_hyb_fmt "${TA_HYB_ALPHA}")_ia$(_ta_hyb_fmt "${TA_HYB_IA}")"

# 合并产物根目录
MERGED_BASE="/root/autodl-tmp"
QWEN_SHARDS="model-00001-of-00005.safetensors model-00002-of-00005.safetensors model-00003-of-00005.safetensors model-00004-of-00005.safetensors model-00005-of-00005.safetensors"

# 结果目录
RESULT_DIR="/root/autodl-fs/results/adamms"
LMMS_EVAL_LOGS_DIR="${RESULT_DIR}/lmms_eval_logs"
# 日志: 每次运行一个独立时间戳目录, 合并/评测分别写各自文件, 不再全部混进一个 run.log / screen.log
LOG_ROOT="${RESULT_DIR}/logs"
RUN_ID="$(date '+%Y%m%d_%H%M%S')"
if [ -e "${LOG_ROOT}/${RUN_ID}" ]; then
    RUN_ID="${RUN_ID}_$$"
fi
RUN_LOG_DIR="${LOG_ROOT}/${RUN_ID}"
LOG_FILE="${RUN_LOG_DIR}/run.log"
MERGE_LOG_DIR="${RUN_LOG_DIR}/merge"
EVAL_LOG_DIR="${RUN_LOG_DIR}/eval"

# 评测数据集 (全部走 lmms-eval)
# 注意: ok_vqa → ok_vqa_val2014, vizwiz_vqa → vizwiz_vqa_val (使用具体子任务而非group名)
LMMS_DATASETS="mmmu_val mme mmstar ocrbench textvqa_val ok_vqa_val2014 gqa vizwiz_vqa_val"

# GPU
export CUDA_VISIBLE_DEVICES=0
# 减少显存碎片化，避免 OOM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# HuggingFace 镜像 + 缓存放数据盘 (系统盘太小)
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-fs/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
# 保持线上下载: 评测时若缓存缺失/指纹变化, 允许 lmms-eval 联网补下 (不再设置 HF_HUB_OFFLINE)
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
if [ "$USE_PROXY" = true ]; then
    # 与终端 proxy_on 等价 (需 clash 已在 7890 端口运行)
    export http_proxy="http://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export https_proxy="http://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export all_proxy="socks5://127.0.0.1:${CLASH_HTTP_PORT:-7890}"
    export no_proxy="localhost,127.0.0.1,localaddress,.localdomain.com,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
fi
# 设置 token (部分数据集如 mmstar/ocrbench/mme/gqa 需要)
export HF_TOKEN=$(cat /root/autodl-fs/huggingface/token 2>/dev/null || echo "")
# Python 子进程不缓冲 stdout/stderr: 合并/lmms-eval 的进度与 tqdm 实时落盘, 不用等进程结束
export PYTHONUNBUFFERED=1

# 颜色
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
# 日志实时双写: 终端一行 + run.log 追加一行 (不经过 tee 管道, 避免 stdio 块缓冲导致日志攒到最后才出现)
LOG_READY=false
_log_append() { if [ "$LOG_READY" = true ]; then printf '%s\n' "$1" >> "$LOG_FILE"; fi; }
info()  { local m="${GREEN}[INFO]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
warn()  { local m="${YELLOW}[WARN]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
error() { local m="${RED}[ERROR]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
step()  { local m="${BLUE}[STEP]${NC} $(date '+%H:%M:%S') $*"; printf '%s\n' "$m"; _log_append "$m"; }
say()   { printf '%s\n' "$*"; _log_append "$*"; }
show_tail() {  # 把子进程日志末尾 30 行(处理 \r)同时打到终端和 run.log
    local out
    out=$(tr '\r' '\n' < "$1" | tail -n 30)
    printf '%s\n' "$out"
    _log_append "$out"
}

# ========================= 方法定义 =========================
# 每个方法 5 个字段: 名称|合并脚本|是否需要base|产物相对目录 out_rel|合并参数模板 args
#   - 合并脚本: 绝对路径，或相对 $MERGE_DIR 的路径（如 llava-qwen2qwenvl.py）
#   - 是否需要base: yes = 需要 Qwen2-7B-Instruct (task vector 零点)，用于前置校验；
#                   no  = 不需要
#   - out_rel: 合并产物目录，相对 $MERGED_BASE；支持占位符
#              {name} {alpha} {K} {qwen2vl} {llavaov} {qwen2_7b} {merged_base}
#   - args: 传给合并脚本的参数模板；额外支持 {merged} (合并产物绝对路径)
# 新增/替换方法: 只改这张表即可（脚本路径、参数都任意），--only 和方法列表自动同步。
#   例: "mymethod|/abs/path/my_merge.py|yes|{name}-alpha{alpha}|--out {merged} --alpha {alpha}"
declare -a METHODS=(
    "adamms|llava-qwen2qwenvl.py|no|{name}-llava2qwen-alpha{alpha}|--output {merged} --alpha {alpha} --interpolation"
    "task_arith|llava-qwen2qwenvl_ties_merging.py|yes|{name}-llava2qwen-alpha{alpha}|--output {merged} --alpha {alpha} --strategy task_arithmetic -K {K} --tiesalpha {alpha}"
    "ties|llava-qwen2qwenvl_ties_merging.py|yes|{name}-llava2qwen-alpha{alpha}|--output {merged} --alpha {alpha} --strategy ties -K {K} --tiesalpha {alpha}"
    "dare_ties|llava-qwen2qwenvl_ties_merging.py|yes|{name}-llava2qwen-alpha{alpha}|--output {merged} --alpha {alpha} --strategy dare_ties -K {K} --tiesalpha {alpha}"
    "dare_linear|llava-qwen2qwenvl_ties_merging.py|yes|{name}-llava2qwen-alpha{alpha}|--output {merged} --alpha {alpha} --strategy dare_linear -K {K} --tiesalpha {alpha}"
    "svd|baseline_methods.py|yes|{name}-llava2qwen-alpha{alpha}|--method svd --anchor-model {qwen2_7b} --host-model {qwen2vl} --donor-model {llavaov} --output {merged} --alpha {alpha}"
    "iso|baseline_methods.py|yes|{name}-llava2qwen-alpha{alpha}|--method iso --anchor-model {qwen2_7b} --host-model {qwen2vl} --donor-model {llavaov} --output {merged} --alpha {alpha}"
    "wudi|baseline_methods.py|yes|{name}-llava2qwen-alpha{alpha}|--method wudi --anchor-model {qwen2_7b} --host-model {qwen2vl} --donor-model {llavaov} --output {merged} --alpha {alpha} --iter-num ${WUDI_ITER_NUM} --wudi-lr ${WUDI_LR}"
    "wudi2|baseline_methods.py|yes|{name}-llava2qwen-alpha{alpha}|--method wudi2 --anchor-model {qwen2_7b} --host-model {qwen2vl} --donor-model {llavaov} --output {merged} --alpha {alpha} --iter-num ${WUDI_ITER_NUM} --wudi2-lr ${WUDI2_LR}"
    "ta_hyb|${TA_HYB_SCRIPT}|yes|${TA_HYB_OUT_REL}|--anchor-model {qwen2_7b} --host-model {qwen2vl} --donor-model {llavaov} --output-dir {merged_base} --rank ${TA_HYB_RANK} --alpha ${TA_HYB_ALPHA} --interp-alpha ${TA_HYB_IA} --multiway-combine ${TA_HYB_MULTIWAY_COMBINE}"
)

# --only 合法性校验 (自动以 METHODS 表为准)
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

# 模板占位符替换 (纯字符串替换, 不 eval; 注意 {merged_base} 必须先于 {merged} 替换)
expand_tpl() {
    local t="$1" name="$2" merged_path="$3"
    t="${t//\{merged_base\}/$MERGED_BASE}"
    t="${t//\{merged\}/$merged_path}"
    t="${t//\{name\}/$name}"
    t="${t//\{alpha\}/$ALPHA}"
    t="${t//\{K\}/$K}"
    t="${t//\{qwen2vl\}/$QWEN2_VL_PATH}"
    t="${t//\{llavaov\}/$LLAVA_OV_PATH}"
    t="${t//\{qwen2_7b\}/$QWEN2_7B_PATH}"
    printf '%s' "$t"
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

    # ---- 合并 ----
    # 只有 5 个 shard 全部非空才算合并完成 (ta_hyb 等流式写法按 shard 逐个写出,
    # 中断后可能只留下部分文件; 旧版只看 shard1 会误判为"已存在"并卡在完整性检查)
    local merged_complete=true
    for f in ${QWEN_SHARDS}; do
        if [ ! -s "${merged}/${f}" ]; then merged_complete=false; break; fi
    done
    if [ "$merged_complete" = true ]; then
        info "${method_name}: 合并产物已存在，跳过合并"
    else
        if [ -d "${merged}" ] && [ -e "${merged}/model-00001-of-00005.safetensors" ]; then
            warn "${method_name}: 检测到不完整的合并产物 ${merged}，重新合并覆盖"
        fi
        info "${method_name}: 开始合并..."
        cd "$MERGE_DIR"
        export QWEN2_VL_PATH LLAVA_OV_PATH QWEN2_7B_PATH

        # 脚本可为绝对路径(如 HYM/ta_hyb.py) 或相对 $MERGE_DIR 的路径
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

    # 合并产物完整性检查: 5 个 shard 必须存在且非空 (防止 symlink/写出异常后被误评)
    for f in ${QWEN_SHARDS}; do
        if [ ! -s "${merged}/${f}" ]; then
            error "${method_name}: 合并产物缺失或为空: ${merged}/${f}"
            return 1
        fi
    done
    say ""

    # ---- lmms-eval 评测 8 数据集 ----
    # 注意: lmms-eval (v0.2.3 本地版) 捕获异常后进程退出码仍为 0, 且在线拉元数据偶发
    # ConnectionError。因此这里以"是否新产出 *_results.json"判断成败, 失败先在线重试,
    # 再尝试离线读本地缓存; 有任务失败时保留权重便于重跑。
    # 已有结果的任务默认跳过 (不重复评测), 加 --force 可强制重评。
    info "${method_name}: lmms-eval 评测开始 (8 数据集, 在线模式优先)"
    cd "$REPO_DIR"
    local task_out="${LMMS_EVAL_LOGS_DIR}/${method_name}"
    local failed_here=()

    # 扫描该结果目录下所有 *_results.json (含 .ipynb_checkpoints 之外的真实结果), 取出已评测过的 task 名
    local done_tasks=""
    done_tasks=$(python3 - "${task_out}" <<'PY'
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
)

    # 每个任务、每次尝试单独写一个日志文件, 不把子进程的 tqdm/样本输出刷进 run.log 或终端
    # 用 python3 -u + PYTHONUNBUFFERED=1 让 tqdm/日志实时落盘, 可边跑边 tail -f
    run_one_task() {
        local task="$1" offline="$2" logf="$3"
        mkdir -p "$(dirname "$logf")"
        if [ "$offline" = "yes" ]; then
            HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -u -m lmms_eval \
                --model qwen2_vl \
                --model_args "pretrained=${merged},use_flash_attention_2=True" \
                --tasks "$task" --batch_size 1 --log_samples \
                --log_samples_suffix "${method_name}_alpha${ALPHA}_${task}" \
                --output_path "${task_out}" > "$logf" 2>&1
        else
            python3 -u -m lmms_eval \
                --model qwen2_vl \
                --model_args "pretrained=${merged},use_flash_attention_2=True" \
                --tasks "$task" --batch_size 1 --log_samples \
                --log_samples_suffix "${method_name}_alpha${ALPHA}_${task}" \
                --output_path "${task_out}" > "$logf" 2>&1
        fi
    }

    for task in $LMMS_DATASETS; do
        # 已评测过 (results.json 里已有该 task) 就跳过, --force 时重评
        if [ "$FORCE" != true ] && [[ " ${done_tasks} " == *" ${task} "* ]]; then
            info "  ${method_name} ${task}: 已有评测结果，跳过 (已存在位置: ${task_out}) (加 --force 可重评)"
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
            info "  ${method_name} ${task} 完成 (日志: ${logf})"
        else
            error "  ${method_name} ${task} 评测失败(未产出结果文件, 最后日志: ${logf}), 记录并继续下一个"
            show_tail "$logf"
            failed_here+=("$task")
        fi
    done
    info "${method_name}: lmms-eval 评测完成"
    say ""

    # ---- 删除权重释放磁盘 ----
    if [ "${#failed_here[@]}" -gt 0 ]; then
        FAILED_TASKS+=("${method_name}:${failed_here[*]}")
        warn "${method_name} 有失败任务 (${failed_here[*]}), 保留合并权重 ${merged} 便于排查/重跑"
    elif [ "$KEEP_WEIGHTS" = true ]; then
        info "${method_name}: --keep-weights 已启用，保留合并权重"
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

# 激活环境
CONDA_BASE="$(conda info --base 2>/dev/null || echo '/root/miniconda3')"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "$ENV_PATH"

# 本次运行摘要由 info/warn/error/step/say 实时双写(终端 + run.log 追加), 不再用
# `exec > >(tee -a ...)`: tee 对普通文件是块缓冲, 会让 run.log 攒一批才落盘。
# 子进程输出一律写各自的日志文件(带 -u 实时落盘), 不进 run.log。
# dry-run 只打印到终端，不落盘
if [ "$DRY_RUN" != true ]; then
    mkdir -p "${RUN_LOG_DIR}" "${MERGE_LOG_DIR}" "${EVAL_LOG_DIR}"
    ln -sfn "${RUN_LOG_DIR}" "${LOG_ROOT}/latest"
    LOG_READY=true
fi

info "========================================"
info "AdaMMS + Baselines: 统一 α=${ALPHA}, 全 lmms-eval 评测"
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
    info "磁盘策略: 评测后删除权重 (合并→评测→删除, 每个 ~16GB)"
fi
info "评测框架: lmms-eval (8 数据集)"
info "数据集: ${LMMS_DATASETS}"
info "结果目录: ${RESULT_DIR}"
info "日志目录: ${RUN_LOG_DIR}$([ "$DRY_RUN" = true ] && echo ' (dry-run 仅打印到终端)')"
info "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"
say ""

# ========================= 前置检查 =========================
step "0: 前置检查"

# 校验模型目录: index json 非空且可解析, 且所有分片存在且大小 > 0
check_model_dir() {
    local name="$1" dir="$2"
    local idx="${dir}/model.safetensors.index.json"
    if [ ! -d "$dir" ]; then
        error "${name} 模型路径不存在: $dir"
        return 1
    fi
    if [ ! -s "$idx" ]; then
        error "${name} 的 ${idx} 不存在或为空 (模型文件可能损坏/未下载完整)"
        return 1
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
    if [ -n "$bad" ]; then
        error "${name} 分片缺失或 0 字节: ${bad}"
        return 1
    fi
    info "  ✓ ${name}: ${dir}"
    return 0
}

check_model_dir "Qwen2-VL" "$QWEN2_VL_PATH" || exit 1
check_model_dir "LLaVA-OneVision" "$LLAVA_OV_PATH" || exit 1

# baseline 方法需要的 Qwen2-7B base
NEEDS_BASE=false
for m in "${METHODS[@]}"; do
    IFS='|' read -r name script needs_base out_rel args <<< "$m"
    if [ -z "$ONLY_METHOD" ] || [ "$name" = "$ONLY_METHOD" ]; then
        if [ "$needs_base" = "yes" ]; then
            NEEDS_BASE=true
        fi
    fi
done
if [ "$NEEDS_BASE" = true ]; then
    check_model_dir "Qwen2-7B (base)" "$QWEN2_7B_PATH" || exit 1
fi

# 要跑的方法的合并脚本必须存在 (绝对路径或相对 $MERGE_DIR)
for m in "${METHODS[@]}"; do
    IFS='|' read -r _name _script _needs_base _out_rel _args <<< "${m}"
    if [ -n "$ONLY_METHOD" ] && [ "$_name" != "$ONLY_METHOD" ]; then continue; fi
    if [[ "$_script" == /* ]]; then
        _sp="$_script"
    else
        _sp="${MERGE_DIR}/${_script}"
    fi
    if [ ! -f "$_sp" ]; then
        error "${_name}: 合并脚本不存在: $_sp"
        exit 1
    fi
done
info "  ✓ 合并脚本就绪"

# 磁盘空间: 每个合并产物约 16GB, autodl-tmp 至少留 40GB; 数据集缓存盘至少留 5GB
MERGED_FREE_GB=$(df -BG --output=avail "${MERGED_BASE}" | tail -1 | tr -dc '0-9')
HF_FREE_GB=$(df -BG --output=avail "${HF_HOME}" | tail -1 | tr -dc '0-9')
if [ "${MERGED_FREE_GB}" -lt 40 ]; then
    error "${MERGED_BASE} 剩余 ${MERGED_FREE_GB}G < 40G, 无法存放合并权重 (请先清理)"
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

# ========================= 逐个方法: 合并 → 评测 → 删除 =========================
step "1: 逐个方法合并 + 评测"

FAILED_METHODS=()
FAILED_TASKS=()
for m in "${METHODS[@]}"; do
    IFS='|' read -r name script needs_base out_rel args <<< "$m"

    # 如果指定了 --only，跳过其他方法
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
    say "合并模型保留在: ${MERGED_BASE} (具体产物目录见 METHODS 表 out_rel)"
else
    say "合并权重已删除 (评测后自动清理)"
fi
say ""
say "lmms-eval 结果: ${LMMS_EVAL_LOGS_DIR}/"
say "  目录结构: ${LMMS_EVAL_LOGS_DIR}/{method}/{task}/"
say ""
say "本次运行日志目录: ${RUN_LOG_DIR}"
say "  摘要日志: ${LOG_FILE}"
say "  合并日志: ${MERGE_LOG_DIR}/{method}.log"
say "  评测日志: ${EVAL_LOG_DIR}/{method}/{task}.attempt{1..3}.log (及 .offline.log)"
say ""
say "磁盘剩余: $(df -h /root/autodl-tmp | tail -1 | awk '{print $4}')"

if [ "${#FAILED_METHODS[@]}" -gt 0 ] || [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
    exit 1
fi
