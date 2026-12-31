# AutoDL 多模态融合与评测环境安装 / 适配指南（独立完整版）

本文档是独立文档，不依赖其他 md 文件即可完成环境搭建、修复与验证。覆盖 HYM / AdaMMS 复现所需的两个 Conda 环境：

| 环境 | 路径 | 主要用途 | 关键版本 |
|---|---|---|---|
| `qwen2vl-merge` | `/root/autodl-fs/envs/qwen2vl-merge` | Qwen2-VL-7B-Instruct、LLaVA-OneVision-Qwen2-7B 合并与评测 | torch 2.5.1+cu121、transformers 4.45.0 |
| `lmms-mplug` | `/root/autodl-fs/envs/lmms-mplug` | mPLUG-Owl2-llama2-7B、LLaVA-v1.5-7B 评测 | torch 2.0.1+cu117、torchvision 0.15.2、transformers 4.31.0 |

一键脚本：`/root/autodl-fs/HYM/setup_envs.sh`（本文档同目录）。

---

## 1. 机器、目录与磁盘约定

典型环境为 AutoDL 容器（无 systemd，PyTorch 显存/内存受限）：

| 路径 | 说明 | 注意事项 |
|---|---|---|
| `/` | 系统根分区（通常约 30G） | **极易满**；pip 默认缓存/临时目录都在这里 |
| `/root/autodl-fs` | 持久存储（约 200G，AutoFS 网络盘） | 放 conda 环境、源码、模型、HF 缓存、评测结果 |
| `/root/autodl-tmp` | 临时/高速盘（约 200G） | 放合并产物（每个 7B 合并模型约 16G）、Clash 运行目录 |
| `/root/autodl-fs/envs` | Conda 环境目录 | `qwen2vl-merge`、`lmms-mplug` |
| `/root/autodl-fs/AdaMMS_downloaded_models` | 本地模型权重 | 见 §5 |
| `/root/autodl-fs/results/adamms` | 评测结果与日志 | lmms-eval JSON / samples / run.log |
| `/root/autodl-fs/huggingface` | `HF_HOME` | 数据集 arrow 缓存、vision tower、HF token 文件 |
| `/root/autodl-fs/HYM` | 本方法/baseline 与流水线脚本目录 | 本文档与一键脚本所在处 |

### 必须首先做的磁盘设置

```bash
mkdir -p /root/autodl-fs/tmp/pip_cache /root/autodl-fs/tmp/pip_tmp
export TMPDIR=/root/autodl-fs/tmp/pip_tmp
export PIP_CACHE_DIR=/root/autodl-fs/tmp/pip_cache
```

不设置时，`pip install torch` + CUDA 依赖展开约 8GB，会把根分区撑爆并报 `[Errno 28] No space left on device`。

### 代码仓库与模型目录

```text
/root/autodl-fs/
├── envs/
│   ├── qwen2vl-merge/
│   └── lmms-mplug/
├── AdaMMS_downloaded_models/
│   ├── Qwen2-VL-7B-Instruct/
│   ├── llava-onevision-qwen2-7b-si/
│   ├── Qwen2-7B-Instruct/
│   ├── mplug-owl2-llama2-7b/
│   └── llava-v1.5-7b/
├── mPLUG-Owl/mPLUG-Owl2/        # mPLUG-Owl2 源码（editable 安装）
├── LLaVA-NeXT/                  # 供 qwen2vl-merge 使用（editable 安装）
├── LLaVA-NeXT-mplug/            # 供 lmms-mplug 使用的隔离副本（含 4.31 兼容补丁）
├── lmms-eval/                   # 共享 lmms-eval 源码（供 qwen2vl-merge 使用）
├── lmms-eval-mplug/             # lmms-mplug 隔离副本（含 mplug_owl2 适配器）
├── VLMEvalKit-full/             # VLMEvalKit 源码（commit c83968e）
├── huggingface/                 # HF_HOME（token 放在 huggingface/token）
├── tmp/
│   ├── pip_cache/
│   └── pip_tmp/
├── results/adamms/              # 评测结果与日志
└── HYM/
    ├── setup_envs.sh            # 一键安装/修复脚本
    └── ENV_SETUP_GUIDE.md       # 本文档
```

> 由于运行中的 `qwen2vl-merge` 实验不能被修改，`lmms-mplug` 使用独立的 `LLaVA-NeXT-mplug` 与 `lmms-eval-mplug` 副本，避免改动 `qwen2vl-merge` 所需的源码。

---

## 2. 最终版本清单

### 2.1 `qwen2vl-merge`（Qwen2-VL / LLaVA-OneVision-Qwen2）

| 组件 | 固定版本 | 原因 |
|---|---|---|
| Python | 3.10 | 全项目统一 |
| torch / torchvision | `2.5.1` + `2.0.1`，`cu121` | Qwen2-VL + flash_attn 稳定组合 |
| transformers | `4.45.0` | 支持 Qwen2-VL；高于 5.x 要求 torch>=2.6 |
| accelerate | `0.34.0` | 与 transformers 4.45 配套 |
| numpy | `1.26.4` | 避免 opencv 5 / sklearn 的 ABI 冲突 |
| huggingface-hub | `0.25.2` | transformers 4.45 / datasets 2.16 要求 `<1.0` |
| datasets | `2.16.1` | 高版本会拉入 huggingface_hub>=2 |
| evaluate | `>=0.4.0` | lmms-eval 依赖 |
| opencv-python-headless | `4.10.0.84` | 5.x 要求 numpy>=2 |
| moviepy | `1.0.3` | 2.x 移除 `moviepy.editor`，VLMEvalKit 不兼容 |
| sentence-transformers | `2.7.0` | 6.x 要求 transformers>=5 |
| flash_attn | `2.7.4.post1` | Qwen2-VL `use_flash_attention_2=True` |
| qwen-vl-utils | `0.0.14` | Qwen2-VL processor 依赖 |
| LLaVA-NeXT | `1.7.0.dev0`（git `bce12e4`） | 提供 `LlavaQwenForCausalLM` / OneVision 代码 |
| lmms-eval | `0.2.3`（git `f0b6a8ea`） | 支持 Qwen2-VL 的基线 commit |
| VLMEvalKit | `0.2rc1`（git `c83968e`） | 支持 Qwen2-VL 的修复版 |

### 2.2 `lmms-mplug`（mPLUG-Owl2 / LLaVA-v1.5）

| 组件 | 固定版本 | 原因 |
|---|---|---|
| Python | 3.10 | 与 mPLUG-Owl2 兼容 |
| torch / torchvision | `2.0.1+cu117` / `0.15.2+cu117` | mPLUG-Owl2 原始依赖要求，也是当前稳定组合 |
| triton | `2.0.0` | 随 torch 2.0.1 安装 |
| transformers | `4.31.0` | mPLUG-Owl2 固定依赖 |
| accelerate | `0.21.0` | mPLUG-Owl2 固定依赖 |
| tokenizers | `0.13.3` | 与 transformers 4.31 配套 |
| bitsandbytes | `0.41.0` | mPLUG-Owl2 固定依赖；仅 cu117 二进制 |
| numpy | `1.26.4` | sklearn 1.2.2 二进制兼容 |
| huggingface-hub | `0.25.2` | 兼容 transformers 4.31 / datasets 2.16 |
| timm | `0.6.13` | mPLUG-Owl2 视觉编码器依赖 |
| sentencepiece | `0.1.99` | LlamaTokenizer 依赖 |
| datasets | `2.16.1` | lmms-eval 0.2.3 配套 |
| pyarrow-hotfix | 已安装 | datasets 2.16 需要 |
| dataproperty / tabledata | 已安装 | pytablewriter 打印结果表格需要 |
| mplug_owl2 | 1.0.0（editable：`/root/autodl-fs/mPLUG-Owl/mPLUG-Owl2`） | 模型代码 |
| llava | editable：`/root/autodl-fs/LLaVA-NeXT-mplug` | 评测 LLaVA-v1.5 |
| lmms_eval | 0.2.3（editable：`/root/autodl-fs/lmms-eval-mplug`） | 评测框架 + mplug_owl2 适配器 |

**CUDA 栈要求**：`lmms-mplug` 只保留 `nvidia-*-cu11` 一套（cu117 对应包）；不可与 cu13 / `cuda-toolkit` / `torch 2.14` 混装。

---

## 3. 前置依赖、代理与 HuggingFace 配置

### 3.1 Conda

```bash
CONDA_BASE="$(conda info --base 2>/dev/null || echo /root/miniconda3)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
```

- 创建环境必须用 **anaconda** 渠道：`conda create -c anaconda python=3.10 ...`。
- 不要用 `conda-forge` 安装 `openjdk=8`：可能把 CPython 替换成 GraalPy，导致 PyTorch C 扩展无法加载（`ImportError: Failed to load PyTorch C extensions`）。
- 如确需 Java：`conda install -y --prefix <env> -c anaconda openjdk=8`。

### 3.2 代理（AutoDL 容器无 systemd）

本机 Clash/Mihomo 混合端口为 `127.0.0.1:7890`。AutoDL 容器无 systemd，不能用 `systemctl`，需要用 `nohup` / `setsid` 后台运行。若已有 `/root/autodl-fs/setup_proxy.sh` 或 `/root/autodl-tmp/setup_proxy.sh`，运行它即可完成：

- 下载/解压 Mihomo 内核到 `/root/autodl-tmp/app/clash/`
- 下载 GeoIP 数据库（可从 jsdelivr 下载，避免“代理还没起来却要从 GitHub 下 GeoIP”的鸡生蛋问题）
- 拉取订阅生成 `config.yaml`、`clash -t` 校验后启动
- 向 `~/.bashrc` 写入 `proxy_on` / `proxy_off` / `myip` / `clash_start` / `clash_stop` / `clash_log` 函数（端口 7890）

手动启动方式：

```bash
cd /root/autodl-tmp/app/clash/clash
nohup ./clash -d . > clash.log 2>&1 &
# 当前终端生效
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export all_proxy=socks5://127.0.0.1:7890
export no_proxy="localhost,127.0.0.1,localaddress,.localdomain.com,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
```

注意：
- `proxy_on` 只对当前终端生效；用 `screen` 时需在会话启动前设置或会话内重新执行。
- 订阅过期/端口冲突：检查 `/root/autodl-tmp/app/clash/clash/clash.log`；端口可在 `config.yaml` 的 `mixed-port` 修改，并通过环境变量 `CLASH_HTTP_PORT` 同步脚本。
- `config.yaml` 含订阅/节点敏感信息，不要公开分享。

### 3.3 HuggingFace 缓存、Token 与镜像

```bash
export HF_HOME=/root/autodl-fs/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_TOKEN="$(cat /root/autodl-fs/huggingface/token 2>/dev/null || true)"
# 有代理时推荐官方端点；直连时可用 hf-mirror
export HF_ENDPOINT=https://huggingface.co      # 或 https://hf-mirror.com
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
```

注意：
- `hf-mirror` 偶尔会对 API 返回 `429 Too Many Requests`；有 Clash 时建议 `HF_ENDPOINT=https://huggingface.co` + 代理，并携带 token。
- 某些脚本型数据集（如 `lmms-lab/MME`）即使在缓存齐全时，强制 `HF_HUB_OFFLINE=1 / HF_DATASETS_OFFLINE=1` 也会因无法解析 dataset module 报 `Offline mode is enabled` / `ConnectionError`。评测默认应保持在线，缓存命中时不会重复下载。
- `mme`、`mmmu`、`ocrbench`、`textvqa`、`ok_vqa`、`gqa`、`vizwiz` 已有 arrow 缓存；`seedbench` 缓存（约 26GB）已删除（评测集改用 `mmstar`）。

---

## 4. 一键安装脚本

```bash
# 常规：安装/修复两个环境（如果 qwen2vl-merge 正在被进程使用会中止保护）
bash /root/autodl-fs/HYM/setup_envs.sh

# 仅安装/修复 lmms-mplug（不碰正在运行实验的 qwen2vl-merge）
bash /root/autodl-fs/HYM/setup_envs.sh --skip-qwen2vl

# 只检查环境状态，不做修改
bash /root/autodl-fs/HYM/setup_envs.sh --validate-only

# 预览将要执行的操作（不修改环境）
bash /root/autodl-fs/HYM/setup_envs.sh --dry-run
```

支持参数：
- `--skip-qwen2vl` / `--skip-mplug`：跳过对应环境。
- `--proxy`：pip/git/HF 下载走 `127.0.0.1:7890`。
- `--with-proxy`：先执行 `/root/autodl-fs/setup_proxy.sh` 配置 Clash，再走代理安装。
- `--preload-datasets` / `--must-preload-datasets`：额外预下载 8 个 lmms-eval 数据集（约 93GB，可选；后者失败返回非 0）。
- `--validate-only` / `--dry-run` / `--force-qwen`。
- 脚本会检测 `qwen2vl-merge` 是否正在被进程使用；若在用且未指定 `--skip-qwen2vl`，默认中止以避免打断实验。

脚本自动完成：
1. 重定向 pip 缓存/临时目录到 `/root/autodl-fs`；
2. 创建两个 conda 环境（已存在则增量更新）；
3. 固定版本依赖安装 + 约束文件防升级；
4. 克隆/复用源码，安装 `mPLUG-Owl2`、`LLaVA-NeXT`、`lmms-eval`、`VLMEvalKit`；
5. 自动应用全部源码/环境补丁（幂等）；
6. 验证版本、关键导入、GPU 基本操作；
7. 可选预下载数据集。

---

## 5. 手动安装步骤

> 若使用一键脚本，可跳过本节；这里给出等价手动流程，便于自定义或排错。

### 5.1 安装 `qwen2vl-merge`

```bash
export TMPDIR=/root/autodl-fs/tmp/pip_tmp
export PIP_CACHE_DIR=/root/autodl-fs/tmp/pip_cache
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"

conda create -y --prefix /root/autodl-fs/envs/qwen2vl-merge python=3.10 -c anaconda
ENV=/root/autodl-fs/envs/qwen2vl-merge
PIP=$ENV/bin/pip
PY=$ENV/bin/python
cd /root/autodl-fs

# 1) PyTorch（必须用 cu121 源）
$PIP install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2) 基础依赖（版本固定）
$PIP install "transformers==4.45.0" "accelerate==0.34.0" safetensors einops \
    sentencepiece pillow qwen-vl-utils matplotlib shortuuid ftfy "httpx==0.24.0" \
    "numpy==1.26.4" "huggingface-hub==0.25.2"

# 3) flash_attn（编译可能耗时较长）
$PIP install --no-build-isolation "flash-attn==2.7.4.post1"

# 4) LLaVA-NeXT（--no-deps 防止覆盖 torch/transformers）
git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git LLaVA-NeXT
git -C LLaVA-NeXT checkout bce12e4
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/LLaVA-NeXT
$PIP install shortuuid einops ftfy "httpx==0.24.0"

# 5) lmms-eval（支持 Qwen2-VL 的 commit）
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git lmms-eval
git -C lmms-eval checkout f0b6a8ea
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/lmms-eval

# lmms-eval 运行依赖
$PIP install \
    loguru numexpr pybind11 pytablewriter dataproperty tabledata sacrebleu scikit-learn \
    sqlitedict timm nltk pycocoevalcap pycocotools tqdm-multiprocess \
    transformers-stream-generator zstandard latex2sympy2 openpyxl \
    tenacity tiktoken pydantic packaging python-dotenv portalocker \
    "evaluate>=0.4.0" "datasets==2.16.1" pyarrow-hotfix \
    imageio validators xlsxwriter sty timeout-decorator \
    peft omegaconf rich tabulate pandas decord proglog imageio-ffmpeg decorator \
    "moviepy==1.0.3" "opencv-python-headless==4.10.0.84" \
    "sentence-transformers==2.7.0"

# 6) VLMEvalKit
git clone https://github.com/open-compass/VLMEvalKit.git VLMEvalKit-full
git -C VLMEvalKit-full checkout c83968e
sed -i '1i import os' /root/autodl-fs/VLMEvalKit-full/vlmeval/config.py
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/VLMEvalKit-full
$PIP install pandas openpyxl tabulate regex tqdm sty timeout-decorator \
    validators xlsxwriter peft omegaconf rich matplotlib decord
```

还需要应用以下 3 个补丁（一键脚本会自动应用）：

1. **lmms-eval 流式化**：`lmms_eval/api/task.py::build_all_requests` 去掉 `list(self.doc_iterator(...))`（详见 §6.2）。
2. **transformers smart_resize clamp**：`transformers/models/qwen2_vl/image_processing_qwen2_vl.py`（详见 §6.3）。
3. **mplug_owl2 适配器**：向 `lmms-eval` 添加 `lmms_eval/models/mplug_owl2.py` 及注册项（详见 §6.1；当前共享 `lmms-eval` 与 `lmms-eval-mplug` 都已添加，纯新增不影响 qwen 评测）。

### 5.2 安装 `lmms-mplug`

```bash
ENV=/root/autodl-fs/envs/lmms-mplug
PIP=$ENV/bin/pip
PY=$ENV/bin/python
cd /root/autodl-fs

# 1) 创建环境（anaconda 渠道；可选 openjdk=8）
conda create -y --prefix "$ENV" -c anaconda python=3.10 openjdk=8

# 2) 低版本 torch/CUDA 栈（必须是 cu117 的 torch 2.0.1）
$PIP install "torch==2.0.1" "torchvision==0.15.2"

# 3) 固定 transformers 4.31 栈
$PIP install \
    "transformers==4.31.0" "accelerate==0.21.0" "tokenizers==0.13.3" \
    "bitsandbytes==0.41.0" "numpy==1.26.4" "huggingface-hub==0.25.2" \
    "timm==0.6.13" "sentencepiece==0.1.99" pillow einops shortuuid ftfy "httpx==0.24.0"

# 3) 准备共享源码（若已有 qwen2vl-merge 环境/仓库可跳过 clone）
[ -d /root/autodl-fs/LLaVA-NeXT/.git ] || (git clone https://github.com/LLaVA-VL/LLaVA-NeXT.git /root/autodl-fs/LLaVA-NeXT && git -C /root/autodl-fs/LLaVA-NeXT checkout bce12e4)
[ -d /root/autodl-fs/lmms-eval/.git ] || (git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git /root/autodl-fs/lmms-eval && git -C /root/autodl-fs/lmms-eval checkout f0b6a8ea)

# 4) mPLUG-Owl2（--no-deps 保护 torch==2.0.1）
git clone --depth 1 https://github.com/X-PLUG/mPLUG-Owl.git mPLUG-Owl
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/mPLUG-Owl/mPLUG-Owl2

# 5) 隔离副本 + 补丁
cp -a /root/autodl-fs/LLaVA-NeXT /root/autodl-fs/LLaVA-NeXT-mplug
cp -a /root/autodl-fs/lmms-eval /root/autodl-fs/lmms-eval-mplug
# 修改 LLaVA-NeXT-mplug/llava/model/builder.py（§6.4）
# 修改 lmms-eval-mplug（流式化 + mplug_owl2 适配器，§6.1/§6.2）
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/LLaVA-NeXT-mplug
$PIP install --no-deps --no-build-isolation -e /root/autodl-fs/lmms-eval-mplug

# 6) 运行依赖
$PIP install "datasets==2.16.1" "evaluate>=0.4.0" pytablewriter dataproperty tabledata \
    sacrebleu nltk pycocoevalcap pycocotools editdistance Levenshtein \
    sqlitedict imageio "moviepy==1.0.3" validators xlsxwriter sty \
    timeout-decorator transformers-stream-generator latex2sympy2 openpyxl \
    tenacity tiktoken pydantic python-dotenv portalocker decord proglog \
    imageio-ffmpeg decorator pyarrow-hotfix loguru numexpr pybind11 \
    tqdm-multiprocess zstandard "scikit-learn==1.2.2" \
    "opencv-python-headless==4.10.0.84" munch jsonschema
```

> 如果 `lmms-mplug` 曾被 `pip install lmms-eval` 误升级到 torch 2.14/cu13，按 §8 坑 3 清理后再执行以上步骤。
> 若不需要 `qwen2vl-merge` 的 VLMEvalKit，上面 `lmms-mplug` 不需要安装 VLMEvalKit。

---

## 6. 关键代码/环境适配详情

> **完整第三方/已安装源码变更（含逐文件 diff 与具体代码、行号、审计结果）见 [SOURCE_PATCHES.md](SOURCE_PATCHES.md)**；下列各节为摘要，重建环境时以 SOURCE_PATCHES.md 为准。

### 6.1 为 lmms-eval 新增 `mplug_owl2` 模型适配器

原版 lmms-eval（`f0b6a8ea`）只有 `mplug_owl_video`，没有 `mplug_owl2`，无法直接评测 `mplug-owl2-llama2-7b`。修改内容：

1. 新增 `lmms_eval/models/mplug_owl2.py`，`@register_model("mplug_owl2")`，类名 `MplugOwl2`；
2. 在 `lmms_eval/models/__init__.py` 的 `AVAILABLE_MODELS` 中增加：
   ```python
   "mplug_owl2": "MplugOwl2",
   ```

适配器行为要点：
- 使用 `mplug_owl2.model.builder.load_pretrained_model(...)` 加载模型、tokenizer、CLIPImageProcessor；
- 图片用 `mplug_owl2.mm_utils.process_images` 预处理（内部 resize 到正方形，满足 mPLUG-Owl2 推荐输入）；
- 对话模板固定 `conv_templates["mplug_owl2"]`，角色为 `USER / ASSISTANT`，图片占位符为 `DEFAULT_IMAGE_TOKEN = "<|image|>"`；
- prompt 中图片 token 放在文本前：`<|image|>问题...`（与官方 `evaluate_vqa.py` 一致）；
- token 化使用 `tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, ...)`，其中 `IMAGE_TOKEN_INDEX = -200`；
- `model.generate(input_ids, images=image_tensor, do_sample=..., num_beams=..., max_new_tokens=..., use_cache=True)` 后按 `input_ids.shape[1]` 截掉 prompt 再 decode；
- 支持生成任务的 `max_new_tokens / temperature / top_p / num_beams / do_sample / until` 参数；`loglikelihood` 未实现（8 个评测任务都是 generate_until）。

### 6.2 lmms-eval `build_all_requests` 流式化补丁（防 OOM）

文件：`lmms_eval/api/task.py`。原实现：

```python
doc_id_docs = list(self.doc_iterator(rank=rank, limit=limit, world_size=world_size))
num_docs = len(doc_id_docs)
```

问题：`list()` 会把整个 split 读入内存并解码 image 列为 PIL 对象；SEED-Bench 有 17,990 行 / 44,289 张图或帧，峰值约 90~110GB，超过容器 cgroup 内存上限后被 `Killed`。替换为惰性流式迭代：

```python
doc_id_docs = self.doc_iterator(rank=rank, limit=limit, world_size=world_size)

num_docs = None
try:
    n_total = len(self.eval_docs)
except TypeError:
    n_total = None
if n_total is not None and (limit is None or int(limit) >= 0):
    stop = n_total if limit is None else min(int(limit), n_total)
    num_docs = max(0, -(-(stop - rank) // world_size)) if stop > rank else 0
```

效果：匿名内存峰值从约 90~100GB 降到 ~0.75GB（其余 `VmRSS` 为 mmap 的 arrow 文件 page cache，可回收）。

### 6.3 transformers 4.45 `smart_resize` 小图 clamp 补丁（VizWiz 极小图）

文件：`/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py`。

原始逻辑要求图片高/宽都 ≥ 28（Qwen2-VL 一个 patch 为 28×28），VizWiz 有极小图（如 30×23）时报：
`ValueError: height:30 or width:23 must be larger than factor:28`。

修改后（把抛异常改为 clamp）：

```python
if height < factor or width < factor:
    logger.warning(f"height:{height} or width:{width} is smaller than factor:{factor}, clamping to factor")
    height = max(height, factor)
    width = max(width, factor)
if max(height, width) / min(height, width) > 200:
    logger.warning(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}, clamping")
    if height > width:
        height = int(width * 200)
    else:
        width = int(height * 200)
```

效果：超小图变成至少 `factor` 像素（如 30×23 → 84×56），正常图片结果不变。该补丁直接改 site-packages，**重建环境后必须重新应用**（一键脚本已自动固化）。

### 6.4 LLaVA-NeXT 兼容 transformers 4.31（`lmms-mplug`）

文件：`/root/autodl-fs/LLaVA-NeXT-mplug/llava/model/builder.py`。

LLaVA-NeXT 调用 `from_pretrained(..., attn_implementation=...)`，但 transformers 4.31 的 `from_pretrained` 不接受此关键字，报：
`TypeError: LlavaLlamaForCausalLM.__init__() got an unexpected keyword argument 'attn_implementation'`。

加版本保护：

```python
from llava.utils import rank0_print

import transformers
from packaging import version

_SUPPORTS_ATTN_IMPLEMENTATION = version.parse(transformers.__version__) >= version.parse("4.36.0")

def _attn_kwargs(attn_implementation):
    if _SUPPORTS_ATTN_IMPLEMENTATION and attn_implementation is not None:
        return {"attn_implementation": attn_implementation}
    return {}
```

然后把 builder 内所有 `.from_pretrained(..., attn_implementation=attn_implementation, ...)` 改为 `**_attn_kwargs(attn_implementation)`。transformers 4.45 下仍传 `attn_implementation`，行为不变；transformers 4.31 下自动忽略。

说明：加载 `llava-v1.5-7b` 时终端会出现
`Failed to import llava_qwen / llava_mistral / llava_mixtral ...`，这是 transformers 4.31 缺少 Qwen2/Mistral 配置类的正常提示，不影响 `llava_llama` 架构加载。

### 6.5 VLMEvalKit 三个适配

1. `vlmeval/config.py` 第 1 行补 `import os`（原文件使用 `os.environ.get()` 但未导入，导入即 `NameError`）。
2. `vlmeval/config.py` 第 257–258 行注册本地合并模型（可选，用于 VLMEvalKit 流程）：
   ```python
   # AdaMMS merged model: local path registered for evaluation
   'AdaMMS-Qwen2VL-Merged': partial(
       Qwen2VLChat,
       model_path=os.environ.get('MERGED_MODEL_PATH', '/root/autodl-tmp/merged-llava-qwen2qwenvl-alpha0.5'),
       min_pixels=1280*28*28,
       max_pixels=16384*28*28,
   ),
   ```
3. `vlmeval/dataset/image_base.py` 第 87–88 行：本地 TSV 的 md5 与上游不一致时告警并复用本地文件而不重新下载：
   ```python
   elif osp.exists(data_path):
       warnings.warn(f'The dataset tsv {file_name} md5 mismatch, but file exists. Using local file (skip download).')
   ```
4. `vlmeval/vlm/qwen2_vl/model.py` 第 59、64 行：`attn_implementation='flash_attention_2'` → `'sdpa'`（避免部分环境 fa2 加载失败）。
   完整 diff 见 [SOURCE_PATCHES.md](SOURCE_PATCHES.md) §4。

### 6.6 合并脚本侧的适配（HYM / AdaMMS-b）

- `CKPT_PATH` 中的服务器硬编码路径已改为环境变量读取：
  - `QWEN2_VL_PATH` → `/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct`
  - `LLAVA_OV_PATH` → `/root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si`
  - `QWEN2_7B_PATH` → `/root/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct`
- `llava-qwen2qwenvl.py` 中 `qwen2-7B` 为 safetensors 分片，已改用 `load_safetensors_weights`；原写法 `llava-onevision-qwen_file_list` 是无效语法。
- `llava-qwen2qwenvl_ties_merging.py` 不再强制覆盖 `--output`；`create_soft_link` 不再删除已写出的合并 shard（之前会把它软链回源模型 Qwen2-VL，导致“评的是原始 Qwen2-VL”）。
- 合并已改为流式 I/O（safetensors mmap 逐 key 读取、按 shard 写出）：baseline 合并峰值匿名内存从 >120GB（OOM `Killed`）降到 ~19GB；`ties` 等策略按多趟扫描、不改变算法语义。
- `ties_merging.py` 依赖 `matplotlib`，不装会被 `try/except` 吞掉并打印误导性的 `ties_merging.py not found`。
- 数据集预下载参数要与 lmms-eval yaml 完全对齐：
  - `lmms-lab/OK-VQA` 用 `val2014`（不是 `validation`）
  - `lmms-lab/GQA` 需两个 config：`testdev_balanced_instructions` 和 `testdev_balanced_images`，split=`testdev`
  - `seedbench` 太大（26GB/约 14 小时推理），评测流水线已替换为 `mmstar`（`Lin-Chen/MMStar`，default，val，token=True）

---

## 7. 模型与数据集准备

### 7.1 模型本地目录

```text
/root/autodl-fs/AdaMMS_downloaded_models/
├── Qwen2-VL-7B-Instruct/            # 目标架构（主评测对象；safetensors，5 个 shard）
├── llava-onevision-qwen2-7b-si/     # 源模型（safetensors，4 个 shard，SigLIP vision tower）
├── Qwen2-7B-Instruct/               # base（baseline 任务向量需要，safetensors，4 个 shard）
├── mplug-owl2-llama2-7b/            # mPLUG-Owl2（.bin 分片，33 个 shard，CLIP vision tower）
└── llava-v1.5-7b/                   # LLaVA-1.5（.bin 分片 + mm_projector.bin，CLIP vision tower）
```

下载命令示例（token 请从自己的 `/root/autodl-fs/huggingface/token` 读取，不要公开泄露）：

```bash
export HF_HOME=/root/autodl-fs/huggingface
export HF_ENDPOINT=https://huggingface.co
export HF_TOKEN="$(cat ${HF_HOME}/token)"
# 需要代理时先 proxy_on 或设置 https_proxy=http://127.0.0.1:7890

# 主复现模型
huggingface-cli download Qwen/Qwen2-VL-7B-Instruct \
  --local-dir /root/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct
huggingface-cli download lmms-lab/llava-onevision-qwen2-7b-si \
  --local-dir /root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si
huggingface-cli download Qwen/Qwen2-7B-Instruct \
  --local-dir /root/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct
# 其他模型对
huggingface-cli download MAGAer13/mplug-owl2-llama2-7b \
  --local-dir /root/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b
huggingface-cli download liuhaotian/llava-v1.5-7b \
  --local-dir /root/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b
```

**模型完整性检查**：确认所有 shard 非 0 字节、`*.index.json` 可解析。曾出现过软链/清理脚本把模型文件截断为 0 字节的事故；如遇 `JSONDecodeError` 或 `FileNotFoundError`，重新下载对应模型目录。

### 7.2 评测数据集（lmms-eval）

| 任务名 | HF 数据集 | config | split | YAML 需要 token |
|---|---|---|---|---|
| `mmmu_val` | `lmms-lab/MMMU` | default | `validation` | 否 |
| `mme` | `lmms-lab/MME` | default | 全部 | 是 |
| `mmstar` | `Lin-Chen/MMStar` | default | `val` | 是 |
| `ocrbench` | `echo840/OCRBench` | default | `test` | 是 |
| `textvqa_val` | `lmms-lab/textvqa` | default | `validation` | 否 |
| `ok_vqa_val2014` | `lmms-lab/OK-VQA` | default | `val2014` | 否 |
| `gqa` | `lmms-lab/GQA` | `testdev_balanced_instructions` | `testdev` | 是 |
| `gqa` (images) | `lmms-lab/GQA` | `testdev_balanced_images` | `testdev` | 是 |
| `vizwiz_vqa_val` | `lmms-lab/VizWiz-VQA` | default | `val` | 否 |

预下载命令（使用 qwen 环境，避免拉全量 GQA 22 个 config）：

```bash
bash /root/autodl-fs/HYM/setup_envs.sh --preload-datasets --skip-mplug
# 或单独运行现成脚本（若存在）：
# bash /root/autodl-fs/HYM/run/qwen2vl/preload_datasets.sh --proxy
```

或一键脚本已内置的 `--preload-datasets` / `--must-preload-datasets`。

> 磁盘清理：`/root/autodl-fs` 容量有限时，可删除：
> - `huggingface/datasets/lmms-lab___seed-bench`（约 26GB，已不再使用）
> - `huggingface/datasets/downloads`（原始 parquet 副本，约 44GB；arrow 缓存已生成后可删）
> 不要删除 `huggingface/hub/models--google--siglip-so400m-patch14-384`（LLaVA-OneVision 视觉编码器，约 3.3GB）
> 和 `models--openai--clip-vit-large-patch14-336`（LLaVA-1.5 视觉编码器，约 1.6GB）。

### 7.3 评测/推理框架说明

- 当前融合实验统一用 **lmms-eval**；8 个数据集任务名：`mmmu_val,mme,mmstar,ocrbench,textvqa_val,ok_vqa_val2014,gqa,vizwiz_vqa_val`（`seedbench` 已替换为 `mmstar`）。
- `lmms-mplug` 评测 mPLUG-Owl2 / LLaVA-1.5：
  - `--model mplug_owl2 --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b`
  - `--model llava --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b,conv_template=llava_v1`
    （LLaVA-1.5 必须用 `llava_v1`，lmms-eval 默认 `vicuna_v1` 的 system prompt 不同）
- `qwen2vl-merge` 评测 LLaVA-OneVision-Qwen2：
  - `--model llava_onevision --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si,conv_template=qwen_1_5`
  - 该适配器要求 `batch_size=1`。
- Qwen2-VL 合并模型：
  - `--model qwen2_vl --model_args pretrained=<合并产物>/...,use_flash_attention_2=True --batch_size 1`
- VLMEvalKit 备用（若使用）：
  - 模型名 `AdaMMS-Qwen2VL-Merged`，通过 `MERGED_MODEL_PATH` 指定合并产物路径。

---

## 8. 踩坑记录与解决方案汇总

### 坑 1：根分区被 pip 缓存/临时文件撑满
- **现象**：`pip install torch==2.5.1` 报 `[Errno 28] No space left on device`；或 conda 创建失败。
- **原因**：根 overlay 仅约 30GB，而 pip 默认缓存在 `~/.cache/pip`、临时解压在 `/tmp`，CUDA 依赖展开约 8GB。
- **解决**：所有安装前先 `export TMPDIR=/root/autodl-fs/tmp/pip_tmp PIP_CACHE_DIR=/root/autodl-fs/tmp/pip_cache`；清理：`conda clean -y --all`、`rm -rf /root/.cache/pip`。

### 坑 2：`pip install ... | tail -10` 看起来卡死
- **现象**：命令 10 分钟无输出，以为挂起。
- **原因**：`tail` 要等管道结束才输出，pip 进度条被缓冲。
- **解决**：不要用 `| tail` 包裹长安装命令；可加 `--progress-bar off`，或重定向日志后 `tail -f`。

### 坑 3：在 `lmms-mplug` 中装 lmms-eval 导致 torch 被升到 2.14.1+cu130（最严重）
- **现象**：`torch.__version__ == 2.14.1+cu130`，但 `pip list` 仍显示 `torch 2.0.1`（旧 `torch-2.0.1.dist-info` 残留）；同时存在 cu11 与 cu13 两套 nvidia 库；`torchvision 0.15.2+cu117` 的 C++ ops 全部报 "Couldn't load custom C++ ops"；`VCS` 报错等。
- **原因**：`lmms-eval` 要求 `torch>=2.1.0`，`pip install -e .` 未加 `--no-deps` 时自动升级 torch 及相关 CUDA 13 包；mPLUG-Owl2 则固定 `torch==2.0.1`。
- **解决**：不要只降级 torch，要整体卸载 cu13/torch2.14 后重装低版本 cu117 栈：
  ```bash
  ENV=/root/autodl-fs/envs/lmms-mplug
  $ENV/bin/pip uninstall -y torch torchvision triton cuda-toolkit cuda-bindings cuda-pathfinder \
    nvidia-cublas nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime nvidia-cudnn-cu13 \
    nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse \
    nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvjitlink nvidia-nvshmem-cu13 nvidia-nvtx
  $ENV/bin/pip install --no-cache-dir "torch==2.0.1" "torchvision==0.15.2"
  ```
  之后再用 `pip install --no-deps -e` 安装源码包，并用约束文件固定版本。一键脚本的 `repair_mplug_torch_if_needed` 会自动检测/清理此问题。

### 坑 4：bitsandbytes 0.41 在高版本 torch/CUDA 下 `CUDA Setup failed`
- **现象**：`import accelerate` / 加载 Llama 模型报 `CUDA Setup failed ... bitsandbytes`。
- **原因**：bitsandbytes 0.41 只带 cu117 二进制；torch 被升级到 cu130 后 accelerate 导入 bitsandbytes 失败。
- **解决**：将 `lmms-mplug` 恢复到 torch 2.0.1+cu117（坑 3）；若确认不用 8bit/4bit，也可临时卸载 bitsandbytes。本环境最终保留 `bitsandbytes==0.41.0` 且导入正常。

### 坑 5：numpy 2.x 导致 sklearn/opencv ABI 错误
- **现象**：`ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88 from PyObject`。
- **原因**：`sklearn==1.2.2`、旧 torch/opencv 编译于 numpy 1.x，而 `opencv-python-headless 5.x` 强制升级 numpy>=2。
- **解决**：固定 `numpy==1.26.4`、`opencv-python-headless==4.10.0.84`。

### 坑 6：huggingface_hub 2.x 与 transformers 不兼容
- **现象**：`huggingface-hub>=0.23.2,<1.0 is required, but found huggingface-hub==2.8.0`。
- **原因**：`datasets>=5.0` / `evaluate>=0.4.6` 会拉入 huggingface_hub>=2.0。
- **解决**：固定 `huggingface_hub==0.25.2`、`datasets==2.16.1`。

### 坑 7：transformers 5.x 要求 torch>=2.6
- **现象**：`Disabling PyTorch because PyTorch >= 2.6 is required but found 2.5.1`，`AutoModelForVision2Seq` 等导入失败。
- **解决**：`qwen2vl-merge` 固定 `transformers==4.45.0`；`lmms-mplug` 固定 `transformers==4.31.0`。

### 坑 8：moviepy 2.x 移除 `moviepy.editor`
- **现象**：VLMEvalKit 导入报 `ModuleNotFoundError: No module named 'moviepy.editor'`。
- **解决**：固定 `moviepy==1.0.3`。

### 坑 9：sentence-transformers 6.x 要求 transformers>=5.0
- **现象**：安装后 transformers 被顶到 5.x，进而要求 torch>=2.6。
- **解决**：固定 `sentence-transformers==2.7.0`。

### 坑 10：VLMEvalKit `config.py` 缺 `import os`
- **现象**：`NameError: name 'os' is not defined`（`c83968e` 版本）。
- **解决**：文件第一行加 `import os` 或 `sed -i '1i import os' vlmeval/config.py`。

### 坑 11：LLaVA-NeXT 的 pyproject 固定 torch==2.1.2
- **现象**：直接 `pip install -e .` 会把 torch/ transformers 降/升级覆盖。
- **解决**：始终 `pip install --no-deps --no-build-isolation -e .` 安装源码包，再手动装 `shortuuid httpx==0.24.0 einops ftfy` 等轻量依赖。

### 坑 12：transformers 4.45 没有 `LlavaQwenForCausalLM`
- **现象**：`from transformers import LlavaQwenForCausalLM` 报 ImportError。
- **解决**：LLaVA-OneVision-Qwen2 的 `LlavaQwenForCausalLM` 由 LLaVA-NeXT 包提供，必须安装 `/root/autodl-fs/LLaVA-NeXT`（editable）。

### 坑 13：ties_merging 导入失败被静默吞掉
- **现象**：运行合并脚本打印 `ties_merging.py not found, couldn't perform ties-merging.`，但文件其实存在。
- **原因**：`ties_merging.py` 顶层 `import matplotlib.pyplot as plt`，缺 matplotlib 时 `import` 被 `try/except` 捕获。
- **解决**：`pip install matplotlib`。

### 坑 14：lmms-mplug 的 mplug-owl2 无 lmms-eval 模型
- **现象**：`--model mplug_owl2` 报模型不存在；`mplug_owl2` 权重靠 `AutoConfig.register("mplug_owl2", ...)` 加载。
- **解决**：新增 `mplug_owl2` 适配器并注册（§6.1）；`lmms-mplug` 使用含适配器的 `lmms-eval-mplug` 副本，同时共享 `lmms-eval` 也补了纯新增适配器（兼容从任意 cwd 运行）。

### 坑 15：LLaVA-v1.5 在 transformers 4.31 下 `attn_implementation` 报错
- **现象**：`TypeError: LlavaLlamaForCausalLM.__init__() got an unexpected keyword argument 'attn_implementation'`。
- **解决**：给 `LLaVA-NeXT-mplug/llava/model/builder.py` 加版本判断分支（§6.4）；LLaVA-1.5 的 `conv_template` 必须用 `llava_v1`。

### 坑 16：缺 `pyarrow-hotfix` / `dataproperty` / `tabledata`
- **现象**：`datasets` 导入报 `No module named 'pyarrow_hotfix'`；评测完成后打印结果时报 `No module named 'dataproperty'`。
- **解决**：安装 `pyarrow-hotfix dataproperty tabledata`（结果 json/samples 已正常落盘，但终端表格打印会失败）。

### 坑 17：transformers 4.45 `smart_resize` 极小图 ValueError
- **现象**：VizWiz 样本报 `height:30 or width:23 must be larger than factor:28`。
- **解决**：按 §6.3 将 `height/width < factor` 和大于 200 的宽高比改为 clamp；**直接改 site-packages，重建环境后必须重打补丁**。

### 坑 18：lmms-eval 的 build_all_requests OOM / 长时间卡在 Building contexts
- **现象**：SEED-Bench 构建上下文 1.5~2 小时无进度，随后被 `Killed`。
- **原因**：`list(self.doc_iterator(...))` 物化全部图片；容器 cgroup 内存上限约 92GiB。
- **解决**：应用 §6.2 流式化补丁；同时将评测流水线的 `seedbench` 替换为 `mmstar`（体积与耗时小得多）。

### 坑 19：baseline 合并 OOM（>120GB）与软链覆盖 bug
- **现象 1**：task arithmetic/ties 合并时被 `Killed`。
- **原因 1**：原实现同时加载 3 个 7B 模型（约 46GB）、两份 task vector（约 30GB），再加 `deepcopy`、`parameters_to_vector`、`torch.vstack` 等，峰值超过 120GB。
- **解决 1**：使用流式合并（safetensors mmap 逐 key 读取、按 shard 写出，ties 多趟扫描），峰值匿名内存约 19GB。
- **现象 2**：合并产物评测结果与原始模型相同或很接近。
- **原因 2**：工作树中 `create_soft_link` 会删除已写出的合并 shard 再链回源模型 Qwen2-VL。
- **解决 2**：`create_soft_link` 跳过已存在文件、不覆盖已写出的权重；写 shard 前先移除旧软链。
- **注意**：历史旧结果（软链 bug 期间）不可用于对比；合并产物路径 `/root/autodl-tmp/` 中如存在旧软链需清理后重跑。

### 坑 20：清理软链/Trash 导致模型文件被截断为 0 字节
- **现象**：`Qwen2-VL-7B-Instruct` 所有 shard/index/config 变为 0 字节，加载报 `JSONDecodeError`。
- **原因**：清理工具对带软链的 trash 做 `open(path, "r+b").truncate(0)`，跟随软链截断了源模型文件。
- **解决**：清理带软链目录先 `ls -l` 确认不是 `->` 软链；不要对软链做写/截断；损坏后重新下载模型目录；合并脚本已防止再次产生指向源权重的软链。

### 坑 21：HF 数据集下载 429 / 离线模式报错
- **现象**：`429 Client Error: Too Many Requests`；或离线变量下 `Offline mode is enabled` / `ConnectionError`。
- **解决**：配置代理并改用 `HF_ENDPOINT=https://huggingface.co`，确保 `HF_TOKEN` 从 `/root/autodl-fs/huggingface/token` 读取；不要设置 `HF_HUB_OFFLINE` 等离线变量。若仍不稳定，先运行预下载并保留缓存。
- 注意数据集参数必须对齐 yaml（`OK-VQA val2014`、`GQA` 两个 config 都要，split=`testdev`）。

### 坑 22：CPU 调试报错（非环境故障）
- `RuntimeError: "slow_conv2d_cpu" not implemented for 'Half'` / `"addmm_impl_cpu_" not implemented for 'Half'`：`torch 2.0.1` 在 CPU 上不支持 fp16 卷积/Linear；GPU 评测正常。若强制 CPU 验证，需要把模型转成 float32。
- `ValueError: CLIPVisionModel does not support device_map='auto'`：transformers 4.31 下 CPU 强制 `device_map=auto` 才会出现；GPU 评测默认 `device_map=cuda:0` 不触发。

### 坑 23：Clash / Mihomo 在 AutoDL 容器中的问题
- 无 systemd，不能用 `systemctl`；用 `nohup ./clash -d . > clash.log 2>&1 &` 或 `clash_start`。
- 首次启动可能卡在下载 GeoIP（需要访问 GitHub 但代理尚未启动）；从 jsdelivr 镜像下载 `geoip.dat` / `geosite.dat` / 或 `country.mmdb` 到 `/root/autodl-tmp/app/clash/clash/`。
- 容器重启后 Clash 不会自动拉起，需 `clash_start` 或重跑代理配置脚本；新开终端要 `source ~/.bashrc` 才能用 `proxy_on`。

---

## 9. 验证与常用评测命令

### 9.1 一键验证

```bash
bash /root/autodl-fs/HYM/setup_envs.sh --validate-only
```

期望关键输出：
- qwen：`torch=2.5.1+cu121`、`transformers=4.45.0`、`numpy=1.26.4`、`lmms_eval.models.qwen2_vl OK`、`llava LLavaQwenForCausalLM OK`、`lmms-eval streaming patch OK`、`transformers smart_resize clamp patch OK`、`VALIDATION PASSED`
- mplug：`torch=2.0.1+cu117`、`torchvision=0.15.2+cu117`、`transformers=4.31.0`、`accelerate=0.21.0`、`mplug_owl2 OK`、`lmms_eval mplug_owl2 adapter OK`、`llava builder transformers 4.31 compat patch OK`、`VALIDATION PASSED`

### 9.2 单模型评测命令

```bash
# mPLUG-Owl2（lmms-mplug 环境）
/root/autodl-fs/envs/lmms-mplug/bin/python -m lmms_eval \
  --model mplug_owl2 \
  --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b \
  --tasks mme,mmmu_val,ocrbench,textvqa_val,ok_vqa_val2014,gqa,vizwiz_vqa_val,mmstar \
  --batch_size 1 \
  --output_path /root/autodl-fs/results/adamms/lmms_eval_logs/mplug_owl2 \
  --log_samples

# LLaVA-v1.5（lmms-mplug 环境；必须传 llava_v1）
/root/autodl-fs/envs/lmms-mplug/bin/python -m lmms_eval \
  --model llava \
  --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b,conv_template=llava_v1 \
  --tasks mme,mmmu_val,ocrbench,textvqa_val,ok_vqa_val2014,gqa,vizwiz_vqa_val,mmstar \
  --batch_size 1 \
  --output_path /root/autodl-fs/results/adamms/lmms_eval_logs/llava_v1.5 \
  --log_samples

# LLaVA-OneVision-Qwen2（qwen2vl-merge 环境；必须传 qwen_1_5）
/root/autodl-fs/envs/qwen2vl-merge/bin/python -m lmms_eval \
  --model llava_onevision \
  --model_args pretrained=/root/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si,conv_template=qwen_1_5 \
  --tasks mme,mmmu_val,ocrbench,textvqa_val,ok_vqa_val2014,gqa,vizwiz_vqa_val,mmstar \
  --batch_size 1 \
  --output_path /root/autodl-fs/results/adamms/lmms_eval_logs/llava_onevision \
  --log_samples

# Qwen2-VL / 合并模型（qwen2vl-merge 环境）
/root/autodl-fs/envs/qwen2vl-merge/bin/python -m lmms_eval \
  --model qwen2_vl \
  --model_args pretrained=<模型目录>,use_flash_attention_2=True \
  --tasks mme,mmmu_val,ocrbench,textvqa_val,ok_vqa_val2014,gqa,vizwiz_vqa_val,mmstar \
  --batch_size 1 --log_samples --output_path /root/autodl-fs/results/adamms/lmms_eval_logs/qwen2vl
```

> 目前评测流水线把 `seedbench` 替换为 `mmstar`；如果确实要跑 `seedbench`，需先重新下载其 26GB 数据集并确认内存/时间预算。

### 9.3 合并+评测流水线

```bash
# 全量运行（HYM 版流水线，按 HYM 内脚本路径执行）
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh

# 只跑某个方法
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --only ta_hyb
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --only adamms

# 代理 / 强制重评 / 保留权重 / 预检
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --proxy
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --force
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --keep-weights
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --dry-run
```

输出约定：
- 合并产物：`/root/autodl-tmp/<method>-llava2qwen-alpha0.3/`（约 16GB/个，评测后按脚本策略清理；`ta_hyb` 在 `/root/autodl-tmp/Qwen2-VL-7B-Instruct/ta_hyb_r128_a0p5_ia0p3/`）
- 评测结果：`/root/autodl-fs/results/adamms/lmms_eval_logs/<method>/<model-dir>/*_results.json`
- 运行日志：`/root/autodl-fs/results/adamms/logs/<时间戳>/`，`latest` 软链指向最近一次

常用盯进度命令：

```bash
tail -f /root/autodl-fs/results/adamms/logs/latest/run.log
ls -t /root/autodl-fs/results/adamms/logs/ | head
tail -f /root/autodl-fs/results/adamms/logs/latest/eval/<method>/<task>.attempt1.log
tail -f /root/autodl-fs/results/adamms/logs/latest/merge/<method>.log
screen -ls
```

---

## 10. 故障恢复与日常检查清单

1. **先看日志和版本**：
   ```bash
   bash /root/autodl-fs/HYM/setup_envs.sh --validate-only
   df -h / /root/autodl-fs /root/autodl-tmp
   nvidia-smi
   ```
2. **pip 已破坏 lmms-mplug torch 栈**：重新运行一键脚本（默认带清理修复），或按 §8 坑 3 手动卸载 cu13 栈后重装 `torch==2.0.1 torchvision==0.15.2`。
3. **重建环境**：删除目标环境目录后运行脚本：
   ```bash
   rm -rf /root/autodl-fs/envs/lmms-mplug
   bash /root/autodl-fs/HYM/setup_envs.sh --skip-qwen2vl
   ```
   （qwen2vl-merge 正在跑实验时不要删除/修改；可用 `--skip-qwen2vl` 只重建 mplug。）
4. **qwen 环境补丁丢失**（重装 transformers / lmms-eval 后）：
   - 重新运行一键脚本（若 qwen 正在跑实验，用 `--force-qwen` 仅在你确认可以中断时使用，或手工重新应用 §6.2 / §6.3 / §6.1）；
   - 验证 `--validate-only` 中两个 `patch OK` 是否输出。
5. **评测报 `Error during evaluation` 但进程退出码 0**：lmms-eval 内部捕获异常后仍返回 0，必须以是否产出结果 json 判断成功；流水线脚本已通过检查 `*_results.json` 判定并重试。
6. **空间不足**：清理 `huggingface/datasets/lmms-lab___seed-bench`（26GB）、`huggingface/datasets/downloads`（44GB 原始缓存）；确认没有残留合并权重在 `/root/autodl-tmp`；不要删两个 vision tower 缓存（siglip ~3.3GB、clip-vit-large ~1.6GB）。
7. **模型目录被损坏/0 字节**：核对 `ls -lh` 与 `*.index.json`；重新用 `huggingface-cli download ... --local-dir ... --resume-download` 下载；清理含软链目录时避免跟随软链写入。
