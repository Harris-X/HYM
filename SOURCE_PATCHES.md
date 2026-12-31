# 第三方/已安装源码变更清单（含具体代码）

> 审计时间：2026-12-30。范围：`/root/autodl-fs/` 下所有相关 git 仓库与两个 conda 环境的 `site-packages`。
> 本文记录**对 lmms-eval、transformers、LLaVA-NeXT、VLMEvalKit 等已安装/第三方源码的每一处改动及具体代码**；项目自有代码（`HYM/ta_hyb.py`、`HYM/baseline/`、`HYM/run/`）单独列在 §7，便于重建环境时逐一重放。

## 0. 审计总览

| 位置 | 类型 | 状态 | 作用环境（editable 指向） |
|---|---|---|---|
| `/root/autodl-fs/lmms-eval` (`f0b6a8ea`) | 第三方源码，editable | **已改**（2 个文件 + 1 个新增） | `qwen2vl-merge` → `lmms_eval` |
| `/root/autodl-fs/lmms-eval-mplug` (`f0b6a8ea`) | 隔离副本，editable | **已改**（与上面相同） | `lmms-mplug` → `lmms_eval` |
| `/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/transformers` (`4.45.0`) | pip 安装 | **已改 1 个文件**（`smart_resize`） | `qwen2vl-merge` |
| `/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/huggingface_hub` | pip 安装 | **版本覆盖**：实际代码 `0.25.2`，dist-info 残留 `0.36.2`（非手写代码改动） | `qwen2vl-merge` |
| `/root/autodl-fs/LLaVA-NeXT` (`bce12e4`) | 第三方源码，editable | **未改动**（`git status` 干净） | `qwen2vl-merge` → `llava` |
| `/root/autodl-fs/LLaVA-NeXT-mplug` (`bce12e4`) | 隔离副本，editable | **已改 1 个文件**（`llava/model/builder.py`） | `lmms-mplug` → `llava` |
| `/root/autodl-fs/VLMEvalKit-full` (`c83968e`) | 第三方源码，editable | **已改 3 个文件** | 两个环境 → `vlmeval` |
| `/root/autodl-fs/MLLMerging` (`dee33ad`) | 第三方源码 | **未改动**（`git status` 干净） | 仅作参考 |
| `/root/autodl-fs/adamms_baseline/AdaMMS-b` (`f630e47`) | 上游基线源码 | **已改 3 个合并脚本**（见 §6） | 旧副本，主流程仍引用；HYM 内为迁移副本 |

全量校验方法：对 `qwen2vl-merge` 环境全部 `*.dist-info/RECORD` 中带 sha256 的 `.py` 文件做哈希比对，共检查 **15348** 个文件，仅 93 个不匹配：1 个是 `transformers` 的 `smart_resize` 手写补丁；92 个是 `huggingface_hub` 整个包被 0.25.2 覆盖但 `0.36.2.dist-info` 未同步（见 §2.2）。除此之外没有其他 pip 源码被手工改动。

---

## 1. lmms-eval 源码改动

仓库 `/root/autodl-fs/lmms-eval`（及隔离副本 `/root/autodl-fs/lmms-eval-mplug`，改动完全一致），基线 `f0b6a8ea`。

### 1.1 `lmms_eval/api/task.py::Task.build_all_requests`（第 431–448 行）

**原始代码**（第 428–430 行）：

```python
doc_id_docs = list(self.doc_iterator(rank=rank, limit=limit, world_size=world_size))

num_docs = len(doc_id_docs)

for doc_id, doc in tqdm(
    doc_id_docs,
    total=num_docs,
):
```

**修改后**（`git diff` 原文）：

```diff
@@ -428,9 +428,21 @@ class Task(abc.ABC):
         if cache_requests and (not cached_instances or rewrite_requests_cache) and limit is not None:
             limit = None
 
-        doc_id_docs = list(self.doc_iterator(rank=rank, limit=limit, world_size=world_size))
-
-        num_docs = len(doc_id_docs)
+        # Stream docs one at a time instead of materialising the whole split with
+        # `list(self.doc_iterator(...))`. Iterating a HF Dataset decodes the image
+        # column into PIL objects, so materialising keeps every image/video frame of
+        # the split alive at once (SEED-Bench: 17,990 docs / 44,289 images -> ~100GB,
+        # which blows the container cgroup memory limit and gets OOM killed).
+        doc_id_docs = self.doc_iterator(rank=rank, limit=limit, world_size=world_size)
+
+        num_docs = None
+        try:
+            n_total = len(self.eval_docs)
+        except TypeError:
+            n_total = None
+        if n_total is not None and (limit is None or int(limit) >= 0):
+            stop = n_total if limit is None else min(int(limit), n_total)
+            num_docs = max(0, -(-(stop - rank) // world_size)) if stop > rank else 0
 
         for doc_id, doc in tqdm(
             doc_id_docs,
             total=num_docs,
         ):
```

- 原因：`list(self.doc_iterator(...))` 会把整份 split 的每一行解码成含 PIL 图像的 dict 并常驻内存；SEED-Bench 17,990 行 / 44,289 图，峰值约 90–110GB，顶穿 cgroup（96GB）被 OOM `Killed`。
- 效果：匿名内存峰值从 ~90–100GB 降到 ~0.75GB（剩余 `VmRSS` 为 mmap arrow 文件页，可回收）；全量 `build_all_requests` 实测 `instances=17990`，耗时 778s。
- 详细根因与验证见 `/root/autodl-fs/HYM/run/qwen2vl/LMMS_EVAL_STREAM_FIX.md`。

### 1.2 `lmms_eval/models/__init__.py`（第 36 行）+ 新增 `lmms_eval/models/mplug_owl2.py`

**`__init__.py` diff**：

```diff
@@ -33,6 +33,7 @@ AVAILABLE_MODELS = {
     "minicpm_v": "MiniCPM_V",
     "minimonkey": "MiniMonkey",
     "mplug_owl_video": "mplug_Owl",
+    "mplug_owl2": "MplugOwl2",
     "phi3v": "Phi3v",
     "qwen_vl": "Qwen_VL",
     "qwen2_vl": "Qwen2_VL",
```

**新增文件 `lmms_eval/models/mplug_owl2.py`**（237 行，自包含；两个 lmms-eval 副本中都有）。关键结构与代码：

```python
try:
    from mplug_owl2.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from mplug_owl2.conversation import SeparatorStyle, conv_templates
    from mplug_owl2.mm_utils import (
        get_model_name_from_path,
        process_images,
        tokenizer_image_token,
    )
    from mplug_owl2.model.builder import load_pretrained_model
except Exception as e:
    eval_logger.debug("mPLUG-Owl2 is not installed. ...")

@register_model("mplug_owl2")
class MplugOwl2(lmms):
    # __init__: load_pretrained_model(model_path, model_name=..., load_4bit=True, device_map="cuda")
    #           tokenizer = AutoTokenizer.from_pretrained(...); image_processor = CLIPImageProcessor.from_pretrained(...)
    # generate_until: process_images -> conv_templates["mplug_owl2"] 对话模板
    #                 prompt 中 <|image|> 放文本前；tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX=-200)
    #                 model.generate(input_ids, images=image_tensor, do_sample=..., num_beams=...,
    #                                max_new_tokens=..., use_cache=True) 后按 input_ids.shape[1] 截断 decode
    # loglikelihood: 未实现（8 个评测任务均为 generate_until）
```

- 原因：lmms-eval `f0b6a8ea` 只有 `mplug_owl_video`，没有 `mplug_owl2`，无法评测 `mplug-owl2-llama2-7b`。
- 完整代码见文件本身：`/root/autodl-fs/lmms-eval/lmms_eval/models/mplug_owl2.py`（以及 `/root/autodl-fs/lmms-eval-mplug/` 中的同名文件）。

---

## 2. pip 安装的源码改动（`qwen2vl-merge` 环境）

### 2.1 `transformers 4.45.0`：`smart_resize` 小图 clamp 补丁

**文件**：`/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py`，函数 `smart_resize`（第 99–136 行，改动位于 111–122 行）。

**原始代码（上游 transformers 4.45.0）**：

```python
if height < factor or width < factor:
    raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
if max(height, width) / min(height, width) > 200:
    raise ValueError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
```

**修改后（当前文件第 111–122 行）**：

```python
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
```

- 原因：VizWiz 存在极小图（如 30×23），Qwen2-VL 一个 patch 为 28×28，原版抛 `ValueError: height:30 or width:23 must be larger than factor:28`。
- 效果：小图被 clamp 到至少 `factor`（如 30×23 → 84×56），正常图片尺寸计算不变。
- **直接改 site-packages 不受 git 追踪，重建 conda 环境必须重新应用**；一键脚本 `HYM/setup_envs.sh` 已固化。

### 2.2 `huggingface_hub` 版本覆盖说明（非手写补丁）

RECORD 哈希审计发现 `huggingface_hub` 的 92 个 `.py` 文件都与 `huggingface_hub-0.36.2.dist-info/RECORD` 不符，原因是环境中的实际代码为 **`huggingface_hub 0.25.2`**（`/root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/huggingface_hub/__init__.py:49`：`__version__ = "0.25.2"`，文件 34573B），而 `0.36.2.dist-info` 元数据残留（对应 RECORD 记录 52675B）。这是按 `ENV_SETUP_GUIDE.md` §2.1 固定 `huggingface-hub==0.25.2`（兼容 transformers 4.45 / datasets 2.16）时覆盖安装但未清理旧 dist-info 造成的，**不是逐文件手写代码改动**；没有发现注入自定义代理/镜像逻辑。

---

## 3. LLaVA-NeXT 源码改动

### 3.1 `/root/autodl-fs/LLaVA-NeXT`（`bce12e4`，`qwen2vl-merge` 使用）：**未改动**

`git status` 干净；提供 LLaVA-OneVision 的 `LlavaQwenForCausalLM` 实现，未做任何本地修改。

### 3.2 `/root/autodl-fs/LLaVA-NeXT-mplug`（`bce12e4`，`lmms-mplug` 隔离副本）：`llava/model/builder.py`

**原因**：`lmms-mplug` 用 transformers 4.31.0，其 `from_pretrained` 不接受 `attn_implementation` 关键字；隔离副本加版本保护，避免影响 `qwen2vl-merge` 的 4.45.0。

**新增代码（第 24–35 行）**：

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

**调用点修改**（共 16 处，将 `attn_implementation=attn_implementation` 改为 `**_attn_kwargs(attn_implementation)`，行号：78, 84, 90, 96, 132, 136, 140, 186, 190, 215, 226, 228, 237, 239, 244, 261），示例：

```diff
-                model = LlavaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, attn_implementation=attn_implementation, **kwargs)
+                model = LlavaLlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=lora_cfg_pretrained, **_attn_kwargs(attn_implementation), **kwargs)
```

完整 diff：`cd /root/autodl-fs/LLaVA-NeXT-mplug && git diff llava/model/builder.py`（+27 / -16）。

---

## 4. VLMEvalKit 源码改动

仓库 `/root/autodl-fs/VLMEvalKit-full`（`c83968e`，两个环境都 editable 指向它）。

### 4.1 `vlmeval/config.py`（第 1 行、第 257–258 行）

```diff
@@ -1,3 +1,4 @@
+import os
 from vlmeval.vlm import *
 from vlmeval.api import *
@@ -253,6 +254,8 @@ xgen_mm_series = {
 qwen2vl_series = {
     'Qwen-VL-Max-0809': partial(Qwen2VLAPI, model='qwen-vl-max-0809', min_pixels=1280*28*28, max_pixels=16384*28*28),
     'Qwen-VL-Plus-0809': partial(Qwen2VLAPI, model='qwen-vl-plus-0809', min_pixels=1280*28*28, max_pixels=16384*28*28),
+    # AdaMMS merged model: local path registered for evaluation
+    'AdaMMS-Qwen2VL-Merged': partial(Qwen2VLChat, model_path=os.environ.get('MERGED_MODEL_PATH', '/root/autodl-tmp/merged-llava-qwen2qwenvl-alpha0.5'), min_pixels=1280*28*28, max_pixels=16384*28*28),
     'Qwen2-VL-7B-Instruct': partial(Qwen2VLChat, model_path='Qwen/Qwen2-VL-7B-Instruct', ...),
```

- `import os`：原文件使用 `os.environ.get()` 却没有导入，导入即 `NameError`。
- `AdaMMS-Qwen2VL-Merged`：旧版 VLMEvalKit 流程用 `MERGED_MODEL_PATH` 指定本地合并模型路径（当前主流程已改用 lmms-eval，此注册项保留以兼容旧脚本）。

### 4.2 `vlmeval/dataset/image_base.py`（第 87–88 行）

```diff
@@ -84,6 +84,8 @@ class ImageBaseDataset:
         data_path = osp.join(data_root, file_name)
         if osp.exists(data_path) and (file_md5 is None or md5(data_path) == file_md5):
             pass
+        elif osp.exists(data_path):
+            warnings.warn(f'The dataset tsv {file_name} md5 mismatch, but file exists. Using local file (skip download).')
         else:
             warnings.warn('The dataset tsv is not downloaded')
             download_file(url, data_path)
```

- 原因：本地 TSV 与上游 MD5 不一致时原逻辑会重新下载，这里改为复用本地文件并告警。

### 4.3 `vlmeval/vlm/qwen2_vl/model.py`（第 59、64 行）

```diff
@@ -56,12 +56,12 @@ class Qwen2VLChat(Qwen2VLPromptMixin, BaseModel):
         self.processor = Qwen2VLProcessor.from_pretrained(model_path)
         if '72b' not in self.model_path.lower():
             self.model = Qwen2VLForConditionalGeneration.from_pretrained(
-                model_path, torch_dtype='auto', device_map='cpu', attn_implementation='flash_attention_2'
+                model_path, torch_dtype='auto', device_map='cpu', attn_implementation='sdpa'
             )
             self.model.cuda().eval()
         else:
             self.model = Qwen2VLForConditionalGeneration.from_pretrained(
-                model_path, torch_dtype='auto', device_map='auto', attn_implementation='flash_attention_2'
+                model_path, torch_dtype='auto', device_map='auto', attn_implementation='sdpa'
             )
             self.model.cuda().eval()
```

- 原因：VLMEvalKit 的 `Qwen2VLChat` 在部分环境/fa2 版本下加载失败，改为 SDPA。

---

## 5. 改动影响关系（editable 指针）

| conda 环境 | editable 包 → 实际源码 |
|---|---|
| `qwen2vl-merge` | `llava` → `/root/autodl-fs/LLaVA-NeXT/llava`（未改）；`lmms_eval` → `/root/autodl-fs/lmms-eval/lmms_eval`（§1）；`vlmeval` → `/root/autodl-fs/VLMEvalKit-full/vlmeval`（§4） |
| `lmms-mplug` | `llava` → `/root/autodl-fs/LLaVA-NeXT-mplug/llava`（§3.2）；`lmms_eval` → `/root/autodl-fs/lmms-eval-mplug/lmms_eval`（§1）；`mplug_owl2` → `/root/autodl-fs/mPLUG-Owl/mPLUG-Owl2/mplug_owl2`（未改）；`vlmeval` → `/root/autodl-fs/VLMEvalKit-full/vlmeval`（§4） |

---

## 6. AdaMMS-b 合并脚本改动（上游基线源码，非 pip 包）

仓库 `/root/autodl-fs/adamms_baseline/AdaMMS-b`（基线 `f630e47`），3 个文件改动共 +435/-172（即 `HYM/baseline/adamms/` 的对应副本来源）。完整 diff 可用 `cd /root/autodl-fs/adamms_baseline/AdaMMS-b && git diff merge/` 查看；要点与关键代码：

### 6.1 `merge/llava-qwen2qwenvl.py`

```diff
@@ -21,8 +21,9 @@ CKPT_PATH = {
-    "qwen2_vl" : "/yeesuanAI05/thumt/dyy/model/Qwen2-VL-7B-Instruct",
-    "llava-onevision-qwen" : "/yeesuanAI05/thumt/dyy/model/llava-onevision-qwen2-7b-si"
+    "qwen2-7B": os.environ.get("QWEN2_7B_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct")),
+    "qwen2_vl" : os.environ.get("QWEN2_VL_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct")),
+    "llava-onevision-qwen" : os.environ.get("LLAVA_OV_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si"))
 }
+qwen_file_list = ['model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors']
@@ -115,6 +118,10 @@ def create_soft_link(source_path, link_path):
         if os.path.isfile(source_item):
             try:
+                if os.path.lexists(link_item):
+                    # Never replace already-written merged shards (or any existing file).
+                    print(f"Keeping existing '{link_item}' (not re-linking to '{source_item}')")
+                    continue
                 os.symlink(source_item, link_item)
@@ -161,7 +168,7 @@ def convert(args):
-        vicuna = load_llama_weights(CKPT_PATH["qwen2-7B"], file_list=llava-onevision-qwen_file_list)
+        vicuna = load_safetensors_weights(CKPT_PATH["qwen2-7B"], file_list=qwen_file_list)
@@ -240,6 +247,9 @@ def convert(args):
         save_path = os.path.join(OUTPUT_PATH, file)
+        if os.path.lexists(save_path):
+            # Remove stale symlink/file before writing the merged shard.
+            os.remove(save_path)
         safetensors.torch.save_file(split_llava[file], save_path, metadata)
```

- `create_soft_link` 的 `lexists` 保护修复了严重 bug：原本会先删除已写出的合并 shard 再软链回源模型 Qwen2-VL，导致评测实际评的是原始 Qwen2-VL。
- `qwen2-7B` 是 safetensors 分片，改 `load_safetensors_weights`（原 `llava-onevision-qwen_file_list` 分片文件名不匹配）。

### 6.2 `merge/llava-qwen2qwenvl_ties_merging.py`（+210/-…）

- 新增 `LazySafetensorsCheckpoint`、`SingleKeyCache`、`LazyTaskVector`，`convert` 在 `args.strategy` 分支走流式合并：safetensors mmap 逐 key 读取、按 shard 写出，不再把 3 个 7B 模型整份读入内存（baseline 合并峰值匿名内存从 >120GB OOM 降到 ~19GB）。
- `--output` 不再被强制覆盖；写出 shard 前 `if os.path.lexists(save_path): os.remove(save_path)`；`create_soft_link` 同样保护已写出的 shard；`safetensors.torch.save_file(..., metadata={'format': 'pt'})`。

### 6.3 `merge/ties_merging.py`（+381/-…）

- 由全量 `copy.deepcopy` / `parameters_to_vector` / `torch.vstack` 改为流式算法：新增 `_stack_rows`、`_kth_smallest_abs_values`、`_majority_sign`、`_masked_rows`、`_disjoint_merge_key`、`_streaming_ties_merge`、`_streaming_metagpt`、`_drop_rows`，并重写 `do_merging`、`do_merging_strategy`，保持 TIES/DARE/Task Arithmetic 数学语义不变（详见 `/root/autodl-fs/HYM/run/qwen2vl/STREAMING_MERGE_CHANGES.md` §4.1）。

---

## 7. 项目自有代码（HYM，非第三方源码）

| 文件 | 内容 |
|---|---|
| `HYM/ta_hyb.py` | 自己的方法 TA_hyb；流式 I/O（`LazySafetensorsCheckpoint` 第 142 行、`_merge_one_key` 第 407 行、`_run_streaming` 第 730 行）；所有 `save_file` 补 `metadata={"format": "pt"}`（第 552/556/560/794 行）；新增 `verify_safetensors_metadata`（第 565 行）自检 |
| `HYM/baseline/adamms/baseline_methods.py` | 新增单文件：`svd`(TSV)/`iso`(Iso-C)/`wudi`(WUDI v1)/`wudi2`(OptMerge) 适配当前模型对；流式 I/O + metadata；数学与 MLLM 原始实现对齐 maxdiff ≤2.3e-8；2026-12-31 扩展为通用惰性 checkpoint（支持 .bin shard LRU）并自动适配 .bin 输出 |
| `HYM/baseline/adamms/lazy_weights.py` | 新增：`LazyCheckpoint` 统一支持 safetensors mmap 与 PyTorch `.bin` 分片 LRU（默认 2GB），供 G1/G3 合并脚本惰性读取，避免整份加载 40GB+ 权重 |
| `HYM/baseline/adamms/llava2mplugowl.py` | G3 线性插值改为惰性 .bin 读取 + 按 mplug 33 个输出 shard 流式写出，保持原插值语义（multiway 分支映射、vision 保留、`--noLN`）；计算 fp32，写回 host dtype (bf16) |
| `HYM/baseline/adamms/llava2mplugowl_ties_merging.py` | G3 task_arith/ties/dare 改为惰性 .bin 读取 + 流式写出；支持 `--base-llama2`；`keys_order` 按 host shard 层序遍历 |
| `HYM/baseline/adamms/ties_merging.py` | `do_merging` / `do_merging_strategy` 新增可选 `keys_order` 参数（默认仍为排序 keys，不影响 G1 结果） |
| `HYM/baseline/adamms/baseline_methods.py` | 扩展 `LazySafetensorsCheckpoint` 为通用惰性 checkpoint（支持 .bin shard LRU）；输出自动适配 host 格式（.bin 分片 / safetensors）；shard 按数字序处理并释放；`meta.scope` 通用化 |
| `HYM/ta_hyb.py` | `LazySafetensorsCheckpoint` 增加 .bin 分片 LRU 支持；`run()` 在输入为 safetensors 或 .bin 索引时都走流式路径；shard 按数字序；流式输出支持 .bin |
| `HYM/run/mplugowl/run_adamms.sh` / `RUN_ADAMMS.md` | 新增 G3 模型对（LLaVA-v1.5 → mPLUG-Owl2）10 方法一键合并+lmms-eval 评测流水线与文档；环境 `lmms-mplug`，模型 `mplug_owl2`，结果目录 `/root/autodl-fs/results/mplugowl/`；已有结果自动跳过并打印位置 |
| `HYM/run/qwen2vl/run_adamms.sh` | 10 方法表、已评测结果跳过、实时日志、按运行时间戳分文件 |
| `HYM/run/qwen2vl/*` 与 `HYM/README.md` | 评测流水线与说明文档（含 `RUN_ADAMMS.md`、`STREAMING_MERGE_CHANGES.md`、`LMMS_EVAL_STREAM_FIX.md`、`ENV_SETUP_GUIDE.md`） |

---

## 8. 重建环境时必须重放的补丁清单

1. **依赖版本**（`ENV_SETUP_GUIDE.md` §2.1）：`transformers==4.45.0`、`accelerate==0.34.0`、`torch==2.5.1+cu121`、`huggingface-hub==0.25.2`、`datasets==2.16.1`；注意 `huggingface_hub` 的 dist-info 可能残留高版本，以 `__init__.py` 的 `__version__` 为准。
2. **transformers `smart_resize` clamp**：按 §2.1 的 diff 修改 `site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py` 第 111–122 行（或执行 `HYM/setup_envs.sh`）。
3. **lmms-eval 流式化**：按 §1.1 的 diff 修改 `lmms_eval/api/task.py`；两个副本（`lmms-eval`、`lmms-eval-mplug`）都要改。
4. **mplug_owl2 适配器**：按 §1.2 新增 `lmms_eval/models/mplug_owl2.py` 并注册 `__init__.py`。
5. **LLaVA-NeXT-mplug**：按 §3.2 修改 `llava/model/builder.py`（仅 `lmms-mplug` 环境）。
6. **VLMEvalKit**：按 §4 的 3 处 diff 修改（两个环境共用）。
7. **AdaMMS 合并脚本**：按 §6 或直接使用 `HYM/baseline/adamms/` 的已修改副本。

快速自查命令：

```bash
cd /root/autodl-fs/lmms-eval && git status --short && git diff --stat
cd /root/autodl-fs/lmms-eval-mplug && git status --short && git diff --stat
cd /root/autodl-fs/LLaVA-NeXT && git status --short        # 预期为空
cd /root/autodl-fs/LLaVA-NeXT-mplug && git diff --stat
cd /root/autodl-fs/VLMEvalKit-full && git diff --stat
cd /root/autodl-fs/adamms_baseline/AdaMMS-b && git diff --stat
grep -n "clamping to factor" /root/autodl-fs/envs/qwen2vl-merge/lib/python3.10/site-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
```
