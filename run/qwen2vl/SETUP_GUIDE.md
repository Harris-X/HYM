# AdaMMS Qwen2-VL 环境安装指南与踩坑记录

> 针对 `LLaVA-OneVision-Qwen → Qwen2-VL` 合并与评测的环境配置文档。
> 对应环境：`/root/autodl-fs/envs/qwen2vl-merge`

## 目录

- [环境概览](#环境概览)
- [踩坑记录](#踩坑记录)
- [安装步骤](#安装步骤)
- [验证环境](#验证环境)
- [评测框架说明](#评测框架说明)

---

## 环境概览

| 项目 | 值 |
|------|-----|
| 环境名称 | `qwen2vl-merge` |
| 环境路径 | `/root/autodl-fs/envs/qwen2vl-merge` |
| Python | 3.10 |
| PyTorch | 2.5.1+cu121 |
| transformers | 4.45.0（**必须固定**） |
| huggingface-hub | 0.36.2（**必须 <1.0**） |
| accelerate | 0.34.0 |
| VLMEvalKit | /root/autodl-fs/VLMEvalKit-full（editable 安装） |
| lmms-eval | /root/autodl-fs/lmms-eval（editable 安装） |
| GPU | RTX 4080 SUPER 32GB |

---

## 踩坑记录

### 坑 1：transformers 5.x 要求 torch>=2.6，与 Qwen2-VL 不兼容

**现象**：`import transformers` 时报 `Disabling PyTorch because PyTorch >= 2.6 is required but found 2.5.1`，随后 `AutoModelForVision2Seq` 等 API 全部无法导入。

**原因**：transformers 5.20.2 将最低 torch 版本提升到 2.6，但 Qwen2-VL 的模型代码在 transformers 4.45.0 时正常工作，且 CUDA 12.1 环境下 torch 2.5.1 是最稳定的版本。

**解决**：固定 `transformers==4.45.0`：
```bash
pip install "transformers==4.45.0"
```

### 坑 2：huggingface-hub 2.x 与 transformers 4.45 不兼容

**现象**：降级 transformers 后 import 报 `huggingface-hub>=0.23.2,<1.0 is required, but found huggingface-hub==2.8.0`。

**原因**：pip 安装 transformers 时拉入了 huggingface-hub 2.x，但 transformers 4.45 要求 `<1.0`。

**解决**：
```bash
pip install "huggingface-hub>=0.23.2,<1.0"
```

### 坑 3：ties_merging.py 导入 matplotlib 失败被静默吞掉

**现象**：运行 `llava-qwen2qwenvl_ties_merging.py` 时打印 `ties_merging.py not found, couldn't perform ties-merging.`，但实际上文件就在同目录。

**原因**：`ties_merging.py` 第 14 行 `import matplotlib.pyplot as plt`，如果 matplotlib 未安装，import 失败被 `try/except` 捕获，打印误导性消息。导致 `do_merging` / `do_merging_strategy` 函数不可用，strategy 分支无法执行。

**解决**：
```bash
pip install matplotlib
```

### 坑 4：lmms-eval 的 setup.py 要求 torch>=2.1.0

**现象**：`pip install -e .` 安装 lmms-eval 时可能触发 torch 版本升级。

**解决**：使用 `--no-deps` 安装，手动补装不冲突的依赖：
```bash
pip install -e . --no-deps
```

### 坑 5：合并脚本中硬编码的服务器路径

**现象**：`llava-qwen2qwenvl.py` 和 `llava-qwen2qwenvl_ties_merging.py` 的 `CKPT_PATH` 字典硬编码了 `/yeesuanAI05/thumt/dyy/model/...` 路径。

**解决**：已适配为通过环境变量读取本地路径：
- `QWEN2_VL_PATH` → Qwen2-VL-7B-Instruct（默认 `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct`）
- `LLAVA_OV_PATH` → llava-onevision-qwen2-7b-si（默认 `~/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si`）
- `QWEN2_7B_PATH` → Qwen2-7B-Instruct（仅 TIES/Task Arithmetic 需要，默认 `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct`）

### 坑 6：ties_merging 脚本 __main__ 强制覆盖 --output

**现象**：`llava-qwen2qwenvl_ties_merging.py` 第 237 行 `args.output=f"/yeesuanAI05/..."` 无条件覆盖了用户传入的 `--output`。

**解决**：已修改为仅在用户未提供 `--output` 时使用默认路径。

### 坑 7：合并脚本 strategy 分支的语法错误

**现象**：`llava-qwen2qwenvl.py` 第 165 行 `file_list=llava-onevision-qwen_file_list` 是无效 Python（被解析为减法）。

**原因**：Qwen2-7B-Instruct 是 safetensors 格式（4 个分片），原代码错误地调用了 `load_llama_weights`（用 `torch.load` 读 `.bin` 文件）。

**解决**：已修改为 `load_safetensors_weights(CKPT_PATH["qwen2-7B"], file_list=qwen_file_list)`。

### 坑 8：create_soft_link 对已存在文件报错

**现象**：合并完成后打印 `Error creating soft link for 'model-00001-of-00005.safetensors': File exists`。

**原因**：`create_soft_link` 先保存了合并后的 safetensors 文件，然后遍历源目录时又试图为同名文件创建软链接。这是正常行为——合并后的权重已正确写入，软链接仅用于 config/tokenizer 等非权重文件。

**解决**：无需处理，忽略此错误。

---

## 安装步骤

### 一键安装

```bash
cd /root/autodl-fs/HYM/run/qwen2vl
chmod +x setup_qwen2vl_env.sh
bash setup_qwen2vl_env.sh
```

### 手动安装（如需排查问题）

```bash
# 1. 创建环境
conda create -y --prefix /root/autodl-fs/envs/qwen2vl-merge python=3.10 -c anaconda
conda activate /root/autodl-fs/envs/qwen2vl-merge

# 2. 核心依赖（版本必须固定）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers==4.45.0"
pip install "huggingface-hub>=0.23.2,<1.0"
pip install accelerate safetensors einops sentencepiece pillow qwen-vl-utils matplotlib

# 3. VLMEvalKit
git clone https://github.com/open-compass/VLMEvalKit.git /root/autodl-fs/VLMEvalKit-full
cd /root/autodl-fs/VLMEvalKit-full
pip install -e . --no-deps
pip install pandas openpyxl tabulate regex tqdm sty timeout-decorator validators xlsxwriter peft

# 4. lmms-eval
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git /root/autodl-fs/lmms-eval
cd /root/autodl-fs/lmms-eval
pip install -e . --no-deps
pip install datasets evaluate pytablewriter sacrebleu nltk pycocoevalcap pycocotools
```

---

## 验证环境

```bash
conda activate /root/autodl-fs/envs/qwen2vl-merge

python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())"
python -c "import transformers; print('transformers', transformers.__version__)"
python -c "import vlmeval; print('vlmeval ok')"
python -c "import lmms_eval; print('lmms_eval ok')"
python -c "import ties_merging; print('ties_merging ok')"
```

---

## 评测框架说明

根据论文 §4.3 和附录 C，Qwen2-VL 架构下的评测按数据集分两个框架：

| 数据集 | 评测框架 | 框架内数据集名 |
|--------|----------|---------------|
| MMMU | VLMEvalKit | `MMMU_DEV_VAL` |
| MME | VLMEvalKit | `MME` |
| MMStar | VLMEvalKit | `MMStar` |
| OCRBench | VLMEvalKit | `OCRBench` |
| TextVQA | VLMEvalKit | `TextVQA_VAL` |
| OK-VQA | lmms-eval | `ok_vqa` |
| GQA | lmms-eval | `gqa` |
| VizWiz | lmms-eval | `vizwiz_vqa_val` |

### VLMEvalKit 用法

```bash
cd /root/autodl-fs/VLMEvalKit-full
# 模型名 "AdaMMS-Qwen2VL-Merged" 已注册到 config.py，通过 MERGED_MODEL_PATH 环境变量指定路径
MERGED_MODEL_PATH=/root/autodl-tmp/merged-model \
python run.py --data MMMU_DEV_VAL MME MMStar OCRBench TextVQA_VAL \
    --model AdaMMS-Qwen2VL-Merged \
    --work-dir /root/autodl-fs/results/adamms/vlmevalkit
```

### lmms-eval 用法

```bash
python -m lmms_eval \
    --model qwen2_vl \
    --model_args pretrained=/root/autodl-tmp/merged-model \
    --tasks ok_vqa gqa vizwiz_vqa_val \
    --batch_size 1 \
    --log_samples \
    --output_path /root/autodl-fs/results/adamms/lmms_eval
```
