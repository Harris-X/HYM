# HYM —— TA_hyb 方法与 baseline 汇总

本目录把 TA_hyb 自身方法与所有对照 baseline 的合并脚本、评测脚本和说明文档集中管理。

> **第三方/已安装源码变更（lmms-eval、transformers、LLaVA-NeXT、VLMEvalKit 等）的具体代码与 diff 见 [SOURCE_PATCHES.md](SOURCE_PATCHES.md)；环境安装与重放步骤见 [ENV_SETUP_GUIDE.md](ENV_SETUP_GUIDE.md)。**

## 目录结构

```
HYM/
├── ta_hyb.py                        # 自己的方法 TA_hyb（流式 I/O，修复 safetensors metadata）
├── TA_hyb_方法说明.md               # 方法定义 / 伪代码 / 超参 / 实现备注
├── TA_hyb_实验分析_消融与基线.md    # 各阶段增益与同 α 基线对比
├── baseline/
│   └── adamms/                      # baseline 合并脚本集中目录（按"合并的模型对"分文件 + 通用方法文件）
│       ├── llava-qwen2qwenvl.py                # G1 对 (LLaVA-OV←→Qwen2-VL) 线性插值 (adamms)
│       ├── llava-qwen2qwenvl_ties_merging.py   # G1 对 task_arith / ties / dare_ties / dare_linear (流式)
│       ├── llava2mplugowl.py                   # G3 对 (LLaVA-v1.5←→mPLUG-Owl2) 插值（惰性 .bin 流式）
│       ├── llava2mplugowl_ties_merging.py      # G3 对 ties / dare / task_arith（惰性 .bin 流式）
│       ├── ties_merging.py                     # task_arith / ties / dare 的通用 task-vector 算法（pair 脚本 import）
│       ├── lazy_weights.py                     # 惰性 checkpoint 读取器（safetensors mmap / .bin shard LRU）
│       └── baseline_methods.py                 # svd(TSV) / iso(Iso-C) / wudi(WUDI) / wudi2(OptMerge) 适配版单文件
└── run/
    ├── qwen2vl/                     # G1: LLaVA-OneVision-Qwen → Qwen2-VL 评测流水线 (env: qwen2vl-merge)
    │   ├── run_adamms.sh            # 一键合并+评测 10 方法: adamms/task_arith/ties/dare_ties/dare_linear/svd/iso/wudi/wudi2/ta_hyb
    │   ├── run_task_arithmetic.sh   # 旧版单方法脚本（VLMEvalKit 流程，已被取代）
    │   ├── preload_datasets.py/.sh  # 数据集预下载（lmms-eval 8 任务）
    │   ├── search_alpha.py          # AdaMMS 无监督 α 搜索
    │   ├── setup_qwen2vl_env.sh     # 环境安装记录
    │   ├── RUN_ADAMMS.md            # G1 主流水线说明
    │   ├── RUN_TASK_ARITHMETIC.md   # 旧版脚本说明
    │   ├── SETUP_GUIDE.md           # 环境/评测框架说明
    │   ├── STREAMING_MERGE_CHANGES.md  # 合并流式化改造记录（历史路径）
    │   └── LMMS_EVAL_STREAM_FIX.md  # lmms-eval 流式化补丁与根因记录
    └── mplugowl/                    # G3: LLaVA-v1.5 → mPLUG-Owl2 评测流水线 (env: lmms-mplug)
        ├── run_adamms.sh            # 一键合并+评测 10 方法（同 G1 方法列表）
        └── RUN_ADAMMS.md            # G3 主流水线说明
```

## 数据与输出位置（未随迁移改变）

| 用途 | 路径 |
|---|---|
| 源模型/锚点 | G1: `.../AdaMMS_downloaded_models/{Qwen2-VL-7B-Instruct,llava-onevision-qwen2-7b-si,Qwen2-7B-Instruct}`；G3: `{mplug-owl2-llama2-7b,llava-v1.5-7b,Llama-2-7b-hf}` |
| 合并产物 | `/root/autodl-tmp/`（ta_hyb 在 `/root/autodl-tmp/<host basename>/ta_hyb_r<r>_a<a>_ia<ia>/`） |
| 评测结果 (G1 qwen2vl) | `/root/autodl-fs/results/adamms/lmms_eval_logs/` |
| 运行日志 (G1 qwen2vl) | `/root/autodl-fs/results/adamms/logs/<run_id>/` |
| 评测结果 (G3 mplugowl) | `/root/autodl-fs/results/mplugowl/lmms_eval_logs/` |
| 运行日志 (G3 mplugowl) | `/root/autodl-fs/results/mplugowl/logs/<run_id>/` |
| 环境 | G1: `/root/autodl-fs/envs/qwen2vl-merge`；G3: `/root/autodl-fs/envs/lmms-mplug` |

## 运行

```bash
# G1 qwen2vl: 全量（10 方法；已有结果的 (方法,任务) 自动跳过）
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh

# G3 mplugowl: 全量（10 方法；环境 lmms-mplug，已有结果的 (方法,8 任务) 自动跳过）
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh

# 只跑某个方法 / 只跑某个 baseline
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --only svd
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only adamms
bash /root/autodl-fs/HYM/run/mplugowl/run_adamms.sh --only dare_linear

# 其他参数: --force(强制重评) --keep-weights --proxy --dry-run
```

`run_adamms.sh` 用脚本自身位置推导路径：`HYM_ROOT=<HYM>`、`MERGE_DIR=<HYM>/baseline/adamms`、`TA_HYB_SCRIPT=<HYM>/ta_hyb.py`，因此整个 `HYM/` 目录可整体移动。
查看进度：`tail -f /root/autodl-fs/results/adamms/logs/latest/run.log`（注意 latest 是所有运行里最新的，不一定是当前主流程那次；按时间戳选目录）。

## baseline_methods.py：svd / iso / wudi / wudi2 适配说明

从 `MLLMerging/LLaMA-Factory/baseline_merging.py`（svd=TSV、iso=Iso-C、wudi=WUDI v1）
与 `run_merge_wudi2.py`（wudi2=OptMerge/WUDI v2）移植并适配到当前模型对：

- 模型池：`anchor/base = Qwen2-7B-Instruct`（W0，task vector 零点），
  `experts = [host Qwen2-VL-7B-Instruct (W_A), donor llava-onevision-qwen2-7b-si (W_B)]`；
  `t_A = W_A - W0`, `t_B = W_B - W0`，`W* = W0 + alpha * merged_delta`，**alpha 统一 0.3**。
- 合并范围：语言侧 2D 线性层权重，共 196 个模块（28 层 × q/k/v/o/gate/up/down），与 MLLM 原脚本
  `exclude_param_names_regex`（visual/embed/lm_head/norm/bias）以及 `ta_hyb.py` 的范围一致；
  其余 host key（`visual.*`、embed/lm_head、norm/bias、rotary）原样保留。
- 流式 I/O：safetensors mmap 逐 key 读取、按 host 5 个 shard 写出，`metadata={"format":"pt"}`，
  峰值内存 ≈ 1 个输出 shard + 单模块临时张量；产物命名 `{method}-llava2qwen-alpha0.3`
  （`/root/autodl-tmp/`），评测结果在 `lmms_eval_logs/{method}/{method}-llava2qwen-alpha0.3/`。
- 与参考实现的数值对齐（fp32 合成张量测试，α=0.3）：
  svd/iso maxdiff ≤2e-8；wudi（300 步 Adam lr=1e-5）maxdiff ≤1.5e-8；
  wudi2（300 步 SGD lr=1e-4 momentum=0.9）maxdiff ≤2.3e-8（对比对象为原始 `baseline_merging.py` / `run_merge_wudi2.py`）。
  wudi/wudi2 用解析梯度等价改写（避免参考实现中 out×out 大矩阵），数学目标一致。
- **必须在 GPU 空闲时跑**：svd/iso 每模块 2~4 次全量 SVD（最大 3584×18944），wudi/wudi2 每模块 300 步优化；
  实测 CPU 回退会慢几个数量级（小时级以上）；脚本 `--device auto` 在空闲显存 <8GB 时会回退 CPU，建议确认 `nvidia-smi` 空闲再跑。
- 原始参考脚本仍保留在 `/root/autodl-fs/MLLMerging/LLaMA-Factory/`（HYM 内不再重复存放 `baseline/mllmerging/`）。
- 目录内的 `llava2mplugowl*.py` 对应 Group3 模型对（LLaVA-v1.5-7B ↔ mPLUG-Owl2-7B），支持
  `--base-mplug/--base-llava/--base-llama2` 传模型路径；2026-12-31 起改为**惰性读取 + 按 host 33 个
  `.bin` shard 流式写出**（`lazy_weights.LazyCheckpoint`，safetensors mmap / .bin shard LRU，默认 2GB），
  不再整份加载 llava+mplug+llama2；`baseline_methods.py` 与 `ta_hyb.py` 同步支持 .bin 惰性读取。
  G3 完整 10 方法流水线与说明见 `run/mplugowl/run_adamms.sh` / `run/mplugowl/RUN_ADAMMS.md`
  （环境 `lmms-mplug`，评测模型 `mplug_owl2`，base 使用 Llama-2-7b-hf）。

## 关于旧位置

- 原 `/root/autodl-fs/adamms_baseline/AdaMMS-b/merge/*` 与 `run/qwen2vl/*` 暂未删除：正在运行的主流程（`screen adamms`）仍引用它们；待主流程结束后可清理旧副本，只保留 HYM 这套。
- `/root/autodl-fs/MLLMerging/LLaMA-Factory/` 原仓库也暂时保留原样。
