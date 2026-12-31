# AdaMMS + Baselines 统一评测复现指南

> **迁移说明（2026-12-30）**：本文件已复制到 `HYM/run/qwen2vl/`，随 `run_adamms.sh` 一起迁入 HYM 项目：
> - 主脚本：`/root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh`（内部用脚本位置推导 `HYM_ROOT`，`MERGE_DIR=<HYM>/baseline/adamms`，`TA_HYB_SCRIPT=<HYM>/ta_hyb.py`）
> - AdaMMS/baseline 合并脚本：`/root/autodl-fs/HYM/baseline/adamms/`（`llava-qwen2qwenvl.py`、`llava-qwen2qwenvl_ties_merging.py`、`llava2mplugowl.py`、`llava2mplugowl_ties_merging.py`、`ties_merging.py`）
> - MLLMerging baseline（已适配为当前模型对）：`/root/autodl-fs/HYM/baseline/adamms/baseline_methods.py`（单文件实现 `svd`=TSV(svd)、`iso`=Iso-C、`wudi`=WUDI、`wudi2`=OptMerge/WUDI v2，见 HYM/README.md）
> - 结果/日志目录不变：`/root/autodl-fs/results/adamms/`；模型目录不变：`/root/autodl-fs/AdaMMS_downloaded_models/`
> - 旧位置 `AdaMMS-b/run/qwen2vl` 与 `AdaMMS-b/merge` 的副本暂时保留（正在运行的主流程还在引用），主流程结束后可清理。

> **模型对**: LLaVA-OneVision-Qwen → Qwen2-VL
> **统一插值系数**: α=0.3
> **评测框架**: 全部用 lmms-eval（不用 VLMEvalKit）
> **环境**: `/root/autodl-fs/envs/qwen2vl-merge`
> **合并代码流式化 / 问题修复记录**: 见 [STREAMING_MERGE_CHANGES.md](STREAMING_MERGE_CHANGES.md)

---

## 一、方法列表

| 方法 | 合并脚本 | 参数 | 需要 base |
|------|----------|------|-----------|
| **adamms** | `llava-qwen2qwenvl.py` | `--interpolation --alpha 0.3` | 否 |
| **task_arith** | `llava-qwen2qwenvl_ties_merging.py` | `--strategy task_arithmetic --alpha 0.3 --tiesalpha 0.3` | 是 |
| **ties** | `llava-qwen2qwenvl_ties_merging.py` | `--strategy ties --alpha 0.3 --tiesalpha 0.3` | 是 |
| **dare_ties** | `llava-qwen2qwenvl_ties_merging.py` | `--strategy dare_ties --alpha 0.3 --tiesalpha 0.3` | 是 |
| **dare_linear** | `llava-qwen2qwenvl_ties_merging.py` | `--strategy dare_linear --alpha 0.3 --tiesalpha 0.3` | 是 |
| **svd** | `baseline_methods.py`(→`baseline/adamms/`) | `--method svd --anchor-model Qwen2-7B --host-model Qwen2-VL --donor-model LLaVA-OV --alpha 0.3` | 是 |
| **iso** | `baseline_methods.py`(→`baseline/adamms/`) | `--method iso ... --alpha 0.3` | 是 |
| **wudi** | `baseline_methods.py`(→`baseline/adamms/`) | `--method wudi ... --alpha 0.3 --iter-num 300 --wudi-lr 1e-5` | 是 |
| **wudi2** | `baseline_methods.py`(→`baseline/adamms/`) | `--method wudi2 ... --alpha 0.3 --iter-num 300 --wudi2-lr 1e-4` | 是 |
| **ta_hyb** | `/root/autodl-fs/HYM/ta_hyb.py` | `--anchor-model Qwen2-7B --host-model Qwen2-VL --donor-model LLaVA-OV --output-dir /root/autodl-tmp --rank 128 --alpha 0.5 --interp-alpha 0.3 --multiway-combine mean` | 是 |

- **AdaMMS** 是论文主方法（线性插值），不需要 base 模型
- **baseline 方法**（Task Arithmetic / TIES / DARE）需要 `Qwen2-7B-Instruct` 作为 base 计算 task vector
- 1–5 全部用统一 α=0.3（AdaMMS: 0.7·Qwen2VL + 0.3·OneVision；baselines: tiesalpha=0.3 控制合并强度）
- TIES/DARE 的 K=0.5（保留比例参数）
- **svd(TSV) / iso(Iso-C) / wudi(WUDI) / wudi2(OptMerge)** 是从 `MLLMerging/LLaMA-Factory` 适配到本模型对的 baseline，实现在同一个文件 `baseline/adamms/baseline_methods.py`：anchor=Qwen2-7B（W0），experts=[Qwen2-VL host, LLaVA-OV donor]，`W* = W0 + α·merged_delta`（统一 α=0.3），只合并语言侧 196 个 2D 线性层权重，流式 I/O + `metadata={"format":"pt"}`；产物 `{method}-llava2qwen-alpha0.3`。与参考实现 fp32 数值对齐 maxdiff ≤2.3e-8。**须 GPU 空闲时跑**（svd/iso 全量 SVD、wudi/wudi2 300 步优化，CPU 回退极慢）。
- **ta_hyb** 是用户方法（`/root/autodl-fs/HYM/ta_hyb.py`，方法说明见 `HYM/TA_hyb_方法说明.md`）：`rank=128, alpha=0.5`（band 注入强度，方法默认值，其它 baseline 无对应项）、`interp_alpha=0.3`（**与全局 α=0.3 对齐**：ta_hyb 的 `ia` 与 AdaMMS 的 `α` 在公式里角色相同，`W* = W_A + ia(W_B-W_A) + Δ`，这样才和 adamms/task_arith/ties/dare_* 同 α 横向对比；ta_hyb 自己归档的最优配方是 `ia=0.1`，需要复现最优时把 `TA_HYB_IA` 改回 `0.1`）。以上变量在 `run_adamms.sh` 顶部 `TA_HYB_RANK / TA_HYB_ALPHA / TA_HYB_IA / TA_HYB_MULTIWAY_COMBINE` 里改。multiway 碰撞合并方式流水线取 `mean`（`TA_HYB_MULTIWAY_COMBINE=mean`）：当前 G1 这对模型 donor 无 canon 碰撞，与 `output_sum` 完全等价；有碰撞的 G3 正向实验里 `mean` 的 SUM8 更高（420.27 vs 418.40，见 `HYM/TA_hyb_实验分析_消融与基线.md` §2.2）。`ta_hyb.py` 自身默认值仍是 `output_sum`，只是流水线显式传 `mean`。anchor=`Qwen2-7B`、host=`Qwen2-VL-7B-Instruct`、donor=`llava-onevision-qwen2-7b-si`。它的合并产物路径是嵌套的：
  `/root/autodl-tmp/Qwen2-VL-7B-Instruct/ta_hyb_r128_a0p5_ia0p3/`（`<output-dir>/<host basename>/ta_hyb_r<rank>_a<alpha>_ia<ia>`，小数点写成 p，与 ta_hyb.py 的 `_output_root` 一致）。
  注意 ta_hyb.py 默认走**流式 I/O**（2026-12-30 起，三个模型都是 safetensors 时）：mmap 逐 key 读取、按输出 shard 写出，匿名内存峰值约 1 个输出 shard（~3–4GB），不再把 3 个模型 ~46GB 整份读入（旧路径可用 `--legacy-io` 复现，`.bin` 输入自动回退旧路径；两条路径数值逐位一致）。流式化不改 SVD 的计算/显存需求，默认 `--device auto`（空闲显存 ≥8GB 用 GPU，否则回落 CPU 很慢），所以仍建议 GPU 空闲时跑；`--only ta_hyb` 评估 8 个数据集的流程与其它方法完全相同，结果在 `lmms_eval_logs/ta_hyb/ta_hyb_r128_a0p5_ia0p3/`。

### 方法表（METHODS）与新增/修改方法

`run_adamms.sh` 里所有方法都声明在 `METHODS` 数组（一行一个方法，5 个字段，用 `|` 分隔）：

```
名称|合并脚本|是否需要base|产物相对目录 out_rel|合并参数模板 args
```

- **合并脚本**：绝对路径（如 `/root/autodl-fs/HYM/ta_hyb.py`）或相对 `$MERGE_DIR` 的路径（如 `llava-qwen2qwenvl.py`）。
- **是否需要base**：`yes` 时前置检查会校验 Qwen2-7B-Instruct 存在（不用于 AdaMMS）。
- **out_rel**：合并产物目录（相对 `/root/autodl-tmp`），支持占位符 `{name} {alpha} {K} {qwen2vl} {llavaov} {qwen2_7b} {merged_base}`；用于跳过合并、完整性检查、评测和清理。
- **args**：传给脚本的参数模板，除上述占位符外还支持 `{merged}`（合并产物绝对路径）。脚本可以有自己的 flag（`ta_hyb` 就是 `--anchor-model/--host-model/--donor-model/--output-dir/...`，而不是统一的 `--output/--alpha`）。
- **`--only METHOD`** 的合法值、帮助信息里的方法列表都从这张表自动生成，新增/替换方法只需改 `METHODS` 表（及如需改超参，改对应 `TA_HYB_*` / `ALPHA` / `K` 变量）即可，评测、跳过已有结果、日志、结果目录全部自动适配。
- 新增行示例：`"mymethod|/abs/path/my_merge.py|yes|{name}-alpha{alpha}|--out {merged} --alpha {alpha}"`

---

## 二、评测数据集（全 lmms-eval）

| 数据集 | 能力分类 | lmms-eval 任务名 |
|--------|----------|-----------------|
| MMMU | 认知与推理 | `mmmu_val` |
| MME | 综合评测 | `mme` |
| MMStar | 综合评测 | `mmstar` |
| OCRBench | 文字密集型 VQA | `ocrbench` |
| TextVQA | 文字密集型 VQA | `textvqa_val` |
| OK-VQA | 认知与推理 | `ok_vqa_val2014` |
| GQA | 认知与推理 | `gqa` |
| VizWiz | 综合评测 | `vizwiz_vqa_val` |

全部 8 个数据集统一走 lmms-eval，不再区分 VLMEvalKit / lmms-eval。

> 2026-12-29 变更：**`seedbench`（SEED-Bench）已替换为 `mmstar`（MMStar）**。原因：SEED-Bench test 共 17,990 条 / 44,289 张图或帧（每行最多 8 帧，含 3,757 条视频样本），arrow 26GB，batch_size=1 时实测约 4.6s/样本、单数据集推理就要约 14 小时；且它也是之前 `Building contexts` 阶段物化 100GB 内存被 OOM `Killed` 的触发者（根因见 `LMMS_EVAL_STREAM_FIX.md`，框架补丁对其它任务同样有意义，保留）。
>
> MMStar 对齐：HF 仓库 `Lin-Chen/MMStar`、config default、split `val`、yaml `token: True`；lmms-eval 任务名 `mmstar`；指标为 `average` 及 6 个类目（coarse perception / fine-grained perception / instance reasoning / logical reasoning / science & technology / math）。预下载已在 `preload_datasets.py` 中同步（`seedbench` 条目 → `mmstar`）。
>
> 注意：SEED-Bench 的 arrow 缓存（26GB）仍在 `~/autodl-fs/huggingface/datasets/lmms-lab___seed-bench/`，不再被引用；`~/autodl-fs` 只剩 19G，确认不再需要后可删除回收。

---

## 三、文件说明

| 文件 | 作用 |
|------|------|
| `run_adamms.sh` | 一键复现主脚本（10 个方法 × 8 数据集：adamms/task_arith/ties/dare_ties/dare_linear/svd/iso/wudi/wudi2/ta_hyb） |
| `search_alpha.py` | 无监督 α 搜索脚本（仅 AdaMMS 方法使用，Stage B 搜索用） |
| `run_task_arithmetic.sh` | 旧版 Task Arithmetic 单方法脚本（已被 run_adamms.sh 取代） |
| `../baseline/adamms/*.py` | 本脚本 METHODS 表引用的合并脚本（`MERGE_DIR=<HYM>/baseline/adamms`）：按模型对分文件（`llava-qwen2qwenvl*.py` = G1、`llava2mplugowl*.py` = G3），其余 baseline 方法在 `ties_merging.py`(ties/dare/task_arith) 与 `baseline_methods.py`(svd/iso/wudi/wudi2)，惰性读取器在 `lazy_weights.py` |
| `../mplugowl/run_adamms.sh` / `RUN_ADAMMS.md` | G3 模型对（LLaVA-v1.5 → mPLUG-Owl2，env `lmms-mplug`）的同类流水线与说明 |

---

## 四、快速开始

### 前提：环境已就绪

**运行环境**：`/root/autodl-fs/envs/qwen2vl-merge`（脚本内部自动激活）

### 前提：模型权重

| 模型 | 路径 | 用途 |
|------|------|------|
| Qwen2-VL-7B-Instruct | `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct` | 目标架构 |
| llava-onevision-qwen2-7b-si | `~/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si` | 源模型 |
| Qwen2-7B-Instruct | `~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct` | base（仅 baseline 需要） |

### 前提：flash_attn 处理

环境已安装 `flash_attn`（版本 2.7.4.post1），脚本在 `--model_args` 中传 `use_flash_attention_2=True` 开启，加速推理并降低显存占用。

### 磁盘策略：合并→评测→删除

每个合并产物约 16GB。脚本默认**评测完成后自动删除合并权重**，磁盘占用始终 ≤16GB。加 `--keep-weights` 可保留。运行前脚本会检查模型文件完整（index json 与 5 个 shard 非空）及 `/root/autodl-tmp` 剩余空间（≥40GB）。

### 数据集：在线下载与预下载

`run_adamms.sh` 已开启线上下载（不设置离线模式）：评测时若本地缓存缺失会自动走 `HF_ENDPOINT=https://hf-mirror.com` 补下。也可先预下载：

```bash
# 直连 hf-mirror（推荐先跑一次，约 2 分钟，命中缓存很快）
bash /root/autodl-fs/HYM/run/qwen2vl/preload_datasets.sh

# 需要走本机 clash 代理时（先在终端执行 proxy_on，或加 --proxy）
bash /root/autodl-fs/HYM/run/qwen2vl/preload_datasets.sh --proxy
```

`run_adamms.sh` 也支持 `--proxy`（等价于终端 `proxy_on`，代理 `127.0.0.1:7890`）；或先在终端 `proxy_on` 再运行，环境变量会自动继承。

### 运行

```bash
# 跑全部 5 个方法（推荐用 screen；脚本已按运行/方法/任务分文件写日志，不用 screen -L）
screen -S adamms
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh

# 若仍要 screen 录像，用每次运行独立的时间戳文件，不要共用同一个 screen.log
# screen -S adamms -L -Logfile /root/autodl-fs/results/adamms/logs/screen_$(date +%Y%m%d_%H%M%S).log \
#   bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh

# 只跑某个方法
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --only adamms
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --only ta_hyb   # 只跑用户方法 TA_hyb

# 强制重评（忽略已有结果，已评测过的任务也重跑）
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --force

# 保留权重
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --keep-weights

# 数据集下载走本机 clash 代理
bash /root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh --proxy
```

每个方法的流水线：合并（流式，约 1-3 分钟，内存峰值约 19GB）→ lmms-eval 8 数据集（~3-5 小时）→ 删除权重。若对应目录下 `model-00001-of-00005.safetensors` 已存在则跳过合并直接评测。`--only` 已修复可正常使用（仅允许 `adamms|task_arith|ties|dare_ties|dare_linear`）。可加 `--dry-run` 只检查参数/模型/磁盘后退出。若评测任务未产出结果，脚本会在线重试 3 次再离线兜底，仍有失败时保留合并权重便于重跑，并在结尾以退出码 1 标出。

**断点续跑 / 不重复评测**：脚本会先扫描 `lmms_eval_logs/<method>/*/*_results.json`，把 `results` 里已出现的 task 记下来；这些 `(方法, 任务)` 直接跳过并打印「已有评测结果，跳过」，只补跑缺的任务（重跑只花合并那 1-3 分钟 + 缺的任务时间）。要重评已完成的，加 `--force`（新结果会以新时间戳文件写在同目录，旧结果文件仍在）。

> 注意：旧目录 `/root/autodl-fs/results/adamms/adamms/lmms_eval_logs/` 里 03:xx–08:xx 那批结果（mmmu_val/mme/textvqa_val/ok_vqa_val2014/gqa）来自修 `create_soft_link` 之前的合并脚本，评测的其实是原始 Qwen2-VL，不是合并模型；只有 `20261229_160835_results.json`(mmmu_val) 和 `20261229_161339_results.json`(mme) 是修好之后的。新脚本不会去读旧路径，所以这些结果不会被误判为"已完成"；如需复用有效的那两个，把它们（连同 samples）移动到 `/root/autodl-fs/results/adamms/lmms_eval_logs/adamms/adamms-llava2qwen-alpha0.3/` 即可。

### 当前进度与已有结果位置（2026-12-31 更新）

- **已完成（8/8 数据集）**：`adamms`、`task_arith`、`ties`、`dare_ties`、`dare_linear`、`ta_hyb`
  - 结果位置：`/root/autodl-fs/results/adamms/lmms_eval_logs/{method}/{method}-llava2qwen-alpha0.3/`（ta_hyb 为 `ta_hyb/ta_hyb_r128_a0p5_ia0p3/`）
  - 各目录含 8 个 `*_results.json` 与对应 `*_samples_*.jsonl`；`ocrbench_results.txt` 在 `lmms_eval_logs/{method}/results/`，提交文件在 `submissions/`。
  - 这些 `(方法, 任务)` 再跑主脚本会自动跳过（打印「已有评测结果，跳过」）；`run_adamms.sh --only <method>` 只跑指定方法，不会重跑它们。
- **正在跑（后台队列，sequential）**：`svd` → `iso` → `wudi` → `wudi2`
  - 当前：`svd` 合并已完成（13:22，196 模块 / 16GB）；`mmmu_val` 已完成（`mmmu_acc=0.46444`）；`mme` 评测中（2374 条，约 56%）；之后依次 `iso`、`wudi`、`wudi2`。
  - 队列摘要日志：`/root/autodl-fs/results/adamms/logs/queue_g1_baselines.log`
  - 每次方法运行自己的目录：`/root/autodl-fs/results/adamms/logs/<时间戳>/`（`latest` 指向最近一次）；
    合并日志 `logs/latest/merge/{method}.log`，评测日志 `logs/latest/eval/{method}/{task}.attempt1.log`。
  - 已完成结果：`/root/autodl-fs/results/adamms/lmms_eval_logs/{svd,iso,wudi,wudi2}/`。
  - 实际耗时参考：`svd` 合并 196 模块约 14 分钟（RTX 4090），8 数据集评测约 5–7 小时；`iso` 合并约 10–15 分钟；`wudi`/`wudi2` 300 步优化约 20–60 分钟（视层尺寸）。

**日志实时写入**：`PYTHONUNBUFFERED=1` + `python3 -u`，合并/lmms-eval 的进度条与日志逐行落盘，不需要等进程结束；`run.log` 由脚本按行 `>>` 追加（不再用 `tee` 管道），也能实时看到。

### 查看进度

```bash
tail -f /root/autodl-fs/results/adamms/logs/latest/run.log   # 最近一次运行的脚本摘要
ls -t /root/autodl-fs/results/adamms/logs/ | head            # 历次运行目录（按时间戳）
tail -f /root/autodl-fs/results/adamms/logs/latest/eval/adamms/mmmu_val.attempt1.log  # 当前任务的实时输出
ls -t /root/autodl-fs/results/adamms/logs/latest/eval/adamms/ | head   # 本次已跑过哪些任务/尝试
tail -f /root/autodl-fs/results/adamms/logs/latest/merge/adamms.log    # 合并实时输出
screen -r adamms       # 进入会话
screen -ls             # 查看所有会话
```

---

## 五、输出目录结构

```
/root/autodl-tmp/                      # 合并产物（评测后删除）
  adamms-llava2qwen-alpha0.3/
  task_arith-llava2qwen-alpha0.3/
  ...
  Qwen2-VL-7B-Instruct/                # ta_hyb 的嵌套产物目录 (见 METHODS out_rel)
    ta_hyb_r128_a0p5_ia0p3/

/root/autodl-fs/results/adamms/
  lmms_eval_logs/                      # 评测结果 json / samples
    adamms/                            # 每个方法一个目录
      mmmu_val/
      mme/
      ...
    task_arith/
    ties/
    dare_ties/
    dare_linear/
  logs/
    latest -> 20261229_190530/         # 指向最近一次运行的软链
    20261229_190530/                   # 每次运行一个独立时间戳目录
      run.log                          # 脚本摘要（进度/告警/失败末尾片段），不含子进程刷屏
      merge/
        adamms.log                     # 每个方法一份完整合并日志
      eval/
        adamms/
          mmmu_val.attempt1.log        # 每个任务每次尝试一份完整日志（含 online 重试与 offline）
          mmmu_val.offline.log
          mme.attempt1.log
          ...
```

注意：历史旧日志仍在旧目录 `/root/autodl-fs/results/adamms/adamms/`（`run.log` / `screen.log`），新运行不再写入。

---

## 六、关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| α | 0.3 | 统一插值系数 (1–5 使用；ta_hyb 用自身 alpha=0.5) |
| K | 0.5 | TIES/DARE 保留比例 |
| tiesalpha | 0.3 | baseline 合并强度 |
| ta_hyb rank / alpha / interp_alpha | 128 / 0.5 / 0.3 | 用户方法 TA_hyb：rank=128、注入强度 alpha=0.5 为方法默认；interp_alpha=ia=0.3 对齐统一 α (自评最优 ia=0.1，见 `TA_HYB_* 变量`) |
| ta_hyb multiway_combine | `mean` | 流水线显式传 `--multiway-combine mean`（G1 无碰撞等价；G3 实验 mean 更高 420.27 vs 418.40；ta_hyb.py 自身默认仍为 output_sum） |
| svd / iso / wudi / wudi2 | α=0.3; wudi iter=300 lr=1e-5 (Adam); wudi2 iter=300 lr=1e-4 mom=0.9 (SGD) | `baseline_methods.py`，需要 Qwen2-7B anchor；wudi/wudi2 参数见 `WUDI_ITER_NUM/WUDI_LR/WUDI2_LR` |
| batch_size | 1 | 7B 模型 + 32GB 显存限制 |
| flash_attn | True | 已安装 (2.7.4.post1)，开启加速 |
| 评测框架 | lmms-eval | 全部 8 数据集统一 |

---

## 七、常见问题

### Q1: 为什么不用 VLMEvalKit？
统一用 lmms-eval 简化流程，避免 VLMEvalKit 的数据集下载 SSL 证书过期问题和逐条串行推理的额外开销。lmms-eval 支持全部 8 个数据集。

### Q2: 为什么 baseline 需要 Qwen2-7B？
Task Arithmetic / TIES / DARE 方法基于 task vector（θ_model - θ_base），需要 base 模型。AdaMMS 线性插值不需要。

### Q3: Stage B 搜索只针对 AdaMMS 吗？
是的，论文的无监督 α 搜索（Algorithm 1）只针对 AdaMMS 线性插值方法。baseline 方法用固定 α=0.3。
