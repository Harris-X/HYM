# lmms-eval `build_all_requests` 流式化改动说明（修 seedbench 爆内存/卡死）

> 日期：2026-12-29
> 目的：修掉评测 `seedbench` 时在 `Building contexts for seedbench on rank 0...` 卡住 1.5~2 小时后被 OOM `Killed` 的问题
> **后续变更**：2026-12-29 晚，评测流水线已把 `seedbench` 替换为 `mmstar`（SEED-Bench 太大、batch=1 推理约 14 小时，见 `RUN_ADAMMS.md` §二）。本补丁与任务无关、对图像多的任务通用（MMStar 也受益），**保留不撤**。
> 改动仓库：`/root/autodl-fs/lmms-eval`（环境里 editable 安装，`__editable__.lmms_eval-0.2.3.pth` 指向 `/autodl-fs/data/lmms-eval/lmms_eval`）
> 基线提交：`f0b6a8ea`（`[Model] support Qwen2 VL (#268)`，改动前 `git status` 干净）
> 改动文件：仅 `lmms_eval/api/task.py`（+15 / -3 行）

---

## 1. 结论摘要

- 问题不在日志、不在 `screen`，也不在模型权重/合并脚本：是评测框架 `lmms_eval/api/task.py` 的 `Task.build_all_requests()` 里 `doc_id_docs = list(self.doc_iterator(...))` 把整个 split 的所有样本**一次性物化进内存**，而遍历 HF Dataset 时 `image` 列会被解码成 PIL 对象并全部驻留，直到上下文构建循环结束。
- `SEED-Bench` 的 `image` 列是 `Sequence(Image)`（含视频多帧），数据量最大：**17,990 行 / 44,289 张图或帧**（其中 3,757 行是视频样本，每行最多 8 帧），arrow 缓存 26GB。实测解码 1 个 shard（1,782 行）峰值 RSS 就 9.68GB，按规模外推全量约 90~110GB，超过容器 cgroup 内存上限（当时 `memory.max` ≈ 98.8GB / 约 92GiB，`free` 显示的 1TB 是宿主机）→ 长时间高 CPU 解码后撞顶被 `Killed`（run.log:1014，05:17→07:01），另一次在 16:55 卡在同一行 1h46m 无任何进度输出（tqdm 进度条都打不出来，因为还没进入 `for` 循环）。
- 改动：`build_all_requests()` 改为**惰性流式迭代** `doc_iterator()`，逐条取 doc 构建 Instance，用完即释放；tqdm 的 `total` 改为用 `len(self.eval_docs)` 直接算，不物化样本。语义（实例数量、`limit`/`rank`/`world_size` 切片、`cache_requests`、Instance 内容）完全不变。
- 效果：seedbench 构建上下文时**匿名内存峰值从约 90~100GB 降到 ~0.75GB**（实测见 §5；`VmRSS` 仍会看到 ~26GB，那是 mmap 的 26GB arrow 文件页/可回收 page cache，不是泄漏）。

---

## 2. 证据链

1. **日志现象**（`/root/autodl-fs/results/adamms/adamms/run.log`）
   - 05:17:37 `Building contexts for seedbench on rank 0...` → 无进度条 → 07:01:50 前出现 `Killed python3 -m lmms_eval`（run.log:1012-1014）。
   - 16:55:13 同样停在 `Building contexts for seedbench on rank 0...`，到 18:41 手动 Ctrl-C 都没动（run.log:1703 附近）。
   - 同批次其它任务都正常推进：mme 2,374 行、textvqa_val 5,000 行、ok_vqa_val2014 5,046 行、vizwiz_vqa_val 4,319 行、gqa 12,578 行（GQA 的 instructions split 不嵌图，图按 imageId 另取）都能过，只有 seedbench 是嵌图且行数最多。
2. **框架代码**（`lmms_eval/api/task.py:436`，改前）
   ```python
   doc_id_docs = list(self.doc_iterator(rank=rank, limit=limit, world_size=world_size))
   num_docs = len(doc_id_docs)
   for doc_id, doc in tqdm(doc_id_docs, total=num_docs):
   ```
   `doc_iterator()` = `islice(enumerate(self.eval_docs), rank, limit, world_size)` 本身是惰性的，但 `list(...)` 强制物化；对 `datasets.Dataset` 做 `enumerate` 会逐行 `__getitem__` 并解码 image 列，于是全 split 的 PIL 图像同时活在 `doc_id_docs` 里。构建出的 `Instance.arguments` 只存 `ctx`、`doc_id` 和 `doc_to_visual` 可调用对象（task.py:1337/1382），不存图像，所以物化本没必要。
3. **数据集规模**（读本地 arrow 元数据统计，不解码图片）
   - `lmms-lab/SEED-Bench` / `default` / `0.0.0` / 31 个 shard，26GB；`image: Sequence(feature=Image(decode=True))`
   - 行数 17,990，`data_type`：image 14,233 / video 3,757；总图像/帧数 44,289，单行最多 8 帧。
4. **直接实测**（同一环境）
   - 改前等价写法 `docs = list(enumerate(Dataset.from_file(shard0)))`：1,782 行耗时 35.6s，`maxrss` 9,680 MiB（shard0 仅 478MB，低于均值，外推更保守）。
   - cgroup：`/sys/fs/cgroup/memory.max` ≈ 92~96GiB（两次会话分别记录 98784247808 与 103079215104），且 page cache 计入；`cpu.max` = 20 核。
5. **推理阶段不受影响**：`lmms_eval/models/qwen2_vl.py:155` 是 `doc_to_visual[0](self.task_dict[task][split][ids])`，按 `doc_id` 现场取单条 doc 再解码，`batch_size=1`，与构建上下文无关。

---

## 3. 改动内容

`/root/autodl-fs/lmms-eval/lmms_eval/api/task.py`，`Task.build_all_requests()`：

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

要点：
- 不再 `list(...)`；`doc` 每轮只活一条，循环体结束后自动释放。
- tqdm 的 `total` 用 `len(self.eval_docs)` 纯计数（O(1)，不触发图片解码）+ 与 `islice(raw_iterator, rank, stop, world_size)` 一致的切片数公式：`stop = min(limit, n_total)`，`count = ceil((stop - rank) / world_size)`。
- 对没有 `__len__` 的 `eval_docs`（如 list 或自定义 `__len__` 缺失）自动退化为 `total=None`；`limit` 为负（lmms-eval 里负数有特殊语义）时也退化为 `total=None`，交给 `islice` 原来的行为。
- 没有改 `cache_requests` 分支、`keep_in_memory`/数据集结构、Instance arguments 结构、`doc_iterator`/`create_iterator` 本身。

---

## 4. 兼容性与回滚

- 只影响 `Task.build_all_requests` 的遍历方式与 tqdm 总数显示，对任意任务/模型通用，不需要改 `run_adamms.sh` 调用方式。
- 回滚：`cd /root/autodl-fs/lmms-eval && git checkout -- lmms_eval/api/task.py`。
- 注意：lmms-eval 源码是共享目录（`/autodl-fs/data/lmms-eval` → `/root/autodl-fs/lmms-eval`），其它环境/实验若也用这份 editable 安装会一并生效。

---

## 5. 验证

环境：`/root/autodl-fs/envs/qwen2vl-merge/bin/python`，`cd /root/autodl-fs/lmms-eval`，用 `TaskManager` 加载 `seedbench` 任务后直接调用 `build_all_requests(rank=0, world_size=1)`，后台线程每 2s 采 `/proc/self/status` 的 `VmRSS` 记峰值。

| 验证 | 命令/参数 | 结果 |
|---|---|---|
| 语法/导入 | `python -c "import lmms_eval.api.task"` | 通过 |
| 小样本正确性 | `build_all_requests(limit=50)` | `instances=50`，耗时 1.0s，峰值 RSS 731MiB，进度条 `0/50 → 50/50`（total 正确） |
| 全量 | `build_all_requests(limit=None)` | `instances=17990`（17,990 行全覆盖，无丢弃），耗时 778s（约 13min），`VmRSS` 峰值 26.7GiB |

全量实测补充（`/proc/<pid>/smaps_rollup`，跑到 16,905/17,990 时采样）：

```
Rss:        25,650,856 kB
Anonymous:     750,540 kB   ← 真正的进程私有内存(不可回收), 全程基本持平
Pss_File:   24,769,235 kB   ← datasets 对 31 个 arrow shard 做的 mmap, 读过的文件页(page cache)
```

- **匿名内存只有 ~0.75GB**（改动前为几十~上百 GB 的 PIL 图像对象，且不可回收 → OOM `Killed`）。
- `VmRSS` 里的 25GB 是 `datasets` mmap 的 26GB arrow 文件页（`RssFile`，干净可回收 page cache），内存紧张时内核直接回收，不会触发 OOM；面板上仍可能显示 "内存占用很高"，属正常现象。
- 耗时 778s（约 13min）里绝大部分是逐张解码 44,289 张图/帧 + 从 AutoFS 读 26GB arrow，CPU 单核忙；这段时间 tqdm 进度条会实时刷出（`python3 -u`），不再像改动前那样一行都不出。
- 注意：本次验证脚本以 `--log_samples` 之外的最小调用验证了 `build_all_requests` 本身，进度条数 `17990/17990` 与 `len(eval_docs)` 一致，说明 §3 的 `total` 计算与 `limit/rank/world_size` 切片语义没变。

---

## 6. 相关改动（不是本次 lmms-eval 改动，但同批次一起做了）

`/root/autodl-fs/HYM/run/qwen2vl/run_adamms.sh` + `RUN_ADAMMS.md`：

- **日志分文件**：不再全部追加到同一个 `run.log` / `screen.log`，改为每次运行一个时间戳目录 `/root/autodl-fs/results/adamms/logs/<YYYYmmdd_HHMMSS>/`（`latest` 软链），合并日志 `merge/{method}.log`、评测日志 `eval/{method}/{task}.attemptN.log` 各自独立；`--dry-run` 不再落盘。
- **日志实时写入**：`run.log` 改成脚本按行 `>>` 追加（去掉 `exec > >(tee -a ...)`，避免 tee 的 stdio 块缓冲）；子进程加 `PYTHONUNBUFFERED=1` 和 `python3 -u`，合并/lmms-eval 的进度与 tqdm 实时落盘，可边跑边 `tail -f`。
- **断点续跑**：扫描 `lmms_eval_logs/<method>/*/*_results.json` 里已有的 task，已评测的 `(方法, 任务)` 自动跳过，只补跑缺的；加 `--force` 强制重评。
- 结果目录按需求改为 `/root/autodl-fs/results/adamms`（旧结果仍在 `results/adamms/adamms/`，不会被当成"已完成"）。

详见 `RUN_ADAMMS.md` 的「运行」「查看进度」「输出目录结构」三节。
