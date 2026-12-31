#!/usr/bin/env python3
"""预下载 lmms-eval 8 个任务所需的数据集，并构建 arrow 缓存。

每个条目都严格对齐 lmms-eval 对应任务 yaml 里的
dataset_path / dataset_name / test_split。评测时 load_dataset 的参数与这里一致，
才能命中同一份缓存：

  mmmu_val        lmms-lab/MMMU          (default)                     validation
  mme             lmms-lab/MME          (default)                     全部 split
  mmstar          Lin-Chen/MMStar       (default)                     val       ← 原 seedbench, 已替换
  ocrbench        echo840/OCRBench      (default)                     test
  textvqa_val     lmms-lab/textvqa      (default)                     validation
  ok_vqa_val2014  lmms-lab/OK-VQA       (default)                     val2014   ← 不是 validation
  gqa             lmms-lab/GQA          testdev_balanced_instructions  testdev
  gqa (图片)      lmms-lab/GQA          testdev_balanced_images        testdev   ← 评测时按 imageId 取图
  vizwiz_vqa_val  lmms-lab/VizWiz-VQA   (default)                     val

注意：不要 `huggingface-cli download lmms-lab/GQA`，那会把全部 22 个 config 都拉下来。
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/autodl-fs/huggingface")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

_TOKEN_FILE = "/root/autodl-fs/huggingface/token"
if not os.environ.get("HF_TOKEN") and os.path.exists(_TOKEN_FILE):
    with open(_TOKEN_FILE) as f:
        os.environ["HF_TOKEN"] = f.read().strip()

from datasets import load_dataset  # noqa: E402  需在设置 HF_* 之后导入

# (任务名, HF 仓库, config 名称(None=default), split(None=全部), 任务 yaml 是否带 token: True)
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
RETRIES = 3


def now():
    return time.strftime("%H:%M:%S")


def load_one(repo, config, split, need_token):
    kwargs = {"token": True} if need_token else {}
    if config:
        return load_dataset(repo, config, split=split, **kwargs) if split else load_dataset(repo, config, **kwargs)
    return load_dataset(repo, split=split, **kwargs) if split else load_dataset(repo, **kwargs)


def describe(ds):
    if hasattr(ds, "__len__"):
        return f"{len(ds)} 条"
    return ", ".join(f"{k}={len(v)}" for k, v in ds.items())


def main():
    token = os.environ.get("HF_TOKEN", "")
    print(f"[{now()}] HF_ENDPOINT={os.environ['HF_ENDPOINT']}  HF_HOME={os.environ['HF_HOME']}")
    print(f"[{now()}] 代理: {os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY') or '未设置(直连镜像)'}")
    print(f"[{now()}] HF_TOKEN: {'已设置' if token else '未设置 (MME/SEED/OCR/GQA 需要 token)'}")

    results = []
    total = len(DATASETS)
    for i, (task, repo, config, split, need_token) in enumerate(DATASETS, 1):
        label = repo + (f" [{config}]" if config else "") + (f" ({split})" if split else "")
        print(f"\n[{now()}] ({i}/{total}) 预下载 {label}  ← 任务 {task}")
        ds, err, elapsed = None, None, 0.0
        for attempt in range(1, RETRIES + 1):
            try:
                t0 = time.time()
                ds = load_one(repo, config, split, need_token)
                elapsed = time.time() - t0
                break
            except Exception as e:  # 网络抖动时重试
                err = e
                print(f"  ⚠️  第 {attempt}/{RETRIES} 次失败: {str(e)[:300]}")
                time.sleep(5 * attempt)
        if ds is None:
            print(f"  ❌ 失败: {str(err)[:300]}")
            results.append((task, label, False, "-"))
            continue
        desc = describe(ds)
        print(f"  ✅ 完成: {desc}  ({elapsed:.0f}s)")
        results.append((task, label, True, desc))

    print(f"\n[{now()}] ================= 汇总 =================")
    failed = 0
    for task, label, ok, desc in results:
        print(f"  {'✅' if ok else '❌'} {task:16s} {label:62s} {desc}")
        failed += 0 if ok else 1
    print(f"[{now()}] {'全部完成' if failed == 0 else f'有 {failed} 项失败，检查网络/token 后重跑'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
