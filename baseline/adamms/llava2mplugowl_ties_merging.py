# LLaVA-v1.5-7B into mPLUG-Owl2-7B: Task Arithmetic / TIES / DARE 合并脚本
# G3 模型对:
#   base/anchor = Llama-2-7b-hf (task vector 零点)
#   host        = mPLUG-Owl2-llama2-7b (输出骨架, 含 k/v/layernorm multiway.0/1 分支)
#   donor       = LLaVA-v1.5-7b
#
# 语义与旧版 llava2mplugowl_ties_merging.py 一致:
#   need_merge: lm_head / embed_tokens / model.norm / transformer 层所有权重
#               (除 rotary_emb.inv_freq); vision/visual_abstractor 保留 host。
#   mplug 每个 key 通过去掉 multiway.* 段映射到 llava/llama2 同名 key;
#   task vector = model[key] - base[mapped_key],
#   W* = base[mapped_key] + merge(tv_host, tv_donor)。
#
# 流式/惰性 I/O (2026-12-31):
#   lazy_weights.LazyCheckpoint 按 key 惰性读 .bin 分片 (host LRU 2GB, donor LRU 16GB;
#   Llama-2 safetensors 走 mmap)，keys 按 host shard (1..33, 层序) 顺序传入
#   ties_merging (新增 keys_order 参数，避免分层 shard 反复换入换出)，按 host 33 个
#   shard 逐个写出 .bin，不再整份加载 ~40GB 权重 + 任务向量字典。

import os
import os.path as osp
import json
import time
import argparse

import torch

try:
    from ties_merging import do_merging, do_merging_strategy
except Exception:
    do_merging = None
    do_merging_strategy = None

from lazy_weights import LazyCheckpoint, ordered_shards, strip_multiway_segment

DEFAULT_LLAVA_PATH = os.environ.get(
    "LLAVA_V15_PATH",
    os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b"),
)
DEFAULT_MPLUG_PATH = os.environ.get(
    "MPLUG_OWL2_PATH",
    os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b"),
)
DEFAULT_LLAMA2_PATH = os.environ.get(
    "LLAMA2_PATH",
    os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/Llama-2-7b-hf"),
)

OUTPUT_PATH = "converted-llava2mplug"


def need_merge(name: str) -> bool:
    if name in ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]:
        return True
    if name.startswith("model.layers."):
        if name.endswith(".self_attn.rotary_emb.inv_freq"):
            return False
        return True
    return False


def mplug2llava(key: str) -> str:
    return strip_multiway_segment(key)


def create_soft_link(source_path, link_path):
    if not os.path.exists(source_path):
        print(f"Error: Source path '{source_path}' does not exist.")
        return
    os.makedirs(link_path, exist_ok=True)
    for item in os.listdir(source_path):
        source_item = os.path.join(source_path, item)
        link_item = os.path.join(link_path, item)
        if item.endswith((".bin", ".safetensors")):
            continue
        if os.path.isfile(source_item):
            if os.path.lexists(link_item):
                continue
            try:
                os.symlink(source_item, link_item)
            except OSError as e:
                print(f"Error creating soft link for '{item}': {e}")
        elif os.path.isdir(source_item):
            continue


class MappedTaskVector:
    """惰性 task vector: model[model_map(key)] - base[base_map(key)]。"""

    def __init__(self, model, base, keys, model_map, base_map):
        self._model = model
        self._base = base
        self._keys = list(keys)
        self._keyset = set(self._keys)
        self._model_map = model_map
        self._base_map = base_map

    def keys(self):
        return self._keys

    def __contains__(self, key):
        return key in self._keyset

    def __getitem__(self, key):
        return (
            self._model.get(self._model_map(key)).float()
            - self._base.get(self._base_map(key)).float()
        )


def ordered_host_keys(host: LazyCheckpoint):
    """按 host shard 数字顺序输出 key 列表 (保证访问本地 shard 顺序、减少换入换出)。"""
    by_shard = {}
    for k, sh in host.weight_map.items():
        by_shard.setdefault(sh, []).append(k)
    keys = []
    for sh in ordered_shards(host.weight_map):
        keys.extend(by_shard.get(sh, []))
    return keys


def convert(args):
    global OUTPUT_PATH
    alpha = args.alpha
    if args.output is not None:
        OUTPUT_PATH = args.output
    else:
        OUTPUT_PATH = os.path.expanduser(
            f"~/autodl-tmp/{args.strategy}-llava2mplug-alpha{alpha}"
        )
    print(f"Merging output path: {OUTPUT_PATH}")

    if do_merging is None:
        raise RuntimeError("ties_merging.py not found, couldn't perform merging.")

    mplug_path = args.base_mplug or DEFAULT_MPLUG_PATH
    llava_path = args.base_llava or DEFAULT_LLAVA_PATH
    llama2_path = args.base_llama2 or DEFAULT_LLAMA2_PATH
    t0 = time.time()

    cache_host = int(args.host_cache_gb * 1024 ** 3)
    cache_donor = int(args.donor_cache_gb * 1024 ** 3)
    host = LazyCheckpoint(mplug_path, max_cache_bytes=cache_host)
    donor = LazyCheckpoint(llava_path, max_cache_bytes=cache_donor)
    base = LazyCheckpoint(llama2_path, max_cache_bytes=int(2 * 1024 ** 3))

    all_host_keys = ordered_host_keys(host)
    merge_keys = [k for k in all_host_keys if need_merge(k)]
    missing_donor = [k for k in merge_keys if mplug2llava(k) not in donor]
    missing_base = [k for k in merge_keys if mplug2llava(k) not in base]
    if missing_donor or missing_base:
        raise KeyError(
            f"Missing keys: in llava={missing_donor[:5]}, in llama2={missing_base[:5]}"
        )
    print(
        f"Merging {len(merge_keys)} keys with strategy={args.strategy} "
        f"K={args.K} tiesalpha={args.tiesalpha} (lazy shard loading)...",
        flush=True,
    )

    host_tv = MappedTaskVector(host, base, merge_keys, lambda k: k, mplug2llava)
    donor_tv = MappedTaskVector(donor, base, merge_keys, mplug2llava, mplug2llava)

    # 与旧版顺序一致: [donor(llava), host(mplug)]
    checks = [donor_tv, host_tv]
    if args.strategy == "ties":
        merged = do_merging(
            checks, merge_func="dis-sum", K=args.K, alpha=args.tiesalpha,
            keys_order=merge_keys,
        )
    else:
        merged = do_merging_strategy(
            checks, args.strategy, K=args.K, alpha=args.tiesalpha,
            keys_order=merge_keys,
        )

    print("Saving (streaming host shards)...", flush=True)
    by_shard = {}
    for k, sh in host.weight_map.items():
        by_shard.setdefault(sh, []).append(k)
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    n_written = 0
    for shard in ordered_shards(host.weight_map):
        out_state = {}
        for key in by_shard.get(shard, []):
            W_h = host.get(key)  # host dtype
            if key in merged:
                tv = merged.pop(key)
                W_base = base.get(mplug2llava(key))
                W_new = (tv.float() + W_base.float()).to(W_h.dtype)
                out_state[key] = W_new
            else:
                out_state[key] = W_h
        out_path = osp.join(OUTPUT_PATH, shard)
        if os.path.lexists(out_path):
            os.remove(out_path)
        torch.save(out_state, out_path)
        n_written += 1
        del out_state
        host.close_shard(shard)
        print(f"  ... shard {n_written}/{len(by_shard)} written: {shard}", flush=True)

    create_soft_link(mplug_path, OUTPUT_PATH)

    meta = {
        "method": args.strategy,
        "host_model": mplug_path,
        "donor_model": llava_path,
        "anchor_model": llama2_path,
        "alpha": alpha,
        "K": args.K,
        "tiesalpha": args.tiesalpha,
        "n_mergeable_keys": len(merge_keys),
        "n_shards_written": n_written,
        "io_mode": "lazy-shard",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(osp.join(OUTPUT_PATH, f"merge_meta_{args.strategy}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    host.close()
    donor.close()
    base.close()
    print(f"Convert Done. ({meta['elapsed_sec']}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--interpolation", action="store_true")
    parser.add_argument("--noLN", action="store_true")
    parser.add_argument("--strategy", type=str, default="task_arithmetic")
    parser.add_argument("-K", type=float, default=0.5)
    parser.add_argument("--tiesalpha", type=float, default=0.5)
    parser.add_argument("--base", type=str, default=None)
    parser.add_argument("--base-mplug", type=str, default=None)
    parser.add_argument("--base-llava", type=str, default=None)
    parser.add_argument("--base-llama2", type=str, default=None)
    parser.add_argument("--host-cache-gb", type=float, default=2.0)
    parser.add_argument("--donor-cache-gb", type=float, default=16.0)

    args = parser.parse_args()
    print(args)
    convert(args)
