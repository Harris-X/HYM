# LLaVA-v1.5-7B into mPLUG-Owl2-7B: 线性插值 (AdaMMS) 合并脚本
# G3 模型对: host/输出骨架 = mPLUG-Owl2-llama2-7b, donor = llava-v1.5-7b
#
# 语义与旧版 llava2mplugowl.py (--interpolation) 一致:
#   对 need_merge 的 key (llm layers / embed_tokens / lm_head / model.norm):
#       W* = (1 - alpha) * W_mplug + alpha * W_llava
#   mplug 的 multiway.0 / multiway.1 分支都映射到 llava 同名 key；
#   vision / visual_abstractor / rotary_emb.inv_freq 等保留 host (mplug) 原值。
#   --noLN 时 layernorm (input/post_attention_layernorm, model.norm) 保留 host。
#
# 流式/惰性 I/O (2026-12-31):
#   输入 .bin 分片通过 lazy_weights.LazyCheckpoint 按 key 惰性读取 (shard LRU 缓存，
#   默认 2GB 上限，峰值≈最大单个 shard)，按 mplug 的 33 个输出 shard 顺序边算边写，
#   不再把 llava (13.5GB) + mplug (15.5GB) 整份读入内存。
#   输出保持 mplug 原格式: pytorch_model-X-of-33.bin + 软链 side files。

import os
import os.path as osp
import json
import time
import argparse

import torch

from lazy_weights import LazyCheckpoint, ordered_shards, strip_multiway_segment

DEFAULT_LLAVA_PATH = os.environ.get(
    "LLAVA_V15_PATH",
    os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/llava-v1.5-7b"),
)
DEFAULT_MPLUG_PATH = os.environ.get(
    "MPLUG_OWL2_PATH",
    os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/mplug-owl2-llama2-7b"),
)

OUTPUT_PATH = "adamms-llava2mplug"


def need_merge(name: str) -> bool:
    if name in ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]:
        return True
    if name.startswith("model.layers."):
        if name.endswith(".self_attn.rotary_emb.inv_freq"):
            return False
        return True
    return False


def is_layernorm(name: str) -> bool:
    return "layernorm" in name or name == "model.norm.weight"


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


def mplug2llava(key: str) -> str:
    """去掉 multiway.0./1. 段，对齐到 llava 普通权重名。"""
    return strip_multiway_segment(key)


def convert(args):
    global OUTPUT_PATH
    alpha = args.alpha
    interpolate = bool(args.interpolation)
    if args.output is not None:
        OUTPUT_PATH = args.output
    else:
        OUTPUT_PATH = os.path.expanduser(f"~/autodl-tmp/adamms-llava2mplug-alpha{alpha}")
    print(f"Merging output path: {OUTPUT_PATH}")
    print(f"alpha={alpha} interpolation={interpolate} noLN={args.noLN}")

    mplug_path = args.base_mplug or DEFAULT_MPLUG_PATH
    llava_path = args.base_llava or DEFAULT_LLAVA_PATH
    t0 = time.time()
    print("Opening lazy checkpoints (no full-model RAM load)...")
    cache_bytes = int(getattr(args, "bin_cache_gb", 2.0) * 1024 ** 3)
    host = LazyCheckpoint(mplug_path, max_cache_bytes=cache_bytes)
    donor = LazyCheckpoint(llava_path, max_cache_bytes=cache_bytes)

    # 预检查 key 覆盖 (只查 weight_map, 不触发权重读取)
    merge_keys = [k for k in host.keys() if need_merge(k)]
    missing = [k for k in merge_keys if mplug2llava(k) not in donor]
    if missing:
        raise KeyError(f"LLaVA/mPLUG key mismatch: missing={missing[:5]}")
    print(f"Merge scope: {len(merge_keys)} keys (multiway branches included)")

    # 按 host shard (数字序 1..33) 输出，保证输入 shard 访问顺序
    shard_to_keys = {}
    for k, sh in host.weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    n_written = 0
    for shard in ordered_shards(host.weight_map):
        out_state = {}
        for key in shard_to_keys.get(shard, []):
            W_h = host.get(key)
            if interpolate and need_merge(key) and not (args.noLN and is_layernorm(key)):
                W_l = donor.get(mplug2llava(key))
                if tuple(W_h.shape) != tuple(W_l.shape):
                    raise ValueError(f"shape mismatch {key}: {tuple(W_h.shape)} vs {tuple(W_l.shape)}")
                if W_h.ndim == 0:
                    out_state[key] = W_h
                else:
                    merged = (1.0 - alpha) * W_h.float() + alpha * W_l.float()
                    out_state[key] = merged.to(W_h.dtype)
            else:
                out_state[key] = W_h
        out_path = osp.join(OUTPUT_PATH, shard)
        if os.path.lexists(out_path):
            os.remove(out_path)
        torch.save(out_state, out_path)
        n_written += 1
        del out_state
        host.close_shard(shard)
        print(f"  ... shard {n_written}/{len(shard_to_keys)} written: {shard}", flush=True)

    create_soft_link(mplug_path, OUTPUT_PATH)

    meta = {
        "method": "adamms",
        "host_model": mplug_path,
        "donor_model": llava_path,
        "alpha": alpha,
        "interpolation": interpolate,
        "noLN": bool(args.noLN),
        "n_mergeable_keys": len(merge_keys),
        "n_shards_written": n_written,
        "io_mode": "lazy-shard",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(osp.join(OUTPUT_PATH, "merge_meta_adamms.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    host.close()
    donor.close()
    print(f"Convert Done. ({meta['elapsed_sec']}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None, help="Output checkpoint path")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--interpolation", action="store_true")
    parser.add_argument("--noLN", action="store_true")
    parser.add_argument("--base", type=str, default=None, help="(保留兼容参数, 未使用)")
    parser.add_argument("--base-mplug", type=str, default=None)
    parser.add_argument("--base-llava", type=str, default=None)
    parser.add_argument("--bin-cache-gb", type=float, default=2.0,
                        help=".bin shard LRU 缓存上限 GiB (默认 2; 最大单 shard 总会驻留)")

    args = parser.parse_args()
    print(args)
    convert(args)
