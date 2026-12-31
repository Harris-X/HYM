#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""惰性权重读取器 (safetensors mmap / PyTorch .bin 分片 LRU)。

用途: G3 模型对 (LLaVA-v1.5-7B -> mPLUG-Owl2-7B) 的输入权重都是 .bin 分片。
旧脚本用 torch.load 一次性加载 2~3 个模型全部权重 (~40GB+)，合并时还要再建
task vector 字典，内存占用很高。本模块按 key 惰性读取:

  * safetensors: 直接 mmap (safe_open)，不占匿名内存；
  * pytorch .bin: 按 shard 惰性加载，并维护一个有字节上限的 LRU shard 缓存
    (默认 2GB，至少保留刚用到的单个 shard)，访问顺序按 host shard 顺序推进时
    每个 shard 只加载一次。单个 shard 大于上限时也允许加载 (峰值 = 最大 shard)。

支持目录内:
  model.safetensors.index.json + shards
  model.safetensors (单文件)
  pytorch_model.bin.index.json + shards
  pytorch_model.bin (单文件)
"""
from __future__ import annotations

import json
import os
import os.path as osp
from collections import OrderedDict
from typing import Dict, List, Optional

import torch
from safetensors import safe_open

DEFAULT_BIN_CACHE_BYTES = 2 * 1024 ** 3  # 2 GiB


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


class LazyCheckpoint:
    """只读、按 key 惰性取张量的 checkpoint 视图。"""

    def __init__(self, base_path: str, max_cache_bytes: int = DEFAULT_BIN_CACHE_BYTES):
        self.base_path = base_path
        self.max_cache_bytes = int(max_cache_bytes)
        self._st_handles: Dict[str, object] = {}
        self._bin_cache: "OrderedDict[str, Dict[str, torch.Tensor]]" = OrderedDict()
        self._bin_sizes: Dict[str, int] = {}
        self._bin_cache_bytes = 0
        self.weight_map: Dict[str, str] = {}
        self.fmt = self._detect_format()

    def _detect_format(self) -> str:
        st_idx = osp.join(self.base_path, "model.safetensors.index.json")
        st_single = osp.join(self.base_path, "model.safetensors")
        pt_idx = osp.join(self.base_path, "pytorch_model.bin.index.json")
        pt_single = osp.join(self.base_path, "pytorch_model.bin")

        if osp.exists(st_idx):
            self.weight_map = self._load_index(st_idx)
            return "safetensors"
        if osp.exists(st_single):
            with safe_open(st_single, framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
            return "safetensors"
        if osp.exists(pt_idx):
            self.weight_map = self._load_index(pt_idx)
            return "bin"
        if osp.exists(pt_single):
            # 单文件 .bin 需要先加载一次才能知道 key 列表 (随后走 LRU 缓存)
            state = self._torch_load(pt_single)
            if not isinstance(state, dict):
                raise ValueError(f"未识别的权重文件格式: {pt_single}")
            self._bin_cache["pytorch_model.bin"] = state
            self._bin_sizes["pytorch_model.bin"] = sum(
                _tensor_bytes(v) for v in state.values() if torch.is_tensor(v)
            )
            self._bin_cache_bytes = self._bin_sizes["pytorch_model.bin"]
            self.weight_map = {k: "pytorch_model.bin" for k in state.keys()}
            return "bin"
        raise FileNotFoundError(
            f"{self.base_path} 中没有找到 model.safetensors(.index.json) 或 "
            f"pytorch_model.bin(.index.json)"
        )

    @staticmethod
    def _load_index(path: str) -> Dict[str, str]:
        with open(path, "r", encoding="utf-8") as f:
            return dict(json.load(f)["weight_map"])

    @staticmethod
    def _torch_load(path: str):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def _load_bin_shard(self, shard: str) -> Dict[str, torch.Tensor]:
        state = self._bin_cache.get(shard)
        if state is not None:
            self._bin_cache.move_to_end(shard)
            return state
        path = osp.join(self.base_path, shard)
        state = self._torch_load(path)
        if not isinstance(state, dict):
            raise ValueError(f"未识别的分片格式: {path}")
        size = sum(_tensor_bytes(v) for v in state.values() if torch.is_tensor(v))
        # 淘汰最久未用的 shard，给新 shard 腾空间 (至少允许单 shard 超限驻留)
        while self._bin_cache and self._bin_cache_bytes + size > self.max_cache_bytes:
            old, _ = self._bin_cache.popitem(last=False)
            self._bin_cache_bytes -= self._bin_sizes.pop(old, 0)
        self._bin_cache[shard] = state
        self._bin_sizes[shard] = size
        self._bin_cache_bytes += size
        return state

    def _st_handle(self, shard: str):
        h = self._st_handles.get(shard)
        if h is None:
            h = safe_open(osp.join(self.base_path, shard), framework="pt", device="cpu")
            self._st_handles[shard] = h
        return h

    # ---- 公共接口 (兼容旧 LazySafetensorsCheckpoint) ----
    def keys(self) -> List[str]:
        return list(self.weight_map.keys())

    def __contains__(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if self.fmt == "safetensors":
            return self._st_handle(shard).get_tensor(key)
        return self._load_bin_shard(shard)[key]

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.get(key)

    def close_shard(self, shard: str) -> None:
        self._st_handles.pop(shard, None)
        state = self._bin_cache.pop(shard, None)
        if state is not None:
            self._bin_sizes.pop(shard, None)
            del state
            self._bin_cache_bytes = sum(self._bin_sizes.values())

    def clear_bin_cache(self) -> None:
        self._bin_cache.clear()
        self._bin_sizes.clear()
        self._bin_cache_bytes = 0

    def close(self) -> None:
        self._st_handles.clear()
        self.clear_bin_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def shard_sort_key(name: str):
    """按文件名中第一个数字排 shard: pytorch_model-1..33 / model-00001..00005 顺序遍历。"""
    import re

    nums = re.findall(r"(\d+)", osp.basename(name))
    return (int(nums[0]) if nums else -1, name)


def ordered_shards(weight_map: Dict[str, str]) -> List[str]:
    seen = []
    for sh in weight_map.values():
        if sh not in seen:
            seen.append(sh)
    return sorted(seen, key=shard_sort_key)


def strip_multiway_segment(name: str) -> str:
    if ".multiway." not in name:
        return name
    parts, out, skip = name.split("."), [], False
    for part in parts:
        if skip:
            skip = False
            continue
        if part == "multiway":
            skip = True
            continue
        out.append(part)
    return ".".join(out)
