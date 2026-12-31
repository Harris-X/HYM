#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TA_hyb —— RAPT V0.3 当前确认最优配置的单文件、无外部模块依赖实现。

方法定义（对每个语言侧线性模块, 2D 权重）:
    τ_A = W_A - W_0                         host 任务向量
    τ_B = W_B - W_0                         donor 任务向量
    (U_A, S_A, Vh_A) = SVD_r(τ_A)           host 侧只用于对齐度
    (U_B, S_B, Vh_B) = SVD_r(τ_B)           donor 任务基 (注入基)
    c   = ||U_A^T orth(U_B) - I||_F^2 / r   闭式结构失配 (identity mapping, 不需要 OT)
    λ   = 1 / (1 + c)                       APT 标量可靠性门 (逐模块)
    h   = diag(U_B^T (W_B - W_A) Vh_B^T)    task_delta 盈余 (长度 r)
    d   = [h]_+                             非负截断 (ReLU)
    Δ   = alpha * λ * (U_B ⊙ d) Vh_B        donor 任务基中的正对角注入
    W*  = (1 - ia) * W_A + ia * W_B + Δ     ia = interp_alpha

默认超参数即 Group1 已确认配方:
    rank=128, alpha=0.5, interp_alpha=0.1, target=task_delta, gate=apt,
    mode=hybrid, injection=diag, identity_mapping=True, inject_budget=raw。

聚合约定:
  * 只合并 transformer 语言层的线性权重 (2D); 1D bias / norm / rotary_emb 保留 host 值;
    缺失模块或形状不匹配的模块保留 host 值, 并在统计中计数;
  * 计算全程 fp32, 最终按 host dtype 写回;
  * I/O (2026-12-30 流式化): 三个模型均为 safetensors 时默认按 shard 流式处理——
    用 mmap 惰性读取当前 key 的张量、逐 shard 写出合并结果, 不再把 3 份权重
    (约 46GB) 整份读进 CPU 内存 (峰值匿名内存从 ~50GB 降到约 1 个输出 shard,
    ~3-4GB); 与旧的全量加载逐 key 数值完全一致。若输入含 pytorch_model.bin
    格式则自动回退旧的全量加载路径; 也可用 --legacy-io 强制旧路径对比/调试。
  * 若 donor 存在 multiway 碰撞 (同一规范键下有多个分支, 如 mPLUG-Owl2 的 k/v),
    --multiway-combine output_sum (默认): 每个分支独立走完整流水线, Δ 相加,
      插值项 W_B 取分支均值;
    --multiway-combine mean: 分支先平均成单一 W_B, 再走单分支流水线
      (与 AdaMMS combine_multiway(mode=mean) 同口径);
  * --conflict-filter / --ortho-scale 为规划中的可选消融开关, 默认关闭, 不影响配方。

用法示例:
    python ta_hyb.py \
        --anchor-model  downloaded_models/Qwen2-7B \
        --host-model    downloaded_models/Qwen2-VL-7B-Instruct \
        --donor-model   downloaded_models/llava-onevision-qwen2-7b-si-hf \
        --output-dir    output
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import shutil
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import safetensors.torch
import torch
from safetensors import safe_open

try:  # 可选的进度条 / 内存统计 (Windows 无 resource 模块)
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

try:
    import resource
except Exception:  # pragma: no cover
    resource = None

EPS = 1e-8


# ---------------------------------------------------------------------------
# 权重加载与模块名规范化
# ---------------------------------------------------------------------------
def need_merge(name: str) -> bool:
    """仅处理 transformer language layers 内的线性权重与 bias; 排除 norm / rotary_emb。"""
    is_in_layers = (
        name.startswith("model.layers.")
        or name.startswith("language_model.layers.")
        or name.startswith("language_model.model.layers.")
    )
    if not is_in_layers:
        return False
    if "layernorm" in name or "norm" in name or "rotary_emb" in name:
        return False
    if name.endswith(".weight") or name.endswith(".bias"):
        return True
    return False


def load_weights(base_path: str, index_filename: str = "model.safetensors.index.json") -> Dict[str, torch.Tensor]:
    """加载 safetensors 索引/单文件或 pytorch bin 索引/单文件。"""
    weights: Dict[str, torch.Tensor] = {}

    st_index = osp.join(base_path, index_filename)
    st_single = osp.join(base_path, "model.safetensors")
    if osp.exists(st_index):
        with open(st_index, "r", encoding="utf-8") as f:
            index = json.load(f)
        files = sorted(set(index["weight_map"].values()))
        for file in tqdm(files, desc=f"加载 {osp.basename(base_path)} safetensors 分片"):
            weights.update(safetensors.torch.load_file(osp.join(base_path, file)))
        return weights
    if osp.exists(st_single):
        print(f"正在加载单个权重文件: {st_single}")
        return safetensors.torch.load_file(st_single)

    pt_index = osp.join(base_path, "pytorch_model.bin.index.json")
    pt_single = osp.join(base_path, "pytorch_model.bin")
    if osp.exists(pt_index):
        with open(pt_index, "r", encoding="utf-8") as f:
            index = json.load(f)
        files = sorted(set(index["weight_map"].values()))
        for file in tqdm(files, desc=f"加载 {osp.basename(base_path)} PyTorch 分片"):
            shard_path = osp.join(base_path, file)
            state = torch.load(shard_path, map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise ValueError(f"未识别的分片格式: {shard_path}")
            weights.update(state)
        return weights
    if osp.exists(pt_single):
        print(f"正在加载单个权重文件: {pt_single}")
        state = torch.load(pt_single, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            return state
        raise ValueError(f"未识别的权重文件格式: {pt_single}")

    raise FileNotFoundError(
        f"在 {base_path} 中未找到以下任一权重格式: "
        f"model.safetensors.index.json / model.safetensors / "
        f"pytorch_model.bin.index.json / pytorch_model.bin"
    )


def has_safetensors_checkpoint(base_path: str) -> bool:
    """该目录是否是 safetensors 格式 (分片 index 或单文件)。"""
    return osp.exists(osp.join(base_path, "model.safetensors.index.json")) or osp.exists(
        osp.join(base_path, "model.safetensors")
    )


def has_lazy_checkpoint(base_path: str) -> bool:
    """目录是否可走流式/惰性读 (safetensors mmap 或 pytorch .bin 分片 LRU)。"""
    for fn in (
        "model.safetensors.index.json",
        "model.safetensors",
        "pytorch_model.bin.index.json",
        "pytorch_model.bin",
    ):
        if osp.exists(osp.join(base_path, fn)):
            return True
    return False


def _shard_sort_key(name: str):
    import re
    nums = re.findall(r"(\d+)", osp.basename(name))
    return (int(nums[0]) if nums else -1, name)


class LazySafetensorsCheckpoint:
    """惰性只读 checkpoint: safetensors 走 mmap；.bin 分片走带字节上限的 shard LRU。

    默认 .bin 缓存上限 2GB (至少驻留刚用到的单个 shard)，按 host shard 顺序遍历时
    每个 shard 只需加载一次，避免整份模型 (~40GB) 读入内存。
    """

    def __init__(self, base_path: str, max_cache_bytes: int = 2 * 1024 ** 3):
        self.base_path = base_path
        self.max_cache_bytes = int(max_cache_bytes)
        self._handles: Dict[str, Any] = {}
        self._bin_cache: Dict[str, Dict[str, torch.Tensor]] = {}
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
            with open(st_idx, "r", encoding="utf-8") as f:
                self.weight_map = dict(json.load(f)["weight_map"])
            return "safetensors"
        if osp.exists(st_single):
            with safe_open(st_single, framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
            return "safetensors"
        if osp.exists(pt_idx):
            with open(pt_idx, "r", encoding="utf-8") as f:
                self.weight_map = dict(json.load(f)["weight_map"])
            return "bin"
        if osp.exists(pt_single):
            self._load_bin_shard("pytorch_model.bin")
            self.weight_map = {k: "pytorch_model.bin" for k in self._bin_cache["pytorch_model.bin"]}
            return "bin"
        raise FileNotFoundError(
            f"{base_path} 没有 safetensors / pytorch_model.bin 权重, 无法流式读取"
        )

    @staticmethod
    def _torch_load(path: str):
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(path, map_location="cpu")

    def _load_bin_shard(self, shard: str) -> Dict[str, torch.Tensor]:
        state = self._bin_cache.get(shard)
        if state is not None:
            return state
        path = osp.join(self.base_path, shard)
        state = self._torch_load(path)
        if not isinstance(state, dict):
            raise ValueError(f"未识别的分片格式: {path}")
        size = sum(int(v.numel()) * int(v.element_size()) for v in state.values() if torch.is_tensor(v))
        while self._bin_cache and self._bin_cache_bytes + size > self.max_cache_bytes:
            old = next(iter(self._bin_cache))
            self._bin_cache.pop(old)
            self._bin_cache_bytes -= self._bin_sizes.pop(old, 0)
        self._bin_cache[shard] = state
        self._bin_sizes[shard] = size
        self._bin_cache_bytes += size
        return state

    def _handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            h = safe_open(osp.join(self.base_path, shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h

    def keys(self) -> List[str]:
        return list(self.weight_map.keys())

    def get(self, key: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if self.fmt == "safetensors":
            return self._handle(shard).get_tensor(key)
        return self._load_bin_shard(shard)[key]

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.get(key)

    def close_shard(self, shard: str) -> None:
        self._handles.pop(shard, None)
        if shard in self._bin_cache:
            self._bin_cache.pop(shard)
            self._bin_cache_bytes -= self._bin_sizes.pop(shard, 0)
            self._bin_cache_bytes = max(0, self._bin_cache_bytes)

    def close(self) -> None:
        self._handles.clear()
        self._bin_cache.clear()
        self._bin_sizes.clear()
        self._bin_cache_bytes = 0


def canon_module_name(name: str) -> str:
    """language_model.model.* / language_model.* -> model.*; transformer.layers.* -> model.layers.*"""
    k = name
    if k.startswith("language_model.model."):
        k = "model." + k[len("language_model.model."):]
    elif k.startswith("language_model."):
        k = "model." + k[len("language_model."):]
    k = k.replace("transformer.layers.", "model.layers.")
    return k


def strip_multiway_segment(name: str) -> str:
    """去掉 multiway.* 段, 使多路模块可与普通模块对齐。"""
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


def canon_key(key: str) -> str:
    """跨架构参数名规范化, 保留 weight/bias 后缀。"""
    return strip_multiway_segment(canon_module_name(key))


def _fmt(v: Any) -> str:
    s = "%g" % float(v)
    return s.replace(".", "p").replace("-", "m")


# ---------------------------------------------------------------------------
# 数值工具
# ---------------------------------------------------------------------------
def canon_svd_signs(U: torch.Tensor, Vh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """最大绝对坐标为正的联合符号规范; 只固定 (u,v) 与 (-u,-v) 的等价歧义。"""
    idx = U.abs().argmax(dim=0)
    col = torch.arange(U.shape[1], device=U.device)
    signs = U[idx, col].sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return U * signs.unsqueeze(0), Vh * signs.unsqueeze(1)


def orth(X: torch.Tensor) -> torch.Tensor:
    """正对角 QR 列正交化 (与 APT-local 的 Orth 约定一致)。"""
    Q, R = torch.linalg.qr(X)
    d = torch.diagonal(R)
    signs = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
    return Q * signs.unsqueeze(0)


def svd_trunc(W: torch.Tensor, r: int, device: str = "cpu") -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """精确 rank-r 截断 SVD + 联合符号规范。"""
    Wf = W.float().to(device)
    r_eff = min(int(r), Wf.shape[0], Wf.shape[1])
    if r_eff <= 0:
        return None
    U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)
    U = U[:, :r_eff].contiguous()
    S = S[:r_eff].contiguous()
    Vh = Vh[:r_eff, :].contiguous()
    U, Vh = canon_svd_signs(U, Vh)
    return U, S, Vh


def structural_divergence_identity(U_A: torch.Tensor, U_B: torch.Tensor, r: int) -> float:
    """c = ||U_A^T orth(U_B) - I||_F^2 / r  (identity_mapping 版, 闭式无 OT)。"""
    with torch.no_grad():
        U_B_bar = orth(U_B)
        X = U_A.T @ U_B_bar
        I = torch.eye(r, device=X.device, dtype=X.dtype)
        return float(((X - I) ** 2).sum().item() / max(r, 1))


# ---------------------------------------------------------------------------
# 核心合并计算
# ---------------------------------------------------------------------------
def compute_branch_delta(
    W0f: torch.Tensor,
    WAf: torch.Tensor,
    WBf: torch.Tensor,
    rank: int,
    alpha: float,
    conflict_filter: bool = False,
    ortho_scale: bool = False,
) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
    """单个 donor 分支的 band 增量 Δ (不含插值项)。输入均已在目标 device、fp32。"""
    tau_A = WAf - W0f
    tau_B = WBf - W0f

    res_A = svd_trunc(tau_A, rank, WAf.device.type)
    res_B = svd_trunc(tau_B, rank, WAf.device.type)
    if res_A is None or res_B is None:
        return None, {"skipped": 1.0}
    U_A, _, _ = res_A
    U_B, S_B, Vh_B = res_B
    r = U_B.shape[1]
    U_A = U_A[:, :r]

    c = structural_divergence_identity(U_A, U_B, r)
    lam_apt = 1.0 / (1.0 + c)

    # h_i = u_i^T (W_B - W_A) v_i = diag(U_B^T (W_B - W_A) V_B)
    t_donor = ((U_B.T @ WBf) * Vh_B).sum(dim=1)
    t_host = ((U_B.T @ WAf) * Vh_B).sum(dim=1)
    h = t_donor - t_host
    d = h.clamp_min(0.0)

    eta = float(alpha) * lam_apt * d
    diag: Dict[str, Any] = {
        "lambda_apt": lam_apt,
        "h_mean": float(h.mean().item()),
        "positive_surplus_ratio": float((h > 0).float().mean().item()),
    }
    if conflict_filter:
        overlap = (U_B.T @ tau_A).norm(dim=1) / (tau_A.norm() + EPS)
        eta = eta * (1.0 - overlap)
        diag["conflict_overlap_mean"] = float(overlap.mean().item())
    if ortho_scale:
        kappa = float(
            (tau_A.flatten() @ tau_B.flatten())
            / (tau_A.norm() * tau_B.norm() + EPS)
        )
        eta = eta * (1.0 - kappa)
        diag["kappa_module"] = kappa
    Delta = (U_B * eta.unsqueeze(0)) @ Vh_B
    diag["delta_norm"] = float(Delta.norm().item())
    return Delta, diag


def merge_module(
    W0: torch.Tensor,
    W_A: torch.Tensor,
    W_B: torch.Tensor,
    rank: int,
    alpha: float,
    interp_alpha: float,
    device: str = "cpu",
    conflict_filter: bool = False,
    ortho_scale: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """单分支模块: W* = (1-ia) W_A + ia W_B + Δ。"""
    W0f = W0.float().to(device)
    WAf = W_A.float().to(device)
    WBf = W_B.float().to(device)
    Delta, diag = compute_branch_delta(
        W0f, WAf, WBf, rank, alpha,
        conflict_filter=conflict_filter, ortho_scale=ortho_scale,
    )
    if Delta is None:
        return W_A, diag
    ia = float(interp_alpha)
    W_new = (1.0 - ia) * WAf + ia * WBf + Delta
    diag["w_a_norm"] = float(WAf.norm().item())
    return W_new.to("cpu").to(W_A.dtype), diag


def merge_module_multi(
    W0: torch.Tensor,
    W_A: torch.Tensor,
    W_Bs: List[torch.Tensor],
    rank: int,
    alpha: float,
    interp_alpha: float,
    device: str = "cpu",
    conflict_filter: bool = False,
    ortho_scale: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """碰撞场景: 每个 donor 分支独立算 Δ, 相加; 插值项 W_B 用分支均值。"""
    W0f = W0.float().to(device)
    WAf = W_A.float().to(device)
    deltas, diags = [], []
    for W_B in W_Bs:
        WBf = W_B.float().to(device)
        Delta, diag = compute_branch_delta(
            W0f, WAf, WBf, rank, alpha,
            conflict_filter=conflict_filter, ortho_scale=ortho_scale,
        )
        if Delta is not None:
            deltas.append(Delta)
            diags.append(diag)
    if not deltas:
        return W_A, {"skipped": 1.0}
    Delta_sum = torch.stack(deltas, dim=0).sum(dim=0)
    W_B_mean = torch.stack([b.float().to(device) for b in W_Bs], dim=0).mean(dim=0)
    ia = float(interp_alpha)
    W_new = (1.0 - ia) * WAf + ia * W_B_mean + Delta_sum

    n = len(diags)
    diag = {
        "lambda_apt": sum(d["lambda_apt"] for d in diags) / n,
        "h_mean": sum(d["h_mean"] for d in diags) / n,
        "positive_surplus_ratio": sum(d["positive_surplus_ratio"] for d in diags) / n,
        "delta_norm": float(Delta_sum.norm().item()),
        "w_a_norm": float(WAf.norm().item()),
        "n_branches": n,
        "per_branch_delta_norm": [d["delta_norm"] for d in diags],
    }
    return W_new.to("cpu").to(W_A.dtype), diag


# ---------------------------------------------------------------------------
# 单 key 合并 (legacy 全量加载 与 streaming 两条路径共用, 保证数值完全一致)
# ---------------------------------------------------------------------------
def _new_ctr() -> Dict[str, Any]:
    return {
        "n_total": 0,
        "n_merged": 0,
        "n_missing_anchor": 0,
        "n_missing_donor": 0,
        "n_shape_mismatch": 0,
        "n_anchor_collision_unsupported": 0,
        "n_multi_branch_merged": 0,
        "n_gpu_oom": 0,
        "n_1d": 0,
        "lam_sum": 0.0,
        "pos_ratio_sum": 0.0,
    }


def _merge_one_key(
    key: str,
    W_A: torch.Tensor,
    groups_0: Dict[str, List[str]],
    groups_B: Dict[str, List[str]],
    get_W0,
    get_WB,
    args: argparse.Namespace,
    device: str,
    ctr: Dict[str, Any],
) -> Tuple[torch.Tensor, str]:
    """对单个 host key 计算合并权重; 返回 (W_new, 更新后的 device)。

    条件不满足/被跳过时返回原 W_A(即保留 host 值), 并按要求计数;
    device 发生 CUDA OOM 回退时返回 "cpu" 由调用方延续。
    """
    ck = canon_key(key)
    anchor_keys = groups_0.get(ck, [])
    donor_keys = groups_B.get(ck, [])
    if not anchor_keys:
        ctr["n_missing_anchor"] += 1
        return W_A, device
    if not donor_keys:
        ctr["n_missing_donor"] += 1
        return W_A, device
    if len(anchor_keys) > 1:
        ctr["n_anchor_collision_unsupported"] += 1
        return W_A, device
    W0 = get_W0(anchor_keys[0])
    W_Bs = [get_WB(k) for k in donor_keys]
    if W0.ndim != 2 or W_A.ndim != 2 or any(wb.ndim != 2 for wb in W_Bs):
        ctr["n_1d"] += 1  # bias 等非 2D 权重保留 host 值
        return W_A, device
    if W0.shape != W_A.shape or any(wb.shape != W_A.shape for wb in W_Bs):
        ctr["n_shape_mismatch"] += 1
        return W_A, device

    multi = len(W_Bs) > 1
    if multi and args.multiway_combine == "mean":
        W_Bs = [torch.stack([wb.float() for wb in W_Bs], dim=0).mean(dim=0)]
    use_multi = multi and args.multiway_combine != "mean"
    merge_fn = merge_module_multi if use_multi else merge_module
    merge_args = (W0, W_A, (W_Bs if use_multi else W_Bs[0]), args.rank, args.alpha, args.interp_alpha)
    merge_kw = {"conflict_filter": args.conflict_filter, "ortho_scale": args.ortho_scale}
    if device == "cuda":
        try:
            W_new, diag = merge_fn(*merge_args, device, **merge_kw)
        except torch.cuda.OutOfMemoryError:
            ctr["n_gpu_oom"] += 1
            if ctr["n_gpu_oom"] == 1:
                print(f"\n[WARN] {key}: CUDA OOM -> 本模块及后续模块回退 CPU SVD")
            torch.cuda.empty_cache()
            device = "cpu"
            W_new, diag = merge_fn(*merge_args, "cpu", **merge_kw)
    else:
        W_new, diag = merge_fn(*merge_args, device, **merge_kw)
    if diag.get("skipped"):
        return W_A, device
    ctr["n_merged"] += 1
    if multi:
        ctr["n_multi_branch_merged"] += 1
    ctr["lam_sum"] += diag["lambda_apt"]
    ctr["pos_ratio_sum"] += diag["positive_surplus_ratio"]
    if ctr["n_merged"] % 16 == 0:
        rss_msg = ""
        if resource is not None:
            try:
                rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0
                rss_msg = f" (peakRSS={rss_peak:.1f}GB)"
            except Exception:
                pass
        print(f"  ... {ctr['n_merged']} 模块完成{rss_msg}", flush=True)
    return W_new, device


# ---------------------------------------------------------------------------
# 映射 / 设备 / 保存
# ---------------------------------------------------------------------------
def _build_index_from_keys(keys) -> Tuple[Dict[str, List[str]], int]:
    """canon_key -> 原始 key 列表 (按遍历顺序); 另返回碰撞键数量。"""
    groups: Dict[str, List[str]] = defaultdict(list)
    for k in keys:
        if need_merge(k):
            groups[canon_key(k)].append(k)
    n_collision = sum(1 for ks in groups.values() if len(ks) > 1)
    return groups, n_collision


def _build_index(weights: Dict[str, torch.Tensor]) -> Tuple[Dict[str, List[str]], int]:
    return _build_index_from_keys(weights.keys())


def resolve_device(dev: str, min_free_gb: float = 8.0) -> str:
    """'auto': CUDA 可用且空闲显存 >= 阈值时用 cuda, 否则回落 cpu。"""
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("[device] --device cuda 但当前 CUDA 不可用")
        return "cuda"
    if dev == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    free_gb = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free_gb < min_free_gb:
        print(
            f"[device] auto -> cpu: GPU 空闲显存 {free_gb:.1f}GiB < 阈值 {min_free_gb}GiB; "
            f"如需强制使用 GPU 可显式传 --device cuda。"
        )
        return "cpu"
    return "cuda"


def _output_root(args: argparse.Namespace) -> str:
    base_name = osp.basename(args.host_model.rstrip(os.sep))
    tag = f"ta_hyb_r{int(args.rank)}_a{_fmt(args.alpha)}_ia{_fmt(args.interp_alpha)}"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    return osp.join(args.output_dir, base_name, tag)


def _copy_side_files(base_model: str, out_root: str) -> None:
    for fn in os.listdir(base_model):
        if fn.endswith((".json", ".model", ".py", ".md")) or fn == "mm_projector.bin":
            src, dst = osp.join(base_model, fn), osp.join(out_root, fn)
            if not osp.exists(dst):
                shutil.copy(src, dst)


def _save_model(args: argparse.Namespace, merged: Dict[str, torch.Tensor]) -> str:
    out_root = _output_root(args)
    os.makedirs(out_root, exist_ok=True)
    st_index = osp.join(args.host_model, "model.safetensors.index.json")
    pt_index = osp.join(args.host_model, "pytorch_model.bin.index.json")
    if osp.exists(st_index) or osp.exists(pt_index):
        index_path = st_index if osp.exists(st_index) else pt_index
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shards: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
        for k, v in merged.items():
            if k in weight_map:
                shards[weight_map[k]][k] = v
        for shard, state in shards.items():
            if shard.endswith(".safetensors"):
                # metadata={"format": "pt"} 必须写: transformers 的 load_state_dict 会做
                # metadata.get("format") 检查, 缺 metadata 会报 AttributeError: NoneType.get
                safetensors.torch.save_file(state, osp.join(out_root, shard), metadata={"format": "pt"})
            else:
                torch.save(state, osp.join(out_root, shard))
    elif osp.exists(osp.join(args.host_model, "model.safetensors")):
        safetensors.torch.save_file(merged, osp.join(out_root, "model.safetensors"), metadata={"format": "pt"})
    elif osp.exists(osp.join(args.host_model, "pytorch_model.bin")):
        torch.save(merged, osp.join(out_root, "pytorch_model.bin"))
    else:
        safetensors.torch.save_file(merged, osp.join(out_root, "model.safetensors"), metadata={"format": "pt"})
    _copy_side_files(args.host_model, out_root)
    return out_root


def verify_safetensors_metadata(out_root: str) -> None:
    """检查写出的每个 .safetensors 都带 metadata={'format': 'pt'}。

    transformers.modeling_utils.load_state_dict 会读 header metadata 并调用
    metadata.get("format"); 不写 metadata 时 transformers 加载合并产物会直接报
    AttributeError: 'NoneType' object has no attribute 'get'。
    """
    shards = sorted(
        fn for fn in os.listdir(out_root) if fn.endswith(".safetensors")
    )
    if not shards:
        return
    for fn in shards:
        with safe_open(osp.join(out_root, fn), framework="pt", device="cpu") as f:
            md = f.metadata() or {}
        if md.get("format") not in ("pt", "tf", "flax", "mlx"):
            raise RuntimeError(
                f"写出 {fn} 的 safetensors metadata 缺失 format: {md} (transformers 将无法加载)"
            )


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _run_legacy(args: argparse.Namespace) -> None:
    """旧的全量加载路径: 把 3 个模型整份读入内存 (仅 .bin 输入或 --legacy-io 时使用)。"""
    print("\n--- [TA_hyb] task_delta + apt(identity) + hybrid (legacy io) ---")
    print(
        f"    rank={args.rank} alpha={args.alpha} interp_alpha={args.interp_alpha} "
        f"multiway_combine={args.multiway_combine}"
    )

    device = resolve_device(getattr(args, "device", "cpu"), getattr(args, "gpu_min_free_gb", 8.0))
    if device == "cuda":
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"    device=cuda, 当前空闲显存 {free_b / 2**30:.1f}/{total_b / 2**30:.1f} GiB")
    else:
        print(f"    device={device}")

    weights_0 = load_weights(args.anchor_model)
    weights_A = load_weights(args.host_model)
    weights_B = load_weights(args.donor_model)

    groups_0, coll_0 = _build_index(weights_0)
    groups_B, coll_B = _build_index(weights_B)
    if coll_0:
        print(f"[Map] 锚点 canon 碰撞 {coll_0} 个: 命中的 host key 会被跳过, 不静默猜配对")
    if coll_B:
        print(
            f"[Map] donor canon 碰撞 {coll_B} 个: multiway_combine={args.multiway_combine} "
            f"(output_sum=各分支独立流水线后 Δ 相加 / mean=输入端分支平均)"
        )

    merged: Dict[str, torch.Tensor] = dict(weights_A)

    ctr = _new_ctr()

    # 共享键引用计数 (多个 host key 可映射到同一 anchor/donor key)
    need: Dict[str, int] = defaultdict(int)
    for _k in weights_A.keys():
        if not need_merge(_k):
            continue
        _ck = canon_key(_k)
        for _a in groups_0.get(_ck, []):
            need[f"0::{_a}"] += 1
        for _d in groups_B.get(_ck, []):
            need[f"B::{_d}"] += 1

    def _release(prefix: str, key_name: Optional[str], store: Dict[str, Any]) -> None:
        if key_name is None:
            return
        _k = f"{prefix}::{key_name}"
        if _k not in need:
            return
        need[_k] -= 1
        if need[_k] <= 0:
            store.pop(key_name, None)

    for key in tqdm(list(weights_A.keys()), desc="TA_hyb", disable=args.no_progress):
        if not need_merge(key):
            continue
        ctr["n_total"] += 1
        ck = canon_key(key)
        anchor_keys = groups_0.get(ck, [])
        donor_keys = groups_B.get(ck, [])
        anchor_key0 = anchor_keys[0] if anchor_keys else None
        try:
            W_new, device = _merge_one_key(
                key,
                weights_A[key],
                groups_0,
                groups_B,
                lambda k: weights_0[k],
                lambda k: weights_B[k],
                args,
                device,
                ctr,
            )
            merged[key] = W_new
        finally:
            weights_A.pop(key, None)
            _release("0", anchor_key0, weights_0)
            for _dk in donor_keys:
                _release("B", _dk, weights_B)

    n_total = ctr["n_total"]
    n_merged = ctr["n_merged"]
    n_missing_anchor = ctr["n_missing_anchor"]
    n_missing_donor = ctr["n_missing_donor"]
    n_shape_mismatch = ctr["n_shape_mismatch"]
    n_anchor_collision_unsupported = ctr["n_anchor_collision_unsupported"]
    n_multi_branch_merged = ctr["n_multi_branch_merged"]
    n_gpu_oom = ctr["n_gpu_oom"]
    n_1d = ctr["n_1d"]
    lam_sum = ctr["lam_sum"]
    pos_ratio_sum = ctr["pos_ratio_sum"]

    print(
        f"[Done] merged={n_merged}/{n_total} (multi_branch={n_multi_branch_merged})  "
        f"missing_anchor={n_missing_anchor}  missing_donor={n_missing_donor}  "
        f"shape_mismatch={n_shape_mismatch}  anchor_collision_unsupported={n_anchor_collision_unsupported}  "
        f"non_2d={n_1d}  final_device={device}  gpu_oom_fallback={n_gpu_oom}"
    )
    if n_merged:
        print(
            f"[Diag] mean lambda_apt={lam_sum / n_merged:.4f}  "
            f"mean positive_surplus_ratio={pos_ratio_sum / n_merged:.4f}"
        )
    if n_merged == 0:
        raise RuntimeError("没有合并任何模块 (产物将等同于 host 副本), 请检查模型路径与映射。")

    out_root = _save_model(args, merged)
    verify_safetensors_metadata(out_root)
    meta = {
        "method": "TA_hyb",
        "anchor_model": args.anchor_model,
        "host_model": args.host_model,
        "donor_model": args.donor_model,
        "rank": args.rank,
        "alpha": args.alpha,
        "interp_alpha": args.interp_alpha,
        "device": device,
        "gpu_oom_fallback": n_gpu_oom,
        "n_total": n_total,
        "n_merged": n_merged,
        "n_missing_anchor": n_missing_anchor,
        "n_missing_donor": n_missing_donor,
        "n_shape_mismatch": n_shape_mismatch,
        "n_non_2d": n_1d,
        "n_anchor_multiway_collisions": coll_0,
        "n_donor_multiway_collisions": coll_B,
        "n_anchor_collision_unsupported": n_anchor_collision_unsupported,
        "n_multi_branch_merged": n_multi_branch_merged,
        "multiway_combine_mode": args.multiway_combine,
        "conflict_filter": args.conflict_filter,
        "ortho_scale": args.ortho_scale,
        "mean_lambda_apt": (lam_sum / n_merged) if n_merged else None,
        "mean_positive_surplus_ratio": (pos_ratio_sum / n_merged) if n_merged else None,
    }
    with open(osp.join(out_root, "merge_meta_ta_hyb.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {out_root}")


def _run_streaming(args: argparse.Namespace) -> None:
    """流式路径: 三个 checkpoint 均为 safetensors 时使用。

    做法: 用 mmap 惰性读取 (只取当前 key 的权重), 按 host 的输出 shard 逐个处理并写出,
    写完一个 shard 即释放, 因此内存峰值约为 1 个输出 shard (而不是 3 个整模型)。
    每 key 的合并数学与 _run_legacy 共用 _merge_one_key, 结果逐位一致。
    """
    print("\n--- [TA_hyb] task_delta + apt(identity) + hybrid (streaming io) ---")
    print(
        f"    rank={args.rank} alpha={args.alpha} interp_alpha={args.interp_alpha} "
        f"multiway_combine={args.multiway_combine}"
    )

    device = resolve_device(getattr(args, "device", "cpu"), getattr(args, "gpu_min_free_gb", 8.0))
    if device == "cuda":
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"    device=cuda, 当前空闲显存 {free_b / 2**30:.1f}/{total_b / 2**30:.1f} GiB")
    else:
        print(f"    device={device}")

    ck0 = LazySafetensorsCheckpoint(args.anchor_model)
    ckA = LazySafetensorsCheckpoint(args.host_model)
    ckB = LazySafetensorsCheckpoint(args.donor_model)

    groups_0, coll_0 = _build_index_from_keys(ck0.keys())
    groups_B, coll_B = _build_index_from_keys(ckB.keys())
    if coll_0:
        print(f"[Map] 锚点 canon 碰撞 {coll_0} 个: 命中的 host key 会被跳过, 不静默猜配对")
    if coll_B:
        print(
            f"[Map] donor canon 碰撞 {coll_B} 个: multiway_combine={args.multiway_combine} "
            f"(output_sum=各分支独立流水线后 Δ 相加 / mean=输入端分支平均)"
        )

    ctr = _new_ctr()

    # host 输出 shard -> 该 shard 内的 key (按 host weight_map 分组, 输出分片名与 host 一致)
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k in ckA.keys():
        shard_to_keys[ckA.weight_map[k]].append(k)

    out_root = _output_root(args)
    os.makedirs(out_root, exist_ok=True)

    pbar = tqdm(total=len(ckA.weight_map), desc="TA_hyb", disable=args.no_progress)
    for shard in sorted(shard_to_keys, key=_shard_sort_key):
        out_state: Dict[str, torch.Tensor] = {}
        for key in shard_to_keys[shard]:
            W_A = ckA.get(key)
            if need_merge(key):
                ctr["n_total"] += 1
                W_new, device = _merge_one_key(
                    key, W_A, groups_0, groups_B, ck0.get, ckB.get, args, device, ctr
                )
                out_state[key] = W_new
            else:
                out_state[key] = W_A
            pbar.update(1)

        shard_out = osp.join(out_root, shard)
        if shard.endswith(".safetensors"):
            # 必须写 metadata={'format':'pt'}, 否则 transformers 加载时报
            # AttributeError: 'NoneType' object has no attribute 'get'
            safetensors.torch.save_file(out_state, shard_out, metadata={"format": "pt"})
        else:
            torch.save(out_state, shard_out)
        del out_state
        # 释放该 host shard (safetensors 关 mmap 句柄; .bin 清 LRU 缓存)
        ckA.close_shard(shard)
    pbar.close()

    verify_safetensors_metadata(out_root)
    _copy_side_files(args.host_model, out_root)

    n_total = ctr["n_total"]
    n_merged = ctr["n_merged"]
    n_missing_anchor = ctr["n_missing_anchor"]
    n_missing_donor = ctr["n_missing_donor"]
    n_shape_mismatch = ctr["n_shape_mismatch"]
    n_anchor_collision_unsupported = ctr["n_anchor_collision_unsupported"]
    n_multi_branch_merged = ctr["n_multi_branch_merged"]
    n_gpu_oom = ctr["n_gpu_oom"]
    n_1d = ctr["n_1d"]
    lam_sum = ctr["lam_sum"]
    pos_ratio_sum = ctr["pos_ratio_sum"]

    print(
        f"[Done] merged={n_merged}/{n_total} (multi_branch={n_multi_branch_merged})  "
        f"missing_anchor={n_missing_anchor}  missing_donor={n_missing_donor}  "
        f"shape_mismatch={n_shape_mismatch}  anchor_collision_unsupported={n_anchor_collision_unsupported}  "
        f"non_2d={n_1d}  final_device={device}  gpu_oom_fallback={n_gpu_oom}"
    )
    if n_merged:
        print(
            f"[Diag] mean lambda_apt={lam_sum / n_merged:.4f}  "
            f"mean positive_surplus_ratio={pos_ratio_sum / n_merged:.4f}"
        )
    if n_merged == 0:
        raise RuntimeError("没有合并任何模块 (产物将等同于 host 副本), 请检查模型路径与映射。")

    meta = {
        "method": "TA_hyb",
        "io_mode": "streaming",
        "anchor_model": args.anchor_model,
        "host_model": args.host_model,
        "donor_model": args.donor_model,
        "rank": args.rank,
        "alpha": args.alpha,
        "interp_alpha": args.interp_alpha,
        "device": device,
        "gpu_oom_fallback": n_gpu_oom,
        "n_total": n_total,
        "n_merged": n_merged,
        "n_missing_anchor": n_missing_anchor,
        "n_missing_donor": n_missing_donor,
        "n_shape_mismatch": n_shape_mismatch,
        "n_non_2d": n_1d,
        "n_anchor_multiway_collisions": coll_0,
        "n_donor_multiway_collisions": coll_B,
        "n_anchor_collision_unsupported": n_anchor_collision_unsupported,
        "n_multi_branch_merged": n_multi_branch_merged,
        "multiway_combine_mode": args.multiway_combine,
        "conflict_filter": args.conflict_filter,
        "ortho_scale": args.ortho_scale,
        "mean_lambda_apt": (lam_sum / n_merged) if n_merged else None,
        "mean_positive_surplus_ratio": (pos_ratio_sum / n_merged) if n_merged else None,
    }
    with open(osp.join(out_root, "merge_meta_ta_hyb.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {out_root}")


def run(args: argparse.Namespace) -> None:
    """I/O 入口: 三个模型都有可惰性读取的权重索引时走流式 (safetensors mmap /
    pytorch .bin 分片 LRU)，否则回退整份加载。"""
    if getattr(args, "legacy_io", False):
        print("[io] --legacy-io: 使用整份加载 (旧路径)")
        return _run_legacy(args)
    if all(
        has_lazy_checkpoint(p)
        for p in (args.anchor_model, args.host_model, args.donor_model)
    ):
        return _run_streaming(args)
    print("[io] 检测到输入没有可用索引, 回退整份加载路径")
    return _run_legacy(args)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--anchor-model", required=True, help="预训练锚点 (task vector 零点), 如 Qwen2-7B")
    ap.add_argument("--host-model", required=True, help="host 模型, 输出以它为骨架")
    ap.add_argument("--donor-model", required=True, help="donor 模型")
    ap.add_argument("--output-dir", required=True)
    # TA_hyb 确认配方默认值
    ap.add_argument("--rank", type=int, default=128, help="SVD 截断秩 (默认 128)")
    ap.add_argument("--alpha", type=float, default=0.5, help="band 注入强度 (默认 0.5)")
    ap.add_argument("--interp-alpha", type=float, default=0.1, help="稠密插值系数 ia (默认 0.1)")
    ap.add_argument("--tag-suffix", default=None)
    ap.add_argument(
        "--multiway-combine", default="output_sum", choices=["output_sum", "mean"],
        help="multiway 碰撞合并方式 (默认 output_sum)",
    )
    ap.add_argument(
        "--conflict-filter", action="store_true",
        help="可选消融: 逐方向冲突过滤 eta_i *= (1 - |cos(u_i, tau_A)|)",
    )
    ap.add_argument(
        "--ortho-scale", action="store_true",
        help="可选消融: 互补度自适应强度 eta *= (1 - cos(tau_A, tau_B))",
    )
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--gpu-min-free-gb", type=float, default=8.0)
    ap.add_argument(
        "--legacy-io", action="store_true",
        help="强制用旧的全量加载路径 (3 个模型整份读入内存; 默认 safetensors 走流式, 两者数值一致)",
    )
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
