#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MLLM 合并 baseline 方法（svd / iso / wudi / wudi2）适配版。

从 MLLMerging/LLaMA-Factory 的 ``baseline_merging.py``（svd=TSV Merging、
iso=Iso-C、wudi=WUDI Merging）与 ``run_merge_wudi2.py``（wudi2=OptMerge /
wudi v2）移植并适配到本项目这一对模型：

    base / anchor : Qwen2-7B-Instruct          (W0, task vector 零点)
    host  (expert): Qwen2-VL-7B-Instruct       (W_A, 输出以它为骨架)
    donor (expert): llava-onevision-qwen2-7b-si (W_B)

约定（对齐本项目其它 baseline）：
    t_A = W_A - W0,  t_B = W_B - W0
    W*  = W0 + alpha * merge_delta(t_A, t_B)        # alpha 默认 0.3 (统一 α)
    - 只合并语言侧 2D 线性层权重（28 层 × q/k/v/o/gate/up/down = 196 个模块），
      与 MLLM 原脚本 ``exclude_param_names_regex``（visual/embed/lm_head/norm/bias）
      以及 ta_hyb.py 的聚合范围一致；其余 host 键（visual/embed_tokens/lm_head/
      norm/bias/rotary）原样保留 host 值。
    - 流式 I/O：safetensors mmap 逐 key 读取、按 host 分片写出，
      内存峰值 ≈ 1 个输出 shard + 单模块临时张量；写出带 metadata={"format":"pt"}。
    - 计算在 fp32（GPU）进行，最终按 host dtype 写回（原仓库在 bf16/fp16 下做中间
      运算，重跑会有极小舍入差异，评估影响可忽略）。

方法定义（t_A, t_B 为 fp32）：
  * svd (TSV Merging): 对每个 task vector 做截断 SVD，各取 top-r
    (r = floor(min(out,in) / 2), n_experts=2)；拼接 U/S/Vh 后再对拼接的 U、Vh
    各做一次 SVD，用拼接奇异值重建 delta（与 baseline_merging.svd_merging 一致）。
  * iso (Iso-C): 对 t_A + t_B 做 SVD，奇异值全部替换为均值，重建 delta。
  * wudi (WUDI Merging v1): 以 t_A + t_B 为初值，Adam(lr=1e-5) 迭代 300 步最小化
    Σ_i ||(M - t_i) t_i^T||_F^2 / ||t_i||_F^2。
  * wudi2 (OptMerge / wudi v2): 每个 t_i 取 top-r 重建 T_i 与 top-r 分解 L_i；
    以 mean(t_A,t_B) 为初值，SGD(lr=1e-4, momentum=0.9) 迭代 300 步最小化
    Σ_i ||(M - T_i) L_i^T||_F^2 / ||t_i||_F^2（run_merge_wudi2.wudi_merging2
    的等价实现；用 (M-T_i)L_i^T L_i 解析梯度，避免构造 out×out 大矩阵）。

用法:
    python3 baseline_methods.py --method svd \
        --anchor-model .../Qwen2-7B-Instruct \
        --host-model .../Qwen2-VL-7B-Instruct \
        --donor-model .../llava-onevision-qwen2-7b-si \
        --output /root/autodl-tmp/svd-llava2qwen-alpha0.3 --alpha 0.3
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import shutil
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import safetensors.torch
import torch
from safetensors import safe_open

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

try:
    import resource
except Exception:  # pragma: no cover
    resource = None

METHODS = ("svd", "iso", "wudi", "wudi2")
METHOD_FULL_NAMES = {
    "svd": "TSV(svd) Merging",
    "iso": "Iso-C",
    "wudi": "WUDI Merging",
    "wudi2": "OptMerge (WUDI v2)",
}


# --------------------------------------------------------------------------- #
#  key 规范化 / 目标模块判定
# --------------------------------------------------------------------------- #
def canon_module_name(name: str) -> str:
    k = name
    if k.startswith("language_model.model."):
        k = "model." + k[len("language_model.model."):]
    elif k.startswith("language_model."):
        k = "model." + k[len("language_model."):]
    k = k.replace("transformer.layers.", "model.layers.")
    return k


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


def canon_key(key: str) -> str:
    return strip_multiway_segment(canon_module_name(key))


def is_merge_target(key: str) -> bool:
    """只合并语言侧 transformer 层的 2D 线性权重（排除 norm/rotary/embed/lm_head/bias/visual）。"""
    if key in ("lm_head.weight", "model.embed_tokens.weight"):
        return False
    is_lang = (
        key.startswith("model.layers.")
        or key.startswith("language_model.layers.")
        or key.startswith("language_model.model.layers.")
    )
    if not is_lang:
        return False
    if "layernorm" in key or "norm" in key or "rotary_emb" in key:
        return False
    return key.endswith(".weight")


# --------------------------------------------------------------------------- #
#  惰性 safetensors 读取
# --------------------------------------------------------------------------- #
class LazySafetensorsCheckpoint:
    """基于 mmap 的惰性只读 checkpoint: 按 key 取张量, 不整份读入内存。"""

    def __init__(self, base_path: str):
        self.base_path = base_path
        self._handles: Dict[str, Any] = {}
        idx = osp.join(base_path, "model.safetensors.index.json")
        single = osp.join(base_path, "model.safetensors")
        if osp.exists(idx):
            with open(idx, "r", encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = dict(json.load(f)["weight_map"])
        elif osp.exists(single):
            with safe_open(single, framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        else:
            raise FileNotFoundError(f"{base_path} 没有 model.safetensors(.index.json)")

    def _handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            h = safe_open(osp.join(self.base_path, shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return h

    def keys(self) -> List[str]:
        return list(self.weight_map.keys())

    def get(self, key: str) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_tensor(key)

    def close_shard(self, shard: str) -> None:
        self._handles.pop(shard, None)


def copy_side_files(src_dir: str, out_root: str) -> None:
    """复制 config/tokenizer/preprocessor 等 side files (同 ta_hyb 策略)。"""
    for fn in os.listdir(src_dir):
        if fn.endswith((".json", ".model", ".py", ".md")) or fn == "mm_projector.bin":
            src, dst = osp.join(src_dir, fn), osp.join(out_root, fn)
            if not osp.exists(dst):
                shutil.copy(src, dst)


def resolve_device(dev: str, min_free_gb: float = 8.0) -> str:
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
            f"wudi/wudi2/svd 在 CPU 上会非常慢, 建议等 GPU 空闲或显式 --device cuda",
            flush=True,
        )
        return "cpu"
    return "cuda"


# --------------------------------------------------------------------------- #
#  四种 baseline 的 task-vector 合并算子 (输入 tA, tB 为 fp32, shape=(out,in))
# --------------------------------------------------------------------------- #
def svd_merge_delta(tA: torch.Tensor, tB: torch.Tensor) -> torch.Tensor:
    """TSV(svd) Merging: 与 baseline_merging.svd_merging (n_experts=2) 一致。"""
    deltas = (tA, tB)
    n = len(deltas)
    out_dim, in_dim = deltas[0].shape
    min_dim = min(out_dim, in_dim)
    r = int(min_dim / n)
    if r <= 0:
        return torch.stack(deltas, dim=0).mean(dim=0)

    us, ss, vs = [], [], []
    for d in deltas:
        u, s, v = torch.linalg.svd(d, full_matrices=False)
        us.append(u[:, :r])
        ss.append(s[:r])
        vs.append(v[:r, :])

    sum_u = torch.cat(us, dim=1)  # (out, 2r)
    sum_v = torch.cat(vs, dim=0)  # (2r, in)
    sum_s = torch.cat(ss, dim=0)  # (2r,)

    u_u, _, v_u = torch.linalg.svd(sum_u, full_matrices=False)
    u_v, _, v_v = torch.linalg.svd(sum_v, full_matrices=False)
    merged = torch.linalg.multi_dot([u_u, v_u, torch.diag(sum_s), u_v, v_v])
    return merged


def iso_merge_delta(tA: torch.Tensor, tB: torch.Tensor) -> torch.Tensor:
    """Iso-C: 对 tA + tB 做 SVD, 奇异值替换为均值重建 (baseline_merging.iso_merging)。"""
    summed = tA + tB
    u, s, v = torch.linalg.svd(summed, full_matrices=False)
    avg = torch.full_like(s, torch.mean(s))
    return torch.linalg.multi_dot([u, torch.diag(avg), v])


def wudi_merge_delta(
    tA: torch.Tensor,
    tB: torch.Tensor,
    iter_num: int = 300,
    lr: float = 1e-5,
    num_chunks: int = 2,
    log_prefix: str = "",
) -> torch.Tensor:
    """WUDI Merging v1: 与 baseline_merging.wudi_merging (n=2) 的数学目标一致。

    目标: min_M Σ_i ||(M - t_i) t_i^T||_F^2 / ||t_i||_F^2
    参考实现按 chunk 分块累加 loss 后 backward, 等价于对全部 i 求和。
    这里用 tr((M-t) t^T t (M-t)^T) 变形, 梯度为 2*(M-v_i)G_i/norm_i, 合并为
    2*(M S - B), S=ΣG_i/norm_i, B=Σ v_i G_i / norm_i, 避免构造 out×out 大矩阵。
    """
    vectors = torch.stack([tA, tB], dim=0).float()
    n = vectors.shape[0]
    G_sum = torch.zeros(vectors.shape[2], vectors.shape[2], device=vectors.device, dtype=torch.float32)
    B = torch.zeros_like(vectors[0])
    const = 0.0
    for i in range(n):
        v = vectors[i]
        norm_i = torch.sum(v * v)
        if float(norm_i) <= 0.0:
            continue
        G = v.T @ v
        w = 1.0 / norm_i
        G_sum.add_(G, alpha=float(w))
        vG = v @ G
        B.add_(vG, alpha=float(w))
        const += float(torch.sum(vG * v) * w)

    M = torch.nn.Parameter(vectors.sum(dim=0))
    opt = torch.optim.Adam([M], lr=lr)
    for step in range(iter_num):
        with torch.no_grad():
            grad = 2.0 * (M @ G_sum - B)
        M.grad = grad
        opt.step()
        if (step + 1) % 150 == 0:
            with torch.no_grad():
                loss = torch.sum((M @ G_sum) * M) - 2.0 * torch.sum(M * B) + const
            print(f"    {log_prefix} wudi step {step + 1}/{iter_num} loss={float(loss):.6g}", flush=True)
    return M.detach()


def wudi2_merge_delta(
    tA: torch.Tensor,
    tB: torch.Tensor,
    iter_num: int = 300,
    lr: float = 1e-4,
    momentum: float = 0.9,
    log_prefix: str = "",
) -> torch.Tensor:
    """OptMerge / wudi v2: 与 run_merge_wudi2.wudi_merging2 (n=2) 等价实现。

    对每个 t_i 取 compact SVD: r = floor(min_dim / n),
        T_i = U_r S_r V_r          (top-r 重建, 对应 taskvector)
        L_i = diag(S_r) V_r        (参考实现的 low_rank 有效非零行)
    目标: min_M Σ_i ||(M - T_i) L_i^T||_F^2 / ||t_i||_F^2,
    SGD(lr=1e-4, momentum=0.9), 初值 mean(t_A, t_B)。
    梯度用 (M - T_i) L_i^T L_i 计算, 不显式构造 out×out 矩阵。
    """
    deltas = [tA.float(), tB.float()]
    n = len(deltas)
    out_dim, in_dim = deltas[0].shape
    min_dim = min(out_dim, in_dim)
    r = max(1, int(min_dim / n))

    L_list: List[torch.Tensor] = []       # (r, in) = diag(S_r) V_r
    T_list: List[torch.Tensor] = []       # (out, in) top-r reconstruction
    norm_list: List[torch.Tensor] = []
    for d in deltas:
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        u_r, s_r, v_r = u[:, :r], s[:r], vh[:r, :]
        L_r = s_r.unsqueeze(1) * v_r
        T_i = torch.linalg.multi_dot([u_r, torch.diag(s_r), v_r])
        L_list.append(L_r)
        T_list.append(T_i)
        norm_list.append(torch.sum(d * d))

    M = torch.nn.Parameter(torch.stack(deltas, dim=0).mean(dim=0))
    opt = torch.optim.SGD([M], lr=lr, momentum=momentum)
    for step in range(iter_num):
        with torch.no_grad():
            grad = torch.zeros_like(M)
            for Lr, Ti, norm_i in zip(L_list, T_list, norm_list):
                if float(norm_i) <= 0.0:
                    continue
                coef = 2.0 / norm_i
                grad.add_(((M - Ti) @ Lr.T) @ Lr, alpha=float(coef))
        M.grad = grad
        opt.step()
        if (step + 1) % 150 == 0:
            with torch.no_grad():
                loss = torch.zeros((), device=M.device, dtype=torch.float32)
                for Lr, Ti, norm_i in zip(L_list, T_list, norm_list):
                    if float(norm_i) <= 0.0:
                        continue
                    A = M - Ti
                    loss = loss + torch.sum(((A @ Lr.T) @ Lr) * A) / norm_i
            print(f"    {log_prefix} wudi2 step {step + 1}/{iter_num} loss={float(loss):.6g}", flush=True)
    return M.detach()


def compute_merged_delta(
    method: str,
    tA: torch.Tensor,
    tB: torch.Tensor,
    args: argparse.Namespace,
    log_prefix: str = "",
) -> torch.Tensor:
    if method == "svd":
        return svd_merge_delta(tA, tB)
    if method == "iso":
        return iso_merge_delta(tA, tB)
    if method == "wudi":
        return wudi_merge_delta(
            tA, tB, iter_num=args.iter_num, lr=args.wudi_lr,
            num_chunks=args.num_chunks, log_prefix=log_prefix,
        )
    if method == "wudi2":
        return wudi2_merge_delta(
            tA, tB, iter_num=args.iter_num, lr=args.wudi2_lr,
            momentum=args.wudi2_momentum, log_prefix=log_prefix,
        )
    raise ValueError(f"unknown method {method!r}")


# --------------------------------------------------------------------------- #
#  流式主流程
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    t_start = time.time()
    method = args.method
    print(f"\n--- [MLLM baseline] method={method} ({METHOD_FULL_NAMES[method]}) ---", flush=True)
    print(
        f"    alpha={args.alpha} anchor={args.anchor_model} host={args.host_model} "
        f"donor={args.donor_model}",
        flush=True,
    )

    device = resolve_device(getattr(args, "device", "auto"), getattr(args, "gpu_min_free_gb", 8.0))
    if device == "cuda":
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"    device=cuda, 当前空闲显存 {free_b / 2**30:.1f}/{total_b / 2**30:.1f} GiB", flush=True)
    else:
        print(f"    device={device}", flush=True)

    ck0 = LazySafetensorsCheckpoint(args.anchor_model)
    ckA = LazySafetensorsCheckpoint(args.host_model)
    ckB = LazySafetensorsCheckpoint(args.donor_model)

    # canon 映射: host key -> anchor/donor key
    idx0: Dict[str, List[str]] = defaultdict(list)
    for k in ck0.keys():
        if is_merge_target(k):
            idx0[canon_key(k)].append(k)
    idxB: Dict[str, List[str]] = defaultdict(list)
    for k in ckB.keys():
        if is_merge_target(k):
            idxB[canon_key(k)].append(k)

    host_merge_keys = [k for k in ckA.keys() if is_merge_target(k)]
    key_map: Dict[str, Tuple[str, str]] = {}
    problems: List[str] = []
    for k in host_merge_keys:
        ck = canon_key(k)
        a = idx0.get(ck, [])
        b = idxB.get(ck, [])
        if not a:
            problems.append(f"missing anchor key for {k}")
        elif len(a) > 1:
            problems.append(f"anchor collision for {k}: {a}")
        if not b:
            problems.append(f"missing donor key for {k}")
        elif len(b) > 1:
            problems.append(f"donor collision for {k}: {b}")
        if a and b:
            key_map[k] = (a[0], b[0])
    if problems:
        raise KeyError("key mapping problems: " + "; ".join(problems[:10]))

    print(
        f"    merge scope: {len(host_merge_keys)} 个 2D 语言层线性权重 "
        f"(其余 host key 原样保留/复制)",
        flush=True,
    )

    out_root = args.output
    os.makedirs(out_root, exist_ok=True)

    # host 分片 -> keys
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)
    for k in ckA.keys():
        shard_to_keys[ckA.weight_map[k]].append(k)

    n_total = len(host_merge_keys)
    n_done = 0
    n_copied = 0
    lam_notes: List[float] = []

    pbar = tqdm(total=len(ckA.weight_map), desc=f"{method}", disable=args.no_progress)
    for shard in sorted(shard_to_keys):
        out_state: Dict[str, torch.Tensor] = {}
        for key in shard_to_keys[shard]:
            W_host = ckA.get(key)
            if key not in key_map:
                out_state[key] = W_host
                n_copied += 1
                pbar.update(1)
                continue
            anchor_key, donor_key = key_map[key]
            W_base = ck0.get(anchor_key)
            W_donor = ckB.get(donor_key)
            if tuple(W_host.shape) != tuple(W_base.shape) or tuple(W_host.shape) != tuple(W_donor.shape):
                raise ValueError(
                    f"shape mismatch for {key}: host={tuple(W_host.shape)} base={tuple(W_base.shape)} "
                    f"donor={tuple(W_donor.shape)}"
                )
            if W_host.ndim != 2:
                # 理论上不会发生 (is_merge_target 已限 weight), 防御性保留 host
                out_state[key] = W_host
                n_copied += 1
                pbar.update(1)
                continue
            t0 = time.time()
            # task vectors (fp32 on device)
            tA = (W_host.to(device=device, dtype=torch.float32) - W_base.to(device=device, dtype=torch.float32))
            tB = (W_donor.to(device=device, dtype=torch.float32) - W_base.to(device=device, dtype=torch.float32))
            delta = compute_merged_delta(method, tA, tB, args, log_prefix=key)
            W_new = (W_base.to(device=device, dtype=torch.float32) + float(args.alpha) * delta).to(W_host.dtype).to("cpu")
            out_state[key] = W_new
            n_done += 1
            if n_done % 16 == 0 or n_done == n_total:
                dt = time.time() - t0
                rss_msg = ""
                if resource is not None:
                    try:
                        rss_msg = f" peakRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0:.1f}GB"
                    except Exception:
                        pass
                print(
                    f"  ... {n_done}/{n_total} 模块完成 (last {dt:.1f}s){rss_msg}",
                    flush=True,
                )
            if device == "cuda":
                torch.cuda.empty_cache()
            pbar.update(1)

        shard_out = osp.join(out_root, shard)
        if shard.endswith(".safetensors"):
            safetensors.torch.save_file(out_state, shard_out, metadata={"format": "pt"})
        else:
            torch.save(out_state, shard_out)
        del out_state
        ckA.close_shard(shard)
    pbar.close()

    # 体检: 写出分片的 metadata 必须为 format=pt
    for fn in sorted(os.listdir(out_root)):
        if fn.endswith(".safetensors"):
            with safe_open(osp.join(out_root, fn), framework="pt", device="cpu") as f:
                md = f.metadata() or {}
            if md.get("format") != "pt":
                raise RuntimeError(f"{fn} metadata 缺少 format=pt: {md}")

    copy_side_files(args.host_model, out_root)

    elapsed = time.time() - t_start
    meta = {
        "method": method,
        "method_full_name": METHOD_FULL_NAMES[method],
        "anchor_model": args.anchor_model,
        "host_model": args.host_model,
        "donor_model": args.donor_model,
        "alpha": args.alpha,
        "device": device,
        "scope": "language 2D linear weights (28 layers x 7 modules = 196)",
        "n_mergeable": n_total,
        "n_merged": n_done,
        "n_copied_from_host": n_copied,
        "io": "streaming",
        "wudi_iter_num": args.iter_num if method == "wudi" else None,
        "wudi_lr": args.wudi_lr if method == "wudi" else None,
        "wudi_num_chunks": args.num_chunks if method == "wudi" else None,
        "wudi2_iter_num": args.iter_num if method == "wudi2" else None,
        "wudi2_lr": args.wudi2_lr if method == "wudi2" else None,
        "wudi2_momentum": args.wudi2_momentum if method == "wudi2" else None,
        "elapsed_sec": round(elapsed, 1),
    }
    with open(osp.join(out_root, f"merge_meta_{method}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {out_root}  ({n_done}/{n_total} modules, {elapsed:.0f}s)", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--anchor-model", required=True, help="预训练锚点 (task vector 零点), 如 Qwen2-7B-Instruct")
    ap.add_argument("--host-model", required=True, help="host 模型 (输出以它为骨架), 如 Qwen2-VL-7B-Instruct")
    ap.add_argument("--donor-model", required=True, help="donor 模型, 如 llava-onevision-qwen2-7b-si")
    ap.add_argument("--output", required=True)
    ap.add_argument("--alpha", type=float, default=0.3, help="scaling coefficient (默认 0.3, 对齐统一 α)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--gpu-min-free-gb", type=float, default=8.0)
    ap.add_argument("--iter-num", type=int, default=300, help="wudi / wudi2 迭代步数 (默认 300)")
    ap.add_argument("--wudi-lr", type=float, default=1e-5, help="wudi Adam lr (默认 1e-5)")
    ap.add_argument("--num-chunks", type=int, default=2, help="wudi chunk 数 (默认 2)")
    ap.add_argument("--wudi2-lr", type=float, default=1e-4, help="wudi2 SGD lr (默认 1e-4)")
    ap.add_argument("--wudi2-momentum", type=float, default=0.9, help="wudi2 SGD momentum (默认 0.9)")
    ap.add_argument("--no-progress", action="store_true")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
