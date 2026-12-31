# Reference: https://github.com/prateeky2806/ties-merging/blob/main/src/ties_minimal.ipynb
# @inproceedings{yadav2023ties-merging,
#       title={Resolving Interference When Merging Models}, 
#       author={Prateek Yadav and Derek Tam and Leshem Choshen and Colin Raffel and Mohit Bansal},
#     booktitle = "NeurIPS",
#     year = "2023",
#     address = "New Orleans, USA",
#     publisher = "Proceedings of Machine Learning Research",
# }

import sys
import os, copy
import contextlib
import io
import torch
import matplotlib.pyplot as plt
import numpy as np
import re
from collections import OrderedDict
from tqdm import tqdm
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

### Start of Model conversion utils ###
def state_dict_to_vector(state_dict, remove_keys=[]):
    shared_state_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in shared_state_dict:
            del shared_state_dict[key]
    sorted_shared_state_dict = OrderedDict(sorted(shared_state_dict.items()))
    return torch.nn.utils.parameters_to_vector(
        [value.reshape(-1) for key, value in sorted_shared_state_dict.items()]
    )


def vector_to_state_dict(vector, state_dict, remove_keys=[]):
    # create a reference dict to define the order of the vector
    reference_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in reference_dict:
            del reference_dict[key]
    sorted_reference_dict = OrderedDict(sorted(reference_dict.items()))

    # create a shared state dict using the refence dict
    torch.nn.utils.vector_to_parameters(vector, sorted_reference_dict.values())

    # add back the encoder and decoder embedding weights.
    if "transformer.shared.weight" in sorted_reference_dict:
        for key in remove_keys:
            sorted_reference_dict[key] = sorted_reference_dict[
                "transformer.shared.weight"
            ]
    return sorted_reference_dict


def add_ptm_to_tv(tv_dict, ptm_dict):
    assert set(tv_dict.keys()) == set(
        ptm_dict.keys()
    ), "Differing parameter names in models."
    final_dict = copy.deepcopy(tv_dict)
    for k, v in ptm_dict.items():
        final_dict[k] = tv_dict[k] + v
    return final_dict


def check_parameterNamesMatch(checkpoints):
    parameter_names = set(checkpoints[0].keys())

    if len(checkpoints) >= 2:
        # raise ValueError("Number of models is less than 2.")
        for checkpoint in checkpoints[1:]:
            current_parameterNames = set(checkpoint.keys())
            if current_parameterNames != parameter_names:
                raise ValueError(
                    "Differing parameter names in models. "
                    f"The different parameters are {parameter_names.symmetric_difference(current_parameterNames)}"
                )

def check_state_dicts_equal(state_dict1, state_dict2):
    if set(state_dict1.keys()) != set(state_dict2.keys()):
        return False

    for key in state_dict1.keys():
        if not torch.equal(state_dict1[key], state_dict2[key]):
            return False

    return True
### End of Model conversion utils ###

### Start of Merge Utils ###
def topk_values_mask(M, K=0.7, return_mask=False):
    if K >= 1:
        K /= 100

    original_shape = M.shape
    if M.dim() == 1:
        M = M.unsqueeze(0)

    n, d = M.shape
    k = int(d * K)
    k = d - k  # Keep top k elements instead of bottom k elements

    # Find the k-th smallest element by magnitude for each row
    kth_values_list = []
    print("get kth value")
    for i in range(M.shape[0]):
        kth_values, _ = M[i:i+1, ...].abs().kthvalue(k, dim=1, keepdim=True)
        print(i)
        kth_values_list.append(kth_values)
    # import ipdb; ipdb.set_trace();
    kth_values = torch.cat(kth_values_list, dim=0)
    # kth_values, _ = M.abs().kthvalue(k, dim=1, keepdim=True)
    # Create a mask tensor with True for the top k elements in each row
    print("calculate mask")
    mask = M.abs() >= kth_values
    final_mask = mask.squeeze() if original_shape == M.squeeze().shape else mask

    if return_mask:
        return M * final_mask, final_mask.float().mean(dim=1), final_mask
    return M * final_mask, final_mask.float().mean(dim=1)


def resolve_zero_signs(sign_to_mult, method="majority"):
    majority_sign = torch.sign(sign_to_mult.sum())

    if method == "majority":
        sign_to_mult[sign_to_mult == 0] = majority_sign
    elif method == "minority":
        sign_to_mult[sign_to_mult == 0] = -1 * majority_sign
    return sign_to_mult


def resolve_sign(Tensor):
    sign_to_mult = torch.sign(Tensor.sum(dim=0))
    sign_to_mult = resolve_zero_signs(sign_to_mult, "majority")
    return sign_to_mult


def disjoint_merge(Tensor, merge_func, sign_to_mult):

    merge_func = merge_func.split("-")[-1]

    print(1)
    # import ipdb; ipdb.set_trace();
    # for i in range(Tensor.shape[0]):
    #     for j in tqdm(range(Tensor.shape[1])):
    #         Tensor[i][j] = Tensor[i][j] if ((sign_to_mult[j] > 0) == (Tensor[i][j] > 0)) else 0
    # If sign is provided then we select the corresponding entries and aggregate.
    if sign_to_mult is not None:
        # rows_to_keep = torch.where(
        #     sign_to_mult.unsqueeze(0) > 0, Tensor > 0, Tensor < 0
        # )
        rows_to_keep = (sign_to_mult > 0) == (Tensor > 0)
        print(1.5)
        # import ipdb; ipdb.set_trace();
        # chunk_count = 10
        # chunk_size = (Tensor.shape[1] - 1 // chunk_count) + 1
        # chunk_start = 0
        # for i in range(chunk_count):
        #     Tensor[chunk_start:chunk_start+chunk_size] *= rows_to_keep[chunk_start:chunk_start+chunk_size]

        Tensor *= rows_to_keep
        selected_entries = Tensor
        # selected_entries = Tensor * rows_to_keep
    # Else we select all non-zero entries and aggregate.
    else:
        rows_to_keep = Tensor != 0
        selected_entries = Tensor * rows_to_keep

    print(2)
    if merge_func == "mean":
        non_zero_counts = (selected_entries != 0).sum(dim=0).float()
        disjoint_aggs = torch.sum(selected_entries, dim=0) / torch.clamp(
            non_zero_counts, min=1
        )
    elif merge_func == "sum":
        disjoint_aggs = torch.sum(selected_entries, dim=0)
    elif merge_func == "max":
        disjoint_aggs = selected_entries.abs().max(dim=0)[0]
        disjoint_aggs *= sign_to_mult
    else:
        raise ValueError(f"Merge method {merge_func} is not defined.")
    print(3)
    return disjoint_aggs


def ties_merging(
    flat_task_checks,
    reset_thresh=None,
    merge_func="",
    alpha=0.5
):
    all_checks = flat_task_checks.clone()
    updated_checks, *_ = topk_values_mask(
        all_checks, K=reset_thresh, return_mask=False
    )
    print(f"RESOLVING SIGN")
    final_signs = resolve_sign(updated_checks)
    assert final_signs is not None
    # print(updated_checks.shape)
    # updated_checks[0]=2*alpha*updated_checks[0]
    # updated_checks[1]=2*(1-alpha)*updated_checks[1]
    print(f"Disjoint AGGREGATION: {merge_func}")
    merged_tv = disjoint_merge(updated_checks, merge_func, final_signs)
    
    print("merged")
    return merged_tv
### End of Merge Utils ###

### Streaming (per-tensor) merge engine ###
# The original implementation flattened all task vectors into one giant matrix
# (deepcopy + parameters_to_vector + torch.vstack), which needs >100GB RAM for a
# 7B model pair and gets OOM-killed in memory-limited containers. The helpers
# below compute the exact same results tensor-by-tensor and only keep one
# tensor per key in memory at a time. Public function signatures/return values
# are unchanged.

@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _ordered_keys(checks, remove_keys, keys_order=None):
    if keys_order is not None:
        keys = list(keys_order)
        if remove_keys:
            remove_set = set(remove_keys)
            keys = [k for k in keys if k not in remove_set]
        return keys
    keys = sorted(checks[0].keys())
    if remove_keys:
        remove_set = set(remove_keys)
        keys = [k for k in keys if k not in remove_set]
    return keys


def _stack_rows(checks, key):
    rows = []
    shape = None
    for check in checks:
        t = check[key]
        if shape is None:
            shape = t.shape
        rows.append(t.reshape(-1))
    return torch.stack(rows, dim=0), shape


def _kth_smallest_abs_values(checks, keys, K):
    """Equivalent of kthvalue(d - int(d*K)) on the flattened |task vector| for
    every task vector, computed with a streaming histogram over tensors.

    Keys are visited in the same order for all checks so that a caller passing
    lazily-evaluated mappings (e.g. mmap-backed checkpoints) can reuse cached
    per-key tensors across checks.
    Returns one scalar (0-dim) threshold tensor per check, in that check's dtype.
    """
    if K >= 1:
        K = K / 100
    d = sum(checks[0][key].numel() for key in keys)
    kth = d - int(d * K)
    if kth < 1:
        raise ValueError(f"invalid order statistic kth={kth} for d={d}, K={K}")

    chunk = 1 << 25  # bound temporary memory for large tensors (embed_tokens etc.)
    states = []
    for ti, check in enumerate(checks):
        dtype = check[keys[0]].dtype
        if dtype in (torch.bfloat16, torch.float16):
            states.append({"kind": "16", "dtype": dtype, "hist": torch.zeros(32768, dtype=torch.int64)})
        elif dtype == torch.float32:
            states.append({
                "kind": "32", "dtype": dtype,
                "hi": torch.zeros(65536, dtype=torch.int64),
                "lo": torch.zeros(65536, dtype=torch.int64),
                "hi_bucket": None, "kth_lo": None,
            })
        else:
            raise TypeError(f"Unsupported dtype for streaming TIES threshold: {dtype}")

    # Pass 1: 16-bit values -> full 16-bit abs histogram; fp32 -> high 16 bits.
    for key in tqdm(keys, desc="TIES threshold (pass 1/2)", unit="tensor"):
        for ti, check in enumerate(checks):
            st = states[ti]
            t = check[key]
            if t.dtype != st["dtype"]:
                t = t.to(st["dtype"])
            if st["kind"] == "16":
                bits = t.detach().reshape(-1).view(torch.int16)
                hist = st["hist"]
                for start in range(0, bits.numel(), chunk):
                    b = bits[start:start + chunk].to(torch.int64) & 0x7FFF
                    hist += torch.bincount(b, minlength=32768)
            else:
                bits = t.detach().reshape(-1).view(torch.int32)
                hi = st["hi"]
                for start in range(0, bits.numel(), chunk):
                    b = bits[start:start + chunk].to(torch.int64) & 0x7FFFFFFF
                    hi += torch.bincount(b >> 16, minlength=65536)

    for st in states:
        if st["kind"] == "16":
            continue
        hi_cum = torch.cumsum(st["hi"], dim=0)
        hi_bucket = int(torch.searchsorted(hi_cum, kth).item())
        less = int(hi_cum[hi_bucket - 1].item()) if hi_bucket > 0 else 0
        st["hi_bucket"] = hi_bucket
        st["kth_lo"] = kth - less

    # Pass 2 (fp32 only): resolve the low 16 bits inside the selected high bucket.
    if any(st["kind"] == "32" for st in states):
        for key in tqdm(keys, desc="TIES threshold (pass 2/2, fp32 low bits)", unit="tensor"):
            for ti, check in enumerate(checks):
                st = states[ti]
                if st["kind"] != "32":
                    continue
                t = check[key]
                if t.dtype != st["dtype"]:
                    t = t.to(st["dtype"])
                bits = t.detach().reshape(-1).view(torch.int32)
                lo = st["lo"]
                hi_bucket = st["hi_bucket"]
                for start in range(0, bits.numel(), chunk):
                    b = bits[start:start + chunk].to(torch.int64) & 0x7FFFFFFF
                    sel = (b >> 16) == hi_bucket
                    if sel.any():
                        lo += torch.bincount(b[sel] & 0xFFFF, minlength=65536)

    thresholds = []
    for st in states:
        dtype = st["dtype"]
        if st["kind"] == "16":
            cum = torch.cumsum(st["hist"], dim=0)
            idx = int(torch.searchsorted(cum, kth).item())
            thresholds.append(torch.tensor([idx], dtype=torch.int16).view(dtype)[0])
        else:
            lo_cum = torch.cumsum(st["lo"], dim=0)
            lo_bucket = int(torch.searchsorted(lo_cum, st["kth_lo"]).item())
            full_bits = (st["hi_bucket"] << 16) | lo_bucket
            thresholds.append(torch.tensor([full_bits], dtype=torch.int32).view(dtype)[0])
    return thresholds


def _masked_rows(checks, key, thresholds):
    """Per-key equivalent of topk_values_mask over the flattened matrix."""
    rows = []
    shape = None
    for ti, check in enumerate(checks):
        t = check[key]
        if shape is None:
            shape = t.shape
        flat = t.reshape(-1)
        thr = thresholds[ti]
        if thr.dtype != t.dtype or thr.device != flat.device:
            thr = thr.to(dtype=t.dtype, device=flat.device)
        rows.append(flat * (flat.abs() >= thr))
    return torch.stack(rows, dim=0), shape


def _majority_sign(checks, keys, thresholds, vote_fn, desc):
    pos = 0
    neg = 0
    for key in tqdm(keys, desc=desc + " | sign vote", unit="tensor"):
        rows, _ = vote_fn(key)
        s = rows.sum(dim=0)
        pos += int((s > 0).sum().item())
        neg += int((s < 0).sum().item())
    if pos > neg:
        return 1
    if neg > pos:
        return -1
    return 0


def _disjoint_merge_key(rows, shape, merge_func, majority):
    s = rows.sum(dim=0)
    final_signs = torch.sign(s)
    if majority != 0:
        final_signs[final_signs == 0] = majority
    with _quiet():
        merged_flat = disjoint_merge(rows, merge_func, final_signs)
    return merged_flat.reshape(shape)


def _streaming_ties_merge(checks, keys, thresholds, merge_func, desc):
    def vote_fn(key):
        return _masked_rows(checks, key, thresholds)
    majority = _majority_sign(checks, keys, thresholds, vote_fn, desc)
    merged = OrderedDict()
    for key in tqdm(keys, desc=desc + " | merge", unit="tensor"):
        rows, shape = _masked_rows(checks, key, thresholds)
        merged[key] = _disjoint_merge_key(rows, shape, merge_func, majority)
    return merged


def _streaming_metagpt(checks, keys, desc):
    dtype = checks[0][keys[0]].dtype
    dist = torch.zeros(len(checks), dtype=torch.float64)
    for key in tqdm(keys, desc=desc + " | norms", unit="tensor"):
        rows, _ = _stack_rows(checks, key)
        sq = rows ** 2
        dist += sq.sum(dim=1, dtype=torch.float32).to(torch.float64)
    dist = dist.to(dtype=dtype)
    dist_sum = dist.sum()
    scale_factor = dist / dist_sum
    print(scale_factor)
    merged = OrderedDict()
    for key in tqdm(keys, desc=desc + " | merge", unit="tensor"):
        rows, shape = _stack_rows(checks, key)
        scaled = rows * scale_factor.to(dtype=rows.dtype).unsqueeze(1)
        merged[key] = scaled.sum(dim=0).reshape(shape)
    return merged


def _drop_rows(checks, key, K):
    rows, shape = _stack_rows(checks, key)
    drop_mask = torch.bernoulli(torch.full_like(input=rows, fill_value=K))
    drop_tv = rows * drop_mask
    return drop_tv / K, shape


### Start of Ties Merging ###
def do_merging(ft_checks, K=20, merge_func="dis-mean", lamda=1, alpha=0.5, keys_order=None):
    """
        [INPUT]

        ft_checks is a list of dicts, each dict is a state_dict

        K = 20 (bigger K conserve more params)

        merge_func = "dis-mean" # "dis-sum" "dis-max"

        lamda = 1

        [OUTPUT]

        merged_state_dict
    """
    remove_keys = []
    checks = ft_checks
    keys = _ordered_keys(checks, remove_keys, keys_order)
    print(f"ties merging (streaming): {len(keys)} tensors, K={K}, merge_func={merge_func}")
    thresholds = _kth_smallest_abs_values(checks, keys, K)
    merged_state_dict = _streaming_ties_merge(
        checks, keys, thresholds, merge_func=merge_func, desc="ties"
    )
    if lamda != 1:
        for key in merged_state_dict:
            merged_state_dict[key] = merged_state_dict[key] * lamda
    return merged_state_dict
### End of Ties Merging ###

def do_merging_strategy(ft_checks, strategy, K=20, alpha=0.5, keys_order=None):
    remove_keys = []
    checks = ft_checks

    if K > 1:
        K /= 100
    assert K > 0

    keys = _ordered_keys(checks, remove_keys, keys_order)
    print(f"merging strategy '{strategy}' (streaming): {len(keys)} tensors, K={K}")

    if strategy in ('task_arithmetic', 'average'):
        merged = OrderedDict()
        for key in tqdm(keys, desc=f"{strategy} | merge", unit="tensor"):
            rows, shape = _stack_rows(checks, key)
            merged[key] = rows.mean(dim=0).reshape(shape)
        return merged
    elif strategy == 'metagpt':
        print("Model Exclusive Task Arithmetic...")
        return _streaming_metagpt(checks, keys, desc=strategy)
    elif strategy == 'dare_ties':
        rng_state = torch.random.get_rng_state()
        majority = _majority_sign(
            checks, keys, None,
            lambda key: _drop_rows(checks, key, K),
            desc="dare_ties",
        )
        # Replay the exact same Bernoulli draws for the merge pass.
        torch.random.set_rng_state(rng_state)
        merged = OrderedDict()
        for key in tqdm(keys, desc="dare_ties | merge", unit="tensor"):
            rows, shape = _drop_rows(checks, key, K)
            merged[key] = _disjoint_merge_key(rows, shape, "dis-sum", majority)
        return merged
    elif strategy in ('dare_linear', 'drop_linear'):
        merged = OrderedDict()
        for key in tqdm(keys, desc=f"{strategy} | merge", unit="tensor"):
            rows, shape = _drop_rows(checks, key, K)
            merged[key] = rows.mean(dim=0).reshape(shape)
        return merged
    elif strategy == 'ties':
        thresholds = _kth_smallest_abs_values(checks, keys, K)
        return _streaming_ties_merge(
            checks, keys, thresholds, merge_func="dis-sum", desc="ties"
        )
    else:
        raise NotImplementedError(f'strategy [{strategy}] is not implemented')

### Start of Model Exclusive Task Arithmetic ###
def do_merging_metagpt(ft_checks):
    """
        [INPUT]

        ft_checks is a list of dicts, each dict is a state_dict

        [OUTPUT]

        merged_state_dict
    """
    keys = _ordered_keys(ft_checks, [])
    print("Model Exclusive Task Arithmetic...")
    return _streaming_metagpt(ft_checks, keys, desc="metagpt")
### End of Model Exclusive Task Arithmetic ###

def convert_delta_to_ft(delta_weights):
    """
        input: delta_weights in our script.

        output: (ft_checks, unique) .
            ft_checks: a list of state_dicts that can be the input of func `do_merging()`.
            uniques: keys that are unique (that only appear once)
    """

    # first, we check the keys are the same, and get the length.
    N = -1
    for key in delta_weights.keys():
        N = max(N, len(delta_weights[key]))
    assert N > 0

    
    ft_checks = [{} for _ in range(N)]
    uniques = {}
    for key in delta_weights.keys():
        if len(delta_weights[key]) == N:
            for i in range(N):
                ft_checks[i][key] = delta_weights[key][i]
        else:
            assert len(delta_weights[key]) == 1
            uniques[key] = delta_weights[key][0]
    
    return (ft_checks, uniques)


def demo():
    ft_a = {'x': torch.Tensor([1,2,3]), 'y': torch.Tensor([4,5,6])}
    ft_b = {'x': torch.Tensor([-1,2,3]), 'y': torch.Tensor([0,0,0])}
    print(do_merging([ft_a, ft_b], K=0.9)) # bigger K conserve more params
    # import ipdb; ipdb.set_trace();
    
def merge2():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--model1', type=str, required=True)
    parser.add_argument('--model2', type=str, required=True)
    parser.add_argument('--strategy', type=str, required=True)
    parser.add_argument('-K', type=float, default=1.0)

    args = parser.parse_args()
    
    model1 = torch.load(args.model1)
    model2 = torch.load(args.model2)

    working_dtype = torch.bfloat16
    for key in model1:
        model1[key] = model1[key].to(working_dtype)
    for key in model2:
        model2[key] = model2[key].to(working_dtype)
    

    # import ipdb; ipdb.set_trace();

    merged = do_merging_strategy([model1, model2], args.strategy, K=args.K)
    torch.save(merged, args.output)
if __name__ == '__main__':
    # demo()
    merge2()