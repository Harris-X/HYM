
# 7B version

import os
import sys
import json
from contextlib import ExitStack
import torch
import safetensors.torch
from safetensors import safe_open
from tqdm import tqdm
import argparse

try:
    from ties_merging import do_merging, do_merging_strategy
except:
    print("ties_merging.py not found, couldn't perform ties-merging.")

OUTPUT_PATH = "converted-minicpm2qwen"

CKPT_PATH = {
    "cogvlm_chat": "/yeesuanAI05/thumt/dyy/model/cogvlm-base-490-hf", #"/yeesuanAI05/thumt/dyy/model/cogvlm-chat-hf",
    "cogvlm_grounding": "/yeesuanAI05/thumt/dyy/model/cogvlm-grounding-generalist-hf",
    "llava": "/yeesuanAI05/thumt/dyy/model/llava-v1.5-7b",
    "sharegpt": "/yeesuanAI05/thumt/dyy/model/ShareGPT4V-7B-llava",
    "vicuna-v1.5": "/yeesuanAI05/thumt/cc/checkpoints/vicuna-7b-v1.5",
    "qwen2-7B": os.environ.get("QWEN2_7B_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/Qwen2-7B-Instruct")),
    "qwen2_vl": os.environ.get("QWEN2_VL_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/Qwen2-VL-7B-Instruct")),
    "llava-onevision-qwen" : os.environ.get("LLAVA_OV_PATH", os.path.expanduser("~/autodl-fs/AdaMMS_downloaded_models/llava-onevision-qwen2-7b-si"))
}

INDEX_FILENAME = {
    "cogvlm_chat": "model.safetensors.index.json",
    "cogvlm_grounding": "model.safetensors.index.json",
    "llava": "pytorch_model.bin.index.json",
    "sharegpt": "pytorch_model.bin.index.json",
    "vicuna-v1.5": "pytorch_model.bin.index.json",
    "llava-onevision-qwen": "model.safetensors.index.json",
    "qwen2_vl" : "model.safetensors.index.json",
    "qwen2-7B": "model.safetensors.index.json"
}

N = 28 # layers count


def load_pytorch_weights(base_path, file_list):
    weights = {}
    for file in file_list:
        path = os.path.join(base_path, file)
        x = torch.load(path)
        weights.update(x)
    return weights
def load_safetensors_weights(base_path, file_list):
    weights = {}
    for file in file_list:
        path = os.path.join(base_path, file)
        x = safetensors.torch.load_file(path)
        weights.update(x)
    return weights

qwen_file_list = ['model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors']
vicuna_file_list = ['pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin']
llama_file_list = ['pytorch_model-00001-of-00003.bin', 'pytorch_model-00002-of-00003.bin', 'pytorch_model-00003-of-00003.bin']
def load_llama_weights(base_path, file_list=llama_file_list):
    return load_pytorch_weights(base_path, file_list)

def load_qwen_weights(base_path, file_list=qwen_file_list):
    return load_safetensors_weights(base_path, file_list)


llava_file_list = ['pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin']
def load_llava_weights(base_path, file_list=llava_file_list):
    return load_pytorch_weights(base_path, file_list)

mplug_owl_file_list_template = "pytorch_model-{}-of-33.bin"
mplug_owl_file_list = [mplug_owl_file_list_template.format(str(i+1)) for i in range(33)]
def load_mplug_owl_weights(base_path, file_list=mplug_owl_file_list):
    return load_pytorch_weights(base_path, file_list)

cogvlm_file_list = ['model-00001-of-00008.safetensors', 'model-00002-of-00008.safetensors', 'model-00003-of-00008.safetensors', 'model-00004-of-00008.safetensors', 'model-00005-of-00008.safetensors', 'model-00006-of-00008.safetensors', 'model-00007-of-00008.safetensors', 'model-00008-of-00008.safetensors']
def load_cogvlm_weights(base_path, file_list=cogvlm_file_list):
    return load_safetensors_weights(base_path, file_list)

qwenvl_file_list = ['model-00001-of-00005.safetensors', 'model-00002-of-00005.safetensors', 'model-00003-of-00005.safetensors', 'model-00004-of-00005.safetensors', 'model-00005-of-00005.safetensors']
def load_qwenvl_weights(base_path, file_list=qwenvl_file_list):
    return load_safetensors_weights(base_path, file_list)

llava_onevision_qwen_file_list = ['model-00001-of-00004.safetensors', 'model-00002-of-00004.safetensors', 'model-00003-of-00004.safetensors', 'model-00004-of-00004.safetensors']
def load_minicpm_weights(base_path, file_list=llava_onevision_qwen_file_list):
    return load_safetensors_weights(base_path, file_list)


def need_merge_llava(name:str) -> bool:
    if name in ['lm_head.weight', 'model.embed_tokens.weight' ]:
        return True
    if name in [ 'model.norm.weight']:
        return True   
    if name.startswith("model.layers."):
        if name.endswith(".self_attn.rotary_emb.inv_freq"):
            return False
        return True
    return False
    
def create_soft_link(source_path, link_path):
    # Check if source path exists
    if not os.path.exists(source_path):
        print(f"Error: Source path '{source_path}' does not exist.")
        return

    # Check if link path exists, if not create it
    if not os.path.exists(link_path):
        os.makedirs(link_path)
        print(f"Created directory '{link_path}'")

    # Iterate through all files and directories in the source path
    for item in os.listdir(source_path):
        source_item = os.path.join(source_path, item)
        link_item = os.path.join(link_path, item)

        # Skip files that end with '.bin'
        if item.endswith('.bin'):
            print(f"Skipping '{item}' as it ends with '.bin'")
            continue

        # If it's a file, create a symbolic link
        if os.path.isfile(source_item):
            try:
                if os.path.lexists(link_item):
                    # Never replace already-written merged shards (or any existing file).
                    print(f"Keeping existing '{link_item}' (not re-linking to '{source_item}')")
                    continue
                os.symlink(source_item, link_item)
                print(f"Created soft link '{link_item}' -> '{source_item}'")
            except OSError as e:
                print(f"Error creating soft link for '{item}': {e}")

        # If it's a directory, ignore it
        elif os.path.isdir(source_item):
            continue

def need_merge(name:str) -> bool:
    if name in ['model.norm.weight']:
        return True
    if name in ['lm_head.weight', 'model.embed_tokens.weight']:
        return False
    if name.startswith("model.layers."):
        if name.endswith(".self_attn.rotary_emb.inv_freq"):
            return False
        return True
    return False

class LazySafetensorsCheckpoint:
    """Read-only view over a sharded safetensors checkpoint.

    Tensors are fetched one key at a time through safetensors' mmap-based
    reader instead of loading every shard into RAM at once.
    """

    def __init__(self, base_path, index_filename="model.safetensors.index.json"):
        self.base_path = base_path
        idx_path = os.path.join(base_path, index_filename)
        if not os.path.isfile(idx_path) or os.path.getsize(idx_path) == 0:
            raise RuntimeError(f"checkpoint index missing or empty: {idx_path} (模型文件可能损坏, 请重新下载)")
        try:
            with open(idx_path, "r") as f:
                self.weight_map = json.load(f)["weight_map"]
        except json.JSONDecodeError as e:
            raise RuntimeError(f"checkpoint index is not valid JSON: {idx_path} ({e})") from e
        self._stack = ExitStack()
        self._handles = {}

    def _handle(self, fname):
        if fname not in self._handles:
            self._handles[fname] = self._stack.enter_context(
                safe_open(os.path.join(self.base_path, fname), framework="pt", device="cpu")
            )
        return self._handles[fname]

    def keys(self):
        return self.weight_map.keys()

    def __contains__(self, key):
        return key in self.weight_map

    def __getitem__(self, key):
        return self._handle(self.weight_map[key]).get_tensor(key)

    def close(self):
        self._stack.close()
        self._handles = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class SingleKeyCache:
    """Cache the most recently read base tensor (the merge engine visits all
    task vectors for one key back-to-back, so this halves base-file reads)."""

    def __init__(self, reader):
        self._reader = reader
        self._key = None
        self._val = None

    def __getitem__(self, key):
        if key != self._key:
            self._val = self._reader[key]
            self._key = key
        return self._val

    def clear(self):
        self._key = None
        self._val = None


class LazyTaskVector:
    """model[key] - base[key], evaluated on demand for the selected keys."""

    def __init__(self, model, base, keys):
        self._model = model
        self._base = base
        self._keys = list(keys)

    def keys(self):
        return self._keys

    def __contains__(self, key):
        return key in self._keys

    def __getitem__(self, key):
        return self._model[key] - self._base[key]


def convert(args):
    global OUTPUT_PATH
    alpha = args.alpha
    interpolation = args.interpolation
    print("interpolation----",interpolation)
    if args.output is not None:
        OUTPUT_PATH = args.output
    else: # when --output is not provided
        # Default path name
        if alpha != 1.0:
            assert alpha != 0
            OUTPUT_PATH = OUTPUT_PATH + f"-alpha-{alpha}"
        if interpolation:
            OUTPUT_PATH = OUTPUT_PATH + "-interpolation"
    print(f"Merging output path: {OUTPUT_PATH}")

    if args.strategy:
        # Streaming path: never materialise the full checkpoints or the full
        # task vectors; task-vector entries and merged tensors are produced
        # per key and written out shard by shard (same math as upstream).
        with LazySafetensorsCheckpoint(CKPT_PATH["qwen2_vl"], INDEX_FILENAME["qwen2_vl"]) as qwen_vl, \
             LazySafetensorsCheckpoint(CKPT_PATH["llava-onevision-qwen"], INDEX_FILENAME["llava-onevision-qwen"]) as llava_ov, \
             LazySafetensorsCheckpoint(CKPT_PATH["qwen2-7B"], INDEX_FILENAME["qwen2-7B"]) as base:
            merge_keys = [key for key in qwen_vl.keys() if need_merge_llava(key)]
            missing_ov = [key for key in merge_keys if key not in llava_ov]
            missing_base = [key for key in merge_keys if key not in base]
            if missing_ov or missing_base:
                raise KeyError(
                    f"Missing keys: in llava-onevision={missing_ov[:5]}, in base={missing_base[:5]}"
                )

            base_view = SingleKeyCache(base)
            llava_merge = LazyTaskVector(qwen_vl, base_view, merge_keys)
            sharegpt_merge = LazyTaskVector(llava_ov, base_view, merge_keys)

            print(f"Merging {len(merge_keys)} tensors with strategy={args.strategy} "
                  f"(lazy streaming from safetensors, no full-model RAM load)...")
            if args.strategy == 'ties':
                merged = do_merging([llava_merge, sharegpt_merge], merge_func="sum",
                                    K=args.K, alpha=args.tiesalpha)
            else:
                merged = do_merging_strategy([llava_merge, sharegpt_merge], args.strategy,
                                             K=args.K, alpha=args.tiesalpha)

            print("Saving (streaming shards)...")
            metadata = {'format': 'pt'}
            os.makedirs(OUTPUT_PATH, exist_ok=True)
            shard_to_keys = {}
            for key, shard in qwen_vl.weight_map.items():
                shard_to_keys.setdefault(shard, []).append(key)

            save_path = os.path.join(OUTPUT_PATH, qwenvl_file_list[-1])
            for file in tqdm(qwenvl_file_list, desc="Saving shards", unit="shard"):
                shard_state = {}
                for key in tqdm(shard_to_keys.get(file, []), desc=f"  {file}",
                                unit="tensor", leave=False):
                    if key in merged:
                        # merged task vector + base, exactly as upstream
                        shard_state[key] = merged.pop(key) + base[key]
                    else:
                        # e.g. visual tower / rotary inv_freq: copied from qwen2_vl
                        shard_state[key] = qwen_vl[key]
                save_path = os.path.join(OUTPUT_PATH, file)
                if os.path.lexists(save_path):
                    # Remove stale symlink/file before writing the merged shard.
                    os.remove(save_path)
                safetensors.torch.save_file(shard_state, save_path, metadata)
                del shard_state

            create_soft_link(source_path=CKPT_PATH["qwen2_vl"], link_path=OUTPUT_PATH)
            print("Convert Done.")
            print(save_path)
        return

    print("Loading...")
    llava = load_qwenvl_weights(CKPT_PATH["qwen2_vl"])
    sharegpt = load_minicpm_weights(CKPT_PATH['llava-onevision-qwen'])

    print("Merging...")
    cogvlm_diff = {}
    if interpolation:
        for key in sharegpt:
            llava_key = key

            if need_merge_llava(llava_key):
                llava[llava_key] *= 1 - alpha

            cogvlm_diff[key] = (sharegpt[key] * alpha) if need_merge(key) else 0

    # save
    print("Saving...")
    metadata = {'format': 'pt'}
    llava_index_path = os.path.join(CKPT_PATH["qwen2_vl"], INDEX_FILENAME["qwen2_vl"])
    with open(llava_index_path, "r") as f:
        llava_index = json.load(f)
        llava_index = llava_index["weight_map"]

    split_llava = {}
    for file in qwenvl_file_list:
        split_llava[file] = {}
    for key in llava_index:
        split_llava[llava_index[key]][key] = llava[key]
    save_path = os.path.join(OUTPUT_PATH, qwenvl_file_list[-1])
    for file in qwenvl_file_list:
        if not os.path.isdir(OUTPUT_PATH):
            os.makedirs(OUTPUT_PATH)
        save_path = os.path.join(OUTPUT_PATH, file)
        safetensors.torch.save_file(split_llava[file], save_path, metadata)

    create_soft_link(source_path=CKPT_PATH["qwen2_vl"], link_path=OUTPUT_PATH)

    print("Convert Done.")
    print(save_path)

if __name__ == "__main__":
   
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default=None, help="Output checkpoint path")
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--interpolation',default=False, action='store_true')
    parser.add_argument('--noLN', default=False, action='store_true')

    # other merging strategies
    parser.add_argument('--strategy', type=str, default='task_arithmetic')
    parser.add_argument('-K', type=float, default=0.5)
    parser.add_argument('--tiesalpha', type=float, default=0.5)

    args = parser.parse_args()

    # Only set default output if user didn't provide --output
    if args.output is None:
        args.output = os.path.expanduser(f"~/autodl-tmp/{args.strategy}-K-{str(args.K)}-llava2qwen")
    print(args)
    # if args.reverse:
    #     CKPT_PATH['llava'] ="/yeesuanAI05/thumt/dyy/model/ShareGPT4V-7B-llava"
    #     CKPT_PATH['sharegpt'] = "/yeesuanAI05/thumt/dyy/model/llava-v1.5-7b"
    

    convert(args)