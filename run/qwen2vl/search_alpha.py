"""
AdaMMS 无监督 α 搜索脚本（独立实现，不依赖原仓库 view_ppl_file）

论文 Algorithm 1:
  对每个内部候选 α_i (i=1..n-2)，计算差分分数:
    D_i = sum(|resp_i != resp_{i-1}|) + sum(|resp_i != resp_{i+1}|)
  选 D 最小的 α（相邻回复一致性最高）。

差分度量: Exact Match（大小写不敏感逐条比较生成回复）。
样本数: 每任务随机抽 100 条（seed=2，所有 α 共用同一组索引）。

用法:
  python search_alpha.py --logs-dir /root/autodl-fs/results/adamms/adamms/lmms_eval_logs \
    --tasks ok_vqa gqa vizwiz_vqa_val --sample 100

注意:
  - 本脚本只负责解析 lmms-eval 的 --log_samples 日志，不负责生成回复。
  - VLMEvalKit 的 5 个数据集（MMMU/MME/MMStar/OCRBench/TextVQA）日志格式不同，
    如需对它们搜索 α，需额外适配 VLMEvalKit 的日志结构。
  - 论文中 Qwen 对的搜索任务列表为: MMMU_DEV_VAL, OCRBench, ScienceQA_VAL,
    TextVQA_VAL, MME, SEEDBench_IMG（见 diff2 脚本 task_list_exact）；
    本仓库已把 SEEDBench_IMG 替换为 MMStar（VLMEvalKit 数据集名 `MMStar`）。
    其中 ScienceQA_VAL 不在 Table 1 的 8 数据集内，可选。
"""

import os
import re
import json
import glob
import argparse
import random
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


def find_log_file(logs_dir, task, alpha_tag):
    """在 logs_dir 下查找对应 task + alpha_tag 的 log_samples json 文件。

    lmms-eval 输出结构示例:
      {logs_dir}/{task}/{timestamp}_{task}_{suffix}_log.json
    其中 suffix 含 alpha_tag。
    """
    task_dir = os.path.join(logs_dir, task)
    if not os.path.isdir(task_dir):
        return None

    # 匹配包含 alpha_tag 的 json 文件
    pattern = os.path.join(task_dir, f"*{alpha_tag}*_log.json")
    files = sorted(glob.glob(pattern))
    if files:
        return files[-1]  # 取最新的

    # 也尝试不带 _log 后缀的
    pattern2 = os.path.join(task_dir, f"*{alpha_tag}*.json")
    files = sorted(glob.glob(pattern2))
    # 排除 results.json
    files = [f for f in files if not f.endswith("results.json")]
    if files:
        return files[-1]

    return None


def load_log(path):
    with open(path, "r") as f:
        return json.load(f)


def extract_predictions(log_data):
    """从 lmms-eval log_samples json 中提取 prediction 列表。

    lmms-eval 的 log json 是一个列表，每条记录含 'prediction' 字段。
    """
    if isinstance(log_data, list):
        return [str(doc.get("prediction", "")) for doc in log_data]
    elif isinstance(log_data, dict) and "logs" in log_data:
        return [str(doc.get("prediction", "")) for doc in log_data["logs"]]
    else:
        return []


def exact_match_diff(resps_a, resps_b):
    """计算两条回复列表中位置不同（不等于）的个数。"""
    n = min(len(resps_a), len(resps_b))
    return sum(
        1 for j in range(n)
        if str(resps_a[j]).strip().lower() != str(resps_b[j]).strip().lower()
    )


def search_task(logs_dir, task, alpha_list, sample=100, seed=2):
    """对单个 task，在 alpha_list 上计算差分分数并选最优 α。

    返回: (best_alpha, differences_dict, alpha_sorted)
    """
    random.seed(seed)

    # 加载每个 alpha 的 prediction
    resps_by_alpha = {}
    for alpha in alpha_list:
        alpha_tag = f"alpha{alpha}"
        log_file = find_log_file(logs_dir, task, alpha_tag)
        if log_file is None:
            print(f"  [WARN] task={task} alpha={alpha}: 日志文件未找到 (tag={alpha_tag})")
            continue
        data = load_log(log_file)
        resps = extract_predictions(data)
        if not resps:
            print(f"  [WARN] task={task} alpha={alpha}: 日志为空或无 prediction 字段 ({log_file})")
            continue
        resps_by_alpha[alpha] = resps

    if len(resps_by_alpha) < 3:
        print(f"  [WARN] task={task}: 有效 alpha 数量={len(resps_by_alpha)} < 3，无法搜索")
        return None, {}, []

    # 随机抽 100 条（所有 alpha 共用同一组索引）
    first_alpha = list(resps_by_alpha.keys())[0]
    total = len(resps_by_alpha[first_alpha])
    if sample and sample < total:
        sample_idx = random.sample(range(total), int(sample))
    else:
        sample_idx = list(range(total))

    for alpha in resps_by_alpha:
        resps_by_alpha[alpha] = [resps_by_alpha[alpha][i] for i in sample_idx if i < len(resps_by_alpha[alpha])]

    # 排序 alpha
    alpha_sorted = sorted(resps_by_alpha.keys(), key=float)

    # 论文 Algorithm 1: D_i = diff(cur, prev) + diff(cur, next)，只对内部候选计算
    # diff = sum(|cur != prev|) + sum(|cur != next|)
    diff_scores = {}
    for i in range(1, len(alpha_sorted) - 1):
        cur = alpha_sorted[i]
        prev = alpha_sorted[i - 1]
        nxt = alpha_sorted[i + 1]
        d_prev = exact_match_diff(resps_by_alpha[cur], resps_by_alpha[prev])
        d_next = exact_match_diff(resps_by_alpha[cur], resps_by_alpha[nxt])
        diff_scores[cur] = d_prev + d_next

    if not diff_scores:
        print(f"  [WARN] task={task}: 无内部候选可计算差分")
        return None, {}, alpha_sorted

    # 选 D 最小的 alpha
    min_d = min(diff_scores.values())
    best_alphas = [a for a, d in diff_scores.items() if d == min_d]
    best_alpha = best_alphas[0]  # 多个取最小

    print(f"  task={task}: 差分分数={diff_scores}, 最优 α={best_alpha} (D={min_d})")
    return best_alpha, diff_scores, alpha_sorted


def main():
    parser = argparse.ArgumentParser(description="AdaMMS 无监督 α 搜索")
    parser.add_argument("--logs-dir", type=str, required=True,
                        help="lmms-eval --log_samples 输出目录")
    parser.add_argument("--tasks", type=str, nargs="+",
                        default=["ok_vqa", "gqa", "vizwiz_vqa_val"],
                        help="要搜索的任务列表")
    parser.add_argument("--alphas", type=str, nargs="+",
                        default=["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"],
                        help="α 候选列表")
    parser.add_argument("--sample", type=int, default=100,
                        help="每任务随机抽样数（默认 100，论文规定）")
    parser.add_argument("--seed", type=int, default=2,
                        help="随机种子（默认 2，与论文代码一致）")
    parser.add_argument("--output", type=str, default=None,
                        help="结果 JSON 输出路径")
    args = parser.parse_args()

    print(f"AdaMMS α 搜索: tasks={args.tasks}, alphas={args.alphas}, sample={args.sample}, seed={args.seed}")
    print(f"日志目录: {args.logs_dir}")
    print()

    results = {}
    for task in args.tasks:
        print(f"--- {task} ---")
        best_alpha, diff_scores, alpha_sorted = search_task(
            args.logs_dir, task, args.alphas, args.sample, args.seed
        )
        results[task] = {
            "best_alpha": best_alpha,
            "diff_scores": diff_scores,
            "alpha_sorted": alpha_sorted,
        }
        print()

    print("========== 搜索结果汇总 ==========")
    for task, info in results.items():
        print(f"  {task}: best α = {info['best_alpha']}")
    print()

    if args.output:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()
