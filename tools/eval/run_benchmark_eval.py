#!/usr/bin/env python3
"""
用 result_sample/benchmark.py 的 compute_metrics 对「有 GT 的样本子集」做模型对比评估。

支持 merged_v3.json（raw + repair_* + gt）的 GT 子集评估：
- 只统计 gt 非空且 gt != "noise" 的行
- 输出 overall/semantic/structural/diff/lev 均值
- 输出 improvement_over_raw（相对 raw 的提升）均值
- 可选按 raw–gt 相似度分层 / 仅 raw 差样本

用法（项目根目录）:
  python tools/eval/run_benchmark_eval.py --input outputs/outputs_v3/merged_v3.json --out_dir outputs/outputs_v3
  python tools/eval/run_benchmark_eval.py --raw_bad_only --raw_bad_threshold 0.5
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_KEYS_V3 = ["raw", "repair_1_5B", "repair_7B", "repair_1_5B_zeroshot", "repair_7B_zeroshot"]
METRIC_KEYS = ["semantic_sim", "structural_sim", "diff_sim", "lev_sim", "overall_score"]
STRATUM_LOW, STRATUM_MID = 0.5, 0.7  # raw_gt_sim < 0.5 差, 0.5~0.7 中, >=0.7 好


def load_compute_metrics():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "benchmark", ROOT / "result_sample" / "benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_metrics


def load_sanitize_single_formula():
    """Reuse the same wrapper-stripping logic as compile metrics."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "pipeline_metrics", ROOT / "tools" / "eval" / "pipeline_metrics.py"
    )
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    return getattr(pm, "sanitize_single_formula", None)


def load_is_defined_pred_has_valid_gt():
    """Spec: is_defined_pred(s), has_valid_gt(row). 使用正常 import 避免 importlib + dataclass 在 Py3.9 下问题."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from tools.eval.benchmark import is_defined_pred, has_valid_gt
        return is_defined_pred, has_valid_gt
    except Exception:
        return None, None


def main():
    parser = argparse.ArgumentParser(description="用 benchmark 标准评估并对比模型（GT 子集）。默认适配 merged_v3.json")
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "outputs_v3" / "merged_v3.json", help="输入 JSON（如 merged_v3.json）")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "outputs_v3", help="输出目录")
    parser.add_argument("--models", nargs="*", default=None, help="模型键（默认 v3: raw repair_1_5B repair_7B repair_1_5B_zeroshot repair_7B_zeroshot）")
    parser.add_argument("--raw_key", type=str, default="raw", help="raw 键名（用于 improvement_over_raw 与分层）")
    parser.add_argument("--sanitize_wrappers", action="store_true", help="评估前先剥掉 \\[\\]/equation*/align* 等 display 外壳（更公平）")
    parser.add_argument("--confident_only", action="store_true", help="仅对 align_confident 为 True 的行算均值")
    parser.add_argument("--complete_only", action="store_true", help="仅对「所有模型都有预测」的行算均值，保证公平比较")
    parser.add_argument("--raw_bad_only", action="store_true", help="仅对「raw 与 gt 相似度低」的行算均值与排名，更公平比较修复模型")
    parser.add_argument("--raw_bad_threshold", type=float, default=0.5, help="raw_gt_sim 低于此阈值视为 raw 差（配合 --raw_bad_only）")
    parser.add_argument("--output_suffix", type=str, default="", help="summary/csv 文件名后缀，如 _by_position 得 summary_benchmark_by_position.txt")
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if not input_path.exists():
        print(f"输入不存在: {input_path}")
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_keys = args.models if args.models else MODEL_KEYS_V3

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # merged_v3.json 是 {"formulas":[...]}，兼容 list 直读
    rows = data.get("formulas", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        rows = [rows]

    compute_metrics = load_compute_metrics()
    sanitize_single_formula = load_sanitize_single_formula() if args.sanitize_wrappers else None
    is_defined_pred_fn, has_valid_gt_fn = load_is_defined_pred_has_valid_gt()
    is_defined_pred_fn = is_defined_pred_fn or (lambda s: bool((s or "").strip()) and (s or "").strip().lower() != "noise")
    has_valid_gt_fn = has_valid_gt_fn or (lambda r: is_defined_pred_fn(r.get("gt")))

    # 逐条、逐模型算指标。Spec: D_gt_k = { row | has_valid_gt(row) AND is_defined_pred(row[k]) }
    per_line: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not has_valid_gt_fn(row):
            continue
        gt = (row.get("gt") or "").strip()
        gt_for_eval = sanitize_single_formula(gt) if sanitize_single_formula else gt
        align_confident = row.get("align_confident", True)
        for model in model_keys:
            pred = (row.get(model) or "").strip()
            if not is_defined_pred_fn(row.get(model)):
                continue
            pred_for_eval = sanitize_single_formula(pred) if sanitize_single_formula else pred
            m = compute_metrics(pred_for_eval, gt_for_eval)
            per_line.append({
                "idx": idx,
                "model": model,
                "raw": row.get(args.raw_key) or "",
                "pred": pred,
                "gt": gt,
                "pred_eval": pred_for_eval,
                "gt_eval": gt_for_eval,
                "align_confident": align_confident,
                "semantic_sim": m.semantic_sim,
                "structural_sim": m.structural_sim,
                "diff_sim": m.diff_sim,
                "lev_sim": m.lev_sim,
                "overall_score": m.overall_score,
            })

    # D_gt_common = { row | has_valid_gt(row) AND 对所有 k 均 is_defined_pred(row[k]) }
    idx_gt_common: set = set()
    for idx, row in enumerate(rows):
        if not has_valid_gt_fn(row):
            continue
        if all(is_defined_pred_fn(row.get(m)) for m in model_keys):
            idx_gt_common.add(idx)
    n_common = len(idx_gt_common)

    # 可选：仅对「所有模型都有预测」的行参与均值（避免某模型空预测行数不同导致不公平）
    if args.complete_only:
        per_line = [r for r in per_line if r["idx"] in idx_gt_common]

    # 每行 raw（pix2tex）与 gt 的相似度，用于「相对 raw 改进」和分层
    raw_score_by_idx: Dict[int, float] = {}
    for rec in per_line:
        if rec["model"] == args.raw_key:
            raw_score_by_idx[rec["idx"]] = rec["overall_score"]
    for rec in per_line:
        raw_s = raw_score_by_idx.get(rec["idx"], 0.0)
        rec["raw_gt_sim"] = raw_s
        rec["improvement_over_raw"] = (rec["overall_score"] - raw_s) if rec["model"] != args.raw_key else 0.0
        if raw_s < STRATUM_LOW:
            rec["stratum"] = "raw_bad"
        elif raw_s < STRATUM_MID:
            rec["stratum"] = "raw_mid"
        else:
            rec["stratum"] = "raw_good"

    # 按模型汇总均值（可选：仅 align_confident、仅 raw 差）
    by_model: Dict[str, List[float]] = {k: {mk: [] for mk in METRIC_KEYS} for k in model_keys}
    by_model_improvement: Dict[str, List[float]] = {k: [] for k in model_keys}
    by_model_by_stratum: Dict[str, Dict[str, List[float]]] = {k: {"raw_bad": [], "raw_mid": [], "raw_good": []} for k in model_keys}
    for rec in per_line:
        if args.confident_only and not rec.get("align_confident", True):
            continue
        use_for_mean = rec["raw_gt_sim"] < args.raw_bad_threshold if args.raw_bad_only else True
        m = rec["model"]
        st = rec.get("stratum", "raw_mid")
        if st in by_model_by_stratum[m]:
            by_model_by_stratum[m][st].append(rec["overall_score"])
        if use_for_mean:
            for mk in METRIC_KEYS:
                by_model[m][mk].append(rec[mk])
            by_model_improvement[m].append(rec["improvement_over_raw"])

    summary: Dict[str, Dict[str, float]] = {}
    n_per_model: Dict[str, int] = {}
    for m in model_keys:
        summary[m] = {}
        for mk in METRIC_KEYS:
            arr = by_model[m][mk]
            summary[m][f"{mk}_mean"] = sum(arr) / len(arr) if arr else 0.0
        n_per_model[m] = len(by_model[m][METRIC_KEYS[0]])
        arr_imp = by_model_improvement[m]
        summary[m]["improvement_over_raw_mean"] = sum(arr_imp) / len(arr_imp) if arr_imp else 0.0

    # D_gt_common 上再算一遍同样指标（公平对比）
    by_model_common: Dict[str, Dict[str, List[float]]] = {k: {mk: [] for mk in METRIC_KEYS} for k in model_keys}
    for rec in per_line:
        if rec["idx"] not in idx_gt_common:
            continue
        m = rec["model"]
        for mk in METRIC_KEYS:
            by_model_common[m][mk].append(rec[mk])
    summary_common: Dict[str, Dict[str, float]] = {}
    for m in model_keys:
        summary_common[m] = {}
        for mk in METRIC_KEYS:
            arr = by_model_common[m][mk]
            summary_common[m][f"{mk}_mean"] = sum(arr) / len(arr) if arr else 0.0

    # 排名（按 overall_score_mean 与 按 improvement_over_raw_mean）
    ranking = sorted(
        [(summary[m]["overall_score_mean"], m) for m in model_keys],
        reverse=True,
    )
    ranking_improvement = sorted(
        [(summary[m]["improvement_over_raw_mean"], m) for m in model_keys],
        reverse=True,
    )

    # 控制台输出
    n_used = len(by_model[model_keys[0]][METRIC_KEYS[0]]) if model_keys else 0
    suffix = []
    if args.confident_only:
        suffix.append("仅 align_confident")
    if args.complete_only:
        suffix.append("仅全模型有预测")
    if args.raw_bad_only:
        suffix.append(f"仅 raw_gt_sim<{args.raw_bad_threshold}（raw 差）")
    print("========== Benchmark 模型对比 ==========")
    print(f"样本数: {len(rows)} 条，参与均值: {n_used} 条 x {len(model_keys)} 模型" + (" (" + ", ".join(suffix) + ")" if suffix else "") + "\n")
    print("均值 (overall_score 等):")
    for mk in METRIC_KEYS:
        key = f"{mk}_mean"
        line = "  " + " | ".join(f"{m}: {summary[m][key]:.4f}" for m in model_keys)
        print(f"  {mk}:")
        print(line)
    print("\n相对 raw 的改进 (improvement_over_raw_mean, 修复模型才有意义):")
    print("  " + " | ".join(f"{m}: {summary[m]['improvement_over_raw_mean']:+.4f}" for m in model_keys))
    print("\n排名 (overall_score_mean):")
    for r, (score, m) in enumerate(ranking, 1):
        print(f"  {r}. {m}: {score:.4f}")
    print("\n排名 (improvement_over_raw_mean，谁相对 raw 提升最多):")
    for r, (imp, m) in enumerate(ranking_improvement, 1):
        print(f"  {r}. {m}: {imp:+.4f}")
    print("\n按 raw–gt 相似度分层 (overall_score 均值，全样本):")
    for st in ["raw_bad", "raw_mid", "raw_good"]:
        counts = [len(by_model_by_stratum[m][st]) for m in model_keys]
        n_st = max(counts) if counts else 0
        if n_st == 0:
            continue
        line = "  " + " | ".join(f"{m}: {sum(by_model_by_stratum[m][st])/len(by_model_by_stratum[m][st]):.4f}" if by_model_by_stratum[m][st] else f"{m}: -" for m in model_keys)
        print(f"  {st} (n≈{n_st}): {line}")

    # 写 summary 文本（可选后缀，如 eval_by_position 时用 _by_position）
    file_suffix = getattr(args, "output_suffix", "") or ""
    summary_path = out_dir / f"summary_benchmark{file_suffix}.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Benchmark 模型对比 (result_sample/benchmark.compute_metrics)\n")
        f.write("注意: 若 gt 由 raw–gt 相似度对齐得到，评估集会偏向 raw≈gt，raw 会显得更强。\n")
        f.write("更公平: 看 improvement_over_raw 或仅 raw_gt_sim 低的样本 (--raw_bad_only)。\n")
        if args.sanitize_wrappers:
            f.write("评估前处理: sanitize_wrappers=True（剥掉 display 外壳）\n")
        f.write(f"输入: {input_path.name}, 样本数: {len(rows)}, 参与均值: {n_used}\n\n")
        for mk in METRIC_KEYS:
            key = f"{mk}_mean"
            f.write(f"{mk}_mean: " + " | ".join(f"{m}={summary[m][key]:.4f}" for m in model_keys) + "\n")
        f.write("improvement_over_raw_mean: " + " | ".join(f"{m}={summary[m]['improvement_over_raw_mean']:+.4f}" for m in model_keys) + "\n")
        f.write("\n排名 (overall_score_mean):\n")
        for r, (score, m) in enumerate(ranking, 1):
            f.write(f"  {r}. {m}: {score:.4f}\n")
        f.write("\n排名 (improvement_over_raw_mean，相对 raw 提升):\n")
        for r, (imp, m) in enumerate(ranking_improvement, 1):
            f.write(f"  {r}. {m}: {imp:+.4f}\n")
        f.write("\n按 raw–gt 相似度分层 (overall_score 均值):\n")
        for st in ["raw_bad", "raw_mid", "raw_good"]:
            if not by_model_by_stratum[model_keys[0]][st]:
                continue
            line = " | ".join(f"{m}={sum(by_model_by_stratum[m][st])/len(by_model_by_stratum[m][st]):.4f}" if by_model_by_stratum[m][st] else f"{m}=-" for m in model_keys)
            n_st = len(by_model_by_stratum[model_keys[0]][st])
            f.write(f"  {st} (n≈{n_st}): {line}\n")
    print(f"\n已写: {summary_path}")

    # 写逐条 CSV（含 raw_gt_sim、improvement_over_raw、stratum，便于分层分析）
    csv_path = out_dir / f"metrics_benchmark{file_suffix}.csv"
    csv_fields = ["idx", "model", "semantic_sim", "structural_sim", "diff_sim", "lev_sim", "overall_score", "raw_gt_sim", "improvement_over_raw", "stratum"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for rec in per_line:
            w.writerow({k: rec.get(k) for k in csv_fields})
    print(f"已写: {csv_path}")

    # Spec 2.4: 必须产出 benchmark_with_gt_sanitized.(json/csv)（当使用 sanitize 时）
    if args.sanitize_wrappers:
        spec_json: Dict[str, Any] = {
            "input": str(input_path),
            "n_total_rows": len(rows),
            "sanitize": True,
            "models": {},
            "common_subset": {"n": n_common, "models": {}},
        }
        for m in model_keys:
            spec_json["models"][m] = {
                "n": n_per_model[m],
                "semantic_sim_mean": summary[m]["semantic_sim_mean"],
                "structural_sim_mean": summary[m]["structural_sim_mean"],
                "diff_sim_mean": summary[m]["diff_sim_mean"],
                "lev_sim_mean": summary[m]["lev_sim_mean"],
                "overall_score_mean": summary[m]["overall_score_mean"],
            }
        for m in model_keys:
            spec_json["common_subset"]["models"][m] = {
                "semantic_sim_mean": summary_common[m]["semantic_sim_mean"],
                "structural_sim_mean": summary_common[m]["structural_sim_mean"],
                "diff_sim_mean": summary_common[m]["diff_sim_mean"],
                "lev_sim_mean": summary_common[m]["lev_sim_mean"],
                "overall_score_mean": summary_common[m]["overall_score_mean"],
            }
        out_spec_json = out_dir / "benchmark_with_gt_sanitized.json"
        with open(out_spec_json, "w", encoding="utf-8") as f:
            json.dump(spec_json, f, indent=2, ensure_ascii=False)
        print(f"已写: {out_spec_json}")

        out_spec_csv = out_dir / "benchmark_with_gt_sanitized.csv"
        with open(out_spec_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "n", "semantic_sim_mean", "structural_sim_mean", "diff_sim_mean", "lev_sim_mean", "overall_score_mean"])
            for m in model_keys:
                w.writerow([m, n_per_model[m], summary[m]["semantic_sim_mean"], summary[m]["structural_sim_mean"],
                            summary[m]["diff_sim_mean"], summary[m]["lev_sim_mean"], summary[m]["overall_score_mean"]])
            w.writerow([])
            w.writerow(["common_subset", n_common, "", "", "", "", ""])
            for m in model_keys:
                w.writerow([m, n_common, summary_common[m]["semantic_sim_mean"], summary_common[m]["structural_sim_mean"],
                            summary_common[m]["diff_sim_mean"], summary_common[m]["lev_sim_mean"], summary_common[m]["overall_score_mean"]])
        print(f"已写: {out_spec_csv}")


if __name__ == "__main__":
    main()
