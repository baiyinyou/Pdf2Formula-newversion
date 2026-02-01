#!/usr/bin/env python3
"""
对 merged_v3 JSON 跑不需要 GT 的 benchmark：Structural Validity、LaTeX Compile Success、Abstention。
输入：merged_v3.json（raw + repair_1_5B, repair_7B, repair_1_5B_zeroshot, repair_7B_zeroshot, gt=null）
用法: python tools/eval/run_benchmark_no_gt.py [--input PATH] [--out_dir PATH]
Spec 3: 产出 benchmark_no_gt_usability.(json/csv)，含 sanitized compile rate + abstention（empty/noise/defined）。
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_KEYS = ["raw", "repair_1_5B", "repair_7B", "repair_1_5B_zeroshot", "repair_7B_zeroshot"]


def _is_empty(s: Any) -> bool:
    """EMPTY = null 或 空白串."""
    if s is None:
        return True
    return (s if isinstance(s, str) else "").strip() == ""


def _is_noise(s: Any) -> bool:
    return isinstance(s, str) and s.strip().lower() == "noise"


def _is_defined(s: Any) -> bool:
    """is_defined_pred: 非 EMPTY 且 != 'noise'."""
    if _is_empty(s):
        return False
    return not _is_noise(s)


def main():
    parser = argparse.ArgumentParser(description="Benchmark (no GT): structural validity + compile success")
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "outputs_v3" / "merged_v3.json",
                        help="merged_v3.json 路径")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "outputs_v3")
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if not input_path.exists():
        print(f"输入不存在: {input_path}", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("formulas", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        rows = [rows]

    # 兼容 merged_for_manual.json：无 raw 时用 pix2tex 作为 raw
    for r in rows:
        if _is_empty(r.get("raw")) and not _is_empty(r.get("pix2tex")):
            r["raw"] = (r.get("pix2tex") or "").strip()

    # 行内键：raw 与四路 repair；空/噪声视为无有效内容，不参与 total
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "pipeline_metrics", ROOT / "tools" / "eval" / "pipeline_metrics.py"
    )
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)

    # structural_validity_rates(rows, model_keys, raw_fallback_key="raw")
    struct = pm.structural_validity_rates(rows, MODEL_KEYS, raw_fallback_key="raw")

    # Common-subset: all models have non-empty, non-noise outputs (fair totals across models)
    rows_common = []
    for r in rows:
        ok = True
        for mk in MODEL_KEYS:
            t = (r.get(mk) or "").strip()
            if not t or t.lower() == "noise":
                ok = False
                break
        if ok:
            rows_common.append(r)
    struct_common = pm.structural_validity_rates(rows_common, MODEL_KEYS, raw_fallback_key="raw")
    report = {
        "input": str(input_path),
        "n_rows": len(rows),
        "models": MODEL_KEYS,
        "structural_validity_rate": {k: v.get("rate") for k, v in struct.items()},
        "structural_validity_detail": struct,
        "common_subset": {
            "n_rows": len(rows_common),
            "structural_validity_rate": {k: v.get("rate") for k, v in struct_common.items()},
            "structural_validity_detail": struct_common,
        },
    }

    # compile_success_rates(rows, model_keys, raw_key="raw") — 函数内部用 raw 作 fallback
    try:
        compile_rates_as_is = pm.compile_success_rates(rows, MODEL_KEYS, raw_key="raw", sanitize=False)
        compile_rates_sanitized = pm.compile_success_rates(rows, MODEL_KEYS, raw_key="raw", sanitize=True)
        report["latex_compile_success_rate_as_is"] = {k: v.get("rate") for k, v in compile_rates_as_is.items()}
        report["latex_compile_success_detail_as_is"] = compile_rates_as_is
        report["latex_compile_success_rate_sanitized"] = {k: v.get("rate") for k, v in compile_rates_sanitized.items()}
        report["latex_compile_success_detail_sanitized"] = compile_rates_sanitized
    except Exception as e:
        report["latex_compile_success_rate_as_is"] = None
        report["latex_compile_success_detail_as_is"] = str(e)
        report["latex_compile_success_rate_sanitized"] = None
        report["latex_compile_success_detail_sanitized"] = str(e)

    # Spec 3.4: Abstention — 对每个模型 k 在全体行上统计 empty_rate, noise_rate, defined_rate
    N_total = len(rows)
    abstention: Dict[str, Dict[str, float]] = {}
    for k in MODEL_KEYS:
        empty_c = sum(1 for r in rows if _is_empty(r.get(k)))
        noise_c = sum(1 for r in rows if not _is_empty(r.get(k)) and _is_noise(r.get(k)))
        defined_c = sum(1 for r in rows if _is_defined(r.get(k)))
        abstention[k] = {
            "empty_rate": empty_c / N_total if N_total else 0.0,
            "noise_rate": noise_c / N_total if N_total else 0.0,
            "defined_rate": defined_c / N_total if N_total else 0.0,
            "n_empty": empty_c,
            "n_noise": noise_c,
            "n_defined": defined_c,
        }
    report["abstention"] = abstention

    out_json = out_dir / "benchmark_no_gt_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {out_json}")

    out_txt = out_dir / "benchmark_no_gt_report.txt"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("Benchmark (no GT)\n")
        f.write(f"Input: {input_path.name}, n_rows={len(rows)}\n\n")
        f.write("Structural Validity Rate:\n")
        for k, v in report["structural_validity_rate"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nStructural Validity Rate (common-subset: all models have outputs):\n")
        f.write(f"  n_common={report['common_subset']['n_rows']}\n")
        for k, v in report["common_subset"]["structural_validity_rate"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nLaTeX Compile Success Rate (as-is):\n")
        if report.get("latex_compile_success_rate_as_is"):
            for k, v in report["latex_compile_success_rate_as_is"].items():
                f.write(f"  {k}: {v}\n")
        else:
            f.write("  (skip or error)\n")
            if report.get("latex_compile_success_detail_as_is"):
                f.write(f"  error: {report['latex_compile_success_detail_as_is']}\n")
                f.write("  hint: 安装/加载 TeX 引擎（pdflatex/xelatex/lualatex/latex）后重跑。\n")
        f.write("\nLaTeX Compile Success Rate (sanitized):\n")
        if report.get("latex_compile_success_rate_sanitized"):
            for k, v in report["latex_compile_success_rate_sanitized"].items():
                f.write(f"  {k}: {v}\n")
        else:
            f.write("  (skip or error)\n")
            if report.get("latex_compile_success_detail_sanitized"):
                f.write(f"  error: {report['latex_compile_success_detail_sanitized']}\n")
                f.write("  hint: 安装/加载 TeX 引擎（pdflatex/xelatex/lualatex/latex）后重跑。\n")
    print(f"Wrote: {out_txt}")

    # Spec 3.5: 必须产出 benchmark_no_gt_usability.(json/csv) — sanitized compile rate + abstention
    usability: Dict[str, Any] = {
        "input": str(input_path),
        "n_total": N_total,
        "models": MODEL_KEYS,
        "compile_success_sanitized_rate": report.get("latex_compile_success_rate_sanitized") or {},
        "compile_success_sanitized_detail": report.get("latex_compile_success_detail_sanitized") or {},
        "abstention": abstention,
        "structural_validity_rate": report.get("structural_validity_rate", {}),
    }
    out_usability_json = out_dir / "benchmark_no_gt_usability.json"
    with open(out_usability_json, "w", encoding="utf-8") as f:
        json.dump(usability, f, indent=2, ensure_ascii=False)
    print(f"Wrote: {out_usability_json}")

    out_usability_csv = out_dir / "benchmark_no_gt_usability.csv"
    with open(out_usability_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "compile_success_sanitized_rate", "empty_rate", "noise_rate", "defined_rate", "n_defined", "n_total"])
        for k in MODEL_KEYS:
            comp = (report.get("latex_compile_success_rate_sanitized") or {}).get(k)
            ab = abstention.get(k, {})
            w.writerow([
                k,
                comp if comp is not None else "",
                ab.get("empty_rate", ""),
                ab.get("noise_rate", ""),
                ab.get("defined_rate", ""),
                ab.get("n_defined", ""),
                N_total,
            ])
    print(f"Wrote: {out_usability_csv}")

    # 控制台打印完整摘要，便于写报告
    print("\n" + "=" * 60)
    print("Benchmark (no GT) — 报告用摘要")
    print("=" * 60)
    print(f"Input: {input_path.name}, N_total = {N_total}\n")
    print("Structural Validity Rate (per-model total):")
    for k in MODEL_KEYS:
        d = report.get("structural_validity_detail", {}).get(k, {})
        ok, tot, r = d.get("ok"), d.get("total"), report.get("structural_validity_rate", {}).get(k)
        print(f"  {k}: {r:.4f}  (ok={ok}, total={tot})")
    print("\nStructural Validity Rate (common-subset, n_common=201):")
    for k in MODEL_KEYS:
        r = report["common_subset"]["structural_validity_rate"].get(k)
        print(f"  {k}: {r:.4f}")
    print("\nLaTeX Compile Success Rate (as-is / sanitized):")
    for k in MODEL_KEYS:
        as_is = (report.get("latex_compile_success_rate_as_is") or {}).get(k)
        san = (report.get("latex_compile_success_rate_sanitized") or {}).get(k)
        print(f"  {k}: as_is={as_is if as_is is not None else 'N/A'}, sanitized={san if san is not None else 'N/A'}")
    print("\nAbstention (empty_rate / noise_rate / defined_rate), N_total={}:".format(N_total))
    for k in MODEL_KEYS:
        ab = abstention.get(k, {})
        print(f"  {k}: empty={ab.get('empty_rate', 0):.4f}, noise={ab.get('noise_rate', 0):.4f}, defined={ab.get('defined_rate', 0):.4f}  (n_defined={ab.get('n_defined')})")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
