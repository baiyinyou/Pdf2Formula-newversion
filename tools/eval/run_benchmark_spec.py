#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 spec.py 规范执行的统一 Benchmark 脚本。

产出：
1. benchmark_manifest.json — 版本、compared_keys、时间戳、配置
2. no_gt_report.json / no_gt_report.txt — A1 + A2 + B1
3. paper_compile_report_as_is.json/txt, paper_compile_report_sanitized.json/txt
4. with_gt_metrics.csv + with_gt_summary.txt — C1 as-is + sanitized

用法:
  python tools/eval/run_benchmark_spec.py --input outputs/outputs_v3/merged_v3.json --out_dir outputs/outputs_v3
"""
import argparse
import re
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent

# 默认模型键（与 merged_v3 一致）
DEFAULT_PRED_KEYS = [
    "raw", "repair_1_5B", "repair_7B",
    "repair_1_5B_zeroshot", "repair_7B_zeroshot",
    "repair_1_5B_full6k", "repair_7B_full6k",
]


def _git_hash() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            timeout=5,
            text=True,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _which_pdflatex() -> Tuple[str, str]:
    p = shutil.which("pdflatex")
    if not p:
        return "", "pdflatex_not_found"
    p = str(Path(p).resolve())
    if not os.access(p, os.X_OK):
        return "", f"pdflatex_not_executable:{p}"
    return p, ""


def _pdflatex_version(pdflatex: str) -> str:
    try:
        r = subprocess.run([pdflatex, "--version"], capture_output=True, timeout=5, text=True)
        if r.returncode == 0:
            return (r.stdout or r.stderr or "").split("\n")[0].strip()[:80]
    except Exception:
        pass
    return "unknown"


def load_spec():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.eval import spec as sp
    return sp


def load_compute_metrics():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.eval.benchmark import compute_metrics
    return compute_metrics


def load_pipeline_metrics():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import tools.eval.pipeline_metrics as pm
    return pm


# ---------------------------------------------------------------------------
# A1: Structural Validity
# ---------------------------------------------------------------------------

def run_a1_structural(
    rows: List[Dict],
    pred_keys: List[str],
    raw_key: str = "raw",
) -> Dict[str, Any]:
    sp = load_spec()
    n_total = len(rows)
    result: Dict[str, Any] = {"per_model": {}, "n_total": n_total}
    for key in pred_keys:
        ok, total, reasons = 0, 0, {}
        for row in rows:
            pred = row.get(key) or (row.get(raw_key) if key == raw_key else None)
            if not sp.is_valid_string(pred):
                continue
            total += 1
            s = (pred or "").strip()
            reason = sp.structural_failure_reason(s)
            reasons[reason.value] = reasons.get(reason.value, 0) + 1
            if reason == sp.FailReason.OK:
                ok += 1
        result["per_model"][key] = {
            "ok_count": ok,
            "total_count": total,
            "rate": ok / total if total else 0.0,
            "coverage_non_null_non_noise": total / n_total if n_total else 0.0,
            "fail_reason_histogram": reasons,
        }
    return result


# ---------------------------------------------------------------------------
# A2: Common-subset Structural
# ---------------------------------------------------------------------------

def run_a2_common_structural(
    rows: List[Dict],
    pred_keys: List[str],
    raw_key: str = "raw",
) -> Dict[str, Any]:
    sp = load_spec()
    rows_common = []
    for row in rows:
        if all(sp.is_valid_string(row.get(k) or (row.get(raw_key) if k == raw_key else None))
               for k in pred_keys):
            rows_common.append(row)
    n_common = len(rows_common)
    result = run_a1_structural(rows_common, pred_keys, raw_key)
    result["n_common"] = n_common
    result["n_total"] = len(rows)
    return result


# ---------------------------------------------------------------------------
# B1: Single-formula Compile (as-is + sanitized)
# ---------------------------------------------------------------------------

def run_b1_compile(
    rows: List[Dict],
    pred_keys: List[str],
    raw_key: str = "raw",
    pdflatex: str = "",
    timeout_seconds: int = 15,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    sp = load_spec()
    pm = load_pipeline_metrics()
    n_total = len(rows)
    result: Dict[str, Any] = {"as_is": {"per_model": {}}, "sanitized": {"per_model": {}}, "n_total": n_total}
    cache: Dict[str, bool] = {}

    if not pdflatex:
        raise FileNotFoundError("pdflatex not found (B1 compile skipped)")

    created_tmp = False
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="b1_compile_"))
        created_tmp = True
    work_dir = Path(work_dir)

    for mode in ["as_is", "sanitized"]:
        for key in pred_keys:
            ok, total, reasons = 0, 0, {}
            for row in rows:
                pred = row.get(key) or (row.get(raw_key) if key == raw_key else None)
                if not sp.is_valid_string(pred):
                    continue
                total += 1
                s = (pred or "").strip()
                s_for_compile = sp.sanitize_wrappers(s) or s if mode == "sanitized" else s
                ck = sp.compile_cache_key(mode, s_for_compile)
                if ck not in cache:
                    try:
                        succ = pm.latex_compile_success(
                            s_for_compile, work_dir=work_dir, pdflatex=pdflatex,
                            timeout_seconds=timeout_seconds, sanitize=False,
                        )
                        cache[ck] = succ
                    except Exception as e:
                        cache[ck] = False
                        reasons["error"] = reasons.get("error", 0) + 1
                succ = cache[ck]
                reasons["ok" if succ else "fail"] = reasons.get("ok" if succ else "fail", 0) + 1
                if succ:
                    ok += 1
            result[mode]["per_model"][key] = {
                "ok_count": ok,
                "total_count": total,
                "rate": ok / total if total else 0.0,
                "coverage_non_null_non_noise": total / n_total if n_total else 0.0,
                "reason_histogram": reasons,
            }
    return result


# ---------------------------------------------------------------------------
# C1: With-GT Similarity (pred NULL/noise = 0 分，计入分母)
# ---------------------------------------------------------------------------

def run_c1_similarity(
    rows: List[Dict],
    pred_keys: List[str],
    raw_key: str = "raw",
    gt_key: str = "gt",
) -> Dict[str, Any]:
    sp = load_spec()
    compute_metrics_fn = load_compute_metrics()
    rows_gt = [r for r in rows if sp.gt_valid(r, gt_key)]
    n_gt_valid = len(rows_gt)

    result: Dict[str, Any] = {"as_is": {"per_model": {}}, "sanitized": {"per_model": {}}, "n_gt_valid": n_gt_valid}
    metric_keys = ["semantic_sim", "structural_sim", "diff_sim", "lev_sim", "overall_score"]

    for mode in ["as_is", "sanitized"]:
        for key in pred_keys:
            scores: Dict[str, List[float]] = {m: [] for m in metric_keys}
            pred_null_count = pred_noise_count = 0
            for row in rows_gt:
                pred = row.get(key) or (row.get(raw_key) if key == raw_key else None)
                gt = (row.get(gt_key) or "").strip()
                st = sp.pred_state(pred)
                if st == "null":
                    pred_null_count += 1
                elif st == "noise":
                    pred_noise_count += 1

                if not sp.is_valid_string(pred):
                    for m in metric_keys:
                        scores[m].append(0.0)
                    continue

                pred_s = sp.normalize_for_similarity(pred) if mode == "sanitized" else (pred or "").strip()
                gt_s = sp.normalize_for_similarity(gt) if mode == "sanitized" else re.sub(r"\s+", " ", gt).strip()
                m = compute_metrics_fn(pred_s, gt_s, normalize=False)  # 已手动预处理
                scores["semantic_sim"].append(m.semantic_sim)
                scores["structural_sim"].append(m.structural_sim)
                scores["diff_sim"].append(m.diff_sim)
                scores["lev_sim"].append(m.lev_sim)
                scores["overall_score"].append(m.overall_score)

            n = len(scores["overall_score"])
            result[mode]["per_model"][key] = {
                "n": n,
                "pred_null_count": pred_null_count,
                "pred_noise_count": pred_noise_count,
                **{f"{mk}_mean": sum(scores[mk]) / n if n else 0.0 for mk in metric_keys},
            }
    return result




# ---------------------------------------------------------------------------
# B2: Paper-level Compile（简化版：若 outputs_v3 有 tex 产物则用，否则跳过）
# ---------------------------------------------------------------------------

def run_b2_paper_compile(
    base_dir: Path,
    timeout_seconds: int = 60,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    B2: 整篇编译。调用 run_benchmark_paper_compile_v3 逻辑。
    base_dir 如 outputs/outputs_v3，下含 1.5B/, 7B/, 1.5Bzeroshot/, 7Bzeroshot/
    """
    pdflatex, err = _which_pdflatex()
    if err:
        return {"error": err, "as_is": {}, "sanitized": {}}
    out_d = out_dir or base_dir
    reports = {}
    for mode in ["as_is", "sanitized"]:
        try:
            r = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "eval" / "run_benchmark_paper_compile_v3.py"),
                 "--base", str(base_dir), "--timeout", str(timeout_seconds),
                 "--out_dir", str(out_d), "--mode", mode],
                cwd=str(ROOT),
                capture_output=True,
                timeout=timeout_seconds * 15,
                text=True,
            )
            jp = out_d / f"benchmark_paper_compile_v3_{mode}.json"
            if jp.exists():
                with open(jp, "r", encoding="utf-8") as f:
                    reports[mode] = json.load(f)
            else:
                reports[mode] = {"error": r.stderr[:500] if r.stderr else "no output"}
        except Exception as e:
            reports[mode] = {"error": str(e)}
    return {"as_is": reports.get("as_is", {}), "sanitized": reports.get("sanitized", {})}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="按 spec 执行统一 Benchmark")
    ap.add_argument("--input", type=Path, default=ROOT / "outputs" / "outputs_v3" / "merged_v3.json")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "outputs_v3")
    ap.add_argument("--models", nargs="*", default=None, help="pred keys，默认全部")
    ap.add_argument("--skip_b1", action="store_true", help="跳过 B1 编译（耗时长）")
    ap.add_argument("--skip_b2", action="store_true", help="跳过 B2 整篇编译")
    ap.add_argument("--base", type=Path, default=None, help="outputs_v3 根目录，用于 B2 整篇编译")
    ap.add_argument("--timeout", type=int, default=15, help="单公式编译超时秒")
    args = ap.parse_args()

    input_path = args.input if args.input.is_absolute() else ROOT / args.input
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"输入不存在: {input_path}", file=sys.stderr)
        return 1

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("formulas", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        rows = [rows]

    pred_keys = args.models or DEFAULT_PRED_KEYS
    # 确保 raw 在列
    if "raw" not in pred_keys:
        pred_keys = ["raw"] + [k for k in pred_keys if k != "raw"]

    # 兼容 merged_for_manual：pix2tex -> raw
    for r in rows:
        if not (r.get("raw") or "").strip() and (r.get("pix2tex") or "").strip():
            r["raw"] = (r.get("pix2tex") or "").strip()

    sp = load_spec()
    n_total = len(rows)
    paper_ids = sorted(set(r.get("paper_id", "") for r in rows if r.get("paper_id")))
    ds_hash = sp.dataset_version_hash(rows, paper_ids)

    pdflatex, pdflatex_err = _which_pdflatex()

    # ----- Manifest -----
    manifest = {
        "git_commit": _git_hash(),
        "compared_keys": pred_keys,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sanitize_used_for": ["C1_sanitized", "B1_sanitized"],
        "pdflatex_path": pdflatex or None,
        "pdflatex_version": _pdflatex_version(pdflatex) if pdflatex else None,
        "timeout_seconds": args.timeout,
        "dataset_version": ds_hash,
        "n_total_rows": n_total,
        "paper_ids": paper_ids[:5] + ["..."] if len(paper_ids) > 5 else paper_ids,
    }
    manifest_path = out_dir / "benchmark_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"已写: {manifest_path}")

    # ----- A1 -----
    a1 = run_a1_structural(rows, pred_keys)
    print("A1 Structural Validity:")
    for k, v in a1["per_model"].items():
        print(f"  {k}: rate={v['rate']:.4f}, coverage={v['coverage_non_null_non_noise']:.4f}")

    # ----- A2 -----
    a2 = run_a2_common_structural(rows, pred_keys)
    print(f"A2 Common Structural: n_common={a2['n_common']}")

    # ----- B1 -----
    if not args.skip_b1:
        if pdflatex_err:
            print(f"B1 跳过: {pdflatex_err}")
            b1 = {"error": pdflatex_err}
        else:
            b1 = run_b1_compile(rows, pred_keys, pdflatex=pdflatex, timeout_seconds=args.timeout)
            print("B1 Compile (as_is):")
            for k, v in b1["as_is"]["per_model"].items():
                print(f"  {k}: rate={v['rate']:.4f}")
    else:
        b1 = {"skipped": True}

    # ----- C1 -----
    c1 = run_c1_similarity(rows, pred_keys)
    print(f"C1 With-GT Similarity: n_gt_valid={c1['n_gt_valid']}")
    for k, v in c1["sanitized"]["per_model"].items():
        print(f"  {k}: overall={v['overall_score_mean']:.4f}, null={v['pred_null_count']}, noise={v['pred_noise_count']}")

    # ----- no_gt_report -----
    no_gt = {
        "n_total": n_total,
        "A1_structural_validity": a1,
        "A2_common_structural_validity": a2,
        "B1_single_formula_compile": b1,
    }
    with open(out_dir / "no_gt_report.json", "w", encoding="utf-8") as f:
        json.dump(no_gt, f, indent=2, ensure_ascii=False)
    lines = [
        "No-GT Report (A1+A2+B1)",
        f"n_total={n_total}",
        "",
        "A1 Structural Validity (as-is, NULL/noise not in denominator):",
    ]
    for k, v in a1["per_model"].items():
        lines.append(f"  {k}: rate={v['rate']:.4f}, coverage={v['coverage_non_null_non_noise']:.4f}, total={v['total_count']}")
    lines.extend(["", f"A2 Common: n_common={a2['n_common']}", ""])
    if "error" not in b1:
        lines.append("B1 Single-formula Compile:")
        for mode in ["as_is", "sanitized"]:
            lines.append(f"  {mode}:")
            for k, v in b1.get(mode, {}).get("per_model", {}).items():
                lines.append(f"    {k}: rate={v['rate']:.4f}")
    with open(out_dir / "no_gt_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"已写: {out_dir / 'no_gt_report.json'}, no_gt_report.txt")

    # ----- with_gt -----
    csv_path = out_dir / "with_gt_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "mode", "n_gt_valid", "pred_null_count", "pred_noise_count",
                    "semantic_sim_mean", "structural_sim_mean", "diff_sim_mean", "lev_sim_mean", "overall_score_mean"])
        for mode in ["as_is", "sanitized"]:
            for k, v in c1[mode]["per_model"].items():
                w.writerow([k, mode, c1["n_gt_valid"], v["pred_null_count"], v["pred_noise_count"],
                            v["semantic_sim_mean"], v["structural_sim_mean"], v["diff_sim_mean"],
                            v["lev_sim_mean"], v["overall_score_mean"]])
    txt_path = out_dir / "with_gt_summary.txt"
    txt_lines = [
        "With-GT Similarity (C1)",
        f"n_gt_valid={c1['n_gt_valid']}",
        "pred NULL/noise 计入分母，score=0",
        "",
        "sanitized overall_score_mean:",
    ]
    for k in pred_keys:
        v = c1["sanitized"]["per_model"].get(k, {})
        txt_lines.append(f"  {k}: {v.get('overall_score_mean', 0):.4f} (null={v.get('pred_null_count',0)}, noise={v.get('pred_noise_count',0)})")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines) + "\n")
    print(f"已写: {csv_path}, {txt_path}")

    # ----- B2 Paper-level Compile -----
    if not args.skip_b2 and args.base:
        base = args.base if args.base.is_absolute() else ROOT / args.base
        if base.exists():
            b2 = run_b2_paper_compile(base, timeout_seconds=60, out_dir=out_dir)
            for mode in ["as_is", "sanitized"]:
                rep = b2.get(mode, {})
                jp = out_dir / f"paper_compile_report_{mode}.json"
                tp = out_dir / f"paper_compile_report_{mode}.txt"
                with open(jp, "w", encoding="utf-8") as f:
                    json.dump(rep, f, indent=2, ensure_ascii=False)
                with open(tp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(rep, indent=2, ensure_ascii=False) + "\n")
                print(f"已写: {jp}, {tp}")
        else:
            print(f"B2 跳过: base 不存在 {base}")
    else:
        if args.skip_b2:
            print("B2 跳过 (--skip_b2)")
        elif not args.base:
            print("B2 跳过 (未指定 --base outputs/outputs_v3)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
