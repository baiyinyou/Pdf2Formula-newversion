#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper-level compile benchmark for outputs_v3.

目标：
- 逐 paper 编译 outputs/outputs_v3/<model>/<paper_id>/repaired_formulas.tex（整篇文档），更贴近真实场景。
- 输出 per-model 的 ok/total/rate，以及 common_papers（各模型都存在 tex）的公平子集结果。

注意：
- 依赖 PATH 中可用的 `pdflatex`。在 Cosmos 上推荐用你已经做好的 wrapper（项目根目录的 ./pdflatex）。
- 与 single-formula minimal compile（pipeline_metrics.compile_success_rates）互补：前者更“干净度”，后者更“真实可用性”。

用法（项目根目录）:
  python tools/eval/run_benchmark_paper_compile_v3.py --base outputs/outputs_v3
  python tools/eval/run_benchmark_paper_compile_v3.py --base outputs/outputs_v3 --timeout 90
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Any, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
V3_MODELS = ["1.5B", "7B", "1.5Bzeroshot", "7Bzeroshot"]


def _which_pdflatex() -> Tuple[str, str]:
    """Return (pdflatex_path, error_msg)."""
    p = shutil.which("pdflatex")
    if not p:
        return "", "pdflatex_not_found"
    # If PATH contains ".", shutil.which may return a relative path like "./pdflatex".
    # We need an absolute path because compilation runs in a temp working directory.
    p = str(Path(p).resolve())
    if not os.access(p, os.X_OK):
        return "", f"pdflatex_not_executable:{p}"
    return p, ""


def compile_tex_source(tex_source: str, timeout_seconds: int = 60) -> Tuple[bool, str]:
    """
    Compile a .tex source in an isolated temp dir.
    Returns (ok, log_tail).
    """
    pdflatex, err = _which_pdflatex()
    if err:
        return False, err
    with tempfile.TemporaryDirectory(prefix="paper_compile_") as td:
        td = Path(td)
        work_tex = td / "paper.tex"
        work_tex.write_text(tex_source, encoding="utf-8")
        try:
            # One pass is usually enough for “success/fail”; we avoid bibtex/etc.
            r = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
                cwd=str(td),
                capture_output=True,
                timeout=timeout_seconds,
            )
            out = (r.stdout or b"")[-2000:] + b"\n" + (r.stderr or b"")[-2000:]
            return (r.returncode == 0), out.decode("utf-8", errors="ignore")
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as e:
            return False, f"error:{e}"


def compile_tex_file(tex_path: Path, timeout_seconds: int = 60) -> Tuple[bool, str]:
    tex_path = Path(tex_path)
    if not tex_path.exists():
        return False, "missing_tex"
    src = tex_path.read_text(encoding="utf-8", errors="ignore")
    return compile_tex_source(src, timeout_seconds=timeout_seconds)


def _extract_preamble(tex_source: str) -> str:
    """Keep everything up to \\begin{document} (inclusive)."""
    m = re.search(r"(?is)^.*?\\begin\{document\}\s*", tex_source)
    if m:
        return tex_source[: m.end()]
    # fallback minimal preamble
    return (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,amssymb,amsfonts}\n"
        "\\usepackage{bm}\n"
        "\\begin{document}\n"
    )


def _strip_outer_math_wrappers(s: str) -> str:
    """Repeatedly strip outer \\[\\], equation/align envs."""
    if not s:
        return ""
    t = s.strip()
    changed = True
    while changed:
        changed = False
        # \[ ... \]
        if t.startswith("\\[") and t.endswith("\\]"):
            t = t[2:-2].strip()
            changed = True
            continue
        # \begin{equation*}...\end{equation*} (or equation/align)
        for env in ["equation", "equation*", "align", "align*"]:
            esc = re.escape(env)
            pat = r"(?is)^\\begin\{%s\}(.*)\\end\{%s\}$" % (esc, esc)
            m = re.match(pat, t)
            if m:
                t = (m.group(1) or "").strip()
                changed = True
                break
    return t


def sanitize_formula_for_paper_tex(s: str) -> str:
    """
    Make a model output safe to embed into an equation* env exactly once.
    - Removes nested display wrappers (\\[\\], equation/align envs).
    - If output is \\boxed{ <env> ... </env> }, unwrap the env from \\boxed.
    """
    t = (s or "").strip()
    if not t:
        return ""
    t = _strip_outer_math_wrappers(t)
    # unwrap \boxed{ <equation env> ... } pattern
    m = re.match(r"(?is)^\\boxed\{(.*)\}$", t)
    if m:
        inner = (m.group(1) or "").strip()
        inner2 = _strip_outer_math_wrappers(inner)
        # If stripping produced something non-empty, prefer it; keep \boxed for normal math content.
        if inner2 and inner2 != inner:
            t = inner2
        else:
            t = f"\\boxed{{{inner2 or inner}}}"
    return t.strip()


def build_sanitized_paper_tex(repair_debug_path: Path, template_tex_path: Path) -> str:
    """
    Build a compilable paper.tex using the same preamble as template_tex_path,
    and inserting sanitized repaired formulas (kept==True) from repair_step_debug.json.
    """
    tmpl = template_tex_path.read_text(encoding="utf-8", errors="ignore")
    pre = _extract_preamble(tmpl)
    dbg = json.loads(repair_debug_path.read_text(encoding="utf-8"))
    entries = dbg.get("entries", [])
    bodies = []
    for e in entries:
        if not e.get("kept", False):
            continue
        rep = (e.get("repaired") or "").strip()
        if not rep:
            continue
        core = sanitize_formula_for_paper_tex(rep)
        if not core:
            continue
        bodies.append("\\begin{equation*}\n" + core + "\n\\end{equation*}\n")
    return pre + "\n" + "\n".join(bodies) + "\n\\end{document}\n"


def main():
    ap = argparse.ArgumentParser(description="Paper-level compile benchmark for outputs_v3 (repaired_formulas.tex).")
    ap.add_argument("--base", type=Path, default=ROOT / "outputs" / "outputs_v3", help="outputs_v3 根目录")
    ap.add_argument("--timeout", type=int, default=60, help="pdflatex timeout per paper (seconds)")
    ap.add_argument("--out_dir", type=Path, default=None, help="输出目录，默认 base")
    ap.add_argument("--tex_name", type=str, default="repaired_formulas.tex", help="要编译的 tex 文件名")
    ap.add_argument("--mode", choices=["as_is", "sanitized"], default="sanitized",
                    help="as_is: 直接编译 repaired_formulas.tex；sanitized: 从 repair_step_debug.json 生成干净版再编译（避免嵌套外壳）")
    args = ap.parse_args()

    base = args.base if args.base.is_absolute() else ROOT / args.base
    out_dir = (args.out_dir if args.out_dir is not None else base)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pdflatex, err = _which_pdflatex()
    if err:
        msg = "pdflatex not found in PATH (paper-level compile cannot run)"
        report = {"error": msg if err == "pdflatex_not_found" else err, "base": str(base), "models": V3_MODELS}
        # mode-specific to avoid overwriting
        suffix = f"_{args.mode}"
        (out_dir / f"benchmark_paper_compile_v3{suffix}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / f"benchmark_paper_compile_v3{suffix}.txt").write_text(msg + "\n", encoding="utf-8")
        print(msg)
        return 1

    # collect paper ids per model
    papers_by_model: Dict[str, List[str]] = {}
    for m in V3_MODELS:
        d = base / m
        if not d.exists():
            papers_by_model[m] = []
            continue
        papers_by_model[m] = sorted(
            p.name for p in d.iterdir() if p.is_dir() and (p / args.tex_name).exists()
        )

    common = set(papers_by_model[V3_MODELS[0]])
    for m in V3_MODELS[1:]:
        common &= set(papers_by_model[m])
    common_papers = sorted(common)

    per_model: Dict[str, Any] = {}
    for m in V3_MODELS:
        ok, fail = [], []
        fail_logs: Dict[str, str] = {}
        for pid in papers_by_model[m]:
            tex = base / m / pid / args.tex_name
            if args.mode == "as_is":
                success, log = compile_tex_file(tex, timeout_seconds=args.timeout)
            else:
                # sanitized mode: rebuild a clean paper.tex from repair_step_debug.json + preamble of repaired_formulas.tex
                dbg = base / m / pid / "repair_step_debug.json"
                if not dbg.exists():
                    success, log = False, "missing_repair_step_debug"
                else:
                    src = build_sanitized_paper_tex(dbg, tex)
                    success, log = compile_tex_source(src, timeout_seconds=args.timeout)
            if success:
                ok.append(pid)
            else:
                fail.append(pid)
                # store only short tail for debugging
                fail_logs[pid] = log[-800:] if isinstance(log, str) else str(log)
        total = len(ok) + len(fail)
        per_model[m] = {
            "ok": len(ok),
            "total": total,
            "rate": (len(ok) / total) if total else 0.0,
            "ok_papers": ok,
            "fail_papers": fail,
            "fail_log_tail": fail_logs,
        }

    # common-subset rates (fair across models)
    common_report: Dict[str, Any] = {"n_common": len(common_papers), "papers": common_papers, "by_model": {}}
    for m in V3_MODELS:
        ok = 0
        for pid in common_papers:
            ok += 1 if pid in per_model[m]["ok_papers"] else 0
        total = len(common_papers)
        common_report["by_model"][m] = {"ok": ok, "total": total, "rate": (ok / total) if total else 0.0}

    report = {
        "base": str(base),
        "tex_name": args.tex_name,
        "timeout_seconds": args.timeout,
        "mode": args.mode,
        "models": V3_MODELS,
        "papers_by_model": {k: len(v) for k, v in papers_by_model.items()},
        "common_subset": common_report,
        "per_model": per_model,
    }

    # Write mode-specific outputs to avoid overwriting.
    suffix = f"_{args.mode}"
    out_json = out_dir / f"benchmark_paper_compile_v3{suffix}.json"
    out_txt = out_dir / f"benchmark_paper_compile_v3{suffix}.txt"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "Paper-level compile benchmark (repaired_formulas.tex)",
        f"base: {base}",
        f"tex_name: {args.tex_name}",
        f"timeout_seconds: {args.timeout}",
        "",
        f"common_papers: n={len(common_papers)}",
    ]
    for m in V3_MODELS:
        r = common_report["by_model"][m]["rate"]
        lines.append(f"  common {m}: {r:.4f} ({common_report['by_model'][m]['ok']}/{common_report['by_model'][m]['total']})")
    lines.append("")
    for m in V3_MODELS:
        pm = per_model[m]
        lines.append(f"{m}: {pm['rate']:.4f} ({pm['ok']}/{pm['total']})  papers_with_tex={len(papers_by_model[m])}")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

