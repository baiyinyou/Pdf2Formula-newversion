#!/usr/bin/env python3
"""
Pipeline metrics (I–VIII). I. Document localization:
   - Recall@IoU=0.5, Precision@IoU=0.5, mAP@0.5, average_boxes_per_page
   - detection_recall_at_iou, detection_precision_at_iou, detection_metrics_from_pagewise

II. OCR Stage
   - OCR success/failure rate (ocr_rates_from_pagewise)
   - Character-level LCS similarity (raw), Edit-distance similarity (raw)
   - character_lcs_and_edit_similarity_raw

III. OCR–GT Alignment
   - Alignment rate, Alignment score (Sim_comb), with_gt/repair_no_gt/noise ratios
   - alignment_metrics

IV. Formula Repair Head
   - Structural validity rate, LaTeX compile success rate, average_retries_used
   - Combined/structural/semantic similarity, exact/near-exact match rate
   - Edit ratio, Semantic drift rate
   - structural_validity_rates, compile_success_rates, repair_diagnostic_metrics

V. Semantic Evaluation Head
   - Accept precision, False acceptance rate, Coverage, Abstention rate
   - Verdict distribution (semantic head)
   - accept_precision_and_coverage, semantic_metrics_extended

VI. End-to-End Pipeline
   - E2E compile rate, E2E structural validity rate, E2E similarity score
   - Failure attribution (multi-stage logs)
   - e2e_compile_rate_from_dirs, e2e_structural_validity_and_similarity

VII. Ablation & VIII. Efficiency
   - performance_gain_per_stage, with/without semantic comparison
   - runtime_per_page, trainable_parameter_ratio, performance_gain_per_million_params
   - ablation_and_efficiency_placeholders (placeholders)
"""
import os
import re
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

# ---------------------------------------------------------------------------
# IoU & Detection Recall
# ---------------------------------------------------------------------------

def _box_area(bbox: List[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(bbox_a: List[float], bbox_b: List[float]) -> float:
    """IoU of two boxes."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    union = _box_area(bbox_a) + _box_area(bbox_b) - inter
    return inter / union if union > 0 else 0.0


def detection_recall_at_iou(
    gt_boxes: List[Dict],
    pred_boxes: List[Dict],
    iou_threshold: float = 0.5,
    gt_bbox_key: str = "bbox",
    pred_bbox_key: str = "bbox",
) -> Tuple[float, int, int]:
    """Recall@IoU: each GT has pred with IoU>=threshold. Returns (recall, matched, total)."""
    if not gt_boxes:
        return (0.0, 0, 0)
    total_gt = len(gt_boxes)
    matched = 0
    for g in gt_boxes:
        gb = g.get(gt_bbox_key)
        if not gb or len(gb) != 4:
            continue
        for p in pred_boxes:
            pb = p.get(pred_bbox_key)
            if not pb or len(pb) != 4:
                continue
            if box_iou(gb, pb) >= iou_threshold:
                matched += 1
                break
    recall = matched / total_gt if total_gt else 0.0
    return (recall, matched, total_gt)


def detection_precision_at_iou(
    gt_boxes: List[Dict],
    pred_boxes: List[Dict],
    iou_threshold: float = 0.5,
    gt_bbox_key: str = "bbox",
    pred_bbox_key: str = "bbox",
) -> Tuple[float, int, int]:
    """Precision@IoU: each pred matches a GT. Returns (precision, matched, total)."""
    if not pred_boxes:
        return (0.0, 0, 0)
    total_pred = len(pred_boxes)
    matched = 0
    for p in pred_boxes:
        pb = p.get(pred_bbox_key)
        if not pb or len(pb) != 4:
            continue
        for g in gt_boxes:
            gb = g.get(gt_bbox_key)
            if not gb or len(gb) != 4:
                continue
            if box_iou(gb, pb) >= iou_threshold:
                matched += 1
                break
    precision = matched / total_pred if total_pred else 0.0
    return (precision, matched, total_pred)


def detection_metrics_from_pagewise(
    pred_pagewise_path: Path,
    gt_pagewise_path: Optional[Path] = None,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """I. Recall/Precision/mAP@IoU from pagewise JSON; no GT -> avg_boxes only."""
    pred_path = Path(pred_pagewise_path)
    if not pred_path.exists():
        return {}
    pred_data = __import__("json").loads(pred_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {}
    boxes_per_page = []
    for page_key in sorted(pred_data.keys()):
        formulas = pred_data.get(page_key, {}).get("formulas", [])
        boxes_per_page.append(len(formulas))
    out["average_boxes_per_page"] = sum(boxes_per_page) / len(boxes_per_page) if boxes_per_page else 0.0
    out["total_pages"] = len(boxes_per_page)
    out["total_pred_boxes"] = sum(boxes_per_page)
    if gt_pagewise_path is None or not Path(gt_pagewise_path).exists():
        out["detection_recall_iou_0_5"] = None
        out["detection_precision_iou_0_5"] = None
        out["detection_map_0_5"] = None
        return out
    gt_data = __import__("json").loads(Path(gt_pagewise_path).read_text(encoding="utf-8"))
    recalls, precisions = [], []
    for page_key in sorted(gt_data.keys()):
        gt_formulas = gt_data.get(page_key, {}).get("formulas", [])
        pred_formulas = pred_data.get(page_key, {}).get("formulas", [])
        r, m_gt, n_gt = detection_recall_at_iou(gt_formulas, pred_formulas, iou_threshold=iou_threshold)
        p, m_pred, n_pred = detection_precision_at_iou(gt_formulas, pred_formulas, iou_threshold=iou_threshold)
        if n_gt > 0:
            recalls.append(r)
        if n_pred > 0:
            precisions.append(p)
    out["detection_recall_iou_0_5"] = sum(recalls) / len(recalls) if recalls else 0.0
    out["detection_precision_iou_0_5"] = sum(precisions) / len(precisions) if precisions else 0.0
    # mAP@0.5: avg of recall+precision
    out["detection_map_0_5"] = (
        (out["detection_recall_iou_0_5"] + out["detection_precision_iou_0_5"]) / 2.0
        if (recalls or precisions) else 0.0
    )
    return out


# LaTeX single-formula compile

LATEX_MINIMAL_PREAMBLE = r"""
\documentclass{article}
\usepackage{amsmath, amssymb, amsfonts}
\usepackage{bm}
\begin{document}
"""


_DISPLAY_ENVS = {
    "equation", "equation*",
    "align", "align*",
    "gather", "gather*",
    "multline", "multline*",
    "eqnarray", "eqnarray*",
    "array",  # spec: begin/end array 等外壳
}

_INNER_MATH_ENVS = {
    # these typically require math mode, e.g. inside equation/align or \[ \]
    "aligned", "alignedat", "split",
    "cases",
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix",
    "smallmatrix",
}


def _looks_like_full_document(s: str) -> bool:
    t = (s or "")
    return ("\\documentclass" in t) or ("\\begin{document}" in t)


def _strip_outer_math_wrappers(s: str) -> str:
    """Strip outermost display wrappers like \\[\\], $$..$$, \\( \\), and common display envs (repeatable)."""
    t = (s or "").strip()
    if not t:
        return ""
    changed = True
    while changed:
        changed = False
        if t.startswith("\\[") and t.endswith("\\]"):
            t = t[2:-2].strip()
            changed = True
            continue
        if t.startswith("$$") and t.endswith("$$") and len(t) >= 4:
            t = t[2:-2].strip()
            changed = True
            continue
        if t.startswith("\\(") and t.endswith("\\)") and len(t) >= 4:
            t = t[2:-2].strip()
            changed = True
            continue
        for env in _DISPLAY_ENVS:
            esc = re.escape(env)
            pat = r"(?is)^\\begin\{%s\}(.*)\\end\{%s\}$" % (esc, esc)
            m = re.match(pat, t)
            if m:
                t = (m.group(1) or "").strip()
                changed = True
                break
    return t


def sanitize_single_formula(latex: str) -> str:
    """
    Sanitize a formula-like string to avoid common wrapper-induced false fails.
    - Strips outer display wrappers.
    - Fixes pattern like \\boxed{\\begin{equation*}...\\end{equation*}} -> \\boxed{...}
    """
    t = (latex or "").strip()
    if not t or t.lower() == "noise":
        return ""
    t = _strip_outer_math_wrappers(t)
    m = re.match(r"(?is)^\\boxed\{(.*)\}$", t)
    if m:
        inner = (m.group(1) or "").strip()
        inner2 = _strip_outer_math_wrappers(inner)
        if inner2 and inner2 != inner:
            t = f"\\boxed{{{inner2}}}"
    return t.strip()


def wrap_formula_in_document(latex: str, sanitize: bool = False) -> str:
    """Wrap formula in a compilable minimal document."""
    s = (latex or "").strip()
    if not s:
        s = "x"
    if sanitize:
        s = sanitize_single_formula(s) or "x"

    # Full document provided
    if _looks_like_full_document(s):
        body = s
        return body if body.endswith("\n") else (body + "\n")

    # Explicit display math wrappers are already fine as body
    if s.startswith("\\[") and s.rstrip().endswith("\\]"):
        body = s
    elif s.startswith("$$") and s.rstrip().endswith("$$"):
        body = s
    else:
        # If it's a display environment (equation/align/...) at top-level, keep as-is.
        m = re.match(r"(?is)^\\begin\{([a-zA-Z*]+)\}", s)
        top_env = (m.group(1) if m else "").strip()
        if top_env in _DISPLAY_ENVS:
            body = s
        elif top_env in _INNER_MATH_ENVS:
            # inner env needs math mode; wrap it
            body = "\\begin{equation*}\n" + s + "\n\\end{equation*}"
        else:
            body = "\\begin{equation*}\n" + s + "\n\\end{equation*}"

    return LATEX_MINIMAL_PREAMBLE + "\n" + body + "\n\n\\end{document}\n"


def latex_compile_success(
    latex: str,
    work_dir: Optional[Path] = None,
    pdflatex: str = "pdflatex",
    timeout_seconds: int = 15,
    sanitize: bool = False,
) -> bool:
    """Check if single formula LaTeX compiles (pdflatex)."""
    # Resolve pdflatex to an absolute executable path. This is important when
    # PATH contains a wrapper like "./pdflatex" but compilation runs in a temp dir.
    if pdflatex == "pdflatex":
        p = shutil.which("pdflatex")
        if not p:
            raise FileNotFoundError("pdflatex not found")
        p = str(Path(p).resolve())
        if not os.access(p, os.X_OK):
            raise PermissionError(f"pdflatex not executable: {p}")
        pdflatex = p
    doc = wrap_formula_in_document(latex, sanitize=sanitize)
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="latex_compile_"))
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tex_path = work_dir / "formula.tex"
    tex_path.write_text(doc, encoding="utf-8")
    try:
        result = subprocess.run(
            [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "formula.tex"],
            cwd=str(work_dir),
            capture_output=True,
            timeout=timeout_seconds,
            env={**os.environ, "TEXINPUTS": ""},
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError, OSError):
        return False


def compile_success_rates(
    rows: List[Dict],
    model_keys: List[str],
    raw_key: str = "pix2tex",
    work_dir: Optional[Path] = None,
    sanitize: bool = False,
    timeout_seconds: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Compile success rate per model. Returns {model: {rate, ok, total}}."""
    # IMPORTANT: If pdflatex is not available, do NOT silently report 0.0.
    # This indicates environment/toolchain issue, not model quality.
    p = shutil.which("pdflatex")
    if p is None:
        raise FileNotFoundError("pdflatex not found (compile_success_rates skipped)")
    p = str(Path(p).resolve())
    if not os.access(p, os.X_OK):
        raise PermissionError(f"pdflatex not executable: {p}")

    # Reuse one temp dir for speed; per-formula tmp dirs are too slow.
    created_tmp = False
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="latex_compile_batch_"))
        created_tmp = True

    # Simple memoization across identical strings (common in some datasets).
    cache: Dict[str, bool] = {}
    out: Dict[str, Dict[str, Any]] = {}
    for key in [raw_key] + [k for k in model_keys if k != raw_key]:
        out[key] = {"ok": 0, "total": 0, "rate": 0.0}
    raw_fallback = "raw"  # merged uses raw
    for row in rows:
        for key in [raw_key] + [k for k in model_keys if k != raw_key]:
            text = (row.get(key) or (row.get(raw_fallback) if key == raw_key else "") or "").strip()
            if not text or text.lower() == "noise":
                continue
            # D_compile_k = { row | is_defined_pred(row[k]) }; 分母仅依赖 row[k] 是否定义
            out[key]["total"] += 1
            ck = f"{'1' if sanitize else '0'}::{text}"
            ok = cache.get(ck)
            if ok is None:
                ok = latex_compile_success(
                    text,
                    work_dir=work_dir,
                    pdflatex=p,
                    timeout_seconds=timeout_seconds,
                    sanitize=sanitize,
                )
                cache[ck] = ok
            if ok:
                out[key]["ok"] += 1
    for key in out:
        t = out[key]["total"]
        out[key]["rate"] = (out[key]["ok"] / t) if t else 0.0
    # Keep tmp dir for debugging; it's small and will be cleaned by system eventually.
    _ = created_tmp
    return out


# Structural validity (matches repair_model)

def _structural_failure_reason(expr: str) -> Optional[str]:
    """Return None if valid, else a short reason string."""
    s = (expr or "").strip()
    if not s:
        return "empty"
    bal = 0
    for ch in s:
        if ch == "{":
            bal += 1
        elif ch == "}":
            bal -= 1
        if bal < 0:
            return "brace_negative"
    if bal != 0:
        return "brace_imbalance"
    left_count = s.count(r"\left")
    right_count = s.count(r"\right")
    if left_count != right_count:
        return f"left_right_mismatch"
    illegal = [
        (r"\\cal\\", "illegal_cal"),
        (r"\\tilde\{\\cal", "illegal_tilde_cal"),
        (r"(?:^|[\s\{])[a-zA-Z0-9]\\mathrm", "illegal_letter_digit_before_mathrm"),
        (r"\\bf\s+\d", "illegal_bf_digit"),
    ]
    for p, _ in illegal:
        if re.search(p, s):
            return "illegal_pattern"
    return None


def is_structurally_valid_latex(expr: str) -> bool:
    return _structural_failure_reason(expr) is None


def structural_validity_rates(
    rows: List[Dict],
    model_keys: List[str],
    raw_fallback_key: str = "raw",
) -> Dict[str, Dict[str, Any]]:
    """Structural validity rate per model. Fallback: raw if pix2tex missing."""
    out: Dict[str, Dict[str, Any]] = {k: {"ok": 0, "total": 0, "rate": 0.0} for k in model_keys}
    for row in rows:
        for key in model_keys:
            text = (row.get(key) or (row.get(raw_fallback_key) if key == "pix2tex" else "") or "").strip()
            if not text or text.lower() == "noise":
                continue
            out[key]["total"] += 1
            if is_structurally_valid_latex(text):
                out[key]["ok"] += 1
    for key in out:
        t = out[key]["total"]
        out[key]["rate"] = (out[key]["ok"] / t) if t else 0.0
    return out


# ---------------------------------------------------------------------------
# Accept Precision & Coverage / Abstain (Semantic Head)
# ---------------------------------------------------------------------------

def _load_semantic_head():
    """Lazy load semantic head (optional)."""
    root = Path(__file__).resolve().parent.parent.parent
    src = root / "src" / "semantic" / "semantic_head"
    if not (src / "model.py").exists():
        return None
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.semantic.semantic_head.model import FormulaSemanticHead
        from src.semantic.semantic_head.config import SemanticHeadConfig
        config = SemanticHeadConfig()
        return FormulaSemanticHead(config)
    except Exception:
        return None


def accept_precision_and_coverage(
    rows: List[Dict],
    model_key: str,
    gt_key: str = "gt",
    correct_threshold_overall_score: Optional[float] = 0.7,
    compute_metrics_fn=None,
    use_semantic_head: bool = False,
) -> Dict[str, Any]:
    """Accept precision (semantic head or overall_score) and coverage/abstain."""
    n_total = 0
    n_accept = 0
    n_correct_among_accept = 0
    head = _load_semantic_head() if use_semantic_head else None
    thresh = correct_threshold_overall_score or 0.7
    for row in rows:
        gt = (row.get(gt_key) or "").strip()
        pred = (row.get(model_key) or "").strip()
        if not pred or pred.lower() == "noise":
            continue
        n_total += 1
        if head is not None:
            res = head.analyze_formula(pred)
            accept = res.get("is_correct") is True
        else:
            if compute_metrics_fn is None:
                accept = True
            else:
                m = compute_metrics_fn(pred, gt)
                accept = m.overall_score >= thresh
        if not accept:
            continue
        n_accept += 1
        if gt and compute_metrics_fn:
            m = compute_metrics_fn(pred, gt)
            if m.overall_score >= thresh:
                n_correct_among_accept += 1
        elif not gt:
            n_correct_among_accept += 1
    coverage = (n_accept / n_total) if n_total else 0.0
    abstain_rate = 1.0 - coverage
    precision = (n_correct_among_accept / n_accept) if n_accept else 0.0
    return {
        "accept_precision": precision,
        "coverage": coverage,
        "abstain_rate": abstain_rate,
        "n_accept": n_accept,
        "n_correct_among_accept": n_correct_among_accept,
        "n_total": n_total,
        "used_semantic_head": head is not None,
    }


# ---------------------------------------------------------------------------
# End-to-End Compile Rate
# ---------------------------------------------------------------------------

def e2e_compile_success(tex_path: Path, timeout_seconds: int = 60) -> bool:
    """Check if full .tex compiles."""
    tex_path = Path(tex_path)
    if not tex_path.exists():
        return False
    cwd = tex_path.parent
    name = tex_path.stem
    try:
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
            cwd=str(cwd),
            capture_output=True,
            timeout=timeout_seconds,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, PermissionError, OSError):
        return False


def e2e_compile_rate_from_dirs(
    output_dirs: List[Path],
    tex_name: str = "repaired_formulas.tex",
) -> Dict[str, Any]:
    """Compile repaired_formulas.tex per dir. Returns ok/total/rate/paths."""
    paths_ok = []
    paths_fail = []
    for d in output_dirs:
        d = Path(d)
        tex = d / tex_name
        if e2e_compile_success(tex):
            paths_ok.append(str(tex))
        else:
            paths_fail.append(str(tex))
    total = len(paths_ok) + len(paths_fail)
    return {
        "ok": len(paths_ok),
        "total": total,
        "rate": (len(paths_ok) / total) if total else 0.0,
        "paths_ok": paths_ok,
        "paths_fail": paths_fail,
    }


# Detection recall from pagewise + GT bbox

def detection_recall_from_pagewise(
    pred_pagewise_path: Path,
    gt_pagewise_path: Optional[Path] = None,
    iou_threshold: float = 0.5,
) -> Optional[Dict[str, Any]]:
    """Global Recall@IoU from pagewise pred+gt. None if no gt."""
    if gt_pagewise_path is None or not Path(gt_pagewise_path).exists():
        return None
    pred_path = Path(pred_pagewise_path)
    gt_path = Path(gt_pagewise_path)
    if not pred_path.exists():
        return None
    pred_data = __import__("json").loads(pred_path.read_text(encoding="utf-8"))
    gt_data = __import__("json").loads(gt_path.read_text(encoding="utf-8"))
    total_matched = 0
    total_gt = 0
    for page_key in sorted(gt_data.keys()):
        gt_formulas = gt_data.get(page_key, {}).get("formulas", [])
        pred_formulas = pred_data.get(page_key, {}).get("formulas", [])
        _, matched, n_gt = detection_recall_at_iou(
            gt_formulas, pred_formulas, iou_threshold=iou_threshold
        )
        total_matched += matched
        total_gt += n_gt
    recall = (total_matched / total_gt) if total_gt else 0.0
    return {
        "detection_recall_iou_0_5": recall,
        "num_matched_gt": total_matched,
        "total_gt_boxes": total_gt,
        "iou_threshold": iou_threshold,
    }


# ---------------------------------------------------------------------------
# II. OCR Stage
# ---------------------------------------------------------------------------

def ocr_rates_from_pagewise(pagewise_path: Path) -> Dict[str, Any]:
    """II. OCR: success rate (non-empty raw_latex), failure rate."""
    path = Path(pagewise_path)
    if not path.exists():
        return {}
    data = __import__("json").loads(path.read_text(encoding="utf-8"))
    total, non_empty = 0, 0
    for page_key, page_data in data.items():
        for item in page_data.get("formulas", []):
            total += 1
            raw = (item.get("raw_latex") or "").strip()
            if raw and raw.lower() != "noise":
                non_empty += 1
    return {
        "ocr_success_rate": (non_empty / total) if total else 0.0,
        "ocr_failure_rate": 1.0 - (non_empty / total) if total else 0.0,
        "total_detected": total,
        "non_empty_outputs": non_empty,
    }


def character_lcs_and_edit_similarity_raw(
    rows: List[Dict],
    raw_key: str = "pix2tex",
    gt_key: str = "gt",
    raw_fallback: str = "raw",
    compute_metrics_fn=None,
) -> Dict[str, Any]:
    """II. OCR: LCS and edit similarity (raw). Needs compute_metrics_fn."""
    if compute_metrics_fn is None:
        return {"character_lcs_similarity_raw_mean": None, "edit_distance_similarity_raw_mean": None}
    lcs_list, lev_list = [], []
    for row in rows:
        gt = (row.get(gt_key) or "").strip()
        raw = (row.get(raw_key) or row.get(raw_fallback) or "").strip()
        if not gt or not raw or raw.lower() == "noise":
            continue
        m = compute_metrics_fn(raw, gt)
        lcs_list.append(m.diff_sim)
        lev_list.append(m.lev_sim)
    n = len(lcs_list)
    return {
        "character_lcs_similarity_raw_mean": sum(lcs_list) / n if n else 0.0,
        "edit_distance_similarity_raw_mean": sum(lev_list) / n if n else 0.0,
        "n_samples": n,
    }


# ---------------------------------------------------------------------------
# III. OCR–GT Alignment
# ---------------------------------------------------------------------------

def alignment_metrics(
    rows: List[Dict],
    align_confident_key: str = "align_confident",
    gt_key: str = "gt",
    compute_metrics_fn=None,
    raw_key: str = "pix2tex",
    raw_fallback: str = "raw",
) -> Dict[str, Any]:
    """III. Alignment rate, Sim_comb, with_gt/repair_no_gt/noise ratios."""
    with_gt, noise_gt, no_gt = 0, 0, 0
    scores = []
    for row in rows:
        gt = (row.get(gt_key) or "").strip()
        if not gt:
            no_gt += 1
            continue
        if gt.lower() == "noise":
            noise_gt += 1
            continue
        with_gt += 1
        confident = row.get(align_confident_key, True)
        if compute_metrics_fn and confident:
            raw = (row.get(raw_key) or row.get(raw_fallback) or "").strip()
            if raw:
                m = compute_metrics_fn(raw, gt)
                scores.append(m.overall_score)
    n = with_gt + noise_gt + no_gt
    return {
        "alignment_rate": (with_gt / n) if n else 0.0,
        "alignment_score_sim_comb_mean": sum(scores) / len(scores) if scores else 0.0,
        "with_gt_ratio": (with_gt / n) if n else 0.0,
        "noise_ratio": (noise_gt / n) if n else 0.0,
        "repair_no_gt_ratio": (no_gt / n) if n else 0.0,
        "n_with_gt": with_gt,
        "n_noise": noise_gt,
        "n_no_gt": no_gt,
    }


# IV. Formula Repair Head

def repair_diagnostic_metrics(
    rows: List[Dict],
    model_key: str,
    gt_key: str = "gt",
    raw_key: str = "pix2tex",
    raw_fallback: str = "raw",
    compute_metrics_fn=None,
    near_exact_threshold: float = 0.99,
) -> Dict[str, Any]:
    """IV. Repair: similarity, exact/near-exact, edit ratio, drift rate."""
    if compute_metrics_fn is None:
        return {}
    exact, near_exact, combined_list, struct_list, sem_list = 0, 0, [], [], []
    edit_ratios, drift_count, n = [], 0, 0
    for row in rows:
        gt = (row.get(gt_key) or "").strip()
        raw = (row.get(raw_key) or row.get(raw_fallback) or "").strip()
        pred = (row.get(model_key) or "").strip()
        if not gt or gt.lower() == "noise" or not pred or pred.lower() == "noise":
            continue
        n += 1
        m_pred = compute_metrics_fn(pred, gt)
        m_raw = compute_metrics_fn(raw, gt)
        combined_list.append(m_pred.overall_score)
        struct_list.append(m_pred.structural_sim)
        sem_list.append(m_pred.semantic_sim)
        if m_pred.overall_score >= near_exact_threshold:
            near_exact += 1
        if m_pred.overall_score >= 0.9999:
            exact += 1
        max_len = max(len(pred), len(gt), 1)
        edit_ratios.append(m_pred.lev_dist / max_len)
        if m_pred.overall_score < m_raw.overall_score:
            drift_count += 1
    n = len(combined_list)
    return {
        "combined_similarity_mean": sum(combined_list) / n if n else 0.0,
        "structural_similarity_mean": sum(struct_list) / n if n else 0.0,
        "semantic_token_similarity_mean": sum(sem_list) / n if n else 0.0,
        "exact_match_rate": (exact / n) if n else 0.0,
        "near_exact_match_rate": (near_exact / n) if n else 0.0,
        "edit_ratio_mean": sum(edit_ratios) / len(edit_ratios) if edit_ratios else 0.0,
        "semantic_drift_rate": (drift_count / n) if n else 0.0,
        "n_samples": n,
    }


def average_retries_from_repair_debug(repair_debug_path: Path) -> Optional[float]:
    """IV. Repair: avg retries from repair_step_debug; None if no retry field."""
    path = Path(repair_debug_path)
    if not path.exists():
        return None
    data = __import__("json").loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    if not entries:
        return None
    # No retries field -> None
    retries = [e.get("retries") for e in entries if e.get("retries") is not None]
    if retries:
        return sum(retries) / len(retries)
    return None


# V. Semantic Evaluation Head

def semantic_metrics_extended(
    apc: Dict[str, Any],
) -> Dict[str, Any]:
    """V. Semantic: false_acceptance=1-precision; verdict placeholder."""
    precision = apc.get("accept_precision", 0.0)
    return {
        "accept_precision": precision,
        "false_acceptance_rate": 1.0 - precision,
        "accept_coverage": apc.get("coverage", 0.0),
        "abstention_rate": apc.get("abstain_rate", 0.0),
        "verdict_distribution": None,
    }


# VI. End-to-End Pipeline

def e2e_structural_validity_and_similarity(
    rows_full: List[Dict],
    model_keys: List[str],
    gt_key: str = "gt",
    raw_fallback: str = "raw",
    compute_metrics_fn=None,
) -> Dict[str, Any]:
    """VI. E2E: structural validity, similarity; failure_attribution placeholder."""
    struct = structural_validity_rates(rows_full, model_keys)
    out = {"e2e_structural_validity_rate": struct}
    if compute_metrics_fn:
        sim_by_model = {}
        for mk in model_keys:
            scores = []
            for row in rows_full:
                gt = (row.get(gt_key) or "").strip()
                pred = (row.get(mk) or (row.get(raw_fallback) if mk == "pix2tex" else "") or "").strip()
                if not gt or gt.lower() == "noise" or not pred or pred.lower() == "noise":
                    continue
                m = compute_metrics_fn(pred, gt)
                scores.append(m.overall_score)
            sim_by_model[mk] = sum(scores) / len(scores) if scores else 0.0
        out["e2e_similarity_score_mean"] = sim_by_model
    out["failure_attribution_breakdown"] = None
    return out


# VII. Ablation & VIII. Efficiency (placeholders)

def ablation_and_efficiency_placeholders() -> Dict[str, Any]:
    """VII/VIII placeholders: gain_per_stage, runtime, params."""
    return {
        "performance_gain_per_stage": None,
        "with_without_semantic_comparison": None,
        "runtime_per_page_seconds": None,
        "runtime_per_formula_seconds": None,
        "trainable_parameter_ratio": None,
        "performance_gain_per_million_params": None,
    }
