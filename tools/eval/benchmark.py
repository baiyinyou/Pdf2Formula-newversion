#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repair Head Benchmark metrics (per paper subsection "Benchmark Design").

Before metric computation, both predicted and ground-truth LaTeX strings are normalized by:
- Removing surrounding math environments (e.g., \\begin{equation})
- Display math delimiters (\\[\\], $$, etc.)
- Redundant whitespace
- Outer inline math markers ($, \\( \\))
- \\label, \\tag, \\ref, \\eqref

Similarity metrics:
- Character-level: normalized LCS similarity (SequenceMatcher ratio)
- Edit-distance: normalized Levenshtein similarity
- Structural: LCS over extracted LaTeX command sequences
- Semantic Token: heuristic overlap over semantic tokens

Overall score: Score_comb = 0.4*sem + 0.3*strict + 0.2*struct + 0.1*elem
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

try:
    import Levenshtein
    _HAS_LEVENSHTEIN = True
except ImportError:
    _HAS_LEVENSHTEIN = False

# Import normalization from same package
import importlib.util
from pathlib import Path
_LATEX_NORM = Path(__file__).resolve().parent / "latex_normalize.py"
_spec = importlib.util.spec_from_file_location("latex_normalize", _LATEX_NORM)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader
_spec.loader.exec_module(_mod)
normalize_latex_for_compare = _mod.normalize_latex_for_compare


# ---------------------------------------------------------------------------
# Spec: 预处理 / 输入约定
# ---------------------------------------------------------------------------

def is_defined_pred(s: str | None) -> bool:
    """True 当且仅当 s 不是 EMPTY 且 s != 'noise'. EMPTY = null 或 空白串."""
    v = (s or "").strip() if isinstance(s, (str, type(None))) else str(s).strip()
    return bool(v) and v.lower() != "noise"


def has_valid_gt(row: dict) -> bool:
    """True 当且仅当 gt 不是 EMPTY 且 gt != 'noise'."""
    return is_defined_pred(row.get("gt"))


@dataclass
class BenchmarkResult:
    """Result of compute_metrics(pred, gt)."""
    diff_sim: float      # Character-level LCS similarity
    lev_sim: float       # Edit-distance (Levenshtein) similarity
    lev_dist: int        # Raw Levenshtein distance
    structural_sim: float
    semantic_sim: float  # Semantic token overlap
    overall_score: float


def _extract_latex_commands(latex: str) -> list[str]:
    """Extract LaTeX command sequences for structural similarity."""
    # Match \command and \command{...} (shallow)
    tokens = re.findall(r"\\([a-zA-Z]+)(?:\{[^{}]*\})?", latex)
    return tokens


def _semantic_normalize(latex: str) -> str:
    """Light semantic normalization: frac variants, left/right, spacing."""
    s = (latex or "").replace(" ", "")
    s = re.sub(r"\\dfrac\b", r"\\frac", s)
    s = re.sub(r"\\tfrac\b", r"\\frac", s)
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\,|\\:|\\;|\\!|\\quad|\\qquad", "", s)
    return s


def _structural_tokens(latex: str) -> str:
    """Extract structural form: commands + operators, no digits."""
    s = _semantic_normalize(latex)
    s = re.sub(r"\d+", "", s)
    tokens = re.findall(r"[a-zA-Z]|\\[a-zA-Z]+|[+\-*/=^_(){}\[\]]", s)
    return "".join(tokens)


def _semantic_tokens_set(latex: str) -> set[str]:
    """Math elements for semantic token overlap."""
    s = _semantic_normalize(latex)
    return set(re.findall(r"\\[a-zA-Z]+|[=+\-*/^_()]", s))


def _lcs_similarity(a: str, b: str) -> float:
    """SequenceMatcher ratio (LCS-based, 0~1)."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _levenshtein_dist(a: str, b: str) -> int:
    """Standard Levenshtein distance (fallback when package absent)."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = [list(range(m + 1))]
    for i in range(1, n + 1):
        row = [i]
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            row.append(min(
                row[j - 1] + 1,
                dp[i - 1][j] + 1,
                dp[i - 1][j - 1] + cost,
            ))
        dp.append(row)
    return dp[n][m]


def _levenshtein_similarity(a: str, b: str) -> tuple[float, int]:
    """Levenshtein similarity 1 - dist/max(len), and raw distance."""
    if not a and not b:
        return 1.0, 0
    if not a:
        return 0.0, len(b)
    if not b:
        return 0.0, len(a)
    d = Levenshtein.distance(a, b) if _HAS_LEVENSHTEIN else _levenshtein_dist(a, b)
    m = max(len(a), len(b), 1)
    return 1.0 - (d / m), d


def compute_metrics(pred: str, gt: str, normalize: bool = True) -> BenchmarkResult:
    """
    Compute repair benchmark metrics between predicted and ground-truth LaTeX.

    Per paper: both strings are normalized before metric computation.
    """
    if normalize:
        pred_n = normalize_latex_for_compare(pred or "")
        gt_n = normalize_latex_for_compare(gt or "")
    else:
        pred_n = (pred or "").strip()
        gt_n = (gt or "").strip()
        if pred_n:
            pred_n = re.sub(r"\s+", " ", pred_n)
        if gt_n:
            gt_n = re.sub(r"\s+", " ", gt_n)

    # Character-level LCS (strict)
    strict = _lcs_similarity(pred_n, gt_n)

    # Edit-distance Levenshtein
    lev_sim, lev_dist = _levenshtein_similarity(pred_n, gt_n)

    # Structural: LCS over command sequences
    struct_a = _structural_tokens(pred_n)
    struct_b = _structural_tokens(gt_n)
    structural = _lcs_similarity(struct_a, struct_b)

    # Semantic token overlap (Jaccard over math elements)
    elem_a = _semantic_tokens_set(pred_n)
    elem_b = _semantic_tokens_set(gt_n)
    if elem_a or elem_b:
        semantic = len(elem_a & elem_b) / len(elem_a | elem_b)
    else:
        semantic = 1.0 if (not pred_n and not gt_n) else 0.0

    # Weights per paper: w_sem=0.4, w_strict=0.3, w_struct=0.2, w_elem=0.1
    # Map: sem=semantic (token overlap), strict=LCS, struct=structural, elem=lev_sim
    overall = 0.4 * semantic + 0.3 * strict + 0.2 * structural + 0.1 * lev_sim

    return BenchmarkResult(
        diff_sim=strict,
        lev_sim=lev_sim,
        lev_dist=lev_dist,
        structural_sim=structural,
        semantic_sim=semantic,
        overall_score=overall,
    )
