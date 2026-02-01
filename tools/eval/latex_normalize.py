#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LaTeX normalization utilities for *comparison* (not for compilation).

Goal:
- Reduce false mismatches caused by outer wrappers / display environments / cosmetic commands.
- Keep the mathematical "core" stable across small formatting variations.

This is intentionally conservative (regex-based; not a full TeX parser).
"""

from __future__ import annotations

import re
from typing import Iterable


_DISPLAY_ENVS: set[str] = {
    "equation", "equation*",
    "align", "align*",
    "gather", "gather*",
    "multline", "multline*",
    "eqnarray", "eqnarray*",
}

# Single-arg wrappers we can safely unwrap for comparison.
_SINGLE_ARG_WRAPPERS: tuple[str, ...] = (
    "boxed",
    "fbox",
    "mbox",
    "hbox",
    "vbox",
    "displaystyle",
    "textstyle",
    "scriptstyle",
    "scriptscriptstyle",
    "mathbf",
    "mathit",
    "mathrm",
    "mathsf",
    "mathtt",
    "mathcal",
    "mathbb",
    "mathfrak",
)


def _collapse_ws(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    # Normalize whitespace and line breaks
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _strip_outer_math_wrappers(s: str) -> str:
    """
    Repeatedly strip outermost math mode wrappers:
    - \\[ ... \\]
    - $$ ... $$
    - \\( ... \\)
    - $ ... $  (best-effort; only when it looks like a single outer pair)
    - \\begin{equation/align/...} ... \\end{...}
    """
    t = (s or "").strip()
    if not t:
        return ""

    changed = True
    while changed:
        changed = False

        if t.startswith("\\[") and t.endswith("\\]") and len(t) >= 4:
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

        # Best-effort single $...$ (avoid cases with multiple $)
        if t.startswith("$") and t.endswith("$") and len(t) >= 2 and t.count("$") == 2:
            t = t[1:-1].strip()
            changed = True
            continue

        for env in _DISPLAY_ENVS:
            esc = re.escape(env)
            m = re.match(rf"(?is)^\\begin\{{{esc}\}}(.*)\\end\{{{esc}\}}$", t)
            if m:
                t = (m.group(1) or "").strip()
                changed = True
                break

    return t


def _remove_commands_anywhere(s: str, commands: Iterable[str]) -> str:
    """
    Remove commands like \\label{...}, \\tag{...} anywhere in the string.
    NOTE: This is intentionally shallow (no nested brace parsing).
    """
    t = s
    for cmd in commands:
        t = re.sub(rf"(?is)\\{re.escape(cmd)}\s*\{{[^{{}}]*\}}", "", t)
    return t


def _remove_spacing_commands(s: str) -> str:
    """
    Remove purely cosmetic spacing commands: \\quad, \\qquad, \\,, \\;, \\:, \\!,
    \\hspace{...}, \\vspace{...}.
    """
    t = s
    t = re.sub(r"\\quad\b", "", t)
    t = re.sub(r"\\qquad\b", "", t)
    t = re.sub(r"\\,(?![a-zA-Z])", "", t)   # \,
    t = re.sub(r"\\;(?![a-zA-Z])", "", t)   # \;
    t = re.sub(r"\\:(?![a-zA-Z])", "", t)   # \:
    t = re.sub(r"\\!(?![a-zA-Z])", "", t)   # \!
    t = re.sub(r"\\(?:hspace|vspace)\s*\{[^{}]*\}", "", t)
    return t


def _unwrap_one_outer_wrapper(t: str, cmd: str) -> str | None:
    """
    If t is exactly '\\cmd{...}', return inner; else None.
    Best-effort, no nested brace parsing.
    """
    m = re.match(rf"(?is)^\\{re.escape(cmd)}\s*\{{(.*)\}}$", t.strip())
    if not m:
        return None
    inner = (m.group(1) or "").strip()
    return inner


def _unwrap_outer_wrappers(s: str) -> str:
    """
    Repeatedly unwrap outer wrappers like \\boxed{...}, \\textstyle{...}.
    """
    t = (s or "").strip()
    if not t:
        return ""
    changed = True
    while changed:
        changed = False
        for cmd in _SINGLE_ARG_WRAPPERS:
            inner = _unwrap_one_outer_wrapper(t, cmd)
            if inner is not None:
                t = inner
                changed = True
                break
    return t


def normalize_latex_for_compare(latex: str) -> str:
    """
    Normalize LaTeX string for comparison/scoring.
    """
    t = (latex or "").strip()
    if not t or t.lower() == "noise":
        return ""

    # Remove common non-math metadata commands first
    t = _remove_commands_anywhere(t, commands=["label", "tag", "ref", "eqref"])

    # Strip outer wrappers and math mode containers
    t = _strip_outer_math_wrappers(t)
    t = _unwrap_outer_wrappers(t)
    t = _strip_outer_math_wrappers(t)  # unwrap may expose a display wrapper again

    # Remove cosmetic spacing
    t = _remove_spacing_commands(t)

    # Collapse whitespace
    return _collapse_ws(t)

