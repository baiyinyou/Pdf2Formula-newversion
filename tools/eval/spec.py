#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark 规范（Data Contract + Preprocessing + 各指标定义）。

严格按照规范文档实现：
- 0. 统一数据契约（NULL / NOISE / VALID-STRING）
- 1. 预处理规范（sanitize_wrappers / normalize_for_similarity）
- A/B/C 各组 benchmark 的 requires_fields, row_filter, pred_policy, preprocess, aggregate
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# 0. 统一数据契约：NULL / NOISE / VALID-STRING
# ---------------------------------------------------------------------------

# NULL：None 或 ""（空串）— 表示“模型没输出/丢失/不可用”
# NOISE：精确字符串 "noise"（小写）— 表示“模型判定这条不是公式/不可修”
# VALID-STRING：其他非空字符串


def is_null(s: Any) -> bool:
    """NULL：None 或 ""（空串）"""
    if s is None:
        return True
    return (s if isinstance(s, str) else "").strip() == ""


def is_noise(s: Any) -> bool:
    """NOISE：精确字符串 'noise'（小写）"""
    return isinstance(s, str) and s.strip().lower() == "noise"


def is_valid_string(s: Any) -> bool:
    """VALID-STRING：非 NULL 且非 NOISE"""
    if is_null(s):
        return False
    return not is_noise(s)


def pred_state(s: Any) -> str:
    """返回 'null' | 'noise' | 'valid'"""
    if is_null(s):
        return "null"
    if is_noise(s):
        return "noise"
    return "valid"


def gt_valid(row: Dict[str, Any], gt_key: str = "gt") -> bool:
    """GT 有效：非 NULL 且 != 'noise'"""
    return is_valid_string(row.get(gt_key))


# ---------------------------------------------------------------------------
# 1. 预处理规范
# ---------------------------------------------------------------------------

_DISPLAY_ENVS = {
    "equation", "equation*", "align", "align*",
    "gather", "gather*", "multline", "multline*", "eqnarray", "eqnarray*", "array",
}


def sanitize_wrappers(s: str) -> str:
    """
    只做「剥皮」：剥掉最外层数学环境壳，不改变内部 token 语义。
    必须覆盖：\\[...\\], $$...$$, $...$, \\begin{equation}...\\end{equation} 等。
    """
    t = (s or "").strip()
    if not t or t.lower() == "noise":
        return ""
    changed = True
    while changed:
        changed = False
        if t.startswith("\\[") and t.rstrip().endswith("\\]") and len(t) >= 4:
            t = t[2:-2].strip()
            changed = True
            continue
        if t.startswith("$$") and t.rstrip().endswith("$$") and len(t) >= 4:
            t = t[2:-2].strip()
            changed = True
            continue
        if t.startswith("\\(") and t.rstrip().endswith("\\)") and len(t) >= 4:
            t = t[2:-2].strip()
            changed = True
            continue
        if t.startswith("$") and t.rstrip().endswith("$") and t.count("$") == 2:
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
    return t.strip()


def normalize_for_similarity(s: str) -> str:
    """
    用于相似度指标。建议：sanitize_wrappers + 压缩空白 + 删除纯排版命令。
    """
    t = sanitize_wrappers(s or "")
    if not t:
        return ""
    t = re.sub(r"\\quad\b|\\qquad\b", "", t)
    t = re.sub(r"\\,(?![a-zA-Z])|\\;(?![a-zA-Z])|\\:(?![a-zA-Z])|\\!(?![a-zA-Z])", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ---------------------------------------------------------------------------
# A1. Structural Validity — 判定 ok 的规则
# ---------------------------------------------------------------------------

class FailReason(str, Enum):
    EMPTY = "empty"
    BRACE_NEGATIVE = "brace_negative"
    BRACE_IMBALANCE = "brace_imbalance"
    LEFT_RIGHT_MISMATCH = "left_right_mismatch"
    ILLEGAL_PATTERN = "illegal_pattern"
    OK = "ok"


def structural_failure_reason(expr: str) -> FailReason:
    """Return OK if valid, else reason. 使用 as-is 字符串（不 sanitize）。"""
    s = (expr or "").strip()
    if not s:
        return FailReason.EMPTY
    bal = 0
    for ch in s:
        if ch == "{":
            bal += 1
        elif ch == "}":
            bal -= 1
        if bal < 0:
            return FailReason.BRACE_NEGATIVE
    if bal != 0:
        return FailReason.BRACE_IMBALANCE
    left_c = s.count(r"\left")
    right_c = s.count(r"\right")
    if left_c != right_c:
        return FailReason.LEFT_RIGHT_MISMATCH
    illegal = [
        r"\\cal\\",
        r"\\tilde\{\\cal",
        r"(?:^|[\s\{])[a-zA-Z0-9]\\mathrm",
        r"\\bf\s+\d",
    ]
    for p in illegal:
        if re.search(p, s):
            return FailReason.ILLEGAL_PATTERN
    return FailReason.OK


def is_structurally_valid(expr: str) -> bool:
    return structural_failure_reason(expr) == FailReason.OK


# ---------------------------------------------------------------------------
# Spec 对象：可执行的规范
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkSpec(ABC):
    """Benchmark 规范基类"""
    name: str
    requires_fields: List[str]
    pred_keys: List[str]  # 要评估的模型键
    raw_key: str = "raw"
    gt_key: str = "gt"

    def row_filter(self, row: Dict[str, Any]) -> bool:
        """样本是否进入该 benchmark"""
        return True

    def pred_in_denominator(self, pred: Any) -> bool:
        """pred 是否计入分母。A/B 类：NULL/noise 不进；C 类：进（记为 0）"""
        return True

    def pred_score_when_excluded(self) -> Optional[float]:
        """当 pred 不计入分母时返回 None；C 类 pred 为 NULL/noise 时返回 0"""
        return None

    @abstractmethod
    def preprocess(self, value: str, mode: str) -> str:
        """mode: 'as_is' | 'sanitized'"""
        pass

    @abstractmethod
    def aggregate(self, outputs: List[Dict]) -> Dict[str, Any]:
        pass


class A1StructuralSpec(BenchmarkSpec):
    """A1: Structural Validity Rate — 不需要 GT，pred 用 as-is，NULL/noise 不进分母"""
    name = "A1_structural_validity"
    requires_fields = ["paper_id", "idx"]
    pred_keys = []  # 由调用方传入

    def row_filter(self, row: Dict[str, Any]) -> bool:
        return True

    def pred_in_denominator(self, pred: Any) -> bool:
        return is_valid_string(pred)

    def preprocess(self, value: str, mode: str) -> str:
        # A1 必须 as-is，不 sanitize（否则掩盖带壳错误）
        return (value or "").strip()

    def aggregate(self, outputs: List[Dict]) -> Dict[str, Any]:
        ok = sum(1 for o in outputs if o.get("ok"))
        total = len(outputs)
        reasons = {}
        for o in outputs:
            r = o.get("fail_reason", FailReason.OK.value)
            reasons[r] = reasons.get(r, 0) + 1
        return {
            "ok_count": ok,
            "total_count": total,
            "rate": ok / total if total else 0.0,
            "fail_reason_histogram": reasons,
        }


class A2CommonStructuralSpec(A1StructuralSpec):
    """A2: Common-subset Structural — 所有 pred_keys 均为 valid 的样本"""
    name = "A2_common_structural_validity"

    def row_filter(self, row: Dict[str, Any]) -> bool:
        # 由调用方在 rows_common 上计算，此处仅继承
        return True


class B1CompileSpec(BenchmarkSpec):
    """B1: Single-formula Compile — as-is + sanitized 双口径，NULL/noise 不进分母"""
    name = "B1_single_formula_compile"
    requires_fields = ["paper_id", "idx"]

    def pred_in_denominator(self, pred: Any) -> bool:
        return is_valid_string(pred)

    def preprocess(self, value: str, mode: str) -> str:
        if mode == "sanitized":
            return sanitize_wrappers(value or "")
        return (value or "").strip()

    def aggregate(self, outputs: List[Dict]) -> Dict[str, Any]:
        ok = sum(1 for o in outputs if o.get("success"))
        total = len(outputs)
        reasons = {}
        for o in outputs:
            r = o.get("reason", "ok")
            reasons[r] = reasons.get(r, 0) + 1
        return {
            "ok_count": ok,
            "total_count": total,
            "rate": ok / total if total else 0.0,
            "reason_histogram": reasons,
        }


class C1SimilaritySpec(BenchmarkSpec):
    """
    C1: With-GT Similarity — 只在 gt_valid 子集上。
    pred 为 NULL/noise 时：必须计入分母，similarity=0。
    """
    name = "C1_with_gt_similarity"
    requires_fields = ["paper_id", "idx", "gt"]

    def row_filter(self, row: Dict[str, Any]) -> bool:
        return gt_valid(row, self.gt_key)

    def pred_in_denominator(self, pred: Any) -> bool:
        # C1：所有 gt_valid 行都计入分母，pred NULL/noise 也算（记为 0）
        return True

    def pred_score_when_excluded(self) -> Optional[float]:
        return None  # 不排除，NULL/noise 时显式赋 0

    def preprocess(self, value: str, mode: str) -> str:
        if mode == "sanitized":
            return normalize_for_similarity(value or "")
        v = (value or "").strip()
        return re.sub(r"\s+", " ", v) if v else ""

    def aggregate(self, outputs: List[Dict]) -> Dict[str, Any]:
        vals = [o.get("score", 0.0) for o in outputs]
        n = len(vals)
        return {
            "mean": sum(vals) / n if n else 0.0,
            "n": n,
            "pred_null_count": sum(1 for o in outputs if o.get("pred_state") == "null"),
            "pred_noise_count": sum(1 for o in outputs if o.get("pred_state") == "noise"),
        }


# ---------------------------------------------------------------------------
# 编译缓存：key = hash(mode + pred_string)
# ---------------------------------------------------------------------------

def compile_cache_key(mode: str, pred: str) -> str:
    return hashlib.sha256(f"{mode}::{pred}".encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 数据集 hash（用于 manifest）
# ---------------------------------------------------------------------------

def dataset_version_hash(rows: List[Dict], paper_ids: Optional[List[str]] = None) -> str:
    """数据集版本标识"""
    if paper_ids:
        h = hashlib.sha256(",".join(sorted(paper_ids)).encode()).hexdigest()[:12]
    else:
        pids = sorted(set(r.get("paper_id", "") for r in rows))
        h = hashlib.sha256(",".join(pids).encode()).hexdigest()[:12]
    n = len(rows)
    return f"{h}_n{n}"
