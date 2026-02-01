#!/usr/bin/env python3
"""
Merge outputs_v3 multi-model outputs into single JSON: raw + repair_* per model.
Align by 1.5B repair_step_debug canonical order; match others by raw (null/noise allowed).
Output: paper_id, index, raw, repair_1_5B, repair_7B, repair_1_5B_zeroshot, repair_7B_zeroshot, gt=null.
Usage: python tools/eval/merge_outputs_v3.py [--base PATH] [--out PATH]
"""
import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent

# Model dir names under outputs_v3
V3_MODELS = ["1.5B", "7B", "1.5Bzeroshot", "7Bzeroshot", "1.5B_full6k", "7B_full6k"]
MERGE_KEYS = ["repair_1_5B", "repair_7B", "repair_1_5B_zeroshot", "repair_7B_zeroshot", "repair_1_5B_full6k", "repair_7B_full6k"]  # Maps to V3_MODELS


def _normalize(s: str) -> str:
    if not s:
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _raw_similarity(a: str, b: str) -> float:
    na, nb = _normalize(a), _normalize(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def load_repair_entries(output_dir: Path) -> List[Dict[str, Any]]:
    p = output_dir / "repair_step_debug.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    entries = data.get("entries", [])
    entries.sort(key=lambda e: e.get("index", 0))
    return entries


def merge_paper(paper_id: str, base: Path) -> List[Dict[str, Any]]:
    """Align by 1.5B canonical; match others by index/raw; fill null for missing."""
    canonical_dir = base / "1.5B" / paper_id
    canonical = load_repair_entries(canonical_dir)
    if not canonical:
        return []

    by_model: Dict[str, List[Dict]] = {}
    for name in V3_MODELS:
        d = base / name / paper_id
        by_model[name] = load_repair_entries(d)

    def _get_repair_value(entry: Dict) -> Optional[str]:
        """Keep noise for eval: use repaired if kept; else output noise if repaired==noise."""
        rep = (entry.get("repaired") or "").strip()
        if entry.get("kept"):
            return rep if rep else None
        if rep and rep.lower() == "noise":
            return "noise"
        return None

    rows = []
    for i, entry in enumerate(canonical):
        raw = (entry.get("raw") or "").strip()
        rep_1_5b = _get_repair_value(entry)

        row: Dict[str, Any] = {
            "paper_id": paper_id,
            "index": i,
            "raw": raw or None,
            "repair_1_5B": rep_1_5b,
            "repair_7B": None,
            "repair_1_5B_zeroshot": None,
            "repair_7B_zeroshot": None,
            "repair_1_5B_full6k": None,
            "repair_7B_full6k": None,
            "gt": None,
        }

        for model_name, key in zip(V3_MODELS[1:], MERGE_KEYS[1:]):
            entries = by_model.get(model_name, [])
            best_rep = None
            best_sim = -1.0
            for e in entries:
                r = (e.get("raw") or "").strip()
                rep = _get_repair_value(e)  # includes noise
                if rep is None:
                    continue
                sim = _raw_similarity(raw, r)
                if sim > best_sim:
                    best_sim = sim
                    best_rep = rep if sim >= 0.85 else None
            if best_sim >= 0.85 and best_rep is not None:
                row[key] = best_rep
            elif len(entries) > i:
                e = entries[i]
                if (e.get("raw") or "").strip() == raw:
                    row[key] = _get_repair_value(e)

        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Merge outputs_v3 (1.5B, 7B, 1.5Bzeroshot, 7Bzeroshot) -> one JSON")
    parser.add_argument("--base", type=Path, default=ROOT / "outputs" / "outputs_v3", help="outputs_v3 root dir")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path, default base/merged_v3.json")
    args = parser.parse_args()

    base = args.base if args.base.is_absolute() else ROOT / args.base
    if not base.exists():
        print(f"Not found: {base}")
        return 1

    # Collect paper_ids from 1.5B subdir
    one_5b = base / "1.5B"
    paper_ids = sorted(d.name for d in one_5b.iterdir() if d.is_dir() and (d / "repair_step_debug.json").exists())
    if not paper_ids:
        print(f"No papers with repair_step_debug in {one_5b}")
        return 1

    all_rows: List[Dict[str, Any]] = []
    for paper_id in paper_ids:
        all_rows.extend(merge_paper(paper_id, base))

    out_path = args.out if args.out and args.out.is_absolute() else (ROOT / args.out if args.out else base / "merged_v3.json")
    out_path = out_path if out_path.is_absolute() else ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "papers": paper_ids,
        "n_rows": len(all_rows),
        "models": MERGE_KEYS,
        "formulas": all_rows,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(all_rows)} rows ({len(paper_ids)} papers) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
