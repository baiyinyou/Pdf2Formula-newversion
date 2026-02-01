#!/usr/bin/env python3
"""
Convert train_A_withgt_noise -> with_gt/short_noise/long_noise (Unsloth format).
Noise split: len(raw)<=long_threshold -> short_noise, else long_noise.
Usage: python tools/data/train_A_to_unsloth.py [--in-dir DIR] [--out-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_IN = ROOT / "data" / "train_A_withgt_noise"
DEFAULT_OUT = ROOT / "data" / "Repair_train_dataset" / "train_unsloth_dataset"


def main():
    parser = argparse.ArgumentParser(description="train_A_withgt_noise -> with_gt/short_noise/long_noise")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN, help="Input dir")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output dir")
    parser.add_argument("--long-threshold", type=int, default=80, help="Noise len > this -> long_noise")
    args = parser.parse_args()

    in_dir = args.in_dir if args.in_dir.is_absolute() else ROOT / args.in_dir
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir

    if not in_dir.exists():
        print(f"[train_A_to_unsloth] Input dir not found: {in_dir}")
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    with_gt_list = []
    short_noise_list = []
    long_noise_list = []

    for path in sorted(in_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                task = rec.get("task", "")
                raw = rec.get("raw_ocr", "") or ""
                gt = rec.get("gt_latex", None)
                if task == "with_gt":
                    out_val = (gt if isinstance(gt, str) and gt.strip() else "") or ""
                    with_gt_list.append({"input": raw, "output": out_val})
                elif task == "noise":
                    out_val = "noise"
                    if len(raw) <= args.long_threshold:
                        short_noise_list.append({"input": raw, "output": out_val})
                    else:
                        long_noise_list.append({"input": raw, "output": out_val})

    def write_jsonl(path: Path, rows: list):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "with_gt.jsonl", with_gt_list)
    write_jsonl(out_dir / "short_noise.jsonl", short_noise_list)
    write_jsonl(out_dir / "long_noise.jsonl", long_noise_list)
    print(f"[train_A_to_unsloth] with_gt: {len(with_gt_list)}, short_noise: {len(short_noise_list)}, long_noise: {len(long_noise_list)} -> {out_dir}")
    print("[train_A_to_unsloth] Done.")


if __name__ == "__main__":
    main()
