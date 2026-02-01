#!/usr/bin/env python3
"""
Step 3 merge_train_dataset: filter with_gt (sim>=min_score) + sample noise by ratio.
Output: train_dataset.jsonl for LoRA.
Usage: python tools/data/build_train_dataset.py [--no_filter]
"""
import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent

# 优先 data/train_dataset/train_unsloth_dataset，兼容 Repair_train_dataset
_DEFAULT_DIRS = [
    ROOT / "data" / "train_dataset" / "train_unsloth_dataset",
    ROOT / "data" / "Repair_train_dataset" / "train_unsloth_dataset",
]
DEFAULT_DIR = next((d for d in _DEFAULT_DIRS if d.exists()), _DEFAULT_DIRS[0])
DEFAULT_WITH_GT = DEFAULT_DIR / "with_gt.jsonl"
DEFAULT_SHORT_NOISE = DEFAULT_DIR / "short_noise.jsonl"
DEFAULT_LONG_NOISE = DEFAULT_DIR / "long_noise.jsonl"
DEFAULT_OUT = DEFAULT_DIR / "train_dataset.jsonl"


def _load_benchmark_metrics():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "benchmark", ROOT / "result_sample" / "benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_metrics


def load_jsonl(path: Path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main():
    parser = argparse.ArgumentParser(description="Merge with_gt + noise by ratio -> train_dataset.jsonl")
    parser.add_argument("--with_gt", type=Path, default=DEFAULT_WITH_GT, help="with_gt JSONL")
    parser.add_argument("--short_noise", type=Path, default=DEFAULT_SHORT_NOISE, help="short noise JSONL")
    parser.add_argument("--long_noise", type=Path, default=DEFAULT_LONG_NOISE, help="long noise JSONL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output train_dataset.jsonl")
    parser.add_argument("--min_score", type=float, default=0.5, help="Keep with_gt pairs with overall_score >= this")
    parser.add_argument("--short_ratio", type=float, default=0.3, help="Number of short_noise = min(len(short_noise), int(n_with_gt * this))")
    parser.add_argument("--long_ratio", type=float, default=0.1, help="Number of long_noise = min(len(long_noise), int(n_with_gt * this))")
    parser.add_argument("--full", action="store_true", help="Use FULL with_gt + short_noise + long_noise (不调节比例，完整 6k 数据集)")
    parser.add_argument("--no_filter", action="store_true", help="Skip quality filter, use all with_gt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and shuffle")
    args = parser.parse_args()

    with_gt_path = args.with_gt if args.with_gt.is_absolute() else ROOT / args.with_gt
    short_path = args.short_noise if args.short_noise.is_absolute() else ROOT / args.short_noise
    long_path = args.long_noise if args.long_noise.is_absolute() else ROOT / args.long_noise
    out_path = args.out if args.out.is_absolute() else ROOT / args.out

    if not with_gt_path.exists():
        print(f"with_gt not found: {with_gt_path}")
        sys.exit(1)

    with_gt_raw = load_jsonl(with_gt_path)
    print(f"Loaded with_gt: {len(with_gt_raw)} pairs from {with_gt_path.name}")

    if args.no_filter or args.full:
        with_gt_filtered = [{"input": o["input"], "output": o["output"]} for o in with_gt_raw]
        print("No filter: using all with_gt." + (" (--full)" if args.full else ""))
    else:
        compute_metrics = _load_benchmark_metrics()
        with_gt_filtered = []
        for i, obj in enumerate(with_gt_raw):
            if (i + 1) % 500 == 0:
                print(f"  scored {i+1}/{len(with_gt_raw)} ...", flush=True)
            raw = obj.get("input", "")
            out = obj.get("output", "")
            if not raw:
                continue
            if out and out.strip().lower() == "noise":
                with_gt_filtered.append({"input": raw, "output": out})
                continue
            m = compute_metrics(raw, out)
            if m.overall_score >= args.min_score:
                with_gt_filtered.append({"input": raw, "output": out})
        print(f"After filter (overall_score >= {args.min_score}): {len(with_gt_filtered)} pairs")

    n_with_gt = len(with_gt_filtered)
    short_list = load_jsonl(short_path) if short_path.exists() else []
    long_list = load_jsonl(long_path) if long_path.exists() else []

    if args.full:
        n_short, n_long = len(short_list), len(long_list)
        short_sampled = [{"input": o["input"], "output": o.get("output", "noise")} for o in short_list]
        long_sampled = [{"input": o["input"], "output": o.get("output", "noise")} for o in long_list]
        print(f"short_noise: FULL {len(short_sampled)} (no ratio)")
        print(f"long_noise:  FULL {len(long_sampled)} (no ratio)")
    else:
        n_short = min(int(n_with_gt * args.short_ratio), len(short_list))
        n_long = min(int(n_with_gt * args.long_ratio), len(long_list))
        short_sampled = []
        if short_list and n_short > 0:
            random.seed(args.seed)
            short_sampled = random.sample(short_list, min(n_short, len(short_list)))
            short_sampled = [{"input": o["input"], "output": o.get("output", "noise")} for o in short_sampled]
        print(f"short_noise: sampled {len(short_sampled)} (ratio={args.short_ratio})")
        long_sampled = []
        if long_list and n_long > 0:
            random.seed(args.seed + 1)
            long_sampled = random.sample(long_list, min(n_long, len(long_list)))
            long_sampled = [{"input": o["input"], "output": o.get("output", "noise")} for o in long_sampled]
        print(f"long_noise:  sampled {len(long_sampled)} (ratio={args.long_ratio})")

    merged = with_gt_filtered + short_sampled + long_sampled
    random.seed(args.seed + 2)
    random.shuffle(merged)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for o in merged:
            f.write(json.dumps({"input": o["input"], "output": o["output"]}, ensure_ascii=False) + "\n")

    print(f"Wrote train_dataset: {len(merged)} records (with_gt={n_with_gt}, short={len(short_sampled)}, long={len(long_sampled)}) -> {out_path}")


if __name__ == "__main__":
    main()
