#!/usr/bin/env python3
"""
Data construction: arXiv -> GT clean -> YOLO+Pix2Tex raw -> align -> merge -> train.
Steps: 1=extract_gt, 2=align_ocr_gt, 3=merge_train_dataset, 4=publish_test_dataset.
Usage: python tools/data/create_data.py --step [1|2|3|4|all]
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def run(cmd: list, cwd: Path = None) -> bool:
    cwd = cwd or ROOT
    print(f"[run] {' '.join(cmd)}")
    ret = subprocess.run(cmd, cwd=str(cwd))
    return ret.returncode == 0


def step1_gt_extract_and_clean() -> bool:
    """Step 1: extract_gt, clean -> gt_cleaned_2."""
    return run([sys.executable, str(ROOT / "tools" / "data" / "gen_gt.py")])


def step2_alignment() -> bool:
    """Step 2: align raw with GT; optional refine/filter."""
    ok = run([sys.executable, str(ROOT / "tools" / "data" / "gen_aligned.py")])
    if not ok:
        return False
    run([sys.executable, str(ROOT / "tools" / "data" / "generate_pseudo_labels.py")])
    run([sys.executable, str(ROOT / "tools" / "data" / "gen_train.py")])
    return True


def step3_train_merge() -> bool:
    """Step 3: merge with_gt + noise -> train_dataset.jsonl."""
    return run([sys.executable, str(ROOT / "tools" / "data" / "build_train_dataset.py")])


def step4_publish_dataset() -> bool:
    """Step 4: publish test dataset (placeholder)."""
    print("Step 4: build_our_json_from_test_dataset removed. Use arxiv_math_test/gt for test.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Data construction: arXiv -> GT -> raw -> align -> merge -> train")
    parser.add_argument("--step", type=str, default="all",
                        choices=["1", "2", "3", "4", "all"],
                        help="1=extract_gt, 2=align_ocr_gt, 3=merge_train_dataset, 4=publish_test_dataset, all=1→2→3")
    args = parser.parse_args()

    if args.step == "all":
        for name, fn in [("1", step1_gt_extract_and_clean), ("2", step2_alignment), ("3", step3_train_merge)]:
            print(f"\n=== Step {name} ===")
            if not fn():
                print(f"Step {name} failed.")
                sys.exit(1)
        print("\nSteps 1–3 done. Step 4: python tools/data/create_data.py --step 4")
        return

    steps = {"1": step1_gt_extract_and_clean, "2": step2_alignment, "3": step3_train_merge, "4": step4_publish_dataset}
    if not steps[args.step]():
        sys.exit(1)


if __name__ == "__main__":
    main()
