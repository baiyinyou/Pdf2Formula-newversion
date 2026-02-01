#!/usr/bin/env python3
"""
Run YOLO+Pix2Tex on PDF -> overall_ocr_results.json for gen_aligned.
Usage: python tools/data/run_ocr_for_align.py PAPER_ID [--pdf PATH] [--ocr-dir DIR]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main():
    parser = argparse.ArgumentParser(description="Run OCR on PDF -> overall_ocr_results.json")
    parser.add_argument("paper_id", help="Paper ID")
    parser.add_argument("--pdf", type=Path, default=None, help="PDF path")
    parser.add_argument("--ocr-dir", type=Path, default=None, help="OCR output root dir")
    parser.add_argument("--no-debug", action="store_true", help="Skip detection_step_debug.json")
    args = parser.parse_args()

    paper_id = args.paper_id.strip()
    pdf_path = args.pdf if args.pdf is not None else ROOT / "data" / "arxiv_math_test" / "pdf" / f"{paper_id}.pdf"
    if not pdf_path.is_absolute():
        pdf_path = ROOT / pdf_path
    ocr_root = args.ocr_dir if args.ocr_dir is not None else ROOT / "data" / "Pix2tex_test_1"
    if not ocr_root.is_absolute():
        ocr_root = ROOT / ocr_root

    if not pdf_path.exists():
        print(f"[run_ocr_for_align] PDF not found: {pdf_path}")
        sys.exit(1)

    output_dir = ocr_root / paper_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use pipeline DetectionOCR
    sys.path.insert(0, str(ROOT))
    from pipeline.detect_ocr import DetectionOCR

    detector = DetectionOCR()
    # Writes pagewise_detection_ocr_results.json
    detector.process_pdf(str(pdf_path), str(output_dir), write_detection_debug=not args.no_debug)

    # gen_aligned expects overall_ocr_results.json (same structure)
    pagewise_path = output_dir / "pagewise_detection_ocr_results.json"
    overall_path = output_dir / "overall_ocr_results.json"
    if not pagewise_path.exists():
        print(f"[run_ocr_for_align] No {pagewise_path}")
        sys.exit(1)
    data = json.loads(pagewise_path.read_text(encoding="utf-8"))
    overall_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[run_ocr_for_align] Wrote {overall_path}")
    print("[run_ocr_for_align] Done.")


if __name__ == "__main__":
    main()
