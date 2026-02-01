import sys
import json
import re
import time
from pathlib import Path
from typing import List, Dict, Any

from PIL import Image
from pipeline.detect_ocr import DetectionOCR
from pipeline.repair_model import RepairHead, is_structurally_valid_latex, _structural_failure_reason


# Config (paths from __file__, CWD-independent)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
LORA_DIR = str(_PROJECT_ROOT / "models" / "repair_lora_1.5B_2ep")
OUTPUT_ROOT = _PROJECT_ROOT / "outputs" / "pipeline_1.5B"


MATH_ENV_PATTERNS = [
    r"\\begin\{align\*?\}.*?\\end\{align\*?\}",
    r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}",
    r"\\begin\{align\}.*?\\end\{align\}",
    r"\\begin\{equation\}.*?\\end\{equation\}",
]


# Complete Pipeline
class CompletePipeline:
    def __init__(self, device: str = "cuda:0", output_root: Path = None):
        self.device = device
        self.detector = DetectionOCR(device=device)
        self._repair_head = None  # Optional: injected by app
        self._output_root = Path(output_root) if output_root is not None else OUTPUT_ROOT

    def set_repair_head(self, repair_head: RepairHead):
        """Inject pre-loaded RepairHead."""
        self._repair_head = repair_head

    # Step 1 — OCR
    def get_output_directory(self, pdf_path: Path) -> Path:
        out_root = self._output_root
        out_root.mkdir(parents=True, exist_ok=True)

        pdf_output_dir = out_root / pdf_path.stem
        pdf_output_dir.mkdir(parents=True, exist_ok=True)

        return pdf_output_dir

    def run_ocr(self, pdf_path: Path, output_dir: Path):
        results = self.detector.process_pdf(pdf_path, str(output_dir))
        json_path = output_dir / "pagewise_detection_ocr_results.json"
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return results

    # Step 2 — Merge bbox PNGs → formula_bbox_overview.pdf
    def merge_bbox_pngs_to_pdf(self, output_dir: Path):
        png_files = list(output_dir.glob("page_*_bbox.png"))
        if not png_files:
            return

        try:
            # Sort by page number
            def get_page_number(filename):
                match = re.search(r'page_(\d+)_bbox\.png', filename.name)
                return int(match.group(1)) if match else 0
            
            png_files_sorted = sorted(png_files, key=get_page_number)
            
            images = []
            for png_file in png_files_sorted:
                try:
                    img = Image.open(png_file).convert("RGB")
                    images.append(img)
                    print(f"   📄 Adding page {get_page_number(png_file)} to merged PDF")
                except Exception as e:
                    print(f"   ⚠️ Cannot open image {png_file.name}: {e}")

            if not images:
                return

            output_pdf = output_dir / "formula_bbox_overview.pdf"
            images[0].save(
                output_pdf, 
                save_all=True, 
                append_images=images[1:],
                resolution=100.0
            )

            # Remove original PNGs
            for p in png_files:
                p.unlink(missing_ok=True)
            
            print(f"   🖼️  Merged {len(images)} bbox PNGs in order → formula_bbox_overview.pdf")
            
        except Exception as e:
            print(f"   ⚠️  bbox merge failed: {e}")
            import traceback
            traceback.print_exc()

    # Step 3 — Remove temp files
    def remove_pages_dir(self, output_dir: Path):
        pages_dir = output_dir / "pages"
        if pages_dir.exists():
            for f in pages_dir.glob("*"):
                f.unlink()
            pages_dir.rmdir()

    def remove_single_page_json(self, output_dir: Path):
        for p in output_dir.glob("page_*_results.json"):
            p.unlink(missing_ok=True)

    def remove_empty_tex(self, output_dir: Path):
        pattern = r"\\begin\{equation\*\}(.*?)\\end\{equation\*\}"
        removed_count = 0
        for tex_path in output_dir.glob("page_*_formulas.tex"):
            content = tex_path.read_text(errors="ignore")
            if not re.findall(pattern, content, flags=re.S):
                tex_path.unlink(missing_ok=True)
                removed_count += 1
        if removed_count > 0:
            print(f"   🗑️  Removed {removed_count} empty TeX files")

    def cleanup_intermediate_files(self, output_dir: Path):
        print("🧹 Cleaning intermediate files...")
        self.merge_bbox_pngs_to_pdf(output_dir)
        self.remove_pages_dir(output_dir)
        self.remove_single_page_json(output_dir)
        self.remove_empty_tex(output_dir)

    # Step 4 — Extract formula blocks
    def collect_all_tex_files(self, output_dir: Path) -> str:
        all_content = []
        tex_files = list(output_dir.glob("page_*_formulas.tex"))
        # Sort by page number (avoid page_1, page_10, page_2 lexicographic order)
        def _page_num(p: Path) -> int:
            m = re.search(r"page_(\d+)_formulas\.tex", p.name)
            return int(m.group(1)) if m else 0
        tex_files = sorted(tex_files, key=_page_num)
        print(f"   📄 Found {len(tex_files)} TeX files")
        
        for tex_file in tex_files:
            try:
                content = tex_file.read_text(encoding="utf-8", errors="ignore")
                all_content.append(content)
            except Exception as e:
                print(f"   ⚠️ Cannot read {tex_file.name}: {e}")
        return "\n".join(all_content)

    def extract_math_blocks(self, text: str):
        text = re.sub(r"\\documentclass.*?\\begin\{document\}", "", text, flags=re.S)
        text = re.sub(r"\\end\{document\}", "", text)
        text = text.replace("noise", "")

        blocks = []
        for pat in MATH_ENV_PATTERNS:
            found = re.findall(pat, text, flags=re.S)
            blocks.extend([f.strip() for f in found])

        return blocks

    def normalize_block(self, block: str):
        block = re.sub(r"\\end\{align\*?\}.*", r"\\end{align*}", block, flags=re.S)
        block = re.sub(r"\\end\{equation\*?\}.*", r"\\end{equation*}", block, flags=re.S)
        return block.strip()

    # Step 5 — Repair via LoRA
    def repair_formulas(self, blocks, repair_head: RepairHead, return_debug: bool = False):
        repaired = []
        repair_debug = []
        for i, b in enumerate(blocks):
            out = repair_head.repair(b)
            is_noise = (out or "").strip().lower() == "noise"
            is_valid = is_structurally_valid_latex(out)
            kept = not is_noise and is_valid
            if kept:
                repaired.append(out)
            drop_reason = None
            if is_noise:
                drop_reason = "noise"
            elif not is_valid:
                drop_reason = "invalid_latex"
            if return_debug:
                entry = {
                    "index": i,
                    "raw": b[:200] + ("..." if len(b) > 200 else ""),
                    "repaired": (out[:200] + ("..." if len(out) > 200 else "")) if out else "",
                    "kept": kept,
                    "drop_reason": drop_reason,
                }
                if not kept and out:
                    entry["repaired_full"] = out
                    if drop_reason == "invalid_latex":
                        entry["invalid_reason"] = _structural_failure_reason(out)
                repair_debug.append(entry)
        if return_debug:
            return repaired, repair_debug
        return repaired

    # Step 6 — Write final LaTeX
    def write_final_latex(self, output_dir: Path, repaired_list):
        output_tex = output_dir / "repaired_formulas.tex"

        preamble = r"""
\documentclass{article}
\usepackage{amsmath, amssymb, amsfonts}
\usepackage{bm}
\begin{document}
"""

        ending = r"""
\end{document}
"""

        with output_tex.open("w", encoding="utf-8") as f:
            f.write(preamble)

            for eq in repaired_list:
                content = re.sub(r"\\begin\{.*?\}", "", eq)
                content = re.sub(r"\\end\{.*?\}", "", content)
                content = content.strip()

                if content:
                    f.write("\\begin{equation}\n")
                    f.write(content + "\n")
                    f.write("\\end{equation}\n\n")

            f.write(ending)

        return output_tex

    def _write_final_formulas_json(self, output_dir: Path, repaired_list: list):
        """Write repaired_formulas.json."""
        output_json = output_dir / "repaired_formulas.json"
        output_json.write_text(
            json.dumps({"formulas": repaired_list}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return output_json

    def _print_repair_debug(self, repair_debug: list):
        """Print repair: raw->repaired, kept or drop_reason."""
        if not repair_debug:
            return
        kept_count = sum(1 for e in repair_debug if e.get("kept"))
        dropped = [e for e in repair_debug if not e.get("kept")]
        print(f"  [Repair] blocks_total={len(repair_debug)}, kept={kept_count}, dropped={len(dropped)}")
        for e in dropped:
            reason = e.get("drop_reason") or "unknown"
            print(f"    dropped index={e.get('index')} reason={reason}")
            print(f"      raw: {e.get('raw', '')[:80]}...")
            print(f"      repaired: {e.get('repaired', '')[:80]}...")

    # Main process
    def process_pdf(self, pdf_path: Path):
        output_dir = self.get_output_directory(pdf_path)

        self.run_ocr(pdf_path, output_dir)
        self.cleanup_intermediate_files(output_dir)

        all_text = self.collect_all_tex_files(output_dir)
        blocks = [self.normalize_block(b) for b in self.extract_math_blocks(all_text)]

        repair_head = self._repair_head
        if repair_head is None:
            repair_head = RepairHead(device=self.device, mode="local_1_5B", lora_dir=LORA_DIR)
        repaired_list, repair_debug = self.repair_formulas(blocks, repair_head, return_debug=True)

        # Write and print repair debug
        repair_debug_path = output_dir / "repair_step_debug.json"
        repair_debug_path.write_text(
            json.dumps({"blocks_total": len(blocks), "blocks_kept": len(repaired_list), "entries": repair_debug}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n[Repair debug] Written: {repair_debug_path}")
        self._print_repair_debug(repair_debug)

        final_tex = self.write_final_latex(output_dir, repaired_list)
        self._write_final_formulas_json(output_dir, repaired_list)
        print(f"FINISHED → {final_tex}")
        return True


# MAIN
def main():
    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <PDF>")
        return

    pdf_path = Path(sys.argv[1])
    pipeline = CompletePipeline(device="cuda:0")
    pipeline.process_pdf(pdf_path)


if __name__ == "__main__":
    main()