# detect_ocr.py — Formula detection + OCR (YOLO + Pix2Tex)
import re
import tempfile
import torch
import cv2  # required by doclayout_yolo for image I/O
from PIL import Image, ImageDraw
from typing import List, Dict, Any
from pathlib import Path
import json
import fitz

from huggingface_hub import hf_hub_download
from doclayout_yolo import YOLOv10
from pix2tex import cli as pix2tex


# IoU NMS, small-box filter, junk-label filter

def _box_area(bbox: List[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _box_iou(bbox_a: List[float], bbox_b: List[float]) -> float:
    """IoU of two boxes."""
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    area_a = _box_area(bbox_a)
    area_b = _box_area(bbox_b)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms_boxes(boxes: List[Dict], iou_threshold: float = 0.5, return_removed: bool = False):
    """NMS: keep higher-score box when IoU >= threshold."""
    if not boxes:
        return ([], []) if return_removed else []
    sorted_boxes = sorted(boxes, key=lambda b: b["score"], reverse=True)
    keep = []
    removed = []
    for b in sorted_boxes:
        keep_this = True
        matched_keep = None
        best_iou = 0.0
        for k in keep:
            iou = _box_iou(b["bbox"], k["bbox"])
            if iou >= iou_threshold:
                keep_this = False
                if iou > best_iou:
                    best_iou = iou
                    matched_keep = k
        if keep_this:
            keep.append(b)
        elif return_removed and matched_keep is not None:
            removed.append({
                "removed": {"bbox": b["bbox"], "score": b["score"], "label": b.get("label", "")},
                "kept": {"bbox": matched_keep["bbox"], "score": matched_keep["score"], "label": matched_keep.get("label", "")},
                "iou": round(best_iou, 4)
            })
    if return_removed:
        return (keep, removed)
    return keep


def _filter_small_boxes(boxes: List[Dict], min_area_pixels: float = 200.0, return_removed: bool = False):
    """Drop boxes below min_area. Returns (kept, removed) if return_removed."""
    kept = []
    removed = []
    for b in boxes:
        area = _box_area(b["bbox"])
        if area >= min_area_pixels:
            kept.append(b)
        else:
            if return_removed:
                removed.append({"bbox": b["bbox"], "area": round(area, 1), "score": b["score"], "label": b.get("label", "")})
    if return_removed:
        return (kept, removed)
    return kept


def _is_junk_label(label: str) -> bool:
    """True if label is caption/number junk."""
    s = label.strip()
    # Parentheses + digits only, e.g. (3), (3), (1), (2)
    if re.match(r"^[\(\（\s]*\d+[\)\）\s]*$", s):
        return True
    # Common caption/number patterns
    if re.match(r"^(label|figure|fig|caption)?\s*[：:]\s*[\(\（]?\d+[\)\）]?\s*$", s, re.I):
        return True
    return False


def _filter_junk_labels(boxes: List[Dict], return_removed: bool = False):
    """Drop boxes with caption/number labels. Returns (kept, removed) if return_removed."""
    kept = []
    removed = []
    for b in boxes:
        if _is_junk_label(b.get("label", "")):
            if return_removed:
                removed.append({"bbox": b["bbox"], "label": b.get("label", ""), "score": b["score"]})
        else:
            kept.append(b)
    if return_removed:
        return (kept, removed)
    return kept


def _print_detection_debug(page_key: str, debug: Dict):
    """Print YOLO postprocess summary."""
    if not debug:
        return
    raw = debug.get("raw_count", 0)
    after_small = debug.get("after_small_filter", raw)
    after_junk = debug.get("after_junk_filter", after_small)
    after_nms = debug.get("after_nms", after_junk)
    small_removed = debug.get("small_removed", [])
    junk_removed = debug.get("junk_removed", [])
    nms_removed = debug.get("nms_removed", [])

    print(f"  [YOLO postprocess] {page_key}: raw={raw} -> small_removed={len(small_removed)}, junk_removed={len(junk_removed)}, nms_removed={len(nms_removed)} -> final={after_nms}")
    for i, r in enumerate(small_removed):
        print(f"    small_removed[{i}]: bbox={r.get('bbox')}, area={r.get('area')}, label={r.get('label')}")
    for i, r in enumerate(junk_removed):
        print(f"    junk_removed[{i}]: bbox={r.get('bbox')}, label={r.get('label')}")
    for i, r in enumerate(nms_removed):
        print(f"    nms_removed[{i}]: iou={r.get('iou')}, removed_bbox={r.get('removed', {}).get('bbox')}, kept_bbox={r.get('kept', {}).get('bbox')}")


# Project root (pipeline/ at root)
_DETECT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_YOLO_PT = _DETECT_PROJECT_ROOT / "models" / "yolo.pt"


class DetectionOCR:

    def __init__(self, device=None):
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"[DetectionOCR] Using {self.device}")

        # Load YOLO: prefer models/yolo.pt, else HF
        if MODELS_YOLO_PT.exists():
            print(f"[DetectionOCR] Loading YOLO from {MODELS_YOLO_PT}...")
            local_pt = str(MODELS_YOLO_PT)
        else:
            repo_id = "juliozhao/DocLayout-YOLO-DocStructBench"
            filename = "doclayout_yolo_docstructbench_imgsz1024.pt"
            print(f"[DetectionOCR] models/yolo.pt not found, loading from Hugging Face ({repo_id})...")
            local_pt = hf_hub_download(repo_id=repo_id, filename=filename)
        self.yolo = YOLOv10(local_pt).to(self.device)
        self.names = self.yolo.names

        # Load Pix2TeX OCR
        print("[DetectionOCR] Loading LatexOCR...")
        self.pix2tex = pix2tex.LatexOCR()

    # 1. DETECTION

    def detect_formula_regions(
        self,
        image_path: str,
        iou_threshold: float = 0.65,
        min_area_pixels: float = 200.0,
        filter_junk_labels: bool = True,
        use_postprocess: bool = True,
        conf_threshold: float = 0.2,
        return_debug: bool = False,
    ):
        """YOLO detect formulas; optional postprocess. Returns (results, debug) if return_debug."""
        det = self.yolo.predict(
            image_path,
            imgsz=1024,
            conf=conf_threshold,
            device=self.device,
            verbose=False
        )[0]

        xyxy = det.boxes.xyxy.cpu().numpy()
        cls_ids = det.boxes.cls.cpu().numpy().astype(int)
        scores = det.boxes.conf.cpu().numpy()

        results = []
        for i, cid in enumerate(cls_ids):
            label = self.names[cid]
            if "formula" in label.lower():
                x1, y1, x2, y2 = xyxy[i]
                results.append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "label": label,
                    "score": float(scores[i])
                })

        debug = None
        if use_postprocess:
            if return_debug:
                debug = {"raw_count": len(results)}
                # 1) Small-box
                results, small_removed = _filter_small_boxes(results, min_area_pixels=min_area_pixels, return_removed=True)
                debug["after_small_filter"] = len(results)
                debug["small_removed"] = small_removed
                # 2) Junk
                if filter_junk_labels:
                    results, junk_removed = _filter_junk_labels(results, return_removed=True)
                    debug["after_junk_filter"] = len(results)
                    debug["junk_removed"] = junk_removed
                else:
                    debug["after_junk_filter"] = len(results)
                    debug["junk_removed"] = []
                # 3) NMS
                results, nms_removed = _nms_boxes(results, iou_threshold=iou_threshold, return_removed=True)
                debug["after_nms"] = len(results)
                debug["nms_removed"] = nms_removed
            else:
                results = _filter_small_boxes(results, min_area_pixels=min_area_pixels)
                if filter_junk_labels:
                    results = _filter_junk_labels(results)
                results = _nms_boxes(results, iou_threshold=iou_threshold)
        if return_debug and debug is not None:
            return results, debug
        return results

    # 2. OCR

    def extract_latex_from_region(self, page_img: Image.Image, region) -> str:
        x1, y1, x2, y2 = map(int, region["bbox"])
        crop = page_img.crop((x1, y1, x2, y2))

        try:
            result = self.pix2tex(crop)
            if isinstance(result, dict):
                return result.get("latex", "")
            return str(result)
        except Exception as e:
            print("[OCR] Error:", e)
            return ""
        
    # 3. DRAW BBOX

    def draw_bounding_boxes(self, image_path, regions, output_path):
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        for i, region in enumerate(regions):
            x1, y1, x2, y2 = map(int, region["bbox"])
            draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
            draw.text((x1, max(0, y1-20)), f"Formula {i+1}", fill="red")

        img.save(output_path)
        print(f"[BBox] Saved:", output_path)

    # 4. SAVE TEX

    def save_latex_to_tex(self, regions, output_path):

        lines = [
            r"\documentclass{article}",
            r"\usepackage{amsmath, amssymb}",
            r"\begin{document}"
        ]

        for i, r in enumerate(regions):
            lines.append(r"\begin{equation*}")
            lines.append(r.get("raw_latex", ""))
            lines.append(r"\end{equation*}")
            lines.append("")

        lines.append(r"\end{document}")
        Path(output_path).write_text("\n".join(lines), encoding="utf-8")
        print("[TeX] Saved:", output_path)

    # 5. SAVE JSON

    def save_results_to_json(self, regions, output_path):
        Path(output_path).write_text(
            json.dumps({"formulas": regions, "total": len(regions)}, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        print("[JSON] Saved:", output_path)

    # 6. PROCESS IMAGE

    def process_image(self, image_path, output_dir, return_detection_debug: bool = False):
        Path(output_dir).mkdir(exist_ok=True)
        img_name = Path(image_path).stem

        page = Image.open(image_path).convert("RGB")
        out = self.detect_formula_regions(image_path, return_debug=return_detection_debug)
        if return_detection_debug:
            regions, detection_debug = out
        else:
            regions, detection_debug = out, None

        results = []
        for region in regions:
            latex = self.extract_latex_from_region(page, region)
            region["raw_latex"] = latex
            results.append(region)

        # Save bbox image
        bbox_path = f"{output_dir}/{img_name}_bbox.png"
        self.draw_bounding_boxes(image_path, results, bbox_path)

        # Save tex
        tex_path = f"{output_dir}/{img_name}_formulas.tex"
        self.save_latex_to_tex(results, tex_path)

        # Save json
        json_path = f"{output_dir}/{img_name}_results.json"
        self.save_results_to_json(results, json_path)

        if return_detection_debug:
            return results, detection_debug
        return results

    # 7. PROCESS PDF

    def process_pdf(self, pdf_path, output_dir="output", write_detection_debug: bool = True):
        Path(output_dir).mkdir(exist_ok=True)

        doc = fitz.open(pdf_path)
        all_results = {}
        all_detection_debug = {}

        # Use a local temp dir for page images to avoid NFS/quota on shared output_dir
        # (e.g. /home on compute node); only final bbox/tex/json go to output_dir.
        with tempfile.TemporaryDirectory(prefix="smollatex_pages_") as page_tmp:
            page_tmp_path = Path(page_tmp)
            for i in range(len(doc)):
                page = doc[i]
                pix = page.get_pixmap(dpi=300)

                img_file = page_tmp_path / f"page_{i+1}.png"
                pix.save(str(img_file))

                print(f"\n[PDF] Page {i+1}")
                out = self.process_image(str(img_file), output_dir, return_detection_debug=write_detection_debug)
                if write_detection_debug:
                    page_results, page_debug = out
                    key = f"page_{i+1}"
                    all_detection_debug[key] = page_debug
                    # Print postprocess summary
                    _print_detection_debug(key, page_debug)
                else:
                    page_results = out

                all_results[f"page_{i+1}"] = {
                    "total": len(page_results),
                    "formulas": page_results
                }

        overall_json = Path(output_dir) / "pagewise_detection_ocr_results.json"
        overall_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), "utf-8")

        if write_detection_debug and all_detection_debug:
            debug_path = Path(output_dir) / "detection_step_debug.json"
            debug_path.write_text(json.dumps(all_detection_debug, indent=2, ensure_ascii=False), "utf-8")
            print(f"\n[Detection debug] Written: {debug_path}")

        print("\n== Done ==")
        print("Output:", output_dir)
        return all_results

