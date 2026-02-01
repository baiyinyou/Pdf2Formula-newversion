#!/usr/bin/env python3
"""
Fetch arXiv: PDF + tex tar.gz.
Usage: python tools/data/fetch_arxiv.py PAPER_ID [--out-pdf DIR] [--out-tex DIR]
"""
import argparse
import sys
from pathlib import Path

try:
    import urllib.request
    import ssl
except ImportError:
    urllib.request = None

ROOT = Path(__file__).resolve().parent.parent.parent

ARXIV_PDF = "https://arxiv.org/pdf/{id}.pdf"
ARXIV_SOURCE = "https://arxiv.org/e-print/{id}"


def download_url(url: str, dest: Path, paper_id: str) -> bool:
    try:
        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; SmolLatexFormula/1.0)"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(resp.read())
        return True
    except Exception as e:
        print(f"[fetch_arxiv] Download failed {paper_id}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Fetch arXiv PDF + tex tar.gz")
    parser.add_argument("paper_id", help="arXiv ID, e.g. 2512.05089v1")
    parser.add_argument("--out-pdf", type=Path, default=ROOT / "data" / "arxiv_math_test" / "pdf", help="PDF output dir")
    parser.add_argument("--out-tex", type=Path, default=ROOT / "data" / "arxiv_math_test" / "tex", help="tex tar.gz output dir")
    args = parser.parse_args()

    paper_id = args.paper_id.strip()
    out_pdf = args.out_pdf if args.out_pdf.is_absolute() else ROOT / args.out_pdf
    out_tex = args.out_tex if args.out_tex.is_absolute() else ROOT / args.out_tex

    pdf_path = out_pdf / f"{paper_id}.pdf"
    tex_path = out_tex / f"{paper_id}.tar.gz"

    print(f"[fetch_arxiv] Fetch: {paper_id}")
    print(f"  PDF:  {ARXIV_PDF.format(id=paper_id)}")
    print(f"  tex:  {ARXIV_SOURCE.format(id=paper_id)}")

    ok_pdf = download_url(ARXIV_PDF.format(id=paper_id), pdf_path, paper_id)
    ok_tex = download_url(ARXIV_SOURCE.format(id=paper_id), tex_path, paper_id)

    if ok_pdf:
        print(f"  -> PDF saved: {pdf_path}")
    if ok_tex:
        print(f"  -> tex saved: {tex_path}")

    if not (ok_pdf and ok_tex):
        sys.exit(1)
    print("[fetch_arxiv] Done.")


if __name__ == "__main__":
    main()
