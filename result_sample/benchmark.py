"""
Thin wrapper: re-export compute_metrics from tools.eval.benchmark.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval.benchmark import compute_metrics

__all__ = ["compute_metrics"]
