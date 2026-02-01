#!/bin/bash
# 完整 v3 流程：可选等待训练 → 四路测试 → merge → benchmark(无 GT)
# 用法（项目根目录）:
#   bash scripts/run_v3_pipeline.sh                    # 只做 merge + benchmark（假定四路已跑完）
#   bash scripts/run_v3_pipeline.sh run_tests          # 先跑四路（background），再 merge + benchmark
#   bash scripts/run_v3_pipeline.sh run_tests srun     # 四路用 srun 提交，再 merge + benchmark
#   bash scripts/run_v3_pipeline.sh wait 12345,12346   # 等待 SLURM 作业 12345,12346 结束后再跑四路 + merge + benchmark
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_BASE="${OUT_BASE:-$ROOT/outputs/outputs_v3}"
MERGED_JSON="$OUT_BASE/merged_v3.json"

wait_slurm_jobs() {
  local ids="$1"
  if [[ -z "$ids" ]]; then return; fi
  echo "[v3 pipeline] Waiting for SLURM job(s): $ids"
  for j in ${ids//,/ }; do
    while squeue -j "$j" 2>/dev/null | grep -q "$j"; do sleep 60; done
  done
  echo "[v3 pipeline] Jobs finished."
}

run_tests() {
  local mode="${1:-background}"
  if [[ "$mode" == "srun" ]]; then
    bash "$ROOT/scripts/run_v3_four_models.sh" srun
  else
    bash "$ROOT/scripts/run_v3_four_models.sh" background
  fi
}

run_merge() {
  echo "[v3 pipeline] Merge outputs_v3 -> $MERGED_JSON"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" -u "$ROOT/tools/eval/merge_outputs_v3.py" --base "$OUT_BASE" --out "$MERGED_JSON"
}

run_benchmark_no_gt() {
  echo "[v3 pipeline] Benchmark (no GT) on $MERGED_JSON"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" -u "$ROOT/tools/eval/run_benchmark_no_gt.py" --input "$MERGED_JSON" --out_dir "$OUT_BASE"
}

# --- main
if [[ -f "$ROOT/scripts/env_cosmos.sh" ]]; then
  source "$ROOT/scripts/env_cosmos.sh"
fi

case "${1:-}" in
  wait)
    wait_slurm_jobs "${2:-}"
    run_tests "${3:-background}"
    run_merge
    run_benchmark_no_gt
    ;;
  run_tests)
    run_tests "${2:-background}"
    run_merge
    run_benchmark_no_gt
    ;;
  merge)
    run_merge
    run_benchmark_no_gt
    ;;
  *)
    # 仅 merge + benchmark（默认：假定四路已跑完）
    run_merge
    run_benchmark_no_gt
    ;;
esac

echo "[v3 pipeline] Done. Merged: $MERGED_JSON | Report: $OUT_BASE/benchmark_no_gt_report.json"
