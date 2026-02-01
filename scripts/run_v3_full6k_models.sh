#!/bin/bash
# 用 full6k 训练的 1.5B 和 7B 跑测试集，输出到 outputs/outputs_v3/{1.5B_full6k,7B_full6k}
# 用法: bash scripts/run_v3_full6k_models.sh [srun|srun_bg]
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PDF_DIR="${PDF_DIR:-$ROOT/data/arxiv_math_test/pdf}"
OUT_BASE="${OUT_BASE:-$ROOT/outputs/outputs_v3}"
MODE="${1:-}"

if [[ ! -d "$PDF_DIR" ]]; then
  echo "PDF dir not found: $PDF_DIR"
  exit 1
fi
mkdir -p "$OUT_BASE"

if [[ -f "$ROOT/scripts/env_cosmos.sh" ]]; then
  source "$ROOT/scripts/env_cosmos.sh"
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one() {
  local name="$1"
  local repair_mode="$2"
  local out_root="$OUT_BASE/$name"
  echo "[run_v3_full6k] $name -> $out_root (repair_mode=$repair_mode)"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" -u "$ROOT/scripts/run_batch_test_zeroshot.py" \
    --pdf_dir "$PDF_DIR" \
    --output_root "$out_root" \
    --repair_mode "$repair_mode" \
    --device cuda:0
}

run_1_5B() { run_one "1.5B_full6k" "finetuned_1.5B_full6k"; }
run_7B()   { run_one "7B_full6k"   "finetuned_7B_full6k"; }

if [[ "$MODE" == "srun" ]]; then
  SRUN_OPTS="${SRUN_OPTS:--A lu2025-7-98 -p gpua40 --gres=gpu:1 -t 04:00:00}"
  echo "[run_v3_full6k] Submitting 2 srun jobs (1.5B + 7B)"
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5B_full6k --repair_mode finetuned_1.5B_full6k --device cuda:0" &
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7B_full6k --repair_mode finetuned_7B_full6k --device cuda:0" &
  wait
  echo "[run_v3_full6k] All 2 jobs finished."
elif [[ "$MODE" == "srun_bg" ]]; then
  SRUN_OPTS="${SRUN_OPTS:--A lu2025-7-98 -p gpua40 --gres=gpu:1 -t 04:00:00}"
  echo "[run_v3_full6k] Submitting 2 srun jobs in background"
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5B_full6k --repair_mode finetuned_1.5B_full6k --device cuda:0" > "$OUT_BASE/1.5B_full6k_srun.log" 2>&1 &
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7B_full6k --repair_mode finetuned_7B_full6k --device cuda:0" > "$OUT_BASE/7B_full6k_srun.log" 2>&1 &
  echo "[run_v3_full6k] 2 srun jobs started. 查看: tail -f $OUT_BASE/1.5B_full6k_srun.log 等"
else
  run_1_5B
  run_7B
  echo "[run_v3_full6k] All 2 models done."
fi
