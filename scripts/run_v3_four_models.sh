#!/bin/bash
# 对测试集 data/arxiv_math_test/pdf 分别跑四路模型，输出到 outputs/outputs_v3/{1.5B,7B,1.5Bzeroshot,7Bzeroshot}/paper_id
# 用法（项目根目录）:
#   bash scripts/run_v3_four_models.sh           # 前台顺序跑
#   bash scripts/run_v3_four_models.sh background # 四路后台并行
#   bash scripts/run_v3_four_models.sh srun      # 用 srun 各跑一路，等待结束
#   bash scripts/run_v3_four_models.sh srun_bg   # 四路 srun 后台跑，脚本立即退出；建议: nohup bash scripts/run_v3_four_models.sh srun_bg &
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
  echo "[run_v3] $name -> $out_root (repair_mode=$repair_mode)"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" -u "$ROOT/scripts/run_batch_test_zeroshot.py" \
    --pdf_dir "$PDF_DIR" \
    --output_root "$out_root" \
    --repair_mode "$repair_mode" \
    --device cuda:0
}

run_1_5B() { run_one "1.5B" "finetuned_1.5B"; }
run_7B()   { run_one "7B"   "finetuned_7B"; }
run_1_5B_zs() { run_one "1.5Bzeroshot" "zeroshot_1.5B"; }
run_7B_zs()   { run_one "7Bzeroshot"   "zeroshot_7B"; }

if [[ "$MODE" == "background" ]]; then
  echo "[run_v3] Running 4 models in background (logs under $OUT_BASE/*.log)"
  run_1_5B   > "$OUT_BASE/1.5B.log" 2>&1 &
  run_7B     > "$OUT_BASE/7B.log" 2>&1 &
  run_1_5B_zs > "$OUT_BASE/1.5Bzeroshot.log" 2>&1 &
  run_7B_zs   > "$OUT_BASE/7Bzeroshot.log" 2>&1 &
  wait
  echo "[run_v3] All 4 jobs finished."
elif [[ "$MODE" == "srun" ]]; then
  SRUN_OPTS="${SRUN_OPTS:--A lu2025-7-98 -p gpua40 --gres=gpu:1 -t 04:00:00}"
  echo "[run_v3] Submitting 4 separate srun jobs (each allocates 1 GPU)"
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5B --repair_mode finetuned_1.5B --device cuda:0" &
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7B --repair_mode finetuned_7B --device cuda:0" &
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5Bzeroshot --repair_mode zeroshot_1.5B --device cuda:0" &
  srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7Bzeroshot --repair_mode zeroshot_7B --device cuda:0" &
  wait
  echo "[run_v3] All 4 srun jobs finished."
elif [[ "$MODE" == "srun_bg" ]]; then
  SRUN_OPTS="${SRUN_OPTS:--A lu2025-7-98 -p gpua40 --gres=gpu:1 -t 04:00:00}"
  echo "[run_v3] Submitting 4 srun jobs in background (logs: $OUT_BASE/*_srun.log)"
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5B --repair_mode finetuned_1.5B --device cuda:0" > "$OUT_BASE/1.5B_srun.log" 2>&1 &
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7B --repair_mode finetuned_7B --device cuda:0" > "$OUT_BASE/7B_srun.log" 2>&1 &
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/1.5Bzeroshot --repair_mode zeroshot_1.5B --device cuda:0" > "$OUT_BASE/1.5Bzeroshot_srun.log" 2>&1 &
  nohup srun $SRUN_OPTS bash -c "cd $ROOT && source scripts/env_cosmos.sh 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PYTHONPATH=$ROOT $ROOT/.venv/bin/python -u scripts/run_batch_test_zeroshot.py --pdf_dir $PDF_DIR --output_root $OUT_BASE/7Bzeroshot --repair_mode zeroshot_7B --device cuda:0" > "$OUT_BASE/7Bzeroshot_srun.log" 2>&1 &
  echo "[run_v3] 4 srun jobs started. 查看: tail -f $OUT_BASE/1.5B_srun.log 等"
else
  run_1_5B
  run_7B
  run_1_5B_zs
  run_7B_zs
  echo "[run_v3] All 4 models done."
fi
