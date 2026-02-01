# Pdf2Formula - LaTeX Formula Recognition & Repair

PDF-to-LaTeX formula pipeline: YOLO detection → Pix2Tex OCR → LoRA repair heads. Reproduces paper results.

## Environment

```bash
pip install -r requirements.txt
# pdflatex required for compile benchmarks
```

## Reproduction Steps

### Step 1: Data

Test set: `data/arxiv_math_test/pdf/` (9 PDFs) and `data/arxiv_math_test/gt/` (ground-truth jsonl).

Training data (for repair model): build via `tools/data/create_data.py` or use prebuilt `data/train_dataset/`.

### Step 2: Train Repair Model

```bash
# Build full 6k train set
python tools/data/build_train_dataset.py --full

# Train 1.5B (local)
python scripts/train_repair_lora.py --full --output_dir models/repair_lora_1.5B_full6k --num_train_epochs 2

# Train 7B (local)
python scripts/train_repair_lora.py --full --output_dir models/repair_lora_7B_full6k --base_model unsloth/Qwen2.5-7B-Instruct --num_train_epochs 2
```

SLURM: `sbatch scripts/sbatch_train_1.5B_full6k.sh` and `sbatch scripts/sbatch_train_7B_full6k.sh`.

> LoRA adapters are not in repo. Train or download from releases.

### Step 3: Run Pipeline on Test Set

```bash
# Single PDF
python -m pipeline.pipeline --pdf data/arxiv_math_test/pdf/2512.05089v1.pdf --out_dir outputs/outputs_v3/1.5B/2512.05089v1

# All models on all PDFs
bash scripts/run_v3_four_models.sh      # 1.5B, 7B, zeroshot variants
bash scripts/run_v3_full6k_models.sh    # full6k variants
```

Or: `bash scripts/run_v3_pipeline.sh run_tests` to run tests then merge + benchmark.

### Step 4: Merge & Benchmark

```bash
# Merge model outputs
python tools/eval/merge_outputs_v3.py --base outputs/outputs_v3 --out outputs/outputs_v3/merged_v3.json

# Spec-compliant benchmark (A1/A2/C1; B1 compile optional)
python tools/eval/run_benchmark_spec.py --input outputs/outputs_v3/merged_v3.json --out_dir outputs/outputs_v3
```

With GT in `merged_v3.json`, C1 similarity metrics are reported. For B1 compile, omit `--skip_b1`.

### Step 5: Model Comparison (With-GT)

```bash
python tools/eval/run_benchmark_eval.py --input outputs/outputs_v3/merged_v3.json --models raw repair_1_5B repair_7B repair_1_5B_zeroshot repair_7B_zeroshot repair_1_5B_full6k repair_7B_full6k --sanitize_wrappers --out_dir outputs/outputs_v3
```

---

## Benchmark Spec

| Metric | Description |
|--------|-------------|
| A1 | Structural validity (as-is, no GT) |
| A2 | Common-subset structural validity |
| B1 | Single-formula compile (as-is + sanitized) |
| B2 | Paper-level compile |
| C1 | With-GT similarity (NULL/noise = 0, in denominator) |

See `tools/eval/SPEC_BENCHMARK.md`.

---

## Project Layout

```
├── pipeline/         # Detect, OCR, repair
├── scripts/          # run_v3_*, sbatch_train_*, train_repair_lora
├── tools/
│   ├── eval/         # merge_outputs_v3, run_benchmark_spec, run_benchmark_eval
│   └── data/         # create_data, build_train_dataset, gen_*, train_A_to_unsloth
├── data/arxiv_math_test/  # pdf, gt
└── result_sample/    # compute_metrics
```

---

## Citation

Cite Pix2Tex and this work if used.
