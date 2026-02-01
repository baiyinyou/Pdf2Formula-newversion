#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
LoRA fine-tuning script for LaTeX repair + noise detection.
Model: Qwen/Qwen2.5-Math-1.5B-Instruct or 7B
Backend: Unsloth FastLanguageModel + HF Trainer
Dataset format: {"input": "...", "output": "..."} in JSONL

Usage (from project root):
  python scripts/train_repair_lora.py --output_dir outputs/repair_training/repair_lora_1.5B_latest
  python scripts/train_repair_lora.py --model_name Qwen/Qwen2.5-Math-7B-Instruct --output_dir outputs/repair_training/repair_lora_7B_latest
"""

# ------------------------------------------------------
# MUST IMPORT UNSLOTH FIRST (required for patching)
# ------------------------------------------------------
import os

# Disable PyTorch Inductor (for clusters without nvcc permissions)
os.environ["TORCHINDUCTOR_DISABLED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from unsloth import FastLanguageModel
import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Optional

import torch
from datasets import Dataset
from packaging import version
import transformers
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ------------------------------------------------------
# Transformers version check
# ------------------------------------------------------
MIN_VERSION = "4.47.0"
if version.parse(transformers.__version__) < version.parse(MIN_VERSION):
    raise RuntimeError(
        f"transformers>={MIN_VERSION} required, found {transformers.__version__}"
    )

# ------------------------------------------------------
# Default paths (scripts/ -> project root = parent)
# ------------------------------------------------------
_MODULE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _MODULE_DIR.parent
_TRAIN_DIR = _PROJECT_ROOT / "data" / "train_dataset" / "train_unsloth_dataset"
DEFAULT_WITH_GT = str(_TRAIN_DIR / "train_dataset.jsonl")
DEFAULT_SHORT_NOISE = str(_TRAIN_DIR / "short_noise.jsonl")
DEFAULT_LONG_NOISE = str(_TRAIN_DIR / "long_noise.jsonl")
DEFAULT_OUTPUT_DIR = str(_PROJECT_ROOT / "outputs" / "repair_training" / "repair_lora_1.5B_latest")
FORMULAS_CLEAN = str(_PROJECT_ROOT / "data" / "Repair_train_dataset" / "train_final_dataset" / "formulas_clean.jsonl")
MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B-Instruct"
MAX_LENGTH = 512

# ------------------------------------------------------
# SYSTEM PROMPT（与 pipeline/repair_model.py RepairHead.SYSTEM_PROMPT 一致，参考 PDF2TexFormula-main 增强 noise 识别）
# ------------------------------------------------------
SYSTEM_PROMPT = """You are a LaTeX formula repair specialist. Your reply must be ONLY the repaired formula or the word "noise". No other text.

1. If the input is MEANINGFUL mathematics: output ONLY the repaired LaTeX (e.g. \\begin{equation*}...\\end{equation*} or \\[...\\]). One block only.
2. If the input is NOISE (labels, references, page numbers, broken garbage, non-math): output exactly: noise

Examples of noise (output exactly: noise):
- "(1)", "(2.3)", "[A.1]", "\\textbf{(1)}", "\\mathbf{(1)}", "1", "A.1"
- "\\ref{eq1}", "\\label{sec2}", "\\cite{author2023}"
- "+", "=", "*" (isolated symbols), section markers, page numbers

FORBIDDEN: Any sentences, explanations, "To solve the problem", "The given formula is", "Here is", "Therefore", "The repaired formula is", step-by-step, or any text before/after the formula. Your entire response must be only the LaTeX block or "noise".
"""

# ------------------------------------------------------
# Build ChatML prompt（严格按 Qwen 官方 chat_template 格式，使用 tokenizer.apply_chat_template）
# ------------------------------------------------------
def build_chatml_prompt(tokenizer, raw_text, target):
    """与 Qwen tokenizer_config 中 chat_template 一致：system\\n+content+im_end，user\\n+content+im_end，assistant\\n+content+im_end。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Input (OCR): " + raw_text},
        {"role": "assistant", "content": target},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

# ------------------------------------------------------
# Load JSONL（需要 tokenizer 以用 apply_chat_template 构建 Qwen 官方格式）
# ------------------------------------------------------
def load_records(jsonl_path: str, tokenizer, noise_weight=1.0, math_weight=1.0):
    records = []
    path = Path(jsonl_path)
    if not path.is_absolute():
        path = _PROJECT_ROOT / jsonl_path
    if not path.exists():
        return records
    with open(path, "r", encoding="utf8") as f:
        for line in f:
            obj = json.loads(line)
            raw = obj["input"]
            out = obj["output"]
            is_noise = isinstance(out, str) and out.strip().lower() == "noise"
            w = noise_weight if is_noise else math_weight
            prompt = build_chatml_prompt(tokenizer, raw, out)
            records.append({"text": prompt, "weight": float(w)})
    return records


def load_all_records(with_gt_path: str, short_noise_path: Optional[str], long_noise_path: Optional[str], tokenizer):
    rec = []
    rec += load_records(with_gt_path, tokenizer, noise_weight=1.0, math_weight=1.0)
    if short_noise_path:
        rec += load_records(short_noise_path, tokenizer, noise_weight=1.0)
    if long_noise_path:
        rec += load_records(long_noise_path, tokenizer, noise_weight=0.3)
    return rec


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tune RepairHead (LaTeX repair + noise)")
    parser.add_argument("--with_gt", type=str, default=None,
                        help=f"JSONL of (input, output) pairs. Default: train_dataset.jsonl or formulas_clean.jsonl.")
    parser.add_argument("--short_noise", type=str, default=DEFAULT_SHORT_NOISE, nargs="?",
                        help="Short noise JSONL (optional)")
    parser.add_argument("--long_noise", type=str, default=DEFAULT_LONG_NOISE, nargs="?",
                        help="Long noise JSONL (optional)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="LoRA output dir (default: outputs/repair_training/repair_lora_1.5B_latest)")
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH, help="Max sequence length")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME, help="Base model name")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="Number of training epochs (default 1 for quick retrain)")
    parser.add_argument("--shuffle_seed", type=int, default=42, help="Seed for shuffling dataset before split")
    parser.add_argument("--full", action="store_true", help="仅用 with_gt（已由 build_train_dataset --full 合并的 train_dataset.jsonl），不额外加载 short_noise/long_noise")
    args = parser.parse_args()
    args.with_gt = args.with_gt or DEFAULT_WITH_GT
    if not Path(args.with_gt).is_absolute():
        args.with_gt = str(_PROJECT_ROOT / args.with_gt)
    if not Path(args.with_gt).exists():
        for name in ("train_dataset.jsonl", "formulas_clean_filtered.jsonl", "formulas_clean.jsonl"):
            candidate = _TRAIN_DIR / name
            if not candidate.exists():
                candidate = _PROJECT_ROOT / "data" / "Repair_train_dataset" / "train_final_dataset" / name
            if candidate.exists():
                args.with_gt = str(candidate)
                break
    for name in ("short_noise", "long_noise"):
        p = getattr(args, name)
        if args.full:
            setattr(args, name, None)
        elif not p:
            setattr(args, name, None)
            continue
        else:
            path = Path(p) if Path(p).is_absolute() else _PROJECT_ROOT / p
            setattr(args, name, str(path) if path.exists() else None)
    if not Path(args.output_dir).is_absolute():
        args.output_dir = str(_PROJECT_ROOT / args.output_dir)
    return args


# ------------------------------------------------------
# Weighted Trainer (Unsloth-compatible)
# ------------------------------------------------------
class WeightedTrainer(Trainer):
    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
        **kwargs,
    ):
        labels = inputs["input_ids"].clone()
        w = inputs.get("weight", None)

        if w is not None:
            scalar_w = w.mean()
        else:
            scalar_w = torch.tensor(1.0, device=labels.device)

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            labels=labels,
        )

        loss = outputs.loss * scalar_w
        return (loss, outputs) if return_outputs else loss


def main():
    args = parse_args()
    print("Loading tokenizer (for Qwen official chat template)...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    print("Loading dataset...")
    print("  with_gt:", args.with_gt)
    records = load_all_records(args.with_gt, args.short_noise, args.long_noise, tokenizer)
    if not records:
        raise SystemExit("No records loaded. Check --with_gt path (e.g. train_dataset.jsonl or formulas_clean.jsonl).")
    print("  Loaded", len(records), "records.")
    print("  Building HuggingFace Dataset...")
    dataset = Dataset.from_list(records)
    print("  Filtering (len>10)...")
    dataset = dataset.filter(lambda x: len(x["text"]) > 10)
    print("  Splitting train/eval...")
    dataset = dataset.train_test_split(test_size=0.05, seed=args.shuffle_seed)
    train_ds, eval_ds = dataset["train"], dataset["test"]
    print("Train:", len(train_ds), "Eval:", len(eval_ds))

    print("Loading model via Unsloth (download + load to GPU, may take several minutes)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_length,
        dtype=None,
        load_in_4bit=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=lora_cfg.target_modules,
        bias=lora_cfg.bias,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    def tokenize_fn(batch):
        enc = tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        enc["weight"] = batch["weight"]
        return enc

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    eval_ds = eval_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=args.num_train_epochs,
        learning_rate=2e-4,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=200,
        eval_steps=200,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=2,
        report_to="none",
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    print("Starting training...")
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
    )
    trainer.train()

    print("Saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
