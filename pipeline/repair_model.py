# repair_model.py — LaTeX repair LoRA (RepairHead)

import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from pathlib import Path


# Utilities

def structural_failure_reason(expr: str) -> str | None:
    """None if valid, else short failure reason."""
    return _structural_failure_reason(expr)


def is_structurally_valid_latex(expr: str) -> bool:
    return _structural_failure_reason(expr) is None


def _structural_failure_reason(expr: str) -> str | None:
    """None if valid, else failure reason."""
    s = expr.strip()
    if not s:
        return "empty"

    bal = 0
    for ch in s:
        if ch == "{": bal += 1
        elif ch == "}": bal -= 1
        if bal < 0:
            return "brace_negative"
    if bal != 0:
        return "brace_imbalance"

    left_count = s.count(r"\left")
    right_count = s.count(r"\right")
    if left_count != right_count:
        return f"left_right_mismatch(\\left={left_count},\\right={right_count})"

    illegal = [
        (r"\\cal\\", "illegal_cal"),
        (r"\\tilde\{\\cal", "illegal_tilde_cal"),
        # Standalone letter/digit before \mathrm (e.g. " R\mathrm{...}"); allow \approx\mathrm, _{\mathrm{...}}
        (r"(?:^|[\s\{])[a-zA-Z0-9]\\mathrm", "illegal_letter_digit_before_mathrm"),
        (r"\\bf\s+\d", "illegal_bf_digit"),
    ]
    for p, name in illegal:
        if re.search(p, s):
            return name

    return None


def is_trivial_noise(expr: str) -> bool:
    s = expr.strip()
    if s.lower() == "noise": return True
    if re.match(r"^\(\s*[\w\.]+\s*\)$", s): return True
    if re.match(r"^[=+\-*/]$", s): return True
    return False


# RepairHead — local 1.5B / remote 7B

class RepairHead:
    def __init__(
        self,
        mode="local_1_5B",           # "local_1_5B" or "remote_7B"
        device=None,
        lora_dir="models/repair_lora_1.5B_2ep",
        debug=False
    ):
        """local_1_5B: models/qwen15b; remote_7B: HF streaming (no download)."""

        self.debug = debug

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"\n[RepairHead] Mode = {mode}")
        print(f"[RepairHead] Device = {device}")

        # Load tokenizer + model
        if mode == "local_1_5B":
            self._load_local_1_5B(lora_dir)
        elif mode == "remote_7B":
            self._load_remote_7B(lora_dir)
        else:
            raise ValueError("Unknown mode: choose 'local_1_5B' or 'remote_7B'")

        # Match training: formula only, no prose. 参考 PDF2TexFormula-main 增强 noise 识别
        self.SYSTEM_PROMPT = """You are a LaTeX formula repair specialist. Your reply must be ONLY the repaired formula or the word "noise". No other text.

1. If the input is MEANINGFUL mathematics: output ONLY the repaired LaTeX (e.g. \\begin{equation*}...\\end{equation*} or \\[...\\]). One block only.
2. If the input is NOISE (labels, references, page numbers, broken garbage, non-math): output exactly: noise

Examples of noise (output exactly: noise):
- "(1)", "(2.3)", "[A.1]", "\\textbf{(1)}", "\\mathbf{(1)}", "1", "A.1"
- "\\ref{eq1}", "\\label{sec2}", "\\cite{author2023}"
- "+", "=", "*" (isolated symbols), section markers, page numbers

FORBIDDEN: Any sentences, explanations, "To solve the problem", "The given formula is", "Here is", "Therefore", "The repaired formula is", step-by-step, or any text before/after the formula. Your entire response must be only the LaTeX block or "noise".""".strip()


    # 1) LOCAL 1.5B
    QWEN_MATH_1_5B_HF = "Qwen/Qwen2.5-Math-1.5B-Instruct"

    def _load_local_1_5B(self, lora_dir):
        local_path = Path("models/qwen15b")
        if local_path.exists():
            print("[RepairHead] Loading LOCAL 1.5B from models/qwen15b...")
            self.tokenizer = AutoTokenizer.from_pretrained(str(local_path))
            self.model = AutoModelForCausalLM.from_pretrained(
                str(local_path),
                torch_dtype=torch.float16,
                device_map={"": self.device},
            )
        else:
            print(f"[RepairHead] Local models/qwen15b not found, loading base from Hugging Face ({self.QWEN_MATH_1_5B_HF})...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.QWEN_MATH_1_5B_HF, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.QWEN_MATH_1_5B_HF,
                torch_dtype=torch.float16,
                device_map={"": self.device},
                trust_remote_code=True,
            )

        # Attach LoRA
        lora_path = Path(lora_dir)
        if not lora_path.is_absolute():
            _root = Path(__file__).resolve().parent.parent.parent
            lora_path = _root / lora_path
        if lora_path.exists():
            print(f"[RepairHead] Loading LoRA from {lora_dir}...")
            self.model = PeftModel.from_pretrained(self.model, str(lora_path))
        else:
            print(f"[RepairHead] LoRA dir not found ({lora_dir}), running base model only.")

        self.model.eval()
        print("✔ 1.5B repair model loaded!")


    # 2) REMOTE 7B (streaming, no download)
    def _load_remote_7B(self, lora_dir=None):
        print("[RepairHead] Loading REMOTE 7B (streaming, no download)...")

        base = "Qwen/Qwen2.5-Math-7B-Instruct"

        self.tokenizer = AutoTokenizer.from_pretrained(
            base, trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            base,
            torch_dtype=torch.float16,
            device_map="auto",  # spread across GPU memory
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        lora_path = Path(lora_dir) if lora_dir else None
        if lora_path and not lora_path.is_absolute():
            _root = Path(__file__).resolve().parent.parent.parent
            lora_path = _root / lora_path
        if lora_path and lora_path.exists():
            print(f"[RepairHead] Loading 7B LoRA from {lora_dir}...")
            self.model = PeftModel.from_pretrained(self.model, str(lora_path))
        self.model.eval()
        print("✔ Remote 7B loaded (streaming)" + (" + LoRA" if lora_path and lora_path.exists() else ""))


    def build_prompt(self, expr):
        """Build prompt via Qwen chat_template."""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": "Input (OCR): " + expr},
        ]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


    # ============================================================
    # Repair pipeline
    # ============================================================
    def repair(self, latex: str) -> str:
        if is_trivial_noise(latex):
            return "noise"
        return self._recursive_repair(latex)


    # Recursive repair
    def _recursive_repair(self, expr, max_iter=4):
        current = expr
        original = expr

        for i in range(max_iter):
            candidate = self._single_step(current)
            if candidate == "noise":
                return "noise"

            if is_structurally_valid_latex(candidate):
                return candidate

            current = candidate

        return current


    # Single-step repair
    def _single_step(self, latex):
        prompt = self.build_prompt(latex)

        toks = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **toks,
                max_new_tokens=200,
                temperature=0.0,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        decoded = self.tokenizer.decode(out[0], skip_special_tokens=False)
        raw = self._extract(decoded)
        # Postprocess: extract last LaTeX block from prose
        extracted = _extract_latex_block_from_response(raw)
        return extracted if extracted else raw


    # Extract assistant reply
    def _extract(self, txt):
        found = re.findall(
            r"<\|im_start\|>assistant\s*(.*?)(?:<\|im_end\|>|$)",
            txt,
            re.S,
        )
        if found:
            return found[-1].strip()
        return txt.strip()


# Postprocess: extract last LaTeX block from prose response

def _extract_latex_block_from_response(text: str) -> str:
    """Extract last LaTeX block from prose (e.g. 'To solve...', 'The formula is...')."""
    if not text or not text.strip():
        return ""
    s = text.strip()
    candidates = []
    for pattern in [
        r"\\\[\s*[\s\S]*?\s*\\\]",
        r"\$\$[\s\S]*?\$\$",
        r"\\begin\s*\{\s*equation\*?\s\}[\s\S]*?\\end\s*\{\s*equation\*?\s\}",
        r"\\begin\s*\{\s*align\*?\s\}[\s\S]*?\\end\s*\{\s*align\*?\s\}",
    ]:
        for m in re.finditer(pattern, s, re.DOTALL):
            block = m.group(0).strip()
            if 0 < len(block) <= 1200:
                candidates.append((m.end(), block))
    start = 0
    while True:
        idx = s.find(r"\boxed{", start)
        if idx < 0:
            break
        depth, i = 1, idx + len(r"\boxed{")
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    block = s[idx : i + 1].strip()
                    if 0 < len(block) <= 800:
                        candidates.append((i + 1, block))
                    break
            i += 1
        start = idx + 1
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[-1][1]
    first_backslash = s.find("\\")
    if first_backslash >= 0 and first_backslash < 200:
        return s[first_backslash:].strip()
    return ""


