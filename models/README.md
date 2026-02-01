# models — 复用的推理模型

本目录存放**推理阶段**复用的模型权重与配置，供 pipeline、scripts 统一加载。

---

## 目录结构

```
models/
├── README.md
├── yolo.pt                          # 公式检测 YOLO 权重（优先使用；若无则从 Hugging Face 下载）
├── repair_lora_1.5B_2ep/            # 修复 LoRA：1.5B，2 epoch
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer*、special_tokens_map 等
├── repair_lora_1.5B_4ep/            # 修复 LoRA：1.5B，4 epoch
├── repair_lora_7B_2ep/              # 修复 LoRA：7B，2 epoch
└── Qwen_formula_lora/               # 可选：其他 LoRA 备份
```

---

## 模型说明

| 名称 | 用途 | 调用位置 |
|------|------|----------|
| **yolo.pt** | 公式区域检测（YOLO） | `src/pipeline/detect_ocr.py`：若存在则直接加载，否则从 HF 下载 |
| **repair_lora_1.5B_2ep** | LaTeX 修复（Qwen 1.5B + LoRA，2 epoch） | 默认 pipeline、Streamlit、run_single_pdf_compare（1.5B_2ep） |
| **repair_lora_1.5B_4ep** | LaTeX 修复（Qwen 1.5B + LoRA，4 epoch） | run_single_pdf_compare（1.5B_4ep）、run_batch_test_zeroshot（finetuned_1.5B_4ep） |
| **repair_lora_7B_2ep** | LaTeX 修复（Qwen 7B + LoRA，2 epoch） | run_single_pdf_compare（7B）、run_batch_test_zeroshot（finetuned_7B） |

---

## 来源与更新

- **yolo.pt**：本地放置即可；与 DocLayout-YOLO 兼容的权重均可。
- **repair_lora_***：由 `src/repair/train/train_lora.py` 训练得到，从 `src/repair/train/repair_lora_*_latest` 复制到本目录并重命名为上表名称。训练输出仍在 `src/repair/train/`，本目录仅作推理复用；更新权重时重新复制并覆盖对应子目录即可。

---

## 不采用 ckpts/ 的原因

将「复用的推理模型」统一放在 **models/** 即可，无需再建 **ckpts/**：  
- **models/** 语义清晰，业界常用；  
- 推理与训练共用同一批权重时，只需在 models/ 保留一份副本，训练产物仍可留在 `src/repair/train/`。

若希望严格区分「训练 checkpoint」与「发布用模型」，可再建 `ckpts/` 仅放训练中间 checkpoint，**models/** 仅放最终推理用 LoRA + yolo.pt；当前结构已满足「复用的模型统一在 models」的需求。
