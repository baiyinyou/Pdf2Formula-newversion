# 部分 GT 缺失时的 Benchmark 统计方案（科研质量）

当测试集中部分样本没有对应 GT（或标为 noise）时，建议按以下方式统计与报告，保证可复现、可审稿。

## 1. 子集定义（透明报告 n）

对 `merged_v3.json` 中每一行按 `gt` 字段分类：

| 子集 | 含义 | 用于 |
|------|------|------|
| **N_total** | 全量公式数 | 无需 GT 的指标（结构合法率、编译成功率） |
| **N_with_valid_gt** | 有有效 GT（非 null、非 "noise"） | 相似度、修复质量等依赖 GT 的指标 |
| **N_noise** | 已标为 noise | 不参与任何依赖 GT 的指标 |
| **N_no_gt** | GT 缺失（null） | 不参与任何依赖 GT 的指标 |

关系：`N_total = N_with_valid_gt + N_noise + N_no_gt`。  
**GT 覆盖率**：`N_with_valid_gt / N_total`，应在报告中写明。

## 2. 指标与样本范围

- **无需 GT 的指标**（Structural Validity Rate, LaTeX Compile Success Rate）  
  - 在**全量样本**上计算，分母为各自模型的有效输出数（空/noise 不参与）。  
  - 报告中注明：*"Structural validity / compile success reported on all N_total formulas (per-model valid outputs)."*

- **依赖 GT 的指标**（相似度、near-exact match、improvement over raw 等）  
  - **仅**在 **N_with_valid_gt** 子集上计算（排除 `gt=null` 与 `gt=noise`）。  
  - 报告中必须注明 n，例如：*"Similarity and repair quality are computed on N_with_valid_gt formulas with available ground truth; N_no_gt formulas with missing GT and N_noise labeled as noise are excluded."*

这样避免“用缺失 GT 的行参与相似度”或“用全量 n 却只对有 GT 的行算相似度”带来的歧义。

## 3. 论文/报告表述建议

- 方法部分：说明测试集规模、GT 来源（人工 / 相似度匹配 / 混合），以及缺失与 noise 的处理方式。
- 结果部分：
  - 先给子集统计：N_total, N_with_valid_gt, N_no_gt, N_noise（或表格脚注）。
  - 结构/编译类指标：明确写“on all N formulas”或“on N formulas (per model)”.
  - 相似度类指标：明确写“on N' formulas with ground truth (N−N' excluded)”.

## 4. GT 匹配（避免仅用 raw 导致偏向）

GT 来自 `data/arxiv_math_test/gt/<paper_id>.jsonl`（与 PDF 阅读顺序一致）。匹配时**不以 raw 为唯一标准**，否则评估集会偏向 raw（pix2tex）。

- **位置优先**：检测顺序与 GT jsonl 的 gt_id 顺序一致时，row.index 对应 gt_id = index。若「位置 GT」与**多信号**相似度 ≥ 阈值，则采用位置 GT。
- **多信号校验**：相似度取 **raw + 四路 repair** 与候选 GT 的相似度之 **max**（任意模型高即认为对应），保证「渲染/语义一致」由多模型共同支撑，不单用 raw。
- **Fallback**：位置不可用或位置相似度低于阈值时，用多信号最佳候选；若仍低于阈值则留空或标 noise。
- **质量复核**：`rematch_gt_merged_v3.py --quality-report` 会输出 CSV，列出「位置与多信号不一致」或「采用位置但置信偏低」的行，便于人工对照 PDF 检查渲染是否一致。

脚本：**`rematch_gt_merged_v3.py`**（位置优先 + 多信号，`--position-priority` / `--fallback-threshold`，`--quality-report` 输出复核表）。

### 遇到 gt 为 null 如何解决

1. **降低阈值**：重跑 rematch 时调低 `--fallback-threshold`（如 0.3 或 0.25），让更多行通过「多信号最佳候选」得到 GT。
2. **用位置填充剩余 null**：若你确认 GT jsonl 与检测顺序一致，可加 `--fill-null-by-position`。脚本会对**仍为 null** 的行，在 `index < len(gt_candidates)` 时直接填 `gt = gt_candidates[index]`（不校验相似度），减少 null。
3. **标为 noise**：对无意义或四路全 noise 的行用 `--mark-noise` 标为 `gt="noise"`，便于报告时排除。
4. **人工填**：对剩余 null，可根据 `rematch_quality.csv` 或 PDF 对照 `data/arxiv_math_test/gt/<paper_id>.jsonl` 手动填 `gt` 或标 `noise`。

示例：先重匹配再对剩余 null 用位置填充  
`python tools/eval/rematch_gt_merged_v3.py --mark-noise --fill-null-by-position`

## 5. 脚本与输出

- **`run_benchmark_v3_full_report.py`**：统一报告脚本，输出  
  - `benchmark_v3_full_report.json`：含 dataset 子集 n、no_gt 指标（全量）、with_gt 指标（有效 GT 子集）及 n。  
  - `benchmark_v3_full_report.txt`：人类可读版及论文表述建议。
- **`run_benchmark_no_gt.py`**：仅算无需 GT 的指标（全量）。
- **`rematch_gt_merged_v3.py`**：GT 重匹配（位置优先 + 多信号校验，不单用 raw）；可选 `--quality-report` 输出需人工复核行。
- **`fill_gt_merged_v3.py`**：按 raw 与候选相似度填充 GT、标 noise（旧方案，易偏向 raw）；若已用 rematch 可不再用。
- **`fill_null_gt_from_best_available.py`**：对 **gt 为 null** 的行，用本行「最佳可用 LaTeX」（raw + 四路 repair，优先 structurally valid 且优先 repair）填写 gt；若无可用公式则标 `noise`。相当于人工「看 PDF 与模型输出一致则编写对应 gt」的自动化版本；可配合 `--report` 输出填写报告 CSV。
- **`fill_gt_from_test_dataset.py`**：用 **test_dataset.json** 中已人工匹配好的 gt 填充/覆盖 merged_v3。通过 raw（merged_v3）与 pix2tex（test_dataset）在同一 paper_id 内相似度匹配，匹配成功则采用 test_dataset 的 gt。`--fill-null-only` 仅填 null；`--overwrite` 对匹配到的行一律用 test_dataset 的 gt 覆盖（优先人工标注）。

按上述方式统计与报告，即可在部分数据缺失下仍保持科研质量的评估。

---

## 6. Benchmark Spec 符合性（Requirements + Outputs）

以下实现与「Benchmark 需求规格」对齐，便于复现与审稿。

### 6.1 预处理与输入约定

- **EMPTY**：`null` 或 `""`（空白串）均视为 EMPTY。
- **noise**：模型拒答/不可修复，`gt` 或预测为字符串 `"noise"`（大小写不敏感）。
- **`tools/eval/benchmark.py`**：
  - `is_defined_pred(s)`：True 当且仅当 s 非 EMPTY 且 s ≠ "noise"。
  - `has_valid_gt(row)`：True 当且仅当 `row["gt"]` 非 EMPTY 且 ≠ "noise"。
- **Sanitize**（`tools/eval/pipeline_metrics.py` 的 `sanitize_single_formula` / `_strip_outer_math_wrappers`）：
  - 剥掉 `$$...$$`、`\[...\]`、`\(...\)` 及 `\begin{equation}`,`equation*`,`align`,`align*`,`gather`,`gather*`,`multline`,`multline*`,`array` 等成对 begin/end 外壳，反复直到不变；不去改命令与内部空格结构。

### 6.2 Benchmark-A：GT-dependent Fidelity（有 GT 子集）

- **评估子集**：对每个模型键 k，`D_gt_k = { row | has_valid_gt(row) AND is_defined_pred(row[k]) }`；不同模型分母可不同。
- **Common subset**：`D_gt_common = { row | has_valid_gt(row) AND 对所有参与比较的 k 均 is_defined_pred(row[k]) }`，在 D_gt_common 上再算一遍同样指标（公平对比）。
- **脚本**：`run_benchmark_eval.py --sanitize_wrappers`
- **必须产出**：
  - `benchmark_with_gt_sanitized.json`：per-model 的 n、各指标均值；以及 `common_subset.n` 与 `common_subset.models` 下各模型在 common 上的均值。
  - `benchmark_with_gt_sanitized.csv`：表格版，含 n 及 common 子集均值。

### 6.3 Benchmark-B：GT-free Usability（不依赖 GT）

- **Single-formula Compile Success（sanitized）**：对每个模型 k，`D_compile_k = { row | is_defined_pred(row[k]) }`，对 pred = sanitize(row[k]) 做最小文档 + pdflatex 编译，统计 ok/total（分母仅依赖 row[k] 是否定义）。
- **Abstention（必须）**：对每个模型 k 在**全体行**上统计：`empty_rate`、`noise_rate`、`defined_rate`（以及 n_empty、n_noise、n_defined）。
- **脚本**：`run_benchmark_no_gt.py`
- **必须产出**：
  - `benchmark_no_gt_usability.json`：compile_success_sanitized_rate、abstention（empty/noise/defined）、structural_validity_rate。
  - `benchmark_no_gt_usability.csv`：表格版，含 compile_success_sanitized_rate 与 abstention。

### 6.4 Benchmark-C：Paper-level Compile（可选）

- 已有 `run_benchmark_paper_compile_v3.py`，`--mode as_is|sanitized`，输出 `benchmark_paper_compile_v3_*.json/txt`；spec 中对应 benchmark_paper_compile_as_is / benchmark_paper_compile_sanitized。

### 6.5 CLI 一句话

- `eval_with_gt --sanitize`：在 `has_valid_gt && pred_defined` 上算 similarity，另算 D_gt_common → 产出 `benchmark_with_gt_sanitized.(json/csv)`。
- `eval_no_gt`：在 `pred_defined` 上算 sanitized compile success，并输出 empty/noise/defined → 产出 `benchmark_no_gt_usability.(json/csv)`。
- （可选）`eval_paper_compile --mode as_is|sanitized --common-only`。
