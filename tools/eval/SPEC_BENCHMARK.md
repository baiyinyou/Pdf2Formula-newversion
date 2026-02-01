# Benchmark 规范实现说明

本实现严格按照「Benchmark 规范」文档执行，确保统计口径明确、可复现。

## 0. 统一数据契约（Data Contract）

### 三态定义（`tools/eval/spec.py`）

| 类型 | 判定 | 含义 |
|------|------|------|
| **NULL** | `None` 或 `""` | 模型没输出/丢失/不可用 |
| **NOISE** | 精确字符串 `"noise"` | 模型判定不可修/非公式 |
| **VALID-STRING** | 其他非空字符串 | 有效公式输出 |

**约束**：任何指标都不允许把 NULL 当成 noise，也不允许把 noise 当成 NULL。

### 函数

- `spec.is_null(s)` / `spec.is_noise(s)` / `spec.is_valid_string(s)`
- `spec.pred_state(s)` → `'null' | 'noise' | 'valid'`
- `spec.gt_valid(row)` → GT 有效（非 NULL 且 ≠ noise）

---

## 1. 预处理规范

| 函数 | 用途 | 说明 |
|------|------|------|
| `spec.sanitize_wrappers(s)` | 剥壳 | 剥掉 `\[ \]`, `$$`, `\begin{equation*}...` 等，不改内部 |
| `spec.normalize_for_similarity(s)` | 相似度 | sanitize_wrappers + 去排版命令 + 折叠空白 |

**约束**：
- **结构合法率（A1）**：必须 as-is，不 sanitize（否则掩盖带壳错误）
- **相似度 sanitized 口径**：pred + gt 都 sanitize
- **编译 sanitized 口径**：pred 先 sanitize 再包 equation*

---

## 2. Benchmark 组与口径

### A. No-GT 指标

#### A1) Structural Validity Rate

- **分母**：pred 为 VALID-STRING 的行（NULL/noise 不进分母）
- **预处理**：as-is（仅 strip）
- **判定**：括号平衡、`\left`/`\right` 匹配、非法模式
- **必须报告**：`coverage_non_null_non_noise = total / N_total`

#### A2) Common-subset Structural

- **子集**：所有 pred_keys 均为 VALID-STRING 的行
- **指标**：在 `rows_common` 上重算 A1
- **必须报告**：`N_common`

### B. Compile 指标

#### B1) Single-formula Compile

- **双口径**：as-is 与 sanitized
- **分母**：同 A1（NULL/noise 不进）
- **必须报告**：`coverage_non_null_non_noise`
- **缓存**：key = hash(mode + pred_string)

#### B2) Paper-level Compile

- **双口径**：as-is 与 sanitized
- **common_papers**：各模型都存在 tex 产物的 paper 集合
- **实现**：调用 `run_benchmark_paper_compile_v3.py`

### C. With-GT 指标

#### C1) Similarity Metrics

- **子集**：`gt_valid`（gt 非 NULL 且 ≠ noise）
- **关键**：pred 为 NULL/noise 时 **必须计入分母，similarity = 0**
- **双口径**：as-is 与 sanitized
- **必须报告**：`N_gt_valid`, `pred_null_count`, `pred_noise_count`

---

## 3. 产出文件

| 文件 | 内容 |
|------|------|
| `benchmark_manifest.json` | git hash、compared_keys、时间戳、pdflatex、dataset_version |
| `no_gt_report.json` / `.txt` | A1 + A2 + B1 |
| `paper_compile_report_as_is.json` / `.txt` | B2 as-is |
| `paper_compile_report_sanitized.json` / `.txt` | B2 sanitized |
| `with_gt_metrics.csv` | C1 各模型 as-is + sanitized |
| `with_gt_summary.txt` | C1 汇总 + NULL/noise 计数 |

---

## 4. 运行方式

```bash
# 完整运行（含 B1 编译，耗时长）
python tools/eval/run_benchmark_spec.py \
  --input outputs/outputs_v3/merged_v3.json \
  --out_dir outputs/outputs_v3

# 跳过 B1（快速）
python tools/eval/run_benchmark_spec.py --skip_b1

# 含 B2 整篇编译（需 outputs_v3 目录结构）
python tools/eval/run_benchmark_spec.py --base outputs/outputs_v3
```

---

## 5. 实现约束（已满足）

1. 所有统计带 n：`N_total`, `N_gt_valid`, `N_common`, `N_papers_common`
2. 每个指标声明 filtering 规则（见 spec.py 各 Spec 类）
3. sanitize 仅用于：C1 sanitized 口径、B1 sanitized 口径
4. pdflatex 不存在时 hard fail（不静默给 0.0）
5. 编译缓存基于 hash(mode + pred_string)
