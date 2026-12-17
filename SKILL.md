---
name: experiment-repro-audit
description: "审查机器学习/时序预测实验（如锂电池剩余寿命预测 RUL）的复现严谨性与数据泄漏风险：静态扫描实验代码中的先归一化再划分、用测试集挑 epoch/模型、滑动窗口跨 train/test 边界、未设随机种子或只跑单 seed、目标泄漏特征、train/test 重复行；指导填写实验预注册卡并核对预注册一致性；汇总多随机种子结果（mean±std、相对基线逐 seed 配对差值、缺失 seed）；梳理论文复现踩坑与修改建议。当用户要求检查实验数据泄漏、写/填实验预注册、整理多随机种子对比结果、复现论文结果、审查实验设计与结果表是否规范时使用。不触发于普通代码审查或代码质量检查、纯统计咨询（公式推导、检验方法选择）、单纯跑实验或调参、论文语言润色与文献综述。"
---

# 实验复现与严谨性审查（experiment-repro-audit）

面向机器学习 / 时序预测研究（典型场景：电池剩余寿命预测、传感器时序回归）的实验严谨性审查 Skill。它做四件事：**预注册卡 → 静态泄漏扫描 → 多种子结果汇总 → 问题清单与修改建议**。

> 所有脚本仅用 Python 3 标准库，输出 Markdown + JSON，失败返回非 0 退出码。
> 脚本路径一律相对本 Skill 目录解析（下文记作 `<skill_dir>`，即本 `SKILL.md` 所在目录），不依赖当前工作目录。
> **扫描是启发式初筛，不是判决。** 每条命中都要回到代码/数据人工确认；未命中也不代表没有泄漏。

## 何时用 / 何时不用

| 场景 | 是否使用 |
|---|---|
| “帮我看看这个实验代码有没有数据泄漏 / 测试集有没有参与选模型” | 使用 |
| “帮我写实验预注册卡 / 我的预注册和最后报的指标对不上” | 使用 |
| “把 5 个 seed 的结果整理成 mean±std，和 baseline 比一比” | 使用 |
| “复现某论文结果对不上，帮我查常见坑 / 审查复现是否可信” | 使用 |
| 普通代码审查、风格检查、重构建议 | 不使用 |
| 纯统计咨询（检验方法选择、公式推导） | 不使用 |
| 只是跑实验、调超参、写论文文字润色 | 不使用 |

## 工作流（按顺序执行，可跳步但不可颠倒）

### 0. 澄清目标

先用一两句话确认（用户已说清就直接继续，不要反问）：

- 审查对象：实验代码目录 / 论文复现仓库 / 结果 CSV / 已有实验方案；
- 任务范围：只做静态扫描、要预注册卡、要汇总结果、还是要全套；
- 已有材料：预注册文件、结果 CSV（`model, seed, metric, value`）、训练/测试划分 CSV。

### 1.（可选）填写实验预注册卡

用户要“预注册 / 先定好规则再跑实验 / 防止事后改指标”时：

1. 读 `<skill_dir>/assets/prereg-template.md`，按模板逐项填写（研究问题、数据与版本、划分方式、指标定义、baseline、随机种子列表、停止/判定条件、禁止事项）。
2. 把机器可读部分存成 `prereg.json`（模板末尾与 `<skill_dir>/assets/prereg-example.json` 有示例格式：`baseline`、`seeds`、`metrics`）。
3. 提醒用户：预注册应在看测试集结果**之前**定稿；实验后新增指标必须在报告中标注为“探索性/事后指标”。

### 2. 静态泄漏扫描

```bash
python "<skill_dir>/scripts/leakage_scan.py" \
  --target <实验代码目录或.py> [--target ...] \
  [--train-csv train.csv --test-csv test.csv] \
  --out-dir <报告输出目录> \
  --fail-on high
```

- `--target` 可重复；目录会递归扫描 `.py`（跳过 `.git`、`__pycache__`、`venv`、`node_modules` 等）。
- `--train-csv` 与 `--test-csv` 必须成对提供：检测跨集合重复行并升级为 high。
- `--out-dir` 写出 `leakage_scan.md` 与 `leakage_scan.json`；`--format json` 可让标准输出改为 JSON。
- `--fail-on high|medium|low`：存在不低于该级别的发现时退出码为 1；默认 `none` 恒为 0。
- 目标不存在、CSV 缺失等入参错误返回退出码 2。

扫描规则（详见脚本内 `RULE_TITLES`）：

| 规则 | 默认级别 | 检查内容 |
|---|---|---|
| `pre_split_scaling` | high / medium | `fit` / `fit_transform` 在 `train_test_split` 之前，或划分后仍对非 `train` 命名变量 fit |
| `test_set_selection` | high | `test_*` 指标出现在 `if` 比较、`best_*` 赋值、`argmin/argmax`、`EarlyStopping(monitor=...test...)`、`validation_data/eval_set` 指向 test |
| `window_boundary` | high / medium / low | 滑动窗口在划分**之前**构造（边界重叠）；划分后无 `gap/purge` 标识时给出 low“待确认” |
| `missing_seed` / `single_seed` | medium / low | 有训练代码却无任何随机种子设置；只有单个种子或单元素 `seeds=[...]` |
| `target_leakage_feature` | high | 特征列表包含标签列、标签派生特征（如 `rul_next`）、`target/label` 语义列；`shift(-k)` 引入未来值 |
| `csv_cross_split_duplicates` | high | `--train-csv/--test-csv` 间存在完全相同的行 |
| `syntax_error` | low | 文件解析失败（不崩溃，继续用正则扫描其余文件，并列入 `parse_errors`） |

扫描完成后，**逐条读 `leakage_scan.md`**，对照源码确认，不要直接转述为定论。

### 3. 多种子结果汇总与预注册核对

```bash
python "<skill_dir>/scripts/summarize_results.py" \
  --csv results.csv \
  [--prereg prereg.json] \
  [--baseline <模型名>] \
  --out-dir <报告输出目录> \
  [--strict]
```

- 输入 CSV 必需列：`model, seed, metric, value`（多余列忽略；缺列/数值非法返回退出码 2）。
- 输出 `results_summary.md` 与 `results_summary.json`：
  - 每个模型 × 指标的 `mean ± std`（样本标准差 ddof=1，单 seed 时 std 记 0）与最小/最大；
  - 相对基线（`--baseline` 优先于 `prereg.json` 的 `baseline`）的**逐 seed 配对差值**（模型 − 基线）及均值 ± std，列出未配对 seed；
  - 相对预注册 `seeds` 的缺失 seed 计数与未预注册 seed；
  - 预注册 `metrics` 一致性：未预注册指标（事后指标）、预注册但缺失指标、单 seed 分组；
  - `--strict`：核对 FAIL（存在事后指标 / 缺失预注册指标 / 缺失 seed / 基线缺失）时退出码 1。
- 指标名比对不区分大小写；`metrics` 支持字符串数组或 `{ "name": "RMSE", "direction": "lower" }` 对象数组。

### 4. 汇总问题清单与修改建议

把扫描与汇总结果整理成用户可执行的中文清单，按此顺序：

1. **阻断级（high）**：会造成测试集泄漏或分数虚高的写法 → 指出 `文件:行号`、为什么错、改成什么（例如“先划分再 fit 预处理器”“早停只看验证集”“先按时间划分并留 gap 再造窗口”“按设备/循环分组去重”）。
2. **需补做（medium）**：缺失种子、单 seed、待确认的窗口边界 → 给出具体改法和最少 seed 数（建议 3–5 个）。
3. **预注册 / 报告一致性**：事后指标、缺失 seed、缺少 baseline 对照、只报最好一次结果。
4. **不能从代码判断的部分**：明确写“待人工确认/材料不足”，并列出需要用户补充的材料（原始数据、数据划分清单、预注册定稿时间、训练日志、权重来源与哈希等）。
5. 需要共性坑的展开说明时，引用 `<skill_dir>/references/casebook.md` 的对应条目（测试集挑 epoch、官方权重与仓库权重不一致、对照组缺失、预注册与事后指标不一致、种子方差被忽略等）。

## 表达纪律

- 不夸大结论：写“静态扫描命中，需人工确认”，不写“你的实验一定泄漏了”；没扫到就写“未命中本 Skill 的规则”，不写“没有问题”。
- 区分“代码事实（文件:行号 + 证据行）”与“推断（需要数据/日志才能定论）”。
- 不替用户编造实验结果、不修改用户的数据与代码，除非用户明确要求修改；修改前先备份。
- 用户材料涉及未公开论文/数据时，只在该用户环境内处理，不写入公开示例或提交信息。

## 参考文件

| 文件 | 用途 |
|---|---|
| `assets/prereg-template.md` | 实验预注册卡模板 + 合成任务中文填写示例 + `prereg.json` 格式 |
| `assets/prereg-example.json` | 可直接给 `summarize_results.py --prereg` 用的示例 JSON |
| `references/casebook.md` | 常见实验踩坑的匿名化原则（现象 / 为何失真 / 如何识别 / 修正做法） |
| `scripts/leakage_scan.py` | 静态泄漏扫描 |
| `scripts/summarize_results.py` | 多种子结果汇总与预注册核对 |
| `tests/` | 合成 fixture 与自动化测试（`python -m unittest discover -s tests -v`） |
