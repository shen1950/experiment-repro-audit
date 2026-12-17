# experiment-repro-audit（实验复现与严谨性审查）

一个可安装到「玻尔·科学空间（Bohrium / SciX）」以及其它支持 `SKILL.md` 的 Agent 的本地 Skill。面向机器学习 / 时序预测实验（典型场景：电池剩余寿命预测 RUL），把实验设计里最容易悄悄抬高分数的问题做成**可执行检查**：

- 实验**预注册卡**模板（含合成任务中文填写示例）；
- **静态泄漏扫描**：先归一化再划分、测试集挑 epoch/模型、滑动窗口跨 train/test 边界、未设种子/单 seed、目标泄漏特征、train/test 重复行；
- **多种子结果汇总**：mean ± std、相对 baseline 的逐 seed 配对差值、缺失 seed 计数、预注册指标一致性核对；
- 匿名化的**踩坑手册**（casebook）。

仅依赖 Python 3 标准库（脚本在 Python 3.10+ 测试，3.14 实测），不联网、不采集数据。

> 定位：**启发式初筛 + 人工复核**。扫描未命中不代表没有泄漏，命中也不等于“一定错了”，每条都需要对照代码与数据确认。

## 目录结构

```
experiment-repro-audit/
├── SKILL.md                      Skill 入口与工作流（YAML frontmatter 只有 name / description）
├── README.md
├── LICENSE                       MIT
├── assets/
│   ├── prereg-template.md        实验预注册卡模板 + 合成任务填写示例
│   └── prereg-example.json       可直接给 summarize_results.py --prereg 用的示例
├── references/
│   └── casebook.md               常见实验踩坑的匿名化原则
├── scripts/
│   ├── leakage_scan.py           静态泄漏扫描（Markdown + JSON）
│   └── summarize_results.py      多种子结果汇总与预注册核对（Markdown + JSON）
└── tests/
    ├── test_skill.py             unittest 自动化测试
    └── fixtures/                 合成 fixture：leaky_project / clean_project / 结果表
```

## 安装

安装 = 把整个目录复制到目标 Agent 的 skills 扫描根目录即可（没有单独的注册 API）。

### 安装到玻尔（SciX）本机客户端

```bash
# Windows (Git Bash)
cp -r experiment-repro-audit ~/.bohrium/skills/
# 或 Linux / macOS
cp -r experiment-repro-audit ~/.bohrium/skills/
```

安装后核对：

```bash
diff -r experiment-repro-audit ~/.bohrium/skills/experiment-repro-audit
```

玻尔在**下一轮新对话**才会发现新安装的 Skill；本仓库同时保留可见的工作副本，后续修改后重新复制即可。

### 安装到其它 Agent

```bash
cp -r experiment-repro-audit ~/.agents/skills/
cp -r experiment-repro-audit ~/.claude/skills/
cp -r experiment-repro-audit ~/.codex/skills/
```

## 用法

脚本路径按 Skill 目录解析，下面用 `<skill_dir>` 指代本目录（例如 `~/.bohrium/skills/experiment-repro-audit`）。

### 1. 实验预注册

```bash
cp "<skill_dir>/assets/prereg-template.md" PREREG.md
# 在查看测试集结果之前填写；把末尾 JSON 保存为 prereg.json
```

`prereg.json` 最小格式：

```json
{
  "baseline": "linear_extrapolation",
  "seeds": [0, 1, 2, 3, 4],
  "metrics": ["RMSE", "MAE"]
}
```

`metrics` 也支持对象数组：`[{"name": "RMSE", "direction": "lower", "primary": true}]`。指标名比对不区分大小写。

### 2. 静态泄漏扫描

```bash
python "<skill_dir>/scripts/leakage_scan.py" \
  --target ./my_experiment \
  --train-csv data/train.csv --test-csv data/test.csv \
  --out-dir audit_out \
  --fail-on high
```

| 参数 | 说明 |
|---|---|
| `--target PATH` | 项目目录或 `.py` 文件，可重复指定 |
| `--train-csv` / `--test-csv` | 成对提供，检测跨集合完全重复的行（升级为 high） |
| `--exclude GLOB` | 排除匹配相对路径的 `.py`，可重复 |
| `--out-dir DIR` | 写出 `leakage_scan.md` 与 `leakage_scan.json` |
| `--format md\|json` | 标准输出格式，默认 `md` |
| `--fail-on none\|low\|medium\|high` | 存在不低于该级别的发现时退出码 1；默认 `none` |

退出码：`0` 正常（是否带 `--fail-on` 决定是否因发现而变 1）；`1` 触发 `--fail-on` 阈值；`2` 入参错误（目标或 CSV 不存在、CSV 参数未成对）。

扫描规则一览：

| 规则 | 默认级别 | 检查内容 |
|---|---|---|
| `pre_split_scaling` | high / medium | `fit_transform` / 预处理器 `.fit` 出现在 `train_test_split` 之前，或划分后对非 `train` 命名变量 fit，或无显式划分时的可疑 fit |
| `test_set_selection` | high | `test_*` 指标用于 `if` 比较、`best_*` 赋值、`argmin/argmax`、`EarlyStopping(monitor=...test...)`、`validation_data/eval_set` 指向 test |
| `window_boundary` | high / medium / low | 滑动窗口在划分之前构造（边界重叠）；有 gap 标识降为 medium；先划分后造窗但无 gap 时给 low「待确认」 |
| `missing_seed` | medium | 有训练代码（`.fit(`、`optimizer`、`for epoch` 等）却无任何随机种子设置 |
| `single_seed` | low | 只有一个种子设置或单元素 `seeds=[...]` |
| `target_leakage_feature` | high | 特征列表含标签列本身、标签派生列（如 `rul_next`）、`target/label` 语义列；`shift(-k)` 引入未来值 |
| `csv_cross_split_duplicates` | high | `--train-csv` 与 `--test-csv` 存在完全相同的行（按共有列对齐比较，忽略首尾空白） |
| `syntax_error` | low | 文件语法错误：不崩溃，记入 `parse_errors`，其余文件照常扫描 |

语法错误文件与无法读取的文件都会在报告里单列，不会中断扫描。

### 3. 多种子结果汇总

输入 CSV 必需列 `model, seed, metric, value`（多余列忽略）：

```csv
model,seed,metric,value
Persistence,0,RMSE,10.0
LSTM,0,RMSE,8.0
...
```

```bash
python "<skill_dir>/scripts/summarize_results.py" \
  --csv results.csv --prereg prereg.json \
  --out-dir audit_out --strict
```

| 参数 | 说明 |
|---|---|
| `--csv FILE` | 结果 CSV（必需） |
| `--prereg FILE` | 预注册 JSON（可选，提供后做一致性核对） |
| `--baseline MODEL` | 基线模型名，优先于预注册里的 `baseline` |
| `--out-dir DIR` | 写出 `results_summary.md` 与 `results_summary.json` |
| `--format md\|json` | 标准输出格式 |
| `--strict` | 预注册核对 FAIL 时退出码 1 |

计算口径：

- `mean ± std`：std 为样本标准差（ddof=1），单 seed 时 std 记 0；
- 配对差值：`模型值 − 基线值`（同一 seed、同一指标），列出逐 seed 差值、均值 ± std 与未配对 seed；
- 缺失 seed：相对预注册 `seeds` 列表的缺失与多余记录，按（模型 × 指标）统计；
- 预注册核对：未预注册指标（事后指标）、预注册但缺失指标、基线缺失、单 seed 分组。

退出码：`0` 正常；`1` `--strict` 下核对 FAIL；`2` 输入错误（文件不存在、缺列、数值非法）。

## 输出示例

`leakage_scan.py` 对一个含泄漏的合成项目（`tests/fixtures/leaky_project`）的实测输出节选：

```markdown
# 实验复现与严谨性审查：数据泄漏静态扫描

- 扫描目标：tests\fixtures\leaky_project
- 扫描文件数：3
- 发现：high 6 / medium 1 / low 2
- 说明：本报告是**静态启发式初筛**，每条结论都需要人工对照代码确认；未命中不等于不存在泄漏。

## 问题清单

| # | 级别 | 规则 | 位置 | 问题 |
|---|---|---|---|---|
| 1 | high | `csv_cross_split_duplicates` | `test.csv:3` | 训练集与测试集存在 2 行完全相同的重复样本（涉及 2 种行）（按全部列比较）：test 第 3 行 = train 第 4 行, test 第 5 行 = train 第 6 行。 |
| 2 | high | `target_leakage_feature` | `train_leaky.py:28` | 特征 'rul_next' 疑似标签列 'rul' 的派生/未来值特征，与目标高度相关，属于目标泄漏。 |
| 3 | high | `pre_split_scaling` | `train_leaky.py:34` | 预处理器的 .fit_transform() 出现在数据集划分（第 39 行）之前，... |
| 4 | high | `window_boundary` | `train_leaky.py:37` | 滑动窗口/序列样本（window=24, stride=1）在数据集划分（第 39 行）之前就已构造。... |
| 5 | high | `test_set_selection` | `train_leaky.py:49` | 疑似用测试集指标做 best/argmin/早停/选择判断，... |
| 6 | high | `test_set_selection` | `train_leaky.py:50` | 疑似用测试集指标做 best/argmin/早停/选择判断，... |
| 7 | medium | `missing_seed` | `baseline.py:1` | 文件中存在训练/建模代码，但未发现任何随机种子设置... |
| 8 | low | `syntax_error` | `broken_syntax.py:1` | 文件存在语法错误（SyntaxError: invalid syntax），已跳过 AST 分析... |
| 9 | low | `single_seed` | `train_leaky.py:25` | 只发现单个随机种子设置，未发现多 seed 列表... |
```

`summarize_results.py --csv tests/fixtures/results.csv --prereg tests/fixtures/prereg.json` 的实测输出节选：

```markdown
## 模型汇总（mean ± std）

| 模型 | 指标 | seed 数 | mean ± std | 最小 | 最大 |
|---|---|---|---|---|---|
| Persistence | RMSE | 5 | 12.0000 ± 1.5811 | 10.0000 | 14.0000 |
| Persistence | MAE | 5 | 6.0000 ± 0.7906 | 5.0000 | 7.0000 |
| LSTM | RMSE | 5 | 9.4000 ± 0.9618 | 8.0000 | 10.5000 |
| LSTM | MAE | 4 | 4.5000 ± 0.4082 | 4.0000 | 5.0000 |
| LSTM | MAPE | 5 | 2.1400 ± 0.1140 | 2.0000 | 2.3000 |

## 相对基线的逐 seed 配对差值（模型 − 基线）

| 模型 | 指标 | 配对 seed 数 | 平均差值 ± std | 逐 seed 差值 | 未配对 seed |
|---|---|---|---|---|---|
| LSTM | RMSE | 5 | -2.6000 ± 0.8216 | 0: -2.0000, 1: -2.0000, 2: -2.0000, 3: -3.5000, 4: -3.5000 | — |
| LSTM | MAE | 4 | -1.2500 ± 0.5000 | 0: -1.0000, 1: -1.0000, 2: -1.0000, 3: -2.0000 | 4 |

## 缺失 / 多余 seed

| 模型 | 指标 | 缺失 seed | 未预注册 seed |
|---|---|---|---|
| LSTM | MAE | 4 | — |

## 预注册一致性核对

- 结论：**FAIL**
- 未预注册指标（事后指标）：MAPE
- 缺失 seed 记录数：1
```

（基线没有 MAPE 记录，因此不生成 MAPE 的配对差值行；`--strict` 下该结果因 MAPE 未预注册且缺 1 个 seed 以退出码 1 结束。）

## 测试

```bash
python -m unittest discover -s tests -v
```

`tests/fixtures/` 含两套合成项目：

- `leaky_project/`：先归一化再划分、先造窗口再划分、测试集挑 epoch、单 seed、无 seed 基线、标签派生特征 `rul_next`、train/test 重复行、以及一个故意写坏语法的文件；
- `clean_project/`：先划分后切窗并带 gap、只在训练集 fit 预处理器、多 seed、特征不含标签、正规评估。

测试断言泄漏项目命中全部预期规则及其精确行号，干净项目零误报；并用合成结果表验证 mean±std 与配对差值的数值。测试不启动浏览器、不联网、不写系统目录。

## 局限与免责声明

- **静态启发式**：基于正则与轻量 AST，不理解程序语义。变量改名（如把训练集叫 `foo`）、封装在类/配置/Notebook、通过函数返回值传递 test 指标、用索引切片手动划分等写法可能漏检；`Notebook (.ipynb)` 不在扫描范围内（请先导出为 `.py` 或使用 jupytext）。
- **未命中 ≠ 无泄漏**：例如数据层面的近似重复、时间相邻窗口重叠、全局统计量泄漏、标签构造错误都需要人工检查数据与预注册卡。
- **命中 ≠ 一定错误**：某些场景（如在线流式重训、有意的 transductive 设置）需要不同约定，请对照研究目标人工判断。
- **结果汇总只做描述统计**：不替代显著性检验与置信区间分析；std 为样本标准差，seed 数很少时不要据此宣称“显著”。
- 本 Skill 不修改任何实验代码或数据，不替代导师/同行评审意见，也不构成对任何论文或产品的官方结论。

## 许可证

[MIT](LICENSE)
