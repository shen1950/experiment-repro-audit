# experiment-repro-audit 状态

## 目标

开发可安装到玻尔·科学空间（Bohrium / SciX）的本地 Skill「experiment-repro-audit（实验复现与严谨性审查）」，同时作为公开 GitHub 作品仓库。

## 当前状态

**已完成（2026-12-18）**：工作副本、测试、安装到玻尔目录、GitHub 公开仓库推送均已落地。

| 项 | 位置 |
|---|---|
| 工作副本（唯一可编辑源） | 本目录 `experiment-repro-audit/` |
| 玻尔安装位置 | `~/.bohrium/skills/experiment-repro-audit/` |
| 公开仓库 | https://github.com/shen1950/experiment-repro-audit （public，MIT，默认分支 `main`） |
| 初始提交 | `91fc0bb` feat: add experiment-repro-audit skill for ML experiment rigor auditing（20 个文件） |
| 后续提交 | `50b8850` docs: add STATUS…；`fb1ecd1` chore: sync workspace hygiene baseline after final sweep |
| 远端 HEAD | `main` 指向 `fb1ecd1`（与本地一致）；已通过 GitHub API 核对仓库 public、默认分支 main、license MIT，及初始提交时 SKILL.md 远端内容读回 |

## 完成内容

- `SKILL.md`：YAML frontmatter 只有 `name`、`description`；description 写清触发场景（检查实验数据泄漏、做预注册、整理多随机种子对比结果、复现论文结果）与不触发边界（普通代码审查、纯统计咨询、单纯跑实验调参、论文润色）。工作流：澄清目标 →（可选）填预注册 → 静态扫描 → 结果汇总 → 问题清单与修改建议；声明扫描为启发式初筛、需人工确认。
- `scripts/leakage_scan.py`：Python 3 标准库，`--target` 可重复，`--out-dir` 写 `leakage_scan.md` + `leakage_scan.json`，`--fail-on high|medium|low` 控制退出码；规则覆盖：
  - `pre_split_scaling`：`fit_transform` / 预处理器 `.fit` 在 `train_test_split` 之前，或划分后对非 `train` 命名变量 fit；
  - `test_set_selection`：`test_*` 指标出现在 `if` 比较、`best_*` 赋值、`argmin/argmax`、`EarlyStopping(monitor=...)`、`validation_data/eval_set` 指向 test；
  - `window_boundary`：先造窗口后划分报 high/medium，先划分后造窗无 gap 报 low「待确认」；
  - `missing_seed`（medium）/ `single_seed`（low）；
  - `target_leakage_feature`：特征含标签列、标签派生（`rul_next`）、`target/label` 语义列、`shift(-k)`；
  - `csv_cross_split_duplicates`：`--train-csv/--test-csv` 跨集合重复行升级为 high；
  - 语法错误文件记入 `parse_errors` 并继续扫描其余文件，不崩溃。
- `scripts/summarize_results.py`：输入 `model, seed, metric, value` CSV，可选 `--prereg` JSON / `--baseline`；输出每模型 × 指标 mean±std（样本标准差 ddof=1）、相对基线逐 seed 配对差值、未配对 seed、缺失/未预注册 seed、预注册指标一致性核对（未预注册=事后指标、预注册缺失指标、单 seed 分组）；`--strict` 核对 FAIL 退出码 1；输入错误退出码 2。
- `assets/prereg-template.md`：预注册卡八段模板 + 合成任务中文填写示例 + `prereg.json` 示例；`assets/prereg-example.json` 可直接喂给 `summarize_results.py --prereg`。
- `references/casebook.md`：10 条匿名化踩坑原则（测试集挑 epoch、官方权重与仓库权重不一致、对照组缺失、预注册与事后指标不一致、种子方差被忽略、先归一化再划分、目标泄漏特征、跨集合重复样本、选择性报告、划分/口径混用）+ 快速自检问句；已 grep 复核无个人信息、无具体论文名称与数据。
- `tests/`：`test_skill.py`（unittest）+ 合成 fixture `leaky_project/`（含全部泄漏写法、重复行 CSV、故意语法错误文件）与 `clean_project/`（先划分后造窗带 gap、多 seed、只在训练集 fit、无泄漏特征）。
- `README.md`（中文：用途、安装、用法、实测输出示例、局限与免责声明）、`LICENSE`（MIT）、`.gitignore`、`.wsproject`（`keep_in_root: ["SKILL.md"]`）、`.wsbaseline.json`（wsweep 基线）。

## 验证记录

1. **自动化测试**：工作副本与已安装副本各跑一次 `py -3 -m unittest discover -s tests`，均 `Ran 13 tests ... OK`。
   - 泄漏 fixture 命中全部 8 类规则并核对到具体行：`pre_split_scaling` = `train_leaky.py:34`（`scaler.fit_transform(X_raw)`）、`test_set_selection` = 第 49/50 行、`window_boundary` = 第 37 行（`window=24, stride=1`）、`missing_seed` = `baseline.py:1`、`single_seed` = `train_leaky.py:25`、`target_leakage_feature` = 第 28 行（`rul_next`）、`csv_cross_split_duplicates`（2 行重复）、`syntax_error` = `broken_syntax.py:1`；`leakage_scan` 的 `--fail-on high` 退出码 1、默认 0、缺目标/CSV 不成对退出码 2。
   - 干净 fixture 零发现、`findings == []`、`--fail-on low` 退出码 0（阴性对照）。
   - 结果汇总：LSTM/RMSE mean=9.4000 std=0.9618、Persistence/RMSE mean=12.0000 std=1.5811、配对差均值 -2.6000 ± 0.8216、LSTM/MAE 只配对 4 个 seed（seed 4 缺失，差值 -1.2500 ± 0.5000）、未预注册指标 MAPE、`--strict` 退出码 1；全对齐样例 `--strict` 退出码 0；缺列/非数值/文件不存在退出码 2。
2. **真实 CLI 试跑**：在 `_scratch/2026-12-18/` 生成 leaky/clean/results 三组报告并人工核对；README 的输出示例已替换为实测数值（发现 high 6 / medium 1 / low 2）。
3. **安装与读回**：拷到 `~/.bohrium/skills/experiment-repro-audit/` 后用 `diff -r`（排除 `_scratch/.git/__pycache__`）核对为 `DIFF_CLEAN`，读回 SKILL.md 确认 frontmatter；在安装目录直接跑测试 13/13 通过。
4. **触发自检**（按 SKILL.md description 文案核对）：
   - 代表触发：“我的 RUL 预测代码里先做了 StandardScaler 再 train_test_split，帮我查有没有数据泄漏” → 命中「检查实验数据泄漏」+「RUL」。
   - 边界触发：“把 5 个 seed 的结果整理成 mean±std，和 baseline 逐 seed 比一比，顺便看指标在不在预注册里” → 命中「整理多随机种子对比结果」+「预注册」。
   - 非触发：“帮我 review 这个工具函数的代码风格” / “t 检验和 Wilcoxon 检验怎么选” → 属于「普通代码审查」「纯统计咨询」，description 明确不触发。
   - 说明：本机当前会话不是玻尔客户端内部会话，未验证玻尔在**新对话**中实际发现并调用已安装 Skill；按 skill-creator 口径状态为 **Installed**（已写入扫描根并读回），不是 **Ready**。
5. **工作区门禁**：`wsweep sweep --apply` 与 `check` 均退出码 0。

## 已知坑

- wsweep 默认把根目录的 `SKILL.md` 当作可收纳产物移进 `output/`（本项目的根目录就是 Skill 根，不能动）。已还原并在 `.wsproject` 里登记 `keep_in_root: ["SKILL.md"]`，后续跑 sweep 前别删 `.wsproject`。
- 脚本在 Windows GBK 控制台输出含 `±`/中文会 `UnicodeEncodeError`；`leakage_scan.py` 与 `summarize_results.py` 的 `main()` 开头已强制 `stdout/stderr` 为 UTF-8。
- 安装目录是副本不是联接；改工作副本后需重新 `cp -r` 到 `~/.bohrium/skills/experiment-repro-audit/` 并重新 `diff -r` 核对。
- 工作区里另有 `~/.bohrium/skills/bohrium-photon-guard/` 是别的会话装的，与本项目无关，未触碰。
- 扫描是启发式：Notebook(.ipynb)、类/配置封装、手动索引切片划分可能漏检；README 局限一节已写明。

## 下一步

- 在玻尔客户端新开一轮对话，实际触发一次 Skill（例如让它审一个含泄漏的实验脚本），确认被正确发现并调用后，状态可由 Installed 升为 Ready。
- 如需继续演进：支持 `.ipynb` 导出扫描、`--train-csv/--test-csv` 近似重复（按设备/时间窗）、结果表 paired t / BCa bootstrap（保持标准库）。
- 推送命令（换机器或改完重推时）：
  ```bash
  cd projects/01-agent-tooling/experiment-repro-audit
  git add -A && git commit -m "docs: ..." && git push origin main
  ```
