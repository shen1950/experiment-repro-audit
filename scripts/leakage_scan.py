#!/usr/bin/env python3
"""静态启发式扫描机器学习 / 时序预测实验代码中的数据泄漏与严谨性风险。

用法:
    python leakage_scan.py --target <项目目录或 .py 文件> [--target ...]
                           [--train-csv FILE --test-csv FILE]
                           [--out-dir DIR] [--format md|json] [--fail-on high]

仅使用 Python 3 标准库。扫描结果是启发式初筛，每条都需要人工确认；
未命中不代表不存在泄漏。
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "experiment-repro-audit/leakage-scan/v1"
SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}
SEVERITY_LABEL = {"high": "高", "medium": "中", "low": "低"}
SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".tox", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints",
    "build", "dist", ".idea", ".vscode", ".hg", ".svn",
}

RULE_TITLES = {
    "pre_split_scaling": "归一化/标准化在划分之前或对全量数据执行",
    "test_set_selection": "用测试集指标选择 epoch / 模型 / 超参数",
    "window_boundary": "滑动窗口跨 train/test 边界或重叠",
    "missing_seed": "未设置随机种子",
    "single_seed": "只使用单个随机种子",
    "target_leakage_feature": "疑似目标泄漏特征",
    "csv_cross_split_duplicates": "训练集与测试集存在重复行",
    "syntax_error": "文件语法错误，AST 分析被跳过",
}

# ---------------------------------------------------------------- 通用读取


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def finding(rule: str, severity: str, file: str, line: int, reason: str,
            suggestion: str, confidence: str = "medium", evidence: str = "") -> dict:
    return {
        "rule": rule,
        "severity": severity,
        "file": file,
        "line": int(line),
        "reason": reason,
        "suggestion": suggestion,
        "confidence": confidence,
        "evidence": evidence.strip()[:240],
    }


class SourceFile:
    def __init__(self, path: Path, display: str):
        self.path = path
        self.display = display
        try:
            self.text = read_text(path)
        except OSError as exc:
            self.text = ""
            self.read_error = str(exc)
        else:
            self.read_error = None
        self.lines = self.text.splitlines()
        self.tree: ast.Module | None = None
        self.parse_error: dict | None = None
        if self.read_error is None:
            try:
                self.tree = ast.parse(self.text, filename=str(path))
            except SyntaxError as exc:
                self.parse_error = {
                    "file": display,
                    "line": int(exc.lineno or 0),
                    "message": f"{type(exc).__name__}: {exc.msg}",
                }
            except ValueError as exc:
                self.parse_error = {"file": display, "line": 0, "message": str(exc)}

    def line_text(self, lineno: int) -> str:
        if 1 <= lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()
        return ""

    def function_ranges(self) -> list[tuple[str, int, int]]:
        if self.tree is None:
            return []
        out = []
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end = getattr(node, "end_lineno", None) or node.lineno
                out.append((node.name, node.lineno, end))
        return out

    def enclosing_function(self, lineno: int, ranges: list[tuple[str, int, int]]) -> str | None:
        for name, start, end in ranges:
            if start <= lineno <= end:
                return name
        return None


# ---------------------------------------------------------------- 规则 1：先归一化再划分

SPLIT_CALL_RE = re.compile(
    r"\b(?:train_test_split|split_data|split_dataset|train_val_test_split|"
    r"temporal_split|time_split|train_test_val_split)\s*\("
    r"|\b(?:tscv|cv|kf|skf|gkf|splitter)\s*\.\s*split\s*\("
)
SCALER_CTOR_RE = re.compile(
    r"(\w+)\s*=\s*[\w.]*(?:StandardScaler|MinMaxScaler|RobustScaler|Normalizer|"
    r"PowerTransformer|QuantileTransformer|SimpleImputer|KNNImputer|PCA|"
    r"TSNE|SelectKBest|OneHotEncoder|LabelEncoder|MinMaxScaler|MaxAbsScaler)\s*\("
)
FIT_CALL_RE = re.compile(r"\.(fit_transform|fit)\s*\(")
PREPROC_HINT_RE = re.compile(
    r"(scaler|StandardScaler|MinMaxScaler|RobustScaler|Normalizer|PowerTransformer|"
    r"QuantileTransformer|Imputer|PCA|TSNE|SelectKBest|Encoder|preprocessor|"
    r"pipeline|Pipeline|SMOTE|smote|normalize|standardize)",
    re.I,
)
TRAIN_ARG_RE = re.compile(r"(train|Train|_tr\b|\btr_)")


def _call_arg_text(sf: SourceFile, lineno: int, col: int) -> tuple[str, int]:
    """从 lineno 行 col 位置起取括号内的参数文本（最多向下看 3 行）。"""
    text = "\n".join(sf.lines[lineno - 1: lineno + 3])
    depth = 0
    started = False
    buf = []
    for ch in text[col:]:
        if ch == "(":
            depth += 1
            started = True
            continue
        if started:
            if ch == ")":
                depth -= 1
                if depth == 0:
                    break
            buf.append(ch)
    return "".join(buf), depth


def check_pre_split_scaling(sf: SourceFile) -> list[dict]:
    out: list[dict] = []
    split_lines: list[int] = []
    scaler_vars: set[str] = set()
    fit_candidates: list[tuple[int, str, str]] = []

    for idx, line in enumerate(sf.lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for m in SPLIT_CALL_RE.finditer(line):
            split_lines.append(idx)
        for m in SCALER_CTOR_RE.finditer(line):
            scaler_vars.add(m.group(1))
        for m in FIT_CALL_RE.finditer(line):
            method = m.group(1)
            arg, _ = _call_arg_text(sf, idx, m.end() - 1)
            recv_m = re.search(r"(\w+)\s*$", line[:m.start()])
            recv = recv_m.group(1) if recv_m else ""
            is_scaler = bool(PREPROC_HINT_RE.search(line)) or recv in scaler_vars
            if method == "fit_transform" or (method == "fit" and is_scaler):
                fit_candidates.append((idx, method, arg))
            elif method == "fit" and not is_scaler:
                # 模型训练 .fit(X_train, y_train) 不是预处理，跳过
                continue

    first_split = min(split_lines) if split_lines else None
    train_like = any(
        re.search(r"\.fit\s*\(|for\s+epoch|optimizer|loss\.backward|DataLoader|train_test_split|"
                  r"train_model|evaluate\(", ln)
        for ln in sf.lines
    )

    seen_lines: set[int] = set()
    for lineno, method, arg in fit_candidates:
        if lineno in seen_lines:
            continue
        looks_train = bool(TRAIN_ARG_RE.search(arg))
        evidence = sf.line_text(lineno)
        if first_split is not None and lineno < first_split:
            out.append(finding(
                "pre_split_scaling", "high", sf.display, lineno,
                f"预处理器的 .{method}() 出现在数据集划分（第 {first_split} 行）之前，"
                "若先在全量数据上拟合均值/方差/主成分，再划分训练与测试集，测试集统计量已泄漏进训练过程。",
                "先按时间或分组划分训练/验证/测试集，只在训练集上 fit 预处理器，"
                "再对验证/测试集调用 transform()。",
                confidence="high", evidence=evidence,
            ))
        elif first_split is not None and lineno > first_split and not looks_train:
            out.append(finding(
                "pre_split_scaling", "high", sf.display, lineno,
                f"划分之后仍对疑似全量数据（参数中未见 train 字样）执行 .{method}()，"
                "若该变量是合并后的全部样本，等同于在全量数据上拟合预处理器。",
                "改为只在训练集上 fit（例如 scaler.fit_transform(X_train)），"
                "测试集只能 scaler.transform(X_test)。",
                confidence="medium", evidence=evidence,
            ))
        elif first_split is None and not looks_train and train_like:
            out.append(finding(
                "pre_split_scaling", "medium", sf.display, lineno,
                f"未发现显式划分调用，且 .{method}() 的参数中未见 train 字样，"
                "无法确认预处理是否只在训练集上拟合。",
                "显式划分数据后再在训练集上 fit；若此处对象已是训练集，请把变量命名为 X_train 之类便于复核。",
                confidence="low", evidence=evidence,
            ))
        seen_lines.add(lineno)
    return out


# ---------------------------------------------------------------- 规则 2：测试集选 epoch / 模型

TEST_METRIC_WORD = r"(?:loss|losses|rmse|rmses|mae|maes|mse|mses|acc|accuracy|f1|auc|r2|score|scores|metric|metrics|err|error|mape)"
TEST_METRIC_RE = re.compile(rf"\btest(?:_|\s*)?{TEST_METRIC_WORD}\b", re.I)
SELECT_CMP_RE = re.compile(
    rf"\btest(?:_|\s*)?{TEST_METRIC_WORD}\w*\s*(?:<|>|<=|>=)\s*(?:best|opt)\w*", re.I
)
SELECT_ASSIGN_RE = re.compile(
    r"\b(?:best|optimal|opt)_?\w*\s*=\s*[^\n]*\btest(?:_|\b)", re.I
)
SELECT_REVERSED_RE = re.compile(
    rf"\b(?:best|opt)\w*\s*(?:<|>|<=|>=)\s*[^\n]*\btest(?:_|\s*)?{TEST_METRIC_WORD}", re.I
)
SELECT_IF_RE = re.compile(
    rf"\bif\b[^\n]*\btest(?:_|\s*)?{TEST_METRIC_WORD}\w*\s*(?:<|>|<=|>=)", re.I
)
SELECT_ARG_RE = re.compile(r"\b(?:argmin|argmax|min|max|sorted|topk|nlargest|nsmallest)\s*\([^)]*\btest(?:_|\b)", re.I)
SELECT_EARLY_RE = re.compile(r"EarlyStopping\s*\([^)]*['\"]test|monitor\s*=\s*['\"][^'\"]*test", re.I)
SELECT_VALDATA_RE = re.compile(r"(?:validation_data|eval_set)\s*=\s*[^\n]*\btest\b", re.I)
LOG_LINE_RE = re.compile(r"^\s*(?:print|logger\.\w+|logging\.\w+|log\.\w+|console\.\w+|warnings\.warn)\s*\(")


def check_test_set_selection(sf: SourceFile) -> list[dict]:
    out: list[dict] = []
    for idx, line in enumerate(sf.lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or LOG_LINE_RE.match(line):
            continue
        hit = False
        if SELECT_VALDATA_RE.search(line):
            hit = True
            reason = ("把测试集直接当作验证集/早停监控集（validation_data / eval_set 指向 test），"
                      "epoch 选择与超参决定都看到了测试数据。")
            suggestion = "从训练集中再切出验证集（按时间在训练段末尾），早停与选模只看验证集，测试集只在最后评估一次。"
        elif (SELECT_CMP_RE.search(line) or SELECT_ASSIGN_RE.search(line)
              or SELECT_REVERSED_RE.search(line) or SELECT_IF_RE.search(line)
              or SELECT_ARG_RE.search(line) or SELECT_EARLY_RE.search(line)):
            hit = True
            reason = "疑似用测试集指标做 best/argmin/早停/选择判断，测试集参与了模型选择，报告的分数会偏乐观。"
            suggestion = "选 epoch、选模型、调超参一律使用验证集；测试集只用于最终一次报告，并保留所有种子的结果。"
        if hit:
            out.append(finding(
                "test_set_selection", "high", sf.display, idx, reason, suggestion,
                confidence="medium", evidence=stripped,
            ))
    return out


# ---------------------------------------------------------------- 规则 3：滑动窗口边界

WINDOW_CONST_RE = re.compile(
    r"\b(window|window_size|win_size|win_len|seq_len|sequence_length|lookback|"
    r"look_back|input_len|time_steps)\s*=\s*(\d+)",
    re.I,
)
STRIDE_CONST_RE = re.compile(r"\b(stride|step|step_size|slide)\s*=\s*(\d+)", re.I)
WINDOW_CALL_RE = re.compile(
    r"(?<!def )\b(?:create_sequences|make_windows|build_windows|build_sequences|"
    r"sliding_window|gen_sequences|create_dataset|windowize)\s*\("
)
WINDOW_LOOP_RE = re.compile(
    r"\bfor\s+\w+\s+in\s+range\s*\([^\n]*-\s*(?:window|window_size|win_size|seq_len|"
    r"sequence_length|lookback|win_len|time_steps)\b"
)
GAP_RE = re.compile(r"\b(gap|purge|embargo|skip|buffer|margin)\b", re.I)


def _window_build_lines(sf: SourceFile) -> list[int]:
    """返回真正在「对全序列造窗口」的行号：直接调用 + 被调用函数体内的循环。"""
    active: set[int] = set()
    fn_ranges = sf.function_ranges()
    for idx, line in enumerate(sf.lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("def "):
            continue
        if WINDOW_CALL_RE.search(line):
            active.add(idx)
        elif WINDOW_LOOP_RE.search(line):
            owner = sf.enclosing_function(idx, fn_ranges)
            if owner is None:
                active.add(idx)
            else:
                call_re = re.compile(rf"(?<!def )\b{re.escape(owner)}\s*\(")
                for jdx, other in enumerate(sf.lines, start=1):
                    if jdx == idx:
                        continue
                    if fn_ranges and sf.enclosing_function(jdx, fn_ranges) == owner:
                        continue
                    if call_re.search(other) and not other.strip().startswith("def "):
                        active.add(jdx)
                        break
    return sorted(active)


def check_window_boundary(sf: SourceFile) -> list[dict]:
    out: list[dict] = []
    split_lines = [
        idx for idx, line in enumerate(sf.lines, start=1)
        if SPLIT_CALL_RE.search(line) and not line.strip().startswith("#")
    ]
    build_lines = _window_build_lines(sf)
    if not split_lines or not build_lines:
        return out

    w_m = WINDOW_CONST_RE.search(sf.text)
    s_m = STRIDE_CONST_RE.search(sf.text)
    window_val = int(w_m.group(2)) if w_m else None
    stride_val = int(s_m.group(2)) if s_m else 1
    size_note = f"window={window_val if window_val is not None else '未知'}, stride={stride_val}"
    has_gap = bool(GAP_RE.search(sf.text))

    first_split = min(split_lines)
    first_build = min(build_lines)
    if first_build < first_split:
        severity = "medium" if has_gap else "high"
        reason = (f"滑动窗口/序列样本（{size_note}）在数据集划分（第 {first_split} 行）之前就已构造。"
                  "若随后按窗口序号切分 train/test，训练集最后一个窗口与测试集第一个窗口会共享原始观测，"
                  "产生边界泄漏，测试分数被抬高。")
        suggestion = ("先按原始时间点划分（并在训练与测试边界留出至少一个窗口长度的间隔），"
                      "再分别对训练段、测试段构造窗口；不要先造窗口再切分。")
        if has_gap:
            reason += " 检测到 gap/purge 类标识，但仍需确认间隔是否真正作用在 train/test 边界。"
        out.append(finding(
            "window_boundary", severity, sf.display, first_build, reason, suggestion,
            confidence="medium" if has_gap else "high",
            evidence=sf.line_text(first_build),
        ))
    else:
        if not has_gap:
            out.append(finding(
                "window_boundary", "low", sf.display, first_build,
                f"待确认：先划分后构造窗口，但未发现显式 gap / purge / embargo 标识（{size_note}）。"
                "若训练、测试两侧窗口各自只取自对应原始片段则无泄漏；若存在索引复用或边界相邻需人工确认。",
                "在划分处保留至少一个窗口长度的间隔（gap），或明确说明两侧窗口独立构造。",
                confidence="low", evidence=sf.line_text(first_build),
            ))
    return out


# ---------------------------------------------------------------- 规则 4：随机种子

SEED_SET_RE = re.compile(
    r"\b(?:manual_seed|torch\.cuda\.manual_seed|np\.random\.seed|numpy\.random\.seed|"
    r"random\.seed|set_seed|seed_everything|tf\.random\.set_seed|PYTHONHASHSEED)\b"
    r"|default_rng\s*\(\s*\d+"
)
SEED_LIST_RE = re.compile(r"\b(?:SEEDS|seeds|seed_list|SEED_LIST)\s*=\s*[\[\(]([^\]\)]*)[\]\)]")
SINGLE_SEED_RE = re.compile(r"\b(?:SEED|seed)\s*=\s*(\d+)\b")
TRAINING_HINT_RE = re.compile(
    r"\.fit\s*\(|optimizer|nn\.Module|train_test_split|for\s+epoch\s+in|epochs\s*=|"
    r"DataLoader|criterion|loss\.backward|\.backward\s*\(|train_model\(|Ridge\(|"
    r"LSTM\(|LinearRegression\("
)


def check_seeds(sf: SourceFile) -> list[dict]:
    out: list[dict] = []
    seed_list_hits: list[tuple[int, list[str]]] = []
    for idx, line in enumerate(sf.lines, start=1):
        if line.strip().startswith("#"):
            continue
        m = SEED_LIST_RE.search(line)
        if m:
            items = [x.strip() for x in m.group(1).split(",") if x.strip()]
            seed_list_hits.append((idx, items))

    if seed_list_hits:
        for lineno, items in seed_list_hits:
            if len(items) >= 2:
                continue
            out.append(finding(
                "single_seed", "low", sf.display, lineno,
                f"随机种子列表只有 {len(items)} 个元素，只跑单 seed 无法估计种子带来的方差，"
                "也容易把偶然的最好一次当成方法优势。",
                "至少跑 3–5 个固定种子（如 SEEDS = [0, 1, 2, 3, 4]）并报告 mean ± std 与逐 seed 结果。",
                confidence="high", evidence=sf.line_text(lineno),
            ))
        return out

    seed_lines = [
        (idx, ln) for idx, ln in enumerate(sf.lines, start=1)
        if SEED_SET_RE.search(ln) and not ln.strip().startswith("#")
    ]
    single_m = SINGLE_SEED_RE.search(sf.text)
    if seed_lines:
        first_line, first_text = seed_lines[0]
        out.append(finding(
            "single_seed", "low", sf.display, first_line,
            "只发现单个随机种子设置，未发现多 seed 列表；单次运行的分数无法区分方法差异与随机波动。",
            "用 seeds = [0, 1, 2, ...] 循环重复实验，每个 seed 写入结果表后汇总 mean ± std。",
            confidence="medium", evidence=first_text.strip(),
        ))
    elif single_m and TRAINING_HINT_RE.search(sf.text):
        out.append(finding(
            "single_seed", "low", sf.display,
            sf.text.count("\n", 0, single_m.start()) + 1,
            f"只定义了单个种子 seed = {single_m.group(1)}，没有多 seed 重复实验。",
            "改为种子列表循环，至少 3–5 个固定种子。",
            confidence="medium", evidence=single_m.group(0),
        ))
    elif TRAINING_HINT_RE.search(sf.text):
        out.append(finding(
            "missing_seed", "medium", sf.display, 1,
            "文件中存在训练/建模代码，但未发现任何随机种子设置（random.seed / np.random.seed / manual_seed 等），"
            "结果不可复现。",
            "在程序入口固定 Python、NumPy 与深度学习框架的随机种子，并把所有 seed 记入结果表。",
            confidence="medium", evidence="",
        ))
    return out


# ---------------------------------------------------------------- 规则 5：目标泄漏特征

TARGET_COL_RE = re.compile(
    r"\b(?:target_col|label_col|y_col|TARGET_COL|TARGET|target|label|LABEL)\s*=\s*['\"]([A-Za-z_][\w\-]*)['\"]"
)
Y_DF_RE = re.compile(r"\by\w*\s*=\s*[\w.]+\[\s*['\"]([A-Za-z_][\w\-]*)['\"]\s*\]")
FEAT_LIST_RE = re.compile(
    r"\b(?:feature_cols|features|feature_names|input_cols|X_cols|x_cols|FEATURES|use_cols|"
    r"selected_features|sel_cols|cols)\s*=\s*\[([^\]]*)\]", re.S
)
X_DF_LIST_RE = re.compile(r"\bX\w*\s*=\s*[\w.]+\[\s*\[([^\]]*)\]")
FEAT_LITERAL_RE = re.compile(r"['\"]([^'\"]+)['\"]")
TARGET_SEMANTIC_RE = re.compile(r"(^|_)(target|label|ground_truth|y_true)(_|$)", re.I)
NEG_SHIFT_RE = re.compile(r"\.shift\s*\(\s*-\s*\d+\s*\)")
TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_target_leakage(sf: SourceFile) -> list[dict]:
    out: list[dict] = []
    targets: set[str] = set()
    for m in TARGET_COL_RE.finditer(sf.text):
        targets.add(m.group(1))
    for m in Y_DF_RE.finditer(sf.text):
        targets.add(m.group(1))

    seen: set[tuple[int, str]] = set()
    for regex in (FEAT_LIST_RE, X_DF_LIST_RE):
        for m in regex.finditer(sf.text):
            lineno = _line_of(sf.text, m.start())
            names = FEAT_LITERAL_RE.findall(m.group(1))
            for name in names:
                low = name.lower()
                reason = None
                if low in {t.lower() for t in targets}:
                    reason = f"特征列表包含标签列本身 '{name}'（特征与标签同列/同名），模型直接看到了答案。"
                else:
                    tokens = {tok.lower() for tok in TOKEN_SPLIT_RE.split(name) if tok}
                    for t in targets:
                        t_low = t.lower()
                        if low.startswith(t_low + "_") or low.endswith("_" + t_low) or t_low in tokens:
                            reason = (f"特征 '{name}' 疑似标签列 '{t}' 的派生/未来值特征，"
                                      "与目标高度相关，属于目标泄漏。")
                            break
                    if reason is None and TARGET_SEMANTIC_RE.search(name):
                        reason = f"特征名 '{name}' 含 target/label 语义，疑似把目标或其拷贝当作特征。"
                if reason:
                    key = (lineno, name)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(finding(
                        "target_leakage_feature", "high", sf.display, lineno, reason,
                        "从特征列表中移除标签列及其任何派生（包括未来时刻的标签、差分、平滑值），"
                        "只保留预测时刻可获得的变量。",
                        confidence="medium", evidence=sf.line_text(lineno),
                    ))

    for idx, line in enumerate(sf.lines, start=1):
        if line.strip().startswith("#"):
            continue
        if NEG_SHIFT_RE.search(line) and re.search(r"=|\[", line):
            out.append(finding(
                "target_leakage_feature", "high", sf.display, idx,
                "使用 shift(-k) 把未来时刻的数值引入当前行（构造特征时常见的目标泄漏写法）。",
                "特征只能使用当前及历史时刻信息；若确实需要滞后特征，使用 shift(+k)（正数）并确认不跨集合。",
                confidence="medium", evidence=line.strip(),
            ))
    return out


# ---------------------------------------------------------------- 规则 6：CSV 跨集合重复行


def _read_csv_rows(path: Path) -> tuple[list[str], list[tuple[int, tuple[str, ...]]]]:
    text = read_text(path)
    reader = csv.reader(text.splitlines())
    rows = list(reader)
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    out = []
    for i, row in enumerate(rows[1:], start=2):
        if not any(cell.strip() for cell in row):
            continue
        out.append((i, tuple(cell.strip() for cell in row)))
    return header, out


def check_csv_duplicates(train_csv: Path, test_csv: Path) -> list[dict]:
    out: list[dict] = []
    tr_header, tr_rows = _read_csv_rows(train_csv)
    te_header, te_rows = _read_csv_rows(test_csv)
    if not tr_rows or not te_rows:
        return out

    def project(header: list[str], rows, ref_header: list[str]):
        if header == ref_header:
            return rows
        idx_map = {name: i for i, name in enumerate(header)}
        common = [name for name in ref_header if name in idx_map]
        if not common:
            return None
        projected = []
        for lineno, row in rows:
            try:
                projected.append((lineno, tuple(row[idx_map[name]] for name in common)))
            except IndexError:
                continue
        return projected

    tr_proj = project(tr_header, tr_rows, te_header)
    te_proj = project(te_header, te_rows, te_header)
    if tr_proj is None or te_proj is None:
        return out
    tr_map: dict[tuple[str, ...], list[int]] = {}
    for lineno, row in tr_proj:
        tr_map.setdefault(row, []).append(lineno)
    dup_hits: list[tuple[int, tuple[str, ...], int]] = []
    for lineno, row in te_proj:
        if row in tr_map:
            dup_hits.append((lineno, row, tr_map[row][0]))
    if not dup_hits:
        return out
    distinct = len({r for _, r, _ in dup_hits})
    preview = ", ".join(f"test 第 {ln} 行 = train 第 {tl} 行" for ln, _, tl in dup_hits[:3])
    header_note = "（按双方共有列对齐比较）" if tr_header != te_header else "（按全部列比较）"
    out.append(finding(
        "csv_cross_split_duplicates", "high", test_csv.name, dup_hits[0][0],
        f"训练集与测试集存在 {len(dup_hits)} 行完全相同的重复样本（涉及 {distinct} 种行）{header_note}：{preview}"
        + (" 等。" if len(dup_hits) > 3 else "。"),
        "划分前先按样本/设备/循环分组去重，确保同一实体或同一次循环的样本只落入一侧；"
        "多实体数据用 GroupShuffleSplit 或按设备/批次划分，并检查是否存在近似重复片段。",
        confidence="high",
        evidence=f"train={train_csv.name}, test={test_csv.name}; {preview}",
    ))
    return out


# ---------------------------------------------------------------- 扫描驱动


def discover_py_files(target: Path, exclude_patterns: list[str]) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    skipped: list[str] = []
    if target.is_file():
        if target.suffix == ".py":
            files.append(target)
        else:
            skipped.append(str(target))
        return files, skipped
    for p in sorted(target.rglob("*.py")):
        rel_parts = p.relative_to(target).parts[:-1]
        if any(part in SKIP_DIRS for part in rel_parts):
            skipped.append(str(p))
            continue
        rel = p.relative_to(target).as_posix()
        if any(Path(rel).match(pat) for pat in exclude_patterns):
            skipped.append(str(p))
            continue
        files.append(p)
    return files, skipped


def scan_sources(targets: list[Path], exclude_patterns: list[str]) -> tuple[list[dict], list[dict], list[str], list[str], int]:
    findings: list[dict] = []
    parse_errors: list[dict] = []
    scanned: list[str] = []
    skipped_all: list[str] = []
    file_count = 0
    multi = len(targets) > 1
    for target in targets:
        files, skipped = discover_py_files(target, exclude_patterns)
        skipped_all.extend(skipped)
        base = target.name
        for path in files:
            if target.is_dir():
                rel = path.relative_to(target).as_posix()
                display = f"{base}/{rel}" if multi else rel
            else:
                display = path.name
            sf = SourceFile(path, display)
            file_count += 1
            scanned.append(display)
            if sf.read_error:
                parse_errors.append({"file": display, "line": 0, "message": f"无法读取: {sf.read_error}"})
                continue
            if sf.parse_error:
                parse_errors.append(sf.parse_error)
                findings.append(finding(
                    "syntax_error", "low", display, sf.parse_error["line"],
                    f"文件存在语法错误（{sf.parse_error['message']}），已跳过 AST 分析，仅做有限正则扫描。",
                    "修复语法错误后重新扫描，以免该文件内的泄漏模式被漏检。",
                    confidence="high", evidence=sf.line_text(sf.parse_error["line"]),
                ))
            findings.extend(check_pre_split_scaling(sf))
            findings.extend(check_test_set_selection(sf))
            findings.extend(check_window_boundary(sf))
            findings.extend(check_seeds(sf))
            findings.extend(check_target_leakage(sf))
    return findings, parse_errors, scanned, skipped_all, file_count


def dedupe_and_sort(findings: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for f in findings:
        key = (f["rule"], f["file"], f["line"], f["reason"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    unique.sort(key=lambda f: (-SEVERITY_RANK.get(f["severity"], 0), f["file"], f["line"], f["rule"]))
    return unique


# ---------------------------------------------------------------- 报告输出


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    s = report["summary"]
    lines.append("# 实验复现与严谨性审查：数据泄漏静态扫描")
    lines.append("")
    lines.append(f"- 扫描目标：{', '.join(report['targets'])}")
    lines.append(f"- 扫描文件数：{report['file_count']}")
    lines.append(f"- 发现：high {s['high']} / medium {s['medium']} / low {s['low']}")
    lines.append("- 说明：本报告是**静态启发式初筛**，每条结论都需要人工对照代码确认；"
                 "未命中不等于不存在泄漏。")
    lines.append("")
    findings = report["findings"]
    if not findings:
        lines.append("## 发现")
        lines.append("")
        lines.append("未命中任何规则（不代表绝对没有泄漏，请结合预注册卡与人工复核）。")
        lines.append("")
    else:
        lines.append("## 问题清单")
        lines.append("")
        lines.append("| # | 级别 | 规则 | 位置 | 问题 |")
        lines.append("|---|---|---|---|---|")
        for i, f in enumerate(findings, start=1):
            loc = f"{f['file']}:{f['line']}"
            lines.append(f"| {i} | {f['severity']} | `{f['rule']}` | `{loc}` | {f['reason']} |")
        lines.append("")
        for sev in ("high", "medium", "low"):
            group = [f for f in findings if f["severity"] == sev]
            if not group:
                continue
            lines.append(f"## {sev}（{SEVERITY_LABEL[sev]}严重级别）")
            lines.append("")
            for f in group:
                lines.append(f"### [{sev}] {f['rule']} — {f['file']}:{f['line']}")
                lines.append("")
                lines.append(f"- 原因：{f['reason']}（置信度 {f['confidence']}）")
                lines.append(f"- 建议：{f['suggestion']}")
                if f.get("evidence"):
                    lines.append(f"- 证据：`{f['evidence']}`")
                lines.append("")
    if report["parse_errors"]:
        lines.append("## 解析失败的文件")
        lines.append("")
        for pe in report["parse_errors"]:
            lines.append(f"- `{pe['file']}:{pe['line']}` — {pe['message']}")
        lines.append("")
    if report.get("csv_check"):
        cc = report["csv_check"]
        lines.append("## 跨集合重复行检查（CSV）")
        lines.append("")
        lines.append(f"- train: `{cc['train_csv']}`（{cc['train_rows']} 行）")
        lines.append(f"- test: `{cc['test_csv']}`（{cc['test_rows']} 行）")
        lines.append(f"- 跨集合重复行：{cc['duplicate_rows']} 行（{cc['distinct_duplicate_rows']} 种）")
        lines.append("")
    if report["skipped_files"]:
        lines.append("## 已跳过的文件")
        lines.append("")
        for sk in report["skipped_files"]:
            lines.append(f"- `{sk}`")
        lines.append("")
    lines.append("## 扫描文件")
    lines.append("")
    for name in report["scanned_files"]:
        lines.append(f"- `{name}`")
    lines.append("")
    return "\n".join(lines)


def build_report(targets: list[Path], args) -> dict:
    findings, parse_errors, scanned, skipped, file_count = scan_sources(targets, args.exclude)
    csv_check = None
    if args.train_csv and args.test_csv:
        train_csv = Path(args.train_csv)
        test_csv = Path(args.test_csv)
        dup_findings = check_csv_duplicates(train_csv, test_csv)
        findings.extend(dup_findings)
        tr_header, tr_rows = _read_csv_rows(train_csv)
        _, te_rows = _read_csv_rows(test_csv)
        train_set = {row for _, row in tr_rows}
        dup_count = sum(1 for _, row in te_rows if row in train_set)
        csv_check = {
            "train_csv": str(train_csv),
            "test_csv": str(test_csv),
            "train_rows": len(tr_rows),
            "test_rows": len(te_rows),
            "duplicate_rows": dup_count,
            "distinct_duplicate_rows": len({row for _, row in te_rows if row in train_set}),
        }
    findings = dedupe_and_sort(findings)
    summary = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        summary[f["severity"]] = summary.get(f["severity"], 0) + 1
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "targets": [str(t) for t in targets],
        "file_count": file_count,
        "scanned_files": scanned,
        "skipped_files": skipped,
        "parse_errors": parse_errors,
        "csv_check": csv_check,
        "summary": summary,
        "findings": findings,
    }


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="leakage_scan.py",
        description="静态启发式扫描实验代码中的数据泄漏与严谨性风险（Python 3 标准库）。",
    )
    parser.add_argument("--target", action="append", required=True, metavar="PATH",
                        help="要扫描的项目目录或 .py 文件，可重复指定")
    parser.add_argument("--train-csv", metavar="FILE", help="训练集 CSV（与 --test-csv 成对使用）")
    parser.add_argument("--test-csv", metavar="FILE", help="测试集 CSV（与 --train-csv 成对使用）")
    parser.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                        help="按相对路径 glob 排除 .py 文件，可重复指定")
    parser.add_argument("--out-dir", metavar="DIR", help="把 leakage_scan.md 与 leakage_scan.json 写入该目录")
    parser.add_argument("--format", choices=["md", "json"], default="md", help="标准输出格式（默认 md）")
    parser.add_argument("--fail-on", choices=["none", "low", "medium", "high"], default="none",
                        help="存在不低于该级别的发现时以退出码 1 结束（默认 none 即总是 0）")
    args = parser.parse_args(argv)

    if bool(args.train_csv) != bool(args.test_csv):
        parser.error("--train-csv 与 --test-csv 必须同时提供")
    targets: list[Path] = []
    for raw in args.target:
        p = Path(raw)
        if not p.exists():
            print(f"[leakage_scan] 错误：目标不存在：{raw}", file=sys.stderr)
            return 2
        targets.append(p)
    for csv_arg in (args.train_csv, args.test_csv):
        if csv_arg and not Path(csv_arg).is_file():
            print(f"[leakage_scan] 错误：CSV 不存在：{csv_arg}", file=sys.stderr)
            return 2

    report = build_report(targets, args)
    md = render_markdown(report)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "leakage_scan.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "leakage_scan.md").write_text(md, encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(md)

    threshold = SEVERITY_RANK.get(args.fail_on, 99)
    if any(SEVERITY_RANK.get(f["severity"], 0) >= threshold for f in report["findings"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
