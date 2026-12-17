#!/usr/bin/env python3
"""汇总多随机种子实验结果，并与预注册 JSON 做一致性核对。

输入 CSV 必须包含列: model, seed, metric, value

用法:
    python summarize_results.py --csv results.csv [--prereg prereg.json]
                               [--baseline MODEL] [--out-dir DIR]
                               [--format md|json] [--strict]

仅使用 Python 3 标准库。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "experiment-repro-audit/results-summary/v1"
REQUIRED_COLUMNS = ("model", "seed", "metric", "value")


def _to_float(raw: str) -> float:
    val = float(raw.strip())
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"非有限数值: {raw!r}")
    return val


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var)


def _seed_sort_key(seed: str):
    try:
        return (0, float(seed), seed)
    except ValueError:
        return (1, 0.0, seed)


def load_results(csv_path: Path) -> tuple[list[dict], list[str], list[str], list[str]]:
    """返回 (rows, models, metrics, warnings)。rows 为去掉首尾空白的 dict。"""
    text = csv_path.read_text(encoding="utf-8-sig")
    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise ValueError("CSV 为空或缺少表头")
    fields = [f.strip() for f in reader.fieldnames]
    missing = [c for c in REQUIRED_COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"CSV 缺少必需列: {', '.join(missing)}（需要 model, seed, metric, value）")

    rows: list[dict] = []
    warnings: list[str] = []
    models: list[str] = []
    metrics: list[str] = []
    seen_keys: dict[tuple[str, str, str], int] = {}
    for line_no, raw in enumerate(reader, start=2):
        record = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
        model = record.get("model", "")
        seed = record.get("seed", "")
        metric = record.get("metric", "")
        value_raw = record.get("value", "")
        if not model or not seed or not metric or value_raw == "":
            warnings.append(f"第 {line_no} 行字段不完整，已跳过: {record}")
            continue
        try:
            value = _to_float(value_raw)
        except ValueError as exc:
            raise ValueError(f"第 {line_no} 行 value 无法解析为数值: {value_raw!r}（{exc}）") from exc
        key = (model, metric, seed)
        if key in seen_keys:
            warnings.append(
                f"第 {line_no} 行与第 {seen_keys[key]} 行的 (model={model}, seed={seed}, metric={metric}) 重复，"
                "已采用后一条记录。"
            )
            rows = [r for r in rows if not (r["model"] == model and r["seed"] == seed and r["metric"] == metric)]
        seen_keys[key] = line_no
        rows.append({"model": model, "seed": seed, "metric": metric, "value": value, "line": line_no})
        if model not in models:
            models.append(model)
        if metric not in metrics:
            metrics.append(metric)
    if not rows:
        raise ValueError("CSV 中没有有效数据行")
    return rows, models, metrics, warnings


def load_prereg(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("预注册 JSON 顶层必须是对象")
    out: dict = {"raw": data}
    metrics_raw = data.get("metrics")
    metric_names: list[str] = []
    if isinstance(metrics_raw, list):
        for item in metrics_raw:
            if isinstance(item, str):
                metric_names.append(item.strip())
            elif isinstance(item, dict):
                name = item.get("name") or item.get("metric")
                if isinstance(name, str):
                    metric_names.append(name.strip())
    out["metrics"] = [m for m in metric_names if m]
    seeds_raw = data.get("seeds")
    seeds: list[str] = []
    if isinstance(seeds_raw, list):
        seeds = [str(s).strip() for s in seeds_raw]
    out["seeds"] = seeds
    baseline = data.get("baseline")
    if isinstance(baseline, dict):
        baseline = baseline.get("model") or baseline.get("name")
    out["baseline"] = baseline.strip() if isinstance(baseline, str) and baseline.strip() else None
    return out


def summarize(rows: list[dict], models: list[str], metrics: list[str],
              baseline: str | None, prereg: dict | None, warnings: list[str]) -> dict:
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for r in rows:
        grouped.setdefault((r["model"], r["metric"]), {})[r["seed"]] = r["value"]

    summary: list[dict] = []
    for model in models:
        for metric in metrics:
            data = grouped.get((model, metric))
            if not data:
                continue
            seeds = sorted(data, key=_seed_sort_key)
            values = [data[s] for s in seeds]
            mean, std = _mean_std(values)
            summary.append({
                "model": model, "metric": metric, "n": len(values), "seeds": seeds,
                "mean": mean, "std": std, "min": min(values), "max": max(values),
            })

    paired: list[dict] = []
    baseline_status = "not_configured"
    if baseline:
        if baseline not in models:
            baseline_status = "baseline_missing"
            warnings.append(f"基线模型 '{baseline}' 不在结果 CSV 中，跳过配对差值计算。")
        else:
            baseline_status = "ok"
            for model in models:
                if model == baseline:
                    continue
                for metric in metrics:
                    m_data = grouped.get((model, metric))
                    b_data = grouped.get((baseline, metric))
                    if not m_data or not b_data:
                        continue
                    common = [s for s in m_data if s in b_data]
                    common.sort(key=_seed_sort_key)
                    diffs = [m_data[s] - b_data[s] for s in common]
                    unpaired = sorted(
                        (set(m_data) - set(b_data)) | (set(b_data) - set(m_data)),
                        key=_seed_sort_key,
                    )
                    if not common:
                        warnings.append(
                            f"模型 '{model}' 与基线 '{baseline}' 在指标 '{metric}' 上没有共同的 seed，无法配对。")
                        continue
                    mean_diff, std_diff = _mean_std(diffs)
                    paired.append({
                        "model": model, "metric": metric, "baseline": baseline,
                        "n_paired": len(common), "seeds": common,
                        "diffs": {s: m_data[s] - b_data[s] for s in common},
                        "mean_diff": mean_diff, "std_diff": std_diff,
                        "unpaired_seeds": unpaired,
                    })

    expected_seeds: list[str] = prereg["seeds"] if prereg else []
    missing_table: list[dict] = []
    total_missing = 0
    if expected_seeds:
        for model in models:
            for metric in metrics:
                data = grouped.get((model, metric))
                if not data:
                    continue
                observed = set(data)
                expected = set(expected_seeds)
                missing = sorted(expected - observed, key=_seed_sort_key)
                unexpected = sorted(observed - expected, key=_seed_sort_key)
                total_missing += len(missing)
                if missing or unexpected:
                    missing_table.append({
                        "model": model, "metric": metric,
                        "missing": missing, "unexpected": unexpected,
                    })

    checks: dict = {
        "checked": prereg is not None,
        "registered_metrics": prereg["metrics"] if prereg else [],
        "expected_seeds": expected_seeds,
        "baseline": baseline,
        "baseline_status": baseline_status,
        "unregistered_metrics": [],
        "missing_registered_metrics": [],
        "missing_seed_count": total_missing,
        "single_seed_groups": [],
        "messages": [],
        "passed": True,
    }
    for w in warnings:
        checks["messages"].append(w)

    for item in summary:
        if item["n"] < 2:
            entry = f"{item['model']} / {item['metric']} 只有 {item['n']} 个 seed，无法估计随机种子方差"
            checks["single_seed_groups"].append(entry)
            checks["messages"].append(entry)

    if prereg is not None:
        reg_lower = {m.lower(): m for m in prereg["metrics"]}
        res_lower = {m.lower(): m for m in metrics}
        unregistered = [m for m in metrics if m.lower() not in reg_lower]
        missing_reg = [m for m in prereg["metrics"] if m.lower() not in res_lower]
        checks["unregistered_metrics"] = unregistered
        checks["missing_registered_metrics"] = missing_reg
        if prereg["metrics"]:
            if unregistered:
                checks["messages"].append(
                    "报告中出现未在预注册里登记的指标（事后指标）: " + ", ".join(unregistered))
            if missing_reg:
                checks["messages"].append(
                    "预注册里登记但结果中缺失的指标: " + ", ".join(missing_reg))
        else:
            checks["messages"].append("预注册 JSON 未提供 metrics 列表，跳过指标登记核对。")
        if expected_seeds:
            if total_missing:
                checks["messages"].append(f"相对预注册种子列表共缺失 {total_missing} 个 (模型 × 指标 × seed) 记录。")
            for m in models:
                for metric in metrics:
                    d = grouped.get((m, metric))
                    if d and (set(d) - set(expected_seeds)):
                        checks["messages"].append(
                            f"{m} / {metric} 存在未预注册的 seed: "
                            + ", ".join(sorted(set(d) - set(expected_seeds), key=_seed_sort_key)))
        else:
            checks["messages"].append("预注册 JSON 未提供 seeds 列表，跳过缺失 seed 核对。")
        if missing_reg or (prereg["metrics"] and unregistered) or baseline_status == "baseline_missing":
            checks["passed"] = False
        if expected_seeds and total_missing:
            checks["passed"] = False
        if checks["single_seed_groups"]:
            checks["messages"].append("存在单 seed 分组，预注册要求的多种子复核不完整。")
    else:
        checks["passed"] = None

    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": models,
        "metrics": metrics,
        "baseline": baseline,
        "expected_seeds": expected_seeds,
        "summary": summary,
        "paired_vs_baseline": paired,
        "missing_seeds": {"expected": expected_seeds, "groups": missing_table, "total_missing": total_missing},
        "prereg_checks": checks,
        "warnings": warnings,
    }


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _fmt_seed(seed: str) -> str:
    return seed


def render_markdown(result: dict, csv_name: str, prereg_name: str | None) -> str:
    lines: list[str] = []
    lines.append("# 实验结果汇总与预注册核对")
    lines.append("")
    lines.append(f"- 结果文件：`{csv_name}`")
    lines.append(f"- 预注册文件：`{prereg_name}`" if prereg_name else "- 预注册文件：未提供（仅做汇总）")
    lines.append(f"- 基线模型：`{result['baseline']}`" if result["baseline"] else "- 基线模型：未指定")
    if result["expected_seeds"]:
        lines.append("- 预注册种子：" + ", ".join(_fmt_seed(s) for s in result["expected_seeds"]))
    lines.append("- 统计口径：std 为样本标准差（ddof=1），单 seed 时 std 记 0；"
                 "配对差值 = 模型值 - 基线值（同一 seed、同一指标）。")
    lines.append("")

    lines.append("## 模型汇总（mean ± std）")
    lines.append("")
    lines.append("| 模型 | 指标 | seed 数 | mean ± std | 最小 | 最大 |")
    lines.append("|---|---|---|---|---|---|")
    for item in result["summary"]:
        lines.append(
            f"| {item['model']} | {item['metric']} | {item['n']} | "
            f"{_fmt(item['mean'])} ± {_fmt(item['std'])} | {_fmt(item['min'])} | {_fmt(item['max'])} |"
        )
    lines.append("")

    lines.append("## 相对基线的逐 seed 配对差值（模型 − 基线）")
    lines.append("")
    if result["paired_vs_baseline"]:
        lines.append("| 模型 | 指标 | 配对 seed 数 | 平均差值 ± std | 逐 seed 差值 | 未配对 seed |")
        lines.append("|---|---|---|---|---|---|")
        for item in result["paired_vs_baseline"]:
            diff_txt = ", ".join(f"{s}: {item['diffs'][s]:+.4f}" for s in item["seeds"])
            unpaired_txt = ", ".join(item["unpaired_seeds"]) if item["unpaired_seeds"] else "—"
            lines.append(
                f"| {item['model']} | {item['metric']} | {item['n_paired']} | "
                f"{item['mean_diff']:+.4f} ± {_fmt(item['std_diff'])} | {diff_txt} | {unpaired_txt} |"
            )
    else:
        lines.append("（未指定基线、基线不在结果中，或没有可配对的数据。）")
    lines.append("")

    lines.append("## 缺失 / 多余 seed")
    lines.append("")
    groups = result["missing_seeds"]["groups"]
    if groups:
        lines.append("| 模型 | 指标 | 缺失 seed | 未预注册 seed |")
        lines.append("|---|---|---|---|")
        for g in groups:
            lines.append(
                f"| {g['model']} | {g['metric']} | "
                f"{', '.join(g['missing']) if g['missing'] else '—'} | "
                f"{', '.join(g['unexpected']) if g['unexpected'] else '—'} |"
            )
        lines.append("")
        lines.append(f"合计缺失：{result['missing_seeds']['total_missing']} 个 (模型 × 指标 × seed) 记录。")
    elif result["expected_seeds"]:
        lines.append("预注册的种子在每个模型 × 指标上均完整。")
    else:
        lines.append("未提供预注册种子列表，无法核对缺失 seed。")
    lines.append("")

    lines.append("## 预注册一致性核对")
    lines.append("")
    checks = result["prereg_checks"]
    if not checks["checked"]:
        lines.append("未提供 `--prereg`，只做了描述性汇总，未做预注册核对。")
    else:
        verdict = "PASS" if checks["passed"] else "FAIL"
        lines.append(f"- 结论：**{verdict}**")
        lines.append(f"- 未预注册指标（事后指标）：{', '.join(checks['unregistered_metrics']) or '无'}")
        lines.append(f"- 预注册但缺失指标：{', '.join(checks['missing_registered_metrics']) or '无'}")
        lines.append(f"- 缺失 seed 记录数：{checks['missing_seed_count']}")
        if checks["messages"]:
            lines.append("- 提示：")
            for msg in checks["messages"]:
                lines.append(f"  - {msg}")
    lines.append("")
    return "\n".join(lines)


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
        prog="summarize_results.py",
        description="汇总多随机种子结果 CSV（model, seed, metric, value），可选核对预注册 JSON。",
    )
    parser.add_argument("--csv", required=True, metavar="FILE", help="结果 CSV 路径")
    parser.add_argument("--prereg", metavar="FILE", help="预注册 JSON 路径（含 baseline / seeds / metrics）")
    parser.add_argument("--baseline", metavar="MODEL", help="基线模型名（覆盖预注册 JSON 里的 baseline）")
    parser.add_argument("--out-dir", metavar="DIR", help="写入 results_summary.md 与 results_summary.json 的目录")
    parser.add_argument("--format", choices=["md", "json"], default="md", help="标准输出格式（默认 md）")
    parser.add_argument("--strict", action="store_true",
                        help="预注册核对未通过时以退出码 1 结束")
    args = parser.parse_args(argv)

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"[summarize_results] 错误：结果 CSV 不存在：{args.csv}", file=sys.stderr)
        return 2
    prereg_path = Path(args.prereg) if args.prereg else None
    if prereg_path and not prereg_path.is_file():
        print(f"[summarize_results] 错误：预注册 JSON 不存在：{args.prereg}", file=sys.stderr)
        return 2

    try:
        rows, models, metrics, warnings = load_results(csv_path)
        prereg = load_prereg(prereg_path) if prereg_path else None
    except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"[summarize_results] 错误：{exc}", file=sys.stderr)
        return 2

    baseline = args.baseline or (prereg["baseline"] if prereg else None)
    result = summarize(rows, models, metrics, baseline, prereg, warnings)
    result["inputs"] = {"csv": str(csv_path), "prereg": str(prereg_path) if prereg_path else None}
    md = render_markdown(result, csv_path.name, prereg_path.name if prereg_path else None)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / "results_summary.md").write_text(md, encoding="utf-8")

    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(md)

    if args.strict and result["prereg_checks"]["checked"] and result["prereg_checks"]["passed"] is False:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
