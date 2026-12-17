#!/usr/bin/env python3
"""experiment-repro-audit 自动化测试：合成 fixture + 真实 CLI 子进程路径。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN = ROOT / "scripts" / "leakage_scan.py"
SUMMARIZE = ROOT / "scripts" / "summarize_results.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
LEAKY = FIXTURES / "leaky_project"
CLEAN = FIXTURES / "clean_project"
RESULTS_CSV = FIXTURES / "results.csv"
PREREG_JSON = FIXTURES / "prereg.json"


def run_cli(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(ROOT),
    )


def line_of(path: Path, needle: str) -> int:
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return idx
    raise AssertionError(f"{needle!r} not found in {path}")


class SkillMetadataTests(unittest.TestCase):
    def test_frontmatter_constrained_and_trigger_text(self):
        text = (ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        front = text.split("---\n", 2)[1]
        keys = [ln.split(":", 1)[0].strip() for ln in front.splitlines() if ":" in ln and not ln.startswith(" ")]
        self.assertEqual(keys, ["name", "description"])
        self.assertIn("name: experiment-repro-audit", front)
        for word in ("数据泄漏", "预注册", "随机种子", "复现", "不触发"):
            self.assertIn(word, front)

    def test_referenced_files_exist(self):
        for rel in (
            "assets/prereg-template.md",
            "assets/prereg-example.json",
            "references/casebook.md",
            "scripts/leakage_scan.py",
            "scripts/summarize_results.py",
            "LICENSE",
            "README.md",
        ):
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_prereg_example_is_valid_json(self):
        data = json.loads((ROOT / "assets" / "prereg-example.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["seeds"]), 5)
        self.assertEqual(data["baseline"], "linear_extrapolation")
        self.assertGreaterEqual(len(data["metrics"]), 2)


class LeakageScanTests(unittest.TestCase):
    def _scan(self, args: list[str]) -> tuple[subprocess.CompletedProcess, dict | None, str]:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc = run_cli(SCAN, [*args, "--out-dir", str(out_dir)])
            report = None
            md = ""
            if (out_dir / "leakage_scan.json").is_file():
                report = json.loads((out_dir / "leakage_scan.json").read_text(encoding="utf-8"))
            if (out_dir / "leakage_scan.md").is_file():
                md = (out_dir / "leakage_scan.md").read_text(encoding="utf-8")
            return proc, report, md

    def test_leaky_project_hits_every_expected_rule(self):
        proc, report, md = self._scan([
            "--target", str(LEAKY),
            "--train-csv", str(LEAKY / "train.csv"),
            "--test-csv", str(LEAKY / "test.csv"),
            "--fail-on", "high",
        ])
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIsNotNone(report)
        rules = {f["rule"] for f in report["findings"]}
        expected = {
            "pre_split_scaling", "test_set_selection", "window_boundary",
            "single_seed", "missing_seed", "target_leakage_feature",
            "csv_cross_split_duplicates", "syntax_error",
        }
        self.assertTrue(expected.issubset(rules), f"missing rules: {expected - rules}")

        by_rule = {}
        for f in report["findings"]:
            by_rule.setdefault(f["rule"], []).append(f)
            for key in ("file", "line", "severity", "reason", "suggestion"):
                self.assertIn(key, f)
            self.assertGreater(f["line"], 0)

        # 具体定位：fit_transform 那一行、测试集选 epoch 的 if 行、造窗口调用行
        leaky_py = LEAKY / "train_leaky.py"
        pre = by_rule["pre_split_scaling"][0]
        self.assertEqual(pre["severity"], "high")
        self.assertEqual(pre["file"], "train_leaky.py")
        self.assertEqual(pre["line"], line_of(leaky_py, "scaler.fit_transform(X_raw)"))

        sel_lines = {f["line"] for f in by_rule["test_set_selection"]}
        self.assertIn(line_of(leaky_py, "if test_rmse < best_rmse:"), sel_lines)
        self.assertTrue(all(f["severity"] == "high" for f in by_rule["test_set_selection"]))

        win = by_rule["window_boundary"][0]
        self.assertEqual(win["severity"], "high")
        self.assertEqual(win["line"], line_of(leaky_py, "windows = build_windows("))

        self.assertEqual(by_rule["missing_seed"][0]["file"], "baseline.py")
        self.assertEqual(by_rule["missing_seed"][0]["severity"], "medium")
        self.assertEqual(by_rule["single_seed"][0]["file"], "train_leaky.py")
        self.assertEqual(by_rule["single_seed"][0]["severity"], "low")

        tgt = by_rule["target_leakage_feature"][0]
        self.assertEqual(tgt["severity"], "high")
        self.assertIn("rul_next", tgt["reason"])

        dup = by_rule["csv_cross_split_duplicates"][0]
        self.assertEqual(dup["severity"], "high")
        self.assertIn("2 行", dup["reason"])

        # 语法错误文件：报告但不崩溃，继续扫描其余文件
        self.assertEqual(len(report["parse_errors"]), 1)
        self.assertEqual(report["parse_errors"][0]["file"], "broken_syntax.py")
        self.assertEqual(
            set(report["scanned_files"]),
            {"train_leaky.py", "baseline.py", "broken_syntax.py"},
        )
        self.assertIn("csv_cross_split_duplicates", md)
        self.assertIn("broken_syntax.py", md)
        self.assertEqual(report["summary"]["high"] + report["summary"]["medium"] + report["summary"]["low"],
                         len(report["findings"]))

    def test_clean_project_has_no_false_positive(self):
        proc, report, md = self._scan(["--target", str(CLEAN), "--fail-on", "low"])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIsNotNone(report)
        self.assertEqual(report["findings"], [], json.dumps(report["findings"], ensure_ascii=False, indent=2))
        self.assertEqual(report["parse_errors"], [])
        self.assertEqual(report["summary"], {"high": 0, "medium": 0, "low": 0})
        self.assertIn("未命中任何规则", md)

    def test_default_exit_zero_and_json_stdout(self):
        proc = run_cli(SCAN, ["--target", str(LEAKY), "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema"], "experiment-repro-audit/leakage-scan/v1")
        self.assertEqual(payload["targets"], [str(LEAKY)])

    def test_repeatable_targets_and_missing_path(self):
        proc = run_cli(SCAN, ["--target", str(CLEAN), "--target", str(LEAKY), "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["file_count"], 4)
        self.assertTrue(any(f["file"].startswith("leaky_project/") for f in payload["findings"]))

        missing = run_cli(SCAN, ["--target", str(FIXTURES / "does_not_exist")])
        self.assertEqual(missing.returncode, 2)

    def test_csv_args_must_be_paired(self):
        proc = run_cli(SCAN, ["--target", str(CLEAN), "--train-csv", str(LEAKY / "train.csv")])
        self.assertEqual(proc.returncode, 2)


class SummarizeResultsTests(unittest.TestCase):
    def _summarize(self, args: list[str]) -> tuple[subprocess.CompletedProcess, dict | None, str]:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc = run_cli(SUMMARIZE, [*args, "--out-dir", str(out_dir)])
            report = None
            md = ""
            if (out_dir / "results_summary.json").is_file():
                report = json.loads((out_dir / "results_summary.json").read_text(encoding="utf-8"))
            if (out_dir / "results_summary.md").is_file():
                md = (out_dir / "results_summary.md").read_text(encoding="utf-8")
            return proc, report, md

    @staticmethod
    def _find(rows: list[dict], **cond) -> dict:
        for row in rows:
            if all(row.get(k) == v for k, v in cond.items()):
                return row
        raise AssertionError(f"no row matching {cond}")

    def test_summary_paired_diff_and_prereg_checks(self):
        proc, report, md = self._summarize([
            "--csv", str(RESULTS_CSV), "--prereg", str(PREREG_JSON), "--strict",
        ])
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIsNotNone(report)

        lstm_rmse = self._find(report["summary"], model="LSTM", metric="RMSE")
        self.assertEqual(lstm_rmse["n"], 5)
        self.assertAlmostEqual(lstm_rmse["mean"], 9.4, places=6)
        self.assertAlmostEqual(lstm_rmse["std"], 0.9617692030835673, places=6)

        base_rmse = self._find(report["summary"], model="Persistence", metric="RMSE")
        self.assertAlmostEqual(base_rmse["mean"], 12.0, places=6)
        self.assertAlmostEqual(base_rmse["std"], 1.5811388300841898, places=6)

        paired_rmse = self._find(report["paired_vs_baseline"], model="LSTM", metric="RMSE")
        self.assertEqual(paired_rmse["n_paired"], 5)
        self.assertAlmostEqual(paired_rmse["mean_diff"], -2.6, places=6)
        self.assertAlmostEqual(paired_rmse["std_diff"], 0.8215838362577491, places=6)
        self.assertEqual(paired_rmse["diffs"], {"0": -2.0, "1": -2.0, "2": -2.0, "3": -3.5, "4": -3.5})
        self.assertEqual(paired_rmse["unpaired_seeds"], [])

        paired_mae = self._find(report["paired_vs_baseline"], model="LSTM", metric="MAE")
        self.assertEqual(paired_mae["n_paired"], 4)
        self.assertAlmostEqual(paired_mae["mean_diff"], -1.25, places=6)
        self.assertAlmostEqual(paired_mae["std_diff"], 0.5, places=6)
        self.assertEqual(paired_mae["unpaired_seeds"], ["4"])

        # baseline 自己不与自己做配对
        self.assertNotIn("Persistence", {p["model"] for p in report["paired_vs_baseline"]})

        missing = report["missing_seeds"]
        self.assertEqual(missing["total_missing"], 1)
        self.assertEqual(len(missing["groups"]), 1)
        self.assertEqual(missing["groups"][0]["model"], "LSTM")
        self.assertEqual(missing["groups"][0]["metric"], "MAE")
        self.assertEqual(missing["groups"][0]["missing"], ["4"])

        checks = report["prereg_checks"]
        self.assertTrue(checks["checked"])
        self.assertFalse(checks["passed"])
        self.assertEqual(checks["unregistered_metrics"], ["MAPE"])
        self.assertEqual(checks["missing_registered_metrics"], [])
        self.assertEqual(checks["single_seed_groups"], [])
        self.assertIn("9.4000", md)
        self.assertIn("-2.6000", md)
        self.assertIn("MAPE", md)

    def test_strict_passes_when_fully_aligned(self):
        rows = [
            "model,seed,metric,value",
            "Persistence,0,RMSE,10.0", "Persistence,1,RMSE,11.0", "Persistence,2,RMSE,12.0",
            "Persistence,0,MAE,5.0", "Persistence,1,MAE,5.5", "Persistence,2,MAE,6.0",
            "LSTM,0,RMSE,8.0", "LSTM,1,RMSE,9.0", "LSTM,2,RMSE,10.0",
            "LSTM,0,MAE,4.0", "LSTM,1,MAE,4.5", "LSTM,2,MAE,5.0",
        ]
        prereg = {"baseline": "Persistence", "seeds": [0, 1, 2], "metrics": ["rmse", "mae"]}
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "clean_results.csv"
            prereg_path = Path(tmp) / "prereg.json"
            csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            prereg_path.write_text(json.dumps(prereg), encoding="utf-8")
            proc, report, _ = self._summarize([
                "--csv", str(csv_path), "--prereg", str(prereg_path), "--strict",
            ])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertTrue(report["prereg_checks"]["passed"])
        self.assertEqual(report["missing_seeds"]["total_missing"], 0)
        paired = self._find(report["paired_vs_baseline"], model="LSTM", metric="RMSE")
        self.assertAlmostEqual(paired["mean_diff"], -2.0, places=6)
        self.assertAlmostEqual(paired["std_diff"], 0.0, places=6)

    def test_no_prereg_is_descriptive_only(self):
        proc, report, md = self._summarize(["--csv", str(RESULTS_CSV), "--strict"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(report["prereg_checks"]["checked"])
        self.assertIsNone(report["prereg_checks"]["passed"])
        self.assertEqual(report["paired_vs_baseline"], [])
        self.assertIn("未提供", md)

    def test_cli_baseline_override_without_prereg(self):
        proc, report, _ = self._summarize(
            ["--csv", str(RESULTS_CSV), "--baseline", "Persistence", "--format", "json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["baseline"], "Persistence")
        self.assertEqual(payload["prereg_checks"]["baseline_status"], "ok")
        self.assertEqual(payload["paired_vs_baseline"][0]["model"], "LSTM")

    def test_input_errors_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            bad_csv.write_text("model,seed,value\nA,0,1.0\n", encoding="utf-8")
            proc = run_cli(SUMMARIZE, ["--csv", str(bad_csv)])
            self.assertEqual(proc.returncode, 2)
            self.assertIn("缺少必需列", proc.stderr)

            bad_value = Path(tmp) / "bad_value.csv"
            bad_value.write_text("model,seed,metric,value\nA,0,RMSE,abc\n", encoding="utf-8")
            proc2 = run_cli(SUMMARIZE, ["--csv", str(bad_value)])
            self.assertEqual(proc2.returncode, 2)

            proc3 = run_cli(SUMMARIZE, ["--csv", str(Path(tmp) / "nope.csv")])
            self.assertEqual(proc3.returncode, 2)

            proc4 = run_cli(SUMMARIZE, ["--csv", str(RESULTS_CSV), "--prereg", str(Path(tmp) / "nope.json")])
            self.assertEqual(proc4.returncode, 2)


if __name__ == "__main__":
    unittest.main()
