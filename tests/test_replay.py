"""The replay checker must stand alone and reject inconsistent study artifacts."""

import csv
import json
import math
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import replay


def load():
    return json.loads(replay.REPORT.read_text(encoding="utf-8"))


def run_cli(folder, *args):
    # Isolated Python with no site packages, launched outside the repository.
    return subprocess.run(
        [sys.executable, "-I", "-S", replay.__file__, *args],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


class ReplayTests(unittest.TestCase):
    def test_published_results_even_when_records_are_reordered(self):
        report = load()
        report["predictions"].reverse()
        rows, scores, majority, pairs, gradient = replay.replay(report)
        self.assertEqual(len(rows), 72)
        self.assertEqual(scores["confusion_matrix"], [[24, 12], [15, 21]])
        self.assertAlmostEqual(scores["accuracy"], 45 / 72)
        self.assertAlmostEqual(scores["macro_f1"], 24 / 75 + 21 / 69)
        self.assertEqual(majority["accuracy"], 0.5)
        self.assertEqual(
            pairs, {"both": 11, "one": 23, "neither": 2, "ordered": 31, "tied": 0}
        )
        self.assertLess(gradient, 1e-4)

    def test_measurements_and_protocol(self):
        for message, path, value in [
            ("channels", ("channels", 0), "ECG"),
            ("frequencies", ("frequencies", 0), 0.0),
            ("spectrum integral", ("predictions", 0, "mean_psd", 0), 999),
            ("spectrum integral", ("predictions", 0, "band_power", "alpha", 4), 999),
            ("power", ("predictions", 0, "power", "delta"), 999),
            ("windows", ("predictions", 0, "windows", 0, "gamma"), 999),
            ("windows", ("predictions", 0, "windows"), []),
            ("prediction", ("predictions", 0, "prediction"), "arithmetic"),
            ("task_score", ("predictions", 0, "task_score"), 0.49),
            ("contributions", ("predictions", 0, "contributions", "beta"), 0),
            ("metrics", ("metrics", "accuracy"), 1.0),
            ("baseline_metrics", ("baseline_metrics", "precision"), 1.0),
            ("pairs", ("pairs", "ordered"), 30),
            ("accuracy_interval", ("accuracy_interval",), [0.8, 0.2]),
        ]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                report = load()
                target = report
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                replay.replay(report)

    def test_malformed_numbers_and_incomplete_pairs(self):
        for bad in (True, None, "1.0", float("nan"), float("inf"), 0, -3):
            with (
                self.subTest(value=bad),
                self.assertRaisesRegex(ValueError, "alpha channels"),
            ):
                report = load()
                report["predictions"][0]["band_power"]["alpha"][0] = bad
                replay.replay(report)
        report = load()
        report["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "Missing recording 35 arithmetic"):
            replay.replay(report)
        report["predictions"].append(report["predictions"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate recording 00 baseline"):
            replay.replay(report)
        report = load()
        report["folds"].pop("01")
        with self.assertRaisesRegex(ValueError, "fold"):
            replay.replay(report)

    def test_scaler_fit_including_the_held_out_pair_is_rejected(self):
        report = load()
        all_values = [math.log10(r["power"]["delta"]) for r in report["predictions"]]
        report["folds"]["00"]["mean_log10_power"][0] = statistics.fmean(all_values)
        with self.assertRaisesRegex(ValueError, "fold 00 training mean"):
            replay.replay(report)

    def test_forged_fit_fails_even_with_consistent_held_out_scores(self):
        report = load()
        fold = report["folds"]["00"]
        fold["coefficients"][0] += 0.01
        for row in report["predictions"][:2]:
            x = math.log10(row["power"]["delta"])
            z = (x - fold["mean_log10_power"][0]) / fold["scale_log10_power"][0]
            row["contributions"]["delta"] = z * fold["coefficients"][0]
            log_odds = fold["intercept"] + sum(row["contributions"].values())
            row["task_score"] = 1 / (1 + math.exp(-log_odds))
            self.assertLess(row["task_score"], 0.5)  # both predictions still baseline
        with self.assertRaisesRegex(ValueError, "fold 00 logistic gradient"):
            replay.replay(report)

    def test_cli_default_export_covers_both_conditions_for_every_subject(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "all.csv"
            run = run_cli(folder, "--csv", target)
            self.assertEqual(run.returncode, 0, run.stderr)
            with target.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [(r["subject_id"], r["condition"]) for r in rows],
                [
                    (f"{i:02d}", condition)
                    for i in range(36)
                    for condition in ("baseline", "arithmetic")
                ],
            )
            self.assertEqual(sum(int(row["correct"]) for row in rows), 45)
            self.assertTrue(all("physionet.org" in row["attribution"] for row in rows))

    def test_isolated_cli_subject_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "audit.csv"
            run = run_cli(folder, "--subject", "00", "--csv", target)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("45/72", run.stdout)
            self.assertIn("Subject 00", run.stdout)
            self.assertIn("26.40%", run.stdout)
            self.assertIn("43.56%", run.stdout)
            with target.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["subject_id"] for r in rows], ["00", "00"])
            self.assertEqual([r["condition"] for r in rows], ["baseline", "arithmetic"])
            for row in rows:
                terms = [float(row[f"{b}_contribution"]) for b in replay.BANDS]
                log_odds = float(row["intercept"]) + sum(terms)
                self.assertAlmostEqual(float(row["log_odds"]), log_odds)
                self.assertAlmostEqual(
                    float(row["task_score"]), 1 / (1 + math.exp(-log_odds))
                )
            before = target.read_bytes()
            failed = run_cli(folder, "--csv", target)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("overwrite", failed.stderr)
            self.assertEqual(target.read_bytes(), before)

    def test_validate_the_whole_report_before_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "changed.json"
            target = Path(folder) / "audit.csv"
            report = load()
            report["folds"]["35"]["intercept"] += 1.0
            for contents, reason in [
                (json.dumps(report), "fold 35"),
                ('{"00":1,"00":2}', "Duplicate JSON key"),
            ]:
                path.write_text(contents, encoding="utf-8")
                run = run_cli(
                    folder, "--report", path, "--subject", "00", "--csv", target
                )
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(reason, run.stderr)
                self.assertNotIn("Traceback", run.stderr)
                self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
