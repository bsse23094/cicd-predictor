"""Synthetic-only contracts for the opt-in pre-build evaluation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src import prebuild_evaluation as ev


def sha(value):
    return hashlib.sha1(str(value).encode()).hexdigest()


def row(build, job=None, repo="example/alpha", when="2014-06-01", label="passed",
        trigger=None, original=None, size=10):
    trigger = trigger or sha(build)
    values = {name: size for name in ev.NUMERIC}
    return {
        "gh_project_name": repo, "tr_build_id": str(build), "tr_job_id": str(job if job is not None else build * 10),
        "git_trigger_commit": trigger, "tr_original_commit": original or trigger,
        ev.ORDER: when, ev.LABEL: label, "gh_is_pr": "true" if build % 2 else "false", **values,
        # Deliberately strong leakage signals; never read or used as features.
        "exit_code": 1 if label == "failed" else 0, "tr_duration": 999999,
        "tr_log_status": label, "gh_num_pr_comments": 999,
        "tr_log_num_tests_failed": 100 if label == "failed" else 0,
        "gh_pushed_at": "2099-01-01",
    }


def repository(pick_holdout):
    for i in range(10000):
        repo = f"fixture/repo-{i}"
        if (ev.stable_percent(repo, "holdout") < 20) == pick_holdout:
            return repo
    raise AssertionError("No fixture repository")


def designed_fixture():
    dev, held = repository(False), repository(True)
    rows = []
    # Predeclared chronological intervals and two repo cohorts.
    for base, repo, date in [
        (100, dev, "2014-06-01"), (200, dev, "2015-06-01"),
        (300, dev, "2016-06-01"), (400, held, "2016-06-01"),
        (500, held, "2014-06-01"),
    ]:
        for i in range(12):
            # Synthetic intentionally simple association, not real accuracy.
            label = "failed" if i % 3 == 0 else "passed"
            r = row(base + i, repo=repo, when=date, label=label, size=30 if label == "failed" else 3)
            rows.extend([r, {**r, "tr_job_id": str((base+i)*10+1)}])
    return pd.DataFrame(rows)


class PrebuildTests(unittest.TestCase):
    def test_group_job_rows_and_reject_bad_builds(self):
        rows = [row(1), row(1, job=11), row(2, label="failed"),
                row(3), row(3, job=31, label="failed"), # conflicting target
                row(4, label="errored"), row(5, size=-1), row(6, trigger="bad"),
                row(7), row(8, job=70)]  # ambiguous job id links 7 & 8
        builds, quality = ev.collapse_builds(pd.DataFrame(rows))
        self.assertEqual(set(builds.tr_build_id), {"1", "2"})
        self.assertEqual(quality["retained_jobs_in_eligible_builds"], 3)
        self.assertEqual(quality["discard_conflicting_build_fields"], 1)
        self.assertEqual(quality["discard_non_passed_or_failed_status"], 1)
        self.assertEqual(quality["discard_missing_or_invalid_build_fields"], 4)

    def test_strict_feature_matrix_rejects_leakage_and_identity(self):
        builds, _ = ev.collapse_builds(pd.DataFrame([row(1), row(2)]))
        actual = ev.feature_matrix(builds)
        self.assertEqual(tuple(actual.columns), ev.FEATURES)
        for bad in ["exit_code", "tr_duration", "tr_log_status", "target",
                    "git_trigger_commit", ev.ORDER, "gh_num_pr_comments", "gh_project_name"]:
            with self.assertRaises(ValueError):
                ev.feature_matrix(builds.assign(**{bad: 99}), (*ev.FEATURES, bad))
        with self.assertRaises(ValueError):
            ev.feature_matrix(builds.assign(git_diff_src_churn=float("inf")))

    def test_split_groups_aliased_commits_and_repos_without_targets(self):
        dev, held = repository(False), repository(True)
        a, b, c = sha("a"), sha("b"), sha("c")
        base_rows = [
            row(1, repo=dev, trigger=a, original=a, when="2014-12-30"),
            row(2, repo=dev, trigger=b, original=a, when="2015-02-10"),
            row(3, repo=held, trigger=c, original=b, when="2016-02-10"), # transitive alias
            row(4, repo=dev, when="2015-01-05"), # embargo
            row(5, repo=dev, when="2015-02-10"),
            row(6, repo=dev, when="2016-01-20"), # embargo
            row(7, repo=dev, when="2016-03-01"),
            row(8, repo=held, when="2014-01-01"), # heldout, never development
            row(9, repo=held, when="2016-04-01"),
            row(10, repo=held, trigger=sha("bridge"), original=a, when="2016-02-10", label="errored"),
            row(11, repo=held, trigger=sha("bridge"), original=sha("bridge"), when="2016-06-01"),
        ]
        builds, _ = ev.collapse_builds(pd.DataFrame(base_rows))
        parts, report = ev.split_builds(builds, "2015-01-01", "2016-01-01", 30, 20)
        expected = {"train": {"1"}, "validation": {"5"}, "test_later_nonholdout": {"7"},
                    "test_heldout_repos": {"9"}}
        self.assertEqual({k:set(v.tr_build_id) for k,v in parts.items()}, expected)
        self.assertEqual(report["removed_cross_partition_commit_builds"]["validation"], 1)
        self.assertEqual(report["removed_cross_partition_commit_builds"]["test_heldout_repos"], 2)
        flipped, _ = ev.split_builds(builds.assign(target=1-builds.target), "2015-01-01", "2016-01-01", 30, 20)
        self.assertEqual({k:set(v.tr_build_id) for k,v in flipped.items()}, expected)

    def test_full_scan_and_row_cap_and_missing_columns(self):
        rows = [row(1), row(2), row(1,job=11), row(3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.csv.gz"
            pd.DataFrame(rows).to_csv(path,index=False,compression="gzip")
            jobs, info = ev.read_selected_jobs(path,100,100,chunksize=2)
            self.assertEqual(info["scanned_job_rows"],4)
            self.assertNotIn("exit_code",jobs.columns)
            builds, _ = ev.collapse_builds(jobs)
            self.assertEqual(len(builds),3)
            with self.assertRaisesRegex(ValueError,"cap exceeded"):
                ev.read_selected_jobs(path,100,2,chunksize=2)
            with self.assertRaisesRegex(ValueError,"size/MD5 mismatch"):
                ev.verify_file(path,False)
            bad=Path(tmp)/"missing.csv"
            pd.DataFrame([{"tr_build_id":1}]).to_csv(bad,index=False)
            with self.assertRaisesRegex(ValueError,"Missing required"):
                ev.read_selected_jobs(bad,100,100)

    def test_model_fit_train_only_and_threshold_test_labels_independent(self):
        builds, _ = ev.collapse_builds(designed_fixture())
        parts, _ = ev.split_builds(builds, "2015-01-01", "2016-01-01", 30, 20)
        result = ev.fit_and_evaluate(parts, min_builds=6)
        self.assertEqual(result["fit_preprocessing_rows"], len(parts["train"]))
        self.assertEqual(result["status"], "retrospective_evaluation")
        for name in ["test_later_nonholdout", "test_heldout_repos"]:
            self.assertEqual(result["test_metrics"][name]["status"],"scored")
            baseline = result["test_metrics"][name]["train_prior_majority_baseline"]
            self.assertEqual(baseline["roc_auc"], .5)
        revised = {k:v.copy() for k,v in parts.items()}
        for name in ["test_later_nonholdout","test_heldout_repos"]:
            revised[name]["target"] = 1-revised[name]["target"]
            revised[name][list(ev.NUMERIC)] = 1e9
        after = ev.fit_and_evaluate(revised, min_builds=6)
        self.assertEqual(after["train_prior"], result["train_prior"])
        self.assertEqual(after["validation_selected_threshold"], result["validation_selected_threshold"])
        self.assertEqual(after["validation_metrics"],result["validation_metrics"])
        self.assertEqual(after["fit_preprocessing_rows"],result["fit_preprocessing_rows"])

    def test_insufficient_partitions_not_forced_metrics(self):
        builds, _ = ev.collapse_builds(designed_fixture())
        parts, _ = ev.split_builds(builds, "2015-01-01", "2016-01-01", 30, 20)
        result = ev.fit_and_evaluate(parts, min_builds=100)
        self.assertFalse(result["model_fitted"])
        self.assertIsNone(result["test_metrics"])
        partial = {**parts, "test_heldout_repos": parts["test_heldout_repos"].iloc[:1]}
        result = ev.fit_and_evaluate(partial,min_builds=6)
        self.assertEqual(result["test_metrics"]["test_heldout_repos"]["status"],"insufficient_builds_or_classes")

    def test_real_cli_is_explicit_fixture_aggregate_only_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, report = Path(tmp)/"fixture.csv.gz", Path(tmp)/"receipt.json"
            designed_fixture().to_csv(path,index=False,compression="gzip")
            command = [sys.executable, "-m", "src.prebuild_evaluation", str(path),
                       "--report", str(report), "--sample-percent", "100", "--min-builds", "6"]
            denied = subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(denied.returncode,0)
            self.assertFalse(report.exists())
            success = subprocess.run([*command,"--fixture"],capture_output=True,text=True)
            self.assertEqual(success.returncode,0, success.stderr)
            raw=report.read_text()
            data=json.loads(raw)
            self.assertEqual(data["qualification"], "synthetic_fixture_only")
            self.assertEqual(data["source"]["kind"],"synthetic_fixture")
            self.assertNotIn("fixture/repo-",raw)
            self.assertNotIn("exit_code",raw)
            self.assertNotIn("tr_job_id",raw)
            self.assertNotIn("git_trigger_commit",raw)
            before=report.read_bytes()
            denied = subprocess.run([*command,"--fixture"],capture_output=True,text=True)
            self.assertNotEqual(denied.returncode,0)
            self.assertEqual(report.read_bytes(),before)


if __name__ == "__main__":
    unittest.main()
