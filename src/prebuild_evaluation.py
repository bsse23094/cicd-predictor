"""Opt-in retrospective pre-execution evaluation of the TravisTorrent CSV dump.

This module does not read the legacy pipeline's files or write trained artifacts.
Only aggregate evaluation receipts are exported; input data stays local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

OFFICIAL = {
    "doi": "10.6084/m9.figshare.19314170.v1",
    "file": "final-2017-01-25.csv.gz",
    "bytes": 264607174,
    "md5": "5d359345fecf0bf47be6edb10b5aae58",
}
# Static git range-diff quantities and the trigger kind only. The source
# reconstructs the commit range retrospectively; this is not a live snapshot.
FEATURES = (
    "gh_is_pr", "git_diff_src_churn", "git_diff_test_churn",
    "gh_diff_files_added", "gh_diff_files_deleted", "gh_diff_files_modified",
    "gh_diff_src_files", "gh_diff_doc_files", "gh_diff_other_files",
)
NUMERIC = FEATURES[1:]
IDENTITY = ("gh_project_name", "tr_build_id", "tr_job_id", "git_trigger_commit", "tr_original_commit")
ORDER = "gh_build_started_at"  # Used only to order/embargo, never as a feature.
LABEL = "tr_status"  # Whole-build status, not an individual log outcome.
REQUIRED = (*IDENTITY, ORDER, LABEL, *FEATURES)
SEED = "travistorrent-prebuild-v1"


def stable_percent(value: str, namespace: str) -> float:
    digest = hashlib.sha256(f"{SEED}:{namespace}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") * 100 / 2**64


def verify_file(path: Path, fixture: bool) -> dict:
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            sha.update(chunk)
            md5.update(chunk)
    if not fixture and (size != OFFICIAL["bytes"] or md5.hexdigest() != OFFICIAL["md5"]):
        raise ValueError("Official dump size/MD5 mismatch; no evaluation performed. "
                         "Use the pinned full release. --fixture is for synthetic tests only.")
    return {
        "kind": "synthetic_fixture" if fixture else "verified_travistorrent_release",
        "bytes": size, "sha256": sha.hexdigest(), "md5": md5.hexdigest(),
        "doi": None if fixture else OFFICIAL["doi"],
        "file": None if fixture else OFFICIAL["file"],
    }


def read_selected_jobs(path: Path, sample_percent: float, max_selected_jobs: int,
                       chunksize: int = 50_000) -> tuple[pd.DataFrame, dict]:
    """Scan complete file, sample repositories by stable hash BEFORE labels.

    Retain every job of each selected repository even across chunk boundaries.
    Cap retained rows by failing closed rather than using a truncated corpus.
    Only known required columns are loaded, never arbitrary outcome/log fields.
    """
    if not 0 < sample_percent <= 100 or max_selected_jobs < 1 or chunksize < 1:
        raise ValueError("Sample percent, row cap or chunk size out of range.")
    header = pd.read_csv(path, nrows=0, compression="infer").columns
    missing = sorted(set(REQUIRED) - set(header))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    seen = retained = 0
    parts = []
    decisions: dict[str, bool] = {}
    for chunk in pd.read_csv(path, usecols=list(REQUIRED), dtype=str,
                             keep_default_na=False, chunksize=chunksize,
                             compression="infer", on_bad_lines="error"):
        seen += len(chunk)
        repos = chunk["gh_project_name"].str.strip().str.lower()
        for repo in repos.unique():
            if repo not in decisions:
                decisions[repo] = bool(repo) and stable_percent(repo, "sample") < sample_percent
        mask = repos.map(decisions)
        part = chunk.loc[mask].copy()
        part["gh_project_name"] = repos.loc[mask]
        retained += len(part)
        if retained > max_selected_jobs:
            raise ValueError("Selected job cap exceeded; choose a smaller deterministic "
                             "repository sample and rerun. No partial report.")
        if len(part):
            parts.append(part)
    if not parts:
        raise ValueError("No rows in deterministic repository sample.")
    return pd.concat(parts, ignore_index=True), {
        "scanned_job_rows": seen, "selected_job_rows": retained,
        "sample_percent": sample_percent, "selected_repo_count": sum(decisions.values()),
        "retained_job_cap": max_selected_jobs,
        "observed_repo_count": sum(bool(repo) for repo in decisions),
    }


def collapse_builds(jobs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Use consistent build-level fields only, one example per repo/build ID.

    Missing/invalid/conflicting sibling rows disqualify the entire build.
    Do not average post-execution jobs or pick a sibling using its outcome.
    Repeated exact job rows are tolerated, conflicting job metadata is not.
    """
    if not set(REQUIRED).issubset(jobs.columns):
        raise ValueError("Missing required columns for build collapse.")
    jobs = jobs.loc[:, list(REQUIRED)].copy()
    jobs["gh_project_name"] = jobs["gh_project_name"].astype(str).str.strip().str.lower()
    for c in ["tr_build_id", "tr_job_id"]:
        jobs[c] = jobs[c].astype("string").str.strip()
    valid_id = (jobs["gh_project_name"].ne("") & jobs["tr_build_id"].str.fullmatch(r"[0-9]+", na=False))
    invalid_identity_rows = int((~valid_id).sum())
    jobs = jobs.loc[valid_id].copy()
    for c in ["git_trigger_commit", "tr_original_commit"]:
        jobs[c] = jobs[c].astype("string").str.strip().str.lower()
        jobs[c] = jobs[c].where(jobs[c].str.fullmatch(r"[0-9a-f]{40}", na=False))
    # Include even subsequently excluded builds as SHA-alias bridge evidence,
    # independent of labels. Null aliases cannot establish linkage.
    alias_pairs = jobs[["git_trigger_commit", "tr_original_commit"]].dropna().drop_duplicates()
    alias_groups = commit_components(alias_pairs)
    alias_map = dict(zip(alias_pairs["git_trigger_commit"], alias_groups))
    jobs["alias_group"] = jobs["git_trigger_commit"].map(alias_map)
    jobs[ORDER] = pd.to_datetime(jobs[ORDER], utc=True, errors="coerce", format="mixed")
    jobs[LABEL] = jobs[LABEL].astype("string").str.strip().str.lower()
    jobs["gh_is_pr"] = jobs["gh_is_pr"].astype("string").str.strip().str.lower().map({
        "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
    })
    for c in NUMERIC:
        values = pd.to_numeric(jobs[c], errors="coerce")
        jobs[c] = values.where(np.isfinite(values) & (values >= 0))
    fields = ["git_trigger_commit", "tr_original_commit", "alias_group", ORDER, LABEL, *FEATURES]
    keys = ["gh_project_name", "tr_build_id"]
    grouped = jobs.groupby(keys, sort=False, dropna=False)
    counts = grouped.size()
    inconsistent = grouped[fields].nunique(dropna=False).gt(1).any(axis=1)
    invalid_rows = jobs[fields].isna().any(axis=1) | ~jobs["tr_job_id"].str.fullmatch(r"[0-9]+", na=False)
    # A single Travis job identifier must not be assigned to multiple builds.
    job_build_pairs = jobs.loc[:, ["tr_job_id", *keys]].drop_duplicates()
    ambiguous_jobs = job_build_pairs.loc[job_build_pairs["tr_job_id"].duplicated(keep=False), "tr_job_id"]
    invalid_rows |= jobs["tr_job_id"].isin(ambiguous_jobs)
    invalid = invalid_rows.groupby([jobs[c] for c in keys], sort=False).any()
    stable = grouped[fields].first()
    eligible_status = stable[LABEL].isin(["passed", "failed"])
    # Exclusive reason precedence for auditable counts.
    conflict = inconsistent
    bad_values = ~conflict & invalid
    other_status = ~conflict & ~invalid & ~eligible_status
    keep = ~conflict & ~invalid & eligible_status
    builds = stable.loc[keep].reset_index()
    builds["target"] = builds[LABEL].eq("failed").astype("int8")
    builds = builds.drop(columns=[LABEL])
    return builds, {
        "invalid_build_identity_job_rows": invalid_identity_rows,
        "observed_builds": int(len(counts)), "consistent_eligible_builds": int(keep.sum()),
        "discard_conflicting_build_fields": int(conflict.sum()),
        "discard_missing_or_invalid_build_fields": int(bad_values.sum()),
        "discard_non_passed_or_failed_status": int(other_status.sum()),
        "retained_jobs_in_eligible_builds": int(counts.loc[keep].sum()),
    }


def commit_components(builds: pd.DataFrame) -> pd.Series:
    """Union original/trigger SHA aliases, including cross-repository forks."""
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for trigger, original in zip(builds["git_trigger_commit"], builds["tr_original_commit"]):
        a, b = find(trigger), find(original)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return builds["git_trigger_commit"].map(find)


def split_builds(builds: pd.DataFrame, train_until: str, validation_until: str,
                 embargo_days: int, repo_holdout_percent: float) -> tuple[dict, dict]:
    """Predeclared chronological cutoffs; discard overlapping commit components.

    Earlier partitions get priority over later ones; no labels choose membership.
    Held-out repositories never participate in train or validation. Their test
    period is the same as the ordinary later period (both purged for overlap).
    """
    train_end = pd.Timestamp(train_until)
    val_end = pd.Timestamp(validation_until)
    train_end = train_end.tz_localize("UTC") if train_end.tzinfo is None else train_end.tz_convert("UTC")
    val_end = val_end.tz_localize("UTC") if val_end.tzinfo is None else val_end.tz_convert("UTC")
    gap = pd.Timedelta(days=embargo_days)
    if embargo_days < 1 or train_end + gap >= val_end or not 0 < repo_holdout_percent < 100:
        raise ValueError("Invalid chronological cutoffs, embargo, or holdout percentage.")
    work = builds.copy()
    # collapse_builds calculates aliases using all valid selected job SHA pairs,
    # even when a build is later excluded due to missing/conflicting data.
    if "alias_group" not in work.columns or work["alias_group"].isna().any():
        raise ValueError("Expected commit aliases from collapse_builds.")
    work["commit_group"] = work["alias_group"]
    repo_hash = {r: stable_percent(r, "holdout") < repo_holdout_percent
                 for r in work["gh_project_name"].unique()}
    holdout = work["gh_project_name"].map(repo_hash).astype(bool)
    times = work[ORDER]
    masks = {
        "train": ~holdout & (times < train_end),
        "validation": ~holdout & (times >= train_end + gap) & (times < val_end),
        "test_later_nonholdout": ~holdout & (times >= val_end + gap),
        "test_heldout_repos": holdout & (times >= val_end + gap),
    }
    partitions = {}
    groups: set[str] = set()
    discarded = {}
    # Priority order fixed, no target or metric inspection.
    for name, mask in masks.items():
        subset = work.loc[mask].copy()
        keep = ~subset["commit_group"].isin(groups)
        discarded[name] = int((~keep).sum())
        subset = subset.loc[keep].copy()
        groups.update(subset["commit_group"].unique())
        partitions[name] = subset
    included_before_purge = int(sum(mask.sum() for mask in masks.values()))
    for a, b in (("train", "validation"), ("train", "test_later_nonholdout"),
                 ("validation", "test_later_nonholdout"), ("test_later_nonholdout", "test_heldout_repos"),
                 ("train", "test_heldout_repos"), ("validation", "test_heldout_repos")):
        if set(partitions[a]["commit_group"]) & set(partitions[b]["commit_group"]):
            raise RuntimeError("Commit-component isolation violated.")
    dev_repos = set(partitions["train"]["gh_project_name"]) | set(partitions["validation"]["gh_project_name"])
    if dev_repos & set(partitions["test_heldout_repos"]["gh_project_name"]):
        raise RuntimeError("Repository holdout isolation violated.")
    return partitions, {
        "train_until_exclusive_utc": train_end.isoformat(),
        "validation_starts_utc": (train_end + gap).isoformat(),
        "validation_until_exclusive_utc": val_end.isoformat(),
        "test_starts_utc": (val_end + gap).isoformat(),
        "embargo_days": embargo_days, "repo_holdout_percent": repo_holdout_percent,
        "excluded_early_heldout_or_embargo_builds": len(work) - included_before_purge,
        "removed_cross_partition_commit_builds": discarded,
        "disjoint_commit_components_and_holdout_repos": True,
    }


def feature_matrix(builds: pd.DataFrame, features=FEATURES) -> pd.DataFrame:
    """No caller-supplied feature outside the frozen allowlist is accepted."""
    if tuple(features) != FEATURES:
        raise ValueError("Feature selection differs from frozen pre-execution allowlist.")
    result = builds.loc[:, list(FEATURES)].astype(float)
    if not np.isfinite(result.to_numpy()).all() or (result < 0).any().any():
        raise ValueError("Invalid feature matrix; incomplete builds must be excluded first.")
    return result


def partition_summary(part: pd.DataFrame) -> dict:
    return {
        "builds": int(len(part)), "repos": int(part["gh_project_name"].nunique()),
        "commit_groups": int(part["commit_group"].nunique()),
        "earliest_utc": None if part.empty else part[ORDER].min().isoformat(),
        "latest_utc": None if part.empty else part[ORDER].max().isoformat(),
        "failed": int(part["target"].sum()), "passed": int(len(part) - part["target"].sum()),
    }


def metrics(y, probability, threshold: float) -> dict:
    y = np.asarray(y)
    p = np.asarray(probability)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "threshold": threshold, "failure_prevalence": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float((pred == y).mean()), "predicted_failure_rate": float(pred.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def fit_and_evaluate(parts: dict, min_builds: int = 100) -> dict:
    """Fit/train only, choose threshold on validation only, test once each."""
    # Do not summarize or inspect test targets until train/validation are frozen.
    summaries = {k: partition_summary(parts[k]) for k in ("train", "validation")}
    result = {"partitions": summaries, "minimum_builds_for_scored_partition": min_builds}
    if min_builds < 2:
        raise ValueError("Minimum builds must be at least two.")

    def adequate(part: pd.DataFrame) -> bool:
        return len(part) >= min_builds and part["target"].nunique() == 2

    train, validation = parts["train"], parts["validation"]
    if not adequate(train) or not adequate(validation):
        return {**result, "status": "insufficient_train_or_validation",
                "model_fitted": False, "test_metrics": None,
                "test_build_counts_only": {k: len(parts[k]) for k in ("test_later_nonholdout", "test_heldout_repos")}}
    # log1p is fixed, no learned values. StandardScaler learns TRAIN only.
    model = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, validate=True)),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    x_train, y_train = feature_matrix(train), train["target"]
    model.fit(x_train, y_train)
    prior = float(y_train.mean())
    val_prob = model.predict_proba(feature_matrix(validation))[:, 1]
    thresholds = [i / 20 for i in range(1, 20)]
    scores = [f1_score(validation["target"], val_prob >= t, zero_division=0) for t in thresholds]
    # Deterministic tie: threshold closest to 0.5, then higher precision-oriented cutoff.
    index = max(range(len(scores)), key=lambda i: (scores[i], -abs(thresholds[i] - .5), thresholds[i]))
    threshold = thresholds[index]
    test = {}
    for name in ("test_later_nonholdout", "test_heldout_repos"):
        part = parts[name]
        summaries[name] = partition_summary(part)
        if not adequate(part):
            test[name] = {"status": "insufficient_builds_or_classes"}
            continue
        p = model.predict_proba(feature_matrix(part))[:, 1]
        y = part["target"]
        test[name] = {
            "status": "scored",
            "train_prior_majority_baseline": metrics(y, np.full(len(y), prior), .5),
            "logistic_fixed_half": metrics(y, p, .5),
            "logistic_validation_threshold": metrics(y, p, threshold),
        }
    return {
        **result, "status": "retrospective_evaluation" if any(v["status"] == "scored" for v in test.values()) else "insufficient_test_partitions",
        "model_fitted": True,
        "model": "log1p + train-only StandardScaler + fixed LogisticRegression(C=1)",
        "train_prior": prior, "validation_selected_threshold": threshold,
        "validation_metrics": metrics(validation["target"], val_prob, threshold),
        "threshold_grid": thresholds, "threshold_objective": "validation F1 only",
        "test_metrics": test,
        "fit_preprocessing_rows": int(model.named_steps["scale"].n_samples_seen_),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Pinned full TravisTorrent CSV.gz (never uploaded)")
    parser.add_argument("--report", type=Path, required=True, help="New aggregate JSON report path; must not exist")
    parser.add_argument("--fixture", action="store_true", help="Explicit synthetic fixture mode; not a real-data score")
    parser.add_argument("--sample-percent", type=float, default=10)
    parser.add_argument("--max-selected-jobs", type=int, default=750_000)
    parser.add_argument("--train-until", default="2015-01-01")
    parser.add_argument("--validation-until", default="2016-01-01")
    parser.add_argument("--embargo-days", type=int, default=30)
    parser.add_argument("--repo-holdout-percent", type=float, default=20)
    parser.add_argument("--min-builds", type=int, default=100)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists; choose a new path.")
    if args.report.resolve() == args.csv.resolve():
        parser.error("Report path cannot be input path.")
    source = verify_file(args.csv, args.fixture)
    jobs, sampling = read_selected_jobs(args.csv, args.sample_percent, args.max_selected_jobs)
    builds, quality = collapse_builds(jobs)
    del jobs
    parts, split = split_builds(builds, args.train_until, args.validation_until,
                               args.embargo_days, args.repo_holdout_percent)
    result = {
        "source": source, "sampling": sampling, "build_quality": quality,
        "split": split, "features": list(FEATURES),
        "labels": {"passed": 0, "failed": 1, "other_statuses": "excluded"},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
        "qualification": "synthetic_fixture_only" if args.fixture else "historical_reconstructed_features_not_live_verified",
        "limitations": [
            "No authoritative label-availability timestamp in this release; embargo reduces, but cannot prove absence of delayed label availability.",
            "The dataset reconstructs git ranges retrospectively. Static range-diff features are available in principle at trigger, but exact as-of materialization is not independently established.",
            "Historical selected projects and binary completed outcomes are not representative of all present CI pipelines. No performance claim for current production.",
            "No API/model artifacts written. No row identifiers, repository names, raw features, probabilities or personal data exported.",
        ],
        "evaluation": fit_and_evaluate(parts, args.min_builds),
    }
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps({"qualification": result["qualification"],
                      "builds": quality["consistent_eligible_builds"],
                      "status": result["evaluation"]["status"]}, indent=2))


if __name__ == "__main__":
    main()
