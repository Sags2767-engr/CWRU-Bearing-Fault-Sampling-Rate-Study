#!/usr/bin/env python3
"""Dependency-light structural and numerical checks for the published CWRU results."""
from __future__ import annotations

import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/features_corrected_1hz/three_class"
LOLO = ROOT / "results/corrected_three_class_1hz"
LOFO = ROOT / "results/corrected_three_class_lofo"
ABL = ROOT / "results/lofo_amplitude_ablation"

CONDITIONS = {
    "signals_12000", "signals_6000_aa", "signals_6000_noaa",
    "signals_4000_aa", "signals_4000_noaa",
    "signals_3000_aa", "signals_3000_noaa",
}
MODELS = {"Logistic_Regression", "SVM_RBF", "Random_Forest", "XGBoost"}
CLASSES = {"B", "IR", "OR"}


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Missing required file: {path.relative_to(ROOT)}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        return list(reader)


def close(a: str, b: float, label: str) -> None:
    value = float(a)
    if not math.isclose(value, b, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{label}: stored={value:.12g}, recalculated={b:.12g}")


def validate_dataset() -> None:
    rows = read_csv(DATA / "feature_dataset_3class_corrected_1hz.csv", {
        "recording_id", "fault_class", "sampling_condition", "window_id",
        "crest_factor", "skewness", "kurtosis",
    })
    ids = {r["recording_id"] for r in rows}
    if len(rows) != 1260 or len(ids) != 36:
        raise ValueError(f"Feature dataset expected 1260 rows/36 recordings; got {len(rows)}/{len(ids)}")
    if {r["sampling_condition"] for r in rows} != CONDITIONS:
        raise ValueError("Feature dataset sampling conditions do not match the seven expected conditions.")
    if {r["fault_class"] for r in rows} != CLASSES:
        raise ValueError("Feature dataset does not contain exactly B, IR and OR.")
    per_recording_condition = defaultdict(int)
    for r in rows:
        per_recording_condition[(r["recording_id"], r["sampling_condition"])] += 1
    if len(per_recording_condition) != 36 * 7 or set(per_recording_condition.values()) != {5}:
        raise ValueError("Expected exactly five windows per recording per sampling condition.")

    for filename, expected_rows, expected_folds in [
        ("lolo_fold_assignments_3class_corrected_1hz.csv", 144, 4),
        ("lofo_fold_assignments_3class.csv", 108, 3),
    ]:
        folds = read_csv(DATA / filename, {"recording_id", "fold", "partition"})
        if len(folds) != expected_rows:
            raise ValueError(f"{filename}: expected {expected_rows} rows, got {len(folds)}")
        if {int(r["fold"]) for r in folds} != set(range(1, expected_folds + 1)):
            raise ValueError(f"{filename}: unexpected fold identifiers.")
        for fold in range(1, expected_folds + 1):
            subset = [r for r in folds if int(r["fold"]) == fold]
            train = {r["recording_id"] for r in subset if r["partition"].lower() == "train"}
            test = {r["recording_id"] for r in subset if r["partition"].lower() == "test"}
            expected_train, expected_test = ((27, 9) if expected_folds == 4 else (24, 12))
            if len(train) != expected_train or len(test) != expected_test or train & test:
                raise ValueError(f"{filename}: invalid recording split in fold {fold}.")


def validate_experiment(folder: Path, prefix: str, folds_expected: int,
                        test_recordings: int, summary_name: str,
                        metrics_name: str, cm_name: str, pred_name: str) -> None:
    metrics = read_csv(folder / metrics_name, {
        "sampling_condition", "fold", "model", "macro_f1",
    })
    summary = read_csv(folder / summary_name, {
        "sampling_condition", "model", "macro_f1_mean", "macro_f1_sd",
    })
    cms = read_csv(folder / cm_name, {
        "sampling_condition", "fold", "model", "true_class",
        "predicted_class", "count",
    })
    preds = read_csv(folder / pred_name, {
        "sampling_condition", "fold", "model", "recording_id",
        "fault_class", "predicted_class",
    })

    expected_metric_rows = 7 * 4 * folds_expected
    expected_summary_rows = 7 * 4
    expected_prediction_rows = 7 * 4 * folds_expected * test_recordings
    expected_cm_rows = 7 * 4 * folds_expected * 9
    if len(metrics) != expected_metric_rows:
        raise ValueError(f"{prefix}: expected {expected_metric_rows} fold metrics, got {len(metrics)}")
    if len(summary) != expected_summary_rows:
        raise ValueError(f"{prefix}: expected {expected_summary_rows} summary rows, got {len(summary)}")
    if len(preds) != expected_prediction_rows:
        raise ValueError(f"{prefix}: expected {expected_prediction_rows} predictions, got {len(preds)}")
    if len(cms) != expected_cm_rows:
        raise ValueError(f"{prefix}: expected {expected_cm_rows} confusion-matrix cells, got {len(cms)}")

    metric_groups = defaultdict(list)
    for r in metrics:
        key = (r["sampling_condition"], r["model"])
        metric_groups[key].append(float(r["macro_f1"]))
        if r["sampling_condition"] not in CONDITIONS or r["model"] not in MODELS:
            raise ValueError(f"{prefix}: unexpected condition or model in fold metrics.")
    if set(metric_groups) != {(c, m) for c in CONDITIONS for m in MODELS}:
        raise ValueError(f"{prefix}: missing condition/model combinations.")

    summary_map = {(r["sampling_condition"], r["model"]): r for r in summary}
    if len(summary_map) != expected_summary_rows:
        raise ValueError(f"{prefix}: duplicate summary condition/model combinations.")
    for key, values in metric_groups.items():
        row = summary_map.get(key)
        if row is None:
            raise ValueError(f"{prefix}: missing summary for {key}.")
        close(row["macro_f1_mean"], statistics.mean(values), f"{prefix} {key} mean")
        close(row["macro_f1_sd"], statistics.stdev(values), f"{prefix} {key} sample SD")

    cm_groups = defaultdict(int)
    for r in cms:
        if r["true_class"] not in CLASSES or r["predicted_class"] not in CLASSES:
            raise ValueError(f"{prefix}: unexpected class in confusion matrices.")
        cm_groups[(r["sampling_condition"], r["fold"], r["model"])] += int(r["count"])
    expected_cm_groups = 7 * 4 * folds_expected
    if len(cm_groups) != expected_cm_groups or set(cm_groups.values()) != {test_recordings}:
        raise ValueError(f"{prefix}: confusion matrices do not sum to {test_recordings} per fold/model/condition.")

    pred_keys = set()
    for r in preds:
        if r["fault_class"] not in CLASSES or r["predicted_class"] not in CLASSES:
            raise ValueError(f"{prefix}: unexpected class in predictions.")
        key = (r["sampling_condition"], r["fold"], r["model"], r["recording_id"])
        if key in pred_keys:
            raise ValueError(f"{prefix}: duplicate recording prediction {key}.")
        pred_keys.add(key)
    if len(pred_keys) != expected_prediction_rows:
        raise ValueError(f"{prefix}: prediction keys are not unique.")


def main() -> int:
    try:
        validate_dataset()
        validate_experiment(
            LOLO, "LOLO", 4, 9,
            "model_condition_summary.csv", "model_fold_metrics.csv",
            "confusion_matrices.csv", "recording_predictions.csv",
        )
        validate_experiment(
            LOFO, "LOFO full-feature", 3, 12,
            "model_condition_summary.csv", "model_fold_metrics.csv",
            "confusion_matrices.csv", "recording_predictions.csv",
        )
        validate_experiment(
            ABL, "LOFO three-feature ablation", 3, 12,
            "ablation_condition_summary.csv", "ablation_fold_metrics.csv",
            "ablation_confusion_matrices.csv", "ablation_recording_predictions.csv",
        )
        print("PASS: dataset dimensions, recording-level fold separation, output schemas,")
        print("      expected row counts, confusion-matrix totals, unique predictions,")
        print("      and fold-to-summary macro-F1 means/sample SDs.")
        print("NOTE: this is a repository/results integrity check, not a full model rerun.")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
