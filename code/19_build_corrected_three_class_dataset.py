#!/usr/bin/env python
"""
Build and validate the corrected three-class (B, IR, OR) dataset using the
1-Hz corrected feature extraction output and the existing LOLO fold assignments.

Run from the project root:
    python code\19_build_corrected_three_class_dataset.py

This script writes to a NEW folder and does not overwrite the original dataset.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data" / "processed" / "features_corrected_1hz"
    / "feature_dataset_corrected_1hz.csv"
)
FOLD_FILE = (
    ROOT / "data" / "processed" / "features" / "three_class"
    / "lolo_fold_assignments_3class.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "features_corrected_1hz"
    / "three_class"
)
OUTPUT_FEATURE_FILE = OUTPUT_DIR / "feature_dataset_3class_corrected_1hz.csv"
OUTPUT_FOLD_FILE = OUTPUT_DIR / "lolo_fold_assignments_3class_corrected_1hz.csv"
REPORT_FILE = OUTPUT_DIR / "dataset_build_validation.txt"

EXPECTED_CLASSES = {"B", "IR", "OR"}
EXPECTED_CONDITIONS = {
    "signals_12000",
    "signals_6000_aa",
    "signals_6000_noaa",
    "signals_4000_aa",
    "signals_4000_noaa",
    "signals_3000_aa",
    "signals_3000_noaa",
}
EXPECTED_FOLDS = {1, 2, 3, 4}


def stop(message):
    raise ValueError(message)


def find_column(df, candidates, description):
    for name in candidates:
        if name in df.columns:
            return name
    stop(
        f"Could not find {description}. Tried columns: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def normalise_text(series):
    return series.astype(str).str.strip()


def main():
    print("=" * 72)
    print("BUILD CORRECTED THREE-CLASS DATASET (1-HZ FEATURES)")
    print("=" * 72)

    if not FEATURE_FILE.exists():
        stop(f"Corrected feature file not found:\n{FEATURE_FILE}")
    if not FOLD_FILE.exists():
        stop(f"LOLO fold assignment file not found:\n{FOLD_FILE}")

    features = pd.read_csv(FEATURE_FILE)
    folds = pd.read_csv(FOLD_FILE)

    print(f"Feature input: {FEATURE_FILE}")
    print(f"Fold input:    {FOLD_FILE}")
    print(f"Loaded features: {features.shape}")
    print(f"Loaded folds:    {folds.shape}")

    # Identify metadata columns while preserving the original column names.
    rec_col = find_column(features, ["recording_id"], "recording ID in features")
    class_col = find_column(features, ["fault_class", "class", "label"], "class in features")
    condition_col = find_column(
        features, ["sampling_condition", "condition"], "sampling condition"
    )
    window_col = find_column(
        features, ["window", "window_id", "window_index"], "window identifier"
    )

    fold_rec_col = find_column(folds, ["recording_id"], "recording ID in folds")
    fold_class_col = find_column(
        folds, ["fault_class", "class", "label"], "class in folds"
    )
    fold_number_col = find_column(folds, ["fold"], "fold number")
    partition_col = find_column(folds, ["partition"], "train/test partition")
    heldout_col = find_column(
        folds, ["held_out_load", "heldout_load"], "held-out load"
    )
    load_feature_col = find_column(features, ["load"], "load in features")
    load_fold_col = find_column(folds, ["load"], "load in fold assignments")

    # Keep only the three fault classes. Normal recordings are excluded.
    features[class_col] = normalise_text(features[class_col])
    folds[fold_class_col] = normalise_text(folds[fold_class_col])

    features_3 = features[features[class_col].isin(EXPECTED_CLASSES)].copy()
    folds_3 = folds[folds[fold_class_col].isin(EXPECTED_CLASSES)].copy()

    if features_3.empty:
        stop("No B, IR, or OR rows were found in the corrected feature file.")

    # Class/recording-level checks.
    class_recordings = (
        features_3[[rec_col, class_col]]
        .drop_duplicates()
        .groupby(class_col)[rec_col]
        .nunique()
        .to_dict()
    )
    print(f"Unique recordings by class: {class_recordings}")
    if set(class_recordings) != EXPECTED_CLASSES:
        stop(f"Expected exactly classes {EXPECTED_CLASSES}; found {set(class_recordings)}")
    if any(class_recordings.get(c, 0) != 12 for c in EXPECTED_CLASSES):
        stop(f"Expected 12 recordings per class; found {class_recordings}")

    n_recordings = features_3[rec_col].nunique()
    if n_recordings != 36:
        stop(f"Expected 36 fault recordings; found {n_recordings}")

    # Each recording must have all seven conditions and five one-second windows.
    condition_values = set(features_3[condition_col].dropna().astype(str).unique())
    if condition_values != EXPECTED_CONDITIONS:
        stop(
            "Sampling-condition mismatch.\n"
            f"Expected: {sorted(EXPECTED_CONDITIONS)}\n"
            f"Found:    {sorted(condition_values)}"
        )

    group_sizes = features_3.groupby([rec_col, condition_col]).size()
    if len(group_sizes) != 36 * 7:
        stop(f"Expected 252 recording-condition groups; found {len(group_sizes)}")
    bad_group_sizes = group_sizes[group_sizes != 5]
    if not bad_group_sizes.empty:
        stop(
            "Every recording-condition group must contain exactly 5 windows. "
            f"Bad groups: {bad_group_sizes.head(10).to_dict()}"
        )

    # Validate window duration where start/end metadata is available.
    start_col = next((c for c in ["window_start", "start_time", "window_start_seconds"] if c in features_3.columns), None)
    end_col = next((c for c in ["window_end", "end_time", "window_end_seconds"] if c in features_3.columns), None)
    duration_col = next((c for c in ["window_duration_seconds", "duration_seconds"] if c in features_3.columns), None)

    if duration_col:
        durations = pd.to_numeric(features_3[duration_col], errors="coerce")
        if durations.isna().any() or not np.allclose(durations, 1.0):
            stop(f"Window duration column {duration_col} is not entirely 1 second.")
    elif start_col and end_col:
        starts = pd.to_numeric(features_3[start_col], errors="coerce")
        ends = pd.to_numeric(features_3[end_col], errors="coerce")
        durations = ends - starts
        if durations.isna().any() or not np.allclose(durations, 1.0):
            stop("Not all windows have a duration of exactly 1 second.")
    else:
        print("NOTE: No explicit window-duration column found; relying on the validated 1-second extraction output.")

    # Identify exactly 25 numeric model features. Metadata fields are excluded.
    metadata_names = {
        rec_col, class_col, condition_col, window_col,
        "filename", "fault_size", "load", "rpm", "sampling_rate",
        "original_sampling_rate", "n_samples", "window_start", "window_end",
        "start_time", "end_time", "window_start_seconds", "window_end_seconds",
        "window_duration_seconds", "duration_seconds", "source_file",
    }
    metadata_names.update(
        c for c in features_3.columns
        if c.lower() in {"fold", "partition", "held_out_load", "heldout_load"}
    )
    numeric_columns = features_3.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [c for c in numeric_columns if c not in metadata_names]

    if len(feature_columns) != 25:
        stop(
            f"Expected 25 numeric model features, identified {len(feature_columns)}:\n"
            f"{feature_columns}\n"
            "If metadata is being mistaken for a feature, update metadata_names."
        )

    model_values = features_3[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(model_values).all():
        missing = features_3[feature_columns].isna().sum()
        infinite = np.isinf(model_values).sum()
        stop(
            "Model feature matrix contains missing or infinite values.\n"
            f"Missing by feature: {missing[missing > 0].to_dict()}\n"
            f"Infinite values: {infinite}"
        )

    # Ensure each recording has a single, consistent class and load.
    for col in [class_col, load_feature_col]:
        counts = features_3.groupby(rec_col)[col].nunique(dropna=False)
        if (counts != 1).any():
            stop(f"Recording metadata is inconsistent for column {col}: {counts[counts != 1].to_dict()}")

    # Fold assignment checks.
    fold_recordings = set(folds_3[fold_rec_col].astype(str))
    feature_recordings = set(features_3[rec_col].astype(str))
    if feature_recordings != fold_recordings:
        stop(
            "Recording IDs do not match between corrected features and LOLO folds.\n"
            f"Only in features: {sorted(feature_recordings - fold_recordings)}\n"
            f"Only in folds:    {sorted(fold_recordings - feature_recordings)}"
        )

    folds_3[fold_number_col] = pd.to_numeric(folds_3[fold_number_col], errors="raise").astype(int)
    if set(folds_3[fold_number_col].unique()) != EXPECTED_FOLDS:
        stop(f"Expected folds {EXPECTED_FOLDS}; found {sorted(folds_3[fold_number_col].unique())}")

    folds_3[partition_col] = normalise_text(folds_3[partition_col]).str.lower()
    if not set(folds_3[partition_col].unique()).issubset({"train", "test"}):
        stop(f"Unexpected partition values: {folds_3[partition_col].unique().tolist()}")

    duplicate_assignments = folds_3.duplicated([fold_rec_col, fold_number_col, partition_col])
    if duplicate_assignments.any():
        stop(f"Duplicate recording/fold/partition assignments: {int(duplicate_assignments.sum())}")

    for fold_number in sorted(EXPECTED_FOLDS):
        fold_part = folds_3[folds_3[fold_number_col] == fold_number]
        if fold_part[fold_rec_col].nunique() != 36:
            stop(f"Fold {fold_number} does not contain all 36 recordings.")
        test = fold_part[fold_part[partition_col] == "test"]
        train = fold_part[fold_part[partition_col] == "train"]

        if test[fold_rec_col].nunique() != 9 or train[fold_rec_col].nunique() != 27:
            stop(
                f"Fold {fold_number}: expected 27 train and 9 test recordings; "
                f"found {train[fold_rec_col].nunique()} train and {test[fold_rec_col].nunique()} test."
            )

        test_class_counts = test.groupby(fold_class_col)[fold_rec_col].nunique().to_dict()
        if test_class_counts != {"B": 3, "IR": 3, "OR": 3}:
            stop(f"Fold {fold_number} test class distribution is wrong: {test_class_counts}")

        test_loads = set(test[load_fold_col].astype(str))
        heldout_loads = set(test[heldout_col].astype(str))
        if len(test_loads) != 1 or len(heldout_loads) != 1 or test_loads != heldout_loads:
            stop(
                f"Fold {fold_number} test recordings do not all match one held-out load. "
                f"Test loads={test_loads}; held-out values={heldout_loads}"
            )

        train_test_overlap = set(train[fold_rec_col].astype(str)) & set(test[fold_rec_col].astype(str))
        if train_test_overlap:
            stop(f"Fold {fold_number} has train/test recording overlap: {sorted(train_test_overlap)}")

    # Confirm recording-level class/load metadata agrees between the two sources.
    # Rename columns before merging so shared names cannot be silently suffixed.
    feature_meta = (
        features_3[[rec_col, class_col, load_feature_col]]
        .drop_duplicates()
        .copy()
        .rename(columns={
            rec_col: "_recording_id_feature",
            class_col: "_class_feature",
            load_feature_col: "_load_feature",
        })
    )
    fold_meta = (
        folds_3[[fold_rec_col, fold_class_col, load_fold_col]]
        .drop_duplicates()
        .copy()
        .rename(columns={
            fold_rec_col: "_recording_id_fold",
            fold_class_col: "_class_fold",
            load_fold_col: "_load_fold",
        })
    )

    for col in ["_recording_id_feature", "_class_feature", "_load_feature"]:
        feature_meta[col] = feature_meta[col].astype(str).str.strip()
    for col in ["_recording_id_fold", "_class_fold", "_load_fold"]:
        fold_meta[col] = fold_meta[col].astype(str).str.strip()

    merged_meta = feature_meta.merge(
        fold_meta,
        left_on="_recording_id_feature",
        right_on="_recording_id_fold",
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if not (merged_meta["_merge"] == "both").all():
        stop("Recording metadata merge failed between feature data and fold assignments.")
    if not (merged_meta["_class_feature"] == merged_meta["_class_fold"]).all():
        stop("Class labels disagree between feature data and fold assignments.")
    if not (merged_meta["_load_feature"] == merged_meta["_load_fold"]).all():
        stop("Load values disagree between feature data and fold assignments.")

    # Deterministic output order.
    sort_columns = [rec_col, condition_col, window_col]
    features_3 = features_3.sort_values(sort_columns).reset_index(drop=True)
    folds_3 = folds_3.sort_values([fold_number_col, partition_col, fold_rec_col]).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    features_3.to_csv(OUTPUT_FEATURE_FILE, index=False)
    folds_3.to_csv(OUTPUT_FOLD_FILE, index=False)

    class_rows = features_3[class_col].value_counts().to_dict()
    condition_rows = features_3[condition_col].value_counts().to_dict()
    report_lines = [
        "CORRECTED THREE-CLASS DATASET VALIDATION REPORT",
        "=" * 55,
        f"Feature source: {FEATURE_FILE}",
        f"Fold source: {FOLD_FILE}",
        f"Output feature file: {OUTPUT_FEATURE_FILE}",
        f"Output fold file: {OUTPUT_FOLD_FILE}",
        "",
        f"Feature dataset shape: {features_3.shape}",
        f"Unique recordings: {n_recordings}",
        f"Rows by class: {class_rows}",
        f"Rows by sampling condition: {condition_rows}",
        f"Number of model features: {len(feature_columns)}",
        f"Model feature columns: {feature_columns}",
        f"Missing model feature values: {int(features_3[feature_columns].isna().sum().sum())}",
        f"Infinite model feature values: {int(np.isinf(features_3[feature_columns].to_numpy(dtype=float)).sum())}",
        f"Fold assignment rows: {len(folds_3)}",
        f"Unique fold recordings: {folds_3[fold_rec_col].nunique()}",
        "Class counts per fold test set: B=3, IR=3, OR=3",
        "Train/test recording overlap: none",
        "Feature/fold recording IDs: exact match",
        "Feature/fold class and load metadata: match",
        "",
        "VALIDATION STATUS: PASSED",
    ]
    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nVALIDATION PASSED")
    print(f"Three-class feature dataset: {features_3.shape}")
    print(f"Recordings: {n_recordings}")
    print(f"Rows by class: {class_rows}")
    print(f"Rows by condition: {condition_rows}")
    print(f"Model features: {len(feature_columns)}")
    print(f"Fold rows: {len(folds_3)}")
    print("\nSaved files:")
    print(OUTPUT_FEATURE_FILE)
    print(OUTPUT_FOLD_FILE)
    print(REPORT_FILE)
    print("\nNext step: send the complete PowerShell output for review.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nBUILD FAILED")
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)