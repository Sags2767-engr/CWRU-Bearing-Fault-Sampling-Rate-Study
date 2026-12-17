#!/usr/bin/env python
"""
Corrected three-class LOLO model experiments using the validated 1-Hz feature set.

Run from the project root:
    python code\20_run_corrected_three_class_models.py

Training is performed on window-level feature rows. Test-window probabilities are
averaged within each held-out recording, and metrics are calculated at recording
level so that each held-out recording contributes one prediction.
"""

from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = (
    ROOT / "data" / "processed" / "features_corrected_1hz" / "three_class"
)
FEATURE_FILE = DATA_DIR / "feature_dataset_3class_corrected_1hz.csv"
FOLD_FILE = DATA_DIR / "lolo_fold_assignments_3class_corrected_1hz.csv"

OUTPUT_DIR = ROOT / "results" / "corrected_three_class_1hz"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "model_fold_metrics.csv"
PREDICTIONS_FILE = OUTPUT_DIR / "recording_predictions.csv"
SUMMARY_FILE = OUTPUT_DIR / "model_condition_summary.csv"
CONFUSION_FILE = OUTPUT_DIR / "confusion_matrices.csv"

CLASSES = ["B", "IR", "OR"]
CONDITIONS = [
    "signals_12000",
    "signals_6000_aa",
    "signals_6000_noaa",
    "signals_4000_aa",
    "signals_4000_noaa",
    "signals_3000_aa",
    "signals_3000_noaa",
]
SEED = 42

FEATURE_COLUMNS = [
    "mean", "std", "variance", "rms", "peak", "peak_to_peak",
    "crest_factor", "skewness", "kurtosis", "spectral_centroid",
    "dominant_frequency", "spectral_bandwidth", "spectral_entropy",
    "band_power_0_250Hz", "relative_band_power_0_250Hz",
    "band_power_250_500Hz", "relative_band_power_250_500Hz",
    "band_power_500_750Hz", "relative_band_power_500_750Hz",
    "band_power_750_1000Hz", "relative_band_power_750_1000Hz",
    "band_power_1000_1250Hz", "relative_band_power_1000_1250Hz",
    "band_power_1250_1500Hz", "relative_band_power_1250_1500Hz",
]


def fail(message):
    raise ValueError(message)


def make_models():
    models = {
        "Logistic_Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=SEED,
            )),
        ]),
        "SVM_RBF": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=SEED,
            )),
        ]),
        "Random_Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            )),
        ]),
    }

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
    except ImportError:
        print("WARNING: xgboost is not installed; XGBoost will be skipped.")

    return models


def recording_level_predictions(test_rows, probabilities, class_names):
    """Average five window probability vectors to one vector per recording."""
    probability_columns = [f"prob_{c}" for c in class_names]
    frame = test_rows[["recording_id", "fault_class", "load", "fold"]].copy()
    for idx, column in enumerate(probability_columns):
        frame[column] = probabilities[:, idx]

    # Check that each held-out recording has one true class and one load.
    consistency = frame.groupby("recording_id").agg(
        class_count=("fault_class", "nunique"),
        load_count=("load", "nunique"),
        row_count=("fault_class", "size"),
    )
    if (consistency["class_count"] != 1).any():
        fail("A test recording has inconsistent true class labels.")
    if (consistency["load_count"] != 1).any():
        fail("A test recording has inconsistent load metadata.")
    if (consistency["row_count"] != 5).any():
        fail("A held-out recording does not have exactly five test windows.")

    aggregation = {
        "fault_class": "first",
        "load": "first",
        "fold": "first",
        **{column: "mean" for column in probability_columns},
    }
    result = frame.groupby("recording_id", as_index=False).agg(aggregation)
    prob_matrix = result[probability_columns].to_numpy()
    result["predicted_class"] = np.asarray(class_names)[np.argmax(prob_matrix, axis=1)]
    result["max_class_probability"] = np.max(prob_matrix, axis=1)
    return result


def main():
    print("=" * 72)
    print("CORRECTED THREE-CLASS MODELLING (1-HZ FEATURES)")
    print("=" * 72)

    if not FEATURE_FILE.exists():
        fail(f"Feature dataset not found: {FEATURE_FILE}")
    if not FOLD_FILE.exists():
        fail(f"Corrected fold file not found: {FOLD_FILE}")

    data = pd.read_csv(FEATURE_FILE)
    folds = pd.read_csv(FOLD_FILE)

    required_data = {
        "recording_id", "fault_class", "load", "sampling_condition", "window_id",
        *FEATURE_COLUMNS,
    }
    required_folds = {
        "recording_id", "fault_class", "load", "fold", "partition", "held_out_load",
    }
    missing_data = sorted(required_data - set(data.columns))
    missing_folds = sorted(required_folds - set(folds.columns))
    if missing_data:
        fail(f"Feature dataset is missing columns: {missing_data}")
    if missing_folds:
        fail(f"Fold file is missing columns: {missing_folds}")

    data["fault_class"] = data["fault_class"].astype(str).str.strip()
    folds["fault_class"] = folds["fault_class"].astype(str).str.strip()
    data["sampling_condition"] = data["sampling_condition"].astype(str).str.strip()
    folds["partition"] = folds["partition"].astype(str).str.strip().str.lower()

    data = data[data["fault_class"].isin(CLASSES)].copy()
    if set(data["sampling_condition"].unique()) != set(CONDITIONS):
        fail("The feature dataset does not contain exactly the seven expected conditions.")
    if data["recording_id"].nunique() != 36 or len(data) != 1260:
        fail(f"Unexpected corrected dataset dimensions: {data.shape}")

    X_all = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if X_all.isna().any().any() or not np.isfinite(X_all.to_numpy()).all():
        fail("Model features contain missing or non-finite values.")
    data[FEATURE_COLUMNS] = X_all

    # Confirm folds refer to exactly the same recordings and metadata.
    data_meta = data[["recording_id", "fault_class", "load"]].drop_duplicates()
    fold_meta = folds[["recording_id", "fault_class", "load"]].drop_duplicates()
    if data_meta["recording_id"].nunique() != 36:
        fail("Feature dataset has unexpected recording metadata duplicates.")
    if fold_meta["recording_id"].nunique() != 36:
        fail("Fold file does not contain exactly 36 unique recordings.")
    check = data_meta.merge(
        fold_meta,
        on="recording_id",
        how="outer",
        suffixes=("_data", "_fold"),
        indicator=True,
    )
    if not (check["_merge"] == "both").all():
        fail("Feature and fold recording IDs do not match.")
    if not (check["fault_class_data"] == check["fault_class_fold"]).all():
        fail("Feature and fold class labels do not match.")
    if not (check["load_data"].astype(str) == check["load_fold"].astype(str)).all():
        fail("Feature and fold load metadata do not match.")

    # Each fold must hold out exactly one load, with 3 recordings per class.
    for fold_no in [1, 2, 3, 4]:
        f = folds[folds["fold"] == fold_no]
        train_ids = set(f.loc[f["partition"] == "train", "recording_id"])
        test_ids = set(f.loc[f["partition"] == "test", "recording_id"])
        if len(train_ids) != 27 or len(test_ids) != 9 or train_ids & test_ids:
            fail(f"Fold {fold_no} has invalid train/test recording assignment.")
        test_meta = f[f["partition"] == "test"]
        counts = test_meta.groupby("fault_class")["recording_id"].nunique().to_dict()
        if counts != {"B": 3, "IR": 3, "OR": 3}:
            fail(f"Fold {fold_no} test class counts are incorrect: {counts}")
        loads = set(test_meta["load"].astype(str))
        held = set(test_meta["held_out_load"].astype(str))
        if len(loads) != 1 or loads != held:
            fail(f"Fold {fold_no} does not hold out exactly one load.")

    models = make_models()
    if not models:
        fail("No models are available.")

    encoder = LabelEncoder()
    encoder.fit(CLASSES)
    class_names = list(encoder.classes_)

    fold_results = []
    prediction_results = []
    confusion_results = []

    print(f"Dataset: {data.shape[0]} windows, {data['recording_id'].nunique()} recordings")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Conditions: {len(CONDITIONS)}")
    print(f"Models: {', '.join(models.keys())}")
    print("Evaluation unit: recording (mean of five test-window probabilities)")
    print("")

    total_runs = len(CONDITIONS) * len(models) * 4
    run_number = 0

    for condition in CONDITIONS:
        condition_data = data[data["sampling_condition"] == condition].copy()

        for fold_no in [1, 2, 3, 4]:
            fold = folds[folds["fold"] == fold_no]
            train_ids = set(fold.loc[fold["partition"] == "train", "recording_id"])
            test_ids = set(fold.loc[fold["partition"] == "test", "recording_id"])

            train = condition_data[condition_data["recording_id"].isin(train_ids)].copy()
            test = condition_data[condition_data["recording_id"].isin(test_ids)].copy()

            if train["recording_id"].nunique() != 27 or test["recording_id"].nunique() != 9:
                fail(f"Condition {condition}, fold {fold_no}: wrong recording counts.")
            if set(train["recording_id"]) & set(test["recording_id"]):
                fail(f"Condition {condition}, fold {fold_no}: recording leakage detected.")
            if len(train) != 135 or len(test) != 45:
                fail(
                    f"Condition {condition}, fold {fold_no}: expected 135 train and "
                    f"45 test windows; got {len(train)} and {len(test)}."
                )

            # Fold number belongs to the fold assignment table, not the feature CSV.
            # Attach it to the held-out rows before recording-level aggregation.
            test = test.copy()
            test["fold"] = fold_no

            X_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
            y_train = encoder.transform(train["fault_class"])
            X_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)

            for model_name, estimator in models.items():
                run_number += 1
                print(
                    f"[{run_number}/{total_runs}] {condition} | Fold {fold_no} | {model_name}",
                    flush=True,
                )

                model = clone(estimator)
                start_train = time.perf_counter()
                model.fit(X_train, y_train)
                training_seconds = time.perf_counter() - start_train

                start_inference = time.perf_counter()
                window_probabilities = model.predict_proba(X_test)
                inference_seconds = time.perf_counter() - start_inference

                # Ensure probability columns are in the fixed encoded class order.
                fitted_classifier = model.named_steps["model"]
                fitted_classes = fitted_classifier.classes_
                if not np.array_equal(fitted_classes, np.array([0, 1, 2])):
                    reordered = np.zeros_like(window_probabilities)
                    for old_idx, class_value in enumerate(fitted_classes):
                        new_idx = int(class_value)
                        reordered[:, new_idx] = window_probabilities[:, old_idx]
                    window_probabilities = reordered

                rec_pred = recording_level_predictions(test, window_probabilities, class_names)
                y_true = rec_pred["fault_class"].to_numpy()
                y_pred = rec_pred["predicted_class"].to_numpy()

                macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
                bal_acc = balanced_accuracy_score(y_true, y_pred)
                accuracy = accuracy_score(y_true, y_pred)
                recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)

                held_out_load = str(test["load"].iloc[0])
                fold_results.append({
                    "sampling_condition": condition,
                    "fold": fold_no,
                    "held_out_load": held_out_load,
                    "model": model_name,
                    "n_train_recordings": train["recording_id"].nunique(),
                    "n_test_recordings": test["recording_id"].nunique(),
                    "n_train_windows": len(train),
                    "n_test_windows": len(test),
                    "accuracy": accuracy,
                    "balanced_accuracy": bal_acc,
                    "macro_f1": macro_f1,
                    "recall_B": recalls[0],
                    "recall_IR": recalls[1],
                    "recall_OR": recalls[2],
                    "training_time_seconds": training_seconds,
                    "inference_time_seconds_45_windows": inference_seconds,
                    "inference_time_ms_per_window": inference_seconds / len(test) * 1000,
                })

                rec_pred["sampling_condition"] = condition
                rec_pred["model"] = model_name
                rec_pred["held_out_load"] = held_out_load
                prediction_results.append(rec_pred)

                cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
                for true_idx, true_class in enumerate(CLASSES):
                    for pred_idx, pred_class in enumerate(CLASSES):
                        confusion_results.append({
                            "sampling_condition": condition,
                            "fold": fold_no,
                            "model": model_name,
                            "true_class": true_class,
                            "predicted_class": pred_class,
                            "count": int(cm[true_idx, pred_idx]),
                        })

    results_df = pd.DataFrame(fold_results)
    predictions_df = pd.concat(prediction_results, ignore_index=True)
    confusion_df = pd.DataFrame(confusion_results)

    summary_df = (
        results_df.groupby(["sampling_condition", "model"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            accuracy_mean=("accuracy", "mean"),
            training_time_mean_seconds=("training_time_seconds", "mean"),
            inference_time_mean_ms_per_window=("inference_time_ms_per_window", "mean"),
        )
    )

    results_df.to_csv(RESULTS_FILE, index=False)
    predictions_df.to_csv(PREDICTIONS_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)
    confusion_df.to_csv(CONFUSION_FILE, index=False)

    print("\n" + "=" * 72)
    print("MODELLING COMPLETED")
    print("=" * 72)
    print(f"Completed evaluations: {len(results_df)}")
    print(f"Expected evaluations:  {len(CONDITIONS) * len(models) * 4}")
    print(f"Recording predictions: {len(predictions_df)}")
    print("\nMean macro-F1 by condition and model:")
    print(
        summary_df.pivot(
            index="sampling_condition", columns="model", values="macro_f1_mean"
        ).round(4).to_string()
    )
    print("\nSaved:")
    print(RESULTS_FILE)
    print(PREDICTIONS_FILE)
    print(SUMMARY_FILE)
    print(CONFUSION_FILE)
    print("\nIMPORTANT: These are within-dataset unseen-load results, not unseen-bearing validation.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nMODELLING FAILED")
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)