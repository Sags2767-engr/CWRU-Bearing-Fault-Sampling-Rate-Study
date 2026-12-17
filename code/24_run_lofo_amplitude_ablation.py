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
DATA_DIR = ROOT / "data" / "processed" / "features_corrected_1hz" / "three_class"

FEATURE_FILE = DATA_DIR / "feature_dataset_3class_corrected_1hz.csv"
FOLD_FILE = DATA_DIR / "lofo_fold_assignments_3class.csv"

OUTPUT_DIR = ROOT / "results" / "lofo_amplitude_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    "crest_factor",
    "skewness",
    "kurtosis",
    "spectral_centroid",
    "dominant_frequency",
    "spectral_bandwidth",
    "spectral_entropy",
    "relative_band_power_0_250Hz",
    "relative_band_power_250_500Hz",
    "relative_band_power_500_750Hz",
    "relative_band_power_750_1000Hz",
    "relative_band_power_1000_1250Hz",
    "relative_band_power_1250_1500Hz",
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
        print("WARNING: XGBoost is not installed; it will be skipped.")

    return models


def main():
    print("=" * 72)
    print("LOFO THREE-DESCRIPTOR STATISTICAL ABLATION")
    print("=" * 72)

    if not FEATURE_FILE.exists():
        fail(f"Feature dataset not found: {FEATURE_FILE}")
    if not FOLD_FILE.exists():
        fail(f"LOFO fold file not found: {FOLD_FILE}")

    data = pd.read_csv(FEATURE_FILE)
    folds = pd.read_csv(FOLD_FILE)

    required_data = {
        "recording_id", "fault_class", "load", "sampling_condition",
        *FEATURE_COLUMNS,
    }
    required_folds = {
        "recording_id", "fault_class", "load",
        "fold", "held_out_group", "partition",
    }

    missing_data = sorted(required_data - set(data.columns))
    missing_folds = sorted(required_folds - set(folds.columns))

    if missing_data:
        fail(f"Missing feature columns: {missing_data}")
    if missing_folds:
        fail(f"Missing fold columns: {missing_folds}")

    data["fault_class"] = data["fault_class"].astype(str).str.strip()
    data["sampling_condition"] = data["sampling_condition"].astype(str).str.strip()
    folds["fault_class"] = folds["fault_class"].astype(str).str.strip()
    folds["partition"] = folds["partition"].astype(str).str.strip().str.lower()

    data = data[data["fault_class"].isin(CLASSES)].copy()

    if len(data) != 1260 or data["recording_id"].nunique() != 36:
        fail(f"Unexpected feature dataset dimensions: {data.shape}")

    if set(data["sampling_condition"].unique()) != set(CONDITIONS):
        fail("Unexpected sampling conditions.")

    X_all = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if X_all.isna().any().any() or not np.isfinite(X_all.to_numpy()).all():
        fail("Selected features contain missing or non-finite values.")

    data[FEATURE_COLUMNS] = X_all

    # Verify recording metadata independently of the repeated fold rows.
    data_meta = data[
        ["recording_id", "fault_class", "load"]
    ].drop_duplicates()

    fold_meta = folds[
        ["recording_id", "fault_class", "load"]
    ].drop_duplicates()

    check = data_meta.merge(
        fold_meta,
        on="recording_id",
        how="outer",
        suffixes=("_data", "_fold"),
        indicator=True,
    )

    if not (check["_merge"] == "both").all():
        fail("Feature and LOFO recording IDs do not match.")

    if not (check["fault_class_data"] == check["fault_class_fold"]).all():
        fail("Fault-class metadata mismatch.")

    if not (
        check["load_data"].astype(str) == check["load_fold"].astype(str)
    ).all():
        fail("Load metadata mismatch.")

    # Validate the three leave-one-fault-size-group-out folds.
    for fold_no in [1, 2, 3]:
        f = folds[folds["fold"] == fold_no]

        if f["recording_id"].nunique() != 36:
            fail(f"Fold {fold_no} does not contain 36 recordings.")

        train_ids = set(f.loc[f["partition"] == "train", "recording_id"])
        test_ids = set(f.loc[f["partition"] == "test", "recording_id"])

        if len(train_ids) != 24 or len(test_ids) != 12:
            fail(f"Fold {fold_no}: expected 24 train and 12 test recordings.")

        if train_ids & test_ids:
            fail(f"Fold {fold_no}: recording leakage detected.")

        test_meta = f[f["partition"] == "test"]

        counts = test_meta.groupby("fault_class")["recording_id"].nunique().to_dict()
        if counts != {"B": 4, "IR": 4, "OR": 4}:
            fail(f"Fold {fold_no}: incorrect test class counts: {counts}")

        held_groups = set(test_meta["group"].astype(str)) if "group" in test_meta.columns else set()
        declared_groups = set(test_meta["held_out_group"].astype(str))

        if len(declared_groups) != 1:
            fail(f"Fold {fold_no}: inconsistent held-out group.")

        if held_groups and held_groups != declared_groups:
            fail(f"Fold {fold_no}: held-out group does not match test recordings.")

        if len(f[f["partition"] == "train"]["recording_id"].unique()) != 24:
            fail(f"Fold {fold_no}: incorrect training recording count.")

    models = make_models()
    if not models:
        fail("No models available.")

    encoder = LabelEncoder()
    encoder.fit(CLASSES)
    class_names = list(encoder.classes_)

    fold_results = []
    prediction_results = []
    confusion_results = []

    total_runs = len(CONDITIONS) * len(models) * 3
    run_number = 0

    print(f"Dataset: {len(data)} windows, 36 recordings")
    print(f"Features retained: {len(FEATURE_COLUMNS)}")
    print(f"Models: {', '.join(models.keys())}")
    print(f"Conditions: {len(CONDITIONS)}")
    print("Evaluation: recording-level, mean of five window probabilities")
    print("")

    for condition in CONDITIONS:
        condition_data = data[data["sampling_condition"] == condition].copy()

        for fold_no in [1, 2, 3]:
            fold = folds[folds["fold"] == fold_no]

            train_ids = set(fold.loc[fold["partition"] == "train", "recording_id"])
            test_ids = set(fold.loc[fold["partition"] == "test", "recording_id"])

            train = condition_data[condition_data["recording_id"].isin(train_ids)].copy()
            test = condition_data[condition_data["recording_id"].isin(test_ids)].copy()

            if train["recording_id"].nunique() != 24:
                fail(f"{condition}, fold {fold_no}: incorrect training recordings.")

            if test["recording_id"].nunique() != 12:
                fail(f"{condition}, fold {fold_no}: incorrect test recordings.")

            if len(train) != 120 or len(test) != 60:
                fail(f"{condition}, fold {fold_no}: expected 120 train and 60 test windows.")

            if set(train["recording_id"]) & set(test["recording_id"]):
                fail(f"{condition}, fold {fold_no}: leakage detected.")

            X_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
            y_train = encoder.transform(train["fault_class"])
            X_test = test[FEATURE_COLUMNS].to_numpy(dtype=float)

            for model_name, estimator in models.items():
                run_number += 1
                print(
                    f"[{run_number}/{total_runs}] {condition} | "
                    f"Fold {fold_no} | {model_name}",
                    flush=True,
                )

                model = clone(estimator)

                start = time.perf_counter()
                model.fit(X_train, y_train)
                training_seconds = time.perf_counter() - start

                start = time.perf_counter()
                window_probabilities = model.predict_proba(X_test)
                inference_seconds = time.perf_counter() - start

                fitted_classes = model.named_steps["model"].classes_

                if not np.array_equal(fitted_classes, np.array([0, 1, 2])):
                    reordered = np.zeros_like(window_probabilities)
                    for old_idx, class_value in enumerate(fitted_classes):
                        reordered[:, int(class_value)] = window_probabilities[:, old_idx]
                    window_probabilities = reordered

                # Aggregate five windows into one recording prediction.
                frame = test[["recording_id", "fault_class", "load"]].copy()

                for idx, class_name in enumerate(class_names):
                    frame[f"prob_{class_name}"] = window_probabilities[:, idx]

                consistency = frame.groupby("recording_id").agg(
                    rows=("fault_class", "size"),
                    classes=("fault_class", "nunique"),
                    loads=("load", "nunique"),
                )

                if (
                    (consistency["rows"] != 5).any()
                    or (consistency["classes"] != 1).any()
                    or (consistency["loads"] != 1).any()
                ):
                    fail("Invalid test-window grouping.")

                aggregation = {
                    "fault_class": "first",
                    "load": "first",
                    **{f"prob_{c}": "mean" for c in class_names},
                }

                rec_pred = frame.groupby(
                    "recording_id", as_index=False
                ).agg(aggregation)

                probability_columns = [f"prob_{c}" for c in class_names]
                probability_matrix = rec_pred[probability_columns].to_numpy()

                rec_pred["predicted_class"] = np.asarray(class_names)[
                    np.argmax(probability_matrix, axis=1)
                ]

                rec_pred["fold"] = fold_no
                rec_pred["held_out_group"] = str(
                    fold["held_out_group"].iloc[0]
                )
                rec_pred["sampling_condition"] = condition
                rec_pred["model"] = model_name

                y_true = rec_pred["fault_class"].to_numpy()
                y_pred = rec_pred["predicted_class"].to_numpy()

                recalls = recall_score(
                    y_true, y_pred, labels=CLASSES,
                    average=None, zero_division=0,
                )

                fold_results.append({
                    "sampling_condition": condition,
                    "fold": fold_no,
                    "held_out_group": str(fold["held_out_group"].iloc[0]),
                    "model": model_name,
                    "n_train_recordings": 24,
                    "n_test_recordings": 12,
                    "n_train_windows": 120,
                    "n_test_windows": 60,
                    "accuracy": accuracy_score(y_true, y_pred),
                    "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                    "macro_f1": f1_score(
                        y_true, y_pred, labels=CLASSES,
                        average="macro", zero_division=0,
                    ),
                    "recall_B": recalls[0],
                    "recall_IR": recalls[1],
                    "recall_OR": recalls[2],
                    "training_time_seconds": training_seconds,
                    "inference_time_seconds_60_windows": inference_seconds,
                })

                prediction_results.append(rec_pred)

                cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

                for i, true_class in enumerate(CLASSES):
                    for j, predicted_class in enumerate(CLASSES):
                        confusion_results.append({
                            "sampling_condition": condition,
                            "fold": fold_no,
                            "held_out_group": str(fold["held_out_group"].iloc[0]),
                            "model": model_name,
                            "true_class": true_class,
                            "predicted_class": predicted_class,
                            "count": int(cm[i, j]),
                        })

    results_df = pd.DataFrame(fold_results)
    predictions_df = pd.concat(prediction_results, ignore_index=True)
    confusion_df = pd.DataFrame(confusion_results)

    summary_df = results_df.groupby(
        ["sampling_condition", "model"], as_index=False
    ).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        accuracy_mean=("accuracy", "mean"),
        recall_B_mean=("recall_B", "mean"),
        recall_IR_mean=("recall_IR", "mean"),
        recall_OR_mean=("recall_OR", "mean"),
    )

    results_df.to_csv(OUTPUT_DIR / "ablation_fold_metrics.csv", index=False)
    predictions_df.to_csv(OUTPUT_DIR / "ablation_recording_predictions.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "ablation_condition_summary.csv", index=False)
    confusion_df.to_csv(OUTPUT_DIR / "ablation_confusion_matrices.csv", index=False)

    print("\n" + "=" * 72)
    print("THREE-DESCRIPTOR STATISTICAL ABLATION COMPLETED")
    print("=" * 72)
    print("Completed evaluations:", len(results_df))
    print("Expected evaluations:", total_runs)
    print("Recording predictions:", len(predictions_df))
    print("\nMean macro-F1:")
    print(
        summary_df.pivot(
            index="sampling_condition",
            columns="model",
            values="macro_f1_mean",
        ).round(4).to_string()
    )
    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nABLATION FAILED")
        print(f"{type(exc).__name__}: {exc}")
        sys.exit(1)
