
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT
    / "data"
    / "processed"
    / "features_corrected_1hz"
    / "three_class"
    / "feature_dataset_3class_corrected_1hz.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "features_corrected_1hz"
    / "three_class"
)

OUTPUT_FILE = OUTPUT_DIR / "lofo_fold_assignments_3class.csv"


def fail(message):
    raise ValueError(message)


def main():
    if not DATA_FILE.exists():
        fail(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    required = {"recording_id", "fault_class", "load"}
    if not required.issubset(df.columns):
        fail(f"Missing columns: {required - set(df.columns)}")

    # Extract the fault-size group from the directory
    # immediately following the fault-class directory.
    def extract_group(recording_id, fault_class):
        parts = Path(recording_id.replace("\\", "/")).parts

        try:
            class_index = parts.index(fault_class)
            return parts[class_index + 1]
        except (ValueError, IndexError):
            fail(f"Cannot extract group: {recording_id}")

    df["group"] = [
        extract_group(recording_id, fault_class)
        for recording_id, fault_class
        in zip(df["recording_id"], df["fault_class"])
    ]

    # Confirm one consistent class, group and load per recording.
    consistency = df.groupby("recording_id").agg(
        class_count=("fault_class", "nunique"),
        group_count=("group", "nunique"),
        load_count=("load", "nunique"),
    )

    if (consistency[["class_count", "group_count", "load_count"]] != 1).any().any():
        fail("Recording metadata is inconsistent.")

    recordings = df[
        ["recording_id", "fault_class", "group", "load"]
    ].drop_duplicates()

    if len(recordings) != 36:
        fail(f"Expected 36 recordings; found {len(recordings)}.")

    expected_classes = {"B", "IR", "OR"}
    expected_groups = {"007", "014", "021"}

    if set(recordings["fault_class"]) != expected_classes:
        fail("Unexpected fault classes.")

    if set(recordings["group"]) != expected_groups:
        fail("Unexpected fault-size groups.")

    group_counts = recordings.groupby(
        ["fault_class", "group"]
    ).size()

    if len(group_counts) != 9 or not (group_counts == 4).all():
        fail("Expected four recordings in each of nine class-group combinations.")

    assignments = []

    for fold_no, held_group in enumerate(
        sorted(expected_groups), start=1
    ):
        for row in recordings.itertuples(index=False):
            partition = (
                "test" if row.group == held_group else "train"
            )

            assignments.append({
                "recording_id": row.recording_id,
                "fault_class": row.fault_class,
                "group": row.group,
                "load": row.load,
                "fold": fold_no,
                "held_out_group": held_group,
                "partition": partition,
            })

    result = pd.DataFrame(assignments)

    # Validate each fold.
    for fold_no in (1, 2, 3):
        fold = result[result["fold"] == fold_no]
        train = fold[fold["partition"] == "train"]
        test = fold[fold["partition"] == "test"]

        if len(train) != 24 or len(test) != 12:
            fail(f"Incorrect recording counts in fold {fold_no}.")

        if set(train["recording_id"]) & set(test["recording_id"]):
            fail(f"Recording overlap in fold {fold_no}.")

        if set(train["group"]) & set(test["group"]):
            fail(f"Group overlap in fold {fold_no}.")

        if set(test["group"]) != {fold["held_out_group"].iloc[0]}:
            fail(f"Incorrect held-out group in fold {fold_no}.")

        test_counts = test.groupby("fault_class").size()
        train_counts = train.groupby("fault_class").size()

        if not (test_counts == 4).all():
            fail(f"Incorrect test class distribution in fold {fold_no}.")

        if not (train_counts == 8).all():
            fail(f"Incorrect training class distribution in fold {fold_no}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("=" * 65)
    print("LOFO FOLD ASSIGNMENTS CREATED SUCCESSFULLY")
    print("=" * 65)
    print(f"Total assignment rows: {len(result)}")
    print(f"Unique recordings: {result['recording_id'].nunique()}")
    print(f"Folds: {result['fold'].nunique()}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nFold distribution:")
    print(
        result.groupby(["fold", "held_out_group", "partition"])
        .size()
        .to_string()
    )

    print("\nClass distribution:")
    print(
        result.groupby(["fold", "partition", "fault_class"])
        .size()
        .to_string()
    )


if __name__ == "__main__":
    main()