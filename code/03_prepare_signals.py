
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import resample_poly


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "data" / "processed" / "selected_recordings_manifest.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "signals"

DURATION_SECONDS = 5

COMMON_RATE = 12000

TARGET_RATES = [12000, 6000, 4000, 3000]


# --------------------------------------------------
# 2. LOAD AND VALIDATE MANIFEST
# --------------------------------------------------

def load_manifest():

    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    df = pd.read_csv(MANIFEST)

    required = [
        "filename",
        "relative_path",
        "fault_class",
        "fault_size",
        "load",
        "nominal_sampling_rate",
        "signal_variable",
        "inspection_status"
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing manifest columns: {missing}")

    if len(df) != 40:
        raise ValueError(f"Expected 40 recordings, found {len(df)}")

    if df["relative_path"].nunique() != 40:
        raise ValueError("Duplicate source recordings detected.")

    if not (df["inspection_status"] == "OK").all():
        raise ValueError("Some recordings have failed inspection.")

    return df


# --------------------------------------------------
# 3. EXTRACT AND STANDARDISE EACH RECORDING
# --------------------------------------------------

def extract_common_signal(row):

    path = ROOT / row["relative_path"]

    if not path.exists():
        raise FileNotFoundError(f"Recording not found: {path}")

    mat = loadmat(path)

    signal_name = row["signal_variable"]

    if signal_name not in mat:
        raise KeyError(
            f"{signal_name} not found in {row['filename']}"
        )

    signal = np.asarray(mat[signal_name]).squeeze()
    signal = signal.astype(np.float64)

    original_rate = int(row["nominal_sampling_rate"])

    required_samples = int(original_rate * DURATION_SECONDS)

    if signal.size < required_samples:
        raise ValueError(
            f"{row['filename']} has insufficient signal duration."
        )

    # Use the first five seconds.
    signal = signal[:required_samples]

    # Convert 48 kHz normal recordings to 12 kHz.
    if original_rate == 48000:

        signal = resample_poly(
            signal,
            up=1,
            down=4
        )

    elif original_rate != COMMON_RATE:

        raise ValueError(
            f"Unexpected sampling rate {original_rate} "
            f"in {row['filename']}"
        )

    expected_length = COMMON_RATE * DURATION_SECONDS

    if signal.size != expected_length:
        raise ValueError(
            f"Unexpected standardised length for {row['filename']}: "
            f"{signal.size}"
        )

    return signal


# --------------------------------------------------
# 4. CREATE REDUCED SAMPLING-RATE CONDITIONS
# --------------------------------------------------

def create_sampling_conditions(signal):

    conditions = {}

    # Common 12 kHz baseline.
    conditions["signals_12000"] = signal

    reduction_factors = {
        6000: 2,
        4000: 3,
        3000: 4
    }

    for rate, factor in reduction_factors.items():

        # Proper anti-alias filtering before downsampling.
        filtered = resample_poly(
            signal,
            up=1,
            down=factor
        )

        # Deliberately no anti-alias filtering.
        unfiltered = signal[::factor]

        expected_length = rate * DURATION_SECONDS

        if filtered.size != expected_length:
            raise ValueError(f"Incorrect filtered length at {rate} Hz")

        if unfiltered.size != expected_length:
            raise ValueError(f"Incorrect unfiltered length at {rate} Hz")

        conditions[f"signals_{rate}_aa"] = filtered

        conditions[f"signals_{rate}_noaa"] = unfiltered

    return conditions


# --------------------------------------------------
# 5. MAIN PIPELINE
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_manifest()

    condition_data = {}

    metadata_rows = []

    for index, row in df.iterrows():

        print(
            f"Processing {index + 1}/{len(df)}: "
            f"{row['filename']}"
        )

        common_signal = extract_common_signal(row)

        conditions = create_sampling_conditions(common_signal)

        for name, values in conditions.items():

            condition_data.setdefault(name, []).append(values)

        metadata_rows.append({
            "recording_id": row["relative_path"],
            "filename": row["filename"],
            "fault_class": row["fault_class"],
            "fault_size": row["fault_size"],
            "load": row["load"],
            "original_sampling_rate": row["nominal_sampling_rate"],
            "duration_seconds": DURATION_SECONDS,
            "signal_variable": row["signal_variable"],
            "rpm": row.get("rpm", np.nan)
        })

    # Convert lists into arrays.
    arrays = {
        name: np.stack(values)
        for name, values in condition_data.items()
    }

    # Save signal arrays.
    npz_path = OUTPUT_DIR / "processed_signals.npz"

    np.savez_compressed(
        npz_path,
        **arrays
    )

    # Save recording-level metadata.
    metadata_path = OUTPUT_DIR / "processed_signal_index.csv"

    metadata = pd.DataFrame(metadata_rows)

    metadata.to_csv(
        metadata_path,
        index=False
    )

    # --------------------------------------------------
    # 6. VALIDATION REPORT
    # --------------------------------------------------

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Recordings processed:", len(metadata))

    print("Duration per recording:", DURATION_SECONDS, "seconds")

    print("\nSignal array dimensions:")

    for name, values in arrays.items():

        print(
            name,
            values.shape,
            "dtype:",
            values.dtype
        )

    print("\nClass distribution:")

    print(metadata["fault_class"].value_counts().to_string())

    print("\nMissing RPM values:", metadata["rpm"].isna().sum())

    print("\nSaved files:")

    print(npz_path)
    print(metadata_path)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()