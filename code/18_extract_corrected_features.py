from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew


# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

SIGNAL_FILE = ROOT / "data/processed/signals/processed_signals.npz"
INDEX_FILE = ROOT / "data/processed/signals/processed_signal_index.csv"

# Separate output directory: original features are never overwritten.
OUTPUT_DIR = ROOT / "data/processed/features_corrected_1hz"
OUTPUT_FILE = OUTPUT_DIR / "feature_dataset_corrected_1hz.csv"
REPORT_FILE = OUTPUT_DIR / "feature_extraction_report_corrected_1hz.csv"
WINDOW_SECONDS = 1

SAMPLING_RATES = {
    "signals_12000": 12000,
    "signals_6000_aa": 6000,
    "signals_6000_noaa": 6000,
    "signals_4000_aa": 4000,
    "signals_4000_noaa": 4000,
    "signals_3000_aa": 3000,
    "signals_3000_noaa": 3000,
}

# The lowest sampling rate has a Nyquist frequency of 1,500 Hz.
# All spectral descriptors therefore use the same physical range.
COMMON_MAX_FREQUENCY = 1500.0

# A 3-Hz common grid avoids artificially giving higher-rate conditions
# a denser entropy grid than the 12-kHz condition (Welch resolution ~2.93 Hz).
COMMON_GRID_STEP_HZ = 3.0

FREQUENCY_BANDS = [
    (0.0, 250.0),
    (250.0, 500.0),
    (500.0, 750.0),
    (750.0, 1000.0),
    (1000.0, 1250.0),
    (1250.0, 1500.0),
]


# ==================================================
# 2. TIME-DOMAIN FEATURES
# ==================================================

def extract_time_features(signal):
    signal = np.asarray(signal, dtype=np.float64)

    mean_value = np.mean(signal)
    std_value = np.std(signal)
    variance = np.var(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    peak_to_peak = np.ptp(signal)
    crest_factor = peak / rms if rms > 0 else 0.0

    skewness_value = skew(signal, bias=False)
    kurtosis_value = kurtosis(signal, fisher=False, bias=False)

    return {
        "mean": mean_value,
        "std": std_value,
        "variance": variance,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "skewness": skewness_value,
        "kurtosis": kurtosis_value,
    }


# ==================================================
# 3. COMMON FREQUENCY GRID AND PSD INTEGRATION
# ==================================================

def build_common_frequency_grid():
    base = np.arange(
        0.0,
        COMMON_MAX_FREQUENCY + COMMON_GRID_STEP_HZ / 2,
        COMMON_GRID_STEP_HZ,
    )

    # Include every band boundary exactly, avoiding truncated band edges.
    boundaries = np.array(
        sorted({edge for band in FREQUENCY_BANDS for edge in band}),
        dtype=np.float64,
    )

    grid = np.unique(np.concatenate((base, boundaries)))
    grid = grid[grid <= COMMON_MAX_FREQUENCY]

    if grid[0] != 0.0 or grid[-1] != COMMON_MAX_FREQUENCY:
        raise ValueError("Common frequency grid does not cover 0-1500 Hz.")

    return grid


COMMON_FREQUENCIES = build_common_frequency_grid()


def trapezoid_bin_weights(x):
    """Return integration weights for samples on a strictly increasing grid."""
    x = np.asarray(x, dtype=np.float64)

    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Frequency grid must be strictly increasing.")

    weights = np.empty_like(x)
    weights[0] = (x[1] - x[0]) / 2.0
    weights[-1] = (x[-1] - x[-2]) / 2.0

    if len(x) > 2:
        weights[1:-1] = (x[2:] - x[:-2]) / 2.0

    return weights


def integrate_band(frequencies, psd, lower, upper):
    """Integrate PSD over exact band limits using interpolated endpoints."""
    interior = (frequencies > lower) & (frequencies < upper)

    band_frequencies = np.concatenate(
        ([lower], frequencies[interior], [upper])
    )
    band_psd = np.interp(band_frequencies, frequencies, psd)

    return float(np.trapezoid(band_psd, band_frequencies))


# ==================================================
# 4. FREQUENCY-DOMAIN FEATURES
# ==================================================

def extract_frequency_features(signal, sampling_rate):
    signal = np.asarray(signal, dtype=np.float64)

    frequencies, psd = welch(
        signal,
        fs=sampling_rate,
        nperseg=len(signal),
        scaling="density",
    )

    if frequencies[-1] + 1e-9 < COMMON_MAX_FREQUENCY:
        raise ValueError(
            f"Nyquist frequency below {COMMON_MAX_FREQUENCY} Hz "
            f"for sampling rate {sampling_rate} Hz."
        )

    # Interpolate every condition onto the same physical frequency grid.
    common_psd = np.interp(COMMON_FREQUENCIES, frequencies, psd)

    if not np.isfinite(common_psd).all() or np.any(common_psd < 0):
        raise ValueError("Invalid PSD values detected.")

    total_power_common = float(
        np.trapezoid(common_psd, COMMON_FREQUENCIES)
    )

    if total_power_common <= 0:
        raise ValueError("Signal has zero power in the common 0-1500 Hz band.")

    # Spectral centroid and bandwidth use the common 0-1500 Hz range.
    centroid = float(
        np.trapezoid(
            COMMON_FREQUENCIES * common_psd,
            COMMON_FREQUENCIES,
        ) / total_power_common
    )

    dominant_frequency = float(
        COMMON_FREQUENCIES[np.argmax(common_psd)]
    )

    bandwidth = float(
        np.sqrt(
            np.trapezoid(
                ((COMMON_FREQUENCIES - centroid) ** 2) * common_psd,
                COMMON_FREQUENCIES,
            ) / total_power_common
        )
    )

    # Normalised spectral entropy from PSD probability masses on the same grid.
    integration_weights = trapezoid_bin_weights(COMMON_FREQUENCIES)
    probability_masses = common_psd * integration_weights
    probability_masses = probability_masses / probability_masses.sum()

    positive = probability_masses > 0
    entropy = -np.sum(
        probability_masses[positive]
        * np.log2(probability_masses[positive])
    )
    normalized_entropy = float(entropy / np.log2(len(probability_masses)))

    features = {
        "spectral_centroid": centroid,
        "dominant_frequency": dominant_frequency,
        "spectral_bandwidth": bandwidth,
        "spectral_entropy": normalized_entropy,
    }

    # Absolute band powers and relative powers are both calculated
    # within the same common 0-1500 Hz reference range.
    for lower, upper in FREQUENCY_BANDS:
        band_power = integrate_band(
            COMMON_FREQUENCIES,
            common_psd,
            lower,
            upper,
        )

        band_name = f"{int(lower)}_{int(upper)}Hz"
        features[f"band_power_{band_name}"] = band_power
        features[f"relative_band_power_{band_name}"] = (
            band_power / total_power_common
        )

    return features


# ==================================================
# 5. FEATURE EXTRACTION FOR ONE WINDOW
# ==================================================

def extract_window_features(signal, sampling_rate):
    return {
        **extract_time_features(signal),
        **extract_frequency_features(signal, sampling_rate),
    }


# ==================================================
# 6. MAIN PIPELINE
# ==================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(INDEX_FILE)
    archive = np.load(SIGNAL_FILE)

    if len(metadata) != 40:
        raise ValueError(f"Expected 40 recordings, found {len(metadata)}")

    feature_rows = []

    print("\n========== CORRECTED FEATURE EXTRACTION ==========")
    print("Common spectral range: 0-1500 Hz")
    print("Common grid step: 3 Hz, with exact band boundaries")
    print("Spectral entropy: normalised to 0-1")
    print("Output directory:", OUTPUT_DIR)

    for condition, sampling_rate in SAMPLING_RATES.items():
        if condition not in archive.files:
            raise KeyError(f"Missing signal condition: {condition}")

        signals = archive[condition]
        expected_samples = sampling_rate * WINDOW_SECONDS

        if signals.shape[0] != len(metadata):
            raise ValueError(f"Recording count mismatch in {condition}")

        if signals.shape[1] % expected_samples != 0:
            raise ValueError(
                f"Signal length is not divisible into one-second windows: "
                f"{condition}"
            )

        windows_per_recording = signals.shape[1] // expected_samples

        if windows_per_recording != 5:
            raise ValueError(
                f"Expected 5 windows, found {windows_per_recording}"
            )

        print(f"\nProcessing {condition} ({sampling_rate} Hz)")

        for recording_index, signal in enumerate(signals):
            row_metadata = metadata.iloc[recording_index]

            for window_index in range(windows_per_recording):
                start = window_index * expected_samples
                end = start + expected_samples
                window = signal[start:end]

                if not np.isfinite(window).all():
                    raise ValueError(
                        f"Non-finite signal values in "
                        f"{row_metadata['filename']}"
                    )

                features = extract_window_features(window, sampling_rate)

                record = {
                    "recording_id": row_metadata["recording_id"],
                    "filename": row_metadata["filename"],
                    "fault_class": row_metadata["fault_class"],
                    "fault_size": row_metadata["fault_size"],
                    "load": row_metadata["load"],
                    "rpm": row_metadata["rpm"],
                    "original_sampling_rate":
                        row_metadata["original_sampling_rate"],
                    "sampling_condition": condition,
                    "sampling_rate": sampling_rate,
                    "window_id": window_index + 1,
                    "window_start_seconds": window_index * WINDOW_SECONDS,
                    "window_end_seconds": (window_index + 1) * WINDOW_SECONDS,
                }

                record.update(features)
                feature_rows.append(record)

    df = pd.DataFrame(feature_rows)

    if len(df) != 1400:
        raise ValueError(f"Expected 1400 feature rows, found {len(df)}")

    metadata_columns = {
        "recording_id", "filename", "fault_class", "fault_size",
        "load", "rpm", "original_sampling_rate", "sampling_condition",
        "sampling_rate", "window_id", "window_start_seconds",
        "window_end_seconds",
    }
    feature_columns = [
        column for column in df.columns if column not in metadata_columns
    ]

    report = pd.DataFrame({
        "feature": feature_columns,
        "missing_values": [df[column].isna().sum() for column in feature_columns],
        "infinite_values": [
            np.isinf(df[column].to_numpy()).sum()
            for column in feature_columns
        ],
        "unique_values": [df[column].nunique() for column in feature_columns],
    })

    if report["missing_values"].sum() > 0:
        raise ValueError("Missing feature values detected.")

    if report["infinite_values"].sum() > 0:
        raise ValueError("Infinite feature values detected.")

    if not df["spectral_entropy"].between(0, 1).all():
        raise ValueError("Normalised spectral entropy is outside [0, 1].")

    df.to_csv(OUTPUT_FILE, index=False)
    report.to_csv(REPORT_FILE, index=False)

    print("\n========== CORRECTED EXTRACTION SUMMARY ==========")
    print("Recordings:", metadata.shape[0])
    print("Sampling conditions:", len(SAMPLING_RATES))
    print("Windows per recording:", 5)
    print("Feature rows:", len(df))
    print("Features:", len(feature_columns))
    print("Missing values:", int(report["missing_values"].sum()))
    print("Infinite values:", int(report["infinite_values"].sum()))
    print(
        "Normalised spectral entropy range:",
        round(float(df["spectral_entropy"].min()), 6),
        "to",
        round(float(df["spectral_entropy"].max()), 6),
    )
    print("\nSaved corrected features:", OUTPUT_FILE)
    print("Saved quality report:", REPORT_FILE)
    print("\nCorrected feature extraction completed successfully.")


if __name__ == "__main__":
    main()