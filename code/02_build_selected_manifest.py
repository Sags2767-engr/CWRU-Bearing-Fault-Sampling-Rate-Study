from pathlib import Path
import re
import pandas as pd
import numpy as np
from scipy.io import loadmat

# Project locations
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "raw" / "CWRU-dataset-main"
OUTPUT = ROOT / "data" / "processed" / "selected_recordings_manifest.csv"

FAULT_SIZES = ["007", "014", "021"]
LOADS = [0, 1, 2, 3]
CLASSES = ["IR", "B", "OR"]

# Expected MATLAB drive-end signal variable
DE_PATTERN = re.compile(r"^X\d+_DE_time$")


def get_load_number(filename):
    match = re.search(r"_(\d+)$", Path(filename).stem)
    return int(match.group(1)) if match else None



def identify_recording(path):
    relative = path.relative_to(DATA_ROOT)
    parts = relative.parts

    # Normal baseline recordings
    if parts[0] == "Normal":
        return {
            "fault_class": "Normal",
            "fault_size": "0",
            "outer_race_location": "Not applicable",
            "load": get_load_number(path.name),
            "nominal_sampling_rate": 48000
        }

    # Only 12 kHz Drive End recordings
    if len(parts) < 4 or not parts[0].startswith("12k_Drive_End"):
        return None

    fault_class = parts[1]

    if fault_class not in CLASSES:
        return None

    fault_size = parts[2]
    location = "Not applicable"

    # Outer-race location can be in a folder or filename.
    if fault_class == "OR":
        location = next(
            (part for part in parts[3:] if part in ("@3", "@6", "@12")),
            None
        )

        if location is None and "@6" in path.stem:
            location = "@6"

        if location is None:
            return None

    return {
        "fault_class": fault_class,
        "fault_size": fault_size,
        "outer_race_location": location,
        "load": get_load_number(path.name),
        "nominal_sampling_rate": 12000
    }

def inspect_mat_file(path, metadata):
    mat = loadmat(path)

    # Identify the recording number from its filename.
    match = re.match(r"^(\d+)", path.stem)

    if not match:
        raise ValueError(f"Cannot identify recording ID: {path.name}")

    recording_id = int(match.group(1))
    expected_signal = f"X{recording_id:03d}_DE_time"

    # Find all drive-end signal variables.
    signal_keys = [
        key for key in mat.keys()
        if DE_PATTERN.match(key)
    ]

    # Select the signal matching the recording ID.
    if expected_signal not in signal_keys:
        return {
            **metadata,
            "filename": path.name,
            "relative_path": str(path.relative_to(ROOT)),
            "signal_variable": "; ".join(signal_keys),
            "signal_length": None,
            "rpm": None,
            "inspection_status": "CHECK: Expected signal not found"
        }

    signal = np.asarray(mat[expected_signal]).squeeze()

    # Extract RPM if available.
    rpm_keys = [
        key for key in mat.keys()
        if key.endswith("RPM")
    ]

    rpm = None
    if rpm_keys:
        try:
            rpm = float(np.asarray(mat[rpm_keys[0]]).squeeze())
        except (ValueError, TypeError):
            rpm = None

    return {
        **metadata,
        "filename": path.name,
        "relative_path": str(path.relative_to(ROOT)),
        "signal_variable": expected_signal,
        "other_DE_signals": "; ".join(
            key for key in signal_keys if key != expected_signal
        ),
        "signal_length": int(signal.size),
        "rpm": rpm,
        "inspection_status": "OK"
    }


def main():
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_ROOT}")

    all_files = list(DATA_ROOT.rglob("*.mat"))
    candidates = []

    for path in all_files:
        metadata = identify_recording(path)
        if metadata is None:
            continue

        fault_class = metadata["fault_class"]
        fault_size = metadata["fault_size"]
        load = metadata["load"]
        location = metadata["outer_race_location"]

        if fault_class == "Normal":
            candidates.append((path, metadata))
        elif (
            fault_size in FAULT_SIZES
            and load in LOADS
            and (fault_class != "OR" or location == "@6")
        ):
            candidates.append((path, metadata))

    # Keep one recording for each class/size/load combination.
    selected = {}

    for path, metadata in sorted(candidates):
        if metadata["fault_class"] == "Normal":
            key = ("Normal", "0", metadata["load"])
        else:
            key = (
                metadata["fault_class"],
                metadata["fault_size"],
                metadata["load"]
            )

        selected.setdefault(key, (path, metadata))

    expected = [
        ("Normal", "0", load) for load in LOADS
    ]

    for fault_class in CLASSES:
        for size in FAULT_SIZES:
            for load in LOADS:
                expected.append((fault_class, size, load))

    missing = [key for key in expected if key not in selected]

    results = []
    for key in expected:
        if key in selected:
            path, metadata = selected[key]
            results.append(inspect_mat_file(path, metadata))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT, index=False)

    print("\n========== MANIFEST SUMMARY ==========")
    print("Total MATLAB files found:", len(all_files))
    print("Expected recordings:", len(expected))
    print("Selected recordings:", len(results))
    print("Missing combinations:", len(missing))

    if missing:
        print("\nMissing combinations:")
        for item in missing:
            print(item)

    print("\nRecordings by fault class:")
    print(df["fault_class"].value_counts().to_string())

    print("\nInspection status:")
    print(df["inspection_status"].value_counts().to_string())

    print("\nSignal variable counts:")
    print(df["signal_variable"].value_counts().to_string())

    print("\nSaved manifest:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
