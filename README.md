# CWRU Bearing Fault Diagnosis: Sampling-Rate Reduction and Generalisation

## 1. Project overview

This project investigates sampling-rate reduction and within-dataset generalisation in machine-learning-based bearing fault diagnosis using selected recordings from the Case Western Reserve University (CWRU) bearing dataset.

The final classification task contains three fault classes: ball fault (B), inner-race fault (IR), and outer-race fault (OR). Two evaluation protocols are used:

1. **Leave-One-Load-Out (LOLO):** holds out one operating load at a time.
2. **Leave-One-Fault-Size-Group-Out (LOFO):** holds out one fault-size group at a time.

Feature-ablation experiments are also included. These protocols assess generalisation within the selected CWRU data; they do not establish generalisation to physically independent bearings, external datasets, or industrial installations.

## 2. Research title

**Sampling-Rate Reduction and Generalisation Across Operating Loads and Fault-Size Groups in Machine-Learning-Based Bearing Fault Diagnosis: A Recording-Separated CWRU Study**

## 3. Dataset and selection

The selected fault dataset contains 36 recordings: 12 per class, across fault-size groups 0.007, 0.014 and 0.021 inches and four operating loads. Outer-race recordings use the 6 o'clock fault location.

The broader signal-preparation stage includes four normal recordings, giving 40 recordings in total. Normal recordings are excluded from the final three-class fault classification experiments.

Place the extracted dataset under `data/raw/CWRU-dataset-main/`. The raw dataset is not included in this repository; obtain it from its authorised source.

## 4. Repository structure

```text
CWRU-Bearing-Fault-Sampling-Rate-Study/
├── .github/
│   └── workflows/
│       └── validate.yml
├── code/
│   ├── 02_build_selected_manifest.py
│   ├── 03_prepare_signals.py
│   ├── 18_extract_corrected_features.py
│   ├── 19_build_corrected_three_class_dataset.py
│   ├── 20_run_corrected_three_class_models.py
│   ├── 21_run_time_domain_ablation.py
│   ├── 22_build_lofo_assignments.py
│   ├── 23_run_corrected_three_class_lofo_models.py
│   ├── 24_run_lofo_amplitude_ablation.py
│   └── 25_validate_repository.py
├── data/
│   └── processed/
│       └── features_corrected_1hz/
│           └── three_class/
├── documentation/
│   ├── EXPERIMENT_PROTOCOL.md
│   └── REPRODUCIBILITY_AUDIT.md
├── results/
│   ├── corrected_three_class_1hz/
│   ├── corrected_three_class_lofo/
│   └── lofo_amplitude_ablation/
├── requirements.txt
└── README.md
```

The raw CWRU recordings are intentionally not committed. The processed feature dataset, fold assignments and selected experiment outputs are included. The repository structure above reflects the files currently tracked on the `main` branch.

## 5. Software environment

The recorded development environment is:

| Component | Version |
|---|---:|
| Python | 3.12.10 |
| NumPy | 2.5.4 |
| Pandas | 3.0.6 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |

Dependencies are pinned in `requirements.txt`.

Create an environment and install the pinned packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A clean dependency installation is now checked automatically by GitHub Actions on Python 3.12. The workflow installs `requirements.txt`, checks package consistency and imports the main scientific libraries. This verifies dependency installation, not a full end-to-end model rerun.

## 5.1 Automated repository checks

Every push to `main` and pull request runs [the repository validation workflow](https://github.com/Sags2767-engr/CWRU-Bearing-Fault-Sampling-Rate-Study/actions/workflows/validate.yml). It installs the pinned dependencies, checks the scientific-library imports, compiles the Python scripts, and validates the published feature dataset, fold assignments, prediction files, confusion matrices and macro-F1 summaries.

The workflow validates the checked-in data and results. It does not download the raw CWRU recordings or retrain the models. A full clean-clone, end-to-end reproduction still requires obtaining the raw dataset and executing the documented pipeline.

## 6. Signal preparation

The main signal preparation script is `code/03_prepare_signals.py`. It reads `data/processed/selected_recordings_manifest.csv` and prepares seven conditions:

| Condition | Sampling rate | Processing |
|---|---:|---|
| `signals_12000` | 12 kHz | Original reference |
| `signals_6000_aa` | 6 kHz | Anti-aliased reduction |
| `signals_6000_noaa` | 6 kHz | Direct decimation |
| `signals_4000_aa` | 4 kHz | Anti-aliased reduction |
| `signals_4000_noaa` | 4 kHz | Direct decimation |
| `signals_3000_aa` | 3 kHz | Anti-aliased reduction |
| `signals_3000_noaa` | 3 kHz | Direct decimation |

Anti-aliased signals are generated using `scipy.signal.resample_poly`; no-AA signals use direct decimation. Five seconds of each recording are processed.

Outputs:

- `data/processed/signals/processed_signals.npz`
- `data/processed/signals/processed_signal_index.csv`

## 7. Corrected feature extraction

The corrected extraction script is `code/18_extract_corrected_features.py`. It reads the processed signal archive and index, then extracts five non-overlapping one-second windows per recording and sampling condition.

Frequency-domain features are calculated over a common 0–1500 Hz range using a common 3 Hz interpolation grid with exact band boundaries. The 25 model features comprise nine time-domain and sixteen frequency-domain features. The frequency-domain set includes spectral centroid, dominant frequency, spectral bandwidth, spectral entropy, six absolute band powers and six relative band powers.

Outputs:

- `data/processed/features_corrected_1hz/feature_dataset_corrected_1hz.csv`
- `data/processed/features_corrected_1hz/feature_extraction_report_corrected_1hz.csv`

The corrected extraction produces 1,400 rows for the 40-recording preparation dataset. The downstream fault-only dataset contains 1,260 rows for 36 recordings.

**Terminology note:** The folder name `features_corrected_1hz` is retained from the project. The extraction uses one-second windows; its common spectral interpolation grid is 3 Hz. Do not describe that grid as 1 Hz.

## 8. Three-class dataset construction

Run `code/19_build_corrected_three_class_dataset.py`.

Inputs:

- `data/processed/features_corrected_1hz/feature_dataset_corrected_1hz.csv`
- `data/processed/features/three_class/lolo_fold_assignments_3class.csv`

Outputs in `data/processed/features_corrected_1hz/three_class/`:

- `feature_dataset_3class_corrected_1hz.csv`
- `lolo_fold_assignments_3class_corrected_1hz.csv`
- `dataset_build_validation.txt`

The output contains 36 recordings, 12 per class, five windows per recording and condition, seven sampling conditions, and 1,260 feature rows. The modelling scripts select 25 model features and exclude metadata such as fault size, load and recording identifiers.

Script 19 reuses the existing three-class LOLO assignments from the original feature branch and validates/builds their corrected counterpart. It does not generate LOLO folds independently from scratch.

## 9. Evaluation protocols

### 9.1 Leave-One-Load-Out (LOLO)

Main script: `code/20_run_corrected_three_class_models.py`.

Four folds are used. Each fold holds out one operating load:

- 27 training recordings and 9 test recordings.
- 135 training windows and 45 test windows per sampling condition.
- Each of the 36 recordings appears in a test partition once across the four folds.

This is a recording-separated held-out-load evaluation. CWRU may reuse seeded faulted physical-bearing configurations across loads; therefore, LOLO must not be described as independent unseen-bearing validation.

### 9.2 Leave-One-Fault-Size-Group-Out (LOFO)

Assignment script: `code/22_build_lofo_assignments.py`.

Model script: `code/23_run_corrected_three_class_lofo_models.py`.

The three held-out groups are 007, 014 and 021. Each fold uses:

- 24 training recordings and 12 test recordings.
- 120 training windows and 60 test windows per sampling condition.

LOFO evaluates performance on a fault-size group excluded from training. It does not establish generalisation to independent physical bearings or external datasets.

## 10. Models and metrics

The main comparisons include Logistic Regression, RBF Support Vector Machine, Random Forest and XGBoost.

The modelling pipelines use training-fold-fitted preprocessing, including median imputation and feature scaling where applicable. The five window-level class-probability vectors for each test recording are averaged to obtain one recording-level prediction.

Metrics include accuracy, balanced accuracy, macro-F1, class-specific recall and confusion matrices. The recording is the evaluation unit, not the individual window.

## 11. Ablation experiments

- **LOLO time-domain ablation:** `code/21_run_time_domain_ablation.py`
- **LOFO three-descriptor statistical ablation:** `code/24_run_lofo_amplitude_ablation.py`

The LOLO ablation uses nine time-domain features. The LOFO three-descriptor ablation retains crest factor, skewness and kurtosis. The latter output directory keeps a legacy name; it should not be interpreted as an amplitude-only feature family. These experiments do not establish causal explanations for model behaviour.

## 12. Main result directories

| Experiment | Output directory |
|---|---|
| Corrected LOLO | `results/corrected_three_class_1hz/` |
| Corrected LOFO | `results/corrected_three_class_lofo/` |
| LOLO time-domain ablation | Generated by script 21; result CSVs are not currently published in this repository. |
| LOFO three-descriptor ablation | `results/lofo_amplitude_ablation/` |

The published LOLO, LOFO and LOFO three-descriptor result directories contain fold metrics, recording-level predictions, condition summaries and confusion matrices. Script 21 creates `results/time_domain_ablation/` and its four CSV outputs when run locally; that output directory is not currently tracked on `main`.

## 13. Main execution order

Run commands from the project root in PowerShell:

```powershell
python code/02_build_selected_manifest.py
python code/03_prepare_signals.py
python code/18_extract_corrected_features.py
python code/19_build_corrected_three_class_dataset.py
python code/20_run_corrected_three_class_models.py
python code/21_run_time_domain_ablation.py
python code/22_build_lofo_assignments.py
python code/23_run_corrected_three_class_lofo_models.py
python code/24_run_lofo_amplitude_ablation.py
```

The raw CWRU dataset must be present first. Script 19 also requires the original three-class LOLO assignment file at the input path documented above.

This is the dependency order inferred from the scripts and outputs. It is not a claim that a fresh end-to-end run has been completed successfully in a clean environment. Preserve existing validated outputs before rerunning scripts that overwrite them.

## 14. Validation and reproducibility

Supporting checks have examined raw-to-processed signal agreement, sampling-rate conversion, feature extraction consistency, dataset dimensions, class balance, fold integrity, recording-level train/test separation, predictions, metrics, confusion matrices and summary statistics.

Independent numerical audits of the corrected LOLO and LOFO results matched the stored metrics within floating-point tolerance.

However, numerical agreement does not prove that every historical result was generated by the exact current version of every script. Historical execution provenance remains a separate reproducibility question.

## 15. Methodological limitations

1. The study uses a selected subset of CWRU recordings.
2. The final classification task includes B, IR and OR; normal recordings are excluded.
3. LOLO evaluates held-out loads within the same dataset, not independent physical bearings.
4. LOFO evaluates held-out fault-size groups, not external bearing populations.
5. The number of recordings per class and fault-size group is limited.
6. Sampling-rate findings are specific to the selected signals, preprocessing methods and feature definitions.
7. Anti-aliasing comparisons should not be interpreted as a universal recommendation to remove anti-aliasing in practical measurement systems.
8. External-dataset validation is outside the current experimental scope.

## 16. Companion documentation

The project should also include:

- `EXPERIMENT_PROTOCOL.md` — detailed dataset, preprocessing, feature, model and validation protocol.
- `REPRODUCIBILITY_AUDIT.md` — audit evidence, verified checks, limitations and unresolved provenance issues.

These documents are separate from this overview and should be kept consistent with the scripts and actual outputs.