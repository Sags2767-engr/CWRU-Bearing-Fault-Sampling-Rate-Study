# Experimental Protocol

## 1. Purpose and scope

This document specifies the experimental procedures used in the CWRU
bearing fault-diagnosis study titled:

**Sampling-Rate Reduction and Generalisation Across Operating Loads and
Fault-Size Groups in Machine-Learning-Based Bearing Fault Diagnosis: A
Recording-Separated CWRU Study**

The study evaluates the effect of sampling-rate reduction and two
within-dataset generalisation settings on three-class bearing-fault
classification. The final classification labels are Ball (B), Inner Race
(IR), and Outer Race (OR).

The protocol does not establish generalisation to physically independent
bearings, external datasets, or industrial installations. LOLO and LOFO
are within-CWRU evaluation designs with distinct held-out dimensions.

## 2. Dataset selection

### 2.1 Source data and selected recordings

The source data are MATLAB-format recordings from the Case Western
Reserve University (CWRU) bearing dataset. The selected fault recordings
cover:

-   Fault classes: B, IR, and OR.
-   Fault-size groups: 0.007, 0.014, and 0.021 inches.
-   Four operating-load settings.
-   Outer-race faults at the 6 o'clock position.

The final fault-only dataset contains 36 recordings: 12 per class and
four recordings per class--fault-size combination. The broader
signal-preparation stage includes four normal recordings, resulting in
40 recordings at that stage. Normal recordings are excluded from the
final three-class classification experiments.

The selected recording identifiers are:

  Class   Fault-size group   Recording identifiers
  ------- ------------------ ------------------------------------
  B       007                118_0, 119_1, 120_2, 121_3
  B       014                185_0, 186_1, 187_2, 188_3
  B       021                222_0, 223_1, 224_2, 225_3
  IR      007                105_0, 106_1, 107_2, 108_3
  IR      014                169_0, 170_1, 171_2, 172_3
  IR      021                209_0, 210_1, 211_2, 212_3
  OR      007                130@6_0, 131@6_1, 132@6_2, 133@6_3
  OR      014                197@6_0, 198@6_1, 199@6_2, 200@6_3
  OR      021                234_0, 235_1, 236_2, 237_3

The selected fault recordings are 12 kHz drive-end recordings. Four
normal recordings are also included in the signal preparation dataset;
their original sampling rate is 48 kHz and they are converted to the
common 12 kHz reference rate during preprocessing.

### 2.2 Manifest construction

The main manifest script is `code/02_build_selected_manifest.py`. It
searches the expected CWRU data directory, identifies eligible
recordings, inspects the expected drive-end signal variable, records
metadata, and writes:

`data/processed/selected_recordings_manifest.csv`

The manifest is the input to the signal-preparation script. A separate
nested script under `code/code/` creates an alternative manifest at a
different path; it is not part of the documented main pipeline.

## 3. Signal preparation and sampling conditions

### 3.1 Common signal duration and reference rate

The main preparation script is `code/03_prepare_signals.py`.

The first five seconds of each selected recording are used. Signals are
represented at a common 12 kHz reference rate. The four normal
recordings originally sampled at 48 kHz are converted to 12 kHz using
polyphase resampling.

### 3.2 Sampling conditions

Seven signal conditions are generated:

  Condition identifier     Sampling rate Method
  ---------------------- --------------- ----------------------------------
  `signals_12000`              12,000 Hz Original 12 kHz reference
  `signals_6000_aa`             6,000 Hz Polyphase anti-aliased reduction
  `signals_6000_noaa`           6,000 Hz Direct decimation
  `signals_4000_aa`             4,000 Hz Polyphase anti-aliased reduction
  `signals_4000_noaa`           4,000 Hz Direct decimation
  `signals_3000_aa`             3,000 Hz Polyphase anti-aliased reduction
  `signals_3000_noaa`           3,000 Hz Direct decimation

Anti-aliased reductions use `scipy.signal.resample_poly`. The no-AA
conditions use direct slicing/decimation of the reference signal. These
are deliberately distinct preprocessing conditions and should not be
conflated.

### 3.3 Signal outputs

The preparation script writes:

-   `data/processed/signals/processed_signals.npz`
-   `data/processed/signals/processed_signal_index.csv`

The index stores recording-level identifiers and metadata needed to
align each signal array with its source recording.

## 4. Windowing and feature extraction

### 4.1 Corrected feature extraction

The corrected extraction script is
`code/18_extract_corrected_features.py`.

Each five-second signal is divided into five non-overlapping one-second
windows. At each of the seven sampling conditions, five windows are
extracted per recording.

For the 36 fault recordings, the resulting fault-only feature table
therefore contains:

\[ 36 `\times 7`{=tex} `\times 5`{=tex} = 1{,}260 \]

rows. The broader 40-recording extraction produces:

\[ 40 `\times 7`{=tex} `\times 5`{=tex} = 1{,}400 \]

rows before normal recordings are excluded from the three-class dataset.

### 4.2 Time-domain features

Nine time-domain features are extracted from each one-second window:

1.  Mean.
2.  Standard deviation.
3.  Variance.
4.  Root mean square (RMS).
5.  Maximum absolute peak.
6.  Peak-to-peak amplitude.
7.  Crest factor.
8.  Skewness.
9.  Kurtosis.

### 4.3 Frequency-domain features

Sixteen frequency-domain features are extracted:

-   Spectral centroid.
-   Dominant frequency.
-   Spectral bandwidth.
-   Normalised spectral entropy.
-   Six absolute band-power features.
-   Six relative band-power features.

The six frequency bands are:

  Band   Frequency range
  ------ -----------------
  1      0--250 Hz
  2      250--500 Hz
  3      500--750 Hz
  4      750--1,000 Hz
  5      1,000--1,250 Hz
  6      1,250--1,500 Hz

Welch power spectral density is calculated for each window. The analysis
uses a common 0--1,500 Hz frequency range and a 3 Hz common
interpolation grid that includes exact band boundaries. Native Welch
frequency spacing is approximately 1 Hz for the one-second windows. The
3 Hz interpolation grid must not be described as 1 Hz.

### 4.4 Feature outputs and model inputs

The corrected feature extraction writes:

-   `data/processed/features_corrected_1hz/feature_dataset_corrected_1hz.csv`
-   `data/processed/features_corrected_1hz/feature_extraction_report_corrected_1hz.csv`

The final three-class dataset contains 25 model features: nine
time-domain and sixteen frequency-domain features. Recording
identifiers, class labels, fault size, load, RPM, sampling condition,
window identifiers, and other metadata are not model predictors.

The modelling scripts explicitly select the feature columns. In
particular, fault-size metadata is excluded from the LOFO model feature
matrix.

## 5. Three-class dataset construction

Script `code/19_build_corrected_three_class_dataset.py`:

1.  Reads the corrected feature table.
2.  Reads the existing three-class LOLO assignment file from the
    original feature branch.
3.  Retains B, IR, and OR, excluding Normal.
4.  Checks the expected recording and class structure.
5.  identifies the 25 numeric model features while excluding metadata.
6.  Checks consistency between feature metadata and fold-assignment
    metadata.
7.  Writes the corrected three-class dataset, corrected LOLO
    assignments, and a validation report.

Outputs:

-   `data/processed/features_corrected_1hz/three_class/feature_dataset_3class_corrected_1hz.csv`
-   `data/processed/features_corrected_1hz/three_class/lolo_fold_assignments_3class_corrected_1hz.csv`
-   `data/processed/features_corrected_1hz/three_class/dataset_build_validation.txt`

The corrected LOLO assignments are derived from the existing original
three-class LOLO assignments and validated against the corrected feature
dataset. They are not a newly generated independent partition design.

## 6. Machine-learning models

The main classification experiments compare four models:

1.  Logistic Regression.
2.  Support Vector Machine with an RBF kernel.
3.  Random Forest.
4.  XGBoost.

The recorded model settings are:

  -----------------------------------------------------------------------
  Model                               Main settings
  ----------------------------------- -----------------------------------
  Logistic Regression                 `max_iter=5000`, balanced class
                                      weights, random seed 42

  RBF SVM                             `C=1`, `gamma="scale"`, probability
                                      estimates enabled, balanced class
                                      weights, random seed 42

  Random Forest                       500 trees, balanced class weights,
                                      random seed 42, `n_jobs=-1`

  XGBoost                             400 trees, maximum depth 4,
                                      learning rate 0.03, subsample 0.9,
                                      column subsample 0.9,
                                      `multi:softprob`, three classes,
                                      `mlogloss`, random seed 42
  -----------------------------------------------------------------------

The modelling scripts use a pipeline with median imputation and
standardisation where appropriate. Preprocessing estimators are fitted
on the training partition within each fold; the held-out test partition
is transformed using those fitted training-fold objects. A fresh
estimator is used for each fold.

## 7. Recording-level prediction and evaluation

Each recording contributes five one-second windows per sampling
condition. The model produces class probabilities for each test window.
For each recording, probabilities are averaged across its five windows,
and the predicted class is the class with the highest averaged
probability.

Metrics are calculated at the recording level. The reported metrics
include:

-   Accuracy.
-   Balanced accuracy.
-   Macro-F1.
-   Class-specific recall.
-   Confusion matrices.

The five windows from a recording are not treated as five independent
test recordings. The recording is the evaluation unit.

## 8. Leave-One-Load-Out (LOLO)

### 8.1 Purpose

LOLO evaluates within-dataset performance when one operating load is
held out from model training.

### 8.2 Fold structure

The LOLO assignment contains four folds, one for each operating load.
Per fold:

  Partition     Recordings   Windows per sampling condition
  ----------- ------------ --------------------------------
  Training              27                              135
  Test                   9                               45

Each test fold contains three recordings per class. Across the four
folds, each of the 36 recordings is held out once.

### 8.3 Implementation

The corrected LOLO model script is:

`code/20_run_corrected_three_class_models.py`

Inputs:

-   `data/processed/features_corrected_1hz/three_class/feature_dataset_3class_corrected_1hz.csv`
-   `data/processed/features_corrected_1hz/three_class/lolo_fold_assignments_3class_corrected_1hz.csv`

Outputs are saved in:

`results/corrected_three_class_1hz/`

The output files include fold metrics, recording-level predictions,
condition summaries, and confusion matrices.

### 8.4 Interpretation boundary

LOLO is a held-out-load, recording-separated evaluation within CWRU.
CWRU may reuse seeded faulted physical-bearing configurations across
loads. Consequently, LOLO must not be interpreted as validation on
physically independent unseen bearings.

## 9. Leave-One-Fault-Size-Group-Out (LOFO)

### 9.1 Purpose

LOFO evaluates within-dataset performance when a complete fault-size
group is excluded from training and used for testing.

### 9.2 Fold structure

The held-out groups are 007, 014, and 021.

  ------------------------------------------------------------------------
  Fold         Held-out     Training             Training  Test recordings
               group        groups             recordings 
  ------------ ------------ ------------ ---------------- ----------------
  1            007          014 and 021                24               12

  2            014          007 and 021                24               12

  3            021          007 and 014                24               12
  ------------------------------------------------------------------------

Each fold contains eight training recordings per class and four test
recordings per class. Per sampling condition, this corresponds to 120
training windows and 60 test windows.

### 9.3 Implementation

The fold assignment script is:

`code/22_build_lofo_assignments.py`

It reads:

`data/processed/features_corrected_1hz/three_class/feature_dataset_3class_corrected_1hz.csv`

and writes:

`data/processed/features_corrected_1hz/three_class/lofo_fold_assignments_3class.csv`

The model script is:

`code/23_run_corrected_three_class_lofo_models.py`

It uses the corrected three-class feature dataset and the LOFO
assignment file. Outputs are saved in:

`results/corrected_three_class_lofo/`

### 9.4 Interpretation boundary

LOFO tests transfer across the selected fault-size groups within the
same CWRU dataset. It does not prove generalisation to independent
bearing units, other datasets, or industrial operating environments. The
number of recordings in each class--group combination is four, so
group-level findings should be interpreted cautiously.

## 10. Ablation experiments

### 10.1 LOLO time-domain ablation

Script:

`code/21_run_time_domain_ablation.py`

This experiment evaluates a time-domain feature subset under the
corrected LOLO protocol. Its outputs are stored in:

`results/time_domain_ablation/`

### 10.2 LOFO three-descriptor statistical ablation

Script:

`code/24_run_lofo_amplitude_ablation.py`

This experiment evaluates a selected three-descriptor statistical feature subset
under the LOFO protocol. Its outputs are stored in:

`results/lofo_amplitude_ablation/`

Ablation results are comparisons within the implemented feature subsets
and validation protocols. They should not be interpreted as causal
evidence about individual features or as proof that a particular
sensor-processing choice is universally preferable.

## 11. Execution sequence

Run the following commands from the project root after the raw CWRU
dataset and required original fold-assignment input are in place:

``` powershell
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

Script 19 requires the existing original three-class LOLO assignment
file:

`data/processed/features/three_class/lolo_fold_assignments_3class.csv`

The sequence above describes the dependency order from the inspected
scripts. It does not assert that a fresh end-to-end run has been
completed in a clean environment. Preserve existing outputs before
rerunning scripts that may overwrite them.

## 12. Reproducibility checks and evidence

The project has undergone supporting checks of:

-   Raw-to-processed signal agreement.
-   Anti-aliased and direct-decimation signal generation.
-   RMS calculations from processed signals versus stored feature
    values.
-   Corrected feature reconstruction from raw MATLAB signals.
-   Dataset dimensions, class counts, and sampling-condition counts.
-   Feature/fold metadata consistency.
-   Recording-level separation between training and test partitions.
-   Prediction, metric, confusion-matrix, and summary-statistic
    consistency.

Independent numerical audits of the corrected LOLO and LOFO results
matched the stored metrics within floating-point tolerance.

These checks support numerical and structural consistency of the
inspected outputs. They do not, by themselves, establish complete
historical execution provenance for every script and output file. That
distinction should be documented in the reproducibility audit.

## 13. Methodological limitations

1.  The study uses a selected subset of CWRU recordings rather than a
    broad multi-source bearing population.
2.  The final classification problem contains B, IR, and OR only; normal
    recordings are excluded.
3.  LOLO is held-out-load evaluation within CWRU, not independent
    unseen-bearing validation.
4.  LOFO is held-out fault-size-group evaluation within CWRU, not
    external validation.
5.  Each class--fault-size group contains four recordings, limiting the
    strength of group-level conclusions.
6.  Sampling-rate findings are conditional on the selected recordings,
    signal-processing methods, feature definitions, and model settings.
7.  Comparisons between anti-aliased and no-AA conditions should not be
    generalised into a universal recommendation to remove anti-aliasing.
8.  External-dataset and real-world deployment validation remain outside
    the current protocol.

## 14. Files and outputs relevant to this protocol

  ----------------------------------------------------------------------------------------------------------------------------------------
  Purpose                             File or directory
  ----------------------------------- ----------------------------------------------------------------------------------------------------
  Selected recording manifest         `data/processed/selected_recordings_manifest.csv`

  Prepared signals                    `data/processed/signals/processed_signals.npz`

  Signal index                        `data/processed/signals/processed_signal_index.csv`

  Corrected feature table             `data/processed/features_corrected_1hz/feature_dataset_corrected_1hz.csv`

  Corrected three-class data          `data/processed/features_corrected_1hz/three_class/feature_dataset_3class_corrected_1hz.csv`

  Corrected LOLO assignments          `data/processed/features_corrected_1hz/three_class/lolo_fold_assignments_3class_corrected_1hz.csv`

  LOFO assignments                    `data/processed/features_corrected_1hz/three_class/lofo_fold_assignments_3class.csv`

  Corrected LOLO results              `results/corrected_three_class_1hz/`

  Corrected LOFO results              `results/corrected_three_class_lofo/`

  LOLO time-domain ablation           `results/time_domain_ablation/`

  LOFO three-descriptor ablation             `results/lofo_amplitude_ablation/`
  ----------------------------------------------------------------------------------------------------------------------------------------