# Reproducibility Audit

## 1. Purpose

This report records the reproducibility checks performed on the CWRU
bearing fault-diagnosis project. It distinguishes:

1.  **Verified:** supported by direct inspection, independent
    reconstruction, or numerical comparison described in the project
    audit history.
2.  **Inspected:** supported by source-code or output-structure
    inspection, but not necessarily by a fresh end-to-end execution.
3.  **Not yet established:** evidence is insufficient to claim full
    reproducibility or independent generalisation.

This report is not a certification that a clean installation can
reproduce every historical result from raw data in one uninterrupted
run.

## 2. Overall assessment

The corrected three-class LOLO and LOFO result sets have undergone
substantial structural and numerical auditing. The reported prediction
files, fold metrics, confusion matrices, and condition summaries were
independently checked and matched the stored outputs within
floating-point tolerance.

However, complete historical execution provenance has not been
established for every output. A fresh end-to-end reproduction in a clean
environment has also not been demonstrated as part of the documented
audit. The project should therefore be described as having **substantial
numerical and structural reproducibility evidence, with remaining
provenance and clean-environment verification work**.

## 3. Dataset and signal preparation checks

### 3.1 Selected data

The inspected project records 36 fault recordings for the final
three-class experiments:

-   12 Ball recordings.
-   12 Inner-race recordings.
-   12 Outer-race recordings.
-   Fault-size groups 007, 014 and 021.
-   Four recordings per class and fault-size group.

The broader signal-preparation stage contains 40 recordings, including
four normal recordings. The final three-class modelling dataset excludes
Normal.

The selected fault recordings were identified as 12 kHz drive-end
recordings. The four normal recordings originated at 48 kHz and were
converted to the common 12 kHz reference rate.

### 3.2 Raw-to-processed signal comparison

An independent reconstruction compared the 36 selected fault recordings
against their processed 12 kHz arrays across the seven sampling
conditions. The maximum reported numerical discrepancy was approximately
(4.44 `\times 10`{=tex}\^{-16}), consistent with floating-point
precision.

The four normal recordings were separately understood to require 48
kHz-to-12 kHz conversion. The preprocessing implementation uses
polyphase resampling for this conversion.

A supporting temporary script, `temporary_signal_check.py`, compares raw
and processed signals for the OR class only. It is supplementary and
does not replace the broader 36-recording reconstruction audit.

### 3.3 Sampling-rate conversion checks

Supporting checks inspected:

-   4 kHz anti-aliased reconstruction using
    `resample_poly(signal, 1, 3)`.
-   4 kHz no-AA direct decimation using `original[:, ::3]`.
-   Signal shapes and numerical differences between reconstructed and
    stored arrays.
-   Power comparisons between AA and no-AA conditions.

The reconstruction checks support implementation consistency for the
inspected conditions. The power and aliasing comparisons are exploratory
analyses; they do not establish that anti-aliasing improves
classification performance or that anti-aliasing should be removed in
practical systems.

One exploratory band-power script selects Welch bins rather than
integrating with exact interpolated band boundaries. Its band-specific
results should not be treated as publication-grade exact-boundary
estimates without recalculation.

## 4. Feature extraction checks

### 4.1 Corrected feature extraction

The corrected extraction script is
`code/18_extract_corrected_features.py`.

Inspected settings include:

-   Five one-second windows per recording.
-   Seven sampling conditions.
-   A common 0--1500 Hz frequency range.
-   A common 3 Hz interpolation grid including exact band boundaries.
-   Nine time-domain features.
-   Sixteen frequency-domain features.
-   25 model features in total.

The native Welch frequency spacing is approximately 1 Hz for one-second
windows. The common interpolation grid is 3 Hz. The directory and file
naming convention includes `1hz`, but that name must not be interpreted
as the common interpolation-grid spacing.

### 4.2 Independent reconstruction

The corrected feature table was independently reconstructed from raw
MATLAB data. The largest reported numerical feature discrepancy was
approximately (1.71 `\times 10`{=tex}\^{-13}), which is negligible for
the audited calculations.

The corrected extraction output contains 1,400 rows for 40 recordings
across seven conditions and five windows. The final fault-only
three-class dataset contains 1,260 rows for 36 recordings.

### 4.3 RMS checks

A full-dataset supporting check recalculates RMS from the processed
signal arrays and compares the result with stored feature values over
the expected 40 × 7 × 5 combinations.

A separate OR-only one-second RMS check provides additional targeted
verification. The full-dataset check is broader; the OR-only check is
supplementary.

The full-RMS script assumes each recording/condition has five matching
feature rows before indexing them. It should be made more defensive if
retained as a reusable automated test.

## 5. Corrected three-class dataset integrity

The corrected three-class feature table was independently inspected.

  Check                                         Audited result
  ------------------------------------------- ----------------
  Rows                                                   1,260
  Columns                                                   37
  Unique recordings                                         36
  Classes                                            B, IR, OR
  Rows per class                                           420
  Sampling conditions                                        7
  Rows per sampling condition                              180
  Windows per recording and condition                        5
  Duplicate recording-condition-window keys                  0

The 37 columns include metadata and 25 model features. The numeric
metadata field `fault_size` must not be counted as a model feature.

No missing or infinite values were found in the audited model-feature
columns.

The dataset-build validation report records:

-   36 unique recordings.
-   12 recordings per class.
-   Four recordings per class and fault-size group.
-   Seven sampling conditions.
-   25 model features.
-   No train/test recording overlap in the corrected LOLO assignments.
-   Consistency between feature and fold recording identifiers, class
    labels and load metadata.

The dataset builder's corrected LOLO assignments are derived from the
existing original three-class LOLO assignments. This lineage should
remain explicit in documentation.

## 6. LOLO audit

### 6.1 Fold structure

The corrected LOLO design has four folds. Each fold contains:

-   27 training recordings.
-   9 test recordings.
-   135 training windows per sampling condition.
-   45 test windows per sampling condition.
-   Three test recordings per class.

Each of the 36 recordings appears in a test partition once across the
four folds.

### 6.2 Prediction and metric integrity

The corrected LOLO prediction file contains 1,008 rows, corresponding to
36 recordings × 7 sampling conditions × 4 models.

The audited evaluation structure contains 112 fold/model/condition
evaluations: 4 folds × 7 conditions × 4 models.

Checks found:

-   No duplicate prediction keys for recording, condition, model and
    fold.
-   Nine test recordings per evaluation group.
-   Prediction and probability records aligned with the expected
    recording-level evaluations.
-   Independently recalculated fold metrics and confusion matrices
    matched stored values.
-   Recalculated summary means and sample standard deviations matched
    the stored summary values.

The summary audit compared 140 numerical values across macro-F1 mean and
standard deviation, balanced-accuracy mean and standard deviation, and
accuracy mean. No mismatches were found. The maximum reported numerical
difference was approximately (5.6 `\times 10`{=tex}\^{-17}).

### 6.3 Interpretation limitation

LOLO is a held-out-load, recording-separated evaluation within CWRU.
Since seeded faulted physical-bearing configurations may recur across
operating loads, this is not a strict unseen-bearing evaluation.

## 7. LOFO audit

### 7.1 Fold structure

The corrected LOFO design contains three folds:

  Fold   Held-out group     Training recordings   Test recordings
  ------ ---------------- --------------------- -----------------
  1      007                                 24                12
  2      014                                 24                12
  3      021                                 24                12

Each fold contains eight training recordings per class and four test
recordings per class. This corresponds to 120 training windows and 60
test windows per sampling condition.

The fold assignment file contains 108 rows: 36 recordings represented
across three fold assignments. The held-out group is excluded from
training in its corresponding fold.

### 7.2 Prediction and metric integrity

The corrected LOFO prediction file contains 1,008 rows, corresponding to
36 recordings × 7 sampling conditions × 4 models.

The audited evaluation structure contains 84 fold/model/condition
evaluations: 3 folds × 7 conditions × 4 models.

Checks found:

-   No duplicate prediction keys for recording, condition, model and
    fold.
-   Twelve test recordings per evaluation group.
-   Each evaluation group contains all three classes.
-   No held-out recording or held-out fault-size group appears in its
    training partition.
-   Independently recalculated accuracy, macro-F1, balanced accuracy and
    confusion matrices matched stored values.
-   Recalculated summary values matched the stored summary values.

The summary audit compared 140 numerical values across the same five
summary statistics used for LOLO. No mismatches were found. The maximum
reported numerical difference was approximately (5.6
`\times 10`{=tex}\^{-17}).

### 7.3 Interpretation limitation

LOFO tests held-out fault-size groups within the selected CWRU dataset.
It does not establish independent physical-bearing generalisation or
external-dataset validity. Each class--fault-size group contains only
four recordings, so group-level conclusions require caution.

## 8. Model implementation inspection

The corrected LOLO and LOFO scripts were inspected for the following
implementation properties:

-   Explicit selection of the 25 model features.
-   Exclusion of metadata, including fault size, from the model
    predictors.
-   Fresh estimator instances for each fold.
-   Training-fold fitting of imputation and scaling steps.
-   Prediction at window level followed by probability averaging at
    recording level.
-   Recording-level metric calculation.
-   Checks for consistent test-recording class, load and five-window
    structure.

The model configurations inspected include Logistic Regression, RBF SVM,
Random Forest and XGBoost. This is source-code inspection evidence; it
should not be presented as a substitute for a clean-environment rerun.

## 9. Summary of audit status

  -----------------------------------------------------------------------
  Area                    Status                  Evidence /
                                                  qualification
  ----------------------- ----------------------- -----------------------
  Selected recording      Verified by prior       36 fault recordings; 4
  structure               dataset and manifest    normal recordings in
                          audits                  broader preparation

  Raw-to-processed fault  Independently checked   Maximum reported
  signal agreement                                difference
                                                  approximately 4.44 ×
                                                  10⁻¹⁶

  Corrected feature       Independently checked   Maximum reported
  reconstruction                                  difference
                                                  approximately 1.71 ×
                                                  10⁻¹³

  Corrected dataset       Verified                1,260 rows; 36
  structure                                       recordings; 25 model
                                                  features

  LOLO fold separation    Verified                No recording overlap;
                                                  each recording tested
                                                  once

  LOLO predictions and    Independently           No summary mismatches
  metrics                 recalculated            

  LOFO fold separation    Verified                Held-out group excluded
                                                  from training

  LOFO predictions and    Independently           No summary mismatches
  metrics                 recalculated            

  Model preprocessing     Inspected in source     Fold-fitted
  design                                          transformations

  Exploratory aliasing    Inspected / exploratory Not proof of
  analyses                                        classification benefit

  Historical              Not fully established   Current code inspection
  script-to-output                                cannot prove exact
  provenance                                      historical execution
                                                  version

  Clean-environment       Not yet established     Fresh full reproduction
  end-to-end rerun                                not demonstrated in
                                                  this audit

  External-dataset        Not performed           Outside current
  validation                                      experimental scope

  Independent             Not established         Not supported by the
  physical-bearing                                current CWRU split
  validation                                      design
  -----------------------------------------------------------------------

## 10. Remaining reproducibility work

The following actions are recommended before claiming full
reproducibility:

1.  Preserve a read-only copy of the current validated outputs.
2.  Record SHA-256 hashes for the core scripts, input data files, fold
    assignments and principal result files.
3.  Record the exact Python and dependency versions used for the
    historical model runs.
4.  Create a clean virtual environment and verify that
    `requirements.txt` installs successfully.
5.  Verify that the raw dataset directory and required original LOLO
    fold-assignment input are available.
6.  Execute the pipeline in dependency order in the clean environment,
    preferably into a separate output location so existing validated
    results are not overwritten.
7.  Compare regenerated predictions, fold metrics, confusion matrices
    and summaries against the preserved results.
8.  Record any differences, warnings, manual steps or unavailable
    inputs.
9.  Archive the final audit log and hashes alongside the manuscript and
    code.

A fresh rerun should not be undertaken by overwriting the only copy of
the current results.

## 11. Claims that are and are not supported

### Supported by the current audit evidence

-   The inspected corrected three-class dataset has the expected
    dimensions and class structure.
-   The corrected feature extraction was independently reconstructed
    with very small numerical discrepancies.
-   The audited LOLO and LOFO fold structures satisfy their
    recording-level separation rules.
-   Stored LOLO and LOFO predictions and summary metrics agree with
    independent numerical recalculations within floating-point
    tolerance.
-   The inspected model scripts exclude metadata from the model feature
    matrix and fit preprocessing within training folds.

### Not established by the current audit

-   That every historical output was generated by the exact current
    source-code version.
-   That a clean installation can reproduce every output from raw files
    without intervention.
-   That the models generalise to physically independent bearings.
-   That the models generalise to external datasets or industrial
    operating conditions.
-   That anti-aliasing or no-AA processing is universally superior.
-   That the best-performing observed sampling condition is universally
    optimal.

## 12. Audit conclusion

The corrected CWRU three-class LOLO and LOFO experiments have
substantial structural and numerical audit support. Independent
reconstruction and recalculation checks found close agreement with the
stored signal, feature, prediction and metric outputs.

The strongest defensible conclusion is that the inspected corrected
datasets, fold assignments and reported result tables are internally
consistent under the documented evaluation procedures. Full
reproducibility remains conditional on establishing historical execution
provenance and completing a clean-environment end-to-end rerun. The
study's generalisation claims must remain limited to held-out loads and
held-out fault-size groups within the selected CWRU dataset.