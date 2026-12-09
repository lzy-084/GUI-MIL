# GUI-MIL: A graph-based multi-instance learning model for patient-level gastric ulcer screening in ultrasound images

## Highlights

- The first deep learning study for patient-level gastric ulcer screening.
- A currently largest dataset for patient-level gastric screening in ultrasound images.
- Multi-instance learning via graph-based inter-image feature fusion.
- The model outperforms multiple baselines in three clinical datasets.
- Image-level interpretability via a Leave-One-Node-Out strategy.

## Overview

GUI-MIL is a graph-based multiple-instance learning model for patient-level gastric ulcer screening from ultrasound images. A frozen USFM encoder extracts a feature vector from each image. For each patient, GUI-MIL represents the images as nodes in a graph, fuses their features through graph message passing, and uses attention pooling to classify the patient.

![GUI-MIL architecture and workflow](./GUI-MIL/Figure3_400dpi.png)

## Code organization

The [`GUI-MIL/util/`](GUI-MIL/util/) directory contains the experiment scripts.

- **Ablation studies.** `run_graph_ablation.py`, `run_readout_ablation.py`, and `run_sampling_ablation.py` evaluate graph configurations, readout methods, and patient sampling strategies.
- **Constructed patient bag experiments.** `patient_cohort_evaluation/` and `patient_attribution_evaluation/` contain scripts for constructing and evaluating patient bags.
- **External test.** `external_patient_inference/` prepares the input manifest, extracts USFM features, runs the trained GUI-MIL model, and computes patient-level metrics.

## External Test

Run this workflow with the prepared external dataset and the trained GUI-MIL checkpoint.

### 1. Environment setup

Use the [external-review-environment.yml](GUI-MIL/external-review-environment.yml) and the [requirements.txt](GUI-MIL/requirements.txt) to configure the USFM environment for the external evaluation.

### 2. Prepare the data and checkpoints

Place the following files directly in `GUI-MIL/`.

| File | Purpose |
| --- | --- |
| `external_deidentified.zip` | [Download the external test dataset from Zenodo](https://zenodo.org/records/24972571). The archive contains de-identified ultrasound images grouped by reference class and patient. |
| `USFM_latest.pth` | Pretrained USFM encoder weights, available from the [official USFM repository](https://github.com/openmedlab/USFM). |
| `GUI-MIL_best.pt` | Trained GUI-MIL checkpoint for patient-level inference. |

From the repository root, extract the archive into `GUI-MIL/data/external_deidentified/`.

```bash
GUI_MIL_ROOT="$(cd ./GUI-MIL && pwd -P)"
EXT_ROOT="$GUI_MIL_ROOT/data/external_deidentified"
mkdir -p "$EXT_ROOT"
python -m zipfile -e "$GUI_MIL_ROOT/external_deidentified.zip" "$EXT_ROOT"
```

The extracted directories should be `data/external_deidentified/gastritis/` and `data/external_deidentified/ulcer/` under `GUI-MIL/`. Each immediate subdirectory of a class directory is one patient bag. The preparation script assigns patient-level labels of 0 for gastritis and 1 for gastric ulcer from those directories.

### 3. Run the external evaluation

Run the following block from the repository root, where this README and the `GUI-MIL/` directory are located. If the checkpoints are stored elsewhere, set `USFM_CKPT` and `GRAPH_CKPT` to their actual paths.

```bash
(
set -euo pipefail

GUI_MIL_ROOT="$(cd ./GUI-MIL && pwd -P)"
EXT_ROOT="$GUI_MIL_ROOT/data/external_deidentified"
USFM_CKPT="$GUI_MIL_ROOT/USFM_latest.pth"
GRAPH_CKPT="$GUI_MIL_ROOT/GUI-MIL_best.pt"

SCRIPTS="$GUI_MIL_ROOT/util/external_patient_inference"
PIPELINE="$SCRIPTS/run_external.py"
DEVICE="cuda:0"

mkdir -p "$GUI_MIL_ROOT/outputs"
RUN="$(mktemp -d "$GUI_MIL_ROOT/outputs/external_run_XXXXXX")"

# 1. Generate the image manifest and patient labels.
python -u "$SCRIPTS/prepare_external_inputs.py" \
    --data-root "$EXT_ROOT" \
    --labels-from-folders \
    --output-root "$RUN/input"

# 2. Extract ultrasound image features.
python -u "$PIPELINE" extract \
    --manifest "$RUN/input/manifest.csv" \
    --usfm-repo-root "$GUI_MIL_ROOT" \
    --ckpt "$USFM_CKPT" \
    --output-root "$RUN/features" \
    --device "$DEVICE" \
    --batch-size 32

# 3. Predict a label for each patient.
python -u "$PIPELINE" predict \
    --feature-root "$RUN/features" \
    --model-script "$GUI_MIL_ROOT/util/run_graph_ablation.py" \
    --project-root "$GUI_MIL_ROOT" \
    --checkpoint "$GRAPH_CKPT" \
    --output-root "$RUN/results" \
    --device "$DEVICE" \
    --threshold 0.5

# 4. Evaluate predictions against the reference labels.
python -u "$PIPELINE" evaluate \
    --predictions "$RUN/results/patient_predictions.csv" \
    --labels "$RUN/input/labels_by_bag_id.csv" \
    --source external_cropped \
    --source external_positive \
    --reference-basis "Patient-level reference classes from the released dataset folders" \
    --output-root "$RUN/evaluation"

printf 'Metrics: %s\n' "$RUN/evaluation/metrics.json"
)
```

### 4. Read the results

Every run creates a new `GUI-MIL/outputs/external_run_*` directory.

| File relative to the run directory | Contents |
| --- | --- |
| `input/manifest.csv` | One row per input image, with a patient bag ID. |
| `input/labels_by_bag_id.csv` | Reference label for each patient bag. |
| `features/features.npy` | A 768-dimensional USFM feature vector per image. |
| `results/patient_predictions.csv` | One prediction per patient bag. |
| `results/lono_scores.csv` | Image-level leave-one-node-out attribution scores. |
| `evaluation/metrics.json` | Balanced accuracy, ulcer sensitivity, specificity, precision, and F1-score. |
| `evaluation/evaluated_patients.csv` | Predictions paired with the reference labels used to compute the metrics. |


