# BeatRhythm-TTA

**BeatRhythm-TTA** is an ECG-tailored **test-time adaptation (TTA)** framework for robust **12-lead, multi-label ECG classification** under domain shift.  
Motivated by ECG’s **artifact-prone recordings** and **hierarchical beat–rhythm semantics**, BeatRhythm-TTA introduces two complementary components:

1) **SQI-gated self-training:** a reliability-aware teacher–student scheme that selectively enables (or down-weights) pseudo-label supervision based on teacher confidence and a lightweight **signal quality index (SQI)**, preventing harmful adaptation on noisy segments.

2) **Beat–rhythm consistency regularization:** a physiologically grounded constraint that preserves semantics at two temporal scales by enforcing **rhythm-level (global)** and **beat-level** agreement between time-aligned views during adaptation.

This repository provides a PyTorch implementation of BeatRhythm-TTA, source-only evaluation, and the offline/online TTA evaluation pipeline.


---

## Setup

### 1) Environment

```
pip install -r requirements.txt
# otherwise install your dependencies manually, e.g.
pip install torch torchvision torchaudio
pip install hydra-core omegaconf wfdb numpy scipy pandas scikit-learn tqdm matplotlib seaborn
```

---

## Data & Preprocessing

### Supported datasets (example configs)
- **PTB-XL** (source)
- **CPSC2018** (target)
- **Georgia** (target)

Paths are configured in:
- `configs/dataset/ptbxl.yaml`
- `configs/dataset/cpsc.yaml`
- `configs/dataset/georgia.yaml`

Due to dataset licenses and storage size, ECG waveforms are not redistributed in this repository. Please download PTB-XL, CPSC2018, and Georgia from the PhysioNet/CinC 2020 resources and set the paths via environment variables or dataset configs.

Set these environment variables or override the Hydra fields directly:

```bash
export ECGTTA_DATA_DIR=/path/to/Dataset
export ECGTTA_PROCESSED_DIR=/path/to/ecg_processed
export ECGTTA_OUTPUT_DIR=outputs/ecgtta_outputs
export ECGTTA_SOURCE_MODEL_PTBXL=/path/to/checkpoints/ptbxl_best_model.pth
```

### Input shape and resampling
The dataset loader produces signals of shape **(C, T)** per record, collated to **(B, C, T)**.

From the provided configs:
- `resample_rate: 500`
- `target_length: 5000`

So the model sees **500 Hz** signals of **10 seconds** (5000 samples) per lead.

Implementation details are in `src/datasets/ecg.py`:
- WFDB load
- resample to `resample_rate`
- center crop or zero-pad to `target_length`
- optional transforms (e.g., z-score normalization)

### Shared-6 label space
For `task=cls_6class`, the shared 6 diagnostic labels are:
- **Atrial fibrillation**
- **First-degree atrioventricular block**
- **Left bundle branch block**
- **Right bundle branch block**
- **Premature atrial contraction**
- **Normal sinus rhythm**

---

## R-peaks (Required for SQI / beat consistency)

BeatRhythm-TTA uses `r_peaks` to:
- compute **beat-wise SQI**
- pool beat-centric features for **beat consistency**

### How `r_peaks` are provided
The dataloader collate function (`src/datasets/ecg.py::ecg_collate_fn`) packs R-peaks into:
- `batch["r_peaks"]`: **LongTensor (B, K)** padded with `-1`

Your method reads it via `Adapter.set_batch(batch)` and parses it internally.

### Precomputing R-peaks
Scripts:
- `scripts/data_process/precompute_rpeaks.py`
- `scripts/data_process/precompute_rpeaks.sh`

Example:

```bash
python scripts/data_process/precompute_rpeaks.py \
  --csv /PATH/TO/all.csv \
  --out /PATH/TO/rpeaks_TARGET.npz \
  --fs 500 \
  --lead auto
```

Then set `dataset.rpeaks_path` in the corresponding dataset config.

---

## Running Experiments

All runs are driven by **Hydra** overrides through `main.py`.

### 0) Check configuration

```bash
python main.py --help
python main.py -c job
```

### 1) Train a source model (example)
A provided training script exists:

```bash
bash scripts/train/train_6class_ptbxl.sh
```

Training behavior is controlled by:
- `task.mode=train`
- `training/default.yaml`
- `model/resnet1d.yaml`

### 2) Offline TTA evaluation (source → target)
Use the provided script:

```bash
bash scripts/test/test_offline.sh
```

It runs (by default):
- source = `ptbxl`
- targets = `cpsc`, `georgia`
- method = `beatrhythmtta`

Manual command example:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
  task.mode=test \
  task=cls_6class \
  dataset=cpsc \
  test=ptbxl \
  name_source=ptbxl \
  method=beatrhythmtta
```

### 3) Online TTA evaluation
Use:

```bash
bash scripts/test/test_online.sh
```

Key online knobs (see `scripts/test/test_online.sh`):
- `method.online_k`: number of internal update steps per sample
- `method.episodic`: `true` = reset per sample, `false` = continual
- `evaluation.batch_size`: online typically uses `1`

Continual online protocol:

```bash
GPU=0 SRC=ptbxl METHOD=beatrhythmtta ONLINE_K=5 EPISODIC=false \
  bash scripts/test/test_online.sh
```

Independent online protocol:

```bash
GPU=0 SRC=ptbxl METHOD=beatrhythmtta ONLINE_K=10 EPISODIC=true RESET_SCOPE=sample \
  bash scripts/test/test_online.sh
```

By default, the online script evaluates `ptbxl` source against `georgia` and `cpsc` targets.

---

## Methods

### Source Only
- Config: `configs/method/source_only.yaml`
- Code: `src/method/source_only.py`

### BeatRhythm-TTA
- Config: `configs/method/beatrhythmtta.yaml`
- Code: `src/method/beatrhythmtta.py`

Key components:
1) **SQI-gated pseudo-labeling**: an EMA teacher produces pseudo labels from a clean/weak view, and the student is supervised on a time-aligned augmented view with confidence and SQI gating.
2) **Dual-level beat–rhythm consistency**: enforces agreement between clean and augmented views at both the **rhythm (global)** level and the **beat** level (R-peak centered pooling), where beat-level terms are weighted by beat-wise SQI.

Important hyperparameters (from `configs/method/beatrhythmtta.yaml`):
- `lambda_global`: weight of rhythm/global consistency
- `lambda_beat`: weight of beat consistency
- `tau_q`: sample SQI threshold (pseudo-label gating)
- `hard_sqi_gate`: if `true`, blocks pseudo-label updates when SQI < tau_q
- `pos_th`, `neg_th`: confidence thresholds for multi-label pseudo labels
  - Note: in the provided config, `pos_th=0.7` and `neg_th=0.3` correspond to the confidence threshold `tau_c=0.2` used in the paper, i.e., pseudo-labels are used when predictions are sufficiently far from 0.5.

---

## Outputs

Test runs write to Hydra’s output directory (see `configs/config.yaml` → `work_dir`).
`src/evaluation/run_test.py` saves:
- metrics JSON (macro-F1, macro-AUC, per-class metrics, etc.)
- optional plots (depending on flags)

---


