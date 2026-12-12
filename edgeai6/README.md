# edgeai6 — Reproducible 6-channel UCI-HAR TinyML benchmark

Four compact architectures trained on the same 6-channel UCI-HAR input, with
five seeds, float32 + full-int8 TensorFlow Lite exports, interpreter-based
test evaluation, and a single results table.  Intended for later deployment on
ESP32 / ESP32-S3 with TensorFlow Lite Micro.

The official test set is used **once** per exported model, after training is
complete.  It is never used for early stopping, model selection, or tuning.

---

## 1. Benchmark environment (verified)

| Item | Value |
|---|---|
| Laptop CPU | AMD Ryzen 5 8645HS (6 cores / 12 threads), Radeon 760M iGPU |
| Discrete GPU | **NVIDIA GeForce RTX 4050 Laptop GPU**, 6 GB, compute capability 8.9 |
| Windows driver | 621.24 (CUDA UMD 13.5); WSL reports NVIDIA-SMI 620.73.02 |
| OS | Windows 11 Home 10.0.26300 + **WSL2 Ubuntu 24.04** (kernel 6.18) |
| Python | 3.12.3 (WSL2), virtualenv at `~/.venvs/edgeai6` |
| TensorFlow | **2.22.0** (`tensorflow[and-cuda]`, Linux) |
| Keras | 3.16.0 |
| CUDA/cuDNN | CUDA 12.9 runtime + cuDNN 9.29 (installed by the pip extra) |
| Training precision | float32 (no mixed precision, no QAT) |

**Why WSL2?** Native Windows TensorFlow builds from 2.11 onward are CPU-only.
The supported GPU path for this laptop is WSL2 with the Linux
`tensorflow[and-cuda]` wheel.  TensorFlow itself verifies the device: it reports
`NVIDIA GeForce RTX 4050 Laptop GPU`, runs an eager GPU matmul, and performs a
Keras training step that raises the GPU allocator peak before the benchmark
starts.  GPU usage is therefore **verified**, not merely detected.

---

## 2. Dataset setup

Extract the official UCI-HAR dataset so the usual layout exists:

```text
UCI HAR Dataset/
├── train/
│   ├── Inertial Signals/
│   ├── subject_train.txt
│   └── y_train.txt
└── test/
    ├── Inertial Signals/
    ├── subject_test.txt
    └── y_test.txt
```

This checkout already contains the dataset at
`EdgeAI-main/EdgeAI-main/UCI HAR Dataset`.  The benchmark default is
`./UCI HAR Dataset`; if that path is missing, `run_all.py` also checks the
existing nested location and prints which path it used.  Nothing is copied or
modified.

### Channels and scaling

Input shape is `(N, 128, 6)`, in exactly this order:

| Index | Channel |
|---:|---|
| 0 | `total_acc_x` |
| 1 | `total_acc_y` |
| 2 | `total_acc_z` |
| 3 | `body_gyro_x` |
| 4 | `body_gyro_y` |
| 5 | `body_gyro_z` |

`body_acc` is deliberately **not** used.  `total_acc` retains gravity, which is
essential for SITTING / STANDING / LAYING.  A pre-scaling assertion checks that
channels 0–2 have a clearly non-zero mean and variance.

One global mean/std per channel is computed over axes `(0, 1)` of the training
windows only and applied identically to validation and test.  Per-window
normalisation is never performed.  The validation-fold scaler is fitted on the
5551-window training fold; the final scaler is refitted on all 7352 official
training windows and saved to `results/scaler.json` with its source, window
count, and a content fingerprint.

Validation is the fixed `GroupShuffleSplit(n_splits=1, test_size=0.2,
random_state=42)` by subject over the official training split (16 training
subjects / 5 validation subjects, 5551 / 1801 windows).  Only model
initialisation varies across seeds.

---

## 3. Models

All models take `(128, 6)` and output a 6-class softmax.  Every builder asserts
the parameter budget (≤ 25,000; the TCN also requires ≥ 12,000).

| Model | Source | Params | MACs |
|---|---|---:|---:|
| `res_se_cnn` | port of `laying_target_experiment.py::build_model` | 20,630 | 675,712 |
| `dws_cnn` | port of `depthwise_separable_experiment.py` | 11,908 | 311,424 |
| `cnn_gru` | port of `cnn_gru_experiment.py` (unrolled 4-step GRU) | 24,454 | 201,088 |
| `tcn` | new dilated TCN | 23,846 | 2,863,200 |

MACs count Conv1D/Conv2D, depthwise, separable, and dense layers; for the
unrolled GRU the three gate matmuls are counted per timestep.

### TCN details

- Kernel size 3; residual blocks with dilations `1, 2, 4, 8, 16`.
- Two dilated convolutions per residual block, BatchNorm + ReLU, 1×1
  projection when channels change, GlobalAveragePooling, Dense(6, softmax).
- Receptive field is computed and asserted: **129 samples ≥ 128**.
- Dilation uses a small `DilatedConv2D` layer that calls `tf.nn.conv2d` on a
  reshaped `(1, T, C)` tensor with `dilations=(1, d, 1, 1)`.  Keras 3's
  `Conv2D` uses `tf.nn.convolution`, which emits
  `SpaceToBatchND → Conv2D → BatchToSpaceND`; the custom layer avoids that.
  The int8 TCN graph contains a native dilated `CONV_2D` and **no**
  `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND`.

---

## 4. Training protocol

Per model and seed (`42, 43, 44, 45, 46`):

1. **Train-fold fit.** Fit the scaler on the 5551-window training fold; train
   on that fold with early stopping on the subject-held-out `val_loss`.
   - Adam, lr `1e-3`
   - Categorical cross-entropy, `label_smoothing=0.05`
   - batch size 64
   - max 30 epochs
   - `ReduceLROnPlateau(factor=0.5, patience=5)`
   - `EarlyStopping(patience=12, restore_best_weights=True)`
2. **Final fit — chosen approach.** This follows the existing
   `laying_target_experiment.py` final-fit style: refit the scaler on **all
   7352 official-training windows**, rebuild the model from scratch with the
   same seed, and train for up to 30 epochs with callbacks monitoring the
   training `loss` (no validation data).  This keeps the benchmark comparable
   with the existing experiments.
3. **Single official-test evaluation** of both exported TFLite models.

No class weights.  No SITTING weighting.  No per-window normalisation.
`tf.keras.utils.set_random_seed(seed)` is called before every fit; a fresh
session is created for the validation and final models.

---

## 5. GPU detection, verification, and failure policy

`--device gpu` is the default and is a hard requirement.

1. `tf.config.list_physical_devices("GPU")` must show the dGPU.
2. `tf.config.experimental.set_memory_growth(..., True)` is enabled for every
   visible GPU before the allocator initialises (no full pre-allocation).
3. The selected physical/logical devices are printed.
4. Verification runs:
   - a 1024×1024 eager `tf.matmul` under `/GPU:0` and checks the tensor’s
     device;
   - a small Keras model forward + training step, checking that the GPU
     allocator peak grows by at least 1 MB.
5. Training prints the first model variable’s device and the actual execution
   device.  The hardware report is saved to `results/hardware_info.txt`.

If any step fails, the run raises a detailed error telling you to check the
NVIDIA driver, WSL2 GPU passthrough (`/dev/dxg`), and the
`tensorflow[and-cuda]` installation.  It **never** silently trains on the CPU.

For debugging only:

```bash
python -m edgeai6.run_all --data "UCI HAR Dataset" --out results --device cpu
```

This prints a prominent CPU-only warning and disables GPU visibility.  It must
never be selected automatically.

### Reproducibility notes

- Python, NumPy, and TensorFlow seeds are set per run with
  `tf.keras.utils.set_random_seed(seed)`.
- `tf.config.experimental.enable_op_determinism()` is requested before training
  and reported in the console and hardware file.
- Some GPU reductions/atomics may still vary slightly with the CUDA/cuDNN
  build, and cuDNN algorithm selection is not guaranteed to be bit-identical
  across machines.  Re-running on the same machine is expected to be stable,
  but results should not be assumed bitwise-identical across different GPUs or
  CPU-only runs.
- TFLite conversion, int8 quantisation, interpreter evaluation, and op
  inspection run on the CPU and are deterministic.

---

## 6. Running

### Quick smoke test (1 seed, 3 epochs)

From a WSL2 terminal:

```bash
cd /mnt/d/Files/ResearchPapers/tinymlHAR
~/.venvs/edgeai6/bin/python -m edgeai6.run_all \
  --data "UCI HAR Dataset" --out results --quick
```

Quick-mode numbers are a smoke test only, not benchmark results.

### Full benchmark (5 seeds, 30 epochs)

```bash
cd /mnt/d/Files/ResearchPapers/tinymlHAR
~/.venvs/edgeai6/bin/python -m edgeai6.run_all \
  --data "EdgeAI-main/EdgeAI-main/UCI HAR Dataset" \
  --out results
```

The `--data "UCI HAR Dataset"` form also works because the loader falls back to
the existing nested dataset and prints the resolved path.

### Environment setup (WSL2, already done on this laptop)

```bash
python3 -m venv ~/.venvs/edgeai6
~/.venvs/edgeai6/bin/pip install -r edgeai6/requirements.txt
```

Do not install `tensorflow-gpu` or a second CUDA/cuDNN stack alongside the pip
wheels.  The `tensorflow[and-cuda]` extra provides the versions that TF 2.22.0
expects.

---

## 7. Outputs

```text
results/
├── per_run.csv                 # one row per model × seed × precision
├── summary.csv                 # one row per model × precision, mean/std over seeds
├── scaler.json                 # final global mean/std + provenance (for ESP32 firmware)
├── hardware_info.txt           # CPU/GPU/driver/TF/determinism report
├── ops_<model>.txt             # int8 TFLite op list + Analyzer dump (first seed)
├── confusion_matrix_<model>_int8_seed42.png
└── models/
    ├── <model>_seed<seed>_float32.tflite
    └── <model>_seed<seed>_int8.tflite
```

`per_run.csv` columns: `model, seed, precision, accuracy, macro_f1,
f1_walking, f1_walking_upstairs, f1_walking_downstairs, f1_sitting,
f1_standing, f1_laying, tflite_size_kib`.

`summary.csv` includes the mean and sample standard deviation (`ddof=1`) of
accuracy, macro F1, and each per-class F1, plus params, MACs, and mean TFLite
size.  Quick mode has one seed, so its standard deviations are zero.

Sanity checks fail loudly on wrong split sizes/shapes, missing gravity,
scaler provenance mismatch, parameter-budget violations, or missing GPU
initialisation.  A warning is printed whenever LAYING F1 < 0.98, which usually
means the gravity/tilt signal was lost.

---

## 8. Git ignore suggestion

Do not overwrite an existing `.gitignore`.  Suggested additions are in
`edgeai6/gitignore.suggested`:

```gitignore
UCI HAR Dataset/
UCI HAR Dataset.zip
**/UCI HAR Dataset/
**/UCI HAR Dataset.zip
results/
**/results/
__pycache__/
*.pyc
.venv/
```
