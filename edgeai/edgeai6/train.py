"""Training protocol for one (model, seed) pair.

Protocol (kept comparable with the existing experiments)
--------------------------------------------------------
(a) Fit the scaler on the training fold and train on that fold with
    EarlyStopping on the subject-held-out ``val_loss`` (max 30 epochs).
(b) Follow the existing ``laying_target_experiment.py`` final-fit approach:
    refit the scaler on ALL official-training windows, rebuild the model from
    scratch with the same seed, and train for up to the maximum epoch count
    with callbacks monitoring the training ``loss`` (no validation data).
(c) Export float32/int8 TFLite and evaluate ONCE on the official test set.

The official test set is never used for early stopping, model selection, or
tuning.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from . import export, gpu
from .data import (
    ACTIVITY_NAMES,
    NUM_CLASSES,
    SIGNAL_CHANNELS,
    Scaler,
    UciHarData,
)
from .models import MODEL_BUILDERS, count_macs

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30
SEEDS = (42, 43, 44, 45, 46)


def configure_seed(seed: int) -> None:
    """Reset the session and set Python/NumPy/TensorFlow seeds."""

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)


def training_callbacks(monitor: str) -> list[tf.keras.callbacks.Callback]:
    return [
        ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=5, verbose=0),
        EarlyStopping(
            monitor=monitor,
            patience=12,
            restore_best_weights=True,
            verbose=0,
        ),
    ]


def _dataset(
    X: np.ndarray,
    y_one_hot: np.ndarray,
    *,
    seed: int | None = None,
    shuffle: bool = False,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices((X, y_one_hot))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(X), seed=seed, reshuffle_each_iteration=True
        )
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def _gpu_peak_note() -> None:
    logical = tf.config.list_logical_devices("GPU")
    if not logical:
        return
    name = logical[0].name.split("device:")[-1]
    try:
        info = tf.config.experimental.get_memory_info(name)
        print(
            f"[gpu] allocator current={info['current'] / 2**20:.1f} MiB "
            f"peak={info['peak'] / 2**20:.1f} MiB"
        )
    except Exception:
        pass


def _prepare_arrays(
    data: UciHarData, train_idx: np.ndarray, val_idx: np.ndarray
):
    X_train_raw = data.X_train[train_idx]
    X_val_raw = data.X_train[val_idx]
    y_train = data.y_train[train_idx]
    y_val = data.y_train[val_idx]

    val_scaler = Scaler().fit(X_train_raw, source="train_fold")
    val_scaler.assert_fitted_on(X_train_raw, source="train_fold")
    X_train = val_scaler.transform(X_train_raw)
    X_val = val_scaler.transform(X_val_raw)

    y_train_one_hot = to_categorical(y_train, num_classes=NUM_CLASSES)
    y_val_one_hot = to_categorical(y_val, num_classes=NUM_CLASSES)
    return (
        X_train,
        X_val,
        y_train,
        y_val,
        y_train_one_hot,
        y_val_one_hot,
        val_scaler,
    )


def run_single(
    model_name: str,
    seed: int,
    data: UciHarData,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir: Path,
    *,
    max_epochs: int = MAX_EPOCHS,
    write_ops: bool = False,
    save_confusion: bool = False,
    verbose: int = 2,
) -> dict:
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model {model_name!r}")

    out_dir = Path(out_dir)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"[run] model={model_name} seed={seed} max_epochs={max_epochs}")
    print("=" * 78)

    # ------------------------------------------------------------------
    # (a) training-fold fit with subject-held-out early stopping
    # ------------------------------------------------------------------
    configure_seed(seed)
    (
        X_train,
        X_val,
        y_train,
        y_val,
        y_train_one_hot,
        y_val_one_hot,
        val_scaler,
    ) = _prepare_arrays(data, train_idx, val_idx)
    print(
        "[train] scaler fitted on train_fold only: "
        f"{val_scaler.n_windows_} windows, source={val_scaler.source_}"
    )

    train_ds = _dataset(
        X_train, y_train_one_hot, seed=seed, shuffle=True
    )
    val_ds = _dataset(X_val, y_val_one_hot)

    model = MODEL_BUILDERS[model_name]()
    params = int(model.count_params())
    macs = count_macs(model)
    print(f"[train] selected execution device: {gpu.current_training_device_note()}")
    if model.weights:
        print(f"[train] first model variable device: {gpu._keras_variable_device(model.weights[0])}")

    started = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max_epochs,
        callbacks=training_callbacks("val_loss"),
        shuffle=False,  # tf.data.Dataset already shuffles
        verbose=verbose,
    )
    validation_seconds = time.perf_counter() - started

    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    best_val_loss = float(np.min(history.history["val_loss"]))
    val_epochs = len(history.history["loss"])

    val_predictions = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    val_accuracy = float(np.mean(val_predictions == y_val))
    print(
        f"[train] train-fold done in {validation_seconds:.1f}s: "
        f"best epoch {best_epoch}/{val_epochs}, best val_loss={best_val_loss:.4f}, "
        f"val_accuracy={val_accuracy:.4f}"
    )
    _gpu_peak_note()

    del model, train_ds, val_ds
    gc.collect()

    # ------------------------------------------------------------------
    # (b) existing final-fit approach: refit scaler on all official train,
    #     rebuild from scratch, train with callbacks on training loss.
    # ------------------------------------------------------------------
    print(
        "[train] final fit approach: laying_target_experiment.py style "
        "(scaler refit on all official-train; fresh model with the same seed; "
        f"up to {max_epochs} epochs; callbacks monitor training loss; "
        "official test never used)."
    )
    full_scaler = Scaler().fit(data.X_train, source="official_train")
    full_scaler.assert_fitted_on(data.X_train, source="official_train")
    if full_scaler.n_windows_ != len(data.X_train):
        raise AssertionError(
            f"Final scaler used {full_scaler.n_windows_} windows, expected "
            f"{len(data.X_train)} official-training windows."
        )
    full_scaler.save(out_dir / "scaler.json")
    print(
        f"[train] final scaler fitted on official_train only: "
        f"{full_scaler.n_windows_} windows; saved {out_dir / 'scaler.json'}"
    )

    X_full = full_scaler.transform(data.X_train)
    X_test = full_scaler.transform(data.X_test)
    y_full_one_hot = to_categorical(data.y_train, num_classes=NUM_CLASSES)

    configure_seed(seed)
    final_model = MODEL_BUILDERS[model_name]()
    full_ds = _dataset(
        X_full, y_full_one_hot, seed=seed, shuffle=True
    )
    started = time.perf_counter()
    final_history = final_model.fit(
        full_ds,
        epochs=max_epochs,
        callbacks=training_callbacks("loss"),
        shuffle=False,  # tf.data.Dataset already shuffles
        verbose=verbose,
    )
    final_seconds = time.perf_counter() - started
    final_epochs = len(final_history.history["loss"])
    print(
        f"[train] final fit done in {final_seconds:.1f}s "
        f"({final_epochs} epochs, monitor=loss)"
    )
    _gpu_peak_note()

    # ------------------------------------------------------------------
    # (c) TFLite export and single official-test evaluation
    # ------------------------------------------------------------------
    float32_bytes = export.convert_float32(final_model)
    int8_bytes = export.convert_int8(final_model, X_full)

    float32_path = models_dir / f"{model_name}_seed{seed}_float32.tflite"
    int8_path = models_dir / f"{model_name}_seed{seed}_int8.tflite"
    float32_path.write_bytes(float32_bytes)
    int8_path.write_bytes(int8_bytes)
    print(
        f"[export] saved {float32_path.name} "
        f"({len(float32_bytes) / 1024:.1f} KiB) and {int8_path.name} "
        f"({len(int8_bytes) / 1024:.1f} KiB)"
    )

    float32_result = export.evaluate_tflite(
        float32_bytes, X_test, data.y_test, precision="float32"
    )
    int8_result = export.evaluate_tflite(
        int8_bytes, X_test, data.y_test, precision="int8"
    )

    rows: list[dict] = []
    for result in (float32_result, int8_result):
        row = {
            "model": model_name,
            "seed": seed,
            "precision": result["precision"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "tflite_size_kib": result["size_kib"],
        }
        for class_name, value in zip(ACTIVITY_NAMES, result["per_class_f1"]):
            row[f"f1_{class_name.lower()}"] = value
        rows.append(row)

        laying_f1 = result["per_class_f1"][ACTIVITY_NAMES.index("LAYING")]
        print(
            f"[test] {model_name} seed={seed} {result['precision']}: "
            f"acc={result['accuracy']:.4f} macroF1={result['macro_f1']:.4f} "
            f"LAYING_F1={laying_f1:.4f} "
            f"input={result['input_dtype']}{result['input_shape']} "
            f"output={result['output_dtype']}{result['output_shape']} "
            f"size={result['size_kib']:.1f} KiB"
        )
        if laying_f1 < 0.98:
            print(
                f"[test] WARNING: LAYING F1={laying_f1:.4f} < 0.98 for "
                f"{model_name} seed={seed} {result['precision']}. "
                "This usually means the gravity/tilt signal was lost."
            )

    int8_ops: list[str] = []
    if write_ops:
        int8_ops = export.write_ops_report(
            out_dir / f"ops_{model_name}.txt",
            model_name=model_name,
            seed=seed,
            model_content=int8_bytes,
        )
        print(
            f"[export] ops_{model_name}.txt: "
            f"{len(set(int8_ops))} unique ops: {', '.join(sorted(set(int8_ops)))}"
        )
        if model_name == "tcn":
            # The whole point of the Conv2D-dilation implementation.
            if "SPACE_TO_BATCH_ND" in int8_ops or "BATCH_TO_SPACE_ND" in int8_ops:
                raise AssertionError("TCN int8 graph contains space-to-batch ops.")

    if save_confusion:
        export.save_confusion_matrix(
            data.y_test,
            int8_result["predictions"],
            out_dir / f"confusion_matrix_{model_name}_int8_seed{seed}.png",
            title=f"{model_name} int8 seed {seed} - normalized confusion matrix",
        )

    del final_model, full_ds
    gc.collect()

    return {
        "model": model_name,
        "seed": seed,
        "params": params,
        "macs": macs,
        "val_best_epoch": best_epoch,
        "val_best_loss": best_val_loss,
        "val_epochs": val_epochs,
        "val_accuracy": val_accuracy,
        "final_epochs": final_epochs,
        "rows": rows,
        "int8_ops": int8_ops,
        "int8_predictions": int8_result["predictions"],
        "float32_size_kib": float32_result["size_kib"],
        "int8_size_kib": int8_result["size_kib"],
        "channels": SIGNAL_CHANNELS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
    }
