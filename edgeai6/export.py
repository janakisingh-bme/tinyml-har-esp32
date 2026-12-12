"""TFLite float32 / full-int8 export, interpreter evaluation, and op reports."""

from __future__ import annotations

import contextlib
import io
import re
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from .data import ACTIVITY_NAMES, CLASS_IDS, NUM_CHANNELS, WINDOW_LENGTH

REPRESENTATIVE_WINDOWS = 200

# TF 2.22 ships the legacy interpreter while recommending LiteRT; it still
# provides the op details and CPU execution this benchmark needs.
warnings.filterwarnings(
    "ignore", message=".*tf.lite.Interpreter is deprecated.*", category=UserWarning
)
warnings.filterwarnings(
    "ignore",
    message=".*Statistics for quantized inputs were expected.*",
    category=UserWarning,
)


@contextlib.contextmanager
def _converter_for(model):
    """Build a TFLite converter, falling back to a SavedModel export.

    Keras 3 models occasionally need the SavedModel route; the exported graph,
    weights, and input/output signature are identical.
    """

    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        yield converter
        return
    except Exception as exc:  # pragma: no cover - depends on Keras version
        print(
            "[export] TFLiteConverter.from_keras_model failed "
            f"({type(exc).__name__}: {exc}); retrying through SavedModel."
        )

    with tempfile.TemporaryDirectory(prefix="edgeai6_savedmodel_") as directory:
        model.export(directory)
        converter = tf.lite.TFLiteConverter.from_saved_model(directory)
        yield converter


def _convert_quiet(converter) -> bytes:
    """Run conversion while hiding Keras' SavedModel export listing."""

    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            return converter.convert()
    except Exception:
        text = captured.getvalue().strip()
        if text:
            print(text)
        raise


def convert_float32(model: tf.keras.Model) -> bytes:
    with _converter_for(model) as converter:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        return _convert_quiet(converter)


def convert_int8(model: tf.keras.Model, representative_windows: np.ndarray) -> bytes:
    """Full-integer int8 conversion with int8 input and output."""

    representative_windows = np.asarray(representative_windows, dtype=np.float32)
    if representative_windows.ndim != 3:
        raise ValueError("Representative data must be (N, 128, 6).")
    count = min(len(representative_windows), REPRESENTATIVE_WINDOWS)
    if count <= 0:
        raise ValueError("Representative dataset is empty.")

    def representative_dataset():
        for sample in representative_windows[:count]:
            yield [sample[np.newaxis, ...].astype(np.float32)]

    with _converter_for(model) as converter:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        content = _convert_quiet(converter)
    if not content:
        raise RuntimeError("TFLite int8 conversion returned an empty model.")
    return content


def _prepare_interpreter(model_content: bytes, window_count: int):
    interpreter = tf.lite.Interpreter(model_content=model_content)
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    # Keras 3 exports a dynamic batch signature (-1) but a concrete output
    # tensor shape of (1, 6); resize both tensors so one invocation can score
    # the whole test set.
    interpreter.resize_tensor_input(
        input_detail["index"],
        [window_count, WINDOW_LENGTH, NUM_CHANNELS],
        strict=False,
    )
    interpreter.resize_tensor_input(
        output_detail["index"],
        [window_count, len(ACTIVITY_NAMES)],
        strict=False,
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    return interpreter, input_detail, output_detail


def _check_io(
    input_detail: dict,
    output_detail: dict,
    *,
    window_count: int,
    expected_dtype: np.dtype,
    precision: str,
) -> None:
    if input_detail["dtype"] != expected_dtype:
        raise AssertionError(
            f"{precision}: expected input dtype {np.dtype(expected_dtype).name}, "
            f"got {np.dtype(input_detail['dtype']).name}"
        )
    if output_detail["dtype"] != expected_dtype:
        raise AssertionError(
            f"{precision}: expected output dtype {np.dtype(expected_dtype).name}, "
            f"got {np.dtype(output_detail['dtype']).name}"
        )
    expected_input = (window_count, WINDOW_LENGTH, NUM_CHANNELS)
    expected_output = (window_count, len(ACTIVITY_NAMES))
    if tuple(input_detail["shape"]) != expected_input:
        raise AssertionError(
            f"{precision}: input shape {tuple(input_detail['shape'])} != {expected_input}"
        )
    if tuple(output_detail["shape"]) != expected_output:
        raise AssertionError(
            f"{precision}: output shape {tuple(output_detail['shape'])} != {expected_output}"
        )


def evaluate_tflite(
    model_content: bytes,
    X: np.ndarray,
    y: np.ndarray,
    *,
    precision: str,
) -> dict:
    """Run a TFLite model on the official test set via the CPU interpreter."""

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.shape != (len(y), WINDOW_LENGTH, NUM_CHANNELS):
        raise AssertionError(f"Unexpected test array shape {X.shape}")

    interpreter, input_detail, output_detail = _prepare_interpreter(
        model_content, len(X)
    )

    is_int8 = precision == "int8"
    expected_dtype = np.int8 if is_int8 else np.float32
    _check_io(
        input_detail,
        output_detail,
        window_count=len(X),
        expected_dtype=expected_dtype,
        precision=precision,
    )

    if is_int8:
        scale, zero_point = input_detail["quantization"]
        if scale <= 0:
            raise ValueError("The int8 model input has an invalid quantization scale.")
        limits = np.iinfo(np.int8)
        model_inputs = np.clip(
            np.rint(X / scale + zero_point), limits.min, limits.max
        ).astype(np.int8)
    else:
        model_inputs = X.astype(np.float32)

    interpreter.set_tensor(input_detail["index"], model_inputs)
    interpreter.invoke()
    raw_output = interpreter.get_tensor(output_detail["index"])
    predictions = np.argmax(raw_output, axis=1).astype(np.int64)

    per_class_f1 = f1_score(
        y, predictions, labels=CLASS_IDS, average=None, zero_division=0
    )
    macro_f1 = float(
        f1_score(y, predictions, labels=CLASS_IDS, average="macro", zero_division=0)
    )
    accuracy = float(np.mean(predictions == y))

    return {
        "precision": precision,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": [float(value) for value in per_class_f1],
        "predictions": predictions,
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "input_shape": tuple(int(v) for v in input_detail["shape"]),
        "output_shape": tuple(int(v) for v in output_detail["shape"]),
        "input_quantization": tuple(float(v) for v in input_detail["quantization"]),
        "output_quantization": tuple(float(v) for v in output_detail["quantization"]),
        "size_kib": len(model_content) / 1024.0,
    }


def tflite_ops(model_content: bytes) -> list[str]:
    """Ordered TFLite op names, with delegates disabled (TFLM view)."""

    interpreter = tf.lite.Interpreter(
        model_content=model_content,
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        ),
    )
    interpreter.allocate_tensors()
    try:
        details = interpreter._get_ops_details()  # noqa: SLF001 - public analyzer uses it
        return [
            str(item["op_name"])
            for item in details
            if str(item["op_name"]) != "DELEGATE"
        ]
    except Exception as exc:  # pragma: no cover - fallback for API changes
        print(f"[export] interpreter op details unavailable: {exc}")
        return []


def analyzer_text(model_content: bytes) -> str:
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            tf.lite.experimental.Analyzer.analyze(model_content=model_content)
        text = buffer.getvalue()
    except Exception as exc:  # pragma: no cover - analyzer API changes
        text = f"<Analyzer failed: {type(exc).__name__}: {exc}>"
    if not text.strip():
        # Some builds print from C++; fall back to a compact interpreter dump.
        try:
            parser = tf.lite.experimental.Analyzer.analyze(model_content=model_content)
            text = str(parser) if parser is not None else ""
        except Exception:
            text = ""
    return text


FORBIDDEN_TCN_OPS = {"SPACE_TO_BATCH_ND", "BATCH_TO_SPACE_ND"}


def write_ops_report(
    path: str | Path,
    *,
    model_name: str,
    seed: int,
    model_content: bytes,
) -> list[str]:
    ops = tflite_ops(model_content)
    unique_ops = sorted(set(ops))
    forbidden = sorted(FORBIDDEN_TCN_OPS.intersection(ops))

    text = analyzer_text(model_content)
    if not text.strip():
        text = "<Analyzer produced no text; interpreter op list follows>\n" + "\n".join(
            f"Op#{index}: {name}" for index, name in enumerate(ops)
        )

    lines = [
        f"TFLite int8 operator report - {model_name} (seed {seed})",
        "=" * 68,
        f"unique ops ({len(unique_ops)}): {', '.join(unique_ops)}",
        f"execution-order op count: {len(ops)}",
    ]
    if forbidden:
        lines.append(f"FORBIDDEN OPS PRESENT: {', '.join(forbidden)}")
    else:
        lines.append(
            "no SPACE_TO_BATCH_ND / BATCH_TO_SPACE_ND "
            "(dilations use Conv2D with dilation_rate, TFLM-friendly)"
        )
    lines.extend(["", "Execution order:"])
    lines.extend(f"  {index:>4}: {name}" for index, name in enumerate(ops))
    lines.extend(["", "TensorFlow Lite Analyzer output:", "-" * 68, text, ""])

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")

    if model_name == "tcn" and forbidden:
        raise AssertionError(
            f"TCN int8 graph contains forbidden ops {forbidden}; dilation lowering "
            "did not avoid space-to-batch."
        )
    return unique_ops


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: str | Path,
    *,
    title: str,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_IDS).astype(np.float64)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix),
        where=row_totals != 0,
    )

    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=CLASS_IDS,
        xticklabels=ACTIVITY_NAMES,
        yticks=CLASS_IDS,
        yticklabels=ACTIVITY_NAMES,
        xlabel="Predicted activity",
        ylabel="True activity",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for row in range(normalized.shape[0]):
        for column in range(normalized.shape[1]):
            value = normalized[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    figure.tight_layout()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=180)
    plt.close(figure)
    print(f"[export] normalized confusion matrix: {target}")


def count_ops_in_text(text: str) -> list[str]:
    """Fallback parser for Analyzer text (used by tests/diagnostics)."""

    return re.findall(r"Op#\d+\s+([A-Z][A-Z0-9_]*)", text)
