#!/usr/bin/env python3
"""Build one `har_test` partition image for an exported int8 HAR model.

The image contains:
  * an 80-byte little-endian HAR6 header,
  * the exact .tflite file from results/models,
  * the official test windows scaled with results/scaler.json and quantized
    with this model's own input scale/zero-point,
  * the official test labels,
  * a CRC32 over model + windows + labels.

It also evaluates the same int8 windows with the TFLite CPU interpreter and
stores that host reference in the sidecar JSON, so device and host predictions
can be compared after deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np

warnings.filterwarnings(
    "ignore", message=".*tf.lite.Interpreter is deprecated.*", category=UserWarning
)

import tensorflow as tf
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edgeai6.data import (  # noqa: E402
    ACTIVITY_NAMES,
    CLASS_IDS,
    NUM_CHANNELS,
    WINDOW_LENGTH,
    Scaler,
    load_uci,
)

HEADER = struct.Struct("<4s9IfiI16s3I")
assert HEADER.size == 80
PARTITION_SIZE = 0x270000


def align16(value: int) -> int:
    return (value + 15) & ~15


def resolve_dataset(argument: str) -> Path:
    candidates = [
        Path(argument),
        REPO_ROOT / argument,
        REPO_ROOT / "UCI HAR Dataset",
        REPO_ROOT / "EdgeAI-main" / "EdgeAI-main" / "UCI HAR Dataset",
    ]
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if (resolved / "train" / "Inertial Signals").is_dir() and (
            resolved / "test" / "Inertial Signals"
        ).is_dir():
            return resolved
    raise FileNotFoundError(
        "Could not find UCI HAR Dataset. Tried:\n"
        + "\n".join(f"  - {c}" for c in candidates)
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read_quantization(model_bytes: bytes) -> tuple[float, int, float, int]:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    if input_detail["dtype"] != np.int8:
        raise TypeError(f"Expected int8 input, got {input_detail['dtype']}")
    if output_detail["dtype"] != np.int8:
        raise TypeError(f"Expected int8 output, got {output_detail['dtype']}")
    input_scale, input_zero_point = input_detail["quantization"]
    output_scale, output_zero_point = output_detail["quantization"]
    if input_scale <= 0:
        raise ValueError("Model input has an invalid quantization scale.")
    return (
        float(input_scale),
        int(input_zero_point),
        float(output_scale),
        int(output_zero_point),
    )


def quantize_windows(
    X: np.ndarray, scale: float, zero_point: int
) -> np.ndarray:
    limits = np.iinfo(np.int8)
    quantized = np.clip(
        np.rint(X / scale + zero_point), limits.min, limits.max
    ).astype(np.int8)
    if quantized.shape != (len(X), WINDOW_LENGTH, NUM_CHANNELS):
        raise AssertionError(f"Unexpected quantized shape {quantized.shape}")
    return quantized


def host_reference(
    model_bytes: bytes, windows: np.ndarray, labels: np.ndarray
) -> dict:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    count = len(windows)
    interpreter.resize_tensor_input(
        input_detail["index"],
        [count, WINDOW_LENGTH, NUM_CHANNELS],
        strict=False,
    )
    interpreter.resize_tensor_input(
        output_detail["index"], [count, len(ACTIVITY_NAMES)], strict=False
    )
    interpreter.allocate_tensors()
    interpreter.set_tensor(input_detail["index"], windows)
    interpreter.invoke()
    raw_output = interpreter.get_tensor(output_detail["index"])
    predictions = np.argmax(raw_output, axis=1).astype(np.int64)

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=CLASS_IDS, zero_division=0
    )
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=CLASS_IDS, average="macro", zero_division=0
            )
        ),
        "per_class_f1": [float(v) for v in f1],
        "per_class_precision": [float(v) for v in precision],
        "per_class_recall": [float(v) for v in recall],
        "support": [int(v) for v in support],
        "predictions": [int(v) for v in predictions],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("dws_cnn", "res_se_cnn", "cnn_gru", "tcn"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", default="UCI HAR Dataset")
    parser.add_argument("--models-dir", default="results/models")
    parser.add_argument("--scaler", default="results/scaler.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--partition-size", type=lambda s: int(s, 0), default=PARTITION_SIZE)
    args = parser.parse_args()

    model_path = (
        REPO_ROOT / args.models_dir / f"{args.model}_seed{args.seed}_int8.tflite"
    ).resolve()
    scaler_path = (REPO_ROOT / args.scaler).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    if not scaler_path.is_file():
        raise FileNotFoundError(scaler_path)

    dataset_dir = resolve_dataset(args.data)
    model_bytes = model_path.read_bytes()
    input_scale, input_zero_point, output_scale, output_zero_point = (
        read_quantization(model_bytes)
    )

    data = load_uci(dataset_dir)
    scaler = Scaler.load(scaler_path)
    scaler.assert_fitted_on(data.X_train, source="official_train")
    X_test_scaled = scaler.transform(data.X_test)
    windows = quantize_windows(X_test_scaled, input_scale, input_zero_point)
    labels = np.asarray(data.y_test, dtype=np.uint8)
    n_windows = len(labels)

    host = host_reference(model_bytes, windows, labels)

    model_name = f"{args.model}_s{args.seed}"
    if len(model_name) > 15:
        raise ValueError(f"Model name too long for 16-byte header field: {model_name}")

    model_offset = HEADER.size
    windows_offset = align16(model_offset + len(model_bytes))
    labels_offset = align16(windows_offset + windows.nbytes)
    total_bytes = labels_offset + labels.nbytes
    if total_bytes > args.partition_size:
        raise ValueError(
            f"Image is {total_bytes} bytes, partition is {args.partition_size} bytes"
        )

    blob = bytearray(total_bytes)
    blob[model_offset : model_offset + len(model_bytes)] = model_bytes
    blob[windows_offset : windows_offset + windows.nbytes] = windows.tobytes(order="C")
    blob[labels_offset : labels_offset + labels.nbytes] = labels.tobytes(order="C")

    crc = 0
    crc = zlib.crc32(blob[model_offset : model_offset + len(model_bytes)], crc)
    crc = zlib.crc32(
        blob[windows_offset : windows_offset + windows.nbytes], crc
    )
    crc = zlib.crc32(blob[labels_offset : labels_offset + labels.nbytes], crc)
    crc &= 0xFFFFFFFF

    name_field = model_name.encode("ascii")[:15].ljust(16, b"\x00")
    header = HEADER.pack(
        b"HAR6",
        2,
        n_windows,
        WINDOW_LENGTH,
        NUM_CHANNELS,
        len(ACTIVITY_NAMES),
        model_offset,
        len(model_bytes),
        windows_offset,
        labels_offset,
        input_scale,
        input_zero_point,
        crc,
        name_field,
        0,
        0,
        0,
    )
    blob[: HEADER.size] = header

    if args.out is None:
        out_path = (
            REPO_ROOT
            / "results"
            / "esp32"
            / "images"
            / f"har6_{args.model}_seed{args.seed}.bin"
        ).resolve()
    else:
        out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    image_sha = sha256_bytes(blob)

    metadata = {
        "model": args.model,
        "seed": args.seed,
        "precision": "int8",
        "header_version": 2,
        "model_name": model_name,
        "image_path": str(out_path),
        "image_bytes": len(blob),
        "image_sha256": image_sha,
        "partition_size": args.partition_size,
        "partition_free_bytes": args.partition_size - len(blob),
        "model_file": str(model_path),
        "model_bytes": len(model_bytes),
        "model_sha256": sha256_bytes(model_bytes),
        "dataset_dir": str(dataset_dir),
        "scaler_file": str(scaler_path),
        "scaler_source": scaler.source_,
        "scaler_windows": scaler.n_windows_,
        "n_windows": n_windows,
        "window_len": WINDOW_LENGTH,
        "channels": NUM_CHANNELS,
        "n_classes": len(ACTIVITY_NAMES),
        "model_offset": model_offset,
        "windows_offset": windows_offset,
        "labels_offset": labels_offset,
        "payload_crc32": crc,
        "input_scale": input_scale,
        "input_zero_point": input_zero_point,
        "output_scale": output_scale,
        "output_zero_point": output_zero_point,
        "windows_sha256": sha256_bytes(windows.tobytes(order="C")),
        "labels_sha256": sha256_bytes(labels.tobytes(order="C")),
        "host": host,
    }
    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"[image] wrote {out_path} ({len(blob)} bytes, {len(blob)/1024/1024:.2f} MiB)")
    print(
        f"[image] model={len(model_bytes)} B windows={windows.nbytes} B "
        f"labels={labels.nbytes} B free={args.partition_size-len(blob)} B"
    )
    print(
        f"[image] header model@0x{model_offset:x} windows@0x{windows_offset:x} "
        f"labels@0x{labels_offset:x} crc32=0x{crc:08x}"
    )
    print(
        f"[host] accuracy={host['accuracy']:.6f} macro_f1={host['macro_f1']:.6f} "
        f"input_scale={input_scale:.9g} zero_point={input_zero_point}"
    )
    print(f"[image] sidecar {sidecar}")


if __name__ == "__main__":
    main()
