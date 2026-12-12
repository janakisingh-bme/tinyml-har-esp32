#!/usr/bin/env python3
"""Parse an ESP32 HAR6 serial log into metrics, JSON, and figures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edgeai6.data import ACTIVITY_NAMES, CLASS_IDS  # noqa: E402


def parse_json_lines(text: str) -> list[dict]:
    objects: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    return objects


def select_session(objects: list[dict]) -> tuple[list[dict], int]:
    sessions: list[list[dict]] = []
    current: list[dict] = []
    for obj in objects:
        if obj.get("type") == "boot":
            if current:
                sessions.append(current)
            current = [obj]
        elif current:
            current.append(obj)
    if current:
        sessions.append(current)
    if not sessions:
        sessions = [objects]

    def score(session: list[dict]) -> tuple[int, int]:
        done = int(any(o.get("type") == "done" for o in session))
        runs = sum(1 for o in session if o.get("type") == "run")
        return (done, runs)

    best = max(range(len(sessions)), key=lambda index: score(sessions[index]))
    return sessions[best], len(sessions)


def latency_stats(times_us: np.ndarray) -> dict:
    if len(times_us) == 0:
        return {}
    ms = times_us.astype(np.float64) / 1000.0
    return {
        "n": int(len(ms)),
        "mean_ms": float(np.mean(ms)),
        "stdev_ms": float(np.std(ms, ddof=1)) if len(ms) > 1 else 0.0,
        "min_ms": float(np.min(ms)),
        "max_ms": float(np.max(ms)),
        "median_ms": float(np.median(ms)),
        "p90_ms": float(np.percentile(ms, 90)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "total_s": float(np.sum(ms) / 1000.0),
        "throughput_windows_per_s": float(1000.0 / np.mean(ms)),
    }


def save_confusion_figure(
    cm: np.ndarray, output: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(ACTIVITY_NAMES)))
    ax.set_yticks(range(len(ACTIVITY_NAMES)))
    ax.set_xticklabels(ACTIVITY_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ACTIVITY_NAMES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    threshold = cm.max() / 2.0 if cm.max() else 0.5
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(int(cm[row, col])),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
                fontsize=8,
            )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_summary_figure(
    cm: np.ndarray,
    times_ms: np.ndarray,
    per_class_f1: np.ndarray,
    host_f1: np.ndarray | None,
    output: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0))

    ax = axes[0, 0]
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(ACTIVITY_NAMES)))
    ax.set_yticks(range(len(ACTIVITY_NAMES)))
    ax.set_xticklabels(ACTIVITY_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(ACTIVITY_NAMES, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (counts)")
    threshold = cm.max() / 2.0 if cm.max() else 0.5
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(int(cm[row, col])),
                ha="center",
                va="center",
                color="white" if cm[row, col] > threshold else "black",
                fontsize=7,
            )

    ax = axes[0, 1]
    ax.hist(times_ms, bins=50, color="#3b7dd8", alpha=0.85, edgecolor="white")
    ax.axvline(np.mean(times_ms), color="#d62728", linewidth=1.5, label=f"mean {np.mean(times_ms):.2f} ms")
    ax.axvline(np.percentile(times_ms, 95), color="#ff7f0e", linewidth=1.5, linestyle="--", label=f"p95 {np.percentile(times_ms, 95):.2f} ms")
    ax.set_xlabel("Per-window Invoke latency (ms)")
    ax.set_ylabel("Windows")
    ax.set_title("Latency distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(np.arange(len(times_ms)), times_ms, color="#2a9d8f", linewidth=0.8)
    ax.set_xlabel("Test window index")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency over the official test set")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    positions = np.arange(len(ACTIVITY_NAMES))
    width = 0.38
    ax.bar(
        positions - width / 2,
        per_class_f1,
        width,
        label="ESP32",
        color="#3b7dd8",
    )
    if host_f1 is not None:
        ax.bar(
            positions + width / 2,
            host_f1,
            width,
            label="Host TFLite",
            color="#9aa7b8",
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(ACTIVITY_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--image-json", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    log_path = Path(args.log).resolve()
    image_json_path = Path(args.image_json).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    text = log_path.read_text(encoding="utf-8", errors="replace")
    objects = parse_json_lines(text)
    session, session_count = select_session(objects)

    boots = [o for o in session if o.get("type") == "boot"]
    boot = boots[-1] if boots else {}
    runs = [o for o in session if o.get("type") == "run"]
    summaries = [o for o in session if o.get("type") == "summary"]
    summary = summaries[-1] if summaries else None
    done = any(o.get("type") == "done" for o in session)
    errors = [o for o in objects if o.get("type") == "error"]

    if not runs:
        raise SystemExit(f"No run records found in {log_path}")

    by_index: dict[int, dict] = {}
    for record in runs:
        by_index[int(record["i"])] = record
    indices = sorted(by_index)
    if indices != list(range(len(indices))):
        raise SystemExit(
            f"Run indices are not contiguous: got {len(indices)} records, "
            f"first={indices[0]}, last={indices[-1]}"
        )
    ordered = [by_index[index] for index in indices]

    y_true = np.asarray([int(r["y"]) for r in ordered], dtype=np.int64)
    y_pred = np.asarray([int(r["p"]) for r in ordered], dtype=np.int64)
    times_us = np.asarray([int(r["t_us"]) for r in ordered], dtype=np.int64)
    times_ms = times_us.astype(np.float64) / 1000.0

    metadata = json.loads(image_json_path.read_text(encoding="utf-8"))
    host = metadata.get("host", {})
    host_predictions = np.asarray(host.get("predictions", []), dtype=np.int64)
    host_f1 = np.asarray(host.get("per_class_f1", []), dtype=np.float64) if host else None

    if len(host_predictions) not in (0, len(y_true)):
        raise SystemExit(
            f"Host predictions {len(host_predictions)} != device runs {len(y_true)}"
        )

    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0
    )
    precision, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_IDS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)

    device_vs_host: dict = {}
    if len(host_predictions) == len(y_true):
        mismatch = np.flatnonzero(host_predictions != y_pred)
        device_vs_host = {
            "host_accuracy": host.get("accuracy"),
            "host_macro_f1": host.get("macro_f1"),
            "accuracy_delta_device_minus_host": accuracy - float(host.get("accuracy", 0.0)),
            "macro_f1_delta_device_minus_host": macro_f1 - float(host.get("macro_f1", 0.0)),
            "prediction_match_count": int(len(y_true) - len(mismatch)),
            "prediction_match_fraction": float(1.0 - len(mismatch) / len(y_true)),
            "prediction_mismatch_count": int(len(mismatch)),
            "prediction_mismatch_indices_first50": [int(v) for v in mismatch[:50]],
            "device_predictions_sha256": hashlib.sha256(
                y_pred.astype(np.int8).tobytes()
            ).hexdigest(),
            "host_predictions_sha256": hashlib.sha256(
                host_predictions.astype(np.int8).tobytes()
            ).hexdigest(),
        }

    latency = latency_stats(times_us)
    if summary:
        latency["firmware_summary_mean_ms"] = float(summary.get("mean_us", 0.0)) / 1000.0
        latency["firmware_summary_stdev_ms"] = float(summary.get("stdev_us", 0.0)) / 1000.0
        latency["firmware_summary_min_ms"] = float(summary.get("min_us", 0.0)) / 1000.0
        latency["firmware_summary_max_ms"] = float(summary.get("max_us", 0.0)) / 1000.0

    result = {
        "model": metadata["model"],
        "seed": metadata["seed"],
        "precision": "int8",
        "model_name": metadata["model_name"],
        "image": {
            "path": metadata["image_path"],
            "bytes": metadata["image_bytes"],
            "sha256": metadata["image_sha256"],
            "partition_size": metadata["partition_size"],
            "model_bytes": metadata["model_bytes"],
            "model_sha256": metadata["model_sha256"],
            "windows_sha256": metadata["windows_sha256"],
            "labels_sha256": metadata["labels_sha256"],
            "payload_crc32": metadata["payload_crc32"],
            "input_scale": metadata["input_scale"],
            "input_zero_point": metadata["input_zero_point"],
        },
        "boot": boot,
        "capture": {
            "log_path": str(log_path),
            "log_bytes": len(text.encode("utf-8", errors="replace")),
            "json_objects": len(objects),
            "sessions_detected": session_count,
            "done_seen": done,
            "error_objects": errors,
        },
        "metrics": {
            "n": int(len(y_true)),
            "correct": int(np.sum(y_true == y_pred)),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "per_class": [
                {
                    "class_index": str(index),
                    "class_name": name,
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(per_class_f1[index]),
                    "support": int(support[index]),
                }
                for index, name in enumerate(ACTIVITY_NAMES)
            ],
            "confusion_matrix": cm.astype(int).tolist(),
        },
        "latency": latency,
        "host_reference": {
            "accuracy": host.get("accuracy"),
            "macro_f1": host.get("macro_f1"),
            "per_class_f1": host.get("per_class_f1"),
        },
        "device_vs_host": device_vs_host,
        "firmware_summary": summary,
    }

    result_path = out_dir / f"device_results_{metadata['model']}_seed{metadata['seed']}.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    suffix = f"{metadata['model']}_seed{metadata['seed']}"
    title = (
        f"ESP32 int8 {metadata['model']} seed {metadata['seed']}: "
        f"accuracy {accuracy:.4f}, macro F1 {macro_f1:.4f}, "
        f"{latency['mean_ms']:.2f} ms/window"
    )
    confusion_path = out_dir / f"confusion_matrix_{suffix}.png"
    summary_path = out_dir / f"summary_{suffix}.png"
    save_confusion_figure(cm, confusion_path, title)
    save_summary_figure(cm, times_ms, per_class_f1, host_f1, summary_path, title)

    print(f"[analyze] {title}")
    print(
        f"[analyze] runs={len(y_true)} correct={int(np.sum(y_true == y_pred))} "
        f"done={done} sessions={session_count}"
    )
    print(
        f"[analyze] latency mean={latency['mean_ms']:.3f} ms "
        f"sd={latency['stdev_ms']:.3f} p95={latency['p95_ms']:.3f} "
        f"min={latency['min_ms']:.3f} max={latency['max_ms']:.3f} ms"
    )
    if device_vs_host:
        print(
            f"[analyze] host acc={device_vs_host['host_accuracy']:.6f} "
            f"device-host={device_vs_host['accuracy_delta_device_minus_host']:+.6f}, "
            f"prediction match={device_vs_host['prediction_match_fraction']*100:.3f}% "
            f"({device_vs_host['prediction_mismatch_count']} mismatches)"
        )
    print(f"[analyze] per-class F1: " + ", ".join(
        f"{name}={value:.4f}" for name, value in zip(ACTIVITY_NAMES, per_class_f1)
    ))
    print(f"[analyze] wrote {result_path}")
    print(f"[analyze] wrote {confusion_path}")
    print(f"[analyze] wrote {summary_path}")


if __name__ == "__main__":
    main()
