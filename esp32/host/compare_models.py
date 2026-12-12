#!/usr/bin/env python3
"""Compare all deployed models from results/esp32/*/device_results_*.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from edgeai6.data import ACTIVITY_NAMES  # noqa: E402

MODEL_ORDER = {"dws_cnn": 0, "res_se_cnn": 1, "cnn_gru": 2, "tcn": 3}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/esp32")
    args = parser.parse_args()

    root = (REPO_ROOT / args.root).resolve()
    paths = sorted(root.glob("*/device_results_*.json"))
    if not paths:
        raise SystemExit(f"No device_results_*.json below {root}")

    rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    rows.sort(key=lambda r: (MODEL_ORDER.get(r["model"], 99), r["seed"]))

    csv_path = root / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "seed",
                "precision",
                "n",
                "accuracy",
                "macro_f1",
                "mean_ms",
                "stdev_ms",
                "p95_ms",
                "min_ms",
                "max_ms",
                "host_accuracy",
                "accuracy_delta",
                "prediction_match_fraction",
                "mismatches",
                "image_bytes",
                "model_bytes",
            ]
        )
        for row in rows:
            metrics = row["metrics"]
            latency = row["latency"]
            host = row["host_reference"]
            compare = row.get("device_vs_host") or {}
            writer.writerow(
                [
                    row["model"],
                    row["seed"],
                    row["precision"],
                    metrics["n"],
                    f"{metrics['accuracy']:.9f}",
                    f"{metrics['macro_f1']:.9f}",
                    f"{latency['mean_ms']:.6f}",
                    f"{latency['stdev_ms']:.6f}",
                    f"{latency['p95_ms']:.6f}",
                    f"{latency['min_ms']:.6f}",
                    f"{latency['max_ms']:.6f}",
                    "" if host.get("accuracy") is None else f"{host['accuracy']:.9f}",
                    ""
                    if compare.get("accuracy_delta_device_minus_host") is None
                    else f"{compare['accuracy_delta_device_minus_host']:+.9f}",
                    ""
                    if compare.get("prediction_match_fraction") is None
                    else f"{compare['prediction_match_fraction']:.9f}",
                    compare.get("prediction_mismatch_count", ""),
                    row["image"]["bytes"],
                    row["image"]["model_bytes"],
                ]
            )

    comparison = {
        "models": [
            {
                "model": row["model"],
                "seed": row["seed"],
                "accuracy": row["metrics"]["accuracy"],
                "macro_f1": row["metrics"]["macro_f1"],
                "per_class_f1": [item["f1"] for item in row["metrics"]["per_class"]],
                "latency": row["latency"],
                "host_accuracy": row["host_reference"].get("accuracy"),
                "host_macro_f1": row["host_reference"].get("macro_f1"),
                "device_vs_host": row.get("device_vs_host", {}),
                "image_bytes": row["image"]["bytes"],
                "model_bytes": row["image"]["model_bytes"],
                "model_sha256": row["image"]["model_sha256"],
            }
            for row in rows
        ]
    }
    json_path = root / "comparison.json"
    json_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    labels = [f"{row['model']}\nseed {row['seed']}" for row in rows]
    x = np.arange(len(rows))
    width = 0.38

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))

    ax = axes[0, 0]
    acc = [row["metrics"]["accuracy"] for row in rows]
    macro = [row["metrics"]["macro_f1"] for row in rows]
    ax.bar(x - width / 2, acc, width, label="Accuracy", color="#3b7dd8")
    ax.bar(x + width / 2, macro, width, label="Macro F1", color="#2a9d8f")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("On-device accuracy")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    for index, value in enumerate(acc):
        ax.text(index - width / 2, value + 0.002, f"{value:.4f}", ha="center", fontsize=7)

    ax = axes[0, 1]
    mean_ms = [row["latency"]["mean_ms"] for row in rows]
    p95_ms = [row["latency"]["p95_ms"] for row in rows]
    ax.bar(x - width / 2, mean_ms, width, label="Mean", color="#d62728")
    ax.bar(x + width / 2, p95_ms, width, label="p95", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Latency (ms/window)")
    ax.set_title("On-device inference latency")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    f1_matrix = np.asarray(
        [[item["f1"] for item in row["metrics"]["per_class"]] for row in rows]
    )
    image = ax.imshow(f1_matrix, cmap="viridis", vmin=0.75, vmax=1.0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(ACTIVITY_NAMES)))
    ax.set_xticklabels(ACTIVITY_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Per-class F1")
    for row_index in range(f1_matrix.shape[0]):
        for col_index in range(f1_matrix.shape[1]):
            value = f1_matrix[row_index, col_index]
            ax.text(
                col_index,
                row_index,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="white" if value < 0.9 else "black",
                fontsize=7,
            )

    ax = axes[1, 1]
    host_acc = [row["host_reference"].get("accuracy", float("nan")) for row in rows]
    ax.bar(x - width / 2, host_acc, width, label="Host int8", color="#9aa7b8")
    ax.bar(x + width / 2, acc, width, label="ESP32", color="#3b7dd8")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Host TFLite vs ESP32")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("ESP32 deployment summary (int8, seed 42)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figure_path = root / "comparison.png"
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    print(f"[compare] {len(rows)} deployed model(s)")
    for row in rows:
        print(
            f"  {row['model']:12s} seed {row['seed']}: "
            f"acc={row['metrics']['accuracy']:.4f} "
            f"macroF1={row['metrics']['macro_f1']:.4f} "
            f"mean={row['latency']['mean_ms']:.2f} ms "
            f"p95={row['latency']['p95_ms']:.2f} ms "
            f"host={row['host_reference'].get('accuracy', float('nan')):.4f}"
        )
    print(f"[compare] wrote {csv_path}")
    print(f"[compare] wrote {json_path}")
    print(f"[compare] wrote {figure_path}")


if __name__ == "__main__":
    main()
