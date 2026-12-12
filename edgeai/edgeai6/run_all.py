"""Benchmark entry point.

Usage
-----
Full benchmark (five seeds, 30 epochs)::

    python -m edgeai6.run_all --data "UCI HAR Dataset" --out results

Quick smoke test (one seed, three epochs)::

    python -m edgeai6.run_all --data "UCI HAR Dataset" --out results --quick

Explicit CPU debugging mode::

    python -m edgeai6.run_all --data "UCI HAR Dataset" --out results --device cpu
"""

from __future__ import annotations

import argparse
import csv
import gc
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import export, gpu, train
from .data import (
    ACTIVITY_NAMES,
    Scaler,
    describe_splits,
    load_uci,
    subject_split,
)
from .models import (
    MAX_PARAMS,
    MODEL_BUILDERS,
    MODEL_NAMES,
    count_macs,
    print_macs_table,
)

PER_RUN_COLUMNS = (
    "model",
    "seed",
    "precision",
    "accuracy",
    "macro_f1",
    *(f"f1_{name.lower()}" for name in ACTIVITY_NAMES),
    "tflite_size_kib",
)

SUMMARY_COLUMNS = (
    "model",
    "precision",
    "n_seeds",
    "params",
    "macs",
    "tflite_size_kib_mean",
    "tflite_size_kib_std",
    "accuracy_mean",
    "accuracy_std",
    "macro_f1_mean",
    "macro_f1_std",
    *(
        column
        for name in ACTIVITY_NAMES
        for column in (f"f1_{name.lower()}_mean", f"f1_{name.lower()}_std")
    ),
)


def _resolve_dataset(argument: str) -> Path:
    """Resolve the dataset directory, tolerating this repo's nested layout.

    The benchmark default is ``./UCI HAR Dataset``.  In this checkout the
    official dataset already exists one level down under
    ``EdgeAI-main/EdgeAI-main/UCI HAR Dataset``; if the requested path does not
    exist we use that existing copy and say so explicitly (nothing is copied
    or modified).
    """

    package_dir = Path(__file__).resolve().parent
    repo_dir = package_dir.parent
    candidates = [
        Path(argument).expanduser(),
        Path.cwd() / argument,
        repo_dir / "UCI HAR Dataset",
        repo_dir / "EdgeAI-main" / "EdgeAI-main" / "UCI HAR Dataset",
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / "train" / "Inertial Signals").is_dir() and (
            resolved / "test" / "Inertial Signals"
        ).is_dir():
            if str(resolved) != str(Path(argument).expanduser().resolve()):
                print(
                    f"[data] requested path {argument!r} was not found; "
                    f"using existing dataset at {resolved}"
                )
            return resolved
    candidate_list = "\n".join(f"  - {c}" for c in candidates)
    raise FileNotFoundError(
        f"Could not find the UCI HAR dataset. Tried:\n{candidate_list}\n"
        "Expected 'UCI HAR Dataset/train/Inertial Signals' and "
        "'UCI HAR Dataset/test/Inertial Signals'."
    )


def _write_csv(path: Path, columns, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _round(value: float) -> float:
    return float(f"{float(value):.6f}")


def _build_summary(results: list[dict], model_budgets: dict[str, dict]) -> list[dict]:
    summary: list[dict] = []
    for model_name in MODEL_NAMES:
        rows = [row for row in results if row["model"] == model_name]
        if not rows:
            continue
        for precision in ("float32", "int8"):
            selected = [row for row in rows if row["precision"] == precision]
            if not selected:
                continue
            accuracies = np.asarray([row["accuracy"] for row in selected], dtype=np.float64)
            macro = np.asarray([row["macro_f1"] for row in selected], dtype=np.float64)
            sizes = np.asarray(
                [row["tflite_size_kib"] for row in selected], dtype=np.float64
            )
            entry = {
                "model": model_name,
                "precision": precision,
                "n_seeds": len(selected),
                "params": model_budgets[model_name]["params"],
                "macs": model_budgets[model_name]["macs"],
                "tflite_size_kib_mean": _round(sizes.mean()),
                "tflite_size_kib_std": _round(sizes.std(ddof=1) if len(sizes) > 1 else 0.0),
                "accuracy_mean": _round(accuracies.mean()),
                "accuracy_std": _round(accuracies.std(ddof=1) if len(accuracies) > 1 else 0.0),
                "macro_f1_mean": _round(macro.mean()),
                "macro_f1_std": _round(macro.std(ddof=1) if len(macro) > 1 else 0.0),
            }
            for class_name in ACTIVITY_NAMES:
                key = f"f1_{class_name.lower()}"
                values = np.asarray([row[key] for row in selected], dtype=np.float64)
                entry[f"{key}_mean"] = _round(values.mean())
                entry[f"{key}_std"] = _round(
                    values.std(ddof=1) if len(values) > 1 else 0.0
                )
            summary.append(entry)
    return summary


def _print_summary(summary: list[dict]) -> None:
    print("\n" + "=" * 100)
    print("[results] model x precision summary (mean over seeds)")
    print("=" * 100)
    header = (
        f"{'model':<12} {'precision':<9} {'acc':>9} {'macroF1':>10} "
        f"{'LAYING_F1':>11} {'params':>8} {'MACs':>11} {'KiB':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in summary:
        print(
            f"{row['model']:<12} {row['precision']:<9} "
            f"{row['accuracy_mean']:>9.4f} {row['macro_f1_mean']:>10.4f} "
            f"{row['f1_laying_mean']:>11.4f} {row['params']:>8,} "
            f"{row['macs']:>11,} {row['tflite_size_kib_mean']:>8.1f}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible TinyML UCI-HAR benchmark (6 channels, 4 models)."
    )
    parser.add_argument(
        "--data",
        default="./UCI HAR Dataset",
        help="Path to the UCI HAR Dataset directory (default: ./UCI HAR Dataset)",
    )
    parser.add_argument(
        "--out",
        default="results",
        help="Output directory for CSV/PNG/TFLite artifacts (default: results)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: one seed (42) and three epochs",
    )
    parser.add_argument(
        "--device",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Execution device. 'gpu' (default) requires a verified GPU; "
        "'cpu' is an explicit debugging fallback.",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("TinyML UCI-HAR benchmark (6 channels: total_acc + body_gyro)")
    print("=" * 78)
    print(f"mode: {'QUICK SMOKE TEST (1 seed, 3 epochs)' if args.quick else 'FULL BENCHMARK'}")
    print(f"device requested: {args.device}")
    print(f"output directory: {out_dir}")

    # Device configuration must precede any GPU execution.
    device_config = gpu.configure_devices(args.device)
    determinism_enabled, determinism_warning = gpu.enable_determinism()
    # Deterministic ops require a global seed before any random op (including
    # the GPU verification and the untrained budget models).
    tf.keras.utils.set_random_seed(0)
    verification = gpu.verify_gpu(args.device, device_config)

    report = gpu.build_hardware_report(
        device_mode=args.device,
        device_config=device_config,
        verification=verification,
        determinism_enabled=determinism_enabled,
        determinism_warning=determinism_warning,
    )
    gpu.save_hardware_report(out_dir / "hardware_info.txt", report)

    print("\n[env] environment used for this run")
    print(f"[env] TensorFlow: {tf.__version__}")
    print(f"[env] GPU: {device_config.get('gpu_name') or 'none (CPU mode)'}")
    print(f"[env] selected execution device: {device_config.get('selected_device')}")
    print(f"[env] actual training device: {gpu.current_training_device_note()}")
    print(f"[env] deterministic ops enabled: {determinism_enabled}")
    if args.device == "gpu" and not verification.get("verified"):
        raise RuntimeError(
            "GPU verification failed even though --device gpu was selected. "
            "Refusing to train on the CPU silently."
        )
    if determinism_enabled:
        print(
            "[env] note: deterministic ops are requested; some GPU reductions/"
            "atomics may still vary slightly depending on the CUDA/cuDNN build."
        )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    data_path = _resolve_dataset(args.data)
    print(f"\n[data] dataset: {data_path}")
    data = load_uci(data_path)
    train_idx, val_idx = subject_split(data.subjects_train, data.y_train)
    describe_splits(data, val_idx)

    # ------------------------------------------------------------------
    # Model budgets (built untrained once; assertions live in the builders)
    # ------------------------------------------------------------------
    print("\n[models] building each architecture once to verify the 25k budget")
    budgets: dict[str, dict] = {}
    built = []
    for model_name in MODEL_NAMES:
        model = MODEL_BUILDERS[model_name]()
        budgets[model_name] = {
            "params": int(model.count_params()),
            "macs": count_macs(model),
        }
        built.append((model_name, model))
    print_macs_table(
        {
            "model": name,
            "params": budgets[name]["params"],
            "macs": budgets[name]["macs"],
        }
        for name in MODEL_NAMES
    )
    for model_name, model in built:
        if model.count_params() > MAX_PARAMS:
            raise AssertionError(
                f"{model_name} exceeds the {MAX_PARAMS:,}-parameter budget."
            )
    del built, model
    gc.collect()
    tf.keras.backend.clear_session()

    seeds = (train.SEEDS[0],) if args.quick else train.SEEDS
    max_epochs = 3 if args.quick else train.MAX_EPOCHS
    if args.quick:
        print(
            "\n[run] QUICK MODE: 1 seed, 3 epochs. These numbers are a smoke test, "
            "not benchmark results."
        )
    print(f"[run] seeds: {list(seeds)}; max epochs per fit: {max_epochs}")

    # ------------------------------------------------------------------
    # Train / export / evaluate
    # ------------------------------------------------------------------
    all_rows: list[dict] = []
    ops_by_model: dict[str, set[str]] = {}
    per_run_path = out_dir / "per_run.csv"

    for model_name in MODEL_NAMES:
        for seed in seeds:
            result = train.run_single(
                model_name,
                seed,
                data,
                train_idx,
                val_idx,
                out_dir,
                max_epochs=max_epochs,
                write_ops=(seed == seeds[0]),
                save_confusion=(seed == 42),
                verbose=2,
            )
            all_rows.extend(result["rows"])
            _write_csv(per_run_path, PER_RUN_COLUMNS, all_rows)
            print(
                f"[results] per_run.csv updated: {len(all_rows)} rows "
                f"({per_run_path})"
            )

            # Verify the int8 op set is identical across seeds (TFLM resolver).
            int8_file = (
                out_dir / "models" / f"{model_name}_seed{seed}_int8.tflite"
            )
            try:
                ops_now = set(export.tflite_ops(int8_file.read_bytes()))
            except Exception as exc:
                print(f"[ops] WARNING: could not inspect {int8_file.name}: {exc}")
                ops_now = set()
            if ops_now:
                previous = ops_by_model.setdefault(model_name, ops_now)
                if ops_now != previous:
                    print(
                        f"[ops] WARNING: int8 op set for {model_name} changed "
                        f"between seeds ({sorted(previous)} vs {sorted(ops_now)})."
                    )

    # ------------------------------------------------------------------
    # Summary + scaler provenance check
    # ------------------------------------------------------------------
    summary = _build_summary(all_rows, budgets)
    summary_path = out_dir / "summary.csv"
    _write_csv(summary_path, SUMMARY_COLUMNS, summary)
    _print_summary(summary)

    scaler = Scaler.load(out_dir / "scaler.json")
    scaler.assert_fitted_on(data.X_train, source="official_train")
    print(
        f"[sanity] scaler.json verified: source={scaler.source_}, "
        f"windows={scaler.n_windows_}, mean={np.round(scaler.mean_, 4).tolist()}"
    )
    print(
        "[sanity] scaler is a single global per-channel fit over TRAINING windows; "
        "no per-window normalisation was performed."
    )

    for model_name, ops in ops_by_model.items():
        print(f"[ops] {model_name}: {len(ops)} unique int8 ops -> {sorted(ops)}")

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 78)
    print(f"[done] finished in {elapsed / 60:.1f} min")
    print(f"[done] per-run table: {per_run_path}")
    print(f"[done] summary table: {summary_path}")
    print(f"[done] models: {out_dir / 'models'}")
    print(f"[done] hardware report: {out_dir / 'hardware_info.txt'}")
    if args.quick:
        print("[done] QUICK smoke test only - not a full benchmark result.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
