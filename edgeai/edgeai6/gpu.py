"""Device selection, GPU verification, and hardware/environment reporting.

The benchmark defaults to the discrete NVIDIA GPU.  ``--device gpu`` is a hard
requirement: if TensorFlow cannot see and actually execute on the GPU, the run
stops with an actionable error instead of silently training on the CPU.

Device policy
-------------
* Native Windows TensorFlow builds >= 2.11 are CPU-only.  On this laptop the
  supported GPU path is WSL2 (Ubuntu 24.04) with the Linux
  ``tensorflow[and-cuda]`` wheel, which carries its own CUDA/cuDNN runtime.
* GPU memory growth is enabled before TensorFlow initialises the allocator.
* Training stays float32; no mixed precision or QAT is used.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

_GPU_ACTIONABLE_ERROR = """\
No usable TensorFlow GPU was found, but --device gpu was selected.

TensorFlow must be able to execute on the discrete GPU; this benchmark will
not silently fall back to the CPU. Check the following:

  1. ``nvidia-smi`` must work and show the GeForce RTX 4050 Laptop GPU.
  2. On native Windows, TensorFlow >= 2.11 has no GPU support. Use WSL2:
       - Windows NVIDIA driver installed (this machine: 621.24 / CUDA UMD 13.5)
       - WSL2 GPU passthrough available (``ls /dev/dxg`` succeeds)
       - Linux TensorFlow installed with CUDA wheels:
             pip install "tensorflow[and-cuda]==2.22.0"
  3. Run inside the WSL2 environment with that Python, e.g.
       wsl -d Ubuntu-24.04
       ~/.venvs/edgeai6/bin/python -m edgeai6.run_all ...
  4. Verify TensorFlow sees the device:
       python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

For debugging only, ``--device cpu`` explicitly selects CPU execution.
"""


def _device_name(physical_device: tf.config.PhysicalDevice) -> str:
    try:
        details = tf.config.experimental.get_device_details(physical_device)
        return str(details.get("device_name", physical_device.name))
    except Exception:
        return physical_device.name


def _choose_discrete_gpu(physical_devices: list[tf.config.PhysicalDevice]):
    """Prefer an NVIDIA/discrete GPU when more than one GPU is visible."""

    ranked = []
    for index, device in enumerate(physical_devices):
        name = _device_name(device).lower()
        score = 0
        if "nvidia" in name or "geforce" in name or "rtx" in name or "quadro" in name:
            score = 3
        elif "radeon" in name or "arc" in name:
            score = 2
        elif "intel" in name or "uhd" in name or "iris" in name:
            score = 1
        ranked.append((score, -index, device))
    ranked.sort(reverse=True, key=lambda item: (item[0], item[1]))
    return ranked[0][2]


def configure_devices(device: str) -> dict:
    """Configure visible devices and memory growth.  Must run before training."""

    if device not in {"gpu", "cpu"}:
        raise ValueError(f"Unknown device {device!r}; expected 'gpu' or 'cpu'.")

    if device == "cpu":
        print("\n" + "!" * 78)
        print("!! CPU-ONLY MODE EXPLICITLY SELECTED (--device cpu)")
        print("!! This is for debugging only and is NOT the benchmark configuration.")
        print("!! Results produced in this mode are not GPU-accelerated results.")
        print("!" * 78 + "\n")
        tf.config.set_visible_devices([], "GPU")
        return {
            "requested": "cpu",
            "selected_device": "CPU:0",
            "gpu_name": None,
            "physical": tf.config.list_physical_devices(),
            "logical": tf.config.list_logical_devices(),
            "memory_growth": False,
        }

    physical = tf.config.list_physical_devices("GPU")
    if not physical:
        raise RuntimeError(_GPU_ACTIONABLE_ERROR)

    for gpu in physical:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Could not enable GPU memory growth. It must be configured "
                "before TensorFlow initialises the GPU. Move the device setup "
                "to the very start of the process."
            ) from exc

    if len(physical) > 1:
        chosen = _choose_discrete_gpu(physical)
        print(
            f"[gpu] {len(physical)} GPUs visible; selecting discrete GPU "
            f"{_device_name(chosen)}"
        )
        tf.config.set_visible_devices([chosen], "GPU")
        physical = tf.config.list_physical_devices("GPU")

    logical = tf.config.list_logical_devices("GPU")
    if not logical:
        raise RuntimeError(
            "TensorFlow reported a physical GPU but no logical GPU device.\n"
            + _GPU_ACTIONABLE_ERROR
        )

    gpu_name = _device_name(physical[0])
    print(f"[gpu] selected GPU: {gpu_name}")
    print(f"[gpu] physical devices: {[d.name for d in physical]}")
    print(f"[gpu] logical devices:  {[d.name for d in logical]}")
    print("[gpu] memory growth: enabled (no full pre-allocation)")

    return {
        "requested": "gpu",
        "selected_device": "GPU:0",
        "gpu_name": gpu_name,
        "physical": physical,
        "logical": logical,
        "memory_growth": True,
    }


def enable_determinism() -> tuple[bool, str | None]:
    """Enable TensorFlow op determinism where supported."""

    try:
        tf.config.experimental.enable_op_determinism()
        print("[gpu] deterministic ops: ENABLED (tf.config.experimental.enable_op_determinism)")
        return True, None
    except Exception as exc:  # pragma: no cover - depends on the installed build
        message = f"Could not enable deterministic ops: {exc}"
        print(f"[gpu] WARNING: {message}")
        return False, message


def _keras_variable_device(variable) -> str:
    """Return a Keras 3 / TF variable's placement without relying on one API."""

    for attribute in ("device", "_device"):
        value = getattr(variable, attribute, None)
        if value:
            return str(value)
    inner = getattr(variable, "value", None)
    if inner is not None:
        for attribute in ("device", "_device"):
            value = getattr(inner, attribute, None)
            if value:
                return str(value)
    inner = getattr(variable, "_value", None)
    if inner is not None:
        return str(getattr(inner, "device", "<unknown>"))
    return "<unknown>"


def verify_gpu(device: str, config: dict) -> dict:
    """Prove that eager ops and a Keras training step really run on the GPU."""

    if device == "cpu":
        print("[gpu] verification skipped in explicit CPU mode")
        return {"verified": False, "mode": "cpu"}

    if not config.get("logical"):
        raise RuntimeError("GPU verification requested but no logical GPU exists.")

    # Deterministic ops require an explicit seed for random ops.
    tf.keras.utils.set_random_seed(0)

    logical_name = config["logical"][0].name
    short_name = logical_name.split("device:")[-1]

    # 1) Eager kernel verification.
    with tf.device(f"/{short_name}"):
        a = tf.random.normal((1024, 1024))
        b = tf.random.normal((1024, 1024))
        product = tf.matmul(a, b)
        _ = product.numpy()
    matmul_device = str(product.device)
    if "GPU" not in matmul_device:
        raise RuntimeError(
            "Eager matmul did not execute on the GPU "
            f"(reported device: {matmul_device}).\n{_GPU_ACTIONABLE_ERROR}"
        )
    print(f"[gpu] eager matmul device: {matmul_device}")

    # 2) Keras forward + training-step verification.
    try:
        before = tf.config.experimental.get_memory_info(short_name)
    except Exception:
        before = {"current": 0, "peak": 0}

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((32,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(4),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    x = np.random.default_rng(0).normal(size=(128, 32)).astype(np.float32)
    y = np.random.default_rng(1).normal(size=(128, 4)).astype(np.float32)
    model.fit(x, y, epochs=2, batch_size=32, verbose=0)

    # Manual forward/backward step: loss and gradient tensors report the
    # actual device, which is stronger evidence than allocation sizes (a tiny
    # model can reuse an already-reserved GPU pool without changing the peak).
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    loss_fn = tf.keras.losses.MeanSquaredError()
    with tf.GradientTape() as tape:
        predictions = model(tf.constant(x), training=True)
        loss = loss_fn(tf.constant(y), predictions)
    gradients = tape.gradient(loss, model.trainable_variables)
    if any(gradient is None for gradient in gradients):
        raise RuntimeError("Keras training-step verification produced a None gradient.")
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    loss_device = str(loss.device)
    gradient_device = str(gradients[0].device)
    if "GPU" not in loss_device or "GPU" not in gradient_device:
        raise RuntimeError(
            "The Keras forward/backward step did not run on the GPU "
            f"(loss device: {loss_device}, gradient device: {gradient_device})."
        )

    try:
        after = tf.config.experimental.get_memory_info(short_name)
    except Exception:
        after = {"current": 0, "peak": 0}

    peak_delta = int(after.get("peak", 0)) - int(before.get("peak", 0))
    kernel_device = _keras_variable_device(model.layers[0].kernel)
    print(f"[gpu] Keras training-step variable device: {kernel_device}")
    print(f"[gpu] Keras loss device: {loss_device}")
    print(f"[gpu] Keras gradient device: {gradient_device}")
    print(
        f"[gpu] GPU allocator current={after.get('current', 0) / 2**20:.1f} MiB "
        f"peak={after.get('peak', 0) / 2**20:.1f} MiB "
        f"(peak delta {peak_delta} bytes; informational)"
    )
    if "GPU" not in kernel_device and kernel_device != "<unknown>":
        raise RuntimeError(
            f"Model variables are not placed on the GPU ({kernel_device})."
        )

    del model
    print(f"[gpu] GPU VERIFIED: eager ops and Keras training ran on {config['gpu_name']}")
    return {
        "verified": True,
        "mode": "gpu",
        "matmul_device": matmul_device,
        "keras_variable_device": kernel_device,
        "keras_loss_device": loss_device,
        "keras_gradient_device": gradient_device,
        "peak_delta_bytes": peak_delta,
        "logical_name": logical_name,
    }


def current_training_device_note() -> str:
    gpus = tf.config.list_logical_devices("GPU")
    if gpus:
        return f"GPU ({gpus[0].name})"
    return "CPU (no logical GPU visible)"


def _run(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        return output.strip()
    except Exception as exc:  # pragma: no cover
        return f"<failed to run {' '.join(command)}: {exc}>"


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _package_version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "not installed"


def build_hardware_report(
    *,
    device_mode: str,
    device_config: dict,
    verification: dict,
    determinism_enabled: bool,
    determinism_warning: str | None,
) -> str:
    smi = shutil.which("nvidia-smi")
    smi_query = (
        _run(
            [
                smi,
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        )
        if smi
        else "<nvidia-smi not found>"
    )
    smi_full = _run([smi]) if smi else "<nvidia-smi not found>"
    uname = platform.uname()
    is_wsl = "microsoft" in uname.release.lower() or "wsl" in uname.release.lower()

    lines = [
        "TinyML UCI-HAR benchmark - hardware and environment report",
        "=" * 68,
        f"timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"command: {' '.join(sys.argv)}",
        f"hostname: {platform.node()}",
        f"platform: {platform.platform()}",
        f"kernel: {uname.system} {uname.release} {uname.version}",
        f"running under WSL2: {is_wsl}",
        f"python: {sys.version.split()[0]} ({sys.executable})",
        "",
        "CPU",
        f"  model: {_cpu_model()}",
        f"  logical processors: {os.cpu_count()}",
        "",
        "GPU (nvidia-smi)",
        f"  query: {smi_query or '<empty>'}",
    ]
    lines.extend(f"  {line}" for line in smi_full.splitlines())
    lines.extend(
        [
            "",
            "TensorFlow",
            f"  tensorflow: {tf.__version__}",
            f"  keras: {_package_version('keras')}",
            f"  numpy: {_package_version('numpy')}",
            f"  scikit-learn: {_package_version('sklearn')}",
            f"  matplotlib: {_package_version('matplotlib')}",
            f"  physical devices: {[d.name for d in tf.config.list_physical_devices()]}",
            f"  physical GPUs: {[d.name for d in tf.config.list_physical_devices('GPU')]}",
            f"  logical GPUs: {[d.name for d in tf.config.list_logical_devices('GPU')]}",
            "",
            "Execution configuration",
            f"  requested device: {device_mode}",
            f"  selected device: {device_config.get('selected_device')}",
            f"  GPU name: {device_config.get('gpu_name')}",
            f"  GPU memory growth: {device_config.get('memory_growth')}",
            f"  GPU execution verified: {verification.get('verified', False)}",
            f"  eager matmul device: {verification.get('matmul_device', 'n/a')}",
            f"  Keras variable device: {verification.get('keras_variable_device', 'n/a')}",
            f"  Keras loss device: {verification.get('keras_loss_device', 'n/a')}",
            f"  Keras gradient device: {verification.get('keras_gradient_device', 'n/a')}",
            f"  GPU allocator peak delta: {verification.get('peak_delta_bytes', 'n/a')} bytes (informational)",
            f"  deterministic ops enabled: {determinism_enabled}",
            f"  determinism warning: {determinism_warning or 'none'}",
            "",
            "Reproducibility notes",
            "  - float32 training only; no mixed precision and no QAT.",
            "  - Python/NumPy/TensorFlow seeds are set per run with",
            "    tf.keras.utils.set_random_seed(seed).",
            "  - tf.config.experimental.enable_op_determinism() is requested when",
            "    supported. Some GPU reductions/atomics may still show small",
            "    run-to-run numeric differences depending on the CUDA/cuDNN build.",
            "  - TFLite conversion, int8 quantization, interpreter evaluation and",
            "    op inspection run on the CPU and are deterministic.",
            "",
        ]
    )
    return "\n".join(lines)


def save_hardware_report(path: str | Path, report: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8")
    print(f"[gpu] hardware report written to {target}")
