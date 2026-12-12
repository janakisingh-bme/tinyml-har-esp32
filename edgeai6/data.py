"""UCI-HAR loading, subject-wise split, and global channel scaling.

Design notes
------------
* Only six channels are used, in this exact order::

      0 total_acc_x
      1 total_acc_y
      2 total_acc_z
      3 body_gyro_x
      4 body_gyro_y
      5 body_gyro_z

  ``body_acc`` is deliberately NOT used: it has gravity removed, and the
  benchmark needs the gravity tilt to separate SITTING / STANDING / LAYING.

* One global mean/std per channel is computed over axes ``(0, 1)`` of the
  TRAINING windows only.  Per-window normalisation is never performed.

* The official train/test split is used as-is.  Validation is a fixed
  subject-wise ``GroupShuffleSplit`` over the official training subjects.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

# Official UCI-HAR class order.
ACTIVITY_NAMES = (
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
)
NUM_CLASSES = len(ACTIVITY_NAMES)
CLASS_IDS = np.arange(NUM_CLASSES)

# Six channels, exact order.  ``body_acc`` is intentionally absent.
SIGNAL_CHANNELS = (
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
)

WINDOW_LENGTH = 128
NUM_CHANNELS = len(SIGNAL_CHANNELS)

# Official split sizes, asserted by ``load_uci``.
OFFICIAL_TRAIN_WINDOWS = 7352
OFFICIAL_TEST_WINDOWS = 2947

VALIDATION_FRACTION = 0.2
VALIDATION_RANDOM_STATE = 42


@dataclass(frozen=True)
class UciHarData:
    """Raw (unscaled) UCI-HAR arrays."""

    X_train: np.ndarray  # (7352, 128, 6), float32
    y_train: np.ndarray  # (7352,), int64, 0-based
    subjects_train: np.ndarray  # (7352,), int64
    X_test: np.ndarray  # (2947, 128, 6), float32
    y_test: np.ndarray  # (2947,), int64, 0-based


def _load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals_dir = root / split / "Inertial Signals"
    if not signals_dir.is_dir():
        raise FileNotFoundError(
            f"Missing Inertial Signals directory: {signals_dir}\n"
            "Extract the official UCI HAR Dataset so that the layout is "
            "'UCI HAR Dataset/train/Inertial Signals/...' and "
            "'UCI HAR Dataset/test/Inertial Signals/...'."
        )

    arrays = [
        np.loadtxt(signals_dir / f"{channel}_{split}.txt", dtype=np.float32)
        for channel in SIGNAL_CHANNELS
    ]
    X = np.stack(arrays, axis=2).astype(np.float32)

    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subjects


def load_uci(dataset_dir: str | Path) -> UciHarData:
    """Load the official UCI-HAR train/test splits as 6-channel windows.

    No shuffling, subsampling, or re-splitting is performed.
    """

    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"UCI HAR dataset directory not found: {root}")

    X_train, y_train, subjects_train = _load_split(root, "train")
    X_test, y_test, _ = _load_split(root, "test")

    expected_train = (OFFICIAL_TRAIN_WINDOWS, WINDOW_LENGTH, NUM_CHANNELS)
    expected_test = (OFFICIAL_TEST_WINDOWS, WINDOW_LENGTH, NUM_CHANNELS)
    assert X_train.shape == expected_train, (
        f"Unexpected official-train shape {X_train.shape}; expected {expected_train}. "
        f"Channels used: {SIGNAL_CHANNELS}"
    )
    assert X_test.shape == expected_test, (
        f"Unexpected official-test shape {X_test.shape}; expected {expected_test}."
    )
    assert y_train.shape == (OFFICIAL_TRAIN_WINDOWS,), y_train.shape
    assert y_test.shape == (OFFICIAL_TEST_WINDOWS,), y_test.shape
    assert subjects_train.shape == (OFFICIAL_TRAIN_WINDOWS,), subjects_train.shape

    assert np.all((y_train >= 0) & (y_train < NUM_CLASSES)), "train labels out of range"
    assert np.all((y_test >= 0) & (y_test < NUM_CLASSES)), "test labels out of range"
    assert np.all(np.isfinite(X_train)) and np.all(np.isfinite(X_test)), (
        "Non-finite values found in the raw signals."
    )

    # Sanity check: total_acc keeps gravity, so channels 0-2 must have a
    # clearly non-zero mean BEFORE any scaling.  A near-zero mean here would
    # mean body_acc was loaded by mistake (gravity lost).
    raw_total_acc_mean = X_train[:, :, 0:3].mean(axis=(0, 1))
    raw_total_acc_std = X_train[:, :, 0:3].std(axis=(0, 1))
    print(
        "[data] raw total_acc means (gravity present): "
        + ", ".join(f"{name}={value:+.3f}" for name, value in zip(SIGNAL_CHANNELS[:3], raw_total_acc_mean))
    )
    print(
        "[data] raw total_acc std:                  "
        + ", ".join(f"{name}={value:.3f}" for name, value in zip(SIGNAL_CHANNELS[:3], raw_total_acc_std))
    )
    if not np.all(np.abs(raw_total_acc_mean) > 1e-2):
        raise AssertionError(
            "Channels 0-2 (total_acc) have a near-zero mean before scaling. "
            "Gravity appears to be missing; check that body_acc was not used."
        )
    if not np.all(raw_total_acc_std > 1e-2):
        raise AssertionError("Channels 0-2 (total_acc) have near-zero variance.")

    return UciHarData(
        X_train=X_train,
        y_train=y_train,
        subjects_train=subjects_train,
        X_test=X_test,
        y_test=y_test,
    )


def _fingerprint(X: np.ndarray) -> str:
    """Stable fingerprint of the exact windows a scaler was fitted on."""

    contiguous = np.ascontiguousarray(np.asarray(X, dtype="<f4"))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:32]


class Scaler:
    """Global per-channel standardization fitted on full windows.

    ``fit`` is only ever called with training windows and records provenance
    (source label, window count, and a content fingerprint).  This makes it
    possible to assert that the scaler was not fitted on validation/test data.
    """

    def __init__(
        self,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        source: str | None = None,
        n_windows: int | None = None,
        fingerprint: str | None = None,
    ) -> None:
        self.mean_ = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.std_ = None if std is None else np.asarray(std, dtype=np.float64)
        self.source_ = source
        self.n_windows_ = n_windows
        self.fingerprint_ = fingerprint

    def fit(self, X: np.ndarray, *, source: str) -> "Scaler":
        """Fit one mean/std per channel over axes (0, 1).

        ``source`` documents the exact training fold used.  Only training
        sources are accepted.
        """

        if source not in {"train_fold", "official_train"}:
            raise ValueError(
                f"Scaler source must be a training fold, got {source!r}. "
                "Never fit the scaler on validation or test data."
            )
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3 or X.shape[2] != NUM_CHANNELS:
            raise ValueError(
                f"Expected windows of shape (N, {WINDOW_LENGTH}, {NUM_CHANNELS}), got {X.shape}"
            )

        self.fingerprint_ = _fingerprint(X)
        self.n_windows_ = int(X.shape[0])
        self.source_ = source

        X64 = X.astype(np.float64)
        self.mean_ = X64.mean(axis=(0, 1))
        self.std_ = X64.std(axis=(0, 1))  # population std, like StandardScaler

        if self.mean_.shape != (NUM_CHANNELS,) or self.std_.shape != (NUM_CHANNELS,):
            raise AssertionError("Scaler statistics have the wrong shape.")
        if not np.all(np.isfinite(self.mean_)) or not np.all(np.isfinite(self.std_)):
            raise AssertionError("Scaler produced non-finite statistics.")
        if np.any(self.std_ < 1e-8):
            raise AssertionError("A channel has (near) zero variance; refusing to divide.")

        # Recompute independently to make sure the stored statistics really
        # come from these windows.
        assert np.allclose(self.mean_, X64.mean(axis=(0, 1)), atol=1e-9)
        assert np.allclose(self.std_, X64.std(axis=(0, 1)), atol=1e-9)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler is not fitted.")
        X = np.asarray(X, dtype=np.float32)
        scaled = (X - self.mean_[None, None, :].astype(np.float32)) / self.std_[
            None, None, :
        ].astype(np.float32)
        return scaled.astype(np.float32, copy=False)

    def assert_fitted_on(self, X: np.ndarray, *, source: str) -> None:
        """Assert provenance and exact window content."""

        if self.mean_ is None:
            raise AssertionError("Scaler is not fitted.")
        if self.source_ != source:
            raise AssertionError(
                f"Scaler source is {self.source_!r}, expected {source!r}."
            )
        if self.n_windows_ != int(X.shape[0]):
            raise AssertionError(
                f"Scaler saw {self.n_windows_} windows, expected {X.shape[0]}."
            )
        if self.fingerprint_ != _fingerprint(X):
            raise AssertionError(
                "Scaler fingerprint does not match the supplied training windows. "
                "It may have been fitted on a different (e.g. test) split."
            )

    def save(self, path: str | Path) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot save an unfitted scaler.")
        payload = {
            "channels": list(SIGNAL_CHANNELS),
            "mean": [float(v) for v in self.mean_],
            "std": [float(v) for v in self.std_],
            "source": self.source_,
            "n_windows": self.n_windows_,
            "fingerprint": self.fingerprint_,
            "normalization": "global_per_channel_over_train_windows",
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Scaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(payload["channels"]) != SIGNAL_CHANNELS:
            raise ValueError(
                f"Scaler channel order {payload['channels']} does not match "
                f"the benchmark order {list(SIGNAL_CHANNELS)}."
            )
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            source=payload.get("source"),
            n_windows=payload.get("n_windows"),
            fingerprint=payload.get("fingerprint"),
        )


def subject_split(
    subjects: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed subject-wise 80/20 split of the official training data."""

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_FRACTION,
        random_state=VALIDATION_RANDOM_STATE,
    )
    train_idx, val_idx = next(splitter.split(np.zeros(len(subjects)), y, groups=subjects))

    train_subjects = set(np.unique(subjects[train_idx]).tolist())
    val_subjects = set(np.unique(subjects[val_idx]).tolist())
    assert train_subjects.isdisjoint(val_subjects), (
        "Subject leakage between the train fold and the validation fold."
    )
    assert len(train_idx) + len(val_idx) == len(subjects)

    print(
        f"[data] subject-wise split: train_fold={len(train_idx)} windows "
        f"({len(train_subjects)} subjects), val={len(val_idx)} windows "
        f"({len(val_subjects)} subjects), random_state={VALIDATION_RANDOM_STATE}"
    )
    return train_idx, val_idx


def class_support(y: np.ndarray) -> dict[str, int]:
    counts = np.bincount(y, minlength=NUM_CLASSES)
    return {name: int(count) for name, count in zip(ACTIVITY_NAMES, counts)}


def describe_splits(data: UciHarData, val_idx: Iterable[int]) -> None:
    val_idx = np.asarray(list(val_idx), dtype=np.int64)
    print(f"[data] official train windows: {len(data.X_train)}")
    print(f"[data] official test windows:  {len(data.X_test)}")
    print(f"[data] class support (train): {class_support(data.y_train)}")
    print(f"[data] class support (val):   {class_support(data.y_train[val_idx])}")
    print(f"[data] class support (test):  {class_support(data.y_test)}")
