"""The four benchmark architectures.

All models take input ``(128, 6)`` and output a 6-class softmax.  The three
ported architectures keep the original layer configuration and
hyperparameters; only the input channel count changed from 9 to 6.

The TCN is new.  Dilations are implemented as a 2-D convolution on a reshaped
``(1, T, C)`` tensor (kernel ``(1, 3)``, dilation on the time axis) instead of
``Conv1D(dilation_rate=d)``.

Keras 3's ``Conv2D`` calls ``tf.nn.convolution``, which rewrites dilated
convolutions to ``SpaceToBatchND -> Conv2D -> BatchToSpaceND`` at the
TensorFlow graph level; TF 2.22's TFLite converter keeps that pattern.  The
small ``DilatedConv2D`` layer below calls ``tf.nn.conv2d`` directly, so the
exported int8 graph contains a native dilated ``CONV_2D`` and no
``SPACE_TO_BATCH_ND`` / ``BATCH_TO_SPACE_ND``.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.models import Model

from .data import ACTIVITY_NAMES, NUM_CHANNELS, NUM_CLASSES, WINDOW_LENGTH

MAX_PARAMS = 25_000
TCN_MIN_PARAMS = 12_000

MODEL_NAMES = ("res_se_cnn", "dws_cnn", "cnn_gru", "tcn")


def _compile(model: Model) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def _check_param_budget(model: Model, name: str, *, minimum: int | None = None) -> Model:
    params = int(model.count_params())
    print(f"[model] {name}: {params:,} parameters")
    if params > MAX_PARAMS:
        raise AssertionError(
            f"{name} has {params:,} parameters, exceeding the {MAX_PARAMS:,} limit."
        )
    if minimum is not None and params < minimum:
        raise AssertionError(
            f"{name} has {params:,} parameters, below the required minimum of {minimum:,}."
        )
    return model


# ---------------------------------------------------------------------------
# 1. Residual SE-CNN (ported from laying_target_experiment.py::build_model)
# ---------------------------------------------------------------------------


def build_res_se_cnn() -> Model:
    """Conv1D + squeeze-and-excitation + residual separable block + GAP/GMP."""

    inputs = layers.Input(shape=(WINDOW_LENGTH, NUM_CHANNELS), name="signals")
    x = layers.Conv1D(32, kernel_size=5, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    channels = int(x.shape[-1])
    attention = layers.GlobalAveragePooling1D()(x)
    attention = layers.Dense(channels // 4, activation="relu")(attention)
    attention = layers.Dense(channels, activation="sigmoid")(attention)
    attention = layers.Reshape((1, channels))(attention)
    x = layers.Multiply()([x, attention])
    x = layers.MaxPooling1D(pool_size=2)(x)

    shortcut = layers.Conv1D(64, kernel_size=1, padding="same", use_bias=False)(x)
    shortcut = layers.BatchNormalization()(shortcut)

    residual = layers.SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(x)
    residual = layers.BatchNormalization()(residual)
    residual = layers.Activation("relu")(residual)
    residual = layers.SeparableConv1D(
        64, kernel_size=3, padding="same", use_bias=False
    )(residual)
    residual = layers.BatchNormalization()(residual)
    channels = int(residual.shape[-1])
    attention = layers.GlobalAveragePooling1D()(residual)
    attention = layers.Dense(channels // 8, activation="relu")(attention)
    attention = layers.Dense(channels, activation="sigmoid")(attention)
    attention = layers.Reshape((1, channels))(attention)
    residual = layers.Multiply()([residual, attention])
    x = layers.Add()([shortcut, residual])
    x = layers.Activation("relu")(x)

    average_features = layers.GlobalAveragePooling1D()(x)
    maximum_features = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([average_features, maximum_features])
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="res_se_cnn")
    return _check_param_budget(_compile(model), "res_se_cnn")


# ---------------------------------------------------------------------------
# 2. Pure depthwise-separable CNN (port of depthwise_separable_experiment.py)
# ---------------------------------------------------------------------------


def build_dws_cnn() -> Model:
    inputs = layers.Input(shape=(WINDOW_LENGTH, NUM_CHANNELS), name="signals")
    x = layers.SeparableConv1D(32, kernel_size=5, padding="same", use_bias=False)(
        inputs
    )
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.SeparableConv1D(64, kernel_size=5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.SeparableConv1D(64, kernel_size=3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="dws_cnn")
    return _check_param_budget(_compile(model), "dws_cnn")


# ---------------------------------------------------------------------------
# 3. CNN-GRU (port of cnn_gru_experiment.py; unrolled 4-step GRU)
# ---------------------------------------------------------------------------


def build_cnn_gru() -> Model:
    inputs = layers.Input(shape=(WINDOW_LENGTH, NUM_CHANNELS), name="signals")
    x = layers.Conv1D(32, kernel_size=5, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # Pool to 4 recurrent steps before unrolling; fewer repeated operations
    # reduce the full-int8 TFLite graph while preserving the GRU width.
    x = layers.MaxPooling1D(pool_size=32)(x)
    x = layers.GRU(64, unroll=True, reset_after=True)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="cnn_gru")
    return _check_param_budget(_compile(model), "cnn_gru")


# ---------------------------------------------------------------------------
# 4. Dilated TCN
# ---------------------------------------------------------------------------

TCN_DILATIONS = (1, 2, 4, 8, 16)
TCN_FILTERS = (16, 24, 24, 32, 32)
TCN_HEAD_FILTERS = 16
TCN_STEM_FILTERS = 16
TCN_KERNEL_SIZE = 3


class DilatedConv2D(layers.Layer):
    """Conv2D with a native ``tf.nn.conv2d`` dilation (no space-to-batch)."""

    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dilation: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)

    def build(self, input_shape) -> None:
        in_channels = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(1, self.kernel_size, in_channels, self.filters),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        return tf.nn.conv2d(
            inputs,
            self.kernel,
            strides=(1, 1, 1, 1),
            padding="SAME",
            dilations=(1, self.dilation, 1, 1),
        )

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "filters": self.filters,
                "kernel_size": self.kernel_size,
                "dilation": self.dilation,
            }
        )
        return config


def _dilated_conv(
    x: tf.Tensor, filters: int, dilation: int, *, block: str, step: int
) -> tf.Tensor:
    x = DilatedConv2D(
        filters,
        TCN_KERNEL_SIZE,
        dilation,
        name=f"{block}_conv{step}_d{dilation}",
    )(x)
    x = layers.BatchNormalization(name=f"{block}_bn{step}_d{dilation}")(x)
    return layers.Activation("relu", name=f"{block}_relu{step}_d{dilation}")(x)


def tcn_receptive_field() -> int:
    """Receptive field in samples for the fixed TCN layout.

    One stem conv, five residual blocks with two dilated convs each, and one
    head conv.  For stride 1: RF = 1 + sum((kernel_size - 1) * dilation).
    """

    convs: list[tuple[int, int]] = [(TCN_KERNEL_SIZE, 1)]  # stem
    for dilation in TCN_DILATIONS:
        convs.append((TCN_KERNEL_SIZE, dilation))
        convs.append((TCN_KERNEL_SIZE, dilation))
    convs.append((TCN_KERNEL_SIZE, 1))  # head
    rf = 1 + sum((kernel - 1) * dilation for kernel, dilation in convs)
    return rf


def build_tcn() -> Model:
    inputs = layers.Input(shape=(WINDOW_LENGTH, NUM_CHANNELS), name="signals")
    # (batch, T, C) -> (batch, 1, T, C): dilated Conv2D avoids
    # SPACE_TO_BATCH_ND / BATCH_TO_SPACE_ND in the int8 TFLite graph.
    x = layers.Reshape((1, WINDOW_LENGTH, NUM_CHANNELS), name="as_height_1")(inputs)

    x = DilatedConv2D(
        TCN_STEM_FILTERS, TCN_KERNEL_SIZE, 1, name="stem_conv"
    )(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)

    for index, (filters, dilation) in enumerate(
        zip(TCN_FILTERS, TCN_DILATIONS), start=1
    ):
        block = f"block{index}"
        shortcut = x
        y = _dilated_conv(x, filters, dilation, block=block, step=1)
        y = _dilated_conv(y, filters, dilation, block=block, step=2)

        if int(shortcut.shape[-1]) != filters:
            shortcut = DilatedConv2D(
                filters, 1, 1, name=f"{block}_projection"
            )(shortcut)
            shortcut = layers.BatchNormalization(name=f"{block}_projection_bn")(
                shortcut
            )

        x = layers.Add(name=f"{block}_add")([shortcut, y])
        x = layers.Activation("relu", name=f"{block}_out_relu")(x)

    # Final temporal projection.  Together with the stem this brings the
    # receptive field to 129 samples, i.e. >= the 128-sample window.
    x = DilatedConv2D(
        TCN_HEAD_FILTERS, TCN_KERNEL_SIZE, 1, name="head_conv"
    )(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Activation("relu", name="head_relu")(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="classifier")(x)

    model = Model(inputs=inputs, outputs=outputs, name="tcn")

    receptive_field = tcn_receptive_field()
    print(
        f"[model] tcn receptive field: {receptive_field} samples "
        f"(dilations {TCN_DILATIONS}, kernel {TCN_KERNEL_SIZE}, two convs/block)"
    )
    if receptive_field < WINDOW_LENGTH:
        raise AssertionError(
            f"TCN receptive field {receptive_field} < window length {WINDOW_LENGTH}."
        )

    return _check_param_budget(
        _compile(model), "tcn", minimum=TCN_MIN_PARAMS
    )


MODEL_BUILDERS = {
    "res_se_cnn": build_res_se_cnn,
    "dws_cnn": build_dws_cnn,
    "cnn_gru": build_cnn_gru,
    "tcn": build_tcn,
}


# ---------------------------------------------------------------------------
# MAC counter
# ---------------------------------------------------------------------------


def _macs_for_layer(layer: layers.Layer) -> int:
    """MACs for Conv/DepthwiseConv/SeparableConv/Dense (and unrolled GRU)."""

    output_shape = tuple(layer.output.shape)
    class_name = type(layer).__name__
    weights = layer.get_weights()

    if isinstance(layer, layers.SeparableConv1D) or class_name == "SeparableConv1D":
        # depthwise + pointwise, per output timestep
        kernel, pointwise = weights[0], weights[1]
        timesteps = int(output_shape[1])
        in_channels = int(layer.input.shape[-1])
        out_channels = int(output_shape[-1])
        kernel_size = int(kernel.shape[0])
        return timesteps * (in_channels * kernel_size + in_channels * out_channels)

    if isinstance(layer, layers.Conv1D) or class_name == "Conv1D":
        kernel = weights[0]
        kernel_size, in_channels, out_channels = (int(v) for v in kernel.shape)
        return int(output_shape[1]) * kernel_size * in_channels * out_channels

    if isinstance(layer, layers.DepthwiseConv1D) or class_name == "DepthwiseConv1D":
        kernel = weights[0]
        kernel_size = int(kernel.shape[0])
        in_channels = int(layer.input.shape[-1])
        return int(output_shape[1]) * kernel_size * in_channels

    if isinstance(layer, DilatedConv2D):
        kernel = weights[0]
        kh, kw, in_channels, out_channels = (int(v) for v in kernel.shape)
        out_height, out_width = int(output_shape[1]), int(output_shape[2])
        return out_height * out_width * kh * kw * in_channels * out_channels

    if isinstance(layer, layers.Conv2D) or class_name == "Conv2D":
        kernel = weights[0]
        kh, kw, in_channels, out_channels = (int(v) for v in kernel.shape)
        out_height, out_width = int(output_shape[1]), int(output_shape[2])
        return out_height * out_width * kh * kw * in_channels * out_channels

    if isinstance(layer, layers.DepthwiseConv2D) or class_name == "DepthwiseConv2D":
        kernel = weights[0]
        kh, kw, in_channels, _ = (int(v) for v in kernel.shape)
        out_height, out_width = int(output_shape[1]), int(output_shape[2])
        return out_height * out_width * kh * kw * in_channels

    if isinstance(layer, layers.Dense) or class_name == "Dense":
        in_features = int(layer.input.shape[-1])
        out_features = int(output_shape[-1])
        return in_features * out_features

    if isinstance(layer, layers.GRU) or class_name in {"GRU", "LSTM"}:
        # Unrolled recurrent layer: TFLite lowers it to dense/fully-connected
        # ops.  Count the gate matmuls per timestep.
        timesteps = int(layer.input.shape[1])
        input_dim = int(layer.input.shape[2])
        units = int(layer.units)
        return timesteps * 3 * (input_dim * units + units * units)

    return 0


def _dense_macs_for_gru(layer: layers.GRU) -> int:
    return _macs_for_layer(layer)


def count_macs(model: Model) -> int:
    total = 0
    for layer in model.layers:
        if isinstance(layer, layers.InputLayer):
            continue
        total += _macs_for_layer(layer)
    return int(total)


def macs_table(entries: Iterable[tuple[str, Model]]) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    for name, model in entries:
        params = int(model.count_params())
        macs = count_macs(model)
        rows.append({"model": name, "params": params, "macs": macs})
    return rows


def print_macs_table(rows: Iterable[dict[str, int]]) -> None:
    print("\n[models] parameter and MAC budget")
    header = f"{'model':<12} {'params':>8} {'MACs':>12} {'params<=25k':>12}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['model']:<12} {row['params']:>8,} {row['macs']:>12,} "
            f"{'yes' if row['params'] <= MAX_PARAMS else 'NO':>12}"
        )
    print()


# Silence an unused-import warning for ACTIVITY_NAMES while keeping the module
# self-describing for interactive use.
_ = ACTIVITY_NAMES
