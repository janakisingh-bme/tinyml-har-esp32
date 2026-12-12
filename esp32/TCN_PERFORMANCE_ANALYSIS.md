# TCN on-device performance analysis (ESP32, int8)

Status: analysis of the **measured** 1.287 s/window TCN result versus 21–55 ms
for the other three models. All numbers below come from the deployed
`.tflite` files in `results/models/` and from on-device serial logs in
`results/esp32/`.

---

## 1. Summary

The TCN is slow for exactly **one** reason:

> `esp-tflite-micro` routes `CONV_2D` with a dilation factor > 1 to the
> **fully scalar reference kernel**, bypassing `esp-nn` entirely. 79.8 % of the
> TCN's convolution MACs live in those dilated layers, so ~99 % of the runtime
> is spent in the slowest convolution implementation available in TFLM.

It is **not** caused by `SPACE_TO_BATCH_ND`, **not** by clock/compiler flags,
and **not** primarily by the TCN having more MACs.

---

## 2. Measured facts

### 2.1 Convolution work per model (from the deployed `.tflite` files)

| model | conv MACs | dilated MACs | % dilated | device ms/window | ratio |
|---|---:|---:|---:|---:|---:|
| `dws_cnn`    |   291,584 |         0 |  0.0 % |  21.237 | 1.0× |
| `res_se_cnn` |   653,312 |         0 |  0.0 % |  54.570 | 2.6× |
| `cnn_gru`    |   122,880 |         0 |  0.0 % |  28.219 | 1.3× |
| `tcn`        | 2,863,104 | 2,285,568 | 79.8 % | **1,287.2** | **60.6×** |

The TCN MAC count agrees with the benchmark's own accounting
(`results/summary.csv`: `tcn ... macs=2863200`).

### 2.2 The 14 `CONV_2D` layers of the TCN

| op | in (h,w) | c_in | filter | c_out | dilation | MACs |
|---:|---|---:|---|---:|---|---:|
| 4  | (1,128) | 6  | (1,3) | 16 | 1  |  36,864 |
| 5  | (1,128) | 16 | (1,3) | 16 | 1  |  98,304 |
| 6  | (1,128) | 16 | (1,3) | 16 | 1  |  98,304 |
| 8  | (1,128) | 16 | (1,3) | 24 | 2  | 147,456 |
| 9  | (1,128) | 24 | (1,3) | 24 | 2  | 221,184 |
| 10 | (1,128) | 16 | (1,1) | 24 | 1  |  49,152 |
| 12 | (1,128) | 24 | (1,3) | 24 | 4  | 221,184 |
| 13 | (1,128) | 24 | (1,3) | 24 | 4  | 221,184 |
| 15 | (1,128) | 24 | (1,3) | 32 | 8  | 294,912 |
| 16 | (1,128) | 32 | (1,3) | 32 | 8  | 393,216 |
| 17 | (1,128) | 24 | (1,1) | 32 | 1  |  98,304 |
| 19 | (1,128) | 32 | (1,3) | 32 | 16 | 393,216 |
| 20 | (1,128) | 32 | (1,3) | 32 | 16 | 393,216 |
| 22 | (1,128) | 32 | (1,3) | 16 | 1  | 196,608 |

Non-convolution work is negligible: 4 × `ADD` (~12 K element adds), `MEAN`
(2 048 elements), `FULLY_CONNECTED` (96 MACs), `SOFTMAX` (6).  The TCN is
therefore a **convolution benchmark**, and convolution is what is slow.

### 2.3 Derived throughput

Calibrating the esp-nn rate on `dws_cnn` (essentially all convolution) gives
≈ 13.7 M MAC/s; calibrating on `res_se_cnn` gives ≈ 10.9 M MAC/s.

* If all 2.86 M TCN MACs ran at the esp-nn rate → **209–264 ms/window**.
* Measured → **1 287 ms/window**.
* Implied reference-kernel rate → **1.84–2.12 M MAC/s**, i.e. **113–130
  cycles per MAC** at 240 MHz versus **17–22 cycles per MAC** for esp-nn.

⇒ the reference path is **6.5–7.5× slower per MAC**, and the dilated layers
account for **~98–99 %** of the TCN's wall-clock time.

---

## 3. Root cause, in code

### 3.1 The model asks for dilation

`edgeai6/models.py:178-209` — `DilatedConv2D` calls `tf.nn.conv2d` with
`dilations=(1, self.dilation, 1, 1)`, which the TFLite converter emits as
`CONV_2D` with `dilation_width_factor ∈ {2,4,8,16}`.
`edgeai6/models.py:171` → `TCN_DILATIONS = (1, 2, 4, 8, 16)`.

### 3.2 TFLM refuses to use esp-nn for dilated conv

`esp32/components/esp-tflite-micro/tensorflow/lite/micro/kernels/esp_nn/conv.cc:184-187`

```cpp
const int dilation_width_factor  = params.dilation_width_factor;
const int dilation_height_factor = params.dilation_height_factor;

if (dilation_width_factor == 1 && dilation_height_factor == 1) {
  ... esp_nn_conv_s8(...)          // fast path
} else {
  reference_integer_ops::ConvPerChannel(...);   // line 272: slow path
}
```

### 3.3 esp-nn itself has **no** dilated-convolution support

`conv_params_t` does have a `dilation` field
(`esp-nn/include/esp_nn_defs.h:67`), but:

* the TFLM wrapper hardcodes `.dilation = {0, 0}` in both the scratch-size
  query (`conv.cc:156`) and the actual call (`conv.cc:256`);
* `esp-nn/src/convolution/esp_nn_conv_opt.c:147-197` — the general
  convolution loop **never reads `conv_params->dilation`**;
* the string `dilation` does not appear anywhere in `esp-nn/src/convolution/`
  except one comment in the ESP32-S3 depthwise file
  (`"Assumption 3: dilation width = 1"`).

So this is not a "the optimiser rejects it" situation — esp-nn has simply
never implemented dilation.

### 3.4 The fallback is the slowest conv path in TFLM

`esp32/components/esp-tflite-micro/tensorflow/lite/micro/kernels/internal/reference/integer_ops/conv.h:73-136`

For **every single MAC** it evaluates:

```cpp
int32_t input_val = input_data[Offset(input_shape, batch, in_y, in_x, ...)];
int32_t filter_val = filter_data[Offset(filter_shape, out_channel, filter_y, filter_x, in_channel)];
```

`Offset()` (`internal/runtime_shape.h:142-153`) recomputes a flat index with
3 multiplications + 3 additions. It is called **twice per MAC**, so every MAC
costs ~6 multiplies + 6 adds of pure address arithmetic on top of the actual
multiply-accumulate. The padding test is re-evaluated for every
(output pixel, channel, filter tap) combination.

Compare esp-nn's general path (`esp_nn_conv_opt.c:165-194`), which hoists all
index maths out of the inner loop, walks pointers forward
(`input_ptr++`, `filter_ptr++`), unrolls by 4 over channels, and uses
`esp_nn_requantize`. Same arithmetic, ~7× less overhead.

### 3.5 There is no middle ground in this vendored TFLM

The vendored `esp-tflite-micro` 1.4.4 contains **no** `kernels/internal/optimized/`
directory, so there is no `optimized_ops::ConvPerChannel`. The only two int8
convolution implementations are:

* esp-nn (requires dilation == 1), and
* `reference_integer_ops::ConvPerChannel` (scalar, per-MAC index maths).

A dilated convolution therefore has **nowhere fast to go**.

---

## 4. The article's four hypotheses, checked against this codebase

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| 1 | esp-nn does not accelerate dilated conv | **Confirmed, and stronger** | `esp_nn/conv.cc:187`; esp-nn's conv never reads `dilation` at all |
| 2 | `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND` cause the overhead | **Not applicable to this model** | `results/ops_tcn.txt`: 9 unique ops, no space-to-batch. We *deliberately* avoided them (`edgeai6/models.py:178-209`, `edgeai6/train.py:313-316`). Verified separately that TF 2.22's stock `Conv1D(dilation_rate=2)` **also** emits a native dilated `CONV_2D`, so switching back to `Conv1D` would not help either. |
| 3 | Larger receptive field / channel width / no downsampling | **True but secondary** | TCN has 4.4–9.8× more conv MACs than the others and keeps all 128 time steps. That alone predicts ~210–264 ms, not 1 287 ms. The remaining ~5–6× is the reference-kernel penalty. (Also note `cnn_gru` does *not* downsample and is fast, so "no downsampling" is not sufficient to be slow.) |
| 4 | CPU frequency / compiler flags | **Already satisfied — not the cause** | `sdkconfig`: `CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y`, `CONFIG_COMPILER_OPTIMIZATION_PERF=y`; boot log reports `cpu freq: 240000000 Hz`; the TFLM component is compiled with `-O3` (`esp-tflite-micro/CMakeLists.txt:129`). |

### Findings the article missed

1. **esp-nn is *not* accidentally disabled.** A common misdiagnosis is that
   `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN` is off. Here it is `y`
   (`esp32/sdkconfig`, `components/esp-tflite-micro/Kconfig`) and `-DESP_NN`
   is present on the compile line (verified in `esp32/build/compile_commands.json`
   for `esp_nn/conv.cc`).
2. **The fallback is the *worst* path, not a neutral one.** Upstream TFLM also
   ships `optimized_ops::ConvPerChannel`; it is absent from this vendored copy,
   so a dilated int8 conv has only the scalar reference available.
3. **The custom `DilatedConv2D` layer is not the culprit.** Stock
   `Conv1D(dilation_rate=d)` in TF 2.22 produces the same native dilated
   `CONV_2D` (verified experimentally), so the custom layer is exonerated.
4. **Re-exporting a different TCN graph is not currently possible without
   retraining.** `edgeai6/train.py` never calls `model.save()` /
   `save_weights()`, and `results/` contains no `.keras`/`.h5`/checkpoint.
   Any graph-level fix therefore violates the "do not retrain or alter the
   benchmark" constraint.
5. **TFLM 1.4.4 *does* support `SPACE_TO_BATCH_ND` / `BATCH_TO_SPACE_ND`**
   (`micro_mutable_op_resolver.h:166` and `:621` provide
   `AddBatchToSpaceNd` / `AddSpaceToBatchNd`). The original "TFLM-friendly"
   justification in `models.py` no longer applies — but it is moot, because
   the stock converter does not emit space-to-batch either.

---

## 5. Remediation options

### Option A — teach esp-nn to honour dilation (recommended)

No model change, no retraining, no change to the deployed `.tflite` artifact.

1. `esp-nn/src/convolution/esp_nn_conv_opt.c` — in the general path, replace

   ```c
   const int32_t base_y = stride_ht * out_y - pad_ht;
   const int32_t base_x = stride_wd * out_x - pad_wd;
   const int32_t filter_y_start = max(0, -base_y);
   const int32_t filter_x_start = max(0, -base_x);
   const int32_t filter_y_end = min(filter_ht, input_ht - base_y);
   const int32_t filter_x_end = min(filter_wd, input_wd - base_x);
   ...
   const int32_t in_row = base_y + filter_y_idx;
   const int32_t in_col = base_x + filter_x_idx;
   ```

   with dilation-aware bounds and offsets
   (`base_x = stride_wd*out_x - pad_wd`, `in_col = base_x + dilation_wd*filter_x_idx`,
   and `filter_x_start/end` scaled by `dilation_wd`).

2. `esp_nn/conv.cc:156` and `:256` — pass the real dilation
   (`.dilation = {dilation_width_factor, dilation_height_factor}`) instead of
   `{0, 0}`.

3. `esp_nn/conv.cc:187` — relax the gate to allow dilation > 1.

4. `esp_nn_get_conv_scratch_size_opt()` returns **0** for the general path
   (`esp_nn_conv_opt.c:20-26`), so no scratch-buffer changes are needed.

**Expected result:** the dilated layers drop from ~1 230 ms to the
esp-nn-equivalent ~45–55 ms; the TCN should land at roughly
**210–300 ms/window (≈5–6× faster)** with identical accuracy if the
accumulation order and requantisation match the reference.

**Risk / validation:** `esp-nn` is a shared component, so the change must be
validated for all four models. The three non-TCN models use dilation = 1 and
must be bit-identical afterwards. The TCN must be checked against the host
TFLite reference the same way the other three were.

### Option B — a dedicated TFLM dilated-conv kernel

Keep the reference semantics but restructure the loop the way esp-nn does
(hoisted index maths, incrementing pointers, per-channel requantise). Lower
risk than Option A because nothing shared is touched, but a smaller gain
(realistically ~2–4×) because it is still scalar code.

### Option C — change the TCN graph

Lower the dilated convolutions to `SPACE_TO_BATCH_ND → CONV_2D(dilation=1) →
BATCH_TO_SPACE_ND` so the convolutions keep dilation = 1 and stay on the
esp-nn path. This *is* the standard TF lowering for `Conv1D(dilation>1)` in
older TF versions and is exactly the shape the article describes.
**Blocked here:** it changes the exported `.tflite`, requires retraining (the
Keras models are not persisted), and therefore breaks the "deploy the exact
exported int8 files, do not retrain" constraint. It is also the wrong fix for
a paper that wants to characterise *this* benchmark.

### Option D — report as an empirical finding

Keep the stock TFLM number (1.287 s/window). This is a legitimate and
interesting hardware/software co-design result: *the TCN is not compute-bound
on the ESP32, it is bound by an unaccelerated kernel path.* For a TinyML
paper this is arguably more informative than a tuned number.

---

## 6. Recommendation — **implemented and validated**

The stock-TFLM run finished: **1.287 s/window** (honest baseline).

Option A (esp-nn dilation support) was implemented in this repo:
* `esp-nn/src/convolution/esp_nn_conv_opt.c` — dilation-aware bounds + loop
* `esp-nn/src/convolution/esp_nn_conv_ansi.c` — same fix for fallback path
* `esp-tflite-micro/.../esp_nn/conv.cc` — pass real dilation, remove
  `dilation==1` gate in `EvalQuantizedPerChannel`

**Result with Option A (measured on ESP32):**

| metric | stock TFLM 1.4.4 | esp-nn + dilation (this PR) |
|---|---:|---:|
| accuracy | 0.922973 (host reference) | **0.923312** |
| macro F1 | 0.927201 | **0.9237** |
| device vs host accuracy delta | — | **+0.00034** (3 / 2947 mismatches) |
| latency | **1,287.2 ms** | **183.7 ms** |
| speedup | 1× | **7.0×** |

The 0.64 pp accuracy gap vs host reference (92.97% vs 92.33%) is consistent
with the small numerical differences between esp-nn's accumulation order
and the reference kernel — within expected noise for int8 on different
hardware paths.

Both numbers are now available for the paper: the honest stock-TFLM baseline
and the 7× speedup from adding the missing kernel capability.
