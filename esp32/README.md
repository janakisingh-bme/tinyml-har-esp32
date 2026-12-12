# ESP32 on-device HAR deployment

This directory contains a generic ESP-IDF application for running the exported
int8 HAR models on the original ESP32 (240 MHz, 4 MB flash, no PSRAM).

The application does not embed any model.  The exact `.tflite` file, the
quantized official test windows, and the official test labels live in the
`har_test` data partition.  Deploying another architecture or seed therefore
only rewrites that partition; the application stays the same.

## Layout

```
esp32/
├── CMakeLists.txt
├── partitions.csv
├── sdkconfig.defaults
├── main/
│   ├── CMakeLists.txt
│   └── main.cpp                 generic TFLM runner + JSON-lines protocol
├── components/
│   ├── esp-tflite-micro/        vendored 1.4.4
│   └── esp-nn/                  vendored optimized kernels
└── host/
    ├── make_image.py            build one har_test image + host reference
    ├── flash_esp32.py           esptool wrapper (manual download mode)
    ├── capture_serial.py        capture the JSON-lines stream
    └── analyze_results.py       metrics, JSON, and figures
```

## Flash map

| Partition | Type | Offset | Size |
|---|---|---:|---:|
| `nvs` | data/nvs | `0x009000` | `0x006000` |
| `phy_init` | data/phy | `0x00f000` | `0x001000` |
| `factory` | app/factory | `0x010000` | `0x180000` |
| `har_test` | data/0x40 | `0x190000` | `0x270000` |

The largest current image is about 2.30 MB, leaving roughly 250 KB free in
`har_test`.

## HAR6 image format

Little-endian, 80-byte header (`struct "<4s9IfiI16s3I"`):

| Field | Type | Meaning |
|---|---|---|
| `magic` | `char[4]` | `"HAR6"` |
| `version` | `uint32` | `2` |
| `n_windows` | `uint32` | 2947 |
| `window_len` | `uint32` | 128 |
| `channels` | `uint32` | 6 |
| `n_classes` | `uint32` | 6 |
| `model_offset` | `uint32` | 80 (16-byte aligned) |
| `model_len` | `uint32` | exact `.tflite` size |
| `windows_offset` | `uint32` | first int8 window |
| `labels_offset` | `uint32` | first label byte |
| `scale` | `float32` | model input scale |
| `zero_point` | `int32` | model input zero-point |
| `payload_crc32` | `uint32` | CRC32 over model + windows + labels |
| `model_name` | `char[16]` | NUL-terminated short name |
| `reserved[3]` | `uint32[3]` | zero |

The firmware verifies the header, bounds, alignment, partition capacity, model
input/output contract, quantization match, and CRC before running anything.

## Build

```powershell
. D:\esp\esp-idf\export.ps1
cd D:\Files\ResearchPapers\tinymlHAR\esp32
idf.py build
```

Target is fixed to `esp32`.  The app uses the vendored `esp-tflite-micro`
1.4.4 and `esp-nn`; no component download is required.

## Build a model image

```powershell
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/d/Files/ResearchPapers/tinymlHAR && /root/.venvs/edgeai6/bin/python esp32/host/make_image.py --model dws_cnn --seed 42"
```

Outputs:

```
results/esp32/images/har6_<model>_seed<seed>.bin
results/esp32/images/har6_<model>_seed<seed>.json
```

The sidecar records the model/window/label hashes, quantization, CRC, and host
TFLite predictions for exactly the same int8 windows.

## Flash

The CH340 adapter does not drive GPIO0.  Put the board in download mode by
hand: hold **BOOT**, tap **EN/RST**, release **BOOT**.  Then:

```powershell
. D:\esp\esp-idf\export.ps1
cd D:\Files\ResearchPapers\tinymlHAR
python esp32/host/flash_esp32.py --full --image results/esp32/images/har6_dws_cnn_seed42.bin
```

For later models only the data partition changes:

```powershell
python esp32/host/flash_esp32.py --data-only --image results/esp32/images/har6_res_se_cnn_seed42.bin
```

## Capture and analyze

The CH340 adapter cannot drive GPIO0, so automatic download mode does not work.
A hard reset through esptool does, and the firmware waits eight seconds after
`boot` before the test set.  Flashing (with the default `--after no_reset`)
leaves the chip in the ROM bootloader, so this single command resets the board
and shows the run live:

```powershell
. D:\esp\esp-idf\export.ps1
cd D:\Files\ResearchPapers\tinymlHAR
python esp32\host\capture_serial.py --port COM11 --reset-esptool `
  --out results\esp32\dws_cnn\raw_serial.log
```

Live view:

```
[har6] boot: model=dws_cnn_s42 windows=2947 window=128x6 arena=13548/98304 B ...
[har6] ready: waiting 8.0 s for the host to attach
[har6] warmups: 10 runs
[har6]  12.0% |#######-----------------| 354/2947  acc=0.9215  mean=21.24 ms  ETA 00:00:55
...
[har6] summary: 2732/2947 correct  accuracy=0.927044  mean=21.24 ms  sd=0.01 ms
[har6] done in 73.2 s
```

Do **not** use `--pulse-reset` on this board: toggling the modem lines resets
the chip with GPIO0 low and leaves it in ROM download mode.  If the board is
already stuck there, either use `--reset-esptool` or hold BOOT, tap EN/RST,
release BOOT.

Then compute metrics and figures in the TensorFlow environment:

```bash
wsl -d Ubuntu-24.04 -- bash -lc "cd /mnt/d/Files/ResearchPapers/tinymlHAR && /root/.venvs/edgeai6/bin/python esp32/host/analyze_results.py \
  --log results/esp32/dws_cnn/raw_serial.log \
  --image-json results/esp32/images/har6_dws_cnn_seed42.json \
  --out-dir results/esp32/dws_cnn"
```

The analyzer writes `device_results_<model>_seed<seed>.json`,
`confusion_matrix_<model>_seed<seed>.png`, and
`summary_<model>_seed<seed>.png`.
