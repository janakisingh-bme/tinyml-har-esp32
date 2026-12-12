#!/usr/bin/env python3
"""Flash the HAR6 firmware / model image with esptool.

The board's CH340 adapter does not drive GPIO0, so the user must put the chip
in download mode manually (hold BOOT, tap EN, release BOOT).  This helper uses
`--before no_reset` so it never tries to reset the board out of download mode.

Examples (run after `D:\\esp\\esp-idf\\export.ps1`):
  python esp32/host/flash_esp32.py --full --image results/esp32/images/har6_dws_cnn_seed42.bin
  python esp32/host/flash_esp32.py --data-only --image results/esp32/images/har6_res_se_cnn_seed42.bin
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "esp32" / "build"
BOOTLOADER = BUILD_DIR / "bootloader" / "bootloader.bin"
PARTITION_TABLE = BUILD_DIR / "partition_table" / "partition-table.bin"
APP = BUILD_DIR / "har6_tflm_esp32.bin"
DATA_OFFSET = 0x190000


def run(command: list[str]) -> None:
    print("[flash] " + " ".join(str(part) for part in command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM11")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--image", required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--after", default="no_reset", choices=("hard_reset", "no_reset"))
    args = parser.parse_args()

    if args.full == args.data_only:
        raise SystemExit("Choose exactly one of --full or --data-only")

    image = Path(args.image).resolve()
    if not image.is_file():
        raise FileNotFoundError(image)

    base = [
        sys.executable,
        "-m",
        "esptool",
        "--chip",
        "esp32",
        "--port",
        args.port,
        "--baud",
        str(args.baud),
        "--before",
        "no_reset",
        "--after",
        args.after,
    ]

    if args.full:
        missing = [p for p in (BOOTLOADER, PARTITION_TABLE, APP) if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing build outputs: " + ", ".join(map(str, missing)))
        run(
            base
            + [
                "write_flash",
                "--flash_mode",
                "dio",
                "--flash_freq",
                "80m",
                "--flash_size",
                "4MB",
                "0x1000",
                str(BOOTLOADER),
                "0x8000",
                str(PARTITION_TABLE),
                "0x10000",
                str(APP),
                hex(DATA_OFFSET),
                str(image),
            ]
        )
    else:
        run(
            base
            + [
                "write_flash",
                "--flash_size",
                "4MB",
                hex(DATA_OFFSET),
                str(image),
            ]
        )

    if args.after == "no_reset":
        print("[flash] chip left in the ROM bootloader.")
        print(
            "[flash] start the run and watch it live with:\n"
            f"        python esp32/host/capture_serial.py --port {args.port} "
            f"--reset-esptool --out results/esp32/<model>/raw_serial.log"
        )


if __name__ == "__main__":
    main()
