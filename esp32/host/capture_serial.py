#!/usr/bin/env python3
"""Capture the HAR6 JSON-lines stream from the ESP32 over a serial port.

The raw stream is written to ``--out`` incrementally, so the log is usable even
if the run is interrupted.  A human-readable progress view is printed live:

    [har6] stage har6_boot
    [har6] boot: model=dws_cnn_s42 windows=2947 arena_used=... cpu=240.0 MHz
    [har6] ready: waiting 8.0 s for the host to attach
    [har6] warmups: 10 runs
    [har6]  12.0%  354/2947  acc=0.9215  mean=19.86 ms  ETA 00:00:51
    ...
    [har6] summary: 2731/2947 correct  accuracy=0.926705  mean=19.86 ms
    [har6]  min=19.72 ms  max=21.03 ms
    [har6] done

If ``stdout`` is not a terminal (for example when the output is redirected to a
file), the progress line is printed every ``--progress-every`` windows instead
of being redrawn in place, and ``--quiet`` disables the live view entirely.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import serial


class LiveView:
    def __init__(self, stream, is_tty: bool, progress_every: int) -> None:
        self.stream = stream
        self.is_tty = is_tty
        self.progress_every = progress_every
        self.started = time.monotonic()
        self.total = 0
        self.count = 0
        self.correct = 0
        self.sum_us = 0
        self.last_draw = 0.0
        self.wrote_progress = False

    def _say(self, message: str) -> None:
        if self.wrote_progress and self.is_tty:
            self.stream.write("\n")
            self.wrote_progress = False
        self.stream.write(message + "\n")
        self.stream.flush()

    def stage(self, name: str) -> None:
        self._say(f"[har6] stage {name}")

    def boot(self, event: dict) -> None:
        self.total = int(event.get("n_windows", 0))
        if self.progress_every <= 0 and self.total:
            self.progress_every = max(1, self.total // 50)
        cpu = event.get("cpu_hz")
        cpu_text = f"{cpu / 1e6:.0f} MHz" if isinstance(cpu, int) else "?"
        self._say(
            "[har6] boot: model={name} windows={n} window={wl}x{ch} "
            "arena={arena}/{req} B heap={heap} B cpu={cpu}".format(
                name=event.get("model_name", "?"),
                n=event.get("n_windows", "?"),
                wl=event.get("window_len", "?"),
                ch=event.get("channels", "?"),
                arena=event.get("arena_used", "?"),
                req=event.get("arena_requested", "?"),
                heap=event.get("free_heap", "?"),
                cpu=cpu_text,
            )
        )
        self._say(
            "[har6] quant: input scale={scale:.9g} zero_point={zp} "
            "output scale={oscale:.9g} zero_point={ozp}".format(
                scale=event.get("input_scale", float("nan")),
                zp=event.get("input_zero_point", "?"),
                oscale=event.get("output_scale", float("nan")),
                ozp=event.get("output_zero_point", "?"),
            )
        )

    def ready(self, event: dict) -> None:
        delay = float(event.get("delay_ms", 0)) / 1000.0
        self._say(f"[har6] ready: waiting {delay:.1f} s for the host to attach")

    def warmups(self, event: dict) -> None:
        self._say(f"[har6] warmups: {event.get('count', '?')} runs")

    def run(self, event: dict) -> None:
        self.count += 1
        if int(event.get("p", -1)) == int(event.get("y", -2)):
            self.correct += 1
        self.sum_us += int(event.get("t_us", 0))

        every = self.progress_every
        if every <= 0 or self.count % every != 0:
            return
        self._draw(final=False)

    def _draw(self, *, final: bool) -> None:
        total = self.total or self.count
        fraction = self.count / total if total else 0.0
        mean_ms = (self.sum_us / self.count / 1000.0) if self.count else 0.0
        accuracy = (self.correct / self.count) if self.count else 0.0
        remaining_s = max(0.0, (total - self.count) * mean_ms / 1000.0)
        filled = int(round(fraction * 24))
        bar = "#" * filled + "-" * (24 - filled)
        line = (
            f"[har6] {fraction * 100:5.1f}% |{bar}| {self.count}/{total}  "
            f"acc={accuracy:.4f}  mean={mean_ms:.2f} ms  ETA {fmt_eta(remaining_s)}"
        )
        if self.is_tty and not final:
            width = len(line)
            self.stream.write("\r" + line.ljust(width))
            self.stream.flush()
            self.wrote_progress = True
        else:
            self._say(line)

    def error(self, event: dict) -> None:
        self._say("[har6] ERROR: " + json.dumps(event, sort_keys=True))

    def summary(self, event: dict) -> None:
        if self.wrote_progress and self.is_tty:
            self.stream.write("\n")
            self.wrote_progress = False
        total = event.get("n", self.count)
        correct = event.get("correct", self.correct)
        accuracy = float(event.get("accuracy", 0.0))
        mean_ms = float(event.get("mean_us", 0.0)) / 1000.0
        stdev_ms = float(event.get("stdev_us", 0.0)) / 1000.0
        min_ms = float(event.get("min_us", 0.0)) / 1000.0
        max_ms = float(event.get("max_us", 0.0)) / 1000.0
        self._say(
            f"[har6] summary: {correct}/{total} correct  accuracy={accuracy:.6f}  "
            f"mean={mean_ms:.2f} ms  sd={stdev_ms:.2f} ms"
        )
        self._say(
            f"[har6]  min={min_ms:.2f} ms  max={max_ms:.2f} ms  "
            f"arena_used={event.get('arena_used', '?')} B  "
            f"min_free_heap={event.get('min_free_heap', '?')} B"
        )

    def done(self) -> None:
        elapsed = time.monotonic() - self.started
        self._say(f"[har6] done in {elapsed:.1f} s")


def fmt_eta(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def esptool_hard_reset(port: str) -> None:
    """Reset the chip through esptool's known-good DTR/RTS sequence.

    The board's CH340 wiring does not let us enter download mode automatically,
    but a hard reset from the ROM bootloader does work.  Flashing leaves the
    chip in that bootloader, so this is the reliable way to start a capture.
    """
    command = [
        sys.executable,
        "-m",
        "esptool",
        "--chip",
        "esp32",
        "--port",
        port,
        "--before",
        "no_reset",
        "--after",
        "hard_reset",
        "chip_id",
    ]
    print("[capture] resetting the chip with esptool")
    sys.stdout.flush()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(
            "[capture] esptool could not reset the board. Put it in download mode "
            "(hold BOOT, tap EN/RST, release BOOT) and try again.\n"
            + (result.stdout or "")
            + (result.stderr or "")
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM11")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--reset-esptool",
        action="store_true",
        help="hard-reset the chip with esptool before reading (recommended)",
    )
    parser.add_argument(
        "--pulse-reset",
        action="store_true",
        help="pulse RTS to reset; can leave some CH340 boards in download mode",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
        help="windows between progress lines (0 = 50 lines per run)",
    )
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log = out_path.open("wb")

    view = LiveView(
        sys.stdout,
        is_tty=sys.stdout.isatty(),
        progress_every=args.progress_every,
    )
    quiet = args.quiet

    captured = bytearray()
    pending = bytearray()
    started = time.monotonic()
    done_seen_at: float | None = None
    error_seen_at: float | None = None
    last_report = started
    total_runs = 0

    def handle_line(raw: bytes) -> None:
        nonlocal done_seen_at, error_seen_at, total_runs
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return
        if not text.startswith("{"):
            # Boot ROM noise / stray bytes at reset.
            return
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if quiet:
            if kind == "done":
                done_seen_at = time.monotonic()
            return
        if kind == "stage":
            view.stage(str(event.get("name", "?")))
        elif kind == "boot":
            view.boot(event)
        elif kind == "ready":
            view.ready(event)
        elif kind == "warmups":
            view.warmups(event)
        elif kind == "run":
            total_runs += 1
            view.run(event)
        elif kind == "summary":
            view.summary(event)
        elif kind == "error":
            view.error(event)
            error_seen_at = time.monotonic()
        elif kind == "done":
            view.done()
            done_seen_at = time.monotonic()

    if args.reset_esptool:
        esptool_hard_reset(args.port)
        # The firmware waits eight seconds after `boot` before the test set, so
        # the port can be opened a moment later without losing records.
        time.sleep(0.2)

    with serial.Serial(args.port, args.baud, timeout=0.2) as port:
        if args.pulse_reset:
            # Kept only for adapters where this works; on the CH340 used here it
            # resets the chip with GPIO0 low and lands in ROM download mode.
            port.dtr = False
            port.rts = True
            time.sleep(0.15)
            port.rts = False
            time.sleep(0.15)
        time.sleep(0.2)
        port.reset_input_buffer()

        print(f"[capture] listening on {args.port} at {args.baud} baud")
        print(f"[capture] writing {out_path}")
        sys.stdout.flush()

        while True:
            now = time.monotonic()
            if now - started > args.timeout:
                print(f"[capture] timeout after {args.timeout:.0f}s")
                break
            chunk = port.read(8192)
            if chunk:
                captured.extend(chunk)
                log.write(chunk)
                log.flush()
                pending.extend(chunk)
                while True:
                    newline = pending.find(b"\n")
                    if newline < 0:
                        break
                    handle_line(bytes(pending[:newline]))
                    del pending[: newline + 1]
            # These checks must also run when the serial port has gone quiet;
            # otherwise a completed run waits for the full capture timeout.
            if done_seen_at is not None and now - done_seen_at >= 1.5:
                break
            if error_seen_at is not None and now - error_seen_at >= 2.0:
                break
            if not quiet and now - last_report >= 10.0 and total_runs == 0:
                print(f"[capture] {now - started:6.1f}s  {len(captured)} bytes  no run lines yet")
                sys.stdout.flush()
                last_report = now

    log.close()
    text = captured.decode("utf-8", errors="replace")
    print(
        f"[capture] saved {len(captured)} bytes, "
        f"{text.count('\"type\":\"run\"')} run lines"
    )
    if "waiting for download" in text:
        raise SystemExit(
            "[capture] ERROR: the board is in ROM download mode. Re-run with "
            "--reset-esptool, or hold BOOT, tap EN/RST, release BOOT and try again."
        )
    if '"type":"done"' not in text and '"type":"error"' not in text:
        raise SystemExit("[capture] ERROR: no done marker in the captured stream")
    if '"type":"done"' not in text:
        raise SystemExit("[capture] ERROR: firmware reported an error (see above)")


if __name__ == "__main__":
    main()
