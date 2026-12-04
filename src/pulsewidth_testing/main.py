"""Record Moku Go photodiode voltage and KDC101 mirror-stage motion.

Before running:
  1. Install packages: pip install moku pylablib
  2. Install MokuCLI and the current Thorlabs Kinesis/FTDI driver as needed.
     For USB, run `mokucli list` and copy the Moku's IPv6 address below,
     including square brackets and the zone suffix (for example `%0`).
  3. Connect the photodiode output to Moku Input 1.
  4. Connect KDC101 TRIG 1 (configured as an output) to Moku Input 2.
     Configure TRIG 1 for position-step pulses in Kinesis, or enable the
     optional configuration block below after confirming its enum values for
     your Kinesis/pylablib versions.

The Moku Data Logger writes a native .li file. The stage CSV contains USB
position polls with host timestamps; Input 2 in the Moku file contains the
hardware position pulses, sampled on exactly the same clock as Input 1.
"""

from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from moku.instruments import Datalogger
from pylablib.devices import Thorlabs


# ---------------------------- User settings ----------------------------
# USB connections use an IPv6 link-local address, not a 192.168.x.x address.
# Example shape: "[fe80::7269:79ff:feb9:0000%0]"; use your own address from
# `mokucli list`. If the client rejects the '%' zone separator, try '%2525'
# in its place, as required by some Windows/API versions.
MOKU_ADDRESS = "127.0.0.1:8090"
KDC101_SERIAL = "27000373"      # KDC101 serial number, as text

OUTPUT_DIR = Path("moku_stage_run")
RUN_SECONDS = 30                 # logger duration; allow enough time for move
SAMPLE_RATE = 10_000             # Sa/s; two-channel Moku Go limit is 500 kSa/s
POSITION_POLL_HZ = 20            # USB position polling rate (approximate)

# Typical Moku Go Datalogger ranges: "10Vpp" (±5 V) or "50Vpp" (±25 V).
# Choose the smallest range that safely contains your photodiode output.
PHOTODIODE_RANGE = "10Vpp"

# KinesisMotor(scale="stage") uses physical units when the actuator is
# recognized: meters and m/s for a linear stage, degrees and deg/s for a
# rotation stage. Replace these example values with points/speed safe for your
# actuator. With scale="step", use steps and steps/s instead.
STAGE_SCALE = "stage"
START_POSITION = 10.8e-3             # example start position, in STAGE_SCALE units
END_POSITION = 9.8e-3             # example end position (1 mm for a linear stage)
DELTA_POSITION = abs(END_POSITION - START_POSITION)
STAGE_MAX_VELOCITY = DELTA_POSITION/RUN_SECONDS     # example: 0.5 mm/s for a linear stage
STAGE_ACCELERATION = 0.1e-3       # example: 1 mm/s^2 for a linear stage
MOVE_TIMEOUT_S = 60
POSITION_TOLERANCE = 1e-6        # position units; used to detect a completed move

# Optional position-output configuration. Recommended: configure TRIG 1 in
# Thorlabs Kinesis GUI instead, then leave this False. In pylablib's KDC101
# interface, trigger IO mode values are based on Thorlabs Kinesis enums; verify
# them for your installed versions before enabling this block.
CONFIGURE_POSITION_TRIGGERS_IN_PYTHON = False
TRIGGER_START_FORWARD = 0.0      # same position units as STAGE_SCALE
TRIGGER_STEP_FORWARD = 0.1
TRIGGER_COUNT_FORWARD = 10
TRIGGER_START_BACKWARD = 1.0
TRIGGER_STEP_BACKWARD = -0.1
TRIGGER_COUNT_BACKWARD = 10
TRIGGER_PULSE_WIDTH_S = 0.001    # ensure pulse spans several logger samples


def utc_iso_from_ns(timestamp_ns: int) -> str:
    """Render an epoch nanosecond timestamp as an ISO-8601 UTC string."""
    return datetime.fromtimestamp(timestamp_ns / 1e9, tz=timezone.utc).isoformat()


def convert_moku_file_to_utc_csv(moku_path: Path, utc_anchor_ns: int, output_path: Path):
    """Convert the .li file and add a host-clock UTC estimate to each sample.

    The Data Logger's time column is elapsed seconds. utc_anchor_ns is the
    midpoint of the host timestamps around start_logging(), so the result is
    an estimate whose uncertainty is recorded in run_metadata.json.
    """
    subprocess.run(
        ["mokucli", "convert", str(moku_path), "--format", "csv"],
        check=True,
    )
    converted_path = moku_path.with_suffix(".csv")
    with converted_path.open("r", newline="", encoding="utf-8-sig") as source, \
            output_path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerow([
            "moku_elapsed_s", "utc_estimate_iso", "utc_estimate_ns",
            "photodiode_ch1_v", "kdc101_trigger_ch2_v",
        ])
        for row in csv.reader(source):
            if not row or row[0].lstrip().startswith("%"):
                continue
            try:
                values = [float(cell) for cell in row[:3]]
            except (ValueError, TypeError):
                # Ignore any textual header or blank metadata row.
                continue
            if len(values) < 3:
                continue
            elapsed_s, ch1_v, ch2_v = values
            utc_ns = utc_anchor_ns + round(elapsed_s * 1_000_000_000)
            writer.writerow([
                elapsed_s, utc_iso_from_ns(utc_ns), utc_ns, ch1_v, ch2_v,
            ])


def monitor_scan(stage, stop_event: threading.Event, rows: list, errors: list):
    """Move from START_POSITION to END_POSITION while saving position polls."""
    try:
        # The scan starts only after the logger is running. Speed/acceleration
        # were set in main() before positioning at START_POSITION.
        stage.move_to(END_POSITION)

        interval_s = 1.0 / POSITION_POLL_HZ
        deadline = time.monotonic() + MOVE_TIMEOUT_S
        moving_seen = False
        while not stop_event.is_set():
            # Bracket the USB query with monotonic times. The encoder position
            # was read somewhere inside this interval, not at an exact host time.
            mono_before = time.monotonic_ns()
            position = stage.get_position()
            moving = bool(stage.is_moving())
            mono_after = time.monotonic_ns()
            mono_mid = (mono_before + mono_after) // 2
            utc_ns = time.time_ns()

            rows.append({
                "host_utc_iso": utc_iso_from_ns(utc_ns),
                "host_utc_ns": utc_ns,
                "host_monotonic_ns_mid_query": mono_mid,
                "query_duration_ns": mono_after - mono_before,
                "position": position,
                "position_units": stage.get_scale_units(),
                "moving": moving,
            })

            moving_seen = moving_seen or moving
            reached_end = abs(position - END_POSITION) <= POSITION_TOLERANCE
            if (moving_seen and not moving) or reached_end:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Stage did not finish move to {END_POSITION} "
                    f"within {MOVE_TIMEOUT_S} seconds"
                )
            stop_event.wait(interval_s)
    except Exception as exc:  # report worker exceptions in the main thread
        errors.append(exc)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_csv = OUTPUT_DIR / "stage_position_polls.csv"
    manifest_path = OUTPUT_DIR / "run_metadata.json"

    stage = Thorlabs.KinesisMotor(KDC101_SERIAL, scale=STAGE_SCALE)
    rows = []
    errors = []
    stop_event = threading.Event()
    worker = None

    try:
        # Set the KDC101 velocity profile, then move to the scan start before
        # starting Moku acquisition. The logged move is START_POSITION -> END_POSITION.
        stage.setup_velocity(
            max_velocity=STAGE_MAX_VELOCITY,
            acceleration=STAGE_ACCELERATION,
        )
        stage.move_to(START_POSITION)
        stage.wait_move(timeout=MOVE_TIMEOUT_S)

        with Datalogger(MOKU_ADDRESS, force_connect=True) as moku:
            # Photodiode voltage and KDC101 TTL position pulses are recorded
            # together on the Moku's two-channel sample clock.
            moku.set_frontend(
                channel=1, impedance="1MOhm", coupling="DC",
                range=PHOTODIODE_RANGE,
            )
            moku.set_frontend(
                channel=2, impedance="1MOhm", coupling="DC", range="10Vpp",
            )
            moku.set_acquisition_mode(mode="Normal")

            if CONFIGURE_POSITION_TRIGGERS_IN_PYTHON:
                # KDC101 trigger output mode 13 is the position-step output in
                # the Kinesis API. Trigger polarity 1 means active high.
                # Check the enums and position ranges for your stage first.
                stage.setup_kcube_trigpos(
                    start_fw=TRIGGER_START_FORWARD,
                    step_fw=TRIGGER_STEP_FORWARD,
                    num_fw=TRIGGER_COUNT_FORWARD,
                    start_bk=TRIGGER_START_BACKWARD,
                    step_bk=TRIGGER_STEP_BACKWARD,
                    num_bk=TRIGGER_COUNT_BACKWARD,
                    width=TRIGGER_PULSE_WIDTH_S,
                    ncycles=1,
                )
                stage.setup_kcube_trigio(
                    trig1_mode=13, trig1_pol=1,
                )

            # Bracket the Moku start request with system clocks. These values
            # document the host-side timing estimate; the logger's actual
            # acquisition start can differ by command/network latency.
            utc_before_ns = time.time_ns()
            mono_before_ns = time.monotonic_ns()
            log_info = moku.start_logging(
                duration=RUN_SECONDS,
                sample_rate=SAMPLE_RATE,
                file_name_prefix="photodiode_stage",
                comments="Moku CH1=photodiode, CH2=KDC101 position trigger",
            )
            mono_after_ns = time.monotonic_ns()
            utc_after_ns = time.time_ns()
            utc_anchor_ns = (utc_before_ns + utc_after_ns) // 2
            start_call_bracket_ns = mono_after_ns - mono_before_ns

            worker = threading.Thread(
                target=monitor_scan,
                args=(stage, stop_event, rows, errors),
                name="kdc101-position-poller",
                daemon=True,
            )
            worker.start()

            while True:
                if errors:
                    moku.stop_logging()
                    raise RuntimeError("Stage worker failed") from errors[0]
                progress = moku.logging_progress()
                if progress.get("complete"):
                    break
                print(
                    f"Moku logging: {progress.get('samples_logged', '?')} samples; "
                    f"{progress.get('time_remaining', '?')} s remaining"
                )
                time.sleep(0.5)

            stop_event.set()
            worker.join(timeout=5)

            # Download the native Moku log. Convert afterward with:
            #   mokucli convert <file.li> --format csv
            moku_name = log_info["file_name"]
            moku_path = OUTPUT_DIR / moku_name
            moku.download("persist", moku_name, str(moku_path))

        if errors:
            raise RuntimeError("Stage worker failed") from errors[0]

        if rows:
            with stage_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        manifest = {
            "moku_file": str(moku_path),
            "moku_csv_with_utc_estimates": str(OUTPUT_DIR / "moku_samples_utc_estimated.csv"),
            "stage_poll_file": str(stage_csv),
            "moku_elapsed_time_column": "Convert .li to CSV; the Moku time column is elapsed seconds.",
            "utc_alignment": "Estimated from host start_logging call bracket; not a hardware UTC timestamp.",
            "logger_start_call_utc_before": utc_iso_from_ns(utc_before_ns),
            "logger_start_call_utc_after": utc_iso_from_ns(utc_after_ns),
            "logger_start_call_monotonic_before_ns": mono_before_ns,
            "logger_start_call_monotonic_after_ns": mono_after_ns,
            "moku_utc_anchor_estimate": utc_iso_from_ns(utc_anchor_ns),
            "logger_start_call_bracket_width_ms": start_call_bracket_ns / 1e6,
            "utc_note": "Per-sample UTC is an estimate using the midpoint of the start_logging call. The Moku's own time column remains the authoritative elapsed-time axis.",
            "moku_sample_rate_sa_per_s": SAMPLE_RATE,
            "stage_serial": KDC101_SERIAL,
            "stage_scale": STAGE_SCALE,
            "stage_units": stage.get_scale_units(),
            "scan_start_position": START_POSITION,
            "scan_end_position": END_POSITION,
            "stage_max_velocity": STAGE_MAX_VELOCITY,
            "stage_acceleration": STAGE_ACCELERATION,
            "move_timeout_s": MOVE_TIMEOUT_S,
            "position_poll_hz_requested": POSITION_POLL_HZ,
            "trigger_channel": "Moku Input 2",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # MokuCLI is installed with the Moku API tools. If it is unavailable,
        # keep the .li data and run this conversion manually afterward.
        try:
            convert_moku_file_to_utc_csv(
                moku_path,
                utc_anchor_ns,
                OUTPUT_DIR / "moku_samples_utc_estimated.csv",
            )
        except FileNotFoundError:
            print("mokucli was not found; .li file is saved for later conversion.")
        except subprocess.CalledProcessError as exc:
            print(f"mokucli conversion failed ({exc}); .li file is still saved.")

        print(f"Moku log: {moku_path}")
        print(f"Stage polls: {stage_csv}")
        print(f"Run metadata: {manifest_path}")
        print("Convert the Moku file to CSV with: mokucli convert <file.li> --format csv")

    finally:
        stop_event.set()
        if worker is not None and worker.is_alive():
            worker.join(timeout=5)
        stage.close()


if __name__ == "__main__":
    main()



