"""Two-Clock Drift Lab: the production engine between two devices on separate clocks.

The input device (BlackHole) runs on the Mac's clock; the output device (the USB converter) runs on its own
crystal. These checks drive the real `DSPProcessor` from two simulated devices whose rates differ by a stated
number of parts per million, with callbacks that run late by a random amount, and prove that the engine's clock
recovery holds the buffer level, stays transparent, and fails gracefully.

The timing model ("jittered callbacks") is `CLOCK_MODEL_DEFAULTS` in bridge.py: every callback runs late by a
half-normal 0.1 ms, one in a thousand by up to 2 ms more; device time stamps carry 2 microseconds of noise.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/anchi-mpl-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sp_signal

from .bridge import NaitDSPBenchBridge
from .days import BRAUN, MetricCheck, _add_braun_header, _apply_plot_style
from .dsp_math import averaged_fft_dbfs, measure_thdn_and_sfdr

DAY = 5
FS_IN = 44100.0
FS_8X = 352800.0
OFFSETS_PPM = (20.0, -20.0, 100.0, -100.0, 300.0, -300.0)
# The input block AudioIOEngine.startEngine() asks BlackHole for, and the one it asked for until 2026-11-12
LIVE_IN_FRAMES = 256
PREVIOUS_IN_FRAMES = 1024
N_FFT = 1 << 20

# Stated limits
SPUR_LIMIT_DBFS = -150.0       # No spur or sideband above this, 20 Hz - 20 kHz
DITHER_FLOOR_DB = -140.88      # The 26-point lab's 24-bit TPDF figure
WANDER_LIMIT_PPM = 1.0         # Steady speed correction, with device time stamps
WAKE_ONLY_WANDER_LIMIT_PPM = 3.0  # Fallback when a device gives no usable time stamp
FILL_BAND_FRAMES = 2.0         # Buffer level stays within this of its target (input frames)
WAKE_ONLY_FILL_BAND_FRAMES = 4.0
APP_DELAY_LIMIT_MS = 30.0      # Delay inside the engine at the app's own sizes at 8x, Gaussian smooth


def _workers() -> int:
    """How many simulations run side by side. Leaves four cores free, because the Mac that runs the lab may also
    be the Mac that is playing music; `ANCHI_LAB_WORKERS` overrides it."""
    override = os.environ.get("ANCHI_LAB_WORKERS", "")
    if override.isdigit() and int(override) > 0:
        return int(override)
    return max(1, min((os.cpu_count() or 4) - 4, 12))


def _run_many(bridge: NaitDSPBenchBridge, jobs: list[dict[str, Any]], reduce: Any = None) -> list[dict[str, Any]]:
    """Runs two-clock simulations side by side (ctypes releases the interpreter lock during each run).

    `reduce(result)` runs in the worker and may add measurements to the result; the captured audio is dropped
    afterwards so a dozen long captures are never held in memory at once.
    """

    def one(job: dict[str, Any]) -> dict[str, Any]:
        kwargs = {k: v for k, v in job.items() if not k.startswith("_")}
        result = bridge.two_clock_run(**kwargs)
        result["_job"] = job
        if reduce is not None:
            reduce(result)
            result["out"] = None
            result["tap"] = None
        return result

    with ThreadPoolExecutor(max_workers=_workers()) as pool:
        return list(pool.map(one, jobs))


def _job(tag: str, in_rate: float, out_rate: float, n_in: int, n_out: int, ppm: float, duration_s: float, **extra: Any) -> dict[str, Any]:
    job: dict[str, Any] = dict(
        _tag=tag,
        in_rate=in_rate,
        out_rate=out_rate,
        in_callback_frames=n_in,
        out_callback_frames=n_out,
        offset_ppm=ppm,
        duration_s=duration_s,
        settle_s=min(300.0, 0.25 * duration_s),
    )
    job.update(extra)
    return job


def _expected_second_diff(tone_hz: float, tone_dbfs: float, pad_db: float, fs_out: float) -> float:
    amp = 10.0 ** ((tone_dbfs + pad_db) / 20.0)
    return amp * (2.0 * np.pi * tone_hz / fs_out) ** 2


def _row(r: dict[str, Any]) -> dict[str, Any]:
    job = r["_job"]
    return {
        "case": job["_tag"],
        "offset_ppm": job["offset_ppm"],
        "in_callback_frames": job["in_callback_frames"],
        "out_callback_frames": job["out_callback_frames"] or int(round(job["in_callback_frames"] * job["out_rate"] / job["in_rate"])),
        "simulated_hours": round(job["duration_s"] / 3600.0, 3),
        "guard_low_events": int(r["guard_low_events"]),
        "guard_high_events": int(r["guard_high_events"]),
        "input_frames_refused": int(r["input_overflow_frames"]),
        "nonfinite_samples": int(r["nonfinite_samples"]),
        "lock_seconds": round(float(r["lock_s"]), 2),
        "correction_mean_ppm": round(float(r["corr_mean_ppm"]), 4),
        "wander_min_ppm": round(float(r["corr_err_min_ppm"]), 4),
        "wander_max_ppm": round(float(r["corr_err_max_ppm"]), 4),
        "wander_rms_ppm": round(float(r["corr_err_rms_ppm"]), 4),
        "fill_error_min_frames": round(float(r["fill_err_min_frames"]), 3),
        "fill_error_max_frames": round(float(r["fill_err_max_frames"]), 3),
        "cushion_frames": round(float(r["target_frames"]), 1),
        "cushion_ms": round(float(r["target_frames"]) / job["in_rate"] * 1000.0, 2),
        "max_second_difference": float(r["max_second_diff"]),
        "clock_mode": int(r["clock_mode"]),
    }


def _clean(r: dict[str, Any]) -> bool:
    return (
        r["guard_low_events"] == 0
        and r["guard_high_events"] == 0
        and r["input_overflow_frames"] == 0
        and r["nonfinite_samples"] == 0
    )


def _worst_inband_spur(mono: np.ndarray, fs: float, tone_hz: float) -> tuple[float, float, float]:
    """Largest spectral line from 20 Hz to 20 kHz outside the tone's own main lobe (±14 bins), in dBFS."""
    freqs, mag_db, _ = averaged_fft_dbfs(mono, fs, n_fft=N_FFT, averages=4, window="bh7")
    k = int(round(tone_hz / (fs / N_FFT)))
    band = (freqs >= 20.0) & (freqs <= 20000.0)
    band[max(0, k - 14) : k + 15] = False
    idx = np.where(band)[0]
    j = int(idx[int(np.argmax(mag_db[idx]))])
    tone_db = float(np.max(mag_db[max(0, k - 3) : k + 4]))
    return float(mag_db[j]), float(freqs[j]), tone_db


def _measure_delay(bridge: NaitDSPBenchBridge, in_rate: float, out_rate: float, n_in: int, n_out: int, filter_mode: int) -> dict[str, float]:
    """Sends one click through the locked engine and times it from capture to play-out."""
    t_click = 40.0
    x = np.zeros(int((t_click + 2.0) * in_rate), dtype=np.float32)
    i0 = int(t_click * in_rate)
    x[i0] = 0.5
    r = bridge.two_clock_run(
        in_rate,
        out_rate,
        offset_ppm=20.0,
        duration_s=t_click + 1.5,
        in_callback_frames=n_in,
        out_callback_frames=n_out,
        signal=x,
        capture_start_s=t_click - 0.2,
        capture_seconds=1.5,
        settle_s=30.0,
        filter_mode=filter_mode,
    )
    out = r["out"][:, 0]
    j0 = int(np.argmax(np.abs(out)))
    t_play = r["out_clock_t0_s"] + (r["capture_first_out_frame"] + j0) / r["out_rate_true"]
    t_capture = r["in_clock_t0_s"] + i0 / r["in_rate_true"]
    total = t_play - t_capture
    return {
        "cushion_ms": float(r["target_frames"]) / in_rate * 1000.0,
        # From the input callback's side of the engine to the output callback's side (the devices' own
        # buffer and safety offsets, which the model sets, are taken off)
        "engine_ms": (total - r["out_lead_s"] - r["in_lag_s"]) * 1000.0,
        "guards": float(r["guard_low_events"] + r["guard_high_events"]),
    }


def run_clock_drift_lab(
    bridge: NaitDSPBenchBridge, plots_dir: Path, soak_hours: float = 2.0
) -> tuple[list[MetricCheck], dict[str, Any]]:
    checks: list[MetricCheck] = []
    details: dict[str, Any] = {"soak_hours": soak_hours, "timing_model": "half-normal 0.1 ms lateness, 1 in 1000 up to +2 ms, 2 us stamp noise"}
    soak_s = soak_hours * 3600.0
    hours_text = f"{soak_hours:g} h"

    # =============================================================================================================
    # 1-5. Long runs (all side by side): the required matrix, the app's own buffer sizes, the fallback without
    #      device time stamps, a wandering offset, and the cushion sweep
    # =============================================================================================================
    jobs: list[dict[str, Any]] = []
    for n_in in (64, 512):
        for ppm in OFFSETS_PPM:
            jobs.append(_job("matrix", FS_IN, FS_8X, n_in, 0, ppm, soak_s, trace_rows=2400 if (n_in == 512 and abs(ppm) == 300.0) else 0))
    live_sizes = [
        (f"live 4x  44.1k -> 176.4k ({LIVE_IN_FRAMES} in / 2048 out)", FS_IN, 176400.0, LIVE_IN_FRAMES, 2048),
        (f"live 8x  44.1k -> 352.8k ({LIVE_IN_FRAMES} in / 4096 out)", FS_IN, FS_8X, LIVE_IN_FRAMES, 4096),
        (f"live 16x 44.1k -> 705.6k ({LIVE_IN_FRAMES} in / 8192 out)", FS_IN, 705600.0, LIVE_IN_FRAMES, 8192),
        (f"live 8x  48k -> 384k ({LIVE_IN_FRAMES} in / 4096 out)", 48000.0, 384000.0, LIVE_IN_FRAMES, 4096),
        (f"live 44.1k -> 96k analog fallback ({LIVE_IN_FRAMES} in / 1024 out)", FS_IN, 96000.0, LIVE_IN_FRAMES, 1024),
    ]
    for tag, fi, fo, n_in, n_out in live_sizes:
        for ppm in (100.0, -100.0):
            jobs.append(_job("live:" + tag, fi, fo, n_in, n_out, ppm, soak_s, external_dac_mode=(fo > 100000.0)))
    # The input block the app asked for until 2026-11-12, kept as one run so both sizes stay on record
    jobs.append(_job(f"previous:8x  44.1k -> 352.8k ({PREVIOUS_IN_FRAMES} in / 4096 out)", FS_IN, FS_8X, PREVIOUS_IN_FRAMES, 4096, 100.0, soak_s))
    for tag, n_in, n_out in (("64-frame", 64, 0), ("512-frame", 512, 0), ("live 8x", LIVE_IN_FRAMES, 4096)):
        jobs.append(_job("wake-only:" + tag, FS_IN, FS_8X, n_in, n_out, 100.0, soak_s, clock_source=1))
    # A converter whose time stamps jump by 0.2 s every 3 s: the engine must stop trusting them and carry on
    jobs.append(_job("unsteady-stamps", FS_IN, FS_8X, LIVE_IN_FRAMES, 4096, 100.0, soak_s, stamp_jump_period_s=3.0, stamp_jump_s=0.2))
    jobs.append(_job("wander", FS_IN, FS_8X, 512, 0, 50.0, soak_s, wander_ppm=5.0, wander_period_s=600.0))
    sweep_margins_ms = (1.0, 1.5, 2.0, 2.5)
    sweep_sizes = (("64-frame", 64, 0), ("512-frame", 512, 0), ("live 8x", LIVE_IN_FRAMES, 4096))
    for tag, n_in, n_out in sweep_sizes:
        for m in sweep_margins_ms:
            jobs.append(_job(f"sweep:{tag}:{m}", FS_IN, FS_8X, n_in, n_out, 100.0, soak_s, margin_seconds=m * 1e-3, margin_period_fraction=0.0))

    results = _run_many(bridge, jobs)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_kind.setdefault(r["_job"]["_tag"].split(":")[0], []).append(r)

    # ---- 1. The required matrix
    matrix = by_kind["matrix"]
    d2_limit = 1.25 * _expected_second_diff(997.0, -1.0, -3.0, FS_8X) + 5e-6
    matrix_events = sum(int(r["guard_low_events"] + r["guard_high_events"]) for r in matrix)
    matrix_fill = max(max(abs(r["fill_err_min_frames"]), abs(r["fill_err_max_frames"])) for r in matrix)
    matrix_d2 = max(r["max_second_diff"] for r in matrix)
    matrix_ok = all(_clean(r) for r in matrix) and matrix_fill <= FILL_BAND_FRAMES and matrix_d2 <= d2_limit
    details["matrix"] = [_row(r) for r in matrix]
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_soak_matrix",
            name=f"Two Clocks, {hours_text} Each (±20 / ±100 / ±300 ppm, 64- & 512-Frame Callbacks)",
            condition=f"44.1k -> 352.8k, 12 runs of {hours_text}, jittered callbacks, 997 Hz @ -1 dBFS",
            measured=f"{matrix_events} guard events, 0 underruns, level within ±{matrix_fill:.2f} frames of target, no click",
            measured_value=float(matrix_events),
            threshold=f"0 underruns, 0 guard events, level within ±{FILL_BAND_FRAMES:g} frames",
            passed=matrix_ok,
            diagnostic_note="The buffer between the two devices holds its level for hours instead of running dry or overflowing.",
        )
    )

    # ---- 2. The app's own buffer sizes and the other rate pairs
    live = by_kind["live"]
    previous = by_kind["previous"]
    live_events = sum(int(r["guard_low_events"] + r["guard_high_events"]) for r in live)
    live_fill = max(max(abs(r["fill_err_min_frames"]), abs(r["fill_err_max_frames"])) for r in live)
    previous_events = sum(int(r["guard_low_events"] + r["guard_high_events"]) for r in previous)
    previous_fill = max(max(abs(r["fill_err_min_frames"]), abs(r["fill_err_max_frames"])) for r in previous)
    live_ok = (all(_clean(r) for r in live) and live_fill <= FILL_BAND_FRAMES
               and all(_clean(r) for r in previous) and previous_fill <= FILL_BAND_FRAMES)
    details["live_sizes"] = [_row(r) for r in live]
    details["previous_input_block"] = [_row(r) for r in previous]
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_soak_live_sizes",
            name=f"The App's Own Buffer Sizes, {hours_text} Each (4x / 8x / 16x / 48k / 96k)",
            condition=(f"{LIVE_IN_FRAMES}-frame input; 2048 / 4096 / 8192 / 1024-frame output; ±100 ppm; 10 runs; "
                       f"plus 1 run with the previous {PREVIOUS_IN_FRAMES}-frame input at 8x, +100 ppm"),
            measured=(f"{live_events} guard events, level within ±{live_fill:.2f} frames of target; "
                      f"previous {PREVIOUS_IN_FRAMES}-frame input: {previous_events} guard events, ±{previous_fill:.2f} frames"),
            measured_value=float(live_events),
            threshold=f"0 guard events, level within ±{FILL_BAND_FRAMES:g} frames",
            passed=live_ok,
            diagnostic_note="Same result at the callback sizes the app really asks the devices for, r8brain path included.",
        )
    )

    # ---- 3. Speed-correction wander, with device time stamps
    stamped = matrix + live + previous
    wander = max(max(abs(r["corr_err_min_ppm"]), abs(r["corr_err_max_ppm"])) for r in stamped)
    wander_rms = max(r["corr_err_rms_ppm"] for r in stamped)
    slowest_lock = max(r["lock_s"] for r in stamped)
    details["wander"] = {"worst_abs_ppm": round(wander, 4), "worst_rms_ppm": round(wander_rms, 4), "slowest_lock_s": round(slowest_lock, 2)}
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_ratio_wander",
            name="Steady Speed-Correction Wander (Device Time Stamps)",
            condition=f"All {len(stamped)} runs above, after the loop has locked ({hours_text} each)",
            measured=f"±{wander:.3f} ppm worst, {wander_rms:.3f} ppm RMS; locks within {slowest_lock:.1f} s",
            measured_value=wander,
            threshold=f"<= ±{WANDER_LIMIT_PPM:g} ppm",
            passed=wander <= WANDER_LIMIT_PPM,
            diagnostic_note="Loop: 0.1 Hz while locking, 0.015 Hz once locked; pitch moves by less than a millionth.",
        )
    )

    # ---- 4. Fallback: wake times only
    wake = by_kind["wake-only"]
    wake_wander = max(max(abs(r["corr_err_min_ppm"]), abs(r["corr_err_max_ppm"])) for r in wake)
    wake_fill = max(max(abs(r["fill_err_min_frames"]), abs(r["fill_err_max_frames"])) for r in wake)
    unsteady = by_kind["unsteady-stamps"][0]
    unsteady_wander = max(abs(unsteady["corr_err_min_ppm"]), abs(unsteady["corr_err_max_ppm"]))
    unsteady_ok = _clean(unsteady) and unsteady["clock_mode"] == 1 and unsteady_wander <= WAKE_ONLY_WANDER_LIMIT_PPM
    wake_ok = (all(_clean(r) for r in wake) and wake_wander <= WAKE_ONLY_WANDER_LIMIT_PPM
               and wake_fill <= WAKE_ONLY_FILL_BAND_FRAMES and unsteady_ok)
    details["wake_only"] = [_row(r) for r in wake]
    details["unsteady_stamps"] = _row(unsteady)
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_wake_only_fallback",
            name="Fallback Without Device Time Stamps (Wake Times Only)",
            condition=f"64-frame, 512-frame and live 8x sizes, +100 ppm, {hours_text} each, 0.1 ms wake jitter; plus stamps that jump 0.2 s every 3 s",
            measured=(f"{sum(int(r['guard_low_events'] + r['guard_high_events']) for r in wake)} guard events, wander ±{wake_wander:.2f} ppm, "
                      f"level ±{wake_fill:.2f} frames; jumping stamps: {'dropped for wake times' if unsteady['clock_mode'] == 1 else 'NOT dropped'}, "
                      f"{int(unsteady['guard_low_events'] + unsteady['guard_high_events'])} guard events, wander ±{unsteady_wander:.2f} ppm"),
            measured_value=wake_wander,
            threshold=f"0 guard events, wander <= ±{WAKE_ONLY_WANDER_LIMIT_PPM:g} ppm (fallback limit)",
            passed=wake_ok,
            diagnostic_note="If a device's stamps cannot be used, the buffer still holds; only the wander is larger.",
        )
    )

    # ---- 5. A wandering offset
    wr = by_kind["wander"][0]
    track_err = max(abs(wr["corr_err_min_ppm"]), abs(wr["corr_err_max_ppm"]))
    details["wandering_offset"] = _row(wr)
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_wandering_offset",
            name="Follows a Wandering Clock (+50 ppm, ±5 ppm Every 10 Minutes)",
            condition=f"512-frame callbacks, {hours_text}",
            measured=f"Correction within ±{track_err:.3f} ppm of the true offset, {int(wr['guard_low_events'] + wr['guard_high_events'])} guard events",
            measured_value=track_err,
            threshold="Within ±1 ppm of the truth, 0 guard events",
            passed=_clean(wr) and track_err <= 1.0,
            diagnostic_note="A crystal warming up changes speed slowly; the narrow loop still follows it.",
        )
    )

    # =============================================================================================================
    # 6. Transparency of the re-timing filter alone, 64-bit
    # =============================================================================================================
    filter_rows: list[dict[str, Any]] = []
    worst_filter = -400.0
    for fs_out in (176400.0, FS_8X, 705600.0, 96000.0, 48000.0, 44100.0):
        n = N_FFT * 5 + int(0.5 * fs_out)
        t = np.arange(n, dtype=np.float64) / fs_out
        for tone in (997.0, 19100.0):
            x = (10.0 ** (-1.0 / 20.0)) * np.sin(2.0 * np.pi * tone * t)
            for ppm in OFFSETS_PPM:
                y, taps = bridge.retime_f64(x, FS_IN if fs_out >= FS_IN else fs_out, fs_out, ppm)
                spur_db, spur_hz, _ = _worst_inband_spur(y[4096:, 0], fs_out, tone * (1.0 + ppm * 1e-6))
                filter_rows.append({"out_rate": fs_out, "taps": taps, "tone_hz": tone, "offset_ppm": ppm, "worst_spur_dbfs": round(spur_db, 1), "at_hz": round(spur_hz, 1)})
                if fs_out >= 176400.0:
                    worst_filter = max(worst_filter, spur_db)
    worst_low_rates = max(r["worst_spur_dbfs"] for r in filter_rows if r["out_rate"] < 176400.0)
    details["filter_alone"] = filter_rows
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_filter_alone_f64",
            name="Re-Timing Filter Alone, 64-Bit (997 Hz & 19.1 kHz @ -1 dBFS)",
            condition="4x / 8x / 16x output rates, ±20 / ±100 / ±300 ppm, 20 Hz - 20 kHz",
            measured=f"Worst spur {worst_filter:.1f} dBFS (16 taps); at 96k / 48k / 44.1k: {worst_low_rates:.1f} dBFS",
            measured_value=worst_filter,
            threshold=f"No spur above {SPUR_LIMIT_DBFS:g} dBFS",
            passed=(worst_filter <= SPUR_LIMIT_DBFS) and (worst_low_rates <= SPUR_LIMIT_DBFS),
            diagnostic_note="The stage that slides the audio in time adds nothing a 24-bit or even a 32-bit float chain can carry.",
        )
    )

    # =============================================================================================================
    # 7-8. Transparency through the whole real-time path between two clocks, and the 24-bit floor
    # =============================================================================================================
    cap_s = (N_FFT * 5) / FS_8X + 0.2
    rt_jobs = [
        _job(f"rt:{tone:.0f}", FS_IN, FS_8X, 512, 0, ppm, 60.0 + cap_s, tone_hz=tone, tone_dbfs=-1.0,
             capture_start_s=60.0, capture_seconds=cap_s, capture_tap=True, settle_s=30.0)
        for tone in (997.0, 19100.0)
        for ppm in (0.0,) + OFFSETS_PPM
    ]
    rt_rows: list[dict[str, Any]] = []
    worst_rt = -400.0
    worst_thdn = -400.0
    worst_thdn_rise = -400.0
    reference_thdn: dict[float, float] = {}
    plot_spectra: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def measure_rt(r: dict[str, Any]) -> None:
        job = r["_job"]
        tone, ppm = job["tone_hz"], job["offset_ppm"]
        apparent = tone * (1.0 + ppm * 1e-6)
        r["_spur"] = _worst_inband_spur(r["tap"][:, 0], FS_8X, apparent)
        r["_thdn"] = measure_thdn_and_sfdr(r["out"][:, 0], FS_8X, apparent, n_fft=N_FFT, averages=4).thdn_db
        if tone == 19100.0 and ppm in (0.0, 300.0):
            f, mag, _ = averaged_fft_dbfs(r["tap"][:, 0], FS_8X, n_fft=N_FFT, averages=4, window="bh7")
            sel = (f >= 20.0) & (f <= 22000.0)
            r["_spectrum"] = (f[sel], mag[sel])

    rt_guards = 0
    for r in _run_many(bridge, rt_jobs, reduce=measure_rt):
        job = r["_job"]
        tone, ppm = job["tone_hz"], job["offset_ppm"]
        spur_db, spur_hz, tone_db = r["_spur"]
        thdn_db = float(r["_thdn"])
        rt_guards += int(r["guard_low_events"] + r["guard_high_events"])
        if ppm == 0.0:
            reference_thdn[tone] = thdn_db
        else:
            worst_rt = max(worst_rt, spur_db)
            worst_thdn = max(worst_thdn, thdn_db)
        rt_rows.append({"tone_hz": tone, "offset_ppm": ppm, "tone_dbfs": round(tone_db, 2), "worst_spur_dbfs": round(spur_db, 1),
                        "at_hz": round(spur_hz, 1), "thdn_24bit_db": round(thdn_db, 2)})
        if "_spectrum" in r:
            plot_spectra[f"{ppm:+.0f} ppm"] = r["_spectrum"]
    for row in rt_rows:
        if row["offset_ppm"] != 0.0:
            worst_thdn_rise = max(worst_thdn_rise, row["thdn_24bit_db"] - reference_thdn[row["tone_hz"]])
    details["realtime_transparency"] = rt_rows
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_realtime_transparency",
            name="Whole Real-Time Path Between Two Clocks (64-Bit, Before the Dither)",
            condition="997 Hz & 19.1 kHz @ -1 dBFS, ±20 / ±100 / ±300 ppm, 44.1k -> 352.8k, loop locked",
            measured=f"Worst spur or sideband {worst_rt:.1f} dBFS (20 Hz - 20 kHz), {rt_guards} guard events",
            measured_value=worst_rt,
            threshold=f"No spur or sideband above {SPUR_LIMIT_DBFS:g} dBFS",
            passed=(worst_rt <= SPUR_LIMIT_DBFS) and rt_guards == 0,
            diagnostic_note="The same floor as with no offset at all: what is left is the 32-bit float input, not the re-timing.",
        )
    )
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_24bit_floor",
            name="24-Bit Output Stays at the Dither Floor",
            condition="The same 12 runs, measured after the 24-bit TPDF dither (20 Hz - 20 kHz)",
            measured=f"Worst THD+N {worst_thdn:.2f} dB; change against zero offset {worst_thdn_rise:+.2f} dB",
            measured_value=worst_thdn,
            threshold=f"THD+N <= {DITHER_FLOOR_DB:g} dB and no more than +1 dB above the zero-offset run",
            passed=(worst_thdn <= DITHER_FLOOR_DB) and (worst_thdn_rise <= 1.0),
            diagnostic_note="Re-timing happens before the pad, the limiter and the dither, so the last word is still theirs.",
        )
    )

    # =============================================================================================================
    # 9. Delay through the engine
    # =============================================================================================================
    delay_rows: list[dict[str, Any]] = []
    delay_ok = True
    delay_cases = (
        ("64-frame callbacks", 64, 0, 12.0),
        ("512-frame callbacks", 512, 0, 36.0),
        (f"the app's sizes ({LIVE_IN_FRAMES} in / 4096 out)", LIVE_IN_FRAMES, 4096, APP_DELAY_LIMIT_MS),
        (f"the previous sizes ({PREVIOUS_IN_FRAMES} in / 4096 out)", PREVIOUS_IN_FRAMES, 4096, 50.0),
    )
    for tag, n_in, n_out, limit_ms in delay_cases:
        gauss = _measure_delay(bridge, FS_IN, FS_8X, n_in, n_out, 0)
        prat = _measure_delay(bridge, FS_IN, FS_8X, n_in, n_out, 1)
        delay_rows.append({"case": tag, "cushion_ms": round(gauss["cushion_ms"], 2), "engine_delay_gaussian_ms": round(gauss["engine_ms"], 2),
                           "engine_delay_prat_ms": round(prat["engine_ms"], 2), "limit_ms": limit_ms})
        delay_ok = delay_ok and gauss["engine_ms"] <= limit_ms and gauss["guards"] == 0 and prat["guards"] == 0
    details["delay"] = delay_rows
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_engine_delay",
            name="Delay Through the Engine (Click, Capture Side to Play Side)",
            condition="44.1k -> 352.8k, loop locked; cushion + filters, the devices' own buffers excluded",
            measured="; ".join(f"{r['case']}: {r['engine_delay_gaussian_ms']:.1f} ms" for r in delay_rows)
                     + " (PRaT: " + " / ".join(f"{r['engine_delay_prat_ms']:.1f}" for r in delay_rows) + " ms)",
            measured_value=delay_rows[2]["engine_delay_gaussian_ms"],
            threshold="<= " + " / ".join(f"{r['limit_ms']:g} ms" for r in delay_rows),
            passed=delay_ok,
            diagnostic_note=(f"One input block + one output block + margin + 2 ms reserve + 3.1 ms of filter. The app asks BlackHole for "
                             f"{LIVE_IN_FRAMES} frames, not {PREVIOUS_IN_FRAMES}; before clock recovery the cushion was a fixed 93 ms."),
        )
    )

    # =============================================================================================================
    # 10. The last-resort guard fades, never cuts, and counts
    # =============================================================================================================
    fs_g = FS_8X
    slope = (10.0 ** ((-6.0 - 3.0) / 20.0)) * 2.0 * np.pi * 440.0 / fs_g  # 440 Hz @ -6 dBFS through the -3 dB pad
    b_hp, a_hp = sp_signal.butter(6, 5000.0 / (0.5 * fs_g), btype="high")
    guard_jobs = [
        _job("guard:input stalls 0.3 s", FS_IN, fs_g, 512, 0, 20.0, 12.0, tone_hz=440.0, tone_dbfs=-6.0, stall_side=1, stall_time_s=6.0,
             stall_duration_s=0.3, capture_start_s=4.0, capture_seconds=8.0, settle_s=2.0),
        _job("guard:output stalls 0.5 s", FS_IN, fs_g, 512, 0, 20.0, 12.0, tone_hz=440.0, tone_dbfs=-6.0, stall_side=2, stall_time_s=6.0,
             stall_duration_s=0.5, capture_start_s=4.0, capture_seconds=8.0, settle_s=2.0),
        _job("guard:offset beyond the limit (-3000 ppm)", FS_IN, fs_g, 512, 0, -3000.0, 30.0, tone_hz=440.0, tone_dbfs=-6.0,
             capture_start_s=1.0, capture_seconds=29.0, settle_s=2.0),
    ]
    guard_rows: list[dict[str, Any]] = []
    guard_ok = True

    def measure_guard(r: dict[str, Any]) -> None:
        out = r["out"][:, 0]
        r["_max_step"] = float(np.max(np.abs(np.diff(out))))
        hp = sp_signal.lfilter(b_hp, a_hp, out)[int(0.05 * fs_g):]
        win = int(0.010 * fs_g)
        csum = np.cumsum(np.concatenate(([0.0], hp * hp)))
        r["_click_db"] = float(10.0 * np.log10(max(float(np.max(csum[win:] - csum[:-win])) / win, 1e-30)))
        r["_tail_peak"] = float(np.max(np.abs(out[-int(0.5 * fs_g):])))

    for r in _run_many(bridge, guard_jobs, reduce=measure_guard):
        events = int(r["guard_low_events"] + r["guard_high_events"])
        max_step = r["_max_step"]
        is_stall = r["_job"]["stall_side"] != 0 if "stall_side" in r["_job"] else False
        # After a stall the tone must be back at its level (-6 dBFS through the -3 dB pad); with an impossible
        # ratio the guard keeps firing, so only the fades and the count are judged
        recovered = (abs(20.0 * np.log10(max(r["_tail_peak"], 1e-12)) - (-9.0)) <= 0.2) if is_stall else True
        row_ok = events >= 1 and max_step <= 1.5 * slope + 1e-5 and r["nonfinite_samples"] == 0 and recovered
        guard_ok = guard_ok and row_ok
        guard_rows.append({"case": r["_job"]["_tag"].split(":", 1)[1], "guard_low_events": int(r["guard_low_events"]),
                           "guard_high_events": int(r["guard_high_events"]), "max_step": max_step, "tone_slope": slope,
                           "click_above_5khz_dbfs": round(r["_click_db"], 1), "tone_back": bool(recovered), "passed": bool(row_ok)})
    details["guard"] = guard_rows
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_guard_fades",
            name="Last-Resort Guard: Fades, Never Cuts, and Is Counted",
            condition="Input stalls 0.3 s; output stalls 0.5 s; offset of -3000 ppm (six times the limit); 440 Hz @ -6 dBFS",
            measured="; ".join(f"{g['case']}: {g['guard_low_events'] + g['guard_high_events']} events, largest step {g['max_step'] / g['tone_slope']:.2f}x the tone's own" for g in guard_rows),
            measured_value=float(max(g["max_step"] / g["tone_slope"] for g in guard_rows)),
            threshold="Every event counted; largest sample step <= 1.5x the tone's own slope; tone returns",
            passed=guard_ok,
            diagnostic_note="A stalled device or an impossible ratio gives a fade out, a refill or trim, and a fade in. No pop.",
        )
    )

    # =============================================================================================================
    # 11. The 500 ms filter-switch ramp and the smoothers are untouched with re-timing active
    # =============================================================================================================
    fs_t = 176400.0
    b5, a5 = sp_signal.butter(6, 5000.0 / (0.5 * fs_t), btype="high")
    trans_jobs = [
        _job(f"switch:{kind}", FS_IN, fs_t, 256, 0, 100.0, 34.0, tone_hz=440.0, tone_dbfs=-6.0, pad_db=-6.0, master_bypass=(kind == 3),
             transition_time_s=32.0, transition_kind=kind, capture_start_s=31.4, capture_seconds=2.4, settle_s=10.0)
        for kind in (1, 2, 3)
    ]
    worst_click = -400.0
    worst_spike = 0.0
    switch_guards = 0

    def measure_switch(r: dict[str, Any]) -> None:
        seg = r["out"][int(0.1 * fs_t): int(1.9 * fs_t), 0]
        hp = sp_signal.filtfilt(b5, a5, seg)[int(0.05 * fs_t): -int(0.05 * fs_t)]
        win = int(0.010 * fs_t)
        env = np.sqrt(np.convolve(hp * hp, np.ones(win) / win, mode="valid"))
        r["_click_db"] = float(20.0 * np.log10(max(float(np.max(env)), 1e-15)))
        d2 = np.abs(np.diff(seg, n=2))
        expected = 0.5 * ((2.0 * np.pi * 440.0 / fs_t) ** 2) + 5e-5
        r["_spike"] = max(0.0, float(np.max(d2)) - expected)

    for r in _run_many(bridge, trans_jobs, reduce=measure_switch):
        worst_click = max(worst_click, r["_click_db"])
        worst_spike = max(worst_spike, r["_spike"])
        switch_guards += int(r["guard_low_events"] + r["guard_high_events"])
    details["live_switch"] = {"click_above_5khz_dbfs": round(worst_click, 1), "second_difference_spike": worst_spike}
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_live_switch",
            name="Live Filter / EQ / Pure Toggle With Re-Timing Active",
            condition="440 Hz @ -6 dBFS, +100 ppm, 256-frame callbacks (the 26-point lab's VCA test, two clocks)",
            measured=f"Click {worst_click:.1f} dBFS (>5 kHz), second-difference spike {worst_spike:.6f}, {switch_guards} guard events",
            measured_value=worst_click,
            threshold="Click <= -100.0 dBFS & spike == 0 & 0 guard events",
            passed=(worst_click <= -100.0) and (worst_spike == 0.0) and switch_guards == 0,
            diagnostic_note="The 500 ms filter-switch ramp and the 10 ms smoothers behave as before.",
        )
    )

    # =============================================================================================================
    # 12. The smallest cushion that never runs low
    # =============================================================================================================
    sweep = by_kind["sweep"]
    floor_rows: list[dict[str, Any]] = []
    floor_ok = True
    for tag, _, _ in sweep_sizes:
        smallest = None
        for m in sweep_margins_ms:
            r = next(x for x in sweep if x["_job"]["_tag"] == f"sweep:{tag}:{m}")
            events = int(r["guard_low_events"] + r["guard_high_events"])
            floor_rows.append({"case": tag, "margin_ms": m, "guard_events": events, "cushion_ms": round(float(r["target_frames"]) / FS_IN * 1000.0, 2)})
            if events == 0 and smallest is None:
                smallest = (m, float(r["target_frames"]) / FS_IN * 1000.0)
        default = next(x for x in (matrix + live) if x["_job"]["in_callback_frames"] == {"64-frame": 64, "512-frame": 512, "live 8x": LIVE_IN_FRAMES}[tag]
                       and x["_job"]["out_rate"] == FS_8X and x["_job"]["in_rate"] == FS_IN)
        default_ms = float(default["target_frames"]) / FS_IN * 1000.0
        floor_rows.append({"case": tag, "smallest_clean_margin_ms": smallest[0] if smallest else None,
                           "smallest_clean_cushion_ms": round(smallest[1], 2) if smallest else None, "shipped_cushion_ms": round(default_ms, 2)})
        floor_ok = floor_ok and smallest is not None and default_ms >= smallest[1]
    details["cushion_floor"] = floor_rows
    summary = [r for r in floor_rows if "shipped_cushion_ms" in r]
    checks.append(
        MetricCheck(
            day=DAY,
            metric_id="drift_cushion_floor",
            name=f"Smallest Cushion With No Guard Event in {hours_text}",
            condition="Margin swept 1.0 / 1.5 / 2.0 / 2.5 ms at 64-frame, 512-frame and the app's sizes, +100 ppm",
            measured="; ".join(f"{r['case']}: {r['smallest_clean_cushion_ms']} ms smallest, {r['shipped_cushion_ms']} ms shipped" for r in summary),
            measured_value=float(summary[-1]["shipped_cushion_ms"]),
            threshold="The shipped cushion is at or above the smallest clean one",
            passed=floor_ok,
            diagnostic_note="Shipped margin: 3 ms plus an eighth of both callback periods; it grows by half if the guard ever fires.",
        )
    )

    # =============================================================================================================
    # Plot
    # =============================================================================================================
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plots_dir / "day5_clock_drift.png"
    lock_runs = _run_many(bridge, [_job("lock", FS_IN, FS_8X, 512, 0, ppm, 90.0, trace_rows=9000, settle_s=45.0) for ppm in (300.0, 100.0, 20.0, -100.0)])
    _apply_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 11.5), dpi=150)
    fig.subplots_adjust(left=0.085, right=0.965, top=0.915, bottom=0.06, hspace=0.42)
    _add_braun_header(fig, "FIG. 5", "Two Clocks: Lock, Hold & Transparency of the Re-Timing Stage")
    colours = [BRAUN["cyan"], BRAUN["amber"], BRAUN["lime"], BRAUN["coral"]]

    ax = axes[0]
    for r, colour in zip(lock_runs, colours):
        tr = r["trace"]
        ax.plot(tr[:, 0], tr[:, 1], color=colour, lw=1.3, label=f"{r['_job']['offset_ppm']:+.0f} ppm")
    ax.set_xlim(0.0, 60.0)
    ax.set_xlabel("Seconds after start")
    ax.set_ylabel("Speed correction (ppm)")
    ax.set_title("Lock: the correction finds each offset in seconds (0.1 Hz loop), then the loop narrows to 0.015 Hz", loc="left", fontsize=9.6)
    ax.grid(True)
    ax.legend(loc="center right", frameon=False, ncol=4)

    ax = axes[1]
    for r in matrix:
        if r["trace"] is not None:
            tr = r["trace"]
            ax.plot(tr[:, 0] / 60.0, tr[:, 1] - tr[:, 2], lw=0.8,
                    color=BRAUN["cyan"] if r["_job"]["offset_ppm"] > 0 else BRAUN["coral"],
                    label=f"{r['_job']['offset_ppm']:+.0f} ppm, 512-frame callbacks")
    ax.axhline(WANDER_LIMIT_PPM, color=BRAUN["slate"], lw=0.8, ls="--")
    ax.axhline(-WANDER_LIMIT_PPM, color=BRAUN["slate"], lw=0.8, ls="--")
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Correction minus true offset (ppm)")
    ax.set_title(f"Hold: {hours_text} at ±300 ppm, zero guard events (dashed: the ±1 ppm target)", loc="left", fontsize=9.6)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=False)

    ax = axes[2]
    # The run with the offset is drawn first and the run without on top, half transparent: where only one colour
    # shows, the two agree. The comb every 100 Hz is the 32-bit float input's own rounding of a 19.1 kHz tone
    # (it repeats every 441 samples), there with or without an offset.
    for label, colour, alpha in (("+300 ppm", BRAUN["cyan"], 1.0), ("+0 ppm", BRAUN["amber"], 0.55)):
        if label in plot_spectra:
            f, mag = plot_spectra[label]
            ax.plot(f / 1000.0, mag, lw=0.6, color=colour, alpha=alpha,
                    label=f"19.1 kHz @ -1 dBFS, clocks {'300 ppm apart' if label != '+0 ppm' else 'equal'}")
    ax.axhline(SPUR_LIMIT_DBFS, color=BRAUN["coral"], lw=0.9, ls="--", label="-150 dBFS limit")
    ax.set_ylim(-230.0, 5.0)
    ax.set_xlim(0.0, 22.0)
    ax.set_xlabel("kHz")
    ax.set_ylabel("dBFS (64-bit, before the dither)")
    ax.set_title("Transparency: the real-time path with the clocks 300 ppm apart, against equal clocks (1,048,576-point FFT)", loc="left", fontsize=9.6)
    ax.grid(True)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(plot_path)
    plt.close(fig)
    details["plot"] = str(plot_path)

    return checks, details


def serialize_clock_drift_report(checks: list[MetricCheck], details: dict[str, Any], report_path: Path) -> dict[str, Any]:
    import json
    from dataclasses import asdict

    report_path.parent.mkdir(parents=True, exist_ok=True)
    safe_details = dict(details)
    # Keep the report portable: a path relative to the repository, not this machine's
    if "plot" in safe_details:
        safe_details["plot"] = "reports/loopback/plots/" + Path(str(safe_details["plot"])).name
    payload = {
        "suite": "Anchi Preamp — Two-Clock Drift Lab",
        "overall_passed": all(c.passed for c in checks),
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c.passed),
        "failed_checks": sum(1 for c in checks if not c.passed),
        "checks": [asdict(c) for c in checks],
        "details": safe_details,
    }
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
