"""C-ABI ctypes bridge for libNaitDSPBench.dylib and compatible custom DSP engines."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DYLIB_CANDIDATES = [
    REPO_ROOT / "lib" / "libNaitDSPBench.dylib",
    REPO_ROOT / ".build" / "release" / "libNaitDSPBench.dylib",
    REPO_ROOT / ".build" / "arm64-apple-macosx" / "release" / "libNaitDSPBench.dylib",
]


class BenchCoreConfig(ctypes.Structure):
    _fields_ = [
        ("in_rate", ctypes.c_double),
        ("out_rate", ctypes.c_double),
        ("filter_mode", ctypes.c_int),
        ("force_1x_upsample", ctypes.c_int),
        ("enable_biquad_41hz", ctypes.c_int),
        ("biquad_gain_db", ctypes.c_double),
        ("triode_drive", ctypes.c_double),
        ("pad_db", ctypes.c_double),
        ("limiter_mode", ctypes.c_int),
        ("quantizer_mode", ctypes.c_int),
        ("prng_seed", ctypes.c_uint64),
    ]


class BenchRTConfig(ctypes.Structure):
    _fields_ = [
        ("in_rate", ctypes.c_double),
        ("out_rate", ctypes.c_double),
        ("callback_frames", ctypes.c_size_t),
        ("initial_filter_mode", ctypes.c_int),
        ("external_dac_mode", ctypes.c_int),
        ("vintage_amp_mode", ctypes.c_int),
        ("pad_db", ctypes.c_double),
        ("listening_db", ctypes.c_double),
        ("master_bypass", ctypes.c_int),
        ("spectral_tilt", ctypes.c_int),
        ("tilt_db", ctypes.c_double),
        ("bbc_dip", ctypes.c_int),
        ("triode_warmth", ctypes.c_double),
        ("transition_frame", ctypes.c_size_t),
        ("transition_kind", ctypes.c_int),
    ]


class BenchRTStats(ctypes.Structure):
    _fields_ = [
        ("out_frames_written", ctypes.c_size_t),
        ("ring_underruns", ctypes.c_size_t),
        ("peak_left_dbfs", ctypes.c_double),
        ("peak_right_dbfs", ctypes.c_double),
    ]


class BenchClockConfig(ctypes.Structure):
    """Mirror of BenchClockConfig in NaitDSPBench.h (two devices on separate clocks)."""

    _fields_ = [
        ("in_rate", ctypes.c_double),
        ("out_rate", ctypes.c_double),
        ("in_callback_frames", ctypes.c_size_t),
        ("out_callback_frames", ctypes.c_size_t),
        ("filter_mode", ctypes.c_int),
        ("external_dac_mode", ctypes.c_int),
        ("vintage_amp_mode", ctypes.c_int),
        ("pad_db", ctypes.c_double),
        ("listening_db", ctypes.c_double),
        ("master_bypass", ctypes.c_int),
        ("triode_warmth", ctypes.c_double),
        ("offset_ppm", ctypes.c_double),
        ("wander_ppm", ctypes.c_double),
        ("wander_period_s", ctypes.c_double),
        ("duration_s", ctypes.c_double),
        ("clock_source", ctypes.c_int),
        ("wake_sigma_s", ctypes.c_double),
        ("wake_outlier_prob", ctypes.c_double),
        ("wake_outlier_max_s", ctypes.c_double),
        ("stamp_white_s", ctypes.c_double),
        ("stamp_coloured_s", ctypes.c_double),
        ("stamp_coloured_corr_s", ctypes.c_double),
        ("out_lead_extra_s", ctypes.c_double),
        ("in_lag_s", ctypes.c_double),
        ("stamp_jump_period_s", ctypes.c_double),
        ("stamp_jump_s", ctypes.c_double),
        ("seed", ctypes.c_uint64),
        ("tone_hz", ctypes.c_double),
        ("tone_dbfs", ctypes.c_double),
        ("stall_side", ctypes.c_int),
        ("stall_time_s", ctypes.c_double),
        ("stall_duration_s", ctypes.c_double),
        ("transition_time_s", ctypes.c_double),
        ("transition_kind", ctypes.c_int),
        ("capture_start_s", ctypes.c_double),
        ("settle_s", ctypes.c_double),
        ("margin_seconds", ctypes.c_double),
        ("margin_period_fraction", ctypes.c_double),
    ]


class BenchClockStats(ctypes.Structure):
    """Mirror of BenchClockStats in NaitDSPBench.h."""

    _fields_ = [
        ("in_frames_pushed", ctypes.c_size_t),
        ("out_frames_rendered", ctypes.c_size_t),
        ("out_frames_captured", ctypes.c_size_t),
        ("tap_frames_captured", ctypes.c_size_t),
        ("trace_rows", ctypes.c_size_t),
        ("trace_decimation", ctypes.c_size_t),
        ("capture_first_out_frame", ctypes.c_size_t),
        ("guard_low_events", ctypes.c_uint32),
        ("guard_high_events", ctypes.c_uint32),
        ("input_overflow_frames", ctypes.c_uint64),
        ("nonfinite_samples", ctypes.c_size_t),
        ("clock_mode", ctypes.c_int),
        ("retiming_taps", ctypes.c_int),
        ("sound_start_s", ctypes.c_double),
        ("lock_s", ctypes.c_double),
        ("corr_mean_ppm", ctypes.c_double),
        ("corr_min_ppm", ctypes.c_double),
        ("corr_max_ppm", ctypes.c_double),
        ("corr_err_min_ppm", ctypes.c_double),
        ("corr_err_max_ppm", ctypes.c_double),
        ("corr_err_rms_ppm", ctypes.c_double),
        ("fill_err_min_frames", ctypes.c_double),
        ("fill_err_max_frames", ctypes.c_double),
        ("target_frames", ctypes.c_double),
        ("min_spare_frames", ctypes.c_double),
        ("peak_dbfs", ctypes.c_double),
        ("max_second_diff", ctypes.c_double),
        ("loop_bandwidth_hz", ctypes.c_double),
        ("in_clock_t0_s", ctypes.c_double),
        ("in_rate_true", ctypes.c_double),
        ("out_clock_t0_s", ctypes.c_double),
        ("out_rate_true", ctypes.c_double),
        ("out_lead_s", ctypes.c_double),
        ("in_lag_s", ctypes.c_double),
    ]


# The bench's timing model for "jittered callbacks": each callback runs late by a half-normal 0.1 ms, and one
# in a thousand by up to 2 ms more. Device time stamps carry 2 microseconds of white noise. The output stamp
# leads its callback by one buffer plus 1.5 ms; the input callback runs 1.5 ms after its block's last frame.
CLOCK_MODEL_DEFAULTS: dict[str, Any] = dict(
    clock_source=2,
    wake_sigma_s=100e-6,
    wake_outlier_prob=1e-3,
    wake_outlier_max_s=2e-3,
    stamp_white_s=2e-6,
    stamp_coloured_s=0.0,
    stamp_coloured_corr_s=1.0,
    out_lead_extra_s=1.5e-3,
    in_lag_s=1.5e-3,
    stamp_jump_period_s=0.0,
    stamp_jump_s=0.0,
    seed=997,
)


class NaitDSPBenchBridge:
    """Loads libNaitDSPBench.dylib (or a custom --dylib) and exposes NumPy wrappers."""

    def __init__(self, dylib_path: str | Path | None = None) -> None:
        resolved = self._locate_dylib(dylib_path)
        if resolved is None:
            raise FileNotFoundError(
                "DSP benchmark library not found. Expected lib/libNaitDSPBench.dylib "
                "or pass --dylib /path/to/custom.dylib implementing Sources/NaitDSPBench/include/NaitDSPBench.h."
            )

        self.dylib_path = resolved
        self._lib = ctypes.CDLL(str(resolved))
        self._bind_signatures()

    @staticmethod
    def _locate_dylib(explicit_path: str | Path | None = None) -> Path | None:
        override = explicit_path or os.environ.get("ANCHI_BENCH_DYLIB")
        if override:
            p = Path(override).expanduser().resolve()
            if not p.exists():
                raise FileNotFoundError(f"Specified --dylib does not exist: {p}")
            return p

        for candidate in DYLIB_CANDIDATES:
            if candidate.exists():
                return candidate.resolve()
        return None

    def _bind_signatures(self) -> None:
        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_float_p = ctypes.POINTER(ctypes.c_float)

        self._lib.bench_passthrough_f64.argtypes = [
            c_double_p,
            ctypes.c_size_t,
            c_double_p,
        ]
        self._lib.bench_passthrough_f64.restype = None

        self._lib.bench_process_core_f64.argtypes = [
            ctypes.POINTER(BenchCoreConfig),
            c_double_p,
            ctypes.c_size_t,
            c_double_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.bench_process_core_f64.restype = ctypes.c_size_t

        self._lib.bench_stream_realtime_dsp.argtypes = [
            ctypes.POINTER(BenchRTConfig),
            c_float_p,
            ctypes.c_size_t,
            c_float_p,
            ctypes.c_size_t,
            ctypes.POINTER(BenchRTStats),
        ]
        self._lib.bench_stream_realtime_dsp.restype = ctypes.c_int

        if hasattr(self._lib, "bench_process_production_offline"):
            self._lib.bench_process_production_offline.argtypes = [
                ctypes.POINTER(BenchRTConfig),
                c_float_p,
                ctypes.c_size_t,
                c_float_p,
                ctypes.c_size_t,
            ]
            self._lib.bench_process_production_offline.restype = ctypes.c_size_t

        if hasattr(self._lib, "bench_two_clock_run"):
            self._lib.bench_two_clock_run.argtypes = [
                ctypes.POINTER(BenchClockConfig),
                c_float_p,
                ctypes.c_size_t,
                c_float_p,
                ctypes.c_size_t,
                c_double_p,
                ctypes.c_size_t,
                c_double_p,
                ctypes.c_size_t,
                ctypes.POINTER(BenchClockStats),
            ]
            self._lib.bench_two_clock_run.restype = ctypes.c_int

        if hasattr(self._lib, "bench_retime_f64"):
            self._lib.bench_retime_f64.argtypes = [
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                c_double_p,
                ctypes.c_size_t,
                c_double_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int),
            ]
            self._lib.bench_retime_f64.restype = ctypes.c_size_t

    @staticmethod
    def _ensure_stereo_f64(signal: np.ndarray) -> np.ndarray:
        arr = np.asarray(signal, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        elif arr.ndim == 2 and arr.shape[1] == 2:
            pass
        else:
            raise ValueError(f"Expected mono (N,) or stereo (N, 2) array, got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float64)

    @staticmethod
    def _ensure_stereo_f32(signal: np.ndarray) -> np.ndarray:
        arr = np.asarray(signal, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        elif arr.ndim == 2 and arr.shape[1] == 2:
            pass
        else:
            raise ValueError(f"Expected mono (N,) or stereo (N, 2) array, got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def passthrough_f64(self, signal: np.ndarray) -> np.ndarray:
        src = self._ensure_stereo_f64(signal)
        frames = src.shape[0]
        dst = np.zeros_like(src)
        self._lib.bench_passthrough_f64(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(frames),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return dst

    def process_core_f64(
        self,
        signal: np.ndarray,
        in_rate: float,
        out_rate: float,
        *,
        filter_mode: int = 0,
        force_1x_upsample: bool = False,
        enable_biquad_41hz: bool = False,
        biquad_gain_db: float = 0.0,
        triode_drive: float = 0.0,
        pad_db: float = 0.0,
        limiter_mode: int = 0,
        quantizer_mode: int = 0,
        prng_seed: int = 0x853C49E6748FEA9B,
    ) -> tuple[np.ndarray, int]:
        src = self._ensure_stereo_f64(signal)
        in_frames = src.shape[0]
        max_out = int(np.ceil(in_frames * (out_rate / in_rate))) + 8192
        dst = np.zeros((max_out, 2), dtype=np.float64)
        lim_engaged = ctypes.c_size_t(0)

        cfg = BenchCoreConfig(
            in_rate=float(in_rate),
            out_rate=float(out_rate),
            filter_mode=int(filter_mode),
            force_1x_upsample=1 if force_1x_upsample else 0,
            enable_biquad_41hz=1 if enable_biquad_41hz else 0,
            biquad_gain_db=float(biquad_gain_db),
            triode_drive=float(triode_drive),
            pad_db=float(pad_db),
            limiter_mode=int(limiter_mode),
            quantizer_mode=int(quantizer_mode),
            prng_seed=int(prng_seed),
        )

        written = self._lib.bench_process_core_f64(
            ctypes.byref(cfg),
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(in_frames),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(max_out),
            ctypes.byref(lim_engaged),
        )
        return dst[:written], int(lim_engaged.value)

    def stream_realtime_dsp(
        self,
        signal: np.ndarray,
        in_rate: float,
        out_rate: float,
        *,
        callback_frames: int = 512,
        initial_filter_mode: int = 0,
        external_dac_mode: bool = True,
        vintage_amp_mode: bool = False,
        pad_db: float = -6.0,
        listening_db: float = 0.0,
        master_bypass: bool = True,
        spectral_tilt: bool = False,
        tilt_db: float = 0.0,
        bbc_dip: bool = False,
        triode_warmth: float = 0.0,
        transition_frame: int = 0,
        transition_kind: int = 0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        src = self._ensure_stereo_f32(signal)
        in_frames = src.shape[0]
        max_out = int(np.ceil(in_frames * (out_rate / in_rate))) + 8192
        dst = np.zeros((max_out, 2), dtype=np.float32)
        stats = BenchRTStats()

        cfg = BenchRTConfig(
            in_rate=float(in_rate),
            out_rate=float(out_rate),
            callback_frames=int(callback_frames),
            initial_filter_mode=int(initial_filter_mode),
            external_dac_mode=1 if external_dac_mode else 0,
            vintage_amp_mode=1 if vintage_amp_mode else 0,
            pad_db=float(pad_db),
            listening_db=float(listening_db),
            master_bypass=1 if master_bypass else 0,
            spectral_tilt=1 if spectral_tilt else 0,
            tilt_db=float(tilt_db),
            bbc_dip=1 if bbc_dip else 0,
            triode_warmth=float(triode_warmth),
            transition_frame=int(transition_frame),
            transition_kind=int(transition_kind),
        )

        rc = self._lib.bench_stream_realtime_dsp(
            ctypes.byref(cfg),
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(in_frames),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(max_out),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"bench_stream_realtime_dsp failed with code {rc}")

        written = int(stats.out_frames_written)
        info = {
            "out_frames_written": written,
            "ring_underruns": int(stats.ring_underruns),
            "peak_left_dbfs": float(stats.peak_left_dbfs),
            "peak_right_dbfs": float(stats.peak_right_dbfs),
        }
        return dst[:written].astype(np.float64), info

    def two_clock_run(
        self,
        in_rate: float,
        out_rate: float,
        *,
        offset_ppm: float,
        duration_s: float,
        in_callback_frames: int = 512,
        out_callback_frames: int = 0,
        signal: np.ndarray | None = None,
        tone_hz: float = 997.0,
        tone_dbfs: float = -1.0,
        capture_seconds: float = 0.0,
        capture_start_s: float = 0.0,
        capture_tap: bool = False,
        trace_rows: int = 0,
        settle_s: float = 120.0,
        filter_mode: int = 0,
        external_dac_mode: bool = True,
        vintage_amp_mode: bool = False,
        pad_db: float = -3.0,
        listening_db: float = 0.0,
        master_bypass: bool = True,
        triode_warmth: float = 0.0,
        wander_ppm: float = 0.0,
        wander_period_s: float = 600.0,
        stall_side: int = 0,
        stall_time_s: float = 0.0,
        stall_duration_s: float = 0.0,
        transition_time_s: float = 0.0,
        transition_kind: int = 0,
        margin_seconds: float = -1.0,
        margin_period_fraction: float = 0.0,
        **timing: Any,
    ) -> dict[str, Any]:
        """Runs the production engine between two simulated devices on separate clocks.

        Returns the bench statistics as a dict, plus `out` (after the 24-bit dither, float64 copy of float32),
        `tap` (64-bit, as it leaves the re-timing stage) and `trace` (rows of time, correction ppm, true offset
        ppm, fill error in frames) when asked for.
        """
        if not hasattr(self._lib, "bench_two_clock_run"):
            raise RuntimeError(
                f"{self.dylib_path.name} does not export bench_two_clock_run (required for Two-Clock Drift Lab)."
            )

        model = dict(CLOCK_MODEL_DEFAULTS)
        model.update(timing)
        cfg = BenchClockConfig(
            in_rate=float(in_rate),
            out_rate=float(out_rate),
            in_callback_frames=int(in_callback_frames),
            out_callback_frames=int(out_callback_frames),
            filter_mode=int(filter_mode),
            external_dac_mode=1 if external_dac_mode else 0,
            vintage_amp_mode=1 if vintage_amp_mode else 0,
            pad_db=float(pad_db),
            listening_db=float(listening_db),
            master_bypass=1 if master_bypass else 0,
            triode_warmth=float(triode_warmth),
            offset_ppm=float(offset_ppm),
            wander_ppm=float(wander_ppm),
            wander_period_s=float(wander_period_s),
            duration_s=float(duration_s),
            clock_source=int(model["clock_source"]),
            wake_sigma_s=float(model["wake_sigma_s"]),
            wake_outlier_prob=float(model["wake_outlier_prob"]),
            wake_outlier_max_s=float(model["wake_outlier_max_s"]),
            stamp_white_s=float(model["stamp_white_s"]),
            stamp_coloured_s=float(model["stamp_coloured_s"]),
            stamp_coloured_corr_s=float(model["stamp_coloured_corr_s"]),
            out_lead_extra_s=float(model["out_lead_extra_s"]),
            in_lag_s=float(model["in_lag_s"]),
            stamp_jump_period_s=float(model["stamp_jump_period_s"]),
            stamp_jump_s=float(model["stamp_jump_s"]),
            seed=int(model["seed"]),
            tone_hz=float(tone_hz),
            tone_dbfs=float(tone_dbfs),
            stall_side=int(stall_side),
            stall_time_s=float(stall_time_s),
            stall_duration_s=float(stall_duration_s),
            transition_time_s=float(transition_time_s),
            transition_kind=int(transition_kind),
            capture_start_s=float(capture_start_s),
            settle_s=float(settle_s),
            margin_seconds=float(margin_seconds),
            margin_period_fraction=float(margin_period_fraction),
        )

        src = None
        in_frames = 0
        src_ptr = None
        if signal is not None:
            src = self._ensure_stereo_f32(signal)
            in_frames = src.shape[0]
            src_ptr = src.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        cap_frames = int(np.ceil(capture_seconds * out_rate)) if capture_seconds > 0 else 0
        out = np.zeros((max(cap_frames, 1), 2), dtype=np.float32)
        tap = np.zeros((max(cap_frames, 1), 2), dtype=np.float64) if (capture_tap and cap_frames > 0) else None
        trace = np.zeros((max(trace_rows, 1), 4), dtype=np.float64)
        stats = BenchClockStats()

        rc = self._lib.bench_two_clock_run(
            ctypes.byref(cfg),
            src_ptr,
            ctypes.c_size_t(in_frames),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if cap_frames > 0 else None,
            ctypes.c_size_t(cap_frames),
            tap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if tap is not None else None,
            ctypes.c_size_t(cap_frames if tap is not None else 0),
            trace.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if trace_rows > 0 else None,
            ctypes.c_size_t(trace_rows),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"bench_two_clock_run failed with code {rc}")

        result: dict[str, Any] = {name: getattr(stats, name) for name, _ in BenchClockStats._fields_}
        result["out"] = out[: int(stats.out_frames_captured)].astype(np.float64) if cap_frames > 0 else None
        result["tap"] = tap[: int(stats.tap_frames_captured)] if tap is not None else None
        result["trace"] = trace[: int(stats.trace_rows)] if trace_rows > 0 else None
        return result

    def retime_f64(
        self, signal: np.ndarray, in_rate: float, out_rate: float, correction_ppm: float
    ) -> tuple[np.ndarray, int]:
        """The re-timing filter alone, 64-bit, at a fixed speed correction. Returns (output, tap count)."""
        if not hasattr(self._lib, "bench_retime_f64"):
            raise RuntimeError(
                f"{self.dylib_path.name} does not export bench_retime_f64 (required for Two-Clock Drift Lab)."
            )

        src = self._ensure_stereo_f64(signal)
        frames = src.shape[0]
        dst = np.zeros((frames, 2), dtype=np.float64)
        taps = ctypes.c_int(0)
        written = self._lib.bench_retime_f64(
            ctypes.c_double(in_rate),
            ctypes.c_double(out_rate),
            ctypes.c_double(correction_ppm),
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(frames),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_size_t(frames),
            ctypes.byref(taps),
        )
        return dst[: int(written)], int(taps.value)


def list_coreaudio_devices() -> list[dict[str, Any]]:
    """Lists CoreAudio devices via sounddevice (if installed) without modifying hardware volume."""
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        return [dict(d, index=i) for i, d in enumerate(devs)]
    except Exception:
        return []
