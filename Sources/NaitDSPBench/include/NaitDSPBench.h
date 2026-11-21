#ifndef NAIT_DSP_BENCH_H
#define NAIT_DSP_BENCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #define NAIT_BENCH_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
  #define NAIT_BENCH_API __attribute__((visibility("default")))
#else
  #define NAIT_BENCH_API
#endif

typedef struct {
    double in_rate;
    double out_rate;
    int filter_mode;        // 0 = Gaussian Smooth Linear, 1 = PRaT Minimum-Phase
    int force_1x_upsample;  // 0 = pure 1:1 passthrough when in_rate==out_rate & drive==0; 1 = force 4x->1x stage
    int enable_biquad_41hz; // 1 = engage 64-bit Biquad64 41 Hz low-shelf pole stress test
    double biquad_gain_db;  // Gain in dB for 41 Hz pole stress test (e.g. 0.0 or +1.0 dB)
    double triode_drive;    // [0.0 .. 0.12]
    double pad_db;          // Attenuation pad in dB (0.0 for raw bench, <= -3.0 / -6.0 for padded tests)
    int limiter_mode;       // 0 = Off (unclamped Float64)
                            // 1 = Naive 0.0 dBFS hard clip [-1.0, +1.0]
                            // 2 = Hard Safety Limiter (<= -0.05 dBFS ceiling, zero wrap, <30 ms release)
                            // 3 = Production NAIT 1 soft-knee + -6.0 dBFS ceiling
                            // 4 = Production External DAC soft-knee + -2.0 dBFS ceiling
    int quantizer_mode;     // 0 = Float64 (Dither OFF)
                            // 1 = Float32 (IEEE-754 float transport)
                            // 2 = 24-bit Int TPDF (XorShift64Star flat TPDF on 24-bit signed PCM grid)
                            // 3 = 24-bit Int LNS  (2nd-order ultrasonic noise-shaped 24-bit TPDF)
                            // 4 = 24-bit Int Truncated (undithered 24-bit quantization for comparison)
    uint64_t prng_seed;     // PRNG seed (0 -> default deterministic seed)
} BenchCoreConfig;

typedef struct {
    double in_rate;
    double out_rate;
    size_t callback_frames; // Input chunk frames per simulated AUHAL callback (e.g. 512 or 64)
    int initial_filter_mode;// 0 = Gaussian Linear, 1 = PRaT Min-Phase
    int external_dac_mode;  // 0 = Vintage/NAIT (-6 dBFS ceiling), 1 = External DAC (-2 dBFS ceiling)
    int vintage_amp_mode;   // 1 = Lock -6 dBFS ceiling
    double pad_db;          // [-36.0 .. -3.0]
    double listening_db;    // [-50.0 .. 0.0]
    int master_bypass;      // 1 = Pure mode (Stage 1B-2 bypassed, Stage 4/5 active)
    int spectral_tilt;      // 1 = Spectral tilt enabled
    double tilt_db;         // [-2.0 .. +2.0]
    int bbc_dip;            // 1 = BBC Gundry dip enabled
    double triode_warmth;   // [0.0 .. 1.0]
    size_t transition_frame;// Input frame index at which to trigger a live transition (0 = none)
    int transition_kind;    // 0 = None, 1 = Toggle Filter Mode (Gaussian <-> PRaT),
                            // 2 = Toggle Voicing EQ (Tilt + BBC Dip), 3 = Toggle Master Bypass (Active <-> Pure)
} BenchRTConfig;

typedef struct {
    size_t out_frames_written;
    size_t ring_underruns;
    double peak_left_dbfs;
    double peak_right_dbfs;
} BenchRTStats;

// Bit-exact Float64 passthrough reference
NAIT_BENCH_API void bench_passthrough_f64(const double* in_stereo, size_t frames, double* out_stereo);

// 64-bit precision bench pipeline exercising AnchiFilterBank, r8brain, Biquad64, Triode, Limiter & TPDF/LNS
NAIT_BENCH_API size_t bench_process_core_f64(
    const BenchCoreConfig* cfg,
    const double* in_stereo,
    size_t in_frames,
    double* out_stereo,
    size_t max_out_frames,
    size_t* out_limiter_engaged_frames
);

// Production DSPProcessor real-time dual-callback SPSC RingBuffer + renderOutput harness (512 & 64-frame stress)
NAIT_BENCH_API int bench_stream_realtime_dsp(
    const BenchRTConfig* cfg,
    const float* in_stereo_f32,
    size_t in_frames,
    float* out_stereo_f32,
    size_t max_out_frames,
    BenchRTStats* out_stats
);

// Production DSPProcessor offline wrapper
NAIT_BENCH_API size_t bench_process_production_offline(
    const BenchRTConfig* cfg,
    const float* in_stereo_f32,
    size_t in_frames,
    float* out_stereo_f32,
    size_t max_out_frames
);

// -----------------------------------------------------------------------------------------------------------------
// Two-clock bench: the production DSPProcessor driven by two devices on separate clocks.
//
// The input device runs on the host clock. The output device runs `offset_ppm` slow against it (so the input is
// that much fast against the output), optionally with a slow wander. Each device calls back on its own schedule,
// late by a random amount. Every callback hands the engine its device time stamp and its wake time, as live
// CoreAudio AUHAL callbacks do. Simulated time, single thread.
// -----------------------------------------------------------------------------------------------------------------
typedef struct {
    // Engine set-up
    double in_rate;
    double out_rate;
    size_t in_callback_frames;     // Input device block (e.g. 64, 512, or the live 256)
    size_t out_callback_frames;    // Output device block in output frames (0 = in_callback_frames x out/in)
    int filter_mode;               // 0 = Gaussian Linear, 1 = PRaT Min-Phase
    int external_dac_mode;
    int vintage_amp_mode;
    double pad_db;
    double listening_db;
    int master_bypass;
    double triode_warmth;

    // The two clocks
    double offset_ppm;             // Input fast against output by this many parts per million (may be negative)
    double wander_ppm;             // +- slow sinusoidal wander on top of the offset
    double wander_period_s;
    double duration_s;             // Simulated seconds to run

    // Timing model
    int clock_source;              // 2 = device time stamps + wake times, 1 = wake times only, 0 = no clocks (legacy)
    double wake_sigma_s;           // Callback lateness: half-normal with this sigma...
    double wake_outlier_prob;      // ...plus, with this probability,
    double wake_outlier_max_s;     // ...a uniform extra delay up to this
    double stamp_white_s;          // Device time stamp noise: white, this sigma...
    double stamp_coloured_s;       // ...plus slow noise of this sigma
    double stamp_coloured_corr_s;  // ...with this correlation time
    double out_lead_extra_s;       // Output stamp leads its callback by one period plus this
    double in_lag_s;               // Input callback runs this long after its block's last frame
    double stamp_jump_period_s;    // > 0: every this many seconds the output device's stamps jump...
    double stamp_jump_s;           // ...by this much, for good (an unsteady device clock model)
    uint64_t seed;

    // Stimulus when in_stereo_f32 is NULL: one sine, both channels
    double tone_hz;
    double tone_dbfs;

    // Events
    int stall_side;                // 0 = none, 1 = the input device stops calling back, 2 = the output device stops
    double stall_time_s;
    double stall_duration_s;
    double transition_time_s;      // > 0: trigger a live transition at this simulated time
    int transition_kind;           // As BenchRTConfig: 1 = filter mode, 2 = voicing EQ, 3 = master bypass

    // Measurement windows
    double capture_start_s;        // Output / tap capture starts at this simulated time
    double settle_s;               // Wander and fill statistics start this long after sound starts
    double margin_seconds;         // < 0 = engine default; else override the cushion margin (bench sweep)
    double margin_period_fraction; // Used only when margin_seconds >= 0
} BenchClockConfig;

typedef struct {
    size_t in_frames_pushed;
    size_t out_frames_rendered;
    size_t out_frames_captured;
    size_t tap_frames_captured;
    size_t trace_rows;
    size_t trace_decimation;
    size_t capture_first_out_frame; // Index, since the run began, of the first output frame captured
    uint32_t guard_low_events;
    uint32_t guard_high_events;
    uint64_t input_overflow_frames;
    size_t nonfinite_samples;
    int clock_mode;                // As the engine reports it at the end
    int retiming_taps;
    double sound_start_s;          // Simulated time at which the engine left its first cushion fill
    double lock_s;                 // Seconds after sound start until the correction is within 1 ppm of the truth (-1 = never)
    double corr_mean_ppm;          // Speed correction after settle_s: mean,
    double corr_min_ppm;           // lowest,
    double corr_max_ppm;           // highest,
    double corr_err_min_ppm;       // and its error against the true offset at that moment
    double corr_err_max_ppm;
    double corr_err_rms_ppm;
    double fill_err_min_frames;    // Buffer level minus target after settle_s
    double fill_err_max_frames;
    double target_frames;          // The level held (input frames)
    double min_spare_frames;       // Least (ring + FIFO) left after a callback's needs, input frames
    double peak_dbfs;
    double max_second_diff;        // Largest |x[n] - 2x[n-1] + x[n-2]| on the left output after settle_s (click detector)
    double loop_bandwidth_hz;      // At the end of the run
    double in_clock_t0_s;          // Capture time of input frame 0
    double in_rate_true;
    double out_clock_t0_s;         // Play time of output frame 0
    double out_rate_true;
    double out_lead_s;             // The model's stamp-to-wake constants, for delay arithmetic
    double in_lag_s;
} BenchClockStats;

// Runs the two-clock simulation. `in_stereo_f32` may be NULL (internal sine). `out_stereo_f32` (after the 24-bit
// dither) and `tap_stereo_f64` (64-bit, as it leaves the re-timing stage) are filled from capture_start_s and may
// be NULL. `trace` receives rows of [time_s, correction_ppm, true_offset_ppm, fill_error_frames], thinned to fit
// `trace_capacity_rows`. Returns 0 on success.
NAIT_BENCH_API int bench_two_clock_run(
    const BenchClockConfig* cfg,
    const float* in_stereo_f32,
    size_t in_frames,
    float* out_stereo_f32,
    size_t max_out_frames,
    double* tap_stereo_f64,
    size_t max_tap_frames,
    double* trace,
    size_t trace_capacity_rows,
    BenchClockStats* out_stats
);

// The re-timing filter on its own in 64-bit: resamples `in_stereo` at a fixed speed correction (1 + ppm x 1e-6
// input frames per output frame). Returns the frames written. For measuring the filter with nothing else in the way.
NAIT_BENCH_API size_t bench_retime_f64(
    double in_rate,
    double out_rate,
    double correction_ppm,
    const double* in_stereo,
    size_t in_frames,
    double* out_stereo,
    size_t max_out_frames,
    int* out_taps
);

#ifdef __cplusplus
}
#endif

#endif // NAIT_DSP_BENCH_H
