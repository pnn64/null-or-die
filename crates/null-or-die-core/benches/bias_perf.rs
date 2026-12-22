#[path = "../../../benches/support/mod.rs"]
mod support;
use support::{env_usize, measure};

use null_or_die_core::{
    BiasCfg, BiasKernel, BiasRuntime, KernelTarget, estimate_bias_with_beat_fn_plot_reuse,
    estimate_bias_with_beat_fn_reuse,
};

fn main() {
    let iterations = env_usize("NOD_BENCH_ITERS", 7).max(1);
    let seconds = env_usize("NOD_BENCH_SECONDS", 30).max(4);
    let sample_rate_hz = env_usize("NOD_BENCH_RATE", 44_100) as u32;
    let audio = synth_audio(sample_rate_hz, seconds);
    let cfg = BiasCfg {
        fingerprint_ms: 50.0,
        window_ms: std::env::var("NOD_BENCH_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0),
        step_ms: 0.2,
        magic_offset_ms: 0.0,
        kernel_target: KernelTarget::Digest,
        kernel_type: BiasKernel::Rising,
        _full_spectrogram: false,
    };
    let mut runtime = BiasRuntime::default();
    println!("benchmark=bias_estimate");
    println!("audio_seconds={seconds}");
    println!("sample_rate_hz={sample_rate_hz}");
    println!("window_ms={}", cfg.window_ms);
    if env_usize("NOD_BENCH_PLOT", 0) != 0 {
        println!("output=plot");
        return measure(iterations, || {
            let beat = |beat| beat as f64 * 0.5;
            estimate_bias_with_beat_fn_plot_reuse(&audio, sample_rate_hz, &cfg, &mut runtime, beat)
                .expect("synthetic benchmark plot should succeed")
        });
    }
    measure(iterations, || {
        run_estimate(&audio, sample_rate_hz, &cfg, &mut runtime)
    });
}

fn run_estimate(
    audio: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    runtime: &mut BiasRuntime,
) -> null_or_die_core::BiasEstimate {
    estimate_bias_with_beat_fn_reuse(audio, sample_rate_hz, cfg, runtime, |beat| {
        beat as f64 * 0.5
    })
    .expect("synthetic benchmark estimate should succeed")
}

fn synth_audio(sample_rate_hz: u32, seconds: usize) -> Vec<f32> {
    let len = sample_rate_hz as usize * seconds;
    let mut audio = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f64 / f64::from(sample_rate_hz);
        let carrier = (t * 440.0 * std::f64::consts::TAU).sin();
        let pulse = (t * 2.0 * std::f64::consts::TAU).sin().max(0.0);
        audio.push((carrier * pulse * 0.8) as f32);
    }
    audio
}
