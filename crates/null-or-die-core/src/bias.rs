use crate::fft::{Output, Spectrum};

use crate::model::{BiasKernel, KernelTarget};

pub(super) const EPS: f64 = 1e-9;
const FREQ_EMPHASIS: f64 = 3000.0;
const NEARNESS_SCALAR: f64 = 10.0;
const NEARNESS_OFFSET: f64 = 0.5;
const THEORETICAL_UPPER: f64 = 0.83;
const FULL_SPEC_MAX_BYTES: usize = 256 * 1024 * 1024;
const PEAK_STABILIZE_QUINT_MAX: f64 = 0.06;
const PEAK_STABILIZE_REL_EPS: f64 = 0.002;
const PEAK_STABILIZE_MAX_SHIFT: usize = 4;

pub struct BiasCfg {
    pub fingerprint_ms: f64,
    pub window_ms: f64,
    pub step_ms: f64,
    pub magic_offset_ms: f64,
    pub kernel_target: KernelTarget,
    pub kernel_type: BiasKernel,
    pub _full_spectrogram: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasEstimate {
    pub bias_ms: f64,
    pub confidence: f64,
    pub conv_quint: f64,
    pub conv_stdev: f64,
}

#[derive(Debug, Clone)]
pub struct BiasPlotData {
    pub freq_rows: usize,
    pub digest_rows: usize,
    pub cols: usize,
    pub post_rows: usize,
    pub post_target: KernelTarget,
    pub freq_domain: Vec<f64>,
    pub beat_digest: Vec<f64>,
    pub post_kernel: Vec<f64>,
    pub convolution: Vec<f64>,
    pub times_ms: Vec<f64>,
    pub freqs_khz: Vec<f64>,
    pub beat_indices: Vec<f64>,
    pub bias_ms: f64,
    pub edge_discard: usize,
}

#[derive(Debug, Clone)]
pub struct BiasEstimateWithPlot {
    pub estimate: BiasEstimate,
    pub plot: BiasPlotData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphOrientation {
    Vertical,
    Horizontal,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasStreamCfg {
    pub emit_freq_delta: bool,
    pub orientation: GraphOrientation,
}

impl Default for BiasStreamCfg {
    fn default() -> Self {
        Self {
            emit_freq_delta: false,
            orientation: GraphOrientation::Vertical,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BiasStreamInit {
    pub sample_rate_hz: u32,
    pub cols: usize,
    pub freq_rows: usize,
    pub planned_beats: usize,
    pub kernel_target: KernelTarget,
    pub times_ms: Vec<f64>,
    pub freqs_khz: Vec<f64>,
    pub orientation: GraphOrientation,
}

#[derive(Debug, Clone)]
pub struct BiasStreamBeat {
    pub beat_seq: usize,
    pub beat_index: usize,
    pub beat_time_s: f64,
    pub digest_row: Vec<f64>,
    pub freq_delta: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct BiasStreamConvolution {
    pub rows: usize,
    pub cols: usize,
    pub post_kernel: Vec<f64>,
    pub convolution: Vec<f64>,
    pub edge_discard: usize,
}

#[derive(Debug, Clone)]
pub enum BiasStreamEvent {
    Init(BiasStreamInit),
    Beat(BiasStreamBeat),
    Convolution(BiasStreamConvolution),
    Done(BiasEstimate),
}

#[derive(Debug, Clone)]
pub struct BiasTrace {
    pub setup: BiasTraceSetup,
    pub skip_counts: BiasTraceSkips,
    pub loop_stats: BiasTraceLoop,
    pub beat_head: Vec<BiasTraceBeat>,
    pub beat_tail: Vec<BiasTraceBeat>,
    pub convolution: BiasTraceConv,
    pub result: BiasTraceResult,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasTraceSetup {
    pub sample_rate_hz: u32,
    pub samples: usize,
    pub nperseg: usize,
    pub nstep: usize,
    pub noverlap: usize,
    pub actual_step_sec: f64,
    pub fp_size: usize,
    pub n_freq_taps: usize,
    pub n_time_taps: isize,
    pub spectrogram_offset: f64,
    pub min_sep_sec: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BiasTraceSkips {
    pub too_early: usize,
    pub too_late: usize,
    pub too_soon: usize,
    pub short_window: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BiasTraceLoop {
    pub beats_scanned: usize,
    pub beats_used: usize,
    pub first_beat_index: usize,
    pub last_beat_index: usize,
    pub first_beat_time_s: f64,
    pub last_beat_time_s: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasTraceBeat {
    pub beat_index: usize,
    pub beat_time_s: f64,
    pub window_time_idx_raw_start: isize,
    pub window_time_idx_raw_end: isize,
    pub window_time_idx_start: usize,
    pub window_time_idx_end: usize,
    pub digest_min: f64,
    pub digest_max: f64,
    pub digest_mean: f64,
    pub digest_std: f64,
    pub digest_peak_idx: usize,
    pub digest_peak_ms: f64,
}

#[derive(Debug, Clone)]
pub struct BiasTraceConv {
    pub edge_discard: usize,
    pub clip_min: f64,
    pub clip_max: f64,
    pub clip_mean: f64,
    pub clip_std: f64,
    pub top_peaks: Vec<BiasTracePeak>,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasTracePeak {
    pub clip_index: usize,
    pub full_index: usize,
    pub time_ms: f64,
    pub value: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasTraceResult {
    pub bias_ms: f64,
    pub confidence: f64,
    pub conv_quint: f64,
    pub conv_stdev: f64,
    pub i_max: usize,
    pub v_median: f64,
    pub v_max: f64,
    pub v20: f64,
    pub v80: f64,
    pub total_max_influence: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct BiasTraceCfg {
    pub keep: usize,
}

#[derive(Clone, Copy)]
struct Setup {
    nperseg: usize,
    nstep: usize,
    fp_size: usize,
    n_freq_taps: usize,
    n_time_taps: isize,
    actual_step_sec: f64,
    spectrogram_offset: f64,
}

#[derive(Clone, Copy)]
struct BeatWindow {
    beat_index: usize,
    beat_time_sec: f64,
    t_s_raw: isize,
    t_f_raw: isize,
    t_s: usize,
    t_f: usize,
}

struct BeatWindows<'a> {
    windows: &'a [BeatWindow],
    skips: BiasTraceSkips,
    beats_scanned: usize,
}

#[derive(Clone, Default)]
struct TraceCollector {
    keep: usize,
    beat_head: Vec<BiasTraceBeat>,
    beat_tail: Vec<BiasTraceBeat>,
}

enum BiasResult {
    Estimate(BiasEstimate),
    WithTrace(BiasEstimate, BiasTrace),
    WithPlot(BiasEstimateWithPlot),
}

impl BiasResult {
    fn into_estimate(self) -> BiasEstimate {
        match self {
            Self::Estimate(v) | Self::WithTrace(v, _) => v,
            Self::WithPlot(v) => v.estimate,
        }
    }

    fn into_pair(self) -> Result<(BiasEstimate, BiasTrace), String> {
        match self {
            Self::WithTrace(v, t) => Ok((v, t)),
            Self::Estimate(_) | Self::WithPlot(_) => {
                Err("bias trace requested but not produced".to_string())
            }
        }
    }

    fn into_plot(self) -> Result<BiasEstimateWithPlot, String> {
        match self {
            Self::WithPlot(v) => Ok(v),
            Self::Estimate(_) | Self::WithTrace(_, _) => {
                Err("bias plot requested but not produced".to_string())
            }
        }
    }
}

struct ConvStats {
    estimate: BiasEstimate,
    /// Only collected for traced estimates.
    trace: Option<(BiasTraceConv, BiasTraceResult)>,
}

/// The matrices of one estimate. Plots take them, others reuse them.
#[derive(Default)]
struct Matrices {
    acc: Vec<f64>,
    digest: Vec<f64>,
    flat: Vec<f64>,
}

#[derive(Default)]
pub struct BiasRuntime {
    spectrogram: Vec<SpectrogramCacheEntry>,
    // These carry no results between estimates, only their capacity.
    windows: Vec<BeatWindow>,
    matrices: Matrices,
    normalized: Vec<f64>,
    sorted: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpectrogramKey {
    sample_rate_hz: u32,
    nperseg: usize,
    nstep: usize,
}

struct SpectrogramCacheEntry {
    key: SpectrogramKey,
    ctx: SpectrogramCtx,
}

struct StreamSink<'a> {
    cfg: BiasStreamCfg,
    emit: &'a mut dyn FnMut(BiasStreamEvent),
}

impl TraceCollector {
    fn new(cfg: BiasTraceCfg) -> Self {
        Self {
            keep: cfg.keep.max(1),
            beat_head: Vec::new(),
            beat_tail: Vec::new(),
        }
    }

    fn push_beat(&mut self, beat: BiasTraceBeat) {
        if self.beat_head.len() < self.keep {
            self.beat_head.push(beat);
        }
        self.beat_tail.push(beat);
        if self.beat_tail.len() > self.keep {
            self.beat_tail.remove(0);
        }
    }
}

impl BeatWindows<'_> {
    fn loop_stats(&self) -> BiasTraceLoop {
        let Some(first) = self.windows.first() else {
            return BiasTraceLoop {
                beats_scanned: self.beats_scanned,
                beats_used: 0,
                first_beat_index: 0,
                last_beat_index: 0,
                first_beat_time_s: 0.0,
                last_beat_time_s: 0.0,
            };
        };
        let last = self.windows.last().unwrap_or(first);
        BiasTraceLoop {
            beats_scanned: self.beats_scanned,
            beats_used: self.windows.len(),
            first_beat_index: first.beat_index,
            last_beat_index: last.beat_index,
            first_beat_time_s: first.beat_time_sec,
            last_beat_time_s: last.beat_time_sec,
        }
    }
}

fn spectrogram_ctx(
    cache: &mut Vec<SpectrogramCacheEntry>,
    key: SpectrogramKey,
) -> &mut SpectrogramCtx {
    let cached = cache.iter().position(|entry| entry.key == key);
    let index = cached.unwrap_or_else(|| {
        cache.push(SpectrogramCacheEntry {
            key,
            ctx: SpectrogramCtx::new(key.sample_rate_hz, key.nperseg),
        });
        cache.len() - 1
    });
    &mut cache[index].ctx
}

pub fn estimate_bias_with_beat_fn<F>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    beat_time_fn: F,
) -> Result<BiasEstimate, String>
where
    F: FnMut(usize) -> f64,
{
    let mut runtime = BiasRuntime::default();
    estimate_bias_with_beat_fn_reuse(audio_mono, sample_rate_hz, cfg, &mut runtime, beat_time_fn)
}

pub fn estimate_bias_with_beat_fn_reuse<F>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    runtime: &mut BiasRuntime,
    beat_time_fn: F,
) -> Result<BiasEstimate, String>
where
    F: FnMut(usize) -> f64,
{
    let setup = build_setup(audio_mono.len(), sample_rate_hz, cfg)?;
    estimate_bias_with_setup(
        audio_mono,
        sample_rate_hz,
        cfg,
        setup,
        runtime,
        None,
        false,
        None,
        beat_time_fn,
    )
    .map(BiasResult::into_estimate)
}

pub fn estimate_bias_with_beat_fn_plot_reuse<F>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    runtime: &mut BiasRuntime,
    beat_time_fn: F,
) -> Result<BiasEstimateWithPlot, String>
where
    F: FnMut(usize) -> f64,
{
    let setup = build_setup(audio_mono.len(), sample_rate_hz, cfg)?;
    estimate_bias_with_setup(
        audio_mono,
        sample_rate_hz,
        cfg,
        setup,
        runtime,
        None,
        true,
        None,
        beat_time_fn,
    )
    .and_then(BiasResult::into_plot)
}

pub fn estimate_bias_with_beat_fn_stream_reuse<F, G>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    runtime: &mut BiasRuntime,
    stream_cfg: BiasStreamCfg,
    mut on_event: G,
    beat_time_fn: F,
) -> Result<BiasEstimateWithPlot, String>
where
    F: FnMut(usize) -> f64,
    G: FnMut(BiasStreamEvent),
{
    let setup = build_setup(audio_mono.len(), sample_rate_hz, cfg)?;
    let mut sink = StreamSink {
        cfg: stream_cfg,
        emit: &mut on_event,
    };
    estimate_bias_with_setup(
        audio_mono,
        sample_rate_hz,
        cfg,
        setup,
        runtime,
        None,
        true,
        Some(&mut sink),
        beat_time_fn,
    )
    .and_then(BiasResult::into_plot)
}

pub fn estimate_bias_with_beat_fn_trace_reuse<F>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    runtime: &mut BiasRuntime,
    trace_cfg: BiasTraceCfg,
    beat_time_fn: F,
) -> Result<(BiasEstimate, BiasTrace), String>
where
    F: FnMut(usize) -> f64,
{
    let setup = build_setup(audio_mono.len(), sample_rate_hz, cfg)?;
    estimate_bias_with_setup(
        audio_mono,
        sample_rate_hz,
        cfg,
        setup,
        runtime,
        Some(trace_cfg),
        false,
        None,
        beat_time_fn,
    )
    .and_then(BiasResult::into_pair)
}

fn estimate_bias_with_setup<F>(
    audio_mono: &[f32],
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    setup: Setup,
    runtime: &mut BiasRuntime,
    trace_cfg: Option<BiasTraceCfg>,
    want_plot: bool,
    mut stream: Option<&mut StreamSink<'_>>,
    beat_time_fn: F,
) -> Result<BiasResult, String>
where
    F: FnMut(usize) -> f64,
{
    let BiasRuntime {
        spectrogram,
        windows,
        matrices,
        normalized,
        sorted,
    } = runtime;
    let window_stats = beat_windows_from_fn(
        audio_mono.len(),
        sample_rate_hz,
        cfg,
        setup,
        windows,
        beat_time_fn,
    );
    if window_stats.windows.is_empty() {
        return Err("no beat windows produced for bias calculation".to_string());
    }
    let key = SpectrogramKey {
        sample_rate_hz,
        nperseg: setup.nperseg,
        nstep: setup.nstep,
    };
    let sp = spectrogram_ctx(spectrogram, key);
    let mut collector = trace_cfg.map(TraceCollector::new);
    let use_full_spectrogram = cfg._full_spectrogram
        && should_use_full_spectrogram(audio_mono.len(), setup, window_stats.windows.len());
    if let Some(s) = stream.as_deref_mut() {
        emit_stream_init(
            s,
            sample_rate_hz,
            setup,
            cfg.kernel_target,
            count_stream_beats(
                audio_mono.len(),
                setup,
                window_stats.windows,
                use_full_spectrogram,
            ),
        );
    }
    let mut plotted = Matrices::default();
    let Matrices { acc, digest, flat } = if want_plot { &mut plotted } else { matrices };
    let beats = build_fingerprints(
        audio_mono,
        setup,
        use_full_spectrogram,
        window_stats.windows,
        want_plot || cfg.kernel_target == KernelTarget::Accumulator,
        sp,
        acc,
        digest,
        collector.as_mut(),
        stream.as_deref_mut(),
    )?;
    let (rows, cols) = if cfg.kernel_target == KernelTarget::Accumulator {
        (setup.n_freq_taps, setup.fp_size)
    } else {
        (beats, setup.fp_size)
    };
    let kernel = make_kernel(cfg.kernel_type);
    let source = if cfg.kernel_target == KernelTarget::Accumulator {
        acc
    } else {
        digest
    };
    let post = if want_plot || stream.is_some() {
        let post = convolve_wrap_5x5(source, rows, cols, &kernel);
        flatten_columns_sum(&post, cols, flat);
        Some(post)
    } else {
        convolve_wrap_5x5_flat(source, rows, cols, &kernel, flat);
        None
    };
    let conv_stats = estimate_from_convolution(
        flat,
        setup.actual_step_sec,
        cfg.magic_offset_ms,
        collector.is_some(),
        normalized,
        sorted,
    )?;
    if let Some(s) = stream.as_deref_mut() {
        (s.emit)(BiasStreamEvent::Convolution(BiasStreamConvolution {
            rows,
            cols,
            post_kernel: post
                .as_ref()
                .expect("streamed estimates always retain convolution rows")
                .clone(),
            convolution: flat.clone(),
            edge_discard: EDGE_DISCARD,
        }));
    }
    let bias_ms = conv_stats.estimate.bias_ms;
    if let (Some(collector), Some((convolution, result))) = (collector, conv_stats.trace) {
        let setup_trace = BiasTraceSetup {
            sample_rate_hz,
            samples: audio_mono.len(),
            nperseg: setup.nperseg,
            nstep: setup.nstep,
            noverlap: setup.nperseg.saturating_sub(setup.nstep),
            actual_step_sec: setup.actual_step_sec,
            fp_size: setup.fp_size,
            n_freq_taps: setup.n_freq_taps,
            n_time_taps: setup.n_time_taps,
            spectrogram_offset: setup.spectrogram_offset,
            min_sep_sec: cfg.fingerprint_ms * 1e-3,
        };
        let loop_stats = window_stats.loop_stats();
        let trace = BiasTrace {
            setup: setup_trace,
            skip_counts: window_stats.skips,
            loop_stats,
            beat_head: collector.beat_head,
            beat_tail: collector.beat_tail,
            convolution,
            result,
        };
        if let Some(s) = stream.as_deref_mut() {
            (s.emit)(BiasStreamEvent::Done(conv_stats.estimate));
        }
        Ok(BiasResult::WithTrace(conv_stats.estimate, trace))
    } else if want_plot {
        if let Some(s) = stream.as_deref_mut() {
            (s.emit)(BiasStreamEvent::Done(conv_stats.estimate));
        }
        Ok(BiasResult::WithPlot(BiasEstimateWithPlot {
            estimate: conv_stats.estimate,
            plot: build_plot_data(
                sample_rate_hz,
                setup,
                cfg.kernel_target,
                plotted,
                beats,
                post.expect("plot estimates always retain convolution rows"),
                bias_ms,
            ),
        }))
    } else {
        if let Some(s) = stream {
            (s.emit)(BiasStreamEvent::Done(conv_stats.estimate));
        }
        Ok(BiasResult::Estimate(conv_stats.estimate))
    }
}

fn build_setup(audio_len: usize, sample_rate_hz: u32, cfg: &BiasCfg) -> Result<Setup, String> {
    if sample_rate_hz == 0 {
        return Err("sample rate is zero".to_string());
    }
    let nperseg = (f64::from(sample_rate_hz) * cfg.window_ms * 1e-3).floor() as usize;
    let nstep = ((f64::from(sample_rate_hz) * cfg.step_ms * 1e-3).floor() as usize).max(1);
    if nperseg < 8 {
        return Err("spectrogram window is too small".to_string());
    }
    if audio_len <= nperseg {
        return Err("audio too short for spectrogram window".to_string());
    }
    let actual_step_sec = nstep as f64 / f64::from(sample_rate_hz);
    let fp_size = 2 * (py_round(cfg.fingerprint_ms * 1e-3 / actual_step_sec) as usize);
    if fp_size < 8 {
        return Err("fingerprint size is too small".to_string());
    }
    let n_freq_taps = 1 + nperseg / 2;
    let n_time_taps = ((audio_len - nperseg) as f64 / nstep as f64).ceil() as isize;
    let window_size = nperseg as f64 / nstep as f64;
    let spectrogram_offset = (0.5_f64).sqrt() * window_size;
    Ok(Setup {
        nperseg,
        nstep,
        fp_size,
        n_freq_taps,
        n_time_taps,
        actual_step_sec,
        spectrogram_offset,
    })
}

fn emit_stream_init(
    stream: &mut StreamSink<'_>,
    sample_rate_hz: u32,
    setup: Setup,
    kernel_target: KernelTarget,
    planned_beats: usize,
) {
    let hz_step = f64::from(sample_rate_hz) / setup.nperseg as f64;
    let freqs_khz = (0..setup.n_freq_taps)
        .map(|i| i as f64 * hz_step * 1e-3)
        .collect::<Vec<_>>();
    (stream.emit)(BiasStreamEvent::Init(BiasStreamInit {
        sample_rate_hz,
        cols: setup.fp_size,
        freq_rows: setup.n_freq_taps,
        planned_beats,
        kernel_target,
        times_ms: fingerprint_times_ms(setup.fp_size, setup.actual_step_sec),
        freqs_khz,
        orientation: stream.cfg.orientation,
    }));
}

fn count_stream_beats(
    audio_len: usize,
    setup: Setup,
    windows: &[BeatWindow],
    use_full_spectrogram: bool,
) -> usize {
    if use_full_spectrogram {
        let full_cols = 1 + (audio_len - setup.nperseg) / setup.nstep;
        return windows
            .iter()
            .filter(|w| {
                window_matches_legacy_rules(
                    audio_len,
                    setup,
                    w.t_s,
                    w.t_f,
                    setup.fp_size,
                    full_cols,
                )
            })
            .count();
    }
    windows
        .iter()
        .filter(|w| {
            let sample_s = w.t_s.saturating_mul(setup.nstep);
            let sample_f = (w.t_f.saturating_mul(setup.nstep) + setup.nperseg.saturating_sub(1))
                .min(audio_len);
            sample_f > sample_s + setup.nperseg
        })
        .count()
}

fn beat_windows_from_fn<'a, F>(
    audio_len: usize,
    sample_rate_hz: u32,
    cfg: &BiasCfg,
    setup: Setup,
    windows: &'a mut Vec<BeatWindow>,
    mut beat_time_fn: F,
) -> BeatWindows<'a>
where
    F: FnMut(usize) -> f64,
{
    let audio_duration_sec =
        ((audio_len as f64 / f64::from(sample_rate_hz)) * 1000.0).floor() * 1e-3;
    let min_sep_sec = cfg.fingerprint_ms * 1e-3;
    // Reserve for a typical two beats per second, including the endpoints.
    windows.clear();
    windows.reserve(((audio_duration_sec * 2.0) as usize).min(199998) + 2);
    let mut skips = BiasTraceSkips::default();
    let mut t_last = f64::NEG_INFINITY;
    let mut beat = 0usize;
    while beat < 200_000 {
        let beat_i = beat;
        let t = beat_time_fn(beat_i);
        beat += 1;
        if !t.is_finite() {
            break;
        }
        if t < 0.0 {
            skips.too_early += 1;
            continue;
        }
        if t > audio_duration_sec {
            skips.too_late += 1;
            break;
        }
        if t - t_last < min_sep_sec {
            skips.too_soon += 1;
            continue;
        }
        t_last = t;
        if let Some(w) = beat_time_to_window_taps(beat_i, t, setup) {
            windows.push(w);
        } else {
            skips.short_window += 1;
        }
    }
    BeatWindows {
        windows,
        skips,
        beats_scanned: beat,
    }
}

fn beat_time_to_window_taps(beat_index: usize, beat_time: f64, setup: Setup) -> Option<BeatWindow> {
    let half = setup.fp_size as f64 * 0.5;
    let t_s = py_round(beat_time / setup.actual_step_sec - setup.spectrogram_offset - half);
    let t_f = py_round(beat_time / setup.actual_step_sec - setup.spectrogram_offset + half);
    let start = t_s.max(0);
    let end = t_f.min(setup.n_time_taps);
    if end - start != setup.fp_size as isize {
        None
    } else {
        Some(BeatWindow {
            beat_index,
            beat_time_sec: beat_time,
            t_s_raw: t_s,
            t_f_raw: t_f,
            t_s: start as usize,
            t_f: end as usize,
        })
    }
}

struct SpectrogramCtx {
    fft: Spectrum,
    window: Vec<f64>,
    weights: Vec<f64>,
    /// Only used by full spectrograms.
    out: Vec<f64>,
}

impl SpectrogramCtx {
    fn new(sample_rate_hz: u32, nperseg: usize) -> Self {
        Self {
            fft: Spectrum::new(nperseg),
            window: hann_periodic(nperseg),
            weights: frequency_weights(sample_rate_hz, nperseg, 1 + nperseg / 2),
            out: Vec::new(),
        }
    }
}

/// Fill the digest with one row per usable beat and return their number.
/// The accumulator is left empty unless it is requested.
#[allow(clippy::too_many_arguments)]
fn build_fingerprints(
    audio_mono: &[f32],
    setup: Setup,
    use_full_spectrogram: bool,
    windows: &[BeatWindow],
    keep_accumulator: bool,
    sp: &mut SpectrogramCtx,
    acc: &mut Vec<f64>,
    digest: &mut Vec<f64>,
    trace: Option<&mut TraceCollector>,
    stream: Option<&mut StreamSink<'_>>,
) -> Result<usize, String> {
    acc.clear();
    if keep_accumulator {
        acc.resize(setup.n_freq_taps * setup.fp_size, 0.0);
    }
    digest.clear();
    digest.reserve_exact(windows.len() * setup.fp_size);
    let build = if use_full_spectrogram {
        build_fingerprints_full
    } else {
        build_fingerprints_legacy
    };
    build(audio_mono, setup, windows, sp, acc, digest, trace, stream)
}

fn should_use_full_spectrogram(audio_len: usize, setup: Setup, windows: usize) -> bool {
    if audio_len < setup.nperseg {
        return false;
    }
    let full_cols = 1 + (audio_len - setup.nperseg) / setup.nstep;
    let legacy_cols = windows.saturating_mul(setup.fp_size);
    if full_cols > legacy_cols {
        return false;
    }
    let Some(full_cells) = setup.n_freq_taps.checked_mul(full_cols) else {
        return false;
    };
    let Some(full_bytes) = full_cells.checked_mul(std::mem::size_of::<f64>()) else {
        return false;
    };
    full_bytes <= FULL_SPEC_MAX_BYTES
}

#[allow(clippy::too_many_arguments)]
fn build_fingerprints_full(
    audio_mono: &[f32],
    setup: Setup,
    windows: &[BeatWindow],
    sp: &mut SpectrogramCtx,
    acc: &mut [f64],
    digest: &mut Vec<f64>,
    mut trace: Option<&mut TraceCollector>,
    mut stream: Option<&mut StreamSink<'_>>,
) -> Result<usize, String> {
    let rows = setup.n_freq_taps;
    let cols = setup.fp_size;
    let Some(full_cols) =
        spectrogram_log_full_into(audio_mono, setup.nperseg, setup.nstep, rows, sp)
    else {
        return Err("audio too short for full spectrogram".to_string());
    };
    let mut beats = 0usize;
    for w in windows {
        if !window_matches_legacy_rules(audio_mono.len(), setup, w.t_s, w.t_f, cols, full_cols) {
            continue;
        }
        let mut freq_delta = new_freq_delta(stream.as_deref(), rows * cols);
        let start = digest.len();
        digest.resize(start + cols, 0.0);
        let digest_row = &mut digest[start..];
        apply_window_weighting(
            &sp.out,
            &sp.weights,
            cols,
            full_cols,
            w.t_s,
            acc,
            digest_row,
            freq_delta.as_deref_mut(),
        );
        report_beat(
            w,
            beats,
            digest_row,
            freq_delta,
            setup,
            trace.as_deref_mut(),
            stream.as_deref_mut(),
        );
        beats += 1;
    }
    if beats == 0 {
        Err("no valid beat snippets for spectrogram digest".to_string())
    } else {
        Ok(beats)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fingerprints_legacy(
    audio_mono: &[f32],
    setup: Setup,
    windows: &[BeatWindow],
    sp: &mut SpectrogramCtx,
    acc: &mut [f64],
    digest: &mut Vec<f64>,
    mut trace: Option<&mut TraceCollector>,
    mut stream: Option<&mut StreamSink<'_>>,
) -> Result<usize, String> {
    let cols = setup.fp_size;
    let mut beats = 0usize;
    for w in windows {
        let sample_s = w.t_s.saturating_mul(setup.nstep);
        let sample_f = (w.t_f.saturating_mul(setup.nstep) + setup.nperseg.saturating_sub(1))
            .min(audio_mono.len());
        if sample_f <= sample_s + setup.nperseg {
            continue;
        }
        let samples = &audio_mono[sample_s..sample_f];
        if 1 + (samples.len() - setup.nperseg) / setup.nstep != cols {
            continue;
        }
        let mut freq_delta = new_freq_delta(stream.as_deref(), setup.n_freq_taps * cols);
        let start = digest.len();
        digest.resize(start + cols, 0.0);
        let digest_row = &mut digest[start..];
        sp.fft.compute(
            samples,
            &sp.window,
            setup.nstep,
            cols,
            Output::Digest {
                weights: &sp.weights,
                digest: digest_row,
                acc,
                delta: freq_delta.as_deref_mut().unwrap_or_default(),
            },
        );
        report_beat(
            w,
            beats,
            digest_row,
            freq_delta,
            setup,
            trace.as_deref_mut(),
            stream.as_deref_mut(),
        );
        beats += 1;
    }
    if beats == 0 {
        Err("no valid beat snippets for spectrogram digest".to_string())
    } else {
        Ok(beats)
    }
}

fn new_freq_delta(stream: Option<&StreamSink<'_>>, len: usize) -> Option<Vec<f64>> {
    stream
        .is_some_and(|s| s.cfg.emit_freq_delta)
        .then(|| vec![0.0; len])
}

fn report_beat(
    w: &BeatWindow,
    beat_seq: usize,
    digest_row: &[f64],
    freq_delta: Option<Vec<f64>>,
    setup: Setup,
    trace: Option<&mut TraceCollector>,
    stream: Option<&mut StreamSink<'_>>,
) {
    if let Some(rec) = trace {
        rec.push_beat(beat_trace(w, digest_row, setup.actual_step_sec));
    }
    if let Some(sink) = stream {
        (sink.emit)(BiasStreamEvent::Beat(BiasStreamBeat {
            beat_seq,
            beat_index: w.beat_index,
            beat_time_s: w.beat_time_sec,
            digest_row: digest_row.to_vec(),
            freq_delta,
        }));
    }
}

fn spectrogram_log_full_into(
    samples: &[f32],
    nperseg: usize,
    nstep: usize,
    rows: usize,
    sp: &mut SpectrogramCtx,
) -> Option<usize> {
    if samples.len() < nperseg {
        return None;
    }
    let cols = 1 + (samples.len() - nperseg) / nstep;
    if sp.out.len() != rows * cols {
        sp.out.resize(rows * cols, 0.0);
    }
    sp.fft.compute(
        samples,
        &sp.window,
        nstep,
        cols,
        Output::Spectrogram(&mut sp.out),
    );
    Some(cols)
}

fn window_matches_legacy_rules(
    audio_len: usize,
    setup: Setup,
    t_s: usize,
    t_f: usize,
    cols: usize,
    full_cols: usize,
) -> bool {
    let sample_s = t_s.saturating_mul(setup.nstep);
    let sample_f =
        (t_f.saturating_mul(setup.nstep) + setup.nperseg.saturating_sub(1)).min(audio_len);
    if sample_f <= sample_s + setup.nperseg {
        return false;
    }
    let local_cols = 1 + (sample_f - sample_s - setup.nperseg) / setup.nstep;
    local_cols == cols && t_s.checked_add(cols).is_some_and(|end| end <= full_cols)
}

/// Add the weighted window to the accumulator, if there is one, and to the
/// digest in row order. Whole rows vectorize across the time columns.
#[allow(clippy::too_many_arguments)]
fn apply_window_weighting(
    full_log_spec: &[f64],
    weights: &[f64],
    cols: usize,
    full_cols: usize,
    start_col: usize,
    acc: &mut [f64],
    digest_row: &mut [f64],
    mut beat_delta: Option<&mut [f64]>,
) {
    let rows = weights.iter().zip(full_log_spec.chunks_exact(full_cols));
    for (r, (&weight, src)) in rows.enumerate() {
        let src = &src[start_col..start_col + cols];
        let row = r * cols..(r + 1) * cols;
        for (dst, &v) in digest_row.iter_mut().zip(src) {
            *dst += v * weight;
        }
        if !acc.is_empty() {
            for (dst, &v) in acc[row.clone()].iter_mut().zip(src) {
                *dst += v * weight;
            }
        }
        if let Some(delta) = beat_delta.as_deref_mut() {
            for (dst, &v) in delta[row].iter_mut().zip(src) {
                *dst = v * weight;
            }
        }
    }
}

fn beat_trace(window: &BeatWindow, digest_row: &[f64], actual_step_sec: f64) -> BiasTraceBeat {
    let peak_idx = argmax(digest_row);
    let digest_mean = digest_row.iter().sum::<f64>() / digest_row.len() as f64;
    let digest_var = digest_row
        .iter()
        .map(|v| {
            let d = *v - digest_mean;
            d * d
        })
        .sum::<f64>()
        / digest_row.len() as f64;
    BiasTraceBeat {
        beat_index: window.beat_index,
        beat_time_s: window.beat_time_sec,
        window_time_idx_raw_start: window.t_s_raw,
        window_time_idx_raw_end: window.t_f_raw,
        window_time_idx_start: window.t_s,
        window_time_idx_end: window.t_f,
        digest_min: digest_row.iter().copied().fold(f64::INFINITY, f64::min),
        digest_max: digest_row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        digest_mean,
        digest_std: digest_var.sqrt(),
        digest_peak_idx: peak_idx,
        digest_peak_ms: fingerprint_time_ms(peak_idx, digest_row.len(), actual_step_sec),
    }
}

fn frequency_weights(sample_rate_hz: u32, nperseg: usize, rows: usize) -> Vec<f64> {
    let step = f64::from(sample_rate_hz) / nperseg as f64;
    (0..rows)
        .map(|r| {
            let f = r as f64 * step;
            f * (-f / FREQ_EMPHASIS).exp()
        })
        .collect()
}

fn hann_periodic(n: usize) -> Vec<f64> {
    let n_f = n as f64;
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n_f).cos())
        .collect()
}

fn make_kernel(kind: BiasKernel) -> [f64; 25] {
    let row = if kind == BiasKernel::Loudest {
        [1.0, 3.0, 10.0, 3.0, 1.0]
    } else {
        [1.0, 1.0, 0.0, -1.0, -1.0]
    };
    let mut k = [0.0; 25];
    for r in 0..5 {
        for c in 0..5 {
            k[r * 5 + c] = row[c];
        }
    }
    k
}

fn convolve_wrap_5x5(input: &[f64], rows: usize, cols: usize, kernel: &[f64; 25]) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for (r, out) in out.chunks_exact_mut(cols).enumerate() {
        convolve_row(input, r, rows, kernel, out);
    }
    out
}

/// The column sums of convolve_wrap_5x5.
fn convolve_wrap_5x5_flat(
    input: &[f64],
    rows: usize,
    cols: usize,
    kernel: &[f64; 25],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(cols, 0.0);
    for r in 0..rows {
        convolve_row(input, r, rows, kernel, out);
    }
}

/// Add row r of the convolution to `out`.
fn convolve_row(input: &[f64], r: usize, rows: usize, kernel: &[f64; 25], out: &mut [f64]) {
    const LANES: usize = 8;
    let cols = out.len();
    let src = wrap_5(r, rows).map(|r| &input[r * cols..(r + 1) * cols]);
    // scipy.signal.convolve2d uses true convolution (kernel flipped), not
    // correlation. Away from the edges, adjacent columns run in lanes that
    // each keep the order of the scalar sum.
    let mut c = 2;
    while c + LANES + 2 <= cols {
        let mut sum = [0.0; LANES];
        for (src, kernel) in src.iter().zip(kernel.as_chunks::<5>().0) {
            let src: &[f64; LANES + 4] = src[c - 2..].first_chunk().unwrap();
            for (kc, k) in kernel.iter().enumerate() {
                for (i, sum) in sum.iter_mut().enumerate() {
                    *sum += src[i + 4 - kc] * k;
                }
            }
        }
        for (out, sum) in out[c..].iter_mut().zip(sum) {
            *out += sum;
        }
        c += LANES;
    }
    for c in (0..2.min(cols)).chain(c.min(cols)..cols) {
        let cc = wrap_5(c, cols);
        let mut sum = 0.0;
        for (src, kernel) in src.iter().zip(kernel.as_chunks::<5>().0) {
            for (&c, k) in cc.iter().zip(kernel) {
                sum += src[c] * k;
            }
        }
        out[c] += sum;
    }
}

fn wrap_5(center: usize, len: usize) -> [usize; 5] {
    let plus_1 = if center + 1 == len { 0 } else { center + 1 };
    let plus_2 = if plus_1 + 1 == len { 0 } else { plus_1 + 1 };
    let minus_1 = if center == 0 { len - 1 } else { center - 1 };
    let minus_2 = if minus_1 == 0 { len - 1 } else { minus_1 - 1 };
    [plus_2, plus_1, center, minus_1, minus_2]
}

fn flatten_columns_sum(matrix: &[f64], cols: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(cols, 0.0);
    for row in matrix.chunks_exact(cols) {
        for (out, v) in out.iter_mut().zip(row) {
            *out += v;
        }
    }
}

const EDGE_DISCARD: usize = 2;

fn estimate_from_convolution(
    post_kernel_flat: &[f64],
    actual_step_sec: f64,
    magic_offset_ms: f64,
    want_trace: bool,
    v_clip: &mut Vec<f64>,
    sorted: &mut Vec<f64>,
) -> Result<ConvStats, String> {
    let cols = post_kernel_flat.len();
    if cols <= EDGE_DISCARD * 2 {
        return Err("convolution output too small for edge discard".to_string());
    }
    let clip = &post_kernel_flat[EDGE_DISCARD..cols - EDGE_DISCARD];
    normalize_0_1(clip, v_clip);
    sorted.clear();
    sorted.extend_from_slice(v_clip);
    sorted.sort_unstable_by(f64::total_cmp);
    let v20 = percentile_sorted(sorted, 20.0);
    let v80 = percentile_sorted(sorted, 80.0);
    let conv_quint = v80 - v20;
    let i_max = stabilized_peak_index(clip, argmax(clip), conv_quint);
    let clip_time_ms = |i: usize| fingerprint_time_ms(i + EDGE_DISCARD, cols, actual_step_sec);
    let t_peak = clip_time_ms(i_max);
    let bias_ms = t_peak + magic_offset_ms;
    let v_std = stdev_population(v_clip);
    let v_median = percentile_sorted(sorted, 50.0);
    let v_max = v_clip[i_max];

    let mut total = 0.0;
    for (i, &v) in v_clip.iter().enumerate() {
        let rival = rivaling_strength(v, v_median, v_max);
        let close = ((clip_time_ms(i) - t_peak).abs() - NEARNESS_OFFSET).max(0.0) / NEARNESS_SCALAR;
        total += rival.powi(4) * close.powf(1.5);
    }
    let total_max_influence = total / v_clip.len() as f64;
    let confidence =
        (((1.0 - total_max_influence.powf(0.2)) / THEORETICAL_UPPER).min(1.0)).clamp(0.0, 1.0);
    let estimate = BiasEstimate {
        bias_ms,
        confidence,
        conv_quint,
        conv_stdev: v_std,
    };
    let trace = want_trace.then(|| {
        let mut peak_idx = (0..clip.len()).collect::<Vec<_>>();
        peak_idx.sort_by(|a, b| clip[*b].total_cmp(&clip[*a]));
        peak_idx.truncate(12);
        let convolution = BiasTraceConv {
            edge_discard: EDGE_DISCARD,
            clip_min: clip.iter().copied().fold(f64::INFINITY, f64::min),
            clip_max: clip.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            clip_mean: clip.iter().sum::<f64>() / clip.len() as f64,
            clip_std: stdev_population(clip),
            top_peaks: peak_idx
                .into_iter()
                .map(|i| BiasTracePeak {
                    clip_index: i,
                    full_index: i + EDGE_DISCARD,
                    time_ms: clip_time_ms(i),
                    value: clip[i],
                })
                .collect(),
        };
        let result = BiasTraceResult {
            bias_ms,
            confidence,
            conv_quint,
            conv_stdev: v_std,
            i_max,
            v_median,
            v_max,
            v20,
            v80,
            total_max_influence,
        };
        (convolution, result)
    });
    Ok(ConvStats { estimate, trace })
}

#[allow(clippy::too_many_arguments)]
fn build_plot_data(
    sample_rate_hz: u32,
    setup: Setup,
    post_target: KernelTarget,
    matrices: Matrices,
    beats: usize,
    post_kernel: Vec<f64>,
    bias_ms: f64,
) -> BiasPlotData {
    let hz_step = f64::from(sample_rate_hz) / setup.nperseg as f64;
    let freqs_khz = (0..setup.n_freq_taps)
        .map(|i| i as f64 * hz_step * 1e-3)
        .collect::<Vec<_>>();
    let beat_indices = (0..beats).map(|i| i as f64).collect::<Vec<_>>();
    let post_rows = if post_target == KernelTarget::Accumulator {
        setup.n_freq_taps
    } else {
        beats
    };
    BiasPlotData {
        freq_rows: setup.n_freq_taps,
        digest_rows: beats,
        cols: setup.fp_size,
        post_rows,
        post_target,
        freq_domain: matrices.acc,
        beat_digest: matrices.digest,
        post_kernel,
        convolution: matrices.flat,
        times_ms: fingerprint_times_ms(setup.fp_size, setup.actual_step_sec),
        freqs_khz,
        beat_indices,
        bias_ms,
        edge_discard: EDGE_DISCARD,
    }
}

#[inline]
fn fingerprint_time_ms(col: usize, cols: usize, actual_step_sec: f64) -> f64 {
    let half = (cols / 2) as isize;
    let step_ms = actual_step_sec * 1e3;
    (col as isize - half) as f64 * step_ms
}

fn fingerprint_times_ms(cols: usize, actual_step_sec: f64) -> Vec<f64> {
    (0..cols)
        .map(|i| fingerprint_time_ms(i, cols, actual_step_sec))
        .collect()
}

#[inline]
fn py_round(v: f64) -> isize {
    v.round_ties_even() as isize
}

fn argmax(values: &[f64]) -> usize {
    let mut idx = 0usize;
    let mut best = f64::NEG_INFINITY;
    for (i, v) in values.iter().enumerate() {
        if *v > best {
            best = *v;
            idx = i;
        }
    }
    idx
}

fn stabilized_peak_index(values: &[f64], i_max: usize, conv_quint: f64) -> usize {
    if conv_quint > PEAK_STABILIZE_QUINT_MAX {
        return i_max;
    }
    let peak = values[i_max];
    if !peak.is_finite() {
        return i_max;
    }
    let floor = peak * (1.0 - PEAK_STABILIZE_REL_EPS);
    let mut pick = i_max;
    let end = values
        .len()
        .min(i_max.saturating_add(PEAK_STABILIZE_MAX_SHIFT + 1));
    for (j, v) in values.iter().enumerate().take(end).skip(i_max + 1) {
        if *v >= floor {
            pick = j;
        }
    }
    pick
}

fn normalize_0_1(values: &[f64], out: &mut Vec<f64>) {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for v in values {
        min = min.min(*v);
        max = max.max(*v);
    }
    let range = max - min;
    out.clear();
    if range.abs() < 1e-12 {
        out.resize(values.len(), 0.0);
    } else {
        out.extend(values.iter().map(|v| (v - min) / range));
    }
}

#[cfg(test)]
fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    percentile_sorted(&s, p)
}
fn percentile_sorted(s: &[f64], p: f64) -> f64 {
    if s.len() == 1 {
        return s[0];
    }
    let rank = (p / 100.0) * (s.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        s[lo]
    } else {
        let frac = rank - lo as f64;
        s[lo] * (1.0 - frac) + s[hi] * frac
    }
}

fn stdev_population(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64;
    var.sqrt()
}

fn rivaling_strength(value: f64, median: f64, vmax: f64) -> f64 {
    let denom = vmax - median;
    if denom.abs() < 1e-12 {
        0.0
    } else {
        ((value - median) / denom).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BeatWindow, BiasCfg, BiasRuntime, BiasStreamCfg, BiasStreamEvent, Setup, SpectrogramCtx,
        StreamSink, build_fingerprints, build_setup, convolve_wrap_5x5, convolve_wrap_5x5_flat,
        estimate_bias_with_beat_fn, estimate_bias_with_beat_fn_reuse, estimate_bias_with_setup,
        flatten_columns_sum, make_kernel, percentile,
    };
    use crate::model::{BiasKernel, KernelTarget};

    fn bias_cfg() -> BiasCfg {
        BiasCfg {
            fingerprint_ms: 50.0,
            window_ms: 10.0,
            step_ms: 0.2,
            magic_offset_ms: 0.0,
            kernel_target: KernelTarget::Digest,
            kernel_type: BiasKernel::Rising,
            _full_spectrogram: false,
        }
    }

    #[test]
    fn percentile_linear_interp_matches_expected() {
        let v = [0.0, 10.0, 20.0, 30.0];
        assert!((percentile(&v, 50.0) - 15.0).abs() < 1e-12);
        assert!((percentile(&v, 20.0) - 6.0).abs() < 1e-12);
        assert!((percentile(&v, 80.0) - 24.0).abs() < 1e-12);
    }

    #[test]
    fn kernels_have_expected_center_column_polarity() {
        let rising = make_kernel(BiasKernel::Rising);
        let loud = make_kernel(BiasKernel::Loudest);
        assert_eq!(rising[2], 0.0);
        assert!(rising[0] > rising[4]);
        assert_eq!(loud[2], 10.0);
    }

    #[test]
    fn wrapped_convolution_matches_direct_indexing() {
        for (rows, cols) in [(1, 8), (2, 9), (7, 11), (3, 12), (4, 13), (6, 21), (5, 42)] {
            let input = (0..rows * cols)
                .map(|i| ((i * 17 + 3) % 29) as f64 * 0.125)
                .collect::<Vec<_>>();
            let kernel = make_kernel(BiasKernel::Rising);
            let mut expected = vec![0.0; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let mut sum = 0.0;
                    for kr in 0..5 {
                        for kc in 0..5 {
                            let rr =
                                (r as isize - kr as isize + 2).rem_euclid(rows as isize) as usize;
                            let cc =
                                (c as isize - kc as isize + 2).rem_euclid(cols as isize) as usize;
                            sum += input[rr * cols + cc] * kernel[kr * 5 + kc];
                        }
                    }
                    expected[r * cols + c] = sum;
                }
            }
            let actual = convolve_wrap_5x5(&input, rows, cols, &kernel);
            assert_eq!(actual, expected);
            let (mut flat, mut summed) = (vec![7.0; 3], vec![7.0; 99]);
            convolve_wrap_5x5_flat(&input, rows, cols, &kernel, &mut flat);
            flatten_columns_sum(&expected, cols, &mut summed);
            assert_eq!(flat, summed);
        }
    }

    #[test]
    fn fft_runtime_reuse_matches_one_shot() {
        let sample_rate = 4_000u32;
        let len = (sample_rate as usize) * 4;
        let mut audio = Vec::with_capacity(len);
        for i in 0..len {
            let t = i as f32 * 0.01;
            audio.push((t.sin() * (t * 0.1).cos()) * 0.8);
        }
        let cfg = bias_cfg();
        let one_shot =
            estimate_bias_with_beat_fn(&audio, sample_rate, &cfg, |beat| beat as f64 * 0.25)
                .expect("one-shot estimate should succeed");
        let mut runtime = BiasRuntime::default();
        let first =
            estimate_bias_with_beat_fn_reuse(&audio, sample_rate, &cfg, &mut runtime, |beat| {
                beat as f64 * 0.25
            })
            .expect("first cached estimate should succeed");
        let second =
            estimate_bias_with_beat_fn_reuse(&audio, sample_rate, &cfg, &mut runtime, |beat| {
                beat as f64 * 0.25
            })
            .expect("second cached estimate should succeed");
        assert!((one_shot.bias_ms - first.bias_ms).abs() < 1e-12);
        assert!((one_shot.confidence - first.confidence).abs() < 1e-12);
        assert!((one_shot.conv_quint - first.conv_quint).abs() < 1e-12);
        assert!((one_shot.conv_stdev - first.conv_stdev).abs() < 1e-12);
        assert!((first.bias_ms - second.bias_ms).abs() < 1e-12);
        assert!((first.confidence - second.confidence).abs() < 1e-12);
        assert!((first.conv_quint - second.conv_quint).abs() < 1e-12);
        assert!((first.conv_stdev - second.conv_stdev).abs() < 1e-12);
    }

    #[test]
    fn full_spectrogram_matches_legacy_fingerprints() {
        let sample_rate = 8_000u32;
        let mut audio = Vec::with_capacity(400);
        for i in 0..400 {
            let t = i as f32 * 0.07;
            audio.push((t.sin() * 0.8) + (t * 0.5).cos() * 0.2);
        }
        let setup = Setup {
            nperseg: 32,
            nstep: 8,
            fp_size: 10,
            n_freq_taps: 17,
            n_time_taps: 0,
            actual_step_sec: 0.0,
            spectrogram_offset: 0.0,
        };
        let windows = vec![
            BeatWindow {
                beat_index: 0,
                beat_time_sec: 0.0,
                t_s_raw: 0,
                t_f_raw: 10,
                t_s: 0,
                t_f: 10,
            },
            BeatWindow {
                beat_index: 5,
                beat_time_sec: 0.0,
                t_s_raw: 5,
                t_f_raw: 15,
                t_s: 5,
                t_f: 15,
            },
            BeatWindow {
                beat_index: 9,
                beat_time_sec: 0.0,
                t_s_raw: 9,
                t_f_raw: 19,
                t_s: 9,
                t_f: 19,
            },
            BeatWindow {
                beat_index: 20,
                beat_time_sec: 0.0,
                t_s_raw: 20,
                t_f_raw: 30,
                t_s: 20,
                t_f: 30,
            },
        ];
        // Start from a used accumulator to check that it is cleared.
        let run = |full: bool, keep_accumulator: bool| {
            let mut sp = SpectrogramCtx::new(sample_rate, setup.nperseg);
            let (mut acc, mut digest) = (vec![1.0; 5], vec![1.0; 5]);
            let beats = build_fingerprints(
                &audio,
                setup,
                full,
                &windows,
                keep_accumulator,
                &mut sp,
                &mut acc,
                &mut digest,
                None,
                None,
            )
            .expect("fingerprint build should succeed");
            (acc, digest, beats)
        };
        let legacy = run(false, true);
        assert_eq!(legacy.0.len(), setup.n_freq_taps * setup.fp_size);
        assert_eq!(legacy.1.len(), legacy.2 * setup.fp_size);
        assert_eq!(run(true, true), legacy);
        for full in [false, true] {
            let digest_only = run(full, false);
            assert!(digest_only.0.is_empty());
            assert_eq!((digest_only.1, digest_only.2), (legacy.1.clone(), legacy.2));
        }
    }

    #[test]
    fn stream_emits_incremental_events() {
        let sample_rate = 4_000u32;
        let len = (sample_rate as usize) * 4;
        let mut audio = Vec::with_capacity(len);
        for i in 0..len {
            let t = i as f32 * 0.03;
            audio.push((t.sin() * (t * 0.25).cos()) * 0.7);
        }
        let cfg = bias_cfg();
        let setup = build_setup(audio.len(), sample_rate, &cfg).expect("setup should be valid");
        let mut runtime = BiasRuntime::default();
        let mut events = Vec::new();
        {
            let mut on_event = |ev| events.push(ev);
            let mut sink = StreamSink {
                cfg: BiasStreamCfg::default(),
                emit: &mut on_event,
            };
            let out = estimate_bias_with_setup(
                &audio,
                sample_rate,
                &cfg,
                setup,
                &mut runtime,
                None,
                true,
                Some(&mut sink),
                |beat| beat as f64 * 0.25,
            )
            .expect("streamed estimate should succeed")
            .into_plot()
            .expect("streamed estimate should include plot");
            assert!(out.plot.cols > 0);
        }
        assert!(matches!(events.first(), Some(BiasStreamEvent::Init(_))));
        assert!(events.iter().any(|e| matches!(e, BiasStreamEvent::Beat(_))));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, BiasStreamEvent::Convolution(_)))
        );
        assert!(matches!(events.last(), Some(BiasStreamEvent::Done(_))));
    }
}
