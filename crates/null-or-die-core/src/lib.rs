mod bias;
mod compat;
mod fft;
#[cfg(target_arch = "x86_64")]
mod log2;
mod model;

pub use bias::{
    BiasCfg, BiasEstimate, BiasEstimateWithPlot, BiasPlotData, BiasRuntime, BiasStreamCfg,
    BiasStreamEvent, BiasTrace, BiasTraceBeat, BiasTraceCfg, BiasTraceConv, BiasTraceLoop,
    BiasTracePeak, BiasTraceResult, BiasTraceSetup, BiasTraceSkips, GraphOrientation,
    estimate_bias_with_beat_fn, estimate_bias_with_beat_fn_plot_reuse,
    estimate_bias_with_beat_fn_reuse, estimate_bias_with_beat_fn_stream_reuse,
    estimate_bias_with_beat_fn_trace_reuse,
};
pub use compat::{guess_paradigm, slot_abbreviation, slot_expansion};
pub use model::{BiasKernel, KernelTarget};
