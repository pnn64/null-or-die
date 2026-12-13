pub use null_or_die_core::{BiasKernel, KernelTarget};

#[derive(Debug, Clone)]
pub struct AnalyzeParams {
    pub root_path: String,
    pub report_path: String,
    pub consider_null: bool,
    pub consider_p9ms: bool,
    pub tolerance: f64,
    pub confidence_limit: f64,
    pub fingerprint_ms: f64,
    pub window_ms: f64,
    pub step_ms: f64,
    pub magic_offset_ms: f64,
    pub kernel_target: KernelTarget,
    pub kernel_type: BiasKernel,
    pub full_spectrogram: bool,
    pub to_paradigm: Option<String>,
}
crate::json::json_fields!(
    AnalyzeParams,
    root_path,
    report_path,
    consider_null,
    consider_p9ms,
    tolerance,
    confidence_limit,
    fingerprint_ms,
    window_ms,
    step_ms,
    magic_offset_ms,
    kernel_target,
    kernel_type,
    full_spectrogram,
    to_paradigm
);

#[derive(Debug, Clone)]
pub struct ChartScan {
    pub chart_index: usize,
    pub steps_type: String,
    pub difficulty: String,
    pub description: String,
    pub music_tag: Option<String>,
    pub slot_null: String,
    pub slot_p9ms: String,
    pub chart_has_own_timing: bool,
    pub status: String,
    pub bias_ms: Option<f64>,
    pub confidence: Option<f64>,
    pub conv_quint: Option<f64>,
    pub conv_stdev: Option<f64>,
    pub paradigm: Option<String>,
}
crate::json::json_fields!(
    ChartScan,
    chart_index,
    steps_type,
    difficulty,
    description,
    music_tag,
    slot_null,
    slot_p9ms,
    chart_has_own_timing,
    status,
    bias_ms,
    confidence,
    conv_quint,
    conv_stdev,
    paradigm
);

#[derive(Debug, Clone)]
pub struct SimfileScan {
    pub simfile_path: String,
    pub simfile_rel: String,
    pub simfile_md5: String,
    pub extension: String,
    pub status: String,
    pub error: Option<String>,
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub artist: Option<String>,
    pub offset_seconds: Option<f64>,
    pub music_tag: Option<String>,
    pub charts: Vec<ChartScan>,
}
crate::json::json_fields!(
    SimfileScan,
    simfile_path,
    simfile_rel,
    simfile_md5,
    extension,
    status,
    error,
    title,
    subtitle,
    artist,
    offset_seconds,
    music_tag,
    charts
);

#[derive(Debug, Clone)]
pub struct AnalyzeReport {
    pub tool: String,
    pub version: String,
    pub mode: String,
    pub params: AnalyzeParams,
    pub simfile_count: usize,
    pub simfiles: Vec<SimfileScan>,
}
crate::json::json_fields!(
    AnalyzeReport,
    tool,
    version,
    mode,
    params,
    simfile_count,
    simfiles
);

#[derive(Debug, Clone)]
pub struct ParityCase {
    pub simfile_rel: String,
    pub simfile_md5: String,
    pub baseline_rel: Option<String>,
    pub status: String,
    pub error: Option<String>,
}
crate::json::json_fields!(
    ParityCase,
    simfile_rel,
    simfile_md5,
    baseline_rel,
    status,
    error
);

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub tool: String,
    pub version: String,
    pub mode: String,
    pub root_path: String,
    pub baseline_path: String,
    pub total_simfiles: usize,
    pub matched: usize,
    pub mismatched: usize,
    pub missing_baseline: usize,
    pub invalid_baseline: usize,
    pub read_errors: usize,
    pub cases: Vec<ParityCase>,
}
crate::json::json_fields!(
    ParityReport,
    tool,
    version,
    mode,
    root_path,
    baseline_path,
    total_simfiles,
    matched,
    mismatched,
    missing_baseline,
    invalid_baseline,
    read_errors,
    cases
);

#[derive(Debug, Clone)]
pub struct HarnessCase {
    pub simfile_rel: String,
    pub simfile_md5: String,
    pub baseline_rel: String,
    pub status: String,
    pub error: Option<String>,
}
crate::json::json_fields!(
    HarnessCase,
    simfile_rel,
    simfile_md5,
    baseline_rel,
    status,
    error
);

#[derive(Debug, Clone)]
pub struct HarnessReport {
    pub tool: String,
    pub version: String,
    pub mode: String,
    pub root_path: String,
    pub baseline_path: String,
    pub python_bin: String,
    pub source_root: Option<String>,
    pub scratch_path: String,
    pub total_simfiles: usize,
    pub written: usize,
    pub skipped_existing: usize,
    pub failed: usize,
    pub cases: Vec<HarnessCase>,
}
crate::json::json_fields!(
    HarnessReport,
    tool,
    version,
    mode,
    root_path,
    baseline_path,
    python_bin,
    source_root,
    scratch_path,
    total_simfiles,
    written,
    skipped_existing,
    failed,
    cases
);

#[derive(Debug, Clone)]
pub struct PlotReport {
    pub tool: String,
    pub version: String,
    pub input_json: String,
    pub output_png: String,
    pub width: u32,
    pub height: u32,
    pub span_ms: f64,
    pub bias_count: usize,
}
crate::json::json_fields!(
    PlotReport, tool, version, input_json, output_png, width, height, span_ms, bias_count
);
