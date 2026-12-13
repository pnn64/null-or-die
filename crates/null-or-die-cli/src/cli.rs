use std::path::PathBuf;
use std::{env, ffi::OsString};

use std::ffi::OsStr;

#[derive(Debug)]
pub struct Cli {
    pub command: Command,
}

impl Cli {
    pub fn parse_with_compat() -> Result<Self, String> {
        let argv = rewrite_legacy_args(env::args_os().collect())?;
        Self::try_parse_from(argv)
    }
}

#[derive(Debug)]
pub enum Command {
    Analyze(AnalyzeCmd),
    Parity(ParityCmd),
    Harness(HarnessCmd),
    Bench(BenchCmd),
    Plot(PlotCmd),
}

#[derive(Debug)]
pub struct AnalyzeCmd {
    pub root_path: PathBuf,
    pub plot: bool,
    pub report_path: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub to_paradigm: Option<String>,
    pub consider_null: bool,
    pub consider_p9ms: bool,
    pub tolerance: f64,
    pub confidence_limit: f64,
    pub fingerprint_ms: f64,
    pub window_ms: f64,
    pub step_ms: f64,
    pub magic_offset_ms: f64,
    pub kernel_target: String,
    pub kernel_type: String,
    pub full_spectrogram: bool,
}

#[derive(Debug)]
pub struct ParityCmd {
    pub root_path: PathBuf,
    pub baseline_path: PathBuf,
    pub output: Option<PathBuf>,
    pub fail_on_missing: bool,
    pub fail_on_mismatch: bool,
    pub bias_only: bool,
}

#[derive(Debug)]
pub struct HarnessCmd {
    pub root_path: PathBuf,
    pub baseline_path: PathBuf,
    pub output: Option<PathBuf>,
    pub python_bin: String,
    pub source_root: Option<PathBuf>,
    pub scratch_path: Option<PathBuf>,
    pub keep_scratch: bool,
    pub overwrite: bool,
    pub zstd_level: i32,
    pub consider_null: bool,
    pub consider_p9ms: bool,
    pub tolerance: f64,
    pub fingerprint_ms: f64,
    pub window_ms: f64,
    pub step_ms: f64,
    pub magic_offset_ms: f64,
    pub kernel_target: String,
    pub kernel_type: String,
    pub full_spectrogram: bool,
}

#[derive(Debug)]
pub struct PlotCmd {
    pub input_json: PathBuf,
    pub output_png: PathBuf,
    pub width: u32,
    pub height: u32,
    pub span_ms: f64,
}

#[derive(Debug)]
pub struct BenchCmd {
    pub simfile_path: PathBuf,
    pub iterations: usize,
    pub warmup: usize,
    pub output: Option<PathBuf>,
    pub fingerprint_ms: f64,
    pub window_ms: f64,
    pub step_ms: f64,
    pub magic_offset_ms: f64,
    pub kernel_target: String,
    pub kernel_type: String,
    pub full_spectrogram: bool,
}

const FOOTER: &str = "\n\nFor more information, try '--help'.\n";
struct OptionSpec {
    name: &'static str,
    short: char,
    value: &'static str,
    default: &'static str,
}
impl OptionSpec {
    fn label(&self) -> String {
        if self.value.is_empty() {
            format!("--{}", self.name)
        } else {
            format!("--{} <{}>", self.name, self.value)
        }
    }
}
// Keep the command line's Jaro similarity threshold for typo suggestions.
// All candidate option and subcommand names are short ASCII strings.
fn suggestion<'a>(input: &str, names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut best = None;
    let mut score = 0.7;
    for name in names {
        let bytes = name.as_bytes();
        let radius = (input.len().max(name.len()) / 2).saturating_sub(1);
        let mut matched = [false; 32];
        let mut ordered = [0; 32];
        let mut count = 0;
        for (i, ch) in input.bytes().enumerate() {
            let range = i.saturating_sub(radius)..(i + radius + 1).min(bytes.len());
            if let Some(j) = range.into_iter().find(|&j| !matched[j] && ch == bytes[j]) {
                matched[j] = true;
                ordered[count] = ch;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let transposed = bytes
            .iter()
            .enumerate()
            .filter(|(i, _)| matched[*i])
            .map(|(_, b)| *b)
            .zip(ordered)
            .filter(|(a, b)| a != b)
            .count()
            / 2;
        let n = count as f64;
        let similarity =
            (n / input.len() as f64 + n / name.len() as f64 + (n - transposed as f64) / n) / 3.;
        if similarity > score {
            best = Some(name);
            score = similarity;
        }
    }
    best
}

fn spec(name: &str) -> OptionSpec {
    let (name, short, value, default) = match name {
        "help" => ("help", 'h', "", ""),
        "plot" => ("plot", ' ', "", ""),
        "report-path" => ("report-path", 'r', "REPORT_PATH", ""),
        "output" => ("output", 'o', "OUTPUT", ""),
        "to-paradigm" => ("to-paradigm", ' ', "TO_PARADIGM", ""),
        "consider-null" => ("consider-null", ' ', "", ""),
        "consider-p9ms" => ("consider-p9ms", ' ', "", ""),
        "tolerance" => ("tolerance", 't', "TOLERANCE", "4"),
        "confidence" => ("confidence", 'c', "CONFIDENCE_LIMIT", "0.8"),
        "fingerprint" => ("fingerprint", 'f', "FINGERPRINT_MS", "50"),
        "window" => ("window", 'w', "WINDOW_MS", "10"),
        "step" => ("step", 's', "STEP_MS", "0.2"),
        "magic-offset" => ("magic-offset", ' ', "MAGIC_OFFSET_MS", "0"),
        "kernel-target" => ("kernel-target", ' ', "KERNEL_TARGET", "digest"),
        "kernel-type" => ("kernel-type", ' ', "KERNEL_TYPE", "rising"),
        "full-spectrogram" => ("full-spectrogram", ' ', "", ""),
        "baseline" => ("baseline", 'b', "BASELINE_PATH", ""),
        "fail-on-missing" => ("fail-on-missing", ' ', "", ""),
        "fail-on-mismatch" => ("fail-on-mismatch", ' ', "", ""),
        "bias-only" => ("bias-only", ' ', "", ""),
        "python" => ("python", ' ', "PYTHON_BIN", "python3"),
        "source-root" => ("source-root", ' ', "SOURCE_ROOT", ""),
        "scratch" => ("scratch", ' ', "SCRATCH_PATH", ""),
        "keep-scratch" => ("keep-scratch", ' ', "", ""),
        "overwrite" => ("overwrite", ' ', "", ""),
        "zstd-level" => ("zstd-level", ' ', "ZSTD_LEVEL", "19"),
        "width" => ("width", ' ', "WIDTH", "1024"),
        "height" => ("height", ' ', "HEIGHT", "256"),
        "span-ms" => ("span-ms", ' ', "SPAN_MS", "50"),
        "iterations" => ("iterations", 'n', "ITERATIONS", "20"),
        "warmup" => ("warmup", ' ', "WARMUP", "3"),
        _ => unreachable!(),
    };
    OptionSpec {
        name,
        short,
        value,
        default,
    }
}

struct Args<'a> {
    options: Vec<(&'static str, &'a OsStr)>,
}
impl<'a> Args<'a> {
    fn get(&self, key: &str) -> Option<&'a OsStr> {
        self.options.iter().find(|x| x.0 == key).map(|x| x.1)
    }
    fn has(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
    fn path(&self, key: &str) -> Option<PathBuf> {
        self.get(key).map(PathBuf::from)
    }
    fn text(&self, key: &str) -> Result<Option<&'a str>, String> {
        self.get(key)
            .map(|v| {
                v.to_str().ok_or_else(|| {
                    format!("error: invalid UTF-8 was detected in one or more arguments{FOOTER}")
                })
            })
            .transpose()
    }
    fn value(&self, key: &str) -> Result<&'a str, String> {
        Ok(self.text(key)?.unwrap_or(spec(key).default))
    }
    fn number<T: std::str::FromStr>(&self, key: &str) -> Result<T, String>
    where
        T::Err: std::fmt::Display,
    {
        let raw = self.value(key)?;
        raw.parse().map_err(|e| {
            format!(
                "error: invalid value '{raw}' for '{}': {e}{FOOTER}",
                spec(key).label()
            )
        })
    }
}
impl Cli {
    fn try_parse_from(argv: Vec<OsString>) -> Result<Self, String> {
        let bin = argv
            .first()
            .and_then(|v| std::path::Path::new(v).file_name())
            .and_then(OsStr::to_str)
            .unwrap_or("null-or-die");
        let mut words = argv.iter().skip(1);
        let mut cmd = words.next().and_then(|s| s.to_str()).unwrap_or("");
        let help = cmd == "help";
        if help {
            cmd = words.next().and_then(|s| s.to_str()).unwrap_or("");
        }
        let (names, positions): (&[&str], &[&str]) = match cmd {
            "analyze" => (
                &[
                    "plot",
                    "report-path",
                    "output",
                    "to-paradigm",
                    "consider-null",
                    "consider-p9ms",
                    "tolerance",
                    "confidence",
                    "fingerprint",
                    "window",
                    "step",
                    "magic-offset",
                    "kernel-target",
                    "kernel-type",
                    "full-spectrogram",
                ],
                &["ROOT_PATH"],
            ),
            "parity" => (
                &[
                    "baseline",
                    "output",
                    "fail-on-missing",
                    "fail-on-mismatch",
                    "bias-only",
                ],
                &["ROOT_PATH"],
            ),
            "harness" => (
                &[
                    "baseline",
                    "output",
                    "python",
                    "source-root",
                    "scratch",
                    "keep-scratch",
                    "overwrite",
                    "zstd-level",
                    "consider-null",
                    "consider-p9ms",
                    "tolerance",
                    "fingerprint",
                    "window",
                    "step",
                    "magic-offset",
                    "kernel-target",
                    "kernel-type",
                    "full-spectrogram",
                ],
                &["ROOT_PATH"],
            ),
            "plot" => (
                &["width", "height", "span-ms"],
                &["INPUT_JSON", "OUTPUT_PNG"],
            ),
            "bench" => (
                &[
                    "iterations",
                    "warmup",
                    "output",
                    "fingerprint",
                    "window",
                    "step",
                    "magic-offset",
                    "kernel-target",
                    "kernel-type",
                    "full-spectrogram",
                ],
                &["SIMFILE_PATH"],
            ),

            "" | "-h" | "--help" => {
                return Err(format!(
                    "Rust reverse-engineering helper for nine-or-null parity\n\nUsage: {bin} <COMMAND>\n\nCommands:\n  analyze  \n  parity   \n  harness  \n  bench    \n  plot     \n  help     Print this message or the help of the given subcommand(s)\n\nOptions:\n  -h, --help  Print help\n"
                ));
            }
            _ => {
                let message = if cmd.starts_with('-') {
                    format!("unexpected argument '{cmd}' found")
                } else {
                    let tip = suggestion(
                        cmd,
                        ["analyze", "parity", "harness", "bench", "plot", "help"].into_iter(),
                    )
                    .map_or_else(String::new, |name| {
                        format!("\n\n  tip: a similar subcommand exists: '{name}'")
                    });
                    format!("unrecognized subcommand '{cmd}'{tip}")
                };
                return Err(format!(
                    "error: {message}\n\nUsage: {bin} <COMMAND>{FOOTER}"
                ));
            }
        };
        let usage = |options: bool| {
            let mut line = format!("Usage: {bin} {cmd}");
            if options {
                line.push_str(" [OPTIONS]");
            }
            if names.contains(&"baseline") {
                line.push_str(" --baseline <BASELINE_PATH>");
            }
            for p in positions {
                line.push_str(&format!(" <{p}>"));
            }
            line
        };
        let show_help = || {
            use std::fmt::Write;
            let mut text = format!("{}\n\nArguments:\n", usage(true));
            let width = positions.iter().map(|p| p.len()).max().unwrap() + 2;
            for p in positions {
                writeln!(text, "  {:width$}  ", format!("<{p}>")).unwrap();
            }
            text.push_str("\nOptions:\n");
            let width = names.iter().map(|k| spec(k).label().len()).max().unwrap();
            for k in names {
                let opt = spec(k);
                let short = if opt.short == ' ' {
                    "    ".into()
                } else {
                    format!("-{}, ", opt.short)
                };
                write!(text, "  {short}{:width$}  ", opt.label()).unwrap();
                if !opt.default.is_empty() {
                    write!(text, "[default: {}]", opt.default).unwrap();
                }
                text.push('\n');
            }
            writeln!(text, "  -h, {:width$}  Print help", "--help").unwrap();
            text
        };
        if help {
            return Err(show_help());
        }
        let specific_usage = |args: &Args<'_>, extra: Option<&str>| {
            let mut line = format!("Usage: {bin} {cmd}");
            for key in args.options.iter().map(|(k, _)| *k).chain(extra) {
                line.push(' ');
                line.push_str(&spec(key).label());
            }
            if names.contains(&"baseline") && !args.has("baseline") && extra != Some("baseline") {
                line.push_str(" --baseline <BASELINE_PATH>");
            }
            for p in positions {
                line.push_str(&format!(" <{p}>"));
            }
            line
        };
        let unexpected = |arg: &str, options: bool| {
            let tip = if arg.starts_with('-') {
                format!("\n\n  tip: to pass '{arg}' as a value, use '-- {arg}'")
            } else {
                String::new()
            };
            format!(
                "error: unexpected argument '{arg}' found{tip}\n\n{}{FOOTER}",
                usage(options)
            )
        };
        let mut paths = Vec::with_capacity(positions.len());
        let mut args = Args {
            options: Vec::new(),
        };
        let mut positional = false;
        while let Some(word) = words.next() {
            if !positional && word == "--" {
                positional = true;
                continue;
            }
            let text = word.to_string_lossy();
            if positional || !text.starts_with('-') || text == "-" {
                if paths.len() == positions.len() {
                    return Err(unexpected(&text, true));
                }
                paths.push(PathBuf::from(word));
                continue;
            }
            if text == "--help" || text == "-h" {
                return Err(show_help());
            }
            let (opt, attached) = if let Some(flag) = text.strip_prefix("--") {
                let (key, value) = flag
                    .split_once('=')
                    .map_or((flag, None), |(k, v)| (k, Some(v)));
                let name = if key == "baseline-path" {
                    "baseline"
                } else {
                    key
                };
                (names.iter().find(|&&k| k == name).map(|k| spec(k)), value)
            } else {
                let mut chars = text[1..].chars();
                let short = chars.next().unwrap();
                let rest = chars.as_str();
                (
                    names.iter().map(|k| spec(k)).find(|o| o.short == short),
                    (!rest.is_empty()).then_some(rest.strip_prefix('=').unwrap_or(rest)),
                )
            };
            let Some(opt) = opt else {
                if let Some(flag) = text.strip_prefix("--") {
                    let key = flag.split('=').next().unwrap();
                    let similar = suggestion(key, names.iter().copied().chain(["help"]));
                    let tip = match similar {
                        Some(k) => format!("a similar argument exists: '--{k}'"),
                        None => format!("to pass '--{key}' as a value, use '-- --{key}'"),
                    };
                    let line = if similar.is_none() && paths.is_empty() && args.options.is_empty() {
                        usage(true)
                    } else {
                        specific_usage(&args, similar)
                    };
                    return Err(format!(
                        "error: unexpected argument '--{key}' found\n\n  tip: {tip}\n\n{line}{FOOTER}"
                    ));
                }
                return Err(unexpected(&text.chars().take(2).collect::<String>(), true));
            };
            if args.has(opt.name) {
                return Err(format!(
                    "error: the argument '{}' cannot be used multiple times\n\n{}{FOOTER}",
                    opt.label(),
                    usage(true)
                ));
            }
            let value = if opt.value.is_empty() {
                if let Some(raw) = attached {
                    return Err(format!(
                        "error: unexpected value '{raw}' for '{}' found; no more were expected\n\n{}{FOOTER}",
                        opt.label(),
                        specific_usage(&args, Some(opt.name))
                    ));
                }
                OsStr::new("")
            } else if let Some(value) = attached {
                let raw = word.to_str().ok_or("invalid UTF-8 in option")?;
                OsStr::new(&raw[raw.len() - value.len()..])
            } else {
                let missing = || {
                    format!(
                        "error: a value is required for '{}' but none was supplied{FOOTER}",
                        opt.label()
                    )
                };
                let next = words.next().ok_or_else(missing)?;
                let text = next.to_string_lossy();
                if text.starts_with('-') && next != "-" {
                    if text == "--"
                        || text.starts_with("--")
                        || names
                            .iter()
                            .any(|k| Some(spec(k).short) == text.chars().nth(1))
                    {
                        return Err(missing());
                    }
                    return Err(unexpected(&text.chars().take(2).collect::<String>(), true));
                }
                next.as_os_str()
            };
            if value.is_empty() && (opt.value.ends_with("PATH") || opt.name == "output") {
                return Err(format!(
                    "error: a value is required for '{}' but none was supplied{FOOTER}",
                    opt.label()
                ));
            }
            args.options.push((opt.name, value));
        }
        let mut missing = String::new();
        if names.contains(&"baseline") && !args.has("baseline") {
            missing.push_str("\n  --baseline <BASELINE_PATH>");
        }
        for p in &positions[paths.len()..] {
            missing.push_str(&format!("\n  <{p}>"));
        }
        if !missing.is_empty() {
            return Err(format!(
                "error: the following required arguments were not provided:{missing}\n\n{}{FOOTER}",
                specific_usage(&args, None)
            ));
        }
        let mut paths = paths.into_iter();
        let command = match cmd {
            "analyze" => Command::Analyze(AnalyzeCmd {
                root_path: paths.next().unwrap(),
                plot: args.has("plot"),
                report_path: args.path("report-path"),
                output: args.path("output"),
                to_paradigm: args.text("to-paradigm")?.map(str::to_owned),
                consider_null: !args.has("consider-null"),
                consider_p9ms: !args.has("consider-p9ms"),
                tolerance: args.number("tolerance")?,
                confidence_limit: args.number("confidence")?,
                fingerprint_ms: args.number("fingerprint")?,
                window_ms: args.number("window")?,
                step_ms: args.number("step")?,
                magic_offset_ms: args.number("magic-offset")?,
                kernel_target: args.value("kernel-target")?.to_owned(),
                kernel_type: args.value("kernel-type")?.to_owned(),
                full_spectrogram: args.has("full-spectrogram"),
            }),
            "parity" => Command::Parity(ParityCmd {
                root_path: paths.next().unwrap(),
                baseline_path: args.path("baseline").unwrap(),
                output: args.path("output"),
                fail_on_missing: args.has("fail-on-missing"),
                fail_on_mismatch: args.has("fail-on-mismatch"),
                bias_only: args.has("bias-only"),
            }),
            "harness" => Command::Harness(HarnessCmd {
                root_path: paths.next().unwrap(),
                baseline_path: args.path("baseline").unwrap(),
                output: args.path("output"),
                python_bin: args.value("python")?.to_owned(),
                source_root: args.path("source-root"),
                scratch_path: args.path("scratch"),
                keep_scratch: args.has("keep-scratch"),
                overwrite: args.has("overwrite"),
                zstd_level: args.number("zstd-level")?,
                consider_null: !args.has("consider-null"),
                consider_p9ms: !args.has("consider-p9ms"),
                tolerance: args.number("tolerance")?,
                fingerprint_ms: args.number("fingerprint")?,
                window_ms: args.number("window")?,
                step_ms: args.number("step")?,
                magic_offset_ms: args.number("magic-offset")?,
                kernel_target: args.value("kernel-target")?.to_owned(),
                kernel_type: args.value("kernel-type")?.to_owned(),
                full_spectrogram: args.has("full-spectrogram"),
            }),
            "plot" => Command::Plot(PlotCmd {
                input_json: paths.next().unwrap(),
                output_png: paths.next().unwrap(),
                width: args.number("width")?,
                height: args.number("height")?,
                span_ms: args.number("span-ms")?,
            }),
            "bench" => Command::Bench(BenchCmd {
                simfile_path: paths.next().unwrap(),
                iterations: args.number("iterations")?,
                warmup: args.number("warmup")?,
                output: args.path("output"),
                fingerprint_ms: args.number("fingerprint")?,
                window_ms: args.number("window")?,
                step_ms: args.number("step")?,
                magic_offset_ms: args.number("magic-offset")?,
                kernel_target: args.value("kernel-target")?.to_owned(),
                kernel_type: args.value("kernel-type")?.to_owned(),
                full_spectrogram: args.has("full-spectrogram"),
            }),
            _ => unreachable!(),
        };
        Ok(Self { command })
    }
}
fn rewrite_legacy_args(argv: Vec<OsString>) -> Result<Vec<OsString>, String> {
    if argv.len() < 2 || has_subcommand(argv.get(1)) {
        return Ok(argv);
    }
    let Some((flag_idx, subcmd)) = legacy_cmd_flag(&argv) else {
        return Ok(argv);
    };
    rewrite_cmd_flag(argv, flag_idx, subcmd)
}

fn has_subcommand(arg: Option<&OsString>) -> bool {
    matches!(
        arg.map(|v| v.to_string_lossy().to_string()),
        Some(cmd) if matches!(cmd.as_str(), "analyze" | "parity" | "harness" | "bench" | "plot")
    )
}

fn legacy_cmd_flag(argv: &[OsString]) -> Option<(usize, &'static str)> {
    argv.iter().enumerate().skip(1).find_map(|(i, arg)| {
        let flag = arg.to_string_lossy();
        if flag == "--analyze" || flag == "-a" {
            Some((i, "analyze"))
        } else if flag == "--parity" {
            Some((i, "parity"))
        } else if flag == "--harness" {
            Some((i, "harness"))
        } else if flag == "--bench" {
            Some((i, "bench"))
        } else {
            None
        }
    })
}

fn rewrite_cmd_flag(
    argv: Vec<OsString>,
    flag_idx: usize,
    subcmd: &'static str,
) -> Result<Vec<OsString>, String> {
    let path_idx = flag_idx + 1;
    if path_idx >= argv.len() {
        let flag = argv[flag_idx].to_string_lossy();
        return Err(format!("{flag} requires a path argument"));
    }
    let mut out = Vec::with_capacity(argv.len() + 1);
    out.push(argv[0].clone());
    out.push(OsString::from(subcmd));
    out.push(argv[path_idx].clone());
    for (i, arg) in argv.into_iter().enumerate().skip(1) {
        if i != flag_idx && i != path_idx {
            out.push(arg);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::rewrite_legacy_args;
    use std::ffi::OsString;

    fn as_vec(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    fn as_text(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|v| v.to_string_lossy().to_string())
            .collect()
    }

    #[test]
    fn diagnostics_and_attached_options() {
        let parse = |args: &[&str]| super::Cli::try_parse_from(as_vec(args));
        let super::Command::Analyze(options) = parse(&[
            "nod",
            "analyze",
            "-w12",
            "--step=0.25",
            "--consider-null",
            "--",
            "-song.sm",
        ])
        .unwrap()
        .command
        else {
            panic!()
        };
        assert_eq!(options.window_ms, 12.);
        assert_eq!(options.step_ms, 0.25);
        assert!(!options.consider_null);
        assert_eq!(options.root_path, std::path::Path::new("-song.sm"));
        assert!(
            parse(&["nod", "analye"])
                .unwrap_err()
                .contains("a similar subcommand exists: 'analyze'")
        );
        assert!(
            parse(&["nod", "analyze", "song", "--windo"])
                .unwrap_err()
                .contains("Usage: nod analyze --window <WINDOW_MS> <ROOT_PATH>")
        );
    }

    #[test]
    fn rewrite_analyze_flag_to_subcommand() {
        let out = rewrite_legacy_args(as_vec(&["null-or-die", "--analyze", "file.sm", "--plot"]))
            .expect("legacy analyze rewrite should succeed");
        assert_eq!(
            as_text(&out),
            ["null-or-die", "analyze", "file.sm", "--plot"]
        );
    }

    #[test]
    fn keep_subcommand_argv_unchanged() {
        let out = rewrite_legacy_args(as_vec(&["null-or-die", "analyze", "file.sm", "--plot"]))
            .expect("subcommand argv should parse");
        assert_eq!(
            as_text(&out),
            ["null-or-die", "analyze", "file.sm", "--plot"]
        );
    }

    #[test]
    fn error_when_legacy_flag_lacks_path() {
        let err = rewrite_legacy_args(as_vec(&["null-or-die", "--analyze"]))
            .expect_err("missing path should error");
        assert!(err.contains("requires a path"));
    }
}
