# null-or-die

Terminal-first Rust reimplementation scaffold for `nine-or-null` parity work.

## Why This Project Exists

`null-or-die` is a rewrite of [`nine-or-null`](https://github.com/telperion/nine-or-null) by [@telperion](https://github.com/telperion).

Why:

1. Performance advantages from implementing the sync-analysis pipeline in a lower-level language (Rust).
2. Acting as a submodule/integration target for [`deadsync`](https://github.com/pnn64/deadsync), the Rust rewrite of ITGmania/StepMania.

## Current status

- `null-or-die analyze <path> [--plot]`: scans simfiles, parses chart metadata through `rssp`, decodes OGG audio, and computes native bias metrics per chart. With `--plot`, also writes nine-or-null-style PNGs (`bias-freqdomain-*`, `bias-beatdigest-*`, `bias-postkernel-*`) into the report directory.
- `null-or-die parity <path> --baseline <dir>`: validates MD5-sharded fixtures and checks native bias outputs against baseline chart rows (including split `#MUSIC` rows).
- `null-or-die harness <path> --baseline <dir>`: runs Python `nine-or-null` reference analysis and writes canonical `json.zst` fixtures.
- `null-or-die bench <simfile>`: runs repeated analyze-style passes on one simfile and reports phase timings (read, parse, decode, bias, total).
- `null-or-die plot <input.json> <out.png>`: draws bias markers from JSON (`bias_ms`, `bias_result`, or `bias`).

`analyze` and `parity` now share the native bias math path.

The only external Cargo source is the pinned RSSP repository, which supplies
`rssp` and `rssp-core`. There are no crates.io packages in the lockfile.
After fetching that revision, use `cargo test --workspace --locked --offline`
to run the tests, including decoding and round-tripping the baseline corpus.

The native Ogg reader uses an adapted in-tree Vorbis decoder from Symphonia
0.6.1. It keeps deadsync's 16-bit PCM conversion and handling of legacy granule
positions. Stereo analysis takes the signed maximum of the two channels per
frame. `NOD_AUDIO_DECODER=symphonia` selects native decoding by default.
`ffmpeg` selects the optional external decoder and `auto` tries FFmpeg first.

The decoder and the spectrogram's four-window FFT detect AVX2 and FMA at runtime
on x86-64, and give the same results without them.
The FFT's arithmetic follows RustFFT 6.4.1's AVX implementation. See
[`licenses/`](licenses/) for the Symphonia and RustFFT license texts.
The in-tree PNG and Zstandard writers use their own compression strategies.
Compare decoded pixels or fixture bytes when checking equivalence.

### Performance checks

Run `cargo bench --bench bias_perf` for repeated bias estimation with a warmed
runtime. Set `NOD_BENCH_RATE`, `NOD_BENCH_WINDOW` (ms) and `NOD_BENCH_SECONDS`
to vary the input. Run `cargo bench --bench decode_perf` to decode the included
stereo fixture or set `NOD_BENCH_OGG` to a song file. Both benchmarks accept
`NOD_BENCH_ITERS` and measure allocations separately from timing. Growth counts
the positive size difference on each successful reallocation. Windows also
reports median thread cycles via `QueryThreadCycleTime`. See the
[before and after measurements](benches/README.md) for the comparison.

### Reference harness

For `harness`, `--source-root` should point to the Python package root containing `nine_or_null/` (for example `nine-or-null-0.8.0/nine-or-null`). If omitted, `null-or-die` auto-detects that sibling path from the current working directory.

## Baseline layout

MD5-sharded baseline lookup matches the existing `rssp` corpus style:

`<baseline>/<md5[0..2]>/<md5>.json` or `<baseline>/<md5[0..2]>/<md5>.json.zst`

MD5 is computed from raw simfile bytes.

Baseline chart rows include a `music` field (chart `#MUSIC` if present, else simfile `#MUSIC`) so split-audio parity can target the correct OGG per chart.

## Examples

```bash
cargo run -- analyze /path/to/Songs --output /tmp/null-or-die-scan.json
cargo run -- analyze /path/to/song.sm --plot --report-path /tmp/null-or-die-plots
# legacy-style invocation is also supported:
cargo run -- --analyze /path/to/song.sm --plot --report-path /tmp/null-or-die-plots
cargo run -- parity /path/to/Songs --baseline /path/to/baseline --fail-on-missing --fail-on-mismatch
cargo run -- harness /path/to/Songs --baseline /path/to/baseline --source-root /path/to/nine-or-null-0.8.0/nine-or-null
cargo run --release -- bench "/path/to/PEMDMonium.sm" --warmup 3 --iterations 20
cargo run -- plot /tmp/null-or-die-scan.json /tmp/bias.png --span-ms 20
```

## Library API (for deadsync integration)

`null-or-die` now exposes a direct Rust API for in-engine sync tooling:

- `null_or_die::api::inspect_simfile(path)` -> chart metadata for selection/UI
- `null_or_die::api::analyze_chart(path, chart_index, &cfg)` -> full bias estimate + full graph matrices
- `null_or_die::api::analyze_chart_stream(path, chart_index, &cfg, stream_cfg, on_event)` -> incremental events while processing (`Init`, `Beat`, `Convolution`, `Done`) plus final result

For streamed rendering layout, use `stream_cfg.orientation` (`Vertical` or `Horizontal`) as display intent in your actor/UI layer.
