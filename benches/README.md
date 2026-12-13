# Bias and decoder measurements

These measurements compare commit `5304c8c` with the in-tree implementation on
one Windows x86-64 machine (Xeon E5-2696 v4, rustc 1.100.0, MSVC target).
Both builds used the same benchmark sources and Cargo bench profile. The
original build used its original lockfile. Timings vary with CPU and system
load. The comparison covers the native decoder and the default digest path.

## Bias estimation

Each row uses one warmup, five timed estimates, then five separate calls
with allocation counters enabled. The original executable ran first in
each pair. The benchmarks reuse the FFT plan. Cycles are per calling
thread from `QueryThreadCycleTime`. The table shows medians in millions.

| Rate (Hz) | Window (ms) | Audio (s) | Original | Updated | Reduction |
|---:|---:|---:|---:|---:|---:|
| 22,050 | 10 | 24 | 157.36 | 113.79 | 27.7% |
| 32,000 | 10 | 24 | 182.52 | 146.57 | 19.7% |
| 44,100 | 5 | 24 | 149.48 | 122.30 | 18.2% |
| 44,100 | 10 | 24 | 333.45 | 227.22 | 31.9% |
| 44,100 | 12 | 24 | 994.82 | 747.08 | 24.9% |
| 44,100 | 15 | 24 | 782.00 | 682.16 | 12.8% |
| 44,100 | 20 | 24 | 679.06 | 604.84 | 10.9% |
| 48,000 | 10 | 24 | 298.09 | 235.98 | 20.8% |
| 48,000 | 20 | 24 | 728.57 | 518.99 | 28.8% |
| 51,200 | 10 | 24 | 475.70 | 280.89 | 41.0% |
| 8,000 | 10 | 8 | 23.36 | 17.92 | 23.3% |
| 11,025 | 10 | 8 | 25.36 | 19.39 | 23.6% |
| 16,000 | 10 | 8 | 34.03 | 25.92 | 23.8% |
| 24,000 | 10 | 8 | 56.70 | 41.14 | 27.4% |
| 28,800 | 10 | 8 | 61.68 | 48.29 | 21.7% |
| 38,400 | 10 | 8 | 77.07 | 65.02 | 15.6% |
| 44,100 | 8 | 8 | 79.22 | 59.05 | 25.5% |
| 44,100 | 25 | 8 | 679.44 | 557.50 | 17.9% |
| 48,000 | 5 | 8 | 57.38 | 42.71 | 25.6% |
| 48,000 | 8 | 8 | 87.80 | 60.99 | 30.5% |
| 48,000 | 12 | 8 | 131.99 | 96.14 | 27.2% |
| 48,000 | 15 | 8 | 159.01 | 127.09 | 20.1% |
| 48,000 | 25 | 8 | 320.08 | 216.16 | 32.5% |
| 48,000 | 40 | 8 | 487.74 | 400.65 | 17.9% |
| 88,200 | 10 | 8 | 180.16 | 177.04 | 1.7% |
| 96,000 | 10 | 8 | 206.92 | 157.15 | 24.1% |

## Allocations and audio decoding

The bias row uses 24 seconds at 44.1 kHz and a 10 ms window. Each decoder
case measures nine whole-file decodes after one warmup. The stereo fixture
ships with the audio crate. The full song was a local copy of Anubis with
5,595,080 samples at 48 kHz.

| Case | Median ms | Median cycles (millions) | Allocations | Reallocations | Initial bytes | Growth (bytes) |
|---|---:|---:|---:|---:|---:|---:|
| Bias, original | 152.394 | 333.45 | 18 | 4 | 1,242,952 | 2,880 |
| Bias, updated | 103.676 | 227.22 | 11 | 0 | 242,888 | 0 |
| Stereo, original | 4.431 | 9.68 | 951 | 735 | 784,021 | 1,818,812 |
| Stereo, updated | 2.673 | 5.83 | 239 | 13 | 712,000 | 4,696 |
| Full song, original | 252.447 | 552.50 | 7,889 | 802 | 4,763,328 | 36,978,326 |
| Full song, updated | 227.898 | 499.17 | 237 | 17 | 26,902,055 | 5,927 |

Initial bytes sum successful allocation requests. Growth sums the positive
size changes on reallocations. Neither measure gives peak resident memory.
The decoder reserves PCM space from the last Ogg granule when available.
This raises the full song's initial allocation and lowers total requested
bytes including growth from 41.74 MB to 26.91 MB.

To repeat a case, set `NOD_BENCH_ITERS` and the input options from the
[benchmark instructions](../README.md#performance-checks). For a comparison
against the original commit, use the same `benches/support/mod.rs` and the
two crate benchmark files in both builds, including the `decode_perf`
benchmark target with `harness = false` in the audio manifest.
