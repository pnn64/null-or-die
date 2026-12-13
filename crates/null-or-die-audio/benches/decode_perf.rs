#[path = "../../../benches/support/mod.rs"]
mod support;
use support::{env_usize, measure};

fn main() {
    let path = std::env::var_os("NOD_BENCH_OGG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/stereo.ogg")
        });
    println!("benchmark=decode");
    println!("path={}", path.display());
    measure(env_usize("NOD_BENCH_ITERS", 21).max(1), || {
        null_or_die_audio::decode_ogg_mono_like_python(&path).expect("decode benchmark OGG")
    });
}
