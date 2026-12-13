use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

struct CountAlloc;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static GROWTH: AtomicUsize = AtomicUsize::new(0);
static REALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountAlloc = CountAlloc;

// SAFETY: every operation delegates to the system allocator with the exact
// pointer and layout supplied by the caller. The atomics only observe calls.
unsafe impl GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: delegated with the caller-provided layout.
        let ptr = unsafe { System.alloc(layout) };
        if TRACK.load(Ordering::Relaxed) && !ptr.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: delegated with the caller-provided layout.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if TRACK.load(Ordering::Relaxed) && !ptr.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK.load(Ordering::Relaxed) {
            DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegated with the caller-provided pointer and layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: delegated with the caller-provided pointer, layout, and size.
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if TRACK.load(Ordering::Relaxed) && !next.is_null() {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            REALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            GROWTH.fetch_add(new_size.saturating_sub(layout.size()), Ordering::Relaxed);
        }
        next
    }
}

pub fn measure<T>(iterations: usize, mut run: impl FnMut() -> T) {
    black_box(run());
    let mut ticks = Vec::with_capacity(iterations);
    let mut nanos = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let before = cycles();
        let estimate = run();
        ticks.push(cycles() - before);
        nanos.push(start.elapsed().as_nanos());
        black_box(estimate);
    }

    ticks.sort_unstable();
    nanos.sort_unstable();
    let total_ns = nanos.iter().sum::<u128>();
    let avg_ns = total_ns as f64 / iterations as f64;
    let median_ns = nanos[nanos.len() / 2] as f64;

    reset_counts();
    TRACK.store(true, Ordering::Relaxed);
    for _ in 0..iterations {
        black_box(run());
    }
    TRACK.store(false, Ordering::Relaxed);

    if ticks[iterations / 2] != 0 {
        println!("median_cycles={}", ticks[iterations / 2]);
    }
    println!("iterations={iterations}");
    println!("avg_ms={:.3}", avg_ns / 1e6);
    println!("median_ms={:.3}", median_ns / 1e6);
    println!("throughput_per_sec={:.3}", 1e9 / avg_ns);
    print_count("alloc_calls_per_iter", &ALLOCS, iterations);
    print_count("realloc_calls_per_iter", &REALLOCS, iterations);
    print_count("dealloc_calls_per_iter", &DEALLOCS, iterations);
    print_count("allocated_bytes_per_iter", &ALLOC_BYTES, iterations);
    print_count("growth_bytes_per_iter", &GROWTH, iterations);
    print_count("reallocated_bytes_per_iter", &REALLOC_BYTES, iterations);
}

pub fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(default)
}

fn reset_counts() {
    ALLOCS.store(0, Ordering::Relaxed);
    REALLOCS.store(0, Ordering::Relaxed);
    DEALLOCS.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    GROWTH.store(0, Ordering::Relaxed);
    REALLOC_BYTES.store(0, Ordering::Relaxed);
}

fn print_count(name: &str, value: &AtomicUsize, iterations: usize) {
    println!(
        "{name}={:.3}",
        value.load(Ordering::Relaxed) as f64 / iterations as f64
    );
}

#[cfg(windows)]
fn cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, count: *mut u64) -> i32;
    }
    let mut n = 0;
    // SAFETY: the pseudo handle is valid on this thread and n is writable.
    unsafe {
        QueryThreadCycleTime(GetCurrentThread(), &mut n);
    }
    n
}
#[cfg(not(windows))]
fn cycles() -> u64 {
    0
}
