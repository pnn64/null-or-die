//! Forward transforms for the spectrogram. Four adjacent windows share a
//! plan and occupy separate lanes. Keep intermediate bins in digit-reversed
//! order and fuse the final permutation with the half-spectrum power pass.
//! Arithmetic order follows the f64 AVX butterflies in RustFFT 6.4.1.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256d, _mm256_add_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_sub_pd, _mm256_xor_pd,
};
use std::array::from_fn;
use std::ops::{Add, Sub};

/// Four independent f64 lanes.
trait Lanes: Copy {
    fn zero() -> Self;
    fn neg(self) -> Self;
    fn plus(self, r: Self) -> Self;
    fn minus(self, r: Self) -> Self;
    fn times(self, x: f64) -> Self;
    /// `self * x + add` with a single rounding.
    fn fused(self, x: f64, add: Self) -> Self;
}
impl Lanes for [f64; 4] {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn zero() -> Self {
        [0.; 4]
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn neg(self) -> Self {
        self.map(|v| -v)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn plus(self, r: Self) -> Self {
        from_fn(|i| self[i] + r[i])
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn minus(self, r: Self) -> Self {
        from_fn(|i| self[i] - r[i])
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn times(self, x: f64) -> Self {
        self.map(|v| v * x)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fused(self, x: f64, add: Self) -> Self {
        from_fn(|i| self[i].mul_add(x, add[i]))
    }
}
// Vector lanes only exist inside transform::<__m256d>, which is reached
// after detecting FMA. Holding real vectors, not arrays, keeps the large
// butterflies in registers instead of copying every input over the stack.
#[cfg(target_arch = "x86_64")]
impl Lanes for __m256d {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn zero() -> Self {
        // SAFETY: see above, FMA implies AVX. The same holds below.
        unsafe { _mm256_setzero_pd() }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn neg(self) -> Self {
        unsafe { _mm256_xor_pd(self, _mm256_set1_pd(-0.)) }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn plus(self, r: Self) -> Self {
        unsafe { _mm256_add_pd(self, r) }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn minus(self, r: Self) -> Self {
        unsafe { _mm256_sub_pd(self, r) }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn times(self, x: f64) -> Self {
        unsafe { _mm256_mul_pd(self, _mm256_set1_pd(x)) }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fused(self, x: f64, add: Self) -> Self {
        unsafe { _mm256_fmadd_pd(self, _mm256_set1_pd(x), add) }
    }
}

/// Lanes that may be known to be zero. The first stage reads real samples,
/// and after inlining this drops all arithmetic on their imaginary parts.
/// Only the sign of a zero can differ, which the power does not observe.
#[derive(Clone, Copy)]
struct Sparse<L>(Option<L>);
// Closures may not be compiled for the CPU features of their caller.
#[allow(clippy::manual_map)]
impl<L: Lanes> Lanes for Sparse<L> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn zero() -> Self {
        Self(None)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn neg(self) -> Self {
        Self(match self.0 {
            Some(v) => Some(v.neg()),
            None => None,
        })
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn plus(self, r: Self) -> Self {
        Self(match (self.0, r.0) {
            (Some(a), Some(b)) => Some(a.plus(b)),
            (a, None) => a,
            (None, b) => b,
        })
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn minus(self, r: Self) -> Self {
        Self(match (self.0, r.0) {
            (Some(a), Some(b)) => Some(a.minus(b)),
            (a, None) => a,
            (None, Some(b)) => Some(b.neg()),
        })
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn times(self, x: f64) -> Self {
        Self(match self.0 {
            Some(v) => Some(v.times(x)),
            None => None,
        })
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn fused(self, x: f64, add: Self) -> Self {
        Self(match (self.0, add.0) {
            (Some(a), Some(b)) => Some(a.fused(x, b)),
            (Some(a), None) => Some(a.times(x)),
            (None, b) => b,
        })
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Batch<L = [f64; 4]> {
    re: L,
    im: L,
}
impl<L: Lanes> Default for Batch<L> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn default() -> Self {
        Self {
            re: L::zero(),
            im: L::zero(),
        }
    }
}
impl<L: Lanes> Add for Batch<L> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, r: Self) -> Self {
        Self {
            re: self.re.plus(r.re),
            im: self.im.plus(r.im),
        }
    }
}
impl<L: Lanes> Sub for Batch<L> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, r: Self) -> Self {
        Self {
            re: self.re.minus(r.re),
            im: self.im.minus(r.im),
        }
    }
}

/// How a stage's lanes are loaded from and stored to the shared buffer.
trait Stored<V>: Lanes {
    fn read(v: &Batch<V>) -> Batch<Self>;
    fn write(v: Batch<Self>) -> Batch<V>;
}
impl<V: Lanes> Stored<V> for V {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn read(v: &Batch<V>) -> Batch<V> {
        *v
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn write(v: Batch<V>) -> Batch<V> {
        v
    }
}
impl<V: Lanes> Stored<V> for Sparse<V> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn read(v: &Batch<V>) -> Batch<Self> {
        Batch {
            re: Sparse(Some(v.re)),
            im: Sparse(None),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn write(v: Batch<Self>) -> Batch<V> {
        Batch {
            re: v.re.0.unwrap_or(V::zero()),
            im: v.im.0.unwrap_or(V::zero()),
        }
    }
}

type Root = (f64, f64);
fn root(k: usize, n: usize) -> Root {
    let a = (-std::f64::consts::TAU / n as f64) * k as f64;
    (a.cos(), a.sin())
}
impl<L: Lanes> Batch<L> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rotate(self) -> Self {
        Self {
            re: self.im,
            im: self.re.neg(),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scale(self, x: f64) -> Self {
        Self {
            re: self.re.times(x),
            im: self.im.times(x),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn madd(self, x: f64, add: Self) -> Self {
        Self {
            re: self.re.fused(x, add.re),
            im: self.im.fused(x, add.im),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn twiddle(self, (x, y): Root, base: bool) -> Self {
        // Multiplication order determines which product is rounded before FMA.
        Self {
            re: self.re.fused(x, self.im.times(-y)),
            im: if base {
                self.re.fused(y, self.im.times(x))
            } else {
                self.im.fused(x, self.re.times(y))
            },
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: self.im.neg(),
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn three<L: Lanes>([a, b, c]: [Batch<L>; 3]) -> [Batch<L>; 3] {
    let (x, y) = (-0.4999999999999998, -0.8660254037844387);
    let sum = b + c;
    let mid = sum.madd(x, a);
    let diff = (b - c).rotate();
    [a + sum, diff.madd(-y, mid), diff.madd(y, mid)]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn four<L: Lanes>([a, b, c, d]: [Batch<L>; 4]) -> [Batch<L>; 4] {
    let x = a + c;
    let y = b + d;
    let u = a - c;
    let v = (b - d).rotate();
    [x + y, u + v, x - y, u - v]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn six<L: Lanes>(r: [Batch<L>; 6], scalar: bool) -> [Batch<L>; 6] {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn triple<L: Lanes>([a, b, c]: [Batch<L>; 3], scalar: bool) -> [Batch<L>; 3] {
        if !scalar {
            return three([a, b, c]);
        }
        let mid = a + (b + c).scale(-0.4999999999999998);
        let diff = (b - c).rotate().scale(0.8660254037844387);
        [a + (b + c), mid + diff, mid - diff]
    }
    let a = triple([r[0], r[2], r[4]], scalar);
    let b = triple([r[3], r[5], r[1]], scalar);
    [
        a[0] + b[0],
        a[1] - b[1],
        a[2] + b[2],
        a[0] - b[0],
        a[1] + b[1],
        a[2] - b[2],
    ]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn eight<L: Lanes>(r: [Batch<L>; 8]) -> [Batch<L>; 8] {
    let a = four([r[0], r[2], r[4], r[6]]);
    let mut b = four([r[1], r[3], r[5], r[7]]);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    b[1] = (b[1].rotate() + b[1]).scale(h);
    b[2] = b[2].rotate();
    b[3] = (b[3].rotate() - b[3]).scale(h);
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
    ]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn five<L: Lanes>(r: [Batch<L>; 5], w: &[Root; 16], base: bool) -> [Batch<L>; 5] {
    let a = r[1] + r[4];
    let b = r[2] + r[3];
    let c = (r[4] - r[1]).rotate();
    let d = (r[3] - r[2]).rotate();
    let [(x, y), (u, v), ..] = *w;
    let zero = if base { Batch::default() } else { r[0] };
    let m = b.madd(u, a.madd(x, zero));
    let n = b.madd(x, a.madd(u, zero));
    let p = d.madd(v, c.scale(y));
    let q = d.madd(-y, c.scale(v));
    if base {
        [
            r[0] + (a + b),
            (m + p) + r[0],
            (n + q) + r[0],
            (n - q) + r[0],
            (m - p) + r[0],
        ]
    } else {
        [r[0] + (a + b), m + p, n + q, n - q, m - p]
    }
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn seven<L: Lanes>(r: [Batch<L>; 7], w: &[Root; 16], base: bool) -> [Batch<L>; 7] {
    let a = r[1] + r[6];
    let b = r[2] + r[5];
    let c = r[3] + r[4];
    let d = (r[6] - r[1]).rotate();
    let e = (r[5] - r[2]).rotate();
    let f = (r[4] - r[3]).rotate();
    let [(x, y), (u, v), (s, t), ..] = *w;
    let zero = if base { Batch::default() } else { r[0] };
    let m = c.madd(s, b.madd(u, a.madd(x, zero)));
    let n = c.madd(x, b.madd(s, a.madd(u, zero)));
    let o = c.madd(u, b.madd(x, a.madd(s, zero)));
    let p = f.madd(t, e.madd(v, d.scale(y)));
    let q = f.madd(-y, e.madd(-t, d.scale(v)));
    let z = f.madd(v, e.madd(-y, d.scale(t)));
    if base {
        let t = o + r[0];
        [
            (a + b) + (c + r[0]),
            (m + p) + r[0],
            (n + q) + r[0],
            t + z,
            t - z,
            (n - q) + r[0],
            (m - p) + r[0],
        ]
    } else {
        [
            (a + b) + (c + r[0]),
            m + p,
            n + q,
            o + z,
            o - z,
            n - q,
            m - p,
        ]
    }
}

struct Stage {
    scalar: bool,
    radix: usize,
    len: usize,
    base: bool,
    roots: [Root; 16],
    twiddles: Vec<Root>,
}

// Expand the small butterflies in the feature-enabled caller so that
// LLVM keeps four lanes in registers even in a generic x86-64 build.
macro_rules! twiddled {
    ($lanes:ty, $stage:expr, $data:expr, $r:literal, $base:literal, |$input:ident| $body:expr) => {{
        let stride = $stage.len / $r;
        let twiddles = $stage.twiddles.as_chunks::<{ $r - 1 }>().0;
        assert!($stage.len == stride * $r && twiddles.len() == stride);
        for block in $data.chunks_exact_mut($stage.len) {
            for (i, tw) in twiddles.iter().enumerate() {
                // SAFETY: i < stride and j < r, so that every index is
                // below stride * r, the length of the block.
                let $input: [Batch<$lanes>; $r] =
                    from_fn(|j| <$lanes>::read(unsafe { block.get_unchecked(i + j * stride) }));
                let result = $body;
                for j in 0..$r {
                    let value = if j == 0 {
                        result[0]
                    } else {
                        result[j].twiddle(tw[j - 1], $base)
                    };
                    // SAFETY: as above.
                    unsafe { *block.get_unchecked_mut(i + j * stride) = <$lanes>::write(value) };
                }
            }
        }
    }};
}
macro_rules! last {
    ($data:expr, $r:literal, |$input:ident| $body:expr) => {{
        for block in $data.as_chunks_mut::<$r>().0 {
            let $input = *block;
            let result = $body;
            // Bins above the half spectrum come from the upper outputs.
            let count = if HALF { $r / 2 + 1 } else { $r };
            block[..count].copy_from_slice(&result[..count]);
        }
    }};
}

/// All stages but the last. T is Sparse for the first stage of real input.
#[cfg_attr(not(debug_assertions), inline(always))]
fn twiddled<V: Lanes, T: Stored<V>>(stage: &Stage, data: &mut [Batch<V>]) {
    let w = &stage.roots;
    match (stage.radix, stage.base) {
        (2, false) => twiddled!(T, stage, data, 2, false, |x| [x[0] + x[1], x[0] - x[1]]),
        (2, true) => twiddled!(T, stage, data, 2, true, |x| [x[0] + x[1], x[0] - x[1]]),
        (3, false) => twiddled!(T, stage, data, 3, false, |x| three(x)),
        (3, true) => twiddled!(T, stage, data, 3, true, |x| three(x)),
        (4, false) => twiddled!(T, stage, data, 4, false, |x| four(x)),
        (4, true) => twiddled!(T, stage, data, 4, true, |x| four(x)),
        (5, false) => twiddled!(T, stage, data, 5, false, |x| five(x, w, false)),
        (6, false) => twiddled!(T, stage, data, 6, false, |x| six(x, false)),
        (6, true) => twiddled!(T, stage, data, 6, true, |x| six(x, false)),
        (7, false) => twiddled!(T, stage, data, 7, false, |x| seven(x, w, false)),
        (8, false) => twiddled!(T, stage, data, 8, false, |x| eight(x)),
        (8, true) => twiddled!(T, stage, data, 8, true, |x| eight(x)),
        (9, false) => twiddled!(T, stage, data, 9, false, |x| nine(x, w)),
        (11, false) => twiddled!(T, stage, data, 11, false, |x| prime(x, w, false)),
        (12, false) => twiddled!(T, stage, data, 12, false, |x| twelve(x)),
        (16, true) => twiddled!(T, stage, data, 16, true, |x| power_of_two(x, w)),
        shape => unreachable!("unplanned stage {shape:?}"),
    }
}

/// The last stage has no twiddles and always uses the base order.
#[cfg_attr(not(debug_assertions), inline(always))]
fn last<V: Lanes, const HALF: bool>(stage: &Stage, data: &mut [Batch<V>]) {
    let w = &stage.roots;
    match stage.radix {
        2 => last!(data, 2, |x| [x[0] + x[1], x[0] - x[1]]),
        3 => last!(data, 3, |x| three(x)),
        4 => last!(data, 4, |x| four(x)),
        5 => last!(data, 5, |x| five(x, w, true)),
        6 if stage.scalar => last!(data, 6, |x| six(x, true)),
        6 => last!(data, 6, |x| six(x, false)),
        7 => last!(data, 7, |x| seven(x, w, true)),
        8 => last!(data, 8, |x| eight(x)),
        9 => last!(data, 9, |x| nine(x, w)),
        11 => last!(data, 11, |x| prime(x, w, true)),
        13 => last!(data, 13, |x| prime(x, w, true)),
        16 => last!(data, 16, |x| power_of_two(x, w)),
        17 => last!(data, 17, |x| prime(x, w, true)),
        19 => last!(data, 19, |x| prime(x, w, true)),
        23 => last!(data, 23, |x| prime(x, w, true)),
        29 => last!(data, 29, |x| prime(x, w, true)),
        31 => last!(data, 31, |x| prime(x, w, true)),
        32 => last!(data, 32, |x| power_of_two(x, w)),
        radix => unreachable!("unplanned last stage {radix}"),
    }
}

#[derive(Clone, Copy)]
enum Pass {
    Real,
    Middle,
    Last,
    HalfLast,
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_pass<V: Lanes>(pass: Pass, stage: &Stage, data: &mut [Batch<V>]) {
    match pass {
        Pass::Real => twiddled::<V, Sparse<V>>(stage, data),
        Pass::Middle => twiddled::<V, V>(stage, data),
        Pass::Last => last::<V, false>(stage, data),
        Pass::HalfLast => last::<V, true>(stage, data),
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn run_pass_fma(pass: Pass, stage: &Stage, data: &mut [Batch]) {
    const { assert!(size_of::<Batch<__m256d>>() == size_of::<Batch>()) };
    // SAFETY: both lane types are four f64 values without padding that
    // accept all bit patterns, in structs of equal size and alignment.
    // The original slice remains exclusively borrowed.
    let data = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Batch<__m256d>>(), data.len())
    };
    run_pass(pass, stage, data)
}

/// Where the log power of each column goes. Matrices are row-major, with a
/// row for every bin of the half spectrum.
pub(super) enum Output<'a> {
    Spectrogram(&'a mut [f64]),
    Digest {
        weights: &'a [f64],
        /// The weighted sum of each column.
        digest: &'a mut [f64],
        /// Add the weighted powers to this matrix unless it is empty.
        acc: &'a mut [f64],
        /// Store the weighted powers in this matrix unless it is empty.
        delta: &'a mut [f64],
    },
}
impl Output<'_> {
    fn check(&self, rows: usize, cols: usize) {
        match self {
            Self::Spectrogram(out) => assert_eq!(out.len(), rows * cols),
            Self::Digest {
                weights,
                digest,
                acc,
                delta,
            } => {
                assert!(weights.len() == rows && digest.len() == cols);
                assert!(acc.is_empty() || acc.len() == rows * cols);
                assert!(delta.is_empty() || delta.len() == rows * cols);
            }
        }
    }
}

pub(super) struct Spectrum {
    stages: Vec<Stage>,
    bins: Vec<usize>,
    data: Vec<Batch>,
    convolution: Option<Box<Convolution>>,
}

// Decimation in frequency. The small final transform uses the opposite
// complex multiplication order to the outer mixed-radix stages.

fn split(mut n: usize) -> ([u32; 5], usize) {
    let mut powers = [0; 5];
    for (p, count) in [2, 3, 5, 7, 11].into_iter().zip(&mut powers) {
        while n.is_multiple_of(p) {
            n /= p;
            *count += 1;
        }
    }
    (powers, n)
}

fn factors(n: usize) -> (Vec<usize>, usize) {
    let ([a, b, c, d, e], other) = split(n);
    let smooth = (1 << a) * 3usize.pow(b);
    let mut order = Vec::with_capacity(8);
    let base = if other > 1 {
        other
    } else if matches!(
        smooth,
        6 | 8 | 9 | 12 | 16 | 18 | 24 | 27 | 32 | 36 | 64 | 128 | 256 | 512
    ) {
        smooth
    } else if let Some((base, r)) = match smooth {
        48 => Some((12, 4)),
        96 => Some((12, 8)),
        768 => Some((12, 64)),
        72 => Some((24, 3)),
        288 => Some((32, 9)),
        108 => Some((18, 6)),
        _ => None,
    } {
        if r == 64 {
            order.extend([8, 8]);
        } else {
            order.push(r);
        }
        base
    } else if a >= 4 {
        match (b, a % 3) {
            (0, 0) => 512,
            (0, 1) => 128,
            (0, _) => 256,
            (1, 0) => 24,
            (1, 1) => {
                order.push(12);
                32
            }
            (1, _) => {
                order.extend([12, 16]);
                32
            }
            (2, 0) => {
                order.push(16);
                36
            }
            (2, 2) => 18,
            _ => 36,
        }
    } else if b >= 3 {
        match a {
            0 if b > 10 && b % 2 == 0 => 9,
            0 => 27,
            2 if b % 2 == 0 || b > 10 => 36,
            _ => 18,
        }
    } else if e > 0 {
        11
    } else if d > 0 {
        7
    } else if c > 0 {
        5
    } else {
        smooth
    };
    let left = n / (base * order.iter().product::<usize>());
    if matches!(left, 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 12 | 16) {
        order.push(left);
    } else if left > 1 {
        let ([mut twos, mut threes, fives, sevens, elevens], _) = split(left);
        // Cover the smooth part with 8s, 9s and 12s where possible.
        let (mut twelve, mut six) = (0, 0);
        for x in 0..=threes.min(twos / 2) {
            for y in 0..=3.min(threes - x).min(twos - 2 * x) {
                if (twos - 2 * x - y) % 3 == 0 && (threes - x - y) % 2 == 0 {
                    twelve = x;
                    six = y;
                }
            }
        }
        if (twos == 1 && threes != 0) || (twos > 1 && threes == 1 && twelve == 0) {
            six = 1;
        }
        twos -= 2 * twelve + six;
        threes -= twelve + six;
        if twos % 3 == 1 && twos > 1 {
            order.push(16);
            twos -= 4;
        }
        for (r, count) in [
            (12, twelve),
            (11, elevens),
            (9, threes / 2),
            (8, twos / 3),
            (7, sevens),
            (6, six),
            (5, fives),
            (4, twos % 3 / 2),
            (3, threes % 2),
            (2, u32::from(twos % 3 == 1)),
        ] {
            order.extend(std::iter::repeat_n(r, count as usize));
        }
    }
    order.reverse();
    let outer = order.len();
    match base {
        8 => order.extend([2, 4]),
        9 => order.extend([3, 3]),
        12 => order.extend([4, 3]),
        16 => order.extend([4, 4]),
        18 => order.extend([6, 3]),
        24 => order.extend([4, 6]),
        27 => order.extend([3, 9]),
        32 => order.extend([4, 8]),
        36 => order.extend([6, 6]),
        64 => order.extend([8, 8]),
        128 => order.extend([8, 16]),
        256 => order.extend([8, 32]),
        512 => order.extend([16, 32]),
        1 => (),
        _ => order.push(base),
    }
    debug_assert_eq!(order.iter().product::<usize>(), n);
    (order, outer)
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn nine<L: Lanes>(r: [Batch<L>; 9], w: &[Root; 16]) -> [Batch<L>; 9] {
    let a = three([r[0], r[3], r[6]]);
    let b = three([r[1], r[4], r[7]]);
    let c = three([r[2], r[5], r[8]]);
    let x = three([a[0], b[0], c[0]]);
    let y = three([a[1], b[1].twiddle(w[0], false), c[1].twiddle(w[1], false)]);
    let z = three([a[2], b[2].twiddle(w[1], false), c[2].twiddle(w[3], false)]);
    [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn twelve<L: Lanes>(r: [Batch<L>; 12]) -> [Batch<L>; 12] {
    let a = four([r[0], r[3], r[6], r[9]]);
    let b = four([r[4], r[7], r[10], r[1]]);
    let c = four([r[8], r[11], r[2], r[5]]);
    // Good-Thomas ordering. Keep the four triples explicit so each
    // multiply-add stays inside the feature-enabled caller.
    let x = three([a[0], b[0], c[0]]);
    let y = three([a[1], b[1], c[1]]);
    let z = three([a[2], b[2], c[2]]);
    let t = three([a[3], b[3], c[3]]);
    [
        x[0], y[1], z[2], t[0], x[1], y[2], z[0], t[1], x[2], y[0], z[1], t[2],
    ]
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn power_of_two<const N: usize, L: Lanes>(r: [Batch<L>; N], roots: &[Root; 16]) -> [Batch<L>; N] {
    let stride = N / 4;
    let mut mid = [[Batch::default(); 4]; 8];
    for i in 0..stride {
        mid[i] = four(from_fn(|j| r[i + stride * j]));
        for j in 1..4 {
            let x = mid[i][j];
            let k = i * j * 32 / N;
            let h = std::f64::consts::FRAC_1_SQRT_2;
            mid[i][j] = match k {
                0 => x,
                4 => (x.rotate() + x).scale(h),
                8 => x.rotate(),
                12 => (x.rotate() - x).scale(h),
                _ => {
                    let (a, b) = roots[k % 8];
                    x.twiddle(
                        match k / 8 {
                            0 => (a, b),
                            1 => (b, -a),
                            _ => (-a, -b),
                        },
                        true,
                    )
                }
            };
        }
    }
    let mut out = [Batch::default(); N];
    for j in 0..4 {
        if N == 16 {
            let row = four(from_fn(|i| mid[i][j]));
            for i in 0..4 {
                out[j + 4 * i] = row[i];
            }
        } else {
            let row = eight(from_fn(|i| mid[i][j]));
            for i in 0..8 {
                out[j + 4 * i] = row[i];
            }
        }
    }
    out
}

// Pair conjugate roots to share the sums and differences of opposite
// inputs. 11 uses fused arithmetic, the larger prime kernels do not.
#[cfg_attr(not(debug_assertions), inline(always))]
fn prime<const N: usize, L: Lanes>(
    r: [Batch<L>; N],
    roots: &[Root; 16],
    base: bool,
) -> [Batch<L>; N] {
    let mut out = [Batch::default(); N];
    let mut sums = out;
    let mut diffs = out;
    out[0] = r[0];
    for j in 1..=N / 2 {
        sums[j] = r[j] + r[N - j];
        diffs[j] = (r[N - j] - r[j]).rotate();
        out[0] = out[0] + sums[j];
    }
    if N == 11 {
        out[0] = if base {
            (r[0] + sums[5]) + ((sums[1] + sums[2]) + (sums[3] + sums[4]))
        } else {
            ((r[0] + sums[1]) + (sums[2] + sums[3])) + (sums[4] + sums[5])
        };
        // Make each root index constant so the five fused chains have
        // no per-lane modulus or sign branch in a radix-11 pass.
        macro_rules! column {
            ($k:literal) => {{
                let mut a = r[0];
                let mut b = Batch::default();
                for j in 1..=5 {
                    let idx = j * $k % 11;
                    let (re, im) = roots[idx.min(11 - idx) - 1];
                    a = sums[j].madd(re, a);
                    b = diffs[j].madd(if idx > 5 { -im } else { im }, b);
                }
                out[$k] = a + b;
                out[11 - $k] = a - b;
            }};
        }
        column!(1);
        column!(2);
        column!(3);
        column!(4);
        column!(5);
        return out;
    }
    for k in 1..=N / 2 {
        let mut a = r[0];
        let mut b = Batch::default();
        for j in 1..=N / 2 {
            let idx = j * k % N;
            let (re, im) = roots[idx.min(N - idx) - 1];
            let im = if idx > N / 2 { -im } else { im };
            a = a + sums[j].scale(re);
            b = b + diffs[j].scale(im);
        }
        out[k] = a + b;
        out[N - k] = a - b;
    }
    out
}

impl Spectrum {
    pub(super) fn new(n: usize) -> Self {
        let (radices, outer) = factors(n);
        let mut len = n;
        let mut stages = Vec::with_capacity(radices.len());
        let mut convolution = None;
        for (index, &radix) in radices.iter().enumerate() {
            let stride = len / radix;
            if radix > 32 {
                convolution = Some(Box::new(Convolution::new(radix)));
            }
            let mut twiddles = Vec::new();
            if stride > 1 {
                twiddles.reserve_exact(stride * (radix - 1));
                for i in 0..stride {
                    for j in 1..radix {
                        twiddles.push(root(i * j, len));
                    }
                }
            }
            let mut roots = [(0., 0.); 16];
            match radix {
                16 | 32 => {
                    for (k, w) in roots[..8].iter_mut().enumerate() {
                        *w = root(k, 32);
                    }
                }
                5 | 7 | 9 | 11 | 13 | 17 | 19 | 23 | 29 | 31 => {
                    for (k, w) in roots[..radix / 2].iter_mut().enumerate() {
                        *w = root(k + 1, radix);
                    }
                }
                _ => {}
            }
            stages.push(Stage {
                len,
                radix,
                scalar: len == 6 && index == outer,
                base: index >= outer || radix == 16,
                roots,
                twiddles,
            });
            len = stride;
        }
        let bins = (0..n)
            .map(|mut i| {
                let mut slot = 0;
                for &radix in &radices {
                    slot = slot * radix + i % radix;
                    i /= radix;
                }
                slot
            })
            .collect();
        Self {
            stages,
            bins,
            data: vec![Batch::default(); n],
            convolution,
        }
    }
    pub(super) fn compute(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        mut out: Output<'_>,
    ) {
        out.check(self.data.len() / 2 + 1, cols);
        let out = &mut out;
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: the features of each function are checked at runtime.
            // FMA implies AVX.
            return unsafe {
                if is_x86_feature_detected!("avx2") {
                    self.run_avx2(samples, window, step, cols, out)
                } else {
                    self.run_fma(samples, window, step, cols, out)
                }
            };
        }
        self.run(samples, window, step, cols, out)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn run_fma(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut Output<'_>,
    ) {
        self.run(samples, window, step, cols, out)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut Output<'_>,
    ) {
        for col in (0..cols).step_by(4) {
            let count = (cols - col).min(4);
            let [a, b, c, d] = channels(samples, window.len(), step, col, count);
            let inputs = a.iter().zip(b).zip(c).zip(d);
            for ((((&a, &b), &c), &d), (&w, x)) in inputs.zip(window.iter().zip(&mut self.data)) {
                // The first stage does not read the imaginary parts.
                x.re = [a, b, c, d].map(|v| f64::from(v) * w);
            }
            self.forward(true);
            let log_power = |idx: usize| {
                let Batch { re, im } = self.data[idx];
                let power: [f64; 4] =
                    from_fn(|i| re[i].mul_add(re[i], im[i] * im[i]) + super::bias::EPS);
                power.map(f64::log2)
            };
            match out {
                Output::Spectrogram(out) => {
                    for (&idx, row) in self.bins.iter().zip(out.chunks_exact_mut(cols)) {
                        row[col..col + count].copy_from_slice(&log_power(idx)[..count]);
                    }
                }
                Output::Digest {
                    weights,
                    digest,
                    acc,
                    delta,
                } => {
                    // Preserve row order, accumulating four columns in parallel.
                    let mut sum = [0.; 4];
                    for (r, (&idx, &weight)) in self.bins.iter().zip(*weights).enumerate() {
                        let row = log_power(idx).map(|v| v * weight);
                        let start = r * cols + col;
                        for i in 0..4 {
                            sum[i] += row[i];
                        }
                        if !acc.is_empty() {
                            for (acc, v) in acc[start..start + count].iter_mut().zip(row) {
                                *acc += v;
                            }
                        }
                        if !delta.is_empty() {
                            delta[start..start + count].copy_from_slice(&row[..count]);
                        }
                    }
                    digest[col..col + count].copy_from_slice(&sum[..count]);
                }
            }
        }
    }
    /// The same steps as run, with explicit vectors around the transform.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn run_avx2(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut Output<'_>,
    ) {
        use crate::log2::{lanes, log2_rows};
        use std::arch::x86_64::*;
        for col in (0..cols).step_by(4) {
            let count = (cols - col).min(4);
            let input = channels(samples, window.len(), step, col, count);
            load_windowed(input, window, &mut self.data);
            self.forward(true);
            let data = &self.data[..];
            let power = |idx: usize| {
                let v: &Batch = &data[idx];
                // SAFETY: both fields hold four f64 values.
                let (re, im) = unsafe {
                    (
                        _mm256_loadu_pd(v.re.as_ptr()),
                        _mm256_loadu_pd(v.im.as_ptr()),
                    )
                };
                let power = _mm256_fmadd_pd(re, re, _mm256_mul_pd(im, im));
                _mm256_add_pd(power, _mm256_set1_pd(super::bias::EPS))
            };
            // The first bin sums all samples, so it is only finite if they are, and
            // then no power can overflow. EPS keeps them all above zero.
            let regular = lanes(power(self.bins[0])).iter().all(|x| x.is_finite());
            match out {
                Output::Spectrogram(out) => {
                    let bins = &self.bins[..out.len() / cols];
                    log2_rows(
                        bins.len(),
                        regular,
                        |r| power(bins[r]),
                        |r, v| {
                            let start = r * cols + col;
                            out[start..start + count].copy_from_slice(&lanes(v)[..count]);
                        },
                    );
                }
                Output::Digest {
                    weights,
                    digest,
                    acc,
                    delta,
                } => {
                    // Preserve row order, accumulating four columns in parallel.
                    let bins = &self.bins[..weights.len()];
                    let mut sum = _mm256_setzero_pd();
                    let mut weigh = |r: usize, v| {
                        let row = _mm256_mul_pd(v, _mm256_set1_pd(weights[r]));
                        sum = _mm256_add_pd(sum, row);
                        row
                    };
                    if acc.is_empty() && delta.is_empty() {
                        log2_rows(
                            bins.len(),
                            regular,
                            |r| power(bins[r]),
                            |r, v| {
                                weigh(r, v);
                            },
                        );
                    } else {
                        log2_rows(
                            bins.len(),
                            regular,
                            |r| power(bins[r]),
                            |r, v| {
                                let row = lanes(weigh(r, v));
                                let start = r * cols + col;
                                if !acc.is_empty() {
                                    for (acc, v) in acc[start..start + count].iter_mut().zip(row) {
                                        *acc += v;
                                    }
                                }
                                if !delta.is_empty() {
                                    delta[start..start + count].copy_from_slice(&row[..count]);
                                }
                            },
                        );
                    }
                    digest[col..col + count].copy_from_slice(&lanes(sum)[..count]);
                }
            }
        }
    }
}

/// The windows of up to four adjacent columns. Spare lanes repeat the last.
#[cfg_attr(not(debug_assertions), inline(always))]
fn channels(samples: &[f32], n: usize, step: usize, col: usize, count: usize) -> [&[f32]; 4] {
    from_fn(|lane| {
        let pos = (col + lane.min(count - 1)) * step;
        &samples[pos..pos + n]
    })
}

/// Transpose four channels into lanes and apply the window. The first stage
/// does not read the imaginary parts, so they are left as they are.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn load_windowed(input: [&[f32]; 4], window: &[f64], data: &mut [Batch]) {
    use std::arch::x86_64::*;
    let (blocks, tail) = data.as_chunks_mut::<4>();
    let (weights, weights_tail) = window.as_chunks::<4>();
    let blocks_len = blocks.len();
    let [a, b, c, d] = input.map(|x| x.as_chunks::<4>().0);
    let rows = a.iter().zip(b).zip(c).zip(d);
    for ((((a, b), c), d), (w, out)) in rows.zip(weights.iter().zip(blocks)) {
        // SAFETY: each array holds four f32 values.
        let load = |x: &[f32; 4]| _mm256_cvtps_pd(unsafe { _mm_loadu_ps(x.as_ptr()) });
        let (a, b, c, d) = (load(a), load(b), load(c), load(d));
        let (ab0, ab1) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
        let (cd0, cd1) = (_mm256_unpacklo_pd(c, d), _mm256_unpackhi_pd(c, d));
        let rows = [
            _mm256_permute2f128_pd::<0x20>(ab0, cd0),
            _mm256_permute2f128_pd::<0x20>(ab1, cd1),
            _mm256_permute2f128_pd::<0x31>(ab0, cd0),
            _mm256_permute2f128_pd::<0x31>(ab1, cd1),
        ];
        for i in 0..4 {
            let value = _mm256_mul_pd(rows[i], _mm256_set1_pd(w[i]));
            // SAFETY: the field holds four f64 values.
            unsafe { _mm256_storeu_pd(out[i].re.as_mut_ptr(), value) };
        }
    }
    for (i, (x, &w)) in tail.iter_mut().zip(weights_tail).enumerate() {
        x.re = input.map(|x| f64::from(x[blocks_len * 4 + i]) * w);
    }
}

struct Convolution {
    inner: Spectrum,
    multiplier: Vec<Root>,
    work: Vec<Batch>,
    permutation: Vec<usize>,
    chirp: Vec<Root>,
}

// Rader for primes with smooth p-1, otherwise Bluestein with the smallest
// suitable 2^a 3^b convolution. Both use a second forward transform on
// conjugated values so one plan and scratch buffer suffice.
fn generator(p: usize) -> Option<usize> {
    if !matches!(split(p - 1).1, 1 | 13 | 17 | 19 | 23 | 29 | 31) {
        return None;
    }
    let mut d = 2;
    while d <= p / d {
        if p.is_multiple_of(d) {
            return None;
        }
        d += 1;
    }
    (2..p).find(|&g| {
        let mut x = 1;
        for _ in 1..p - 1 {
            x = x * g % p;
            if x == 1 {
                return false;
            }
        }
        true
    })
}
fn padded(n: usize) -> usize {
    let min = 2 * n - 1;
    let mut best = min.next_power_of_two();
    let mut x = 4;
    let mut power3 = 0;
    while x <= best {
        let mut v = x;
        while v < min {
            v *= 2;
        }
        let twos = v.trailing_zeros();
        if (power3 >= 1 || twos <= 13) && (power3 >= 4 || twos <= 14) {
            best = best.min(v);
        }
        x *= 3;
        power3 += 1;
    }
    best
}
impl Convolution {
    fn new(n: usize) -> Self {
        let g = generator(n);
        let m = if g.is_some() { n - 1 } else { padded(n) };
        let mut inner = Spectrum::new(m);
        let mut permutation = Vec::new();
        let mut chirp = Vec::new();
        let scale = 1. / m as f64;
        let value = |(x, y): Root| Batch {
            re: [x * scale; 4],
            im: [y * scale; 4],
        };
        if let Some(g) = g {
            let mut k = 1;
            permutation.reserve_exact(m);
            for i in 0..m {
                permutation.push(k);
                inner.data[(m - i) % m] = value(root(k, n));
                k = (k * g) % n;
            }
        } else {
            chirp.reserve_exact(n);
            for i in 0..n {
                let (x, y) = root(((i as u128 * i as u128) % (2 * n) as u128) as usize, 2 * n);
                chirp.push((x, y));
                inner.data[i] = value((x, -y));
                if i != 0 {
                    inner.data[m - i] = inner.data[i];
                }
            }
        }
        inner.forward(false);
        let multiplier = inner
            .bins
            .iter()
            .map(|&i| (inner.data[i].re[0], -inner.data[i].im[0]))
            .collect();
        Self {
            inner,
            multiplier,
            work: vec![Batch::default(); m],
            permutation,
            chirp,
        }
    }
    fn apply(&mut self, data: &mut [Batch]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: guarded by the runtime feature check.
            return unsafe { self.apply_fma(data) };
        }
        self.run(data)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn apply_fma(&mut self, data: &mut [Batch]) {
        self.run(data)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run(&mut self, data: &mut [Batch]) {
        let inner = &mut self.inner;
        let m = inner.data.len();
        let rader = !self.permutation.is_empty();
        if rader {
            for (v, &i) in inner
                .data
                .iter_mut()
                .zip(self.permutation.iter().cycle().skip(1))
            {
                *v = data[i];
            }
        } else {
            for (i, (&x, &tw)) in data.iter().zip(&self.chirp).enumerate() {
                inner.data[i] = x.twiddle(tw, i + 1 < data.len());
            }
            inner.data[data.len()..].fill(Batch::default());
        }
        inner.forward(false);
        for ((v, &i), &tw) in self.work.iter_mut().zip(&inner.bins).zip(&self.multiplier) {
            *v = inner.data[i].conj().twiddle(tw, true);
        }
        if rader {
            self.work[0] = self.work[0] + data[0].conj();
            data[0] = data[0] + inner.data[0];
        }
        std::mem::swap(&mut self.work, &mut inner.data);
        inner.forward(false);
        if rader {
            for (i, &idx) in self.permutation.iter().enumerate() {
                data[idx] = inner.data[inner.bins[m - 1 - i]].conj();
            }
        } else {
            for ((v, &i), &tw) in data.iter_mut().zip(&inner.bins).zip(&self.chirp) {
                *v = inner.data[i].conj().twiddle(tw, true);
            }
        }
    }
}
impl Spectrum {
    /// Transforms of real input ignore the imaginary parts of the data and
    /// leave out the outputs above the half spectrum.
    fn forward(&mut self, real: bool) {
        #[cfg(target_arch = "x86_64")]
        let fma = is_x86_feature_detected!("fma");
        let data = &mut self.data[..];
        let last = self.stages.len() - 1;
        for (i, stage) in self.stages.iter().enumerate() {
            if real && i == 0 && i == last {
                for v in &mut *data {
                    v.im = [0.; 4];
                }
            }
            if let (true, Some(conv)) = (stage.radix > 32, &mut self.convolution) {
                for block in data.chunks_exact_mut(stage.radix) {
                    conv.apply(block);
                }
                continue;
            }
            let pass = match (i, real) {
                (i, true) if i == last => Pass::HalfLast,
                (i, false) if i == last => Pass::Last,
                (0, true) => Pass::Real,
                _ => Pass::Middle,
            };
            #[cfg(target_arch = "x86_64")]
            if fma {
                // SAFETY: guarded by the runtime feature check.
                unsafe { run_pass_fma(pass, stage, data) };
                continue;
            }
            run_pass(pass, stage, data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(n: usize) -> Vec<f32> {
        (0..n + 48)
            .map(|i| (((i * 157 + 3) * (i + 1)) % 1031) as f32 - 512.)
            .collect()
    }
    #[test]
    fn four_lanes_and_tail_match_a_direct_transform() {
        for n in [
            8, 11, 13, 16, 24, 32, 37, 49, 61, 72, 83, 121, 220, 320, 441, 480, 529, 661, 882, 960,
        ] {
            let samples = input(n);
            let window = vec![1.; n];
            let mut fft = Spectrum::new(n);
            let mut output = vec![0.; (n / 2 + 1) * 7];
            fft.compute(&samples, &window, 8, 7, Output::Spectrogram(&mut output));
            for k in [0, 1, n / 3, n / 2] {
                for col in 0..7 {
                    let mut sum = (0., 0.);
                    for j in 0..n {
                        let x = f64::from(samples[col * 8 + j]);
                        let w = root(k * j, n);
                        sum.0 += x * w.0;
                        sum.1 += x * w.1;
                    }
                    let expected = (sum.0 * sum.0 + sum.1 * sum.1 + crate::bias::EPS).log2();
                    assert!(
                        (output[k * 7 + col] - expected).abs() < 1e-8,
                        "n={n} bin={k} col={col}"
                    );
                }
            }
            let weights: Vec<_> = (0..=n / 2).map(|i| i as f64 / 13.).collect();
            let mut digest = [0.; 7];
            let mut acc = vec![1.; output.len()];
            let mut delta = vec![9.; output.len()];
            for matrices in [false, true] {
                fft.compute(
                    &samples,
                    &window,
                    8,
                    7,
                    Output::Digest {
                        weights: &weights,
                        digest: &mut digest,
                        acc: if matrices { &mut acc } else { &mut [] },
                        delta: if matrices { &mut delta } else { &mut [] },
                    },
                );
                for col in 0..7 {
                    let expected = weights
                        .iter()
                        .enumerate()
                        .fold(0., |acc, (k, &w)| acc + output[k * 7 + col] * w);
                    assert_eq!(digest[col], expected);
                }
            }
            for (i, v) in output.iter().enumerate() {
                assert_eq!(delta[i], v * weights[i / 7]);
                assert_eq!(acc[i], 1. + delta[i]);
            }
        }
    }

    // Reference hashes include the platform's trigonometry and log2.
    #[cfg(all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"))]
    #[test]
    fn matches_rustfft_6_4_1_avx_power_bits() {
        for (n, expected) in [
            (13, 0x6fa6d74cde42dab1),
            (128, 0x0c3cd81f8d37135c),
            (220, 0x8622587833fdc4cd),
            (320, 0x9f409b4140ce1d50),
            (384, 0x48de3456917306d4),
            (441, 0x6ccac4e048023d5f),
            (480, 0x08506c83024ab82c),
            (529, 0xefc1b76ebf0b6f5b),
            (661, 0x4a6c11c64dd59312),
            (882, 0x8bc2e5617d986e3c),
            (960, 0x126e3d34f3e88d4c),
            (2048, 0x987bc51c05e32bfa),
        ] {
            let mut output = vec![0.; (n / 2 + 1) * 4];
            let out = Output::Spectrogram(&mut output);
            Spectrum::new(n).compute(&input(n), &vec![1.; n], 8, 4, out);
            let mut hash = 0u64;
            for col in 0..4 {
                for row in output.as_chunks::<4>().0 {
                    hash = hash.wrapping_mul(127) ^ row[col].to_bits();
                }
            }
            assert_eq!(hash, expected, "n={n}");
        }
    }
}
