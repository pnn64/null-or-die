//! Forward transforms for the spectrogram. Four adjacent windows share a
//! plan and occupy separate lanes. Keep intermediate bins in digit-reversed
//! order and fuse the final permutation with the half-spectrum power pass.
//! Arithmetic order follows the f64 AVX butterflies in RustFFT 6.4.1.
use std::array::from_fn;
use std::ops::{Add, Sub};

#[derive(Clone, Copy, Default)]
#[repr(C, align(32))]
struct Batch<const AVX: bool = false> {
    re: [f64; 4],
    im: [f64; 4],
}

// The only construction of a vector batch is in forward_fma after
// feature detection. Using explicit intrinsics here prevents large
// radix kernels from falling back to four separate scalar operations.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm256_add_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_sub_pd, _mm256_xor_pd,
};
#[cfg(target_arch = "x86_64")]
macro_rules! vector {
    ($op:ident, $($arg:expr),+) => {{
        // SAFETY: the AVX specialization requires FMA. Both types have
        // four contiguous f64 lanes and all bit patterns are valid.
        unsafe {
            use std::{arch::x86_64::__m256d, mem::transmute};
            transmute::<__m256d, [f64; 4]>($op($(transmute::<[f64; 4], __m256d>($arg)),+))
        }
    }};
}

impl<const AVX: bool> Add for Batch<AVX> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn add(self, r: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if AVX {
            return Self {
                re: vector!(_mm256_add_pd, self.re, r.re),
                im: vector!(_mm256_add_pd, self.im, r.im),
            };
        }
        Self {
            re: from_fn(|i| self.re[i] + r.re[i]),
            im: from_fn(|i| self.im[i] + r.im[i]),
        }
    }
}
impl<const AVX: bool> Sub for Batch<AVX> {
    type Output = Self;
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn sub(self, r: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if AVX {
            return Self {
                re: vector!(_mm256_sub_pd, self.re, r.re),
                im: vector!(_mm256_sub_pd, self.im, r.im),
            };
        }
        Self {
            re: from_fn(|i| self.re[i] - r.re[i]),
            im: from_fn(|i| self.im[i] - r.im[i]),
        }
    }
}

type Root = (f64, f64);
fn root(k: usize, n: usize) -> Root {
    let a = (-std::f64::consts::TAU / n as f64) * k as f64;
    (a.cos(), a.sin())
}
impl<const AVX: bool> Batch<AVX> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn rotate(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if AVX {
            return Self {
                re: self.im,
                im: vector!(_mm256_xor_pd, self.re, [-0.; 4]),
            };
        }
        Self {
            re: self.im,
            im: self.re.map(|x| -x),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn scale(self, x: f64) -> Self {
        #[cfg(target_arch = "x86_64")]
        if AVX {
            return Self {
                re: vector!(_mm256_mul_pd, self.re, [x; 4]),
                im: vector!(_mm256_mul_pd, self.im, [x; 4]),
            };
        }
        Self {
            re: self.re.map(|v| v * x),
            im: self.im.map(|v| v * x),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn madd(self, x: f64, add: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        if AVX {
            return Self {
                re: vector!(_mm256_fmadd_pd, self.re, [x; 4], add.re),
                im: vector!(_mm256_fmadd_pd, self.im, [x; 4], add.im),
            };
        }

        Self {
            re: from_fn(|i| self.re[i].mul_add(x, add.re[i])),
            im: from_fn(|i| self.im[i].mul_add(x, add.im[i])),
        }
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn twiddle(self, (x, y): Root, base: bool) -> Self {
        // Multiplication order determines which product is rounded before FMA.
        #[cfg(target_arch = "x86_64")]
        if AVX {
            let re = {
                let term = vector!(_mm256_mul_pd, [-y; 4], self.im);
                vector!(_mm256_fmadd_pd, [x; 4], self.re, term)
            };
            let im = if base {
                let term = vector!(_mm256_mul_pd, [x; 4], self.im);
                vector!(_mm256_fmadd_pd, [y; 4], self.re, term)
            } else {
                let term = vector!(_mm256_mul_pd, [y; 4], self.re);
                vector!(_mm256_fmadd_pd, [x; 4], self.im, term)
            };
            return Self { re, im };
        }
        let re = from_fn(|i| x.mul_add(self.re[i], -y * self.im[i]));
        let im = if base {
            from_fn(|i| y.mul_add(self.re[i], x * self.im[i]))
        } else {
            from_fn(|i| x.mul_add(self.im[i], y * self.re[i]))
        };
        Self { re, im }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
fn three<const AVX: bool>([a, b, c]: [Batch<AVX>; 3]) -> [Batch<AVX>; 3] {
    let (x, y) = (-0.4999999999999998, -0.8660254037844387);
    let sum = b + c;
    let mid = sum.madd(x, a);
    let diff = (b - c).rotate();
    [a + sum, diff.madd(-y, mid), diff.madd(y, mid)]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn four<const AVX: bool>([a, b, c, d]: [Batch<AVX>; 4]) -> [Batch<AVX>; 4] {
    let x = a + c;
    let y = b + d;
    let u = a - c;
    let v = (b - d).rotate();
    [x + y, u + v, x - y, u - v]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn six<const AVX: bool>(r: [Batch<AVX>; 6], scalar: bool) -> [Batch<AVX>; 6] {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn triple<const AVX: bool>([a, b, c]: [Batch<AVX>; 3], scalar: bool) -> [Batch<AVX>; 3] {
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
fn eight<const AVX: bool>(r: [Batch<AVX>; 8]) -> [Batch<AVX>; 8] {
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
fn five<const AVX: bool>(r: [Batch<AVX>; 5], w: &[Root; 16], base: bool) -> [Batch<AVX>; 5] {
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
fn seven<const AVX: bool>(r: [Batch<AVX>; 7], w: &[Root; 16], base: bool) -> [Batch<AVX>; 7] {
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
macro_rules! stage {
    ($stage:expr,$data:expr,$r:literal,|$input:ident|$body:expr) => {{
        let stage = $stage;
        let stride = stage.len / $r;
        if stride == 1 {
            for block in $data.as_chunks_mut::<$r>().0 {
                let $input = *block;
                *block = $body;
            }
        } else {
            for block in $data.chunks_exact_mut(stage.len) {
                for (i, tw) in stage
                    .twiddles
                    .as_chunks::<{ $r - 1 }>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let $input: [_; $r] = from_fn(|j| block[i + j * stride]);
                    let result = $body;
                    block[i] = result[0];
                    for j in 1..$r {
                        block[i + j * stride] = result[j].twiddle(tw[j - 1], stage.base);
                    }
                }
            }
        }
    }};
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
fn nine<const AVX: bool>(r: [Batch<AVX>; 9], w: &[Root; 16]) -> [Batch<AVX>; 9] {
    let a = three([r[0], r[3], r[6]]);
    let b = three([r[1], r[4], r[7]]);
    let c = three([r[2], r[5], r[8]]);
    let x = three([a[0], b[0], c[0]]);
    let y = three([a[1], b[1].twiddle(w[0], false), c[1].twiddle(w[1], false)]);
    let z = three([a[2], b[2].twiddle(w[1], false), c[2].twiddle(w[3], false)]);
    [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]
}
#[cfg_attr(not(debug_assertions), inline(always))]
fn twelve<const AVX: bool>(r: [Batch<AVX>; 12]) -> [Batch<AVX>; 12] {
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
fn power<const N: usize, const AVX: bool>(
    r: [Batch<AVX>; N],
    roots: &[Root; 16],
) -> [Batch<AVX>; N] {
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
fn prime<const N: usize, const AVX: bool>(
    r: [Batch<AVX>; N],
    roots: &[Root; 16],
    base: bool,
) -> [Batch<AVX>; N] {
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
        out: &mut [f64],
    ) {
        self.compute_into(samples, window, step, cols, out, None);
    }
    pub(super) fn digest(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        weights: &[f64],
        out: &mut [f64],
    ) {
        self.compute_into(samples, window, step, out.len(), out, Some(weights));
    }
    fn compute_into(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut [f64],
        weights: Option<&[f64]>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: FMA and its AVX prerequisite have been checked at runtime.
            return unsafe { self.compute_fma(samples, window, step, cols, out, weights) };
        }
        self.run(samples, window, step, cols, out, weights)
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn compute_fma(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut [f64],
        weights: Option<&[f64]>,
    ) {
        self.run(samples, window, step, cols, out, weights)
    }
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn run(
        &mut self,
        samples: &[f32],
        window: &[f64],
        step: usize,
        cols: usize,
        out: &mut [f64],
        weights: Option<&[f64]>,
    ) {
        let n = window.len();
        for col in (0..cols).step_by(4) {
            let count = (cols - col).min(4);
            let channels: [&[f32]; 4] = from_fn(|lane| {
                let pos = (col + lane.min(count - 1)) * step;
                &samples[pos..pos + n]
            });
            let [a, b, c, d] = channels;
            let inputs = a.iter().zip(b).zip(c).zip(d);
            for ((((&a, &b), &c), &d), (&w, x)) in inputs.zip(window.iter().zip(&mut self.data)) {
                *x = Batch {
                    re: [a, b, c, d].map(|v| f64::from(v) * w),
                    im: [0.; 4],
                };
            }
            self.forward();
            let data = &self.data;
            let log_power = |idx: usize| {
                let v = data[idx];
                let power: [f64; 4] =
                    from_fn(|i| v.re[i].mul_add(v.re[i], v.im[i] * v.im[i]) + super::bias::EPS);
                power.map(f64::log2)
            };
            if let Some(weights) = weights {
                // Preserve row order, accumulating four columns in parallel.
                let mut sum = [0.; 4];
                for (&idx, &weight) in self.bins.iter().zip(weights) {
                    let row = log_power(idx);
                    for i in 0..4 {
                        sum[i] += row[i] * weight;
                    }
                }
                out[col..col + count].copy_from_slice(&sum[..count]);
            } else {
                for (&idx, row) in self.bins.iter().zip(out.chunks_exact_mut(cols)) {
                    row[col..col + count].copy_from_slice(&log_power(idx)[..count]);
                }
            }
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn transform<const AVX: bool>(&mut self) {
        let n = self.data.len();
        // SAFETY: the const parameter affects arithmetic only. Layout is
        // identical, and the original slice remains exclusively borrowed.
        let data = unsafe {
            std::slice::from_raw_parts_mut(self.data.as_mut_ptr().cast::<Batch<AVX>>(), n)
        };
        for stage in &self.stages {
            match stage.radix {
                2 => stage!(stage, data, 2, |x| [x[0] + x[1], x[0] - x[1]]),
                3 => stage!(stage, data, 3, |x| three(x)),
                4 => stage!(stage, data, 4, |x| four(x)),
                5 => stage!(stage, data, 5, |x| five(x, &stage.roots, stage.base)),
                6 if stage.scalar => stage!(stage, data, 6, |x| six(x, true)),
                6 => stage!(stage, data, 6, |x| six(x, false)),
                7 => stage!(stage, data, 7, |x| seven(x, &stage.roots, stage.base)),
                8 => stage!(stage, data, 8, |x| eight(x)),
                9 => stage!(stage, data, 9, |x| nine(x, &stage.roots)),
                11 => stage!(stage, data, 11, |x| prime(x, &stage.roots, stage.base)),
                12 => stage!(stage, data, 12, |x| twelve(x)),
                16 => stage!(stage, data, 16, |x| power(x, &stage.roots)),
                32 => stage!(stage, data, 32, |x| power(x, &stage.roots)),
                13 => stage!(stage, data, 13, |x| prime(x, &stage.roots, true)),
                17 => stage!(stage, data, 17, |x| prime(x, &stage.roots, true)),
                19 => stage!(stage, data, 19, |x| prime(x, &stage.roots, true)),
                23 => stage!(stage, data, 23, |x| prime(x, &stage.roots, true)),
                29 => stage!(stage, data, 29, |x| prime(x, &stage.roots, true)),
                31 => stage!(stage, data, 31, |x| prime(x, &stage.roots, true)),
                r => {
                    debug_assert_eq!(r, stage.len);
                    let conv = self.convolution.as_mut().unwrap();
                    for block in data.chunks_exact_mut(r) {
                        // SAFETY: restore the storage type for the nested transform.
                        let block = unsafe {
                            std::slice::from_raw_parts_mut(block.as_mut_ptr().cast::<Batch>(), r)
                        };
                        conv.apply(block);
                    }
                }
            }
        }
    }
}

impl<const AVX: bool> Batch<AVX> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn conj(mut self) -> Self {
        self.im = self.im.map(|v| -v);
        self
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
        inner.forward();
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
        inner.forward();
        for ((v, &i), &tw) in self.work.iter_mut().zip(&inner.bins).zip(&self.multiplier) {
            *v = inner.data[i].conj().twiddle(tw, true);
        }
        if rader {
            self.work[0] = self.work[0] + data[0].conj();
            data[0] = data[0] + inner.data[0];
        }
        std::mem::swap(&mut self.work, &mut inner.data);
        inner.forward();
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
    fn forward(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("fma") {
            // SAFETY: guarded by the runtime feature check.
            return unsafe { self.forward_fma() };
        }
        self.transform::<false>()
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn forward_fma(&mut self) {
        self.transform::<true>()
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
            fft.compute(&samples, &window, 8, 7, &mut output);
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
            fft.digest(&samples, &window, 8, &weights, &mut digest);
            for col in 0..7 {
                let expected = weights
                    .iter()
                    .enumerate()
                    .fold(0., |acc, (k, &w)| acc + output[k * 7 + col] * w);
                assert_eq!(digest[col], expected);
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
            Spectrum::new(n).compute(&input(n), &vec![1.; n], 8, 4, &mut output);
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
