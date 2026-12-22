// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The Inverse Modified Discrete Cosine Transform, in terms of a forward FFT.
//!
//! The FFT performs the butterflies of a radix-2 decimation in time with f32
//! twiddles, so samples do not depend on how they are grouped into vectors:
//! the eight interleaved subsequences are transformed side by side, one per
//! lane, and the last three merges run along the lanes instead.

use crate::lanes::Lanes;

/// Eight complex values.
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
pub struct Block {
    pub re: [f32; 8],
    pub im: [f32; 8],
}
impl Block {
    fn new(mut at: impl FnMut(usize) -> (f32, f32)) -> Self {
        let mut block = Self::default();
        for i in 0..8 {
            (block.re[i], block.im[i]) = at(i);
        }
        block
    }
    #[inline(always)]
    fn load<V: Lanes>(&self) -> Complex<V> {
        Complex {
            re: V::load(&self.re),
            im: V::load(&self.im),
        }
    }
    #[inline(always)]
    fn store<V: Lanes>(&mut self, x: Complex<V>) {
        x.re.store(&mut self.re);
        x.im.store(&mut self.im);
    }
}

#[derive(Clone, Copy)]
struct Complex<V> {
    re: V,
    im: V,
}
impl<V: Lanes> Complex<V> {
    #[inline(always)]
    fn splat((re, im): (f32, f32)) -> Self {
        Self {
            re: V::splat(re),
            im: V::splat(im),
        }
    }
    #[inline(always)]
    fn mul(self, w: Self) -> Self {
        Self {
            re: self.re.mul(w.re).sub(self.im.mul(w.im)),
            im: self.re.mul(w.im).add(self.im.mul(w.re)),
        }
    }
    /// The sum and the difference.
    #[inline(always)]
    fn butterfly(self, r: Self) -> [Self; 2] {
        [
            Self {
                re: self.re.add(r.re),
                im: self.im.add(r.im),
            },
            Self {
                re: self.re.sub(r.re),
                im: self.im.sub(r.im),
            },
        ]
    }
}

/// The factor of bin `k` when merging into a transform of `size` points.
fn merge_twiddle(size: usize, k: usize) -> (f32, f32) {
    if size <= 32 && 4 * k == size {
        return (0.0, -1.0);
    }
    let angle = std::f64::consts::PI / (size / 2) as f64 * k as f64;
    (angle.cos() as f32, -angle.sin() as f32)
}

/// Folds eight pairs of the spectrum, from both of its ends, into complex values. This is a
/// function because a closure would not be compiled for the CPU features of its caller.
#[inline(always)]
fn pack<V: Lanes>(spec: &[[[f32; 8]; 2]], twiddle: &[Block], j: usize) -> Complex<V> {
    let [even, _] = V::load(&spec[j][0]).deinterleave(V::load(&spec[j][1]));
    let mirror = &spec[spec.len() - 1 - j];
    let [_, odd] = V::load(&mirror[0]).deinterleave(V::load(&mirror[1]));
    let (odd, w) = (odd.reverse(), twiddle[j].load::<V>());
    Complex {
        re: odd.mul(w.im).add(even.mul(w.re)).neg(),
        im: even.mul(w.im).sub(odd.mul(w.re)),
    }
}

pub struct Imdct {
    /// FFT points: half of the spectrum, a quarter of the block.
    n: usize,
    /// The twiddles before and after the FFT.
    twiddle: Vec<Block>,
    /// Factors of the passes within a lane, broadcast to all lanes.
    passes: Vec<[(f32, f32); 3]>,
    /// Factors of the merges between lanes.
    merges: Vec<[Block; 7]>,
    work: Vec<Block>,
    bins: Vec<Block>,
}

impl Imdct {
    /// `spectrum` is the number of spectral samples: a power of two, and at least 32.
    pub fn new(spectrum: usize) -> Self {
        assert!(spectrum.is_power_of_two() && spectrum >= 32);
        let n = spectrum / 2;
        let m = n / 8;
        let step = std::f64::consts::PI / spectrum as f64;
        let twiddle = |k: usize| {
            let theta = step * (1.0 / 8.0 + k as f64);
            (theta.cos() as f32, theta.sin() as f32)
        };
        let lens = std::iter::successors(Some(4), |len| Some(4 * len)).take_while(|&len| len < m);
        let mut passes = Vec::with_capacity(lens.clone().sum());
        let mut merges = Vec::new();
        if m >= 8 {
            for len in lens {
                passes.extend((0..len).map(|k| {
                    [
                        merge_twiddle(2 * len, k),
                        merge_twiddle(4 * len, k),
                        merge_twiddle(4 * len, k + len),
                    ]
                }));
            }
            merges.extend((0..m).step_by(8).map(|k| {
                [(2, 0), (4, 0), (4, 1), (8, 0), (8, 1), (8, 2), (8, 3)]
                    .map(|(size, q)| Block::new(|i| merge_twiddle(size * m, q * m + k + i)))
            }));
        }
        Self {
            n,
            twiddle: (0..m).map(|b| Block::new(|i| twiddle(8 * b + i))).collect(),
            passes,
            merges,
            work: vec![Block::default(); m],
            bins: vec![Block::default(); m],
        }
    }

    /// Transforms `spec` into the second quarter of the block, as `re`, and the last, as `im`. The
    /// first quarter is the second one negated and in reverse, and the third is the last one in
    /// reverse.
    #[inline(always)]
    pub fn imdct<V: Lanes>(&mut self, spec: &[f32]) -> &[Block] {
        assert!(spec.len() == 2 * self.n);
        if self.merges.is_empty() {
            self.small(spec);
        } else {
            self.within_lanes::<V>(spec);
            self.between_lanes::<V>();
        }
        let bins = self.bins.iter().zip(self.bins.iter().rev());
        for ((lo, hi), out) in bins.zip(self.work.as_chunks_mut::<2>().0) {
            let (lo, hi) = (lo.load::<V>(), hi.load::<V>());
            let second = lo.im.interleave(hi.re.reverse());
            let last = lo.re.interleave(hi.im.reverse());
            out[0].store(Complex {
                re: second[0],
                im: last[0],
            });
            out[1].store(Complex {
                re: second[1],
                im: last[1],
            });
        }
        &self.work
    }

    /// Packs the spectrum into complex values, and transforms each lane.
    #[inline(always)]
    fn within_lanes<V: Lanes>(&mut self, spec: &[f32]) {
        let m = self.work.len();
        let spec = spec.as_chunks::<8>().0.as_chunks::<2>().0;
        let twiddle = &self.twiddle[..];
        // Inputs are in bit-reversed order.
        let shift = usize::BITS - (m / 4).trailing_zeros();
        for (q, out) in self.work.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let j = q.reverse_bits() >> shift;
            let [a, b] = pack::<V>(spec, twiddle, j).butterfly(pack(spec, twiddle, j + m / 2));
            let [c, d] =
                pack::<V>(spec, twiddle, j + m / 4).butterfly(pack(spec, twiddle, j + 3 * m / 4));
            let d = Complex {
                re: d.im,
                im: d.re.neg(),
            };
            let ([x0, x2], [x1, x3]) = (a.butterfly(c), b.butterfly(d));
            for (out, x) in out.iter_mut().zip([x0, x1, x2, x3]) {
                out.store(x);
            }
        }
        let mut len = 4;
        let mut passes = &self.passes[..];
        while len < m {
            let (pass, rest) = passes.split_at(len);
            passes = rest;
            if 2 * len == m {
                let (even, odd) = self.work.split_at_mut(len);
                for ((x0, x1), &[w, ..]) in even.iter_mut().zip(odd).zip(pass) {
                    let odd = x1.load::<V>().mul(Complex::splat(w));
                    let [a, b] = x0.load().butterfly(odd);
                    x0.store(a);
                    x1.store(b);
                }
                break;
            }
            for block in self.work.chunks_exact_mut(4 * len) {
                let (x0, x1) = block.split_at_mut(2 * len);
                let ((x0, x1), (x2, x3)) = (x0.split_at_mut(len), x1.split_at_mut(len));
                for ((((x0, x1), x2), x3), &w) in x0.iter_mut().zip(x1).zip(x2).zip(x3).zip(pass) {
                    let w = w.map(Complex::<V>::splat);
                    let [a, b] = x0.load().butterfly(x1.load().mul(w[0]));
                    let [c, d] = x2.load().butterfly(x3.load().mul(w[0]));
                    let [y0, y2] = a.butterfly(c.mul(w[1]));
                    let [y1, y3] = b.butterfly(d.mul(w[2]));
                    x0.store(y0);
                    x1.store(y1);
                    x2.store(y2);
                    x3.store(y3);
                }
            }
            len *= 4;
        }
    }

    /// Merges the eight lanes into one transform, and applies the final twiddles.
    #[inline(always)]
    fn between_lanes<V: Lanes>(&mut self) {
        let step = self.merges.len();
        let (work, _) = self.work.as_chunks::<8>();
        for (b, (x, w)) in work.iter().zip(&self.merges).enumerate() {
            let re = V::transpose(x.each_ref().map(|x| V::load(&x.re)));
            let im = V::transpose(x.each_ref().map(|x| V::load(&x.im)));
            let x: [Complex<V>; 8] = std::array::from_fn(|i| Complex {
                re: re[i],
                im: im[i],
            });
            let w = w.each_ref().map(|w| w.load::<V>());
            // [transform][quarter of its bins], for ever fewer transforms.
            let x: [[_; 2]; 4] = std::array::from_fn(|i| x[i].butterfly(x[i + 4].mul(w[0])));
            let x: [[_; 4]; 2] = std::array::from_fn(|i| {
                let [a, c] = x[i][0].butterfly(x[i + 2][0].mul(w[1]));
                let [b, d] = x[i][1].butterfly(x[i + 2][1].mul(w[2]));
                [a, b, c, d]
            });
            for q in 0..4 {
                let bins = x[0][q].butterfly(x[1][q].mul(w[3 + q]));
                for (i, x) in [q, q + 4].into_iter().zip(bins) {
                    let w = self.twiddle[b + i * step].load::<V>();
                    self.bins[b + i * step].store(Complex {
                        re: w.re.mul(x.re).add(w.im.mul(x.im)),
                        im: w.im.mul(x.re).sub(w.re.mul(x.im)),
                    });
                }
            }
        }
    }

    /// Transforms that are too short to fill the lanes. Common encoders do not produce them.
    fn small(&mut self, spec: &[f32]) {
        let n = self.n;
        let twiddle = |i: usize| (self.twiddle[i / 8].re[i % 8], self.twiddle[i / 8].im[i % 8]);
        let mul = |x: (f32, f32), w: (f32, f32)| (x.0 * w.0 - x.1 * w.1, x.0 * w.1 + x.1 * w.0);
        let mut x: Vec<_> = (0..n)
            .map(|p| p.reverse_bits() >> (usize::BITS - n.trailing_zeros()))
            .map(|i| mul((spec[2 * i], -spec[2 * n - 1 - 2 * i]), twiddle(i)))
            .map(|(re, im)| (-re, im))
            .collect();
        let mut len = 1;
        while len < n {
            for block in x.chunks_exact_mut(2 * len) {
                for k in 0..len {
                    let (a, b) = (block[k], mul(block[k + len], merge_twiddle(2 * len, k)));
                    block[k] = (a.0 + b.0, a.1 + b.1);
                    block[k + len] = (a.0 - b.0, a.1 - b.1);
                }
            }
            len *= 2;
        }
        for (i, &(re, im)) in x.iter().enumerate() {
            let y = mul(twiddle(i), (re, -im));
            (self.bins[i / 8].re[i % 8], self.bins[i / 8].im[i % 8]) = y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::{Kernel, dispatch};
    use std::f64::consts::PI;

    struct Run<'a>(&'a [f32]);
    impl Kernel for Run<'_> {
        type Output = [Vec<f32>; 2];
        #[inline(always)]
        fn run<V: Lanes>(self) -> Self::Output {
            let mut imdct = Imdct::new(self.0.len());
            let quarters = imdct.imdct::<V>(self.0);
            [
                quarters.iter().flat_map(|x| x.re).collect(),
                quarters.iter().flat_map(|x| x.im).collect(),
            ]
        }
    }

    #[test]
    fn verify_imdct() {
        for n in [32, 64, 128, 256, 512, 1024, 2048, 4096] {
            let spec: Vec<f32> = (0..n)
                .map(|i| ((i * i * 7 + i) % 31) as f32 - 15.0)
                .collect();
            let [second, last] = dispatch(Run(&spec));
            // Every input contributes to each output, so a few of the outputs cover the sizes
            // for which the definition is slow to evaluate.
            for i in (0..n / 2).step_by(1 + n / 200) {
                let expected = |i: usize| -> f64 {
                    let phase = PI / (4 * n) as f64;
                    (spec.iter().enumerate())
                        .map(|(k, &x)| {
                            let turn = (2 * i + 1 + n) * (2 * k + 1) % (8 * n);
                            f64::from(x) * (phase * turn as f64).cos()
                        })
                        .sum()
                };
                for (actual, i) in [
                    (-second[n / 2 - 1 - i], i),
                    (second[i], n / 2 + i),
                    (last[n / 2 - 1 - i], n + i),
                    (last[i], n + n / 2 + i),
                ] {
                    let error = (f64::from(actual) - expected(i)).abs();
                    assert!(error < 2e-5 * n as f64, "{n} {i}: {error}");
                }
            }
            // Vector width must not change a single bit.
            let portable = Run(&spec).run::<[f32; 8]>();
            assert_eq!([second, last], portable, "{n}");
        }
    }
}
