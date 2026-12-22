//! Eight f32 lanes, and the CPU dispatch that selects their width. All unsafe
//! code of the decoder is here: kernels are written once against `Lanes`.
use crate::PCM_INV_SCALE;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::array::from_fn;

pub(crate) trait Lanes: Copy {
    fn load(x: &[f32; 8]) -> Self;
    fn store(self, x: &mut [f32; 8]);
    fn splat(x: f32) -> Self;
    fn add(self, r: Self) -> Self;
    fn sub(self, r: Self) -> Self;
    fn mul(self, r: Self) -> Self;
    fn neg(self) -> Self;
    /// `f32::max`: if one side is NaN, the other one.
    fn max(self, r: Self) -> Self;
    /// Rounds to what PCM16 can hold: truncating, saturating, and zero for NaN.
    fn pcm(self) -> Self;
    fn reverse(self) -> Self;
    /// `a0 b0 a1 b1 ..` as two vectors.
    fn interleave(self, r: Self) -> [Self; 2];
    /// The even, then the odd elements of the sequence `self, r`.
    fn deinterleave(self, r: Self) -> [Self; 2];
    fn transpose(rows: [Self; 8]) -> [Self; 8];
}

impl Lanes for [f32; 8] {
    #[inline(always)]
    fn load(x: &[f32; 8]) -> Self {
        *x
    }
    #[inline(always)]
    fn store(self, x: &mut [f32; 8]) {
        *x = self;
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        [x; 8]
    }
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        from_fn(|i| self[i] + r[i])
    }
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        from_fn(|i| self[i] - r[i])
    }
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        from_fn(|i| self[i] * r[i])
    }
    #[inline(always)]
    fn neg(self) -> Self {
        self.map(|x| -x)
    }
    #[inline(always)]
    fn max(self, r: Self) -> Self {
        from_fn(|i| self[i].max(r[i]))
    }
    #[inline(always)]
    fn pcm(self) -> Self {
        self.map(|x| f32::from((x * 32768.0) as i16) * PCM_INV_SCALE)
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        from_fn(|i| self[7 - i])
    }
    #[inline(always)]
    fn interleave(self, r: Self) -> [Self; 2] {
        [0, 4].map(|base| from_fn(|i| if i % 2 == 0 { self } else { r }[base + i / 2]))
    }
    #[inline(always)]
    fn deinterleave(self, r: Self) -> [Self; 2] {
        [0, 1].map(|odd| from_fn(|i| if i < 4 { self } else { r }[i % 4 * 2 + odd]))
    }
    #[inline(always)]
    fn transpose(rows: [Self; 8]) -> [Self; 8] {
        from_fn(|i| from_fn(|j| rows[j][i]))
    }
}

// SAFETY, for every block below: `__m256` lanes are only used by kernels
// that `dispatch` enters after detecting AVX2.
#[cfg(target_arch = "x86_64")]
impl Lanes for __m256 {
    #[inline(always)]
    fn load(x: &[f32; 8]) -> Self {
        unsafe { _mm256_loadu_ps(x.as_ptr()) }
    }
    #[inline(always)]
    fn store(self, x: &mut [f32; 8]) {
        unsafe { _mm256_storeu_ps(x.as_mut_ptr(), self) }
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        unsafe { _mm256_set1_ps(x) }
    }
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        unsafe { _mm256_add_ps(self, r) }
    }
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        unsafe { _mm256_sub_ps(self, r) }
    }
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        unsafe { _mm256_mul_ps(self, r) }
    }
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { _mm256_xor_ps(self, _mm256_set1_ps(-0.0)) }
    }
    #[inline(always)]
    fn max(self, r: Self) -> Self {
        // The instruction returns its second operand if either one is NaN.
        unsafe {
            let missing = _mm256_cmp_ps::<_CMP_UNORD_Q>(r, r);
            _mm256_blendv_ps(_mm256_max_ps(self, r), self, missing)
        }
    }
    #[inline(always)]
    fn pcm(self) -> Self {
        unsafe {
            let x = _mm256_mul_ps(self, _mm256_set1_ps(32768.0));
            let x = _mm256_and_ps(x, _mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
            let x = _mm256_max_ps(x, _mm256_set1_ps(-32768.0));
            let x = _mm256_cvttps_epi32(_mm256_min_ps(x, _mm256_set1_ps(32767.0)));
            _mm256_mul_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(PCM_INV_SCALE))
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { _mm256_permutevar8x32_ps(self, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
    }
    #[inline(always)]
    fn interleave(self, r: Self) -> [Self; 2] {
        unsafe {
            let (lo, hi) = (_mm256_unpacklo_ps(self, r), _mm256_unpackhi_ps(self, r));
            [
                _mm256_permute2f128_ps::<0x20>(lo, hi),
                _mm256_permute2f128_ps::<0x31>(lo, hi),
            ]
        }
    }
    #[inline(always)]
    fn deinterleave(self, r: Self) -> [Self; 2] {
        unsafe {
            [
                _mm256_shuffle_ps::<0x88>(self, r),
                _mm256_shuffle_ps::<0xdd>(self, r),
            ]
            .map(|x| _mm256_castpd_ps(_mm256_permute4x64_pd::<0xd8>(_mm256_castps_pd(x))))
        }
    }
    #[inline(always)]
    fn transpose(r: [Self; 8]) -> [Self; 8] {
        unsafe {
            let pairs: [Self; 8] = from_fn(|i| {
                let (a, b) = (r[i / 4 * 4 + i % 2], r[i / 4 * 4 + i % 2 + 2]);
                if i % 4 < 2 {
                    _mm256_unpacklo_ps(a, b)
                } else {
                    _mm256_unpackhi_ps(a, b)
                }
            });
            // `pairs[4h + 2k + p]` holds rows p and p + 2 of half h.
            let quads: [Self; 8] = from_fn(|i| {
                let (a, b) = (
                    pairs[i / 4 * 4 + i % 4 / 2 * 2],
                    pairs[i / 4 * 4 + i % 4 / 2 * 2 + 1],
                );
                if i % 2 == 0 {
                    _mm256_unpacklo_ps(a, b)
                } else {
                    _mm256_unpackhi_ps(a, b)
                }
            });
            from_fn(|i| {
                if i < 4 {
                    _mm256_permute2f128_ps::<0x20>(quads[i], quads[i + 4])
                } else {
                    _mm256_permute2f128_ps::<0x31>(quads[i - 4], quads[i])
                }
            })
        }
    }
}

/// Work that benefits from the widest vectors the CPU offers. `run` and what
/// it calls must be `inline(always)` to be compiled for them.
pub(crate) trait Kernel {
    type Output;
    fn run<V: Lanes>(self) -> Self::Output;
}

#[inline]
pub(crate) fn dispatch<K: Kernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        fn wide<K: Kernel>(kernel: K) -> K::Output {
            kernel.run::<__m256>()
        }
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the CPU has every feature that `wide` enables.
            return unsafe { wide(kernel) };
        }
    }
    kernel.run::<[f32; 8]>()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Shuffles;
    impl Kernel for Shuffles {
        type Output = Vec<[f32; 8]>;
        #[inline(always)]
        fn run<V: Lanes>(self) -> Self::Output {
            let rows: [[f32; 8]; 8] = from_fn(|r| from_fn(|c| (8 * r + c) as f32 - 9.5));
            let v = rows.map(|r| V::load(&r));
            let mut all = V::transpose(v).to_vec();
            all.extend(v[0].interleave(v[1]));
            all.extend(v[0].deinterleave(v[1]));
            all.extend([v[2].reverse(), v[3].neg(), V::splat(0.1).mul(v[4])]);
            all.extend([v[5].add(v[6]), v[5].sub(v[6].mul(v[7]))]);
            all.into_iter()
                .map(|x| {
                    let mut out = [0.0; 8];
                    x.store(&mut out);
                    out
                })
                .collect()
        }
    }

    #[test]
    fn vector_lanes_match_arrays() {
        let portable = Shuffles.run::<[f32; 8]>();
        assert_eq!(portable[1][3], 25.0 - 9.5);
        assert_eq!(
            portable[8],
            [0., 8., 1., 9., 2., 10., 3., 11.].map(|x| x - 9.5)
        );
        assert_eq!(dispatch(Shuffles), portable);
    }

    struct Pcm(Vec<[f32; 8]>);
    impl Kernel for Pcm {
        type Output = Vec<u32>;
        #[inline(always)]
        fn run<V: Lanes>(self) -> Vec<u32> {
            let mut out = Vec::new();
            for (a, b) in self.0.iter().zip(self.0.iter().rev()) {
                let mut x = [0.0; 8];
                V::load(a).max(V::load(b)).pcm().store(&mut x);
                out.extend(x.map(f32::to_bits));
            }
            out
        }
    }

    #[test]
    fn vector_pcm_matches_scalar_casts() {
        let edges = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            32767.0 / 32768.0,
            1e-9,
            -1e-9,
            0.99999,
        ];
        let special = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            2.0,
            -2.0,
        ];
        let mut x: Vec<f32> = edges.into_iter().chain(special).collect();
        x.extend((-70_001..70_000).map(|i| i as f32 / 65536.0));
        x.extend((-70_001..70_000).map(|i| (i as f32 / 65536.0).next_up()));
        x.resize(x.len().next_multiple_of(8), f32::NAN);
        let x = x.as_chunks().0.to_vec();
        assert_eq!(dispatch(Pcm(x.clone())), Pcm(x).run::<[f32; 8]>());
    }
}
