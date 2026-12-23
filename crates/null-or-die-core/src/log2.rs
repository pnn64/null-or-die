//! Four-lane log2 of the spectrum's power, bit-identical to the UCRT's log2.
//!
//! The scalar call took two thirds of a bias estimate. Its general path is
//! Tang's table-driven logarithm and its path around one is a series, both
//! without fused rounding, so the same steps run here on four lanes at once.
//! An FMA appears only where the product is exact. Zero, negative, subnormal
//! and non-finite inputs are passed to the scalar function. Other platforms'
//! log2 may round differently and is called for every lane.
use std::arch::x86_64::*;

const LOG2E_LEAD: f64 = f64::from_bits(0x3ff7_1544_0000_0000);
const LOG2E_TAIL: f64 = f64::from_bits(0x3ecb_295c_17f0_bbbe);
const C1: f64 = f64::from_bits(0x3fb5_5555_5555_5557);
const C2: f64 = f64::from_bits(0x3f89_9999_9986_5ede);
const C3: f64 = f64::from_bits(0x3f62_4942_3bd9_4741);
// The bits of the first and the last input of the path around one, and the
// coefficients of its series.
const NEAR_FIRST: i64 = 0x3fee_0faa_0000_0000;
const NEAR_LAST: i64 = 0x3ff1_082c_0000_0000;
const N1: f64 = f64::from_bits(0x3fb5_5555_5555_54e6);
const N2: f64 = f64::from_bits(0x3f89_9999_99ba_c6d4);
const N3: f64 = f64::from_bits(0x3f62_4923_07f1_519f);
const N4: f64 = f64::from_bits(0x3f3c_8034_c85d_fff0);

#[repr(align(16))]
struct Table([[u64; 2]; 65]);
// ln(1 + i / 64) as a short leading part and its remainder.
static LN: Table = Table([
    [0x0000_0000_0000_0000, 0x0000_0000_0000_0000],
    [0x3f8f_c0a8_0000_0000, 0x3e36_1f80_7c79_f3db],
    [0x3f9f_8298_0000_0000, 0x3e68_73c1_9802_67c8],
    [0x3fa7_7458_0000_0000, 0x3e5e_c65b_9f88_c69e],
    [0x3faf_0a30_0000_0000, 0x3e58_022c_54cc_2f99],
    [0x3fb3_41d7_0000_0000, 0x3e62_c37a_3a12_5330],
    [0x3fb6_f0d2_0000_0000, 0x3e61_5cad_6973_7c93],
    [0x3fba_926d_0000_0000, 0x3e4d_256a_b1b2_85e9],
    [0x3fbe_2707_0000_0000, 0x3e5b_8abc_b97a_7aa2],
    [0x3fc0_d77e_0000_0000, 0x3e6f_3423_9659_a5dc],
    [0x3fc2_9552_8000_0000, 0x3e6e_07fd_48d3_0177],
    [0x3fc4_4d2b_0000_0000, 0x3e6b_32df_4799_f4f6],
    [0x3fc5_ff30_0000_0000, 0x3e6c_29e4_f4f2_1cf8],
    [0x3fc7_ab89_0000_0000, 0x3e10_86c8_48df_1b59],
    [0x3fc9_525a_8000_0000, 0x3e4c_f456_b476_4130],
    [0x3fca_f3c9_0000_0000, 0x3e63_a02f_fcb6_3398],
    [0x3fcc_8ff7_8000_0000, 0x3e61_e6a6_886b_0976],
    [0x3fce_2707_0000_0000, 0x3e6b_8abc_b97a_7aa2],
    [0x3fcf_b918_0000_0000, 0x3e6b_578f_8aa3_5552],
    [0x3fd0_a324_c000_0000, 0x3e61_39c8_71af_b9fc],
    [0x3fd1_675c_8000_0000, 0x3e65_d5d3_0701_ce64],
    [0x3fd2_2941_c000_0000, 0x3e6d_e7bc_b2d1_2142],
    [0x3fd2_e8e2_8000_0000, 0x3e6d_708e_984e_1664],
    [0x3fd3_a64c_4000_0000, 0x3e55_6945_e9c7_2f36],
    [0x3fd4_618b_c000_0000, 0x3e20_e2f6_13e8_5bda],
    [0x3fd5_1aad_8000_0000, 0x3e3c_b7e0_b427_24f6],
    [0x3fd5_d1bd_8000_0000, 0x3e6f_ac04_e528_46c7],
    [0x3fd6_86c8_0000_0000, 0x3e5e_9b14_aec4_42be],
    [0x3fd7_39d7_c000_0000, 0x3e6b_5de8_034e_7126],
    [0x3fd7_eaf8_0000_0000, 0x3e6d_c157_e1b2_59d3],
    [0x3fd8_9a33_8000_0000, 0x3e3b_0509_6ad6_9c62],
    [0x3fd9_4794_0000_0000, 0x3e5c_2116_faba_4cdd],
    [0x3fd9_f323_c000_0000, 0x3e66_5fcc_25f9_5b47],
    [0x3fda_9cec_8000_0000, 0x3e5a_9a08_498d_4850],
    [0x3fdb_44f7_4000_0000, 0x3e6d_e647_b146_5f77],
    [0x3fdb_eb4d_8000_0000, 0x3e5d_a71b_7bf7_861d],
    [0x3fdc_8ff7_c000_0000, 0x3e3e_6a68_86b0_9760],
    [0x3fdd_32fe_4000_0000, 0x3e6f_0075_eab0_ef64],
    [0x3fdd_d46a_0000_0000, 0x3e33_0712_82fb_989b],
    [0x3fde_7442_4000_0000, 0x3e60_eb43_c3f1_bed2],
    [0x3fdf_128f_4000_0000, 0x3e5f_af06_ecb3_5c84],
    [0x3fdf_af58_8000_0000, 0x3e4e_f1e6_3db3_5f68],
    [0x3fe0_2552_a000_0000, 0x3e46_9743_fb1a_71a5],
    [0x3fe0_723e_4000_0000, 0x3e6c_1cdf_404e_5796],
    [0x3fe0_be72_e000_0000, 0x3e40_94aa_0ada_625e],
    [0x3fe1_09f3_8000_0000, 0x3e6e_2d4c_96fd_e3ec],
    [0x3fe1_54c3_c000_0000, 0x3e62_f4d5_e9a9_8f34],
    [0x3fe1_9ee6_a000_0000, 0x3e64_67c9_6ecc_5cbe],
    [0x3fe1_e85f_4000_0000, 0x3e6e_7040_d03d_ec5a],
    [0x3fe2_3130_c000_0000, 0x3e67_bebf_4282_de36],
    [0x3fe2_795e_0000_0000, 0x3e62_89b1_1aeb_783f],
    [0x3fe2_c0e9_e000_0000, 0x3e5a_891d_1772_f538],
    [0x3fe3_07d7_2000_0000, 0x3e63_4f10_be1f_b591],
    [0x3fe3_4e28_8000_0000, 0x3e6d_9ce1_d316_eb93],
    [0x3fe3_93e0_c000_0000, 0x3e63_562a_19a9_c442],
    [0x3fe3_d902_6000_0000, 0x3e54_e2ad_f548_084c],
    [0x3fe4_1d8f_e000_0000, 0x3e50_8ce5_5cc8_c97a],
    [0x3fe4_618b_c000_0000, 0x3e30_e2f6_13e8_5bda],
    [0x3fe4_a4f8_4000_0000, 0x3e6d_b03e_bb02_27bf],
    [0x3fe4_e7d8_0000_0000, 0x3e61_b75b_b09c_b098],
    [0x3fe5_2a2d_2000_0000, 0x3e49_6f16_abb9_df22],
    [0x3fe5_6bf9_c000_0000, 0x3e65_b3f3_9941_1c62],
    [0x3fe5_ad40_4000_0000, 0x3e58_6b3e_59f6_5355],
    [0x3fe5_ee02_a000_0000, 0x3e52_482c_eae1_ac12],
    [0x3fe6_2e42_e000_0000, 0x3e6e_fa39_ef35_793c],
]);

#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn lanes(x: __m256d) -> [f64; 4] {
    let mut out = [0.; 4];
    // SAFETY: the array holds four f64 values.
    unsafe { _mm256_storeu_pd(out.as_mut_ptr(), x) };
    out
}

/// All bits of the lanes that the path around one is for.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn is_near_one(x: __m256d) -> __m256d {
    // An unsigned range check, by moving the range to the lowest integers.
    let from_first = _mm256_add_epi64(
        _mm256_castpd_si256(x),
        _mm256_set1_epi64x(i64::MIN.wrapping_sub(NEAR_FIRST)),
    );
    let end = _mm256_set1_epi64x(i64::MIN + (NEAR_LAST - NEAR_FIRST + 1));
    _mm256_castsi256_pd(_mm256_cmpgt_epi64(end, from_first))
}

#[derive(Clone, Copy)]
struct Reduced {
    exponent: __m256d,
    u: __m256d,
    /// Byte offsets of 16-byte table rows.
    row: __m256i,
}

/// x = 2^e * f with f in [0.5, 1), and f1 is f rounded to 1/128.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn reduce(x: __m256d) -> Reduced {
    let set = _mm256_set1_pd;
    let int = _mm256_set1_epi64x;
    let bits = _mm256_castpd_si256(x);
    let f = _mm256_or_si256(
        _mm256_and_si256(bits, int(0x000f_ffff_ffff_ffff)),
        int(0x3fe0_0000_0000_0000),
    );
    let rounded = _mm256_add_epi64(f, int(1 << 45));
    let f1 = _mm256_castsi256_pd(_mm256_and_si256(rounded, int(-1 << 46)));
    let f2 = _mm256_sub_pd(_mm256_castsi256_pd(f), f1);
    Reduced {
        exponent: _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(
                _mm256_srli_epi64::<52>(bits),
                int(0x4330_0000_0000_0000),
            )),
            set(4_503_599_627_370_496.0 + 1023.0),
        ),
        u: _mm256_div_pd(f2, _mm256_fmadd_pd(f2, set(0.5), f1)),
        row: _mm256_and_si256(_mm256_srli_epi64::<42>(rounded), int(127 << 4)),
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn finish(Reduced { exponent, u, row }: Reduced) -> __m256d {
    let set = _mm256_set1_pd;
    let load = |offset: i64| {
        debug_assert!(offset as usize <= 64 * 16);
        // SAFETY: rows only come from reduce. There bits 46..52 of f are
        // at most 63 and bit 52 is clear, so rounding can only carry them
        // to 64, the last of the 65 rows. Rows are aligned to their size.
        unsafe { _mm_load_pd(LN.0.as_ptr().byte_add(offset as usize).cast()) }
    };
    let low = _mm256_castsi256_si128(row);
    let high = _mm256_extracti128_si256::<1>(row);
    let a = load(_mm_cvtsi128_si64(low));
    let b = load(_mm_extract_epi64::<1>(low));
    let c = load(_mm_cvtsi128_si64(high));
    let d = load(_mm_extract_epi64::<1>(high));
    let ac = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(a), c);
    let bd = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(b), d);
    let ln_lead = _mm256_unpacklo_pd(ac, bd);
    let ln_tail = _mm256_unpackhi_pd(ac, bd);

    let v = _mm256_mul_pd(u, u);
    let p = _mm256_add_pd(_mm256_mul_pd(v, set(C3)), set(C2));
    let p = _mm256_add_pd(_mm256_mul_pd(p, v), set(C1));
    let p = _mm256_mul_pd(_mm256_mul_pd(p, v), u);
    let z = _mm256_add_pd(_mm256_add_pd(p, u), ln_tail);
    let tail = _mm256_add_pd(
        _mm256_add_pd(
            _mm256_mul_pd(z, set(LOG2E_TAIL)),
            _mm256_mul_pd(ln_lead, set(LOG2E_TAIL)),
        ),
        _mm256_mul_pd(z, set(LOG2E_LEAD)),
    );
    // The product of the two leading parts fits in 53 bits.
    _mm256_add_pd(_mm256_fmadd_pd(ln_lead, set(LOG2E_LEAD), exponent), tail)
}

/// log2 of the lanes that is_near_one selects, from the series of
/// ln(1 + r) = ln((1 + u / 2) / (1 - u / 2)) with u = 2r / (2 + r).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn near_one(x: __m256d) -> __m256d {
    let set = _mm256_set1_pd;
    let (add, sub, mul) = (_mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd);
    let r = sub(x, set(1.0));
    let half = _mm256_div_pd(r, add(set(2.0), r));
    let correction = mul(r, half);
    let u = add(half, half);
    let v = mul(u, u);
    let p = add(set(N3), mul(v, set(N4)));
    let p = add(set(N1), mul(v, add(set(N2), mul(v, p))));
    let r2 = sub(mul(mul(u, v), p), correction);
    let r1 = _mm256_and_pd(r, _mm256_castsi256_pd(_mm256_set1_epi64x(-1 << 32)));
    let r2 = add(r2, sub(r, r1));
    let tail = add(
        add(mul(r2, set(LOG2E_TAIL)), mul(r1, set(LOG2E_TAIL))),
        mul(r2, set(LOG2E_LEAD)),
    );
    add(mul(r1, set(LOG2E_LEAD)), tail)
}

/// Pass log2 of `input(i)` to `output(i, _)` for i in 0..n, in order. If
/// `regular`, all inputs have to be positive, normal and finite.
///
/// Reducing a few rows before finishing them keeps the division's latency
/// out of the way of the polynomials. Rows of a real spectrum cross one often
/// but not predictably, so only computing those again takes a branch.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn log2_rows(
    n: usize,
    regular: bool,
    input: impl Fn(usize) -> __m256d,
    mut output: impl FnMut(usize, __m256d),
) {
    if !(regular && cfg!(all(target_os = "windows", target_env = "msvc"))) {
        for i in 0..n {
            let [a, b, c, d] = lanes(input(i)).map(f64::log2);
            output(i, _mm256_set_pd(d, c, b, a));
        }
        return;
    }
    const ROWS: usize = 16;
    let zero = _mm256_setzero_pd();
    let mut reduced = [Reduced {
        exponent: zero,
        u: zero,
        row: _mm256_setzero_si256(),
    }; ROWS];
    let mut logs = [zero; ROWS];
    let mut start = 0;
    while start < n {
        let count = (n - start).min(ROWS);
        // The lanes around one: a byte for two rows, with two bits of the
        // first, two of the second, and the upper lanes in the same way.
        let mut near = 0u64;
        for pair in 0..count.div_ceil(2) {
            // Without a second row, repeat the first.
            let rows = [2 * pair, (2 * pair + 1).min(count - 1)];
            let x = rows.map(|i| input(start + i));
            let [a, b] = x.map(|x| _mm256_castpd_si256(is_near_one(x)));
            let lanes = _mm256_castsi256_ps(_mm256_packs_epi32(a, b));
            near |= u64::from(_mm256_movemask_ps(lanes) as u8) << (8 * pair);
            for (i, x) in rows.into_iter().zip(x) {
                reduced[i] = reduce(x);
            }
        }
        for (log, &row) in logs.iter_mut().zip(&reduced[..count]) {
            *log = finish(row);
        }
        while near != 0 {
            // The lowest bit that the row can have, and all four of them.
            let bit = near.trailing_zeros() & !5;
            near &= !(0x33 << bit);
            let i = ((bit / 8 * 2 + bit / 2 % 2) as usize).min(count - 1);
            let x = input(start + i);
            logs[i] = _mm256_blendv_pd(logs[i], near_one(x), is_near_one(x));
        }
        for (i, &log) in logs[..count].iter().enumerate() {
            output(start + i, log);
        }
        start += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[target_feature(enable = "avx2,fma")]
    fn compare(rows: &[[f64; 4]]) {
        let mut next = 0;
        let regular = rows.as_flattened().iter().all(|x| x.is_normal() && *x > 0.);
        log2_rows(
            rows.len(),
            regular,
            |i| {
                let [a, b, c, d] = rows[i];
                _mm256_set_pd(d, c, b, a)
            },
            |i, y| {
                assert_eq!(i, next);
                next += 1;
                for (x, y) in rows[i].into_iter().zip(lanes(y)) {
                    let expected = x.log2();
                    assert!(
                        y.to_bits() == expected.to_bits() || (y.is_nan() && expected.is_nan()),
                        "x={x:e} ({:#x}) got {y:e} expected {expected:e}",
                        x.to_bits()
                    );
                }
            },
        );
        assert_eq!(next, rows.len());
    }

    #[test]
    fn matches_the_platform_log2() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let irregular = [
            [0.0, -0.0, -1.0, f64::NAN],
            [f64::INFINITY, f64::MAX, f64::MIN_POSITIVE, 5e-324],
        ];
        let mut rows = Vec::new();
        let mut check = |x| rows.push(x);
        check([1e-9, 0.5, 1.0, 2.0]);
        check([f64::MIN_POSITIVE, f64::MAX, 1.0, 3.0]);
        // Both sides of every table step and of the path around one.
        for exponent in [2, 993, 1021, 1022, 1023, 1024, 1060, 2045u64] {
            for step in 0..=128 {
                let edge = (exponent << 52) + (step << 45);
                check([-2, -1, 0, 1].map(|d| f64::from_bits(edge.wrapping_add_signed(d))));
            }
        }
        for edge in [NEAR_FIRST, NEAR_LAST, 1f64.to_bits() as i64] {
            check([-1, 0, 1, 2].map(|d| f64::from_bits((edge + d) as u64)));
        }
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for i in 0..1_000_000u64 {
            check(std::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Alternate between any regular input, the usual powers, all
                // of the path around one, and ever closer to one.
                f64::from_bits(match i % 4 {
                    0 => (x >> 12) | ((1 + x % 2046) << 52),
                    1 => (x >> 12) | ((993 + x % 64) << 52),
                    2 => NEAR_FIRST as u64 + x % (NEAR_LAST - NEAR_FIRST) as u64,
                    _ => 1f64
                        .to_bits()
                        .wrapping_add_signed((x as i64 >> 12) >> (i / 4 % 52)),
                })
            }));
        }
        // SAFETY: the features have been checked above.
        unsafe {
            compare(&irregular);
            compare(&rows);
            // Partial blocks, with and without rows around one.
            for n in 0..70 {
                compare(&rows[..n]);
                compare(&rows[rows.len() - n..]);
            }
        }
    }
}
