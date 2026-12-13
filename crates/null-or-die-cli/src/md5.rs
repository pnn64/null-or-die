//! RFC 1321 digest of the original simfile bytes for fixture lookup.
const K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x2441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x4881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];
fn block(state: &mut [u32; 4], bytes: &[u8; 64]) {
    let words = bytes.as_chunks::<4>().0;
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, j, shift) = match i {
            0..16 => (d ^ (b & (c ^ d)), i, [7, 12, 17, 22]),
            16..32 => (c ^ (d & (b ^ c)), 5 * i + 1, [5, 9, 14, 20]),
            32..48 => (b ^ c ^ d, 3 * i + 5, [4, 11, 16, 23]),
            _ => (c ^ (b | !d), 7 * i, [6, 10, 15, 21]),
        };
        let t = a
            .wrapping_add(f)
            .wrapping_add(K[i])
            .wrapping_add(u32::from_le_bytes(words[j & 15]));
        (a, b, c, d) = (d, b.wrapping_add(t.rotate_left(shift[i & 3])), b, c);
    }
    for (s, x) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(x);
    }
}
pub fn hex(input: &[u8]) -> String {
    let mut state = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let (blocks, last) = input.as_chunks::<64>();
    for bytes in blocks {
        block(&mut state, bytes);
    }
    let mut tail = [0u8; 64];
    tail[..last.len()].copy_from_slice(last);
    tail[last.len()] = 128;
    if last.len() >= 56 {
        block(&mut state, &tail);
        tail.fill(0);
    }
    tail[56..].copy_from_slice(&(input.len() as u64).wrapping_mul(8).to_le_bytes());
    block(&mut state, &tail);
    let mut out = String::with_capacity(32);
    for byte in state.into_iter().flat_map(u32::to_le_bytes) {
        for i in [byte >> 4, byte & 15] {
            out.push(b"0123456789abcdef"[i as usize] as char);
        }
    }
    out
}
#[test]
fn vectors() {
    assert_eq!(hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    assert_eq!(hex(&[b'a'; 56]), "3b0c8ac703f828b04c6c197006d17218");
}
