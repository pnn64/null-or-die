//! Non-interlaced RGBA8 PNG. Sub filtering turns horizontal spans into
//! runs of zeros. Encode those as distance-one fixed Huffman matches.

fn crc(bytes: &[u8]) -> u32 {
    // TABLES[n][x] advances byte x past n more bytes, to look up 8 at once.
    static TABLES: [[u32; 256]; 8] = {
        let mut t = [[0; 256]; 8];
        let mut i = 0;
        while i < 8 * 256 {
            let (n, byte) = (i / 256, i % 256);
            t[n][byte] = if n == 0 {
                let mut v = byte as u32;
                let mut k = 0;
                while k < 8 {
                    v = (v >> 1) ^ if v & 1 != 0 { 0xedb88320 } else { 0 };
                    k += 1;
                }
                v
            } else {
                let v = t[n - 1][byte];
                (v >> 8) ^ t[0][(v & 255) as usize]
            };
            i += 1;
        }
        t
    };
    let (blocks, rest) = bytes.as_chunks::<8>();
    let mut crc = !0u32;
    for block in blocks {
        let x = (u64::from_le_bytes(*block) ^ u64::from(crc)).to_le_bytes();
        crc = (0..8).fold(0, |crc, i| crc ^ TABLES[7 - i][usize::from(x[i])]);
    }
    for &b in rest {
        crc = (crc >> 8) ^ TABLES[0][usize::from(crc as u8 ^ b)];
    }
    !crc
}

/// Appends a chunk whose data `fill` appends.
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], fill: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend([0; 4]);
    out.extend(tag);
    fill(out);
    let len = (out.len() - start - 8) as u32;
    out[start..start + 4].copy_from_slice(&len.to_be_bytes());
    let crc = crc(&out[start + 4..]);
    out.extend(crc.to_be_bytes());
}

/// The fixed Huffman codes, with their first bit lowest, and their lengths.
static CODES: [(u16, u8); 288] = {
    let mut codes = [(0, 0); 288];
    let mut v = 0;
    while v < 288 {
        let (code, n) = match v as u32 {
            0..144 => (48 + v as u32, 8),
            144..256 => (400 + v as u32 - 144, 9),
            256..280 => (v as u32 - 256, 7),
            _ => (192 + v as u32 - 280, 8),
        };
        codes[v] = ((code.reverse_bits() >> (32 - n)) as u16, n as u8);
        v += 1;
    }
    codes
};

struct Bits<'a> {
    out: &'a mut Vec<u8>,
    bits: u64,
    len: u32,
}
impl Bits<'_> {
    /// Up to 32 bits.
    fn put(&mut self, v: u32, n: u32) {
        self.bits |= u64::from(v) << self.len;
        self.len += n;
        if self.len >= 32 {
            self.out.extend((self.bits as u32).to_le_bytes());
            self.bits >>= 32;
            self.len -= 32;
        }
    }
    fn symbol(&mut self, v: usize) {
        let (code, n) = CODES[v];
        self.put(code.into(), n.into());
    }
    fn zeros(&mut self, mut n: usize) {
        self.symbol(0);
        n -= 1;
        while n >= 3 {
            let len = n.min(258);
            if len == 258 {
                self.symbol(285);
                self.put(0, 5);
            } else if len <= 10 {
                self.symbol(254 + len);
                self.put(0, 5);
            } else {
                let extra = (len - 3).ilog2() - 2;
                let code = 261 + 4 * extra as usize + (((len - 3) >> extra) & 3);
                self.symbol(code);
                self.put((len as u32 - 3) & ((1 << extra) - 1), extra + 5);
            }
            n -= len;
        }
        for _ in 0..n {
            self.symbol(0)
        }
    }
    /// Pads the last byte with zeros.
    fn finish(self) {
        let bytes = self.len.div_ceil(8) as usize;
        self.out.extend(&self.bits.to_le_bytes()[..bytes]);
    }
}

pub fn encode(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 + 128);
    out.extend(b"\x89PNG\r\n\x1a\n");
    chunk(&mut out, b"IHDR", |out| {
        out.extend(width.to_be_bytes());
        out.extend(height.to_be_bytes());
        out.extend([8, 6, 0, 0, 0]);
    });
    chunk(&mut out, b"IDAT", |out| deflate(width, rgba, out));
    chunk(&mut out, b"IEND", |_| ());
    out
}

fn deflate(width: u32, rgba: &[u8], out: &mut Vec<u8>) {
    out.extend([0x78, 0x01]);
    let mut bits = Bits {
        out,
        bits: 0,
        len: 0,
    };
    bits.put(3, 3);
    // Adler-32. A run of zeros adds the same first sum to the second again.
    let mut a = 1u64;
    let mut b = 0u64;
    for row in rgba.chunks_exact(width as usize * 4) {
        bits.symbol(1);
        a += 1;
        b += a;
        let mut zeros = 0;
        let mut left = [0; 4];
        for &pixel in row.as_chunks::<4>().0 {
            if pixel == left {
                zeros += 4;
                continue;
            }
            for (x, left) in pixel.into_iter().zip(left) {
                let v = x.wrapping_sub(left);
                if v == 0 {
                    zeros += 1;
                    continue;
                }
                if zeros > 0 {
                    bits.zeros(zeros);
                    b += a * zeros as u64;
                    zeros = 0;
                }
                a += u64::from(v);
                b += a;
                bits.symbol(usize::from(v));
            }
            left = pixel;
        }
        if zeros > 0 {
            bits.zeros(zeros);
            b += a * zeros as u64;
        }
        a %= 65521;
        b %= 65521;
    }
    bits.symbol(256);
    bits.finish();
    out.extend((((b << 16) | a) as u32).to_be_bytes());
}

#[test]
fn single_pixel() {
    let png = encode(1, 1, &[255, 0, 0, 255]);
    // Independently calculated PNG chunk checksums and a single
    // fixed-Huffman deflate block for the filtered red pixel.
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(
        &png[8..33],
        b"\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01\x08\x06\0\0\0\x1f\x15\xc4\x89"
    );
    assert_eq!(
        &png[41..54],
        b"\x78\x01\x63\xfc\xcf\xc0\xf0\x1f\x00\x05\x05\x02\x00"
    );
    assert_eq!(&png[png.len() - 12..], b"\0\0\0\0IEND\xaeB\x60\x82");
}

/// The bytes that the first encoder wrote, which had none of the shortcuts.
#[test]
fn output_is_unchanged() {
    // Runs of all lengths up to a whole row, and all byte values.
    let mut image = Vec::new();
    let mut x = 0x9e37_79b9u32;
    while image.len() < 4 * 700 * 200 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let run = 1 + (x >> 8) as usize % (2 << (x % 10));
        image.extend(std::iter::repeat_n(x.to_le_bytes(), run).flatten());
    }
    let hash = encode(700, 200, &image)
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |hash, b| {
            (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
    assert_eq!(hash, 0x0c58_4869_f7c4_32a8);
}
