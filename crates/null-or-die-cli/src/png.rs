//! Non-interlaced RGBA8 PNG. Sub filtering turns horizontal spans into
//! runs of zeros. Encode those as distance-one fixed Huffman matches.
use std::io::{self, Write};

fn chunk(w: &mut impl Write, tag: &[u8; 4], data: &[u8]) -> io::Result<()> {
    const CRC: [u32; 256] = {
        let mut t = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut v = i as u32;
            let mut k = 0;
            while k < 8 {
                v = (v >> 1) ^ if v & 1 != 0 { 0xedb88320 } else { 0 };
                k += 1;
            }
            t[i] = v;
            i += 1;
        }
        t
    };
    let mut crc = !0u32;
    for &b in tag.iter().chain(data) {
        crc = (crc >> 8) ^ CRC[(crc as u8 ^ b) as usize];
    }
    w.write_all(&(data.len() as u32).to_be_bytes())?;
    w.write_all(tag)?;
    w.write_all(data)?;
    w.write_all(&(!crc).to_be_bytes())
}

struct Bits {
    out: Vec<u8>,
    bits: u32,
    len: u32,
}
impl Bits {
    fn put(&mut self, v: u32, n: u32) {
        self.bits |= v << self.len;
        self.len += n;
        while self.len >= 8 {
            self.out.push(self.bits as u8);
            self.bits >>= 8;
            self.len -= 8;
        }
    }
    fn symbol(&mut self, v: u32) {
        let (code, n) = match v {
            0..144 => (48 + v, 8),
            144..256 => (400 + v - 144, 9),
            256..280 => (v - 256, 7),
            _ => (192 + v - 280, 8),
        };
        self.put(code.reverse_bits() >> (32 - n), n);
    }
    fn zeros(&mut self, mut n: usize) {
        self.symbol(0);
        n -= 1;
        while n >= 3 {
            let len = n.min(258) as u32;
            if len == 258 {
                self.symbol(285);
                self.put(0, 5);
            } else if len <= 10 {
                self.symbol(254 + len);
                self.put(0, 5);
            } else {
                let extra = (len - 3).ilog2() - 2;
                let code = 261 + 4 * extra + (((len - 3) >> extra) & 3);
                self.symbol(code);
                self.put((len - 3) & ((1 << extra) - 1), extra + 5);
            }
            n -= len as usize;
        }
        for _ in 0..n {
            self.symbol(0)
        }
    }
}

pub fn write(mut w: impl Write, width: u32, height: u32, rgba: &[u8]) -> io::Result<()> {
    w.write_all(b"\x89PNG\r\n\x1a\n")?;
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&width.to_be_bytes());
    header[4..8].copy_from_slice(&height.to_be_bytes());
    header[8..10].copy_from_slice(&[8, 6]);
    chunk(&mut w, b"IHDR", &header)?;
    let mut bits = Bits {
        out: Vec::with_capacity(rgba.len() / 4 + 32),
        bits: 0,
        len: 0,
    };
    bits.out.extend([0x78, 0x01]);
    bits.put(3, 3);
    let mut a = 1u64;
    let mut b = 0u64;
    for row in rgba.chunks_exact(width as usize * 4) {
        bits.symbol(1);
        a += 1;
        b += a;
        let mut zeros = 0;
        for i in 0..row.len() {
            let v = if i < 4 {
                row[i]
            } else {
                row[i].wrapping_sub(row[i - 4])
            };
            a += u64::from(v);
            b += a;
            if v == 0 {
                zeros += 1;
            } else {
                if zeros > 0 {
                    bits.zeros(zeros);
                    zeros = 0;
                }
                bits.symbol(u32::from(v));
            }
        }
        if zeros > 0 {
            bits.zeros(zeros);
        }
        a %= 65521;
        b %= 65521;
    }
    bits.symbol(256);
    bits.put(0, 7);
    bits.out.extend((((b << 16) | a) as u32).to_be_bytes());
    chunk(&mut w, b"IDAT", &bits.out)?;
    chunk(&mut w, b"IEND", &[])?;
    w.flush()
}

#[test]
fn single_pixel() {
    let mut png = Vec::new();
    write(&mut png, 1, 1, &[255, 0, 0, 255]).unwrap();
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
