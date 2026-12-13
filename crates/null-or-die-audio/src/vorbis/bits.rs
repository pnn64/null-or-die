//! Little-endian packet reader and two-level Vorbis Huffman lookup.
#[derive(Debug)]
pub enum Error {
    End,
    Invalid(&'static str),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::End => "end of bitstream",
            Self::Invalid(s) => s,
        })
    }
}
pub type Result<T> = std::result::Result<T, Error>;
pub fn decode_error<T>(msg: &'static str) -> Result<T> {
    Err(Error::Invalid(msg))
}

pub struct BitReaderRtl<'a> {
    data: &'a [u8],
    cache: u64,
    avail: u32,
}
impl<'a> BitReaderRtl<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            cache: 0,
            avail: 0,
        }
    }
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(word) = self.data.first_chunk::<8>() {
            self.cache |= u64::from_le_bytes(*word) << self.avail;
            let bytes = (64 - self.avail) / 8;
            self.data = &self.data[bytes as usize..];
            self.avail += bytes * 8;
        } else {
            while self.avail <= 56 && !self.data.is_empty() {
                self.cache |= u64::from(self.data[0]) << self.avail;
                self.data = &self.data[1..];
                self.avail += 8;
            }
        }
    }
    #[inline(always)]
    fn skip(&mut self, n: u32) -> Result<()> {
        if n > self.avail {
            return Err(Error::End);
        }
        self.cache >>= n;
        self.avail -= n;
        Ok(())
    }
    #[inline(always)]
    pub fn read_bits_leq32(&mut self, n: u32) -> Result<u32> {
        if self.avail < n {
            self.refill()
        }
        let value = self.cache & ((1 << n) - 1);
        self.skip(n)?;
        Ok(value as u32)
    }
    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_bits_leq32(1)? != 0)
    }
    pub fn read_bits_leq64(&mut self, n: u32) -> Result<u64> {
        let lo = u64::from(self.read_bits_leq32(n.min(32))?);
        Ok(lo | (u64::from(self.read_bits_leq32(n.saturating_sub(32))?) << 32))
    }
}

// The low six bits hold the total code length. Zero denotes a pair of
// child slots, used only for codes longer than the first lookup.
pub struct Codebook {
    mask: usize,
    bits: u32,
    table: Vec<u32>,
}
impl Codebook {
    pub fn new(words: &[u32], lens: &[u8], values: &[u32]) -> Result<Self> {
        let bits = u32::from(lens.iter().copied().max().unwrap_or(0).min(9));
        let size = 1 << bits;
        let mut table =
            Vec::with_capacity(size + 2 * lens.iter().filter(|&&n| u32::from(n) > bits).count());
        table.resize(size, 0);
        for ((&word, &len), &value) in words.iter().zip(lens).zip(values) {
            let n = u32::from(len);
            if !(1..=32).contains(&n) {
                return decode_error("invalid code length");
            }
            let key = (word.reverse_bits() >> (32 - n)) as usize;
            let entry = (value << 6) | n;
            if n <= bits {
                for slot in table[key..size].iter_mut().step_by(1 << n) {
                    *slot = entry;
                }
            } else {
                let mut slot = key & (size - 1);
                for shift in bits..n {
                    if table[slot] == 0 {
                        table[slot] = (table.len() as u32) << 6;
                        table.extend([0, 0]);
                    }
                    if table[slot] & 63 != 0 {
                        return decode_error("invalid code prefix");
                    }
                    slot = (table[slot] >> 6) as usize + ((key >> shift) & 1);
                }
                table[slot] = entry;
            }
        }
        Ok(Self {
            mask: size - 1,
            bits,
            table,
        })
    }
    #[inline(always)]
    pub fn read(&self, bs: &mut BitReaderRtl<'_>) -> Result<u32> {
        if bs.avail < 32 {
            bs.refill()
        }
        let mut entry = self.table[bs.cache as usize & self.mask];
        let mut secondary = bs.cache >> self.bits;
        while entry & 63 == 0 {
            if entry == 0 {
                return Err(Error::End);
            }
            entry = self.table[(entry >> 6) as usize + (secondary as usize & 1)];
            secondary >>= 1;
        }
        bs.skip(entry & 63)?;
        Ok(entry >> 6)
    }
}
