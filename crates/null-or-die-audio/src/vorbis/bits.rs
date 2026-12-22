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

#[derive(Clone, Copy)]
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
    /// Tops the cache up to at least 56 bits, if the packet has them.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some((word, _)) = self.data.split_first_chunk::<8>() {
            // Bits above `avail` belong to the next byte, which is read again later.
            self.cache |= u64::from_le_bytes(*word) << self.avail;
            self.data = &self.data[(63 - self.avail as usize) / 8..];
            self.avail |= 56;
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
    #[inline(always)]
    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_bits_leq32(1)? != 0)
    }
    pub fn read_bits_leq64(&mut self, n: u32) -> Result<u64> {
        let lo = u64::from(self.read_bits_leq32(n.min(32))?);
        Ok(lo | (u64::from(self.read_bits_leq32(n.saturating_sub(32))?) << 32))
    }
}

/// A two-level Huffman lookup.
///
/// The bits after a short code spread its lookups over the whole first level. Keep that small, as
/// those of all codebooks compete for the L1 cache, and their latency limits decoding.
pub struct Codebook {
    /// By the next bits, the length of the code in the low 4 bits and its value above them. Length
    /// 0 denotes a longer code or a larger value, with the index of its root in `nodes` instead.
    short: [u16; 1 << Self::BITS],
    mask: usize,
    /// The length of the longest code. Without any codes, more than a reader ever has.
    longest: u32,
    /// The total code length in the low 6 bits and the value above them. Length 0 denotes a pair of
    /// child nodes, by the index of the first one.
    nodes: Vec<u32>,
}
impl Codebook {
    const BITS: u32 = 9;

    pub fn new(words: &[u32], lens: &[u8], values: &[u32]) -> Result<Self> {
        let longest = u32::from(lens.iter().copied().max().unwrap_or(0));
        let bits = longest.min(Self::BITS);
        let mask = (1 << bits) - 1;
        let codes = || {
            words
                .iter()
                .zip(lens)
                .zip(values)
                .map(|((&word, &len), &value)| {
                    (
                        word.reverse_bits() >> (32 - u32::from(len)),
                        u32::from(len),
                        value,
                    )
                })
        };
        if lens.iter().any(|n| !(1..=32).contains(n)) {
            return decode_error("invalid code length");
        }
        let is_short = |len, value| len <= bits && value < 1 << 12;
        let long = codes()
            .filter(|&(_, len, value)| !is_short(len, value))
            .count();
        // Node 0 is not used, so that 0 marks what is not assigned yet.
        let mut nodes = Vec::with_capacity(if long == 0 { 0 } else { 1 + 2 * long });
        if long != 0 {
            nodes.push(0);
        }
        // Roots come first, for their indices to fit.
        let mut short = [0; 1 << Self::BITS];
        for (key, len, value) in codes() {
            let slots = short[..=mask].iter_mut().skip(key as usize & mask);
            if is_short(len, value) {
                let entry = (value << 4 | len) as u16;
                slots.step_by(1 << len).for_each(|slot| *slot = entry);
            } else {
                let mut slots = slots.step_by(1 << len.min(bits)).peekable();
                if slots.peek().is_some_and(|slot| **slot == 0) {
                    let entry = (nodes.len() << 4) as u16;
                    slots.for_each(|slot| *slot = entry);
                    nodes.push(0);
                }
            }
        }
        for (key, len, value) in codes().filter(|&(_, len, value)| !is_short(len, value)) {
            let root = short[key as usize & mask];
            if root & 15 != 0 {
                return decode_error("invalid code prefix");
            }
            let mut node = usize::from(root >> 4);
            for shift in bits..len {
                if nodes[node] == 0 {
                    nodes[node] = (nodes.len() as u32) << 6;
                    nodes.extend([0, 0]);
                }
                if nodes[node] & 63 != 0 {
                    return decode_error("invalid code prefix");
                }
                node = (nodes[node] >> 6) as usize + (key >> shift & 1) as usize;
            }
            nodes[node] = value << 6 | len;
        }
        Ok(Self {
            short,
            mask,
            longest: if longest == 0 { 65 } else { longest },
            nodes,
        })
    }
    /// The length and the value of the code that `bits` starts with. The length is 0 only if there
    /// are no codes.
    #[inline(always)]
    fn find(&self, bits: u64) -> (u32, u32) {
        let entry = u32::from(self.short[bits as usize & self.mask]);
        let (mut len, mut value) = (entry & 15, entry >> 4);
        if len == 0 {
            let mut rest = bits >> self.mask.count_ones();
            let mut node = value as usize;
            loop {
                let entry = self.nodes.get(node).copied().unwrap_or(0);
                (len, value) = (entry & 63, entry >> 6);
                if len != 0 || entry == 0 {
                    break;
                }
                node = value as usize + (rest as usize & 1);
                rest >>= 1;
            }
        }
        (len, value)
    }
    #[inline(always)]
    pub fn read(&self, bs: &mut BitReaderRtl<'_>) -> Result<u32> {
        // Always refilling is cheaper than mispredicting when to.
        bs.refill();
        let (len, value) = self.find(bs.cache);
        if len == 0 {
            return Err(Error::End);
        }
        bs.skip(len)?;
        Ok(value)
    }
    /// Reads `N` codes after a single refill. Returns none, and reads nothing, if they could be too
    /// long for that or if the packet is about to end.
    #[inline(always)]
    pub fn read_many<const N: usize>(&self, bs: &mut BitReaderRtl<'_>) -> Option<[u32; N]> {
        bs.refill();
        if bs.avail < N as u32 * self.longest {
            return None;
        }
        let mut values = [0; N];
        // Not a closure: those can end up as calls, with the reader in memory.
        for out in &mut values {
            let (len, value) = self.find(bs.cache);
            bs.cache >>= len;
            bs.avail -= len;
            *out = value;
        }
        Some(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_of_all_lengths_and_large_values_are_found() {
        for longest in [1, 5, 9, 10, 15, 32] {
            for base in [0, 4090, 131_000] {
                // 0, 10, 110, .. up to the longest length, and as many ones.
                let ones: Vec<u32> = (0..=longest).collect();
                let lens: Vec<u8> = ones.iter().map(|&n| longest.min(n + 1) as u8).collect();
                let words: Vec<u32> = (ones.iter().zip(&lens))
                    .map(|(&n, &len)| (((1u64 << n) - 1) << (u32::from(len) - n)) as u32)
                    .collect();
                let values: Vec<u32> = (base..=base + longest).collect();
                let book = Codebook::new(&words, &lens, &values).unwrap();
                for ((&n, &len), &value) in ones.iter().zip(&lens).zip(&values) {
                    let bytes = ((1u64 << n) - 1).to_le_bytes();
                    // With and without anything after the code.
                    for data in [&bytes[..], &bytes[..usize::from(len).div_ceil(8)]] {
                        let mut bs = BitReaderRtl::new(data);
                        assert_eq!(book.read(&mut bs).unwrap(), value, "{longest} {n}");
                        let left = bs.avail as usize + 8 * bs.data.len();
                        assert_eq!(left, 8 * data.len() - usize::from(len), "{longest} {n}");
                    }
                }
            }
        }
    }

    #[test]
    fn an_empty_codebook_ends_the_packet() {
        let book = Codebook::new(&[], &[], &[]).unwrap();
        assert!(matches!(
            book.read(&mut BitReaderRtl::new(&[0; 9])),
            Err(Error::End)
        ));
    }
}
