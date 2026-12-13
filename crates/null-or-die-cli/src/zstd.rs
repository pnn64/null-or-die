//! Zstandard frames for JSON fixtures (RFC 8878). No external dictionary.
type Result<T> = std::result::Result<T, &'static str>;
const INVALID: &str = "invalid Zstandard frame";
fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    data.split_off(..n).ok_or("truncated Zstandard frame")
}
fn le(data: &[u8]) -> usize {
    let mut word = [0u8; 8];
    let n = data.len().min(8);
    word[..n].copy_from_slice(&data[..n]);
    u64::from_le_bytes(word) as usize
}
fn number(data: &mut &[u8], n: usize) -> Result<usize> {
    Ok(le(take(data, n)?))
}
fn mask(n: usize) -> usize {
    (1usize << n) - 1
}

// Compressed streams are consumed from the final stop bit backwards.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Result<Self> {
        let last = *data.last().ok_or(INVALID)?;
        if last == 0 {
            return Err(INVALID);
        }
        Ok(Self {
            data,
            pos: (data.len() - 1) * 8 + last.ilog2() as usize,
        })
    }
    #[inline]
    fn peek(&self, n: usize) -> usize {
        let start = self.pos.saturating_sub(n);
        let bytes = &self.data[start / 8..];
        let word = if let Some(b) = bytes.first_chunk() {
            u64::from_le_bytes(*b) as usize
        } else {
            le(bytes)
        };
        ((word >> (start % 8)) << n.saturating_sub(self.pos)) & mask(n)
    }
    fn read(&mut self, n: usize) -> Result<usize> {
        let v = self.peek(n);
        self.pos = self.pos.checked_sub(n).ok_or(INVALID)?;
        Ok(v)
    }
}
#[derive(Clone, Copy, Default)]
struct Entry {
    symbol: u8,
    bits: u8,
    base: u16,
}
#[derive(Default)]
struct Table {
    log: usize,
    entries: Vec<Entry>,
}
impl Table {
    fn build(&mut self, log: usize, counts: &[i16]) -> Result<()> {
        let size = 1 << log;
        self.log = log;
        self.entries.clear();
        self.entries.resize(size, Entry::default());
        let mut high = size;
        let mut next = [0usize; 256];
        for (s, &n) in counts.iter().enumerate() {
            if n == -1 {
                high = high.checked_sub(1).ok_or(INVALID)?;
                self.entries[high].symbol = s as u8;
            }
            next[s] = n.unsigned_abs() as usize;
        }
        if next.iter().sum::<usize>() != size {
            return Err(INVALID);
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mut pos = 0;
        for (s, &n) in counts.iter().enumerate() {
            for _ in 0..n {
                self.entries[pos].symbol = s as u8;
                loop {
                    pos = (pos + step) & (size - 1);
                    if pos < high {
                        break;
                    }
                }
            }
        }
        for entry in &mut self.entries {
            let state = &mut next[entry.symbol as usize];
            let bits = log - state.ilog2() as usize;
            entry.bits = bits as u8;
            entry.base = ((*state << bits) - size) as u16;
            *state += 1;
        }
        Ok(())
    }
    fn read(&mut self, data: &mut &[u8], max_log: usize) -> Result<()> {
        let log = 5 + (*data.first().ok_or(INVALID)? as usize & 15);
        if log > max_log {
            return Err(INVALID);
        }
        let mut pos = 4;
        let mut counts = [0i16; 256];
        let mut i = 0;
        let mut remaining = 1usize << log;
        let bits = |p: usize| -> Result<usize> {
            let s = data.get(p / 8..).ok_or(INVALID)?;
            Ok(le(&s[..s.len().min(3)]) >> (p % 8))
        };
        while remaining > 0 {
            let width = (remaining + 1).ilog2() as usize;
            let cutoff = (2 << width) - 2 - remaining;
            let raw = bits(pos)?;
            let mut n = raw & mask(width);
            pos += width;
            if n >= cutoff {
                n = raw & mask(width + 1);
                pos += 1;
                if n >= 1 << width {
                    n -= cutoff;
                }
            }
            let count = n as i16 - 1;
            *counts.get_mut(i).ok_or(INVALID)? = count;
            i += 1;
            remaining = remaining
                .checked_sub(count.unsigned_abs() as usize)
                .ok_or(INVALID)?;
            if count == 0 {
                loop {
                    let skip = bits(pos)? & 3;
                    pos += 2;
                    i += skip;
                    if skip < 3 {
                        break;
                    }
                }
            }
        }
        take(data, pos.div_ceil(8))?;
        self.build(log, &counts[..i])
    }
    fn entry(&self, state: usize) -> Result<Entry> {
        self.entries.get(state).copied().ok_or(INVALID)
    }
}
impl Entry {
    fn next(self, bits: &mut Bits<'_>) -> Result<usize> {
        Ok(self.base as usize + bits.read(self.bits as usize)?)
    }
}

#[derive(Default)]
struct Huffman {
    log: usize,
    table: Vec<(u8, u8)>,
}
impl Huffman {
    fn read(&mut self, data: &mut &[u8]) -> Result<()> {
        let h = number(data, 1)?;
        let mut weights = [0u8; 256];
        let mut n = 0;
        if h >= 128 {
            n = h - 127;
            let raw = take(data, n.div_ceil(2))?;
            for i in 0..n {
                weights[i] = (raw[i / 2] >> if i % 2 == 0 { 4 } else { 0 }) & 15;
            }
        } else {
            let mut raw = take(data, h)?;
            let mut table = Table::default();
            table.read(&mut raw, 6)?;
            let mut bits = Bits::new(raw)?;
            let mut states = [bits.read(table.log)?, bits.read(table.log)?];
            loop {
                if n >= 254 {
                    return Err(INVALID);
                }
                let e = table.entry(states[n % 2])?;
                weights[n] = e.symbol;
                if e.bits as usize > bits.pos {
                    weights[n + 1] = table.entry(states[1 - n % 2])?.symbol;
                    n += 2;
                    break;
                }
                states[n % 2] = e.next(&mut bits)?;
                n += 1;
            }
        }
        let mut total = 0usize;
        for &w in &weights[..n] {
            if w > 11 {
                return Err(INVALID);
            }
            total += (1 << w) >> 1;
        }
        if total == 0 || total >= 2048 {
            return Err(INVALID);
        }
        self.log = total.ilog2() as usize + 1;
        let rest = (1 << self.log) - total;
        if !rest.is_power_of_two() {
            return Err(INVALID);
        }
        weights[n] = rest.ilog2() as u8 + 1;
        self.table.clear();
        self.table.reserve(1 << self.log);
        for w in 1..=self.log {
            for (s, &v) in weights[..=n].iter().enumerate() {
                if v as usize == w {
                    self.table.resize(
                        self.table.len() + (1 << (w - 1)),
                        (s as u8, (self.log + 1 - w) as u8),
                    );
                }
            }
        }
        Ok(())
    }
    fn stream(&self, data: &[u8], size: usize, out: &mut Vec<u8>) -> Result<()> {
        if self.table.is_empty() {
            return Err(INVALID);
        }
        let mut bits = Bits::new(data)?;
        for _ in 0..size {
            let (v, len) = self.table[bits.peek(self.log)];
            bits.pos = bits.pos.checked_sub(len as usize).ok_or(INVALID)?;
            out.push(v);
        }
        if bits.pos != 0 {
            return Err(INVALID);
        }
        Ok(())
    }
    fn literals(&mut self, data: &mut &[u8], out: &mut Vec<u8>) -> Result<()> {
        let first = *data.first().ok_or(INVALID)?;
        let kind = first & 3;
        let fmt = (first >> 2) & 3;
        out.clear();
        if kind < 2 {
            let size = match fmt {
                0 | 2 => number(data, 1)? >> 3,
                1 => number(data, 2)? >> 4,
                _ => number(data, 3)? >> 4,
            };
            if size > 131072 {
                return Err(INVALID);
            }
            if kind == 0 {
                out.extend_from_slice(take(data, size)?)
            } else {
                out.resize(size, number(data, 1)? as u8)
            }
            return Ok(());
        }
        let (bytes, width) = match fmt {
            0 | 1 => (3, 10),
            2 => (4, 14),
            _ => (5, 18),
        };
        let header = take(data, bytes)?;
        let mut raw = [0; 8];
        raw[..bytes].copy_from_slice(header);
        let packed = u64::from_le_bytes(raw) >> 4;
        let size = packed as usize & mask(width);
        if size > 131072 {
            return Err(INVALID);
        }
        let mut compressed = take(data, (packed >> width) as usize)?;
        if kind == 2 {
            self.read(&mut compressed)?;
        }
        out.reserve(size);
        if fmt != 0 {
            let lens = take(&mut compressed, 6)?;
            let chunk = size.div_ceil(4);
            if 3 * chunk > size {
                return Err(INVALID);
            }
            for pair in lens.chunks_exact(2) {
                self.stream(take(&mut compressed, le(pair))?, chunk, out)?;
            }
        }
        self.stream(compressed, size - out.len(), out)
    }
}

const LL: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
const ML: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
const OF: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];
const LL_EXTRA: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];
const ML_EXTRA: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];
const fn bases<const N: usize>(mut base: usize, bits: [u8; N]) -> [usize; N] {
    let mut b = [0; N];
    let mut i = 0;
    while i < N {
        b[i] = base;
        base += 1 << bits[i];
        i += 1;
    }
    b
}
const LL_BASE: [usize; 36] = bases(0, LL_EXTRA);
const ML_BASE: [usize; 53] = bases(3, ML_EXTRA);
const DEFAULTS: [(usize, &[i16]); 3] = [(6, &LL), (5, &OF), (6, &ML)];

struct Frame {
    huff: Huffman,
    tables: [Table; 3],
    literals: Vec<u8>,
    repeat: [usize; 3],
}
impl Frame {
    fn block(&mut self, mut data: &[u8], out: &mut Vec<u8>, frame_start: usize) -> Result<()> {
        self.huff.literals(&mut data, &mut self.literals)?;
        let mut lit = &self.literals[..];
        let count = match number(&mut data, 1)? {
            0 => {
                if !data.is_empty() {
                    return Err(INVALID);
                }
                out.extend_from_slice(lit);
                return Ok(());
            }
            255 => number(&mut data, 2)? + 0x7f00,
            n if n >= 128 => ((n - 128) << 8) + number(&mut data, 1)?,
            n => n,
        };
        let modes = number(&mut data, 1)?;
        if modes & 3 != 0 {
            return Err(INVALID);
        }
        for (i, t) in self.tables.iter_mut().enumerate() {
            match modes >> (6 - 2 * i) & 3 {
                0 => t.build(DEFAULTS[i].0, DEFAULTS[i].1)?,
                1 => {
                    t.log = 0;
                    t.entries.clear();
                    t.entries.push(Entry {
                        symbol: number(&mut data, 1)? as u8,
                        ..Entry::default()
                    });
                }
                2 => t.read(&mut data, if i == 1 { 8 } else { 9 })?,
                _ => {}
            }
        }
        let mut bits = Bits::new(data)?;
        let [ll, of, ml] = &self.tables;
        let mut l = bits.read(ll.log)?;
        let mut o = bits.read(of.log)?;
        let mut m = bits.read(ml.log)?;
        let limit = out.len() + 131072;
        for i in 0..count {
            let a = ll.entry(l)?;
            let b = of.entry(o)?;
            let c = ml.entry(m)?;
            let lc = a.symbol as usize;
            let oc = b.symbol as usize;
            let mc = c.symbol as usize;
            if lc >= 36 || mc >= 53 || oc > 31 {
                return Err(INVALID);
            }
            let code = (1 << oc) + bits.read(oc)?;
            let len = ML_BASE[mc] + bits.read(ML_EXTRA[mc] as usize)?;
            let n = LL_BASE[lc] + bits.read(LL_EXTRA[lc] as usize)?;
            if i + 1 < count {
                l = a.next(&mut bits)?;
                m = c.next(&mut bits)?;
                o = b.next(&mut bits)?;
            }
            let [x, y, z] = self.repeat;
            self.repeat = if code > 3 {
                [code - 3, x, y]
            } else {
                match code + usize::from(n == 0) {
                    1 => [x, y, z],
                    2 => [y, x, z],
                    3 => [z, x, y],
                    _ => [x.saturating_sub(1), x, y],
                }
            };
            let distance = self.repeat[0];
            if out.len() + n + len > limit {
                return Err(INVALID);
            }
            out.extend_from_slice(take(&mut lit, n)?);
            if distance == 0 || distance > out.len() - frame_start {
                return Err(INVALID);
            }
            let src = out.len() - distance;
            let mut left = len;
            while left > 0 {
                let chunk = left.min(out.len() - src);
                out.extend_from_within(src..src + chunk);
                left -= chunk;
            }
        }
        if bits.pos != 0 || out.len() + lit.len() > limit {
            return Err(INVALID);
        }
        out.extend_from_slice(lit);
        Ok(())
    }
}

pub fn decode(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(2));
    if data.is_empty() {
        return Err(INVALID);
    }
    while !data.is_empty() {
        let start = out.len();
        match number(&mut data, 4)? {
            0x184d2a50..=0x184d2a5f => {
                let size = number(&mut data, 4)?;
                take(&mut data, size)?;
                continue;
            }
            0xfd2fb528 => {}
            _ => return Err(INVALID),
        }
        let flags = number(&mut data, 1)?;
        if flags & 8 != 0 {
            return Err(INVALID);
        }
        let single = flags & 32 != 0;
        if !single {
            take(&mut data, 1)?;
        }
        if number(&mut data, [0, 1, 2, 4][flags & 3])? != 0 {
            return Err("dictionary required");
        }
        let size_len = [usize::from(single), 2, 4, 8][flags >> 6];
        let size = number(&mut data, size_len)? + if size_len == 2 { 256 } else { 0 };
        let mut frame = Frame {
            huff: Huffman::default(),
            tables: Default::default(),
            literals: Vec::new(),
            repeat: [1, 4, 8],
        };
        loop {
            let h = number(&mut data, 3)?;
            let n = h >> 3;
            if n > 131072 {
                return Err(INVALID);
            }
            match h >> 1 & 3 {
                0 => out.extend_from_slice(take(&mut data, n)?),
                1 => out.resize(out.len() + n, number(&mut data, 1)? as u8),
                2 => frame.block(take(&mut data, n)?, &mut out, start)?,
                _ => return Err(INVALID),
            }
            if h & 1 != 0 {
                break;
            }
        }
        if size_len != 0 && size != out.len() - start {
            return Err(INVALID);
        }
        if flags & 4 != 0 && number(&mut data, 4)? != checksum(&out[start..]) as usize {
            return Err("checksum mismatch");
        }
    }
    Ok(out)
}

// Zstandard uses the low word of XXH64 with seed zero.
fn checksum(input: &[u8]) -> u32 {
    const A: u64 = 11400714785074694791;
    const B: u64 = 14029467366897019727;
    const C: u64 = 1609587929392839161;
    const D: u64 = 9650029242287828579;
    const E: u64 = 2870177450012600261;
    fn round(acc: u64, v: u64) -> u64 {
        acc.wrapping_add(v.wrapping_mul(B))
            .rotate_left(31)
            .wrapping_mul(A)
    }
    let mut data = input;
    let mut h = E;
    if data.len() >= 32 {
        let mut lanes = [A.wrapping_add(B), B, 0, 0u64.wrapping_sub(A)];
        while let Some(block) = data.split_off(..32) {
            for (a, bytes) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
                *a = round(*a, u64::from_le_bytes(*bytes));
            }
        }
        h = 0;
        for (v, r) in lanes.into_iter().zip([1, 7, 12, 18]) {
            h = h.wrapping_add(v.rotate_left(r));
        }
        for v in lanes {
            h = (h ^ round(0, v)).wrapping_mul(A).wrapping_add(D);
        }
    }
    h = h.wrapping_add(input.len() as u64);
    while let Some(word) = data.split_off(..8) {
        h = (h ^ round(0, u64::from_le_bytes(word.try_into().unwrap())))
            .rotate_left(27)
            .wrapping_mul(A)
            .wrapping_add(D);
    }
    if let Some(word) = data.split_off(..4) {
        h = (h ^ (le(word) as u64).wrapping_mul(A))
            .rotate_left(23)
            .wrapping_mul(B)
            .wrapping_add(C);
    }
    for &v in data {
        h = (h ^ u64::from(v).wrapping_mul(E))
            .rotate_left(11)
            .wrapping_mul(A);
    }
    h = (h ^ (h >> 33)).wrapping_mul(B);
    h = (h ^ (h >> 29)).wrapping_mul(C);
    (h ^ (h >> 32)) as u32
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    acc: u64,
    n: usize,
}
impl Writer {
    fn write(&mut self, v: usize, n: usize) {
        self.acc |= (v as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.bytes.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
}

// Invert the small predefined state tables once for the reference writer.
fn defaults() -> &'static [Table; 3] {
    static TABLES: std::sync::OnceLock<[Table; 3]> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        DEFAULTS.map(|(log, counts)| {
            let mut t = Table::default();
            t.build(log, counts).unwrap();
            t
        })
    })
}
struct Match {
    literals: usize,
    len: usize,
    offset: usize,
}
fn compress(data: &[u8], level: i32) -> Vec<u8> {
    let mut writer = Writer::default();
    let mut matches = Vec::with_capacity(data.len() / 12);
    let mut last = [0u16; 2048];
    let mut prev = Vec::with_capacity(data.len());
    let mut cursor = 0;
    let mut start = 0;
    let mut literals = Vec::with_capacity(data.len());
    let depth = match level {
        ..=1 => 1,
        2..=6 => 4,
        7..=14 => 12,
        15..=19 => 32,
        _ => 64,
    };
    while cursor + 4 <= data.len() {
        let word = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap());
        let h = (word.wrapping_mul(2654435761) >> 21) as usize;
        let mut link = last[h];
        prev.push(link);
        last[h] = (cursor + 1) as u16;
        let mut best = 3;
        let mut distance = 0;
        for _ in 0..depth {
            if link == 0 {
                break;
            }
            let pos = link as usize - 1;
            if data[pos..pos + 4] == data[cursor..cursor + 4] {
                let mut n = 4;
                while cursor + n < data.len() && data[pos + n] == data[cursor + n] {
                    n += 1;
                }
                if n > best {
                    best = n;
                    distance = cursor - pos;
                }
                if cursor + n == data.len() {
                    break;
                }
            }
            link = prev[pos];
        }
        if distance == 0 {
            cursor += 1;
            continue;
        }
        literals.extend_from_slice(&data[start..cursor]);
        matches.push(Match {
            literals: cursor - start,
            len: best,
            offset: distance + 3,
        });
        cursor += best;
        prev.resize(cursor, 0);
        start = cursor;
    }
    literals.extend_from_slice(&data[start..]);
    let n = literals.len();
    let (head, len) = if n < 32 {
        (n << 3, 1)
    } else if n < 4096 {
        ((n << 4) | 4, 2)
    } else {
        ((n << 4) | 12, 3)
    };
    writer.bytes.reserve(data.len() + 8);
    writer.bytes.extend_from_slice(&head.to_le_bytes()[..len]);
    writer.bytes.extend(literals);
    let count = matches.len();
    if count < 128 {
        writer.bytes.push(count as u8)
    } else {
        writer.bytes.extend(((count as u16) | 0x8000).to_be_bytes());
    }
    if count == 0 {
        return writer.bytes;
    }
    writer.bytes.push(0);
    let tables = defaults();
    let mut states = [0; 3];
    for (i, m) in matches.iter().rev().enumerate() {
        let l = LL_BASE.partition_point(|&v| v <= m.literals) - 1;
        let k = ML_BASE.partition_point(|&v| v <= m.len) - 1;
        let o = m.offset.ilog2() as usize;
        let codes = [l, o, k];
        // Decoding reads the next literal, match and offset states in that
        // order, so write the state transitions in reverse order.
        for j in [1, 2, 0] {
            let next = states[j];
            let (idx, e) = tables[j]
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| {
                    e.symbol as usize == codes[j]
                        && (i == 0
                            || (e.base as usize..e.base as usize + (1 << e.bits)).contains(&next))
                })
                .unwrap();
            if i != 0 {
                writer.write(next - e.base as usize, e.bits as usize);
            }
            states[j] = idx;
        }
        writer.write(m.literals - LL_BASE[l], LL_EXTRA[l] as usize);
        writer.write(m.len - ML_BASE[k], ML_EXTRA[k] as usize);
        writer.write(m.offset - (1 << o), o);
    }
    for j in [2, 1, 0] {
        writer.write(states[j], tables[j].log);
    }
    writer.write(1, 1);
    if writer.n != 0 {
        writer.bytes.push(writer.acc as u8);
    }
    writer.bytes
}
pub fn encode(data: &[u8], level: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.extend([0x28, 0xb5, 0x2f, 0xfd, 0, 0x30]);
    if data.is_empty() {
        out.extend([1, 0, 0]);
        return out;
    }
    let mut blocks = data.chunks(65535).peekable();
    while let Some(raw) = blocks.next() {
        let compressed = compress(raw, level);
        let (kind, payload) = if compressed.len() < raw.len() {
            (4, &compressed[..])
        } else {
            (0, raw)
        };
        let header = payload.len() << 3 | kind | usize::from(blocks.peek().is_none());
        out.extend_from_slice(&header.to_le_bytes()[..3]);
        out.extend_from_slice(payload);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checksummed_reference_frame() {
        // Encoded independently with libzstd at level 19.
        let mut frame = [
            40, 181, 47, 253, 100, 24, 0, 37, 1, 0, 232, 123, 34, 98, 105, 97, 115, 95, 109, 115,
            34, 58, 48, 44, 34, 115, 108, 111, 116, 34, 58, 34, 110, 117, 108, 108, 34, 125, 10,
            123, 1, 0, 225, 159, 154, 78, 233, 140, 252, 191,
        ];
        assert_eq!(
            decode(&frame).unwrap(),
            b"{\"bias_ms\":0,\"slot\":\"null\"}\n".repeat(10)
        );
        *frame.last_mut().unwrap() ^= 1;
        assert_eq!(decode(&frame), Err("checksum mismatch"));
    }

    #[test]
    fn round_trip() {
        for input in [
            vec![],
            vec![0; 140000],
            b"hello".to_vec(),
            b"abcabcdeabcabcde".repeat(9000),
        ] {
            let encoded = encode(&input, 19);
            assert_eq!(decode(&encoded).unwrap(), input);
            for i in 0..encoded.len() {
                assert!(decode(&encoded[..i]).is_err());
            }
        }
    }
}
