use super::{
    OGG_PAGE_HEADER_LEN, legacy_granules,
    vorbis::{IdentHeader, VorbisDecoder, identify},
};
use std::path::Path;

pub(super) fn checksum(page: &[u8]) -> u32 {
    // TABLES[n][x] advances byte x past n more bytes, to look up 16 at once.
    static TABLES: [[u32; 256]; 16] = {
        let mut t = [[0; 256]; 16];
        let mut i = 0;
        while i < 16 * 256 {
            let (n, byte) = (i / 256, i % 256);
            let mut x = if n == 0 {
                (byte as u32) << 24
            } else {
                t[n - 1][byte]
            };
            let mut j = 0;
            while j < 8 {
                x = (x << 1) ^ if x >> 31 != 0 { 0x04c11db7 } else { 0 };
                j += 1;
            }
            t[n][byte] = x;
            i += 1;
        }
        t
    };
    fn update(mut crc: u32, bytes: &[u8]) -> u32 {
        let (blocks, rest) = bytes.as_chunks::<16>();
        for block in blocks {
            let mut x = *block;
            for (x, crc) in x.iter_mut().zip(crc.to_be_bytes()) {
                *x ^= crc;
            }
            crc = (0..16).fold(0, |crc, i| crc ^ TABLES[15 - i][usize::from(x[i])]);
        }
        rest.iter().fold(crc, |crc, &byte| {
            (crc << 8) ^ TABLES[0][usize::from((crc >> 24) as u8 ^ byte)]
        })
    }
    let crc = update(update(0, &page[..22]), &[0; 4]);
    update(crc, &page[26..])
}

struct Page<'a> {
    bytes: &'a [u8],
    laces: &'a [u8],
    body: &'a [u8],
    serial: u32,
    granule: u64,
}
fn page(data: &[u8]) -> Option<Page<'_>> {
    let h = data.get(..OGG_PAGE_HEADER_LEN)?;
    if !h.starts_with(b"OggS\0") {
        return None;
    }
    let start = h.len() + usize::from(h[26]);
    let laces = data.get(h.len()..start)?;
    let end = start + laces.iter().map(|&x| usize::from(x)).sum::<usize>();
    Some(Page {
        bytes: data.get(..end)?,
        laces,
        body: &data[start..end],
        serial: u32::from_le_bytes(h[14..18].try_into().unwrap()),
        granule: u64::from_le_bytes(h[6..14].try_into().unwrap()),
    })
}
fn pages(mut data: &[u8]) -> impl Iterator<Item = Page<'_>> {
    std::iter::from_fn(move || {
        while !data.is_empty() {
            if let Some(p) = page(data) {
                data = &data[p.bytes.len()..];
                if checksum(p.bytes) == u32::from_le_bytes(p.bytes[22..26].try_into().unwrap()) {
                    return Some(p);
                }
            } else {
                data = &data[1..];
                data = &data[data.windows(4).position(|w| w == b"OggS")?..];
            }
        }
        None
    })
}
fn header_error(data: &[u8], path: &Path) -> String {
    let reason = match data.windows(4).position(|w| w == b"OggS") {
        None => "unsupported feature: core (probe): no suitable format reader found",
        Some(start) => match page(&data[start..]) {
            None => "unexpected end of file",
            Some(p)
                if checksum(p.bytes) != u32::from_le_bytes(p.bytes[22..26].try_into().unwrap()) =>
            {
                "malformed stream: ogg: crc mismatch"
            }
            _ => return format!("ogg {} has no Vorbis track", path.display()),
        },
    };
    format!("ogg header parse {} failed: {reason}", path.display())
}
pub(super) fn header(data: &[u8], path: &Path) -> Result<IdentHeader, String> {
    pages(data)
        .find_map(|p| identify(p.body).ok())
        .ok_or_else(|| header_error(data, path))
}
pub(super) fn decode(data: &[u8], path: &Path) -> Result<(IdentHeader, Vec<f32>), String> {
    let legacy = legacy_granules(data);
    let mut pages = pages(data);
    let (serial, ident) = pages
        .find_map(|p| identify(p.body).ok().map(|h| (p.serial, h)))
        .ok_or_else(|| header_error(data, path))?;
    let stride = if ident.n_channels == 2 {
        1
    } else {
        ident.n_channels as usize
    };
    // The final page gives a bounded capacity hint. Do not trust unvalidated
    // granules to size an allocation on arbitrary input.
    let hint = data[data.len().saturating_sub(65307)..]
        .windows(4)
        .rposition(|w| w == b"OggS")
        .and_then(|i| page(&data[data.len().saturating_sub(65307) + i..]))
        .filter(|p| p.serial == serial && p.granule <= data.len() as u64 * 1024)
        .map_or(0, |p| p.granule as usize);
    let mut out = Vec::with_capacity((hint + 4096).saturating_mul(stride).min(1 << 26));
    // Large enough for the setup header of common encoders.
    let mut partial = Vec::with_capacity(1 << 13);
    let mut decoder: Option<VorbisDecoder> = None;
    let mut previous_end = None;
    for p in pages.filter(|p| p.serial == serial) {
        let page_start = out.len();
        let mut start = 0;
        let mut end = 0;
        if p.bytes[5] & 1 == 0 {
            partial.clear();
        }
        for &lace in p.laces {
            end += usize::from(lace);
            if lace == 255 {
                continue;
            }
            let mut packet = &p.body[start..end];
            start = end;
            if !partial.is_empty() {
                partial.extend_from_slice(packet);
                packet = &partial;
            }
            if let Some(codec) = &mut decoder {
                // Invalid packets are recoverable at the next packet boundary.
                let _ = codec.decode(packet, &mut out);
            } else if packet.starts_with(b"\x05vorbis") {
                decoder = Some(VorbisDecoder::new(ident, packet).map_err(|e| {
                    format!("create Vorbis decoder for {} failed: {e}", path.display())
                })?);
            }
            partial.clear();
        }
        partial.extend_from_slice(&p.body[start..]);
        // The granule describes the end of *this* page. A backwards
        // timestamp can discard its packets but never prior pages' PCM.
        if out.len() != page_start {
            if let Some(start) = previous_end.or_else(|| (p.bytes[5] & 4 != 0).then_some(0)) {
                if !legacy && p.granule != u64::MAX {
                    let frames = p.granule.saturating_sub(start) as usize;
                    out.truncate(page_start.saturating_add(frames.saturating_mul(stride)));
                }
            }
            previous_end = Some(p.granule);
        } else {
            previous_end = None;
        }
        if p.bytes[5] & 4 != 0 {
            break;
        }
    }
    if decoder.is_none() {
        return Err(format!(
            "ogg header parse {} failed: unexpected end of file",
            path.display()
        ));
    }
    Ok((ident, out))
}
