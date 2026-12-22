// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use super::mdct::{Block, Imdct};
use super::window::{Window, Windows};
use crate::lanes::Lanes;

pub struct Dsp {
    /// DSP channels (max. 256 per-spec, but actually limited to 32 by Symphonia).
    pub channels: Vec<DspChannel>,
    /// IMDCT for short-blocks.
    pub imdct_short: Imdct,
    /// IMDCT for long-blocks.
    pub imdct_long: Imdct,
    /// Windows for overlap-add.
    pub windows: Windows,
    /// Previous block flag.
    pub prev_block_flag: Option<bool>,
}

pub struct DspChannel {
    /// The channel floor buffer.
    pub floor: Vec<f32>,
    /// The channel residue buffer.
    pub residue: Vec<f32>,
    /// Do not decode!
    pub do_not_decode: bool,
    /// The last quarter of the previous block, for overlap-add. The third is its mirror image.
    overlap: Vec<[f32; 8]>,
    /// Short block size.
    bs0: usize,
    /// Long block size.
    bs1: usize,
}

impl DspChannel {
    pub fn new(bs0_exp: u8, bs1_exp: u8) -> Self {
        let bs0 = 1 << bs0_exp;
        let bs1 = 1 << bs1_exp;

        DspChannel {
            floor: vec![0.0; bs1 >> 1],
            residue: vec![0.0; bs1 >> 1],
            overlap: vec![[0.0; 8]; bs1 >> 5],
            do_not_decode: false,
            bs0,
            bs1,
        }
    }

    #[inline(always)]
    pub fn synth<V: Lanes>(
        &mut self,
        block_flag: bool,
        prev_block_flag: bool,
        windows: &Windows,
        imdct: &mut Imdct,
        buf: &mut [f32],
    ) {
        // Eighths of a quarter of the current, the previous, and the shorter of the two blocks.
        let [now, prev] = [block_flag, prev_block_flag]
            .map(|long| if long { self.bs1 } else { self.bs0 } / 4 / 8);
        let both = now.min(prev);

        // Perform the inverse MDCT on the audio spectrum.
        let current = imdct.imdct::<V>(&self.floor[..2 * 8 * now]);

        // Overlap-add and windowing with the previous block, around the center of its right half
        // and of the left half of the current one. What a longer block has beyond the shorter one
        // is left as is.
        let win = if block_flag && prev_block_flag {
            &windows.long
        } else {
            &windows.short
        };
        let (buf, _) = buf.as_chunks_mut::<8>();
        let (before, buf) = buf.split_at_mut(prev - both);
        let (overlapped, after) = buf.split_at_mut(2 * both);
        for (out, x) in before.iter_mut().rev().zip(&self.overlap[both..prev]) {
            V::load(x).reverse().store(out);
        }
        overlap_add::<V>(overlapped, &self.overlap[..both], &current[..both], win);
        for (out, x) in after.iter_mut().zip(&current[both..]) {
            *out = x.re;
        }

        // Save the right half for later.
        for (overlap, x) in self.overlap.iter_mut().zip(current) {
            *overlap = x.im;
        }
    }
}

/// Windows and adds two halves, given from the center outwards.
#[inline(always)]
fn overlap_add<V: Lanes>(out: &mut [[f32; 8]], prev: &[[f32; 8]], now: &[Block], win: &Window) {
    let (left, right) = out.split_at_mut(prev.len());
    assert!(right.len() == win.len());
    let inputs = prev.iter().zip(now).zip(win);

    for ((left, right), ((prev, now), [upper, lower])) in
        left.iter_mut().rev().zip(right).zip(inputs)
    {
        let [prev, now, upper, lower] = [prev, &now.re, upper, lower].map(|x| V::load(x));
        (prev.mul(upper).sub(now.mul(lower)).reverse()).store(left);
        prev.mul(lower).add(now.mul(upper)).store(right);
    }
}
