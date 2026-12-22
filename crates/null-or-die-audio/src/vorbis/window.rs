// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::f64::consts;

/// The left half of a window, from its middle outwards: eight values of the upper part of the
/// slope, and the eight values of the lower part that mirror them.
pub type Window = Vec<[[f32; 8]; 2]>;

fn window(bs: usize) -> Window {
    let len = bs / 2;
    let denom = f64::from(len as u32);
    let slope = |i: usize| {
        let num = f64::from(i as u32) + 0.5;
        let frac = consts::FRAC_PI_2 * (num / denom);
        (consts::FRAC_PI_2 * frac.sin().powi(2)).sin() as f32
    };

    (0..len / 2)
        .step_by(8)
        .map(|i| {
            [
                std::array::from_fn(|k| slope(len / 2 + i + k)),
                std::array::from_fn(|k| slope(len / 2 - 1 - i - k)),
            ]
        })
        .collect()
}

pub struct Windows {
    /// Short block window left-half curve.
    pub short: Window,
    /// Long block window left-half curve.
    pub long: Window,
}

impl Windows {
    pub fn new(blocksize0: usize, blocksize1: usize) -> Self {
        Windows {
            short: window(blocksize0),
            long: window(blocksize1),
        }
    }
}
