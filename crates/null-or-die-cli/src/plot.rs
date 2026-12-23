use std::fs;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::json::Value;

use crate::bias::{BiasPlotData, GraphOrientation};
use crate::cli::PlotCmd;
use crate::model::{KernelTarget, PlotReport};

pub fn run(args: &PlotCmd) -> Result<PlotReport, String> {
    if args.width == 0 || args.height == 0 {
        return Err("width and height must be > 0".to_string());
    }
    let text = fs::read_to_string(&args.input_json)
        .map_err(|e| format!("read {} failed: {e}", args.input_json.display()))?;
    let value: Value = crate::json::parse(text.as_bytes())
        .map_err(|e| format!("parse {} failed: {e}", args.input_json.display()))?;
    let mut biases = Vec::new();
    collect_biases(&value, &mut biases);
    if biases.is_empty() {
        return Err("no bias values found in JSON (bias_ms / bias_result / bias)".to_string());
    }
    write_bias_plot(
        &args.output_png,
        args.width,
        args.height,
        args.span_ms,
        &biases,
    )?;
    Ok(PlotReport {
        tool: crate::TOOL_NAME.to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        input_json: args.input_json.display().to_string(),
        output_png: args.output_png.display().to_string(),
        width: args.width,
        height: args.height,
        span_ms: args.span_ms,
        bias_count: biases.len(),
    })
}

fn collect_biases(value: &Value, out: &mut Vec<f64>) {
    match value {
        Value::Object(map) => {
            for key in ["bias_ms", "bias_result", "bias"] {
                if let Some(v) = map
                    .iter()
                    .rev()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v)
                    .and_then(parse_bias)
                {
                    out.push(v);
                }
            }
            for (_, v) in map {
                collect_biases(v, out);
            }
        }
        Value::Array(items) => {
            for v in items {
                collect_biases(v, out);
            }
        }
        _ => {}
    }
}

fn parse_bias(value: &Value) -> Option<f64> {
    if let Some(v) = value.as_f64() {
        Some(v)
    } else {
        value.as_str().and_then(|s| s.parse::<f64>().ok())
    }
}

fn write_bias_plot(
    path: &Path,
    width: u32,
    height: u32,
    span_ms: f64,
    biases: &[f64],
) -> Result<(), String> {
    let mut image = vec![255u8; (width as usize) * (height as usize) * 4];
    let center_x = width / 2;
    draw_vline(&mut image, width, height, center_x, [96, 96, 96, 255]);
    for bias in biases {
        let x = bias_to_x(*bias, span_ms, width);
        draw_vline(&mut image, width, height, x, [220, 40, 40, 255]);
    }
    write_rgba_png(path, width, height, &image)
}

fn bias_to_x(bias_ms: f64, span_ms: f64, width: u32) -> u32 {
    let span = if span_ms.abs() < f64::EPSILON {
        50.0
    } else {
        span_ms
    };
    let normalized = ((bias_ms + span) / (span * 2.0)).clamp(0.0, 1.0);
    (normalized * f64::from(width.saturating_sub(1))).round() as u32
}

fn draw_vline(image: &mut [u8], width: u32, height: u32, x: u32, rgba: [u8; 4]) {
    for y in 0..height {
        let idx = ((y * width + x) * 4) as usize;
        image[idx] = rgba[0];
        image[idx + 1] = rgba[1];
        image[idx + 2] = rgba[2];
        image[idx + 3] = rgba[3];
    }
}

/// The PNG files of one estimate's plots, which do not depend on the chart.
pub struct PlotImages([Vec<u8>; 3]);
const PLOT_NAMES: [&str; 3] = ["freqdomain", "beatdigest", "postkernel"];

pub fn write_nine_or_null_plots(
    report_dir: &Path,
    stem: &str,
    images: &PlotImages,
) -> Result<(), String> {
    if stem.trim().is_empty() {
        return Err("plot stem is empty".to_string());
    }
    fs::create_dir_all(report_dir)
        .map_err(|e| format!("create plot dir {} failed: {e}", report_dir.display()))?;
    for (name, png) in PLOT_NAMES.iter().zip(&images.0) {
        write_png(&report_dir.join(format!("bias-{name}-{stem}.png")), png)?;
    }
    Ok(())
}

pub fn encode_plots(
    plot: &BiasPlotData,
    orientation: GraphOrientation,
) -> Result<PlotImages, String> {
    if plot.cols == 0 {
        return Err("plot has zero columns".to_string());
    }
    let dims = (600_u32, 600_u32);
    let mut image = vec![0u8; dims.0 as usize * dims.1 as usize * 4];
    let mut encode = |matrix: &[f64], rows, y_axis: &[f64], clim_pct| {
        draw_heat_plot(
            &mut image,
            matrix,
            rows,
            plot.cols,
            &plot.times_ms,
            y_axis,
            &plot.convolution,
            plot.edge_discard,
            plot.bias_ms,
            clim_pct,
            dims,
            orientation,
        )?;
        Ok::<_, String>(crate::png::encode(dims.0, dims.1, &image))
    };
    let post_y = if plot.post_target == KernelTarget::Accumulator {
        &plot.freqs_khz
    } else {
        &plot.beat_indices
    };
    Ok(PlotImages([
        encode(&plot.freq_domain, plot.freq_rows, &plot.freqs_khz, None)?,
        encode(
            &plot.beat_digest,
            plot.digest_rows,
            &plot.beat_indices,
            Some((10.0, 90.0)),
        )?,
        encode(&plot.post_kernel, plot.post_rows, post_y, Some((3.0, 97.0)))?,
    ]))
}

/// Overwrites all of `image`.
#[allow(clippy::too_many_arguments)]
fn draw_heat_plot(
    image: &mut [u8],
    matrix: &[f64],
    rows: usize,
    cols: usize,
    times_ms: &[f64],
    y_axis: &[f64],
    convolution: &[f64],
    edge_discard: usize,
    bias_ms: f64,
    clim_pct: Option<(f64, f64)>,
    dims: (u32, u32),
    orientation: GraphOrientation,
) -> Result<(), String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "plot matrix has invalid shape rows={rows} cols={cols}"
        ));
    }
    if matrix.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "plot matrix shape mismatch: len={} rows={} cols={}",
            matrix.len(),
            rows,
            cols
        ));
    }
    if times_ms.len() != cols || y_axis.len() != rows || convolution.len() != cols {
        return Err(format!(
            "plot axis mismatch: times={} y={} conv={} rows={} cols={}",
            times_ms.len(),
            y_axis.len(),
            convolution.len(),
            rows,
            cols
        ));
    }
    let (width, height) = dims;
    let (z_lo, z_hi) = value_range(matrix, clim_pct);
    let (y_lo, y_hi) = axis_minmax(y_axis);
    // Each line of pixels shows a row of the matrix, or a column if horizontal.
    // Neighboring lines and pixels often repeat a cell, so color it only once.
    let vertical = orientation == GraphOrientation::Vertical;
    let (lines, cells) = if vertical { (rows, cols) } else { (cols, rows) };
    let stride = width as usize * 4;
    let mut previous = None;
    for py in 0..height as usize {
        let line = ((height as usize - 1 - py) * lines / height as usize).min(lines - 1);
        let (done, rest) = image.split_at_mut(py * stride);
        let pixels = &mut rest[..stride];
        if previous == Some(line) {
            pixels.copy_from_slice(&done[done.len() - stride..]);
            continue;
        }
        previous = Some(line);
        let (mut colored, mut rgba) = (usize::MAX, [0; 4]);
        for (px, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let cell = (px * cells / width as usize).min(cells - 1);
            if cell != colored {
                let index = if vertical {
                    line * cols + cell
                } else {
                    cell * cols + line
                };
                let [r, g, b] = viridis(norm01(matrix[index], z_lo, z_hi));
                (colored, rgba) = (cell, [r, g, b, 255]);
            }
            *pixel = rgba;
        }
    }
    if orientation == GraphOrientation::Vertical {
        let red_x = time_to_px(bias_ms, times_ms, width);
        draw_vline(image, width, height, red_x, [220, 20, 20, 255]);
    } else {
        let red_y = y_to_px(
            bias_ms,
            times_ms[0],
            *times_ms.last().unwrap_or(&times_ms[0]),
            height,
        );
        draw_hline(image, width, height, red_y, [220, 20, 20, 255]);
    }
    draw_conv_line(
        image,
        width,
        height,
        times_ms,
        y_lo,
        y_hi,
        convolution,
        edge_discard,
        orientation,
    );
    Ok(())
}

fn value_range(values: &[f64], pct: Option<(f64, f64)>) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 1.0);
    }
    if let Some((lo, hi)) = pct {
        let mut scratch = values.to_vec();
        let v_lo = percentile(&mut scratch, lo);
        let v_hi = percentile(&mut scratch, hi);
        if v_hi > v_lo {
            return (v_lo, v_hi);
        }
    }
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi > lo {
        (lo, hi)
    } else {
        (lo - 1.0, hi + 1.0)
    }
}

fn axis_minmax(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 1.0);
    }
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi > lo {
        (lo, hi)
    } else {
        (lo - 1.0, hi + 1.0)
    }
}

fn draw_conv_line(
    image: &mut [u8],
    width: u32,
    height: u32,
    times_ms: &[f64],
    y_min: f64,
    y_max: f64,
    conv: &[f64],
    edge_discard: usize,
    orientation: GraphOrientation,
) {
    if conv.len() < 3 {
        return;
    }
    let edge = edge_discard.min(conv.len() / 2);
    let core = &conv[edge..conv.len() - edge];
    let c_lo = core.iter().copied().fold(f64::INFINITY, f64::min);
    let c_hi = core.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_from = y_min * 0.9 + y_max * 0.1;
    let y_to = y_min * 0.1 + y_max * 0.9;
    let mut prev: Option<(i32, i32)> = None;
    for i in 0..conv.len() {
        let y_val = lerp(y_from, y_to, norm01(conv[i], c_lo, c_hi));
        let (x, y) = if orientation == GraphOrientation::Vertical {
            (
                time_to_px(times_ms[i], times_ms, width) as i32,
                y_to_px(y_val, y_min, y_max, height) as i32,
            )
        } else {
            (
                x_to_px(y_val, y_min, y_max, width) as i32,
                y_to_px(
                    times_ms[i],
                    times_ms[0],
                    *times_ms.last().unwrap_or(&times_ms[0]),
                    height,
                ) as i32,
            )
        };
        if let Some((px, py)) = prev {
            draw_line(image, width, height, px, py, x, y, [255, 255, 255, 255]);
        }
        prev = Some((x, y));
    }
}

fn draw_line(
    image: &mut [u8],
    width: u32,
    height: u32,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    rgba: [u8; 4],
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        put_px(image, width, height, x0, y0, rgba);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = err * 2;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn put_px(image: &mut [u8], width: u32, height: u32, x: i32, y: i32, rgba: [u8; 4]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let idx = (((y as u32) * width + (x as u32)) * 4) as usize;
    image[idx] = rgba[0];
    image[idx + 1] = rgba[1];
    image[idx + 2] = rgba[2];
    image[idx + 3] = rgba[3];
}

fn draw_hline(image: &mut [u8], width: u32, height: u32, y: u32, rgba: [u8; 4]) {
    if y >= height {
        return;
    }
    for x in 0..width {
        let idx = ((y * width + x) * 4) as usize;
        image[idx] = rgba[0];
        image[idx + 1] = rgba[1];
        image[idx + 2] = rgba[2];
        image[idx + 3] = rgba[3];
    }
}

fn time_to_px(time_ms: f64, times_ms: &[f64], width: u32) -> u32 {
    if times_ms.is_empty() || width <= 1 {
        return 0;
    }
    let lo = times_ms[0];
    let hi = *times_ms.last().unwrap_or(&lo);
    let t = norm01(time_ms, lo, hi);
    (t * f64::from(width - 1)).round() as u32
}

fn y_to_px(y_val: f64, y_min: f64, y_max: f64, height: u32) -> u32 {
    if height <= 1 {
        return 0;
    }
    let t = norm01(y_val, y_min, y_max);
    ((1.0 - t) * f64::from(height - 1)).round() as u32
}

fn x_to_px(x_val: f64, x_min: f64, x_max: f64, width: u32) -> u32 {
    if width <= 1 {
        return 0;
    }
    let t = norm01(x_val, x_min, x_max);
    (t * f64::from(width - 1)).round() as u32
}

fn norm01(v: f64, lo: f64, hi: f64) -> f64 {
    let span = hi - lo;
    if !span.is_finite() || span.abs() < f64::EPSILON {
        0.5
    } else {
        ((v - lo) / span).clamp(0.0, 1.0)
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a * (1.0 - t) + b * t
}

/// Reorders `values` instead of sorting all of them.
fn percentile(values: &mut [f64], p: f64) -> f64 {
    let rank = (p / 100.0) * (values.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let (_, &mut at_lo, above) = values.select_nth_unstable_by(lo, f64::total_cmp);
    if lo == hi {
        at_lo
    } else {
        let at_hi = above
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(at_lo);
        lerp(at_lo, at_hi, rank - lo as f64)
    }
}

fn viridis(t: f64) -> [u8; 3] {
    const STOPS: [[u8; 3]; 5] = [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ];
    let x = t.clamp(0.0, 1.0) * 4.0;
    let i = x.floor() as usize;
    if i >= 4 {
        return STOPS[4];
    }
    let frac = x - i as f64;
    let a = STOPS[i];
    let b = STOPS[i + 1];
    [
        lerp(a[0] as f64, b[0] as f64, frac).round() as u8,
        lerp(a[1] as f64, b[1] as f64, frac).round() as u8,
        lerp(a[2] as f64, b[2] as f64, frac).round() as u8,
    ]
}

fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    write_png(path, &crate::png::encode(width, height, rgba))
}

fn write_png(path: &Path, png: &[u8]) -> Result<(), String> {
    let mut file =
        File::create(path).map_err(|e| format!("create {} failed: {e}", path.display()))?;
    file.write_all(png)
        .map_err(|e| format!("png write {} failed: {e}", path.display()))
}
