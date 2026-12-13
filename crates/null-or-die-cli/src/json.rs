//! JSON for ordered reports and the reference fixtures. Unescaped strings
//! borrow the input, including field names.
use std::borrow::Cow;
use std::fmt::Write;

pub(crate) trait Encode {
    fn encode(&self, dst: &mut String, depth: usize);
}
pub(crate) fn pretty(value: &impl Encode) -> String {
    let mut out = String::with_capacity(2048);
    value.encode(&mut out, 0);
    out
}
pub(crate) fn newline(dst: &mut String, depth: usize) {
    dst.push('\n');
    for _ in 0..depth {
        dst.push_str("  ");
    }
}

// Emit fields in declaration order, without allocating an intermediate object.
macro_rules! json_fields {
    ($ty:ty, $first:ident $(, $field:ident)* $(,)?) => {
        impl crate::json::Encode for $ty {
            fn encode(&self, dst: &mut String, depth: usize) {
                dst.push('{');
                crate::json::newline(dst, depth + 1);
                dst.push_str(concat!("\"", stringify!($first), "\": "));
                self.$first.encode(dst, depth + 1);
                $(
                    dst.push(',');
                    crate::json::newline(dst, depth + 1);
                    dst.push_str(concat!("\"", stringify!($field), "\": "));
                    self.$field.encode(dst, depth + 1);
                )*
                crate::json::newline(dst, depth);
                dst.push('}');
            }
        }
    };
}
pub(crate) use json_fields;

macro_rules! number {
    ($($t:ty),*) => {$(
        impl Encode for $t {
            fn encode(&self, out: &mut String, _: usize) {
                write!(out, "{self}").unwrap();
            }
        }
    )*}
}
number!(bool, usize, isize, u32);
impl Encode for f64 {
    fn encode(&self, out: &mut String, _: usize) {
        if !self.is_finite() {
            out.push_str("null");
            return;
        }
        if self.abs() >= 1e16 {
            let start = out.len();
            write!(out, "{self:e}").unwrap();
            if let Some(i) = out[start..].find('e') {
                out.insert(start + i + 1, '+');
            }
        } else if self.abs() >= 1e-5 && self.abs() < 1e-4 {
            write!(out, "{self}").unwrap();
        } else {
            write!(out, "{self:?}").unwrap();
        }
    }
}
impl Encode for str {
    fn encode(&self, out: &mut String, _: usize) {
        out.push('"');
        let mut start = 0;
        for (i, b) in self.bytes().enumerate() {
            if b >= 32 && b != b'\\' && b != b'"' {
                continue;
            }
            out.push_str(&self[start..i]);
            start = i + 1;
            match b {
                b'\\' => out.push_str("\\\\"),
                b'"' => out.push_str("\\\""),
                8 => out.push_str("\\b"),
                12 => out.push_str("\\f"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => write!(out, "\\u{b:04x}").unwrap(),
            }
        }
        out.push_str(&self[start..]);
        out.push('"');
    }
}
impl Encode for String {
    fn encode(&self, dst: &mut String, d: usize) {
        self.as_str().encode(dst, d)
    }
}
impl<T: Encode> Encode for Option<T> {
    fn encode(&self, dst: &mut String, d: usize) {
        if let Some(v) = self {
            v.encode(dst, d)
        } else {
            dst.push_str("null")
        }
    }
}
impl<T: Encode> Encode for Vec<T> {
    fn encode(&self, dst: &mut String, d: usize) {
        dst.push('[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                dst.push(',')
            }
            newline(dst, d + 1);
            v.encode(dst, d + 1);
        }
        if !self.is_empty() {
            newline(dst, d)
        }
        dst.push(']');
    }
}

#[derive(Debug)]
pub(crate) enum Value<'a> {
    Null,
    Bool(bool),
    Number(&'a str),
    String(Cow<'a, str>),
    Array(Vec<Value<'a>>),
    Object(Vec<(Cow<'a, str>, Value<'a>)>),
}
impl Value<'_> {
    pub fn as_f64(&self) -> Option<f64> {
        if let Self::Number(s) = self {
            s.parse().ok()
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn compact(&self, dst: &mut String) {
        match self {
            Self::Null => dst.push_str("null"),
            Self::Bool(v) => v.encode(dst, 0),
            Self::String(s) => s.encode(dst, 0),
            Self::Number(s) => {
                if *s != "-0" && (s.parse::<i64>().is_ok() || s.parse::<u64>().is_ok()) {
                    dst.push_str(s)
                } else {
                    self.as_f64().unwrap().encode(dst, 0)
                }
            }
            Self::Array(a) => {
                dst.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i != 0 {
                        dst.push(',')
                    }
                    v.compact(dst)
                }
                dst.push(']');
            }
            Self::Object(o) => {
                dst.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i != 0 {
                        dst.push(',')
                    }
                    k.encode(dst, 0);
                    dst.push(':');
                    v.compact(dst)
                }
                dst.push('}');
            }
        }
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Value<'_>, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let mut p = Parser(text);
    let result = p.value(0);
    p.space();
    match result {
        Ok(v) if p.0.is_empty() => Ok(v),
        e => {
            let before = &text[..text.len() - p.0.len()];
            let msg = e.err().unwrap_or("trailing characters");
            Err(format!(
                "{msg} at line {} column {}",
                before.lines().count().max(1),
                before.rsplit('\n').next().unwrap_or("").len() + usize::from(!p.0.is_empty())
            ))
        }
    }
}
type Parsed<T> = Result<T, &'static str>;
struct Parser<'a>(&'a str);
impl<'a> Parser<'a> {
    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }
    fn eat(&mut self, s: &str) -> bool {
        if let Some(rest) = self.0.strip_prefix(s) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn value(&mut self, depth: usize) -> Parsed<Value<'a>> {
        self.space();
        if depth >= 128 {
            return Err("recursion limit exceeded");
        }
        if self.eat("null") {
            return Ok(Value::Null);
        }
        if self.eat("true") {
            return Ok(Value::Bool(true));
        }
        if self.eat("false") {
            return Ok(Value::Bool(false));
        }
        if self.eat("[") {
            let mut a = Vec::new();
            self.space();
            if !self.eat("]") {
                loop {
                    a.push(self.value(depth + 1)?);
                    self.space();
                    if self.eat("]") {
                        break;
                    }
                    if !self.eat(",") {
                        return Err("expected ',' or ']'");
                    }
                }
            }
            return Ok(Value::Array(a));
        }
        if self.eat("{") {
            let mut obj = Vec::new();
            self.space();
            if !self.eat("}") {
                loop {
                    self.space();
                    let key = self.string()?;
                    self.space();
                    if !self.eat(":") {
                        return Err("expected ':'");
                    }
                    let v = self.value(depth + 1)?;
                    obj.push((key, v));
                    self.space();
                    if self.eat("}") {
                        break;
                    }
                    if !self.eat(",") {
                        return Err("expected ',' or '}'");
                    }
                }
            }
            return Ok(Value::Object(obj));
        }
        if self.0.starts_with('"') {
            return self.string().map(Value::String);
        }
        if self.0.is_empty() {
            return Err("EOF while parsing a value");
        }
        let start = self.0;
        self.eat("-");
        if !self.eat("0") && !self.digits() {
            return Err("expected value");
        }
        if self.eat(".") && !self.digits() {
            return Err("invalid number");
        }
        if self.eat("e") || self.eat("E") {
            if !self.eat("-") {
                self.eat("+");
            }
            if !self.digits() {
                return Err("invalid number");
            }
        }
        let raw = &start[..start.len() - self.0.len()];
        if !raw.parse::<f64>().is_ok_and(f64::is_finite) {
            return Err("number out of range");
        }
        Ok(Value::Number(raw))
    }
    fn digits(&mut self) -> bool {
        let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
        self.0 = &self.0[n..];
        n != 0
    }
    fn hex(&mut self) -> Parsed<u32> {
        let raw = self.0.get(..4).ok_or("short unicode escape")?;
        if !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid unicode escape");
        }
        self.0 = &self.0[4..];
        Ok(u32::from_str_radix(raw, 16).unwrap())
    }
    fn string(&mut self) -> Parsed<Cow<'a, str>> {
        if !self.eat("\"") {
            return Err("key must be a string");
        }
        let mut owned = String::new();
        loop {
            let i = self
                .0
                .bytes()
                .position(|b| b < 32 || b == b'"' || b == b'\\')
                .ok_or("EOF while parsing a string")?;
            let raw = &self.0[..i];
            self.0 = &self.0[i..];
            if self.eat("\"") {
                if owned.is_empty() {
                    return Ok(Cow::Borrowed(raw));
                }
                owned.push_str(raw);
                return Ok(Cow::Owned(owned));
            }
            if !self.eat("\\") {
                return Err("control character in string");
            }
            owned.push_str(raw);
            let ch = self.0.chars().next().ok_or("missing escape")?;
            self.0 = &self.0[ch.len_utf8()..];
            owned.push(match ch {
                '"' | '\\' | '/' => ch,
                'r' => '\r',
                't' => '\t',
                'n' => '\n',
                'b' => '\u{8}',
                'f' => '\u{c}',
                'u' => {
                    let mut code = self.hex()?;
                    if (0xd800..=0xdbff).contains(&code) {
                        if !self.eat("\\u") {
                            return Err("missing low surrogate");
                        }
                        let lo = self.hex()?;
                        if !(0xdc00..=0xdfff).contains(&lo) {
                            return Err("invalid low surrogate");
                        }
                        code = 0x10000 + ((code - 0xd800) << 10) + lo - 0xdc00;
                    }
                    char::from_u32(code).ok_or("invalid unicode escape")?
                }
                _ => return Err("invalid escape"),
            });
        }
    }
}

pub(crate) trait Decode: Sized {
    fn decode(v: Value<'_>) -> Parsed<Self>;
}
impl Decode for String {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        if let Value::String(s) = v {
            Ok(s.into_owned())
        } else {
            Err("expected string")
        }
    }
}
impl Decode for bool {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        if let Value::Bool(b) = v {
            Ok(b)
        } else {
            Err("expected boolean")
        }
    }
}
impl Decode for f64 {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        v.as_f64().ok_or("expected number")
    }
}
impl Decode for usize {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        if let Value::Number(s) = v {
            s.parse().map_err(|_| "invalid index")
        } else {
            Err("expected integer")
        }
    }
}
impl Decode for u32 {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        usize::decode(v)?
            .try_into()
            .map_err(|_| "integer out of range")
    }
}
impl<T: Decode> Decode for Option<T> {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        if matches!(v, Value::Null) {
            Ok(None)
        } else {
            T::decode(v).map(Some)
        }
    }
}
impl<T: Decode> Decode for Vec<T> {
    fn decode(v: Value<'_>) -> Parsed<Self> {
        if let Value::Array(a) = v {
            a.into_iter().map(T::decode).collect()
        } else {
            Err("expected array")
        }
    }
}

// Fixtures allow unknown keys and have field-specific defaults. Each
// recognized field gets a flag to reject duplicates, including nulls.
macro_rules! fixture_fields {
    ($ty:ty, $($(#[$attr:meta])? $name:ident),* $(,)?) => {
        impl crate::json::Decode for $ty {
            fn decode(v: crate::json::Value<'_>) -> Result<Self, &'static str> {
                let crate::json::Value::Object(fields) = v else {
                    return Err("expected object");
                };
                let mut result = Self::default();
                $($(#[$attr])? let mut $name = false;)*
                for (key, value) in fields {
                    match key.as_ref() {
                        $(
                            $(#[$attr])?
                            stringify!($name) => {
                                if $name {
                                    return Err(concat!("duplicate field ", stringify!($name)));
                                }
                                $name = true;
                                result.$name = crate::json::Decode::decode(value)?;
                            }
                        )*
                        _ => {}
                    }
                }
                Ok(result)
            }
        }
    };
}
pub(crate) use fixture_fields;

json_fields!(
    BiasTrace,
    setup,
    skip_counts,
    loop_stats,
    beat_head,
    beat_tail,
    convolution,
    result
);

json_fields!(
    BiasTraceSetup,
    sample_rate_hz,
    samples,
    nperseg,
    nstep,
    noverlap,
    actual_step_sec,
    fp_size,
    n_freq_taps,
    n_time_taps,
    spectrogram_offset,
    min_sep_sec
);

json_fields!(BiasTraceSkips, too_early, too_late, too_soon, short_window);

json_fields!(
    BiasTraceLoop,
    beats_scanned,
    beats_used,
    first_beat_index,
    last_beat_index,
    first_beat_time_s,
    last_beat_time_s
);

json_fields!(
    BiasTraceBeat,
    beat_index,
    beat_time_s,
    window_time_idx_raw_start,
    window_time_idx_raw_end,
    window_time_idx_start,
    window_time_idx_end,
    digest_min,
    digest_max,
    digest_mean,
    digest_std,
    digest_peak_idx,
    digest_peak_ms
);

json_fields!(
    BiasTraceConv,
    edge_discard,
    clip_min,
    clip_max,
    clip_mean,
    clip_std,
    top_peaks
);

json_fields!(BiasTracePeak, clip_index, full_index, time_ms, value);

json_fields!(
    BiasTraceResult,
    bias_ms,
    confidence,
    conv_quint,
    conv_stdev,
    i_max,
    v_median,
    v_max,
    v20,
    v80,
    total_max_influence
);

use null_or_die_core::*;
impl Encode for KernelTarget {
    fn encode(&self, out: &mut String, _: usize) {
        write!(out, "\"{self:?}\"").unwrap();
    }
}
impl Encode for BiasKernel {
    fn encode(&self, out: &mut String, _: usize) {
        write!(out, "\"{self:?}\"").unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn surrogate_pairs_controls_and_number_formats() {
        let value = parse(br#"["\uD83C\uDFB5\t\n\u0001",0.00001,0.000001,1e16,1.0,-0]"#).unwrap();
        let mut s = String::new();
        value.compact(&mut s);
        assert_eq!(
            s,
            "[\"\u{1f3b5}\\t\\n\\u0001\",0.00001,1e-6,1e+16,1.0,-0.0]"
        );
    }
    #[test]
    fn invalid_inputs_are_rejected() {
        for s in [
            r#""\uD800""#,
            r#""\uDFFF""#,
            "-",
            "1e309",
            "00",
            "1.",
            "[true,]",
            "{}junk",
            "[1 2]",
        ] {
            assert!(parse(s.as_bytes()).is_err(), "{s}");
        }
    }
}
