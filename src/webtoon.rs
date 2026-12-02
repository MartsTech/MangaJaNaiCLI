//! Webtoon mode — Rust port of `webtoon.py`.
//!
//! * detection        - [`is_webtoon_name`]
//! * pre-upscale      - splicing a long strip (spread over many pages) into
//!                      grid-aligned chunks ([`process_webtoon_archive`]) and
//!                      bottom-padding single images ([`pad_webtoon_bottom`])
//! * post-upscale     - cropping padding back off ([`crop_and_normalize_chunk`]),
//!                      re-slicing the upscaled strip into fixed-height pages
//!                      ([`WebtoonSlicer`]) and naming those pages ([`get_chunk_filename`])
//! * encoder tweaks   - [`webtoon_webp_args`]
//!
//! Smart-padding math is kept in the sibling [`crate::smart_padding`] module.
//! The pipeline integration points are collected in [`WebtoonHooks`].

pub use crate::smart_padding::{Image, OddWidthPad};

use std::error::Error;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;

/// Height (px) of each output page when re-slicing an upscaled webtoon.
pub const DEFAULT_SLICE_HEIGHT: usize = 4000;

/// Aspect ratio (W:H) used to size pre-upscale chunks when no exact target
/// dimensions were given.
pub const CHUNK_ASPECT_W: usize = 36;
pub const CHUNK_ASPECT_H: usize = 125;

pub type BoxError = Box<dyn Error + Send + Sync>;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
#[derive(Debug)]
pub enum WebtoonError {
    /// Two images with different width/channels were stacked.
    ShapeMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },
    InvalidImage(String),
    /// `WebtoonSlicer::push` was called before `set_base_stem_once`.
    SlicerNotInitialised,
    /// A width/divisor of zero (Python would raise ZeroDivisionError).
    ZeroDivisor(&'static str),
    /// Non-finite or astronomically small/large scale.
    InvalidScale(f64),
    /// A chunk plan ran out of chunk heights (header sizes disagreed with decoded sizes).
    ChunkPlanExhausted,
    /// Error coming from a [`WebtoonHooks`] implementation.
    Hook(BoxError),
}

impl fmt::Display for WebtoonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, got } => write!(
                f,
                "cannot stack images: expected (width, channels) = {:?}, got {:?}",
                expected, got
            ),
            Self::InvalidImage(m) => write!(f, "invalid image: {m}"),
            Self::SlicerNotInitialised => write!(f, "call set_base_stem_once() first"),
            Self::ZeroDivisor(what) => write!(f, "{what} must not be zero"),
            Self::InvalidScale(s) => write!(f, "unusable target scale: {s}"),
            Self::ChunkPlanExhausted => write!(f, "chunk plan exhausted while data remained"),
            Self::Hook(e) => write!(f, "hook error: {e}"),
        }
    }
}

impl Error for WebtoonError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Hook(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl<T: Copy> Image<T> {
    /// `np.vstack((self, other))`. Width and channel count must match.
    pub fn vstack(mut self, other: Image<T>) -> Result<Image<T>, WebtoonError> {
        if self.width != other.width || self.channels != other.channels {
            return Err(WebtoonError::ShapeMismatch {
                expected: (self.width, self.channels),
                got: (other.width, other.channels),
            });
        }
        self.height += other.height;
        self.data.extend_from_slice(&other.data);
        Ok(self)
    }

    /// Splits into (first `rows` rows, remaining rows or `None` if nothing is left).
    pub fn split_rows(mut self, rows: usize) -> (Image<T>, Option<Image<T>>) {
        let rows = rows.min(self.height);
        let at = rows * self.width * self.channels;
        let tail = self.data.split_off(at);
        let tail_h = self.height - rows;
        let (width, channels) = (self.width, self.channels);
        let head = Image {
            width,
            height: rows,
            channels,
            data: self.data,
        };
        let tail = if tail_h > 0 {
            Some(Image {
                width,
                height: tail_h,
                channels,
                data: tail,
            })
        } else {
            None
        };
        (head, tail)
    }

    /// `image[:-rows]` (clamped at zero rows; the result may then be empty).
    pub fn crop_bottom(mut self, rows: usize) -> Image<T> {
        let new_h = self.height.saturating_sub(rows);
        self.data.truncate(new_h * self.width * self.channels);
        self.height = new_h;
        self
    }

    /// `cv2.copyMakeBorder(img, 0, rows, 0, 0, cv2.BORDER_REPLICATE)`:
    /// appends `rows` copies of the last row. (An empty image is returned unchanged.)
    pub fn pad_bottom_replicate(mut self, rows: usize) -> Image<T> {
        if rows == 0 || self.height == 0 {
            return self;
        }
        let row_bytes = self.width * self.channels;
        let start = (self.height - 1) * row_bytes;
        let last = self.data[start..start + row_bytes].to_vec();
        self.data.reserve(rows * row_bytes);
        for _ in 0..rows {
            self.data.extend_from_slice(&last);
        }
        self.height += rows;
        self
    }

    /// Forces exactly 3 channels: gray is replicated, alpha is dropped.
    /// (Channel counts other than 1-4 are returned unchanged, as in Python.)
    pub fn force_3c(self) -> Image<T> {
        match self.channels {
            1 | 2 => {
                let mut out = Vec::with_capacity(self.width * self.height * 3);
                for pixel in self.data.chunks_exact(self.channels) {
                    out.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]);
                }
                Image {
                    width: self.width,
                    height: self.height,
                    channels: 3,
                    data: out,
                }
            }
            4 => {
                let mut out = Vec::with_capacity(self.width * self.height * 3);
                for pixel in self.data.chunks_exact(4) {
                    out.extend_from_slice(&pixel[..3]);
                }
                Image {
                    width: self.width,
                    height: self.height,
                    channels: 3,
                    data: out,
                }
            }
            _ => self,
        }
    }
}

// ---------------------------------------------------------------------------
// Detection / small helpers
// ---------------------------------------------------------------------------
fn webtoon_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\((webtoon[1-4]?|scunet[1-4])\)").unwrap())
}

/// True if the name carries a (webtoon) / (scunet) tag, e.g. `Title (webtoon2)`.
/// The combination `(webtoon-scunet)` is deliberately excluded.
pub fn is_webtoon_name(name: &str) -> bool {
    webtoon_pattern().is_match(name) && !name.to_lowercase().contains("(webtoon-scunet)")
}

/// One element of a natural-sort key. Keys always alternate Text, Number, Text, ...
/// (starting and ending with Text), exactly like `re.split(r"(\d+)", s)` in Python,
/// so comparing two keys never compares a Text with a Number.
///
/// Note: only ASCII digits are treated as digits here.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NaturalPart {
    Text(String),
    /// (digit count without leading zeros, digits without leading zeros):
    /// orders like an arbitrary-size integer.
    Number(usize, String),
}

pub fn natural_sort_key(s: &str) -> Vec<NaturalPart> {
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut digits = String::new();
    let flush_digits = |digits: &mut String, parts: &mut Vec<NaturalPart>| {
        let stripped = digits.trim_start_matches('0').to_string();
        parts.push(NaturalPart::Number(stripped.len(), stripped));
        digits.clear();
    };
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            if digits.is_empty() {
                parts.push(NaturalPart::Text(text.to_lowercase()));
                text.clear();
            }
            digits.push(ch);
        } else {
            if !digits.is_empty() {
                flush_digits(&mut digits, &mut parts);
            }
            text.push(ch);
        }
    }
    if !digits.is_empty() {
        flush_digits(&mut digits, &mut parts);
    }
    parts.push(NaturalPart::Text(text.to_lowercase()));
    parts
}

/// Forces an image to exactly 3 channels (RGB) losslessly in memory.
pub fn force_3c<T: Copy>(im: Image<T>) -> Image<T> {
    im.force_3c()
}

/// Swaps the last number in `base_name` for `index` (zero-padded to >= 3 digits).
pub fn get_chunk_filename(base_name: &str, index: usize) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    static TRAILING: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^(\D*)(\d+)$").unwrap());
    let trailing = TRAILING.get_or_init(|| Regex::new(r"\d+$").unwrap());

    // Equivalent of re.split(r"(-| )", base_name): separators are kept as their own parts.
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in base_name.chars() {
        if ch == '-' || ch == ' ' {
            parts.push(std::mem::take(&mut cur));
            parts.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    parts.push(cur);

    let index_str = index.to_string();
    for i in (0..parts.len()).rev() {
        let part = &parts[i];
        if part.is_empty() || part == "-" || part == " " {
            continue;
        }
        if let Some(caps) = re.captures(part) {
            let prefix = caps.get(1).map_or("", |m| m.as_str());
            let number_str = caps.get(2).map_or("", |m| m.as_str());
            let pad_length = number_str.chars().count().max(3);
            let padded = format!("{:0>width$}", index_str, width = pad_length);
            parts[i] = format!("{prefix}{padded}");
            return parts.concat();
        }
    }
    let fallback_base = trailing.replace(base_name, "");
    format!("{}{:0>3}", fallback_base, index_str)
}

/// Extra WebP save options for webtoon output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WebpArgs {
    /// libvips `smart_subsample` (the `-sharp_yuv` equivalent).
    pub smart_subsample: bool,
}

pub fn webtoon_webp_args(is_webtoon: bool, use_lossless_compression: bool) -> WebpArgs {
    WebpArgs {
        smart_subsample: is_webtoon && !use_lossless_compression,
    }
}

// ---------------------------------------------------------------------------
// Things that used to live in smart_padding.py
// ---------------------------------------------------------------------------
/// The four helpers `webtoon.py` imported from `smart_padding`.
/// Wire these to your Rust port of that module.
pub trait SmartPadding {
    /// Whatever your pipeline uses to describe a model chain.
    type Chain;

    fn resolve_target_scale(
        &self,
        target_scale: Option<f64>,
        target_width: usize,
        target_height: usize,
        width: usize,
        height: usize,
    ) -> Option<f64>;

    fn pre_downscale_divisor(&self, chain: &Self::Chain) -> usize;

    fn post_downscale_divisor(
        &self,
        native_scale: usize,
        width: usize,
        d_pre: usize,
        target_width: usize,
        target_scale: Option<f64>,
    ) -> usize;

    /// `get_native_scale(chain["ModelFilePath"])`.
    fn native_scale(&self, chain: &Self::Chain) -> usize;
}

// ---------------------------------------------------------------------------
// Exact-fraction helpers (Python's fractions.Fraction(...).limit_denominator)
// ---------------------------------------------------------------------------
fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Denominator of `Fraction(n, d).limit_denominator(max_den)`; same algorithm as CPython.
fn limited_denominator(n: u128, d: u128, max_den: u128) -> u128 {
    let g = gcd(n, d).max(1);
    let (n, d) = (n / g, d / g);
    if d <= max_den {
        return d;
    }
    let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
    let (mut nn, mut dd) = (n, d);
    loop {
        if dd == 0 {
            break;
        }
        let a = nn / dd;
        let q2 = match a.checked_mul(q1).and_then(|x| x.checked_add(q0)) {
            Some(q) if q <= max_den => q,
            _ => break,
        };
        let p2 = match a.checked_mul(p1).and_then(|x| x.checked_add(p0)) {
            Some(p) => p,
            None => break,
        };
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
        let r = nn - a * dd;
        nn = dd;
        dd = r;
    }
    let k = (max_den - q0) / q1;
    let bound1 = k
        .checked_mul(p1)
        .and_then(|x| x.checked_add(p0))
        .zip(k.checked_mul(q1).and_then(|x| x.checked_add(q0)));
    let (pb2, qb2) = (p1, q1);
    let Some((pb1, qb1)) = bound1 else { return qb2 };

    // |pb2/qb2 - n/d| <= |pb1/qb1 - n/d|  <=>  |pb2*d - n*qb2| * qb1 <= |pb1*d - n*qb1| * qb2
    let diff =
        |p: u128, q: u128| -> Option<u128> { p.checked_mul(d)?.abs_diff(n.checked_mul(q)?).into() };
    let exact = (|| {
        let lhs = diff(pb2, qb2)?.checked_mul(qb1)?;
        let rhs = diff(pb1, qb1)?.checked_mul(qb2)?;
        Some(lhs <= rhs)
    })();
    let bound2_closer = exact.unwrap_or_else(|| {
        let f = |p: u128, q: u128| ((p as f64) / (q as f64) - (n as f64) / (d as f64)).abs();
        f(pb2, qb2) <= f(pb1, qb1)
    });
    if bound2_closer { qb2 } else { qb1 }
}

/// Exact `Fraction(x)` of a finite float as (numerator, denominator) of |x|.
fn f64_to_ratio(x: f64) -> Result<(u128, u128), WebtoonError> {
    if !x.is_finite() {
        return Err(WebtoonError::InvalidScale(x));
    }
    let bits = x.abs().to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if exp == 0 {
        (mant, -1074)
    } else {
        (mant | (1u64 << 52), exp - 1075)
    };
    if m == 0 {
        return Ok((0, 1));
    }
    let tz = m.trailing_zeros();
    m >>= tz;
    e += tz as i32;
    if e >= 0 {
        if e > 70 {
            return Err(WebtoonError::InvalidScale(x));
        }
        Ok(((m as u128) << e, 1))
    } else {
        let shift = (-e) as u32;
        if shift > 120 {
            return Err(WebtoonError::InvalidScale(x));
        }
        Ok((m as u128, 1u128 << shift))
    }
}

// ---------------------------------------------------------------------------
// Grid math (pre-upscale)
// ---------------------------------------------------------------------------
/// Smallest height step `g` such that any multiple of it survives both the
/// pre-upscale downscale and the post-upscale downscale with whole pixels.
pub fn get_grid_step<S: SmartPadding + ?Sized>(
    sp: &S,
    width: usize,
    native_scale: usize,
    d_pre: usize,
    target_width: usize,
    target_scale: Option<f64>,
) -> Result<usize, WebtoonError> {
    let d_post = sp.post_downscale_divisor(native_scale, width, d_pre, target_width, target_scale);
    if d_pre == 0 {
        return Err(WebtoonError::ZeroDivisor("pre-downscale divisor"));
    }
    if d_post == 0 {
        return Err(WebtoonError::ZeroDivisor("post-downscale divisor"));
    }

    let step: usize = if target_width != 0 {
        if width == 0 {
            return Err(WebtoonError::ZeroDivisor("width"));
        }
        limited_denominator(target_width as u128, width as u128, 1_000_000) as usize
    } else if let Some(scale) = target_scale {
        let (n, d) = f64_to_ratio(scale)?;
        limited_denominator(n, d, 100) as usize
    } else {
        1
    };

    // A solution always exists at step * d_pre * d_post, so this terminates.
    let mut g = step;
    while (g * native_scale) % d_post != 0 || g % d_pre != 0 {
        g += step;
    }
    Ok(g)
}

/// Target height of one spliced chunk, snapped up to a multiple of the grid step.
pub fn get_ideal_chunk_height(
    width: usize,
    g: usize,
    target_width: usize,
    target_height: usize,
) -> usize {
    let raw_ideal_h = if target_width > 0 && target_height > 0 {
        // Exact-dimension mode: chunk matches the output page's aspect ratio
        (target_height * width) as f64 / target_width as f64
    } else {
        (width * CHUNK_ASPECT_H) as f64 / CHUNK_ASPECT_W as f64
    };
    let ideal_h = (raw_ideal_h / g as f64).ceil() as usize * g;
    if ideal_h == 0 { g } else { ideal_h }
}

/// Single-image webtoon: pad the bottom edge (replicating the last row) so the
/// height lands on the grid. Returns `(image, unpadded_h)`; `unpadded_h` is 0
/// when nothing was added.
#[allow(clippy::too_many_arguments)]
pub fn pad_webtoon_bottom<S: SmartPadding + ?Sized, T: Copy>(
    sp: &S,
    image: Image<T>,
    original_width: usize,
    original_height: usize,
    target_width: usize,
    target_scale: Option<f64>,
    native_scale: usize,
    d_pre: usize,
) -> Result<(Image<T>, usize), WebtoonError> {
    let g = get_grid_step(
        sp,
        original_width,
        native_scale,
        d_pre,
        target_width,
        target_scale,
    )?;
    let remainder = original_height % g;
    if remainder == 0 {
        return Ok((image, 0));
    }
    let missing_h = g - remainder;
    Ok((image.pad_bottom_replicate(missing_h), original_height))
}

/// How many output rows of bottom padding to crop off after upscaling.
/// 0 when the chunk had no padding or no target width is set.
pub fn compute_crop_bottom_out(
    padded_width: usize,
    padded_height: usize,
    unpadded_h: usize,
    target_width: usize,
) -> usize {
    if unpadded_h > 0 && target_width > 0 {
        let ratio = target_width as f64 / padded_width as f64;
        let padded_out_h = padded_height as f64 * ratio;
        let exact_out_h = (unpadded_h as f64 * ratio).ceil();
        // Python's round() is round-half-to-even.
        let diff = (padded_out_h - exact_out_h).round_ties_even();
        if diff > 0.0 { diff as usize } else { 0 }
    } else {
        0
    }
}

/// Exact output size, aspect-ratio locked. The target height is ignored on
/// purpose so the strip is never squished; the proportional height is rounded up.
pub fn get_webtoon_target_size(
    original_width: usize,
    original_height: usize,
    target_width: usize,
) -> (usize, usize) {
    let expected_h = original_height as f64 * (target_width as f64 / original_width as f64);
    (target_width, expected_h.ceil() as usize)
}

// ---------------------------------------------------------------------------
// Post-upscale slicing
// ---------------------------------------------------------------------------
/// Removes the bottom padding added before upscaling and forces 3 channels.
pub fn crop_and_normalize_chunk<T: Copy>(image: Image<T>, crop_bottom_out: usize) -> Image<T> {
    let image = if crop_bottom_out > 0 {
        image.crop_bottom(crop_bottom_out)
    } else {
        image
    };
    image.force_3c()
}

/// Re-slices a stream of upscaled strip pieces into fixed-height pages.
///
/// [`push`](Self::push) takes the next piece and returns the full pages that
/// are now complete as `(page_image, new_stem)`. Left-over rows are carried
/// over and joined to the next piece. [`flush`](Self::flush) returns the final
/// partial page.
pub struct WebtoonSlicer<T> {
    slice_height: usize,
    base_stem: Option<String>,
    rolling_buffer: Option<Image<T>>,
    output_index: usize,
}

impl<T: Copy> Default for WebtoonSlicer<T> {
    fn default() -> Self {
        Self::new(DEFAULT_SLICE_HEIGHT)
    }
}

impl<T: Copy> WebtoonSlicer<T> {
    /// A `slice_height` of 0 is treated as 1 (Python would loop forever).
    pub fn new(slice_height: usize) -> Self {
        Self {
            slice_height: slice_height.max(1),
            base_stem: None,
            rolling_buffer: None,
            output_index: 1,
        }
    }

    pub fn set_base_stem_once(&mut self, stem: &str) {
        if self.base_stem.is_none() {
            self.base_stem = Some(stem.to_string());
        }
    }

    pub fn push(&mut self, image: Image<T>) -> Result<Vec<(Image<T>, String)>, WebtoonError> {
        let base_stem = self
            .base_stem
            .as_deref()
            .ok_or(WebtoonError::SlicerNotInitialised)?;

        // Attach any leftover pixels from the previous piece
        let mut image = match self.rolling_buffer.take() {
            Some(buf) => buf.vstack(image)?,
            None => image,
        };

        // Slice perfect fixed-height pages
        let mut pages = Vec::new();
        while image.height >= self.slice_height {
            let (chunk, rest) = image.split_rows(self.slice_height);
            pages.push((chunk, get_chunk_filename(base_stem, self.output_index)));
            self.output_index += 1;
            match rest {
                Some(r) => image = r,
                None => return Ok(pages), // buffer stays None
            }
        }
        self.rolling_buffer = if image.height > 0 { Some(image) } else { None };
        Ok(pages)
    }

    /// The remaining pixels as the final page, or `None` if there are none.
    pub fn flush(&mut self) -> Option<(Image<T>, String)> {
        let base_stem = self.base_stem.as_deref()?;
        let buf = self.rolling_buffer.take()?;
        let name = get_chunk_filename(base_stem, self.output_index);
        self.output_index += 1;
        Some((buf, name))
    }
}

// ---------------------------------------------------------------------------
// Pre-upscale archive splicing
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
pub struct QueueOptions {
    pub is_webtoon_chunk: bool,
    pub force_odd_w_pad: OddWidthPad,
    pub unpadded_h: usize,
}

/// Things the main pipeline provides to the webtoon splicer.
pub trait WebtoonHooks: SmartPadding {
    /// Sample type of the images your pipeline uses (`u8`, `u16`, ...).
    type Pixel: Copy + Default + Eq + std::hash::Hash;

    /// (raw bytes, filename) -> image
    fn read_image(&mut self, bytes: &[u8], filename: &str) -> Result<Image<Self::Pixel>, BoxError>;

    /// Width/height from the image header or a full decode.
    fn read_dimensions(&mut self, bytes: &[u8]) -> Result<(usize, usize), BoxError>;

    /// Same job as `run_upscale.get_chain_for_image`; `None` means "no usable
    /// chain" (the splicer then falls back to page-by-page processing).
    fn get_chain_for_image(
        &mut self,
        image: &Image<Self::Pixel>,
        target_scale: Option<f64>,
        target_width: usize,
        target_height: usize,
        chains: &[Self::Chain],
        grayscale_detection_threshold: i32,
    ) -> Option<Self::Chain>;

    /// `process_and_queue_image(...)`
    fn queue_image(
        &mut self,
        image: Image<Self::Pixel>,
        filename: &str,
        opts: QueueOptions,
    ) -> Result<(), BoxError>;

    /// Pass a non-image file straight through.
    fn queue_passthrough(
        &mut self,
        bytes: Vec<u8>,
        decoded_name: &str,
        is_dir: bool,
    ) -> Result<(), BoxError>;

    /// Count one source archive entry without writing another output entry.
    fn queue_progress(&mut self) -> Result<(), BoxError>;

    /// Flush the current post-upscale strip before the next width group.
    fn queue_group_end(&mut self) -> Result<(), BoxError>;

    /// Archive filename -> properly decoded filename.
    fn decode_name(&self, name: &str) -> String;
}

/// Random access to archive members by name (the Python code used `zipfile.ZipFile.open`).
pub trait ArchiveReader {
    fn read(&mut self, name: &str) -> io::Result<Vec<u8>>;
}

struct PageMeta {
    filename: String,
    h: usize,
}

struct WidthGroup {
    width: usize,
    images: Vec<PageMeta>,
}

/// Pass 1: walk the pages in order and group consecutive pages of equal width.
/// Returns `(groups, total_input_h)`, or `None` if a page could not be read.
fn group_by_width<A, H>(
    archive: &mut A,
    hooks: &mut H,
    image_namelist: &[String],
) -> Option<(Vec<WidthGroup>, usize)>
where
    A: ArchiveReader + ?Sized,
    H: WebtoonHooks + ?Sized,
{
    let mut groups: Vec<WidthGroup> = Vec::new();
    let mut current: Vec<PageMeta> = Vec::new();
    let mut current_w: Option<usize> = None;
    let mut total_input_h = 0usize;

    for filename in image_namelist {
        let dims = archive
            .read(filename)
            .map_err(|e| Box::new(e) as BoxError)
            .and_then(|bytes| hooks.read_dimensions(&bytes));
        let (w, h) = match dims {
            Ok(v) => v,
            Err(e) => {
                crate::progress::log(&format!(
                    "[Webtoon] REJECTED: Could not read '{filename}': {e}"
                ));
                return None;
            }
        };
        let cw = *current_w.get_or_insert(w);
        if w == cw {
            current.push(PageMeta {
                filename: filename.clone(),
                h,
            });
        } else {
            groups.push(WidthGroup {
                width: cw,
                images: std::mem::take(&mut current),
            });
            current_w = Some(w);
            current.push(PageMeta {
                filename: filename.clone(),
                h,
            });
        }
        total_input_h += h;
    }
    if !current.is_empty() {
        groups.push(WidthGroup {
            width: current_w.unwrap_or(0),
            images: current,
        });
    }
    Some((groups, total_input_h))
}

/// Keyword arguments of `process_webtoon_archive`.
pub struct ArchiveParams<'a, C> {
    pub target_scale: Option<f64>,
    /// 0 = unset
    pub target_width: usize,
    /// 0 = unset
    pub target_height: usize,
    pub chains: &'a [C],
    pub grayscale_detection_threshold: i32,
    /// Lower-case extensions including the dot, e.g. `[".png", ".jpg", ".webp"]`.
    pub image_extensions: &'a [&'a str],
}

/// Splice a webtoon archive into grid-aligned chunks and queue each one.
/// Non-image files are passed through untouched.
///
/// Returns `Ok(true)` if the archive was handled (the caller should then just
/// send its end-of-queue sentinel), or `Ok(false)` if the caller should fall
/// back to normal page-by-page processing.
pub fn process_webtoon_archive<A, H>(
    archive: &mut A,
    namelist: &[String],
    archive_stem: &str,
    params: &ArchiveParams<'_, H::Chain>,
    hooks: &mut H,
) -> Result<bool, WebtoonError>
where
    A: ArchiveReader + ?Sized,
    H: WebtoonHooks + ?Sized,
{
    let has_image_ext = |f: &str| {
        let lower = f.to_lowercase();
        params
            .image_extensions
            .iter()
            .any(|ext| lower.ends_with(ext))
    };

    let mut image_namelist: Vec<String> = namelist
        .iter()
        .filter(|f| has_image_ext(f))
        .cloned()
        .collect();
    image_namelist.sort_by_cached_key(|s| natural_sort_key(s));
    if image_namelist.is_empty() {
        return Ok(false);
    }

    crate::progress::log(&format!(
        "[Webtoon] Detected Webtoon mode for: {archive_stem}"
    ));

    // --- Pass 1: Discover & Group Variable Width Blocks ---
    let Some((groups, total_input_h)) = group_by_width(archive, hooks, &image_namelist) else {
        return Ok(false);
    };
    if total_input_h == 0 {
        return Ok(false);
    }
    crate::progress::log(&format!(
        "[Webtoon] Archive grouped into {} uniform-width block(s).",
        groups.len()
    ));

    let fallback = || -> Result<bool, WebtoonError> {
        crate::progress::log(
            "[Webtoon] Calculation/validation failed. Falling back to standard archive processing.",
        );
        Ok(false)
    };

    let test_img = match archive
        .read(&image_namelist[0])
        .ok()
        .and_then(|b| hooks.read_image(&b, &image_namelist[0]).ok())
    {
        Some(img) => img,
        None => return fallback(),
    };
    let chain = match hooks.get_chain_for_image(
        &test_img,
        params.target_scale,
        params.target_width,
        params.target_height,
        params.chains,
        params.grayscale_detection_threshold,
    ) {
        Some(c) => c,
        None => return fallback(),
    };

    let current_target_scale = hooks.resolve_target_scale(
        params.target_scale,
        params.target_width,
        params.target_height,
        test_img.width,
        test_img.height,
    );
    drop(test_img);
    let d_pre = hooks.pre_downscale_divisor(&chain);
    let native_scale = hooks.native_scale(&chain);

    let first_image_stem = Path::new(&image_namelist[0])
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut global_chunk_idx = 0usize;

    // --- Pass 2: The Conqueror (Process Each Group Independently) ---
    let n_groups = groups.len();
    for (g_idx, group) in groups.iter().enumerate() {
        let group_w = group.width;
        let group_total_h: usize = group.images.iter().map(|m| m.h).sum();

        crate::progress::log(&format!(
            "\n[Webtoon] Processing Group {}/{} (Width: {}px, Total Height: {}px)",
            g_idx + 1,
            n_groups,
            group_w,
            group_total_h
        ));

        let g = get_grid_step(
            &*hooks,
            group_w,
            native_scale,
            d_pre,
            params.target_width,
            current_target_scale,
        )?;
        let ideal_h = get_ideal_chunk_height(group_w, g, params.target_width, params.target_height);

        let num_splits = group_total_h.div_ceil(ideal_h).max(1);

        let mut chunk_heights: Vec<usize> = vec![ideal_h; num_splits - 1];
        let remainder_h = group_total_h.saturating_sub(chunk_heights.iter().sum::<usize>());
        if remainder_h > 0 {
            let snapped = remainder_h.div_ceil(g) * g;
            chunk_heights.push(if snapped == 0 { g } else { snapped });
        }

        let mut buffer_img: Option<Image<H::Pixel>> = None;
        let mut chunk_idx = 0usize;

        for meta in &group.images {
            let bytes = archive
                .read(&meta.filename)
                .map_err(|e| WebtoonError::Hook(Box::new(e)))?;
            let img = hooks
                .read_image(&bytes, &meta.filename)
                .map_err(WebtoonError::Hook)?
                .force_3c();
            drop(bytes);

            buffer_img = Some(match buffer_img.take() {
                None => img,
                Some(buf) => buf.vstack(img)?,
            });

            while chunk_idx < chunk_heights.len() {
                let Some(buf) = buffer_img.take() else { break };
                let target_h = chunk_heights[chunk_idx];
                if buf.height < target_h {
                    buffer_img = Some(buf);
                    break;
                }
                let (chunk, rest) = buf.split_rows(target_h);
                buffer_img = rest;

                global_chunk_idx += 1;
                let chunk_filename = format!(
                    "{}.png",
                    get_chunk_filename(&first_image_stem, global_chunk_idx)
                );
                crate::progress::log(&format!(
                    "[Webtoon] Spliced Chunk {}/{} -> {}",
                    chunk_idx + 1,
                    num_splits,
                    chunk_filename
                ));
                hooks
                    .queue_image(
                        chunk,
                        &chunk_filename,
                        QueueOptions {
                            is_webtoon_chunk: true,
                            force_odd_w_pad: OddWidthPad::Right,
                            unpadded_h: 0,
                        },
                    )
                    .map_err(WebtoonError::Hook)?;
                chunk_idx += 1;
            }
        }

        // End of group: Apply padding ONLY to the final remainder of this group
        if let Some(buf) = buffer_img.take() {
            if buf.height > 0 {
                let actual_h = buf.height;
                let target_h = *chunk_heights
                    .get(chunk_idx)
                    .ok_or(WebtoonError::ChunkPlanExhausted)?;
                let missing_h = target_h.saturating_sub(actual_h);

                let chunk = if missing_h > 0 {
                    buf.pad_bottom_replicate(missing_h)
                } else {
                    buf
                };

                global_chunk_idx += 1;
                let chunk_filename = format!(
                    "{}.png",
                    get_chunk_filename(&first_image_stem, global_chunk_idx)
                );
                crate::progress::log(&format!(
                    "[Webtoon] Spliced Boundary Chunk {}/{} (Padded +{}px) -> {}",
                    chunk_idx + 1,
                    num_splits,
                    missing_h,
                    chunk_filename
                ));
                hooks
                    .queue_image(
                        chunk,
                        &chunk_filename,
                        QueueOptions {
                            is_webtoon_chunk: true,
                            force_odd_w_pad: OddWidthPad::Right,
                            unpadded_h: actual_h,
                        },
                    )
                    .map_err(WebtoonError::Hook)?;
            }
        }

        for _ in &group.images {
            hooks.queue_progress().map_err(WebtoonError::Hook)?;
        }
        hooks.queue_group_end().map_err(WebtoonError::Hook)?;
    }

    for filename in namelist.iter().filter(|f| !has_image_ext(f)) {
        let decoded = hooks.decode_name(filename);
        let is_dir = filename.ends_with('/');
        let bytes = if is_dir {
            Vec::new()
        } else {
            archive
                .read(filename)
                .map_err(|e| WebtoonError::Hook(Box::new(e)))?
        };
        hooks
            .queue_passthrough(bytes, &decoded, is_dir)
            .map_err(WebtoonError::Hook)?;
    }

    Ok(true)
}

// ---------------------------------------------------------------------------
// Tests: expected values were produced by running the original webtoon.py
// (with smart_padding stubbed to native_scale=2, d_pre=2, d_post=4).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    struct Stub;
    impl SmartPadding for Stub {
        type Chain = ();
        fn resolve_target_scale(
            &self,
            ts: Option<f64>,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> Option<f64> {
            ts
        }
        fn pre_downscale_divisor(&self, _: &()) -> usize {
            2
        }
        fn post_downscale_divisor(
            &self,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
            _: Option<f64>,
        ) -> usize {
            4
        }
        fn native_scale(&self, _: &()) -> usize {
            2
        }
    }

    #[test]
    fn names() {
        assert!(is_webtoon_name("Title (webtoon2)"));
        assert!(is_webtoon_name("Title (WEBTOON)"));
        assert!(is_webtoon_name("x (scunet3)"));
        assert!(!is_webtoon_name("x (webtoon-scunet)"));
        assert!(!is_webtoon_name("(webtoon5)"));
        assert!(!is_webtoon_name("plain"));
        assert!(!is_webtoon_name("(webtoon-scunet) (webtoon)"));
    }

    #[test]
    fn natural_sort() {
        let mut l = vec![
            "10.png", "2.png", "a01.png", "A1.png", "1.png", "001.png", "b.png", "x2y10", "x2y9",
        ];
        l.sort_by_cached_key(|s| natural_sort_key(s));
        assert_eq!(
            l,
            [
                "1.png", "001.png", "2.png", "10.png", "a01.png", "A1.png", "b.png", "x2y9",
                "x2y10"
            ]
        );
    }

    #[test]
    fn chunk_names() {
        let cases = [
            ("page-001", 5, "page-005"),
            ("Title 12", 7, "Title 007"),
            ("abc", 3, "abc003"),
            ("a-b-c9", 1234, "a-b-c1234"),
            ("x--7", 2, "x--002"),
            ("img_0042", 43, "img_0043"),
            ("12abc", 4, "12abc004"),
            ("p-5-", 9, "p-009-"),
            ("", 1, "001"),
            ("a 9 b", 2, "a 002 b"),
            ("001", 1000, "1000"),
        ];
        for (b, i, want) in cases {
            assert_eq!(get_chunk_filename(b, i), want, "base={b:?}");
        }
    }

    #[test]
    fn grid_steps() {
        let s = Stub;
        let cases: [(usize, usize, usize, usize, Option<f64>, usize); 9] = [
            (800, 2, 2, 1600, None, 2),
            (800, 2, 2, 0, Some(2.0), 2),
            (1000, 2, 2, 800, None, 10),
            (900, 4, 2, 0, Some(1.5), 2),
            (720, 2, 1, 0, Some(0.75), 4),
            (790, 2, 2, 1000, None, 158),
            (800, 2, 2, 0, None, 2),
            (800, 2, 2, 0, Some(0.1), 10),
            (800, 2, 2, 0, Some(2.3333333333333335), 6),
        ];
        for (w, ns, dpre, tw, ts, want) in cases {
            assert_eq!(
                get_grid_step(&s, w, ns, dpre, tw, ts).unwrap(),
                want,
                "{w} {ns} {dpre} {tw} {ts:?}"
            );
        }
    }

    #[test]
    fn ideal_heights() {
        assert_eq!(get_ideal_chunk_height(800, 4, 1600, 6000), 3000);
        assert_eq!(get_ideal_chunk_height(800, 4, 0, 0), 2780);
        assert_eq!(get_ideal_chunk_height(1000, 7, 800, 4000), 5005);
        assert_eq!(get_ideal_chunk_height(720, 3, 0, 5), 2502);
    }

    #[test]
    fn crop_and_target() {
        assert_eq!(compute_crop_bottom_out(800, 10000, 9990, 1600), 20);
        assert_eq!(compute_crop_bottom_out(801, 10000, 9999, 1600), 1);
        assert_eq!(compute_crop_bottom_out(800, 100, 0, 1600), 0);
        assert_eq!(compute_crop_bottom_out(800, 100, 50, 0), 0);
        assert_eq!(compute_crop_bottom_out(1000, 5000, 4001, 800), 799);
        assert_eq!(compute_crop_bottom_out(333, 1000, 998, 500), 3);
        assert_eq!(get_webtoon_target_size(1000, 12345, 800), (800, 9876));
        assert_eq!(get_webtoon_target_size(800, 5, 1600), (1600, 10));
    }

    #[test]
    fn pad_bottom() {
        let im = Image::new(2, 3, 3, (0..18).collect()).unwrap();
        let (out, u) = pad_webtoon_bottom(&Stub, im.clone(), 800, 3, 0, Some(2.0), 2, 2).unwrap();
        assert_eq!((out.height, out.width, out.channels, u), (4, 2, 3, 3));
        assert_eq!(&out.data[18..24], &out.data[12..18]); // last row replicated
        let (same, u) =
            pad_webtoon_bottom(&Stub, im.clone(), 800, 800, 0, Some(2.0), 2, 2).unwrap();
        assert_eq!((same, u), (im, 0));
    }

    #[test]
    fn slicer() {
        let mut s = WebtoonSlicer::new(4);
        s.set_base_stem_once("ch-001");
        let mut got = Vec::new();
        for h in [3usize, 6, 1, 9] {
            let img = Image::new(1, h, 3, vec![h as u8; h * 3]).unwrap();
            for (p, n) in s.push(img).unwrap() {
                got.push((p.height, n, p.data[0]));
            }
        }
        let want: Vec<(usize, String, u8)> = vec![
            (4, "ch-001".into(), 3),
            (4, "ch-002".into(), 6),
            (4, "ch-003".into(), 6),
            (4, "ch-004".into(), 9),
        ];
        assert_eq!(got, want);
        let (last, name) = s.flush().unwrap();
        assert_eq!((last.height, name.as_str()), (3, "ch-005"));
    }

    #[test]
    fn webp_args() {
        assert!(webtoon_webp_args(true, false).smart_subsample);
        assert!(!webtoon_webp_args(true, true).smart_subsample);
        assert!(!webtoon_webp_args(false, false).smart_subsample);
    }

    #[test]
    fn limit_denominator_matches_python() {
        // Fraction(1000, 800) -> 5/4 ; Fraction(0.1).limit_denominator(100) -> 1/10
        assert_eq!(limited_denominator(1000, 800, 1_000_000), 4);
        let (n, d) = f64_to_ratio(0.1).unwrap();
        assert_eq!(limited_denominator(n, d, 100), 10);
        let (n, d) = f64_to_ratio(0.75).unwrap();
        assert_eq!(limited_denominator(n, d, 100), 4);
    }
}
