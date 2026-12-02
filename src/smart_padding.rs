//! Smart Padding
//! =============
//! Pads an image (lossless edge replication) so its canvas is cleanly divisible by
//! both the pre-upscale downscale fraction (1/d_pre) and the post-upscale downscale
//! fraction (1/d_post). This keeps the final resize exact, with no rounding drift.
//!
//! Also holds the small helpers that work out d_pre / d_post / native model scale
//! from a chain definition, so the same math is not copy-pasted at every call site.
//!
//! Images are a simple interleaved (HWC) buffer generic over the sample type
//! (`u8`, `u16`, ...), so converting from the `image` crate is a one-liner, e.g.:
//!
//! ```ignore
//! let rgb: image::RgbImage = ...;
//! let (w, h) = rgb.dimensions();
//! let img = Image::new(w as usize, h as usize, 3, rgb.into_raw()).unwrap();
//! let padded = add_smart_padding(img, d_pre, d_post, native_scale, false, None)?;
//! let out = image::RgbImage::from_raw(padded.width as u32, padded.height as u32, padded.data).unwrap();
//! ```

use std::collections::HashMap;
use std::hash::Hash;
use std::io::Write;
use std::path::Path;
use std::str::FromStr;

use crate::webtoon::{SmartPadding, WebtoonError};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Interleaved, row-major image buffer (like a NumPy HxWxC array).
/// `T` is typically `u8` or `u16`. Grayscale is `channels == 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image<T> {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<T>,
}

impl<T> Image<T> {
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<T>) -> Result<Self, String> {
        if width == 0 || height == 0 || channels == 0 {
            return Err("width, height and channels must all be non-zero".into());
        }
        let expected = width * height * channels;
        if data.len() != expected {
            return Err(format!(
                "data length {} does not match {}x{}x{} = {}",
                data.len(),
                width,
                height,
                channels,
                expected
            ));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[T] {
        let stride = self.width * self.channels;
        &self.data[y * stride..(y + 1) * stride]
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> &[T] {
        let start = (y * self.width + x) * self.channels;
        &self.data[start..start + self.channels]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaddingParams {
    pub d_pre: usize,
    pub d_post: usize,
    pub native_scale: usize,
    pub target_scale: f64,
}

/// The parts of a chain definition that matter here.
/// (`None` => default of 100, i.e. no pre-upscale resize.)
#[derive(Debug, Clone, Default)]
pub struct ChainDef {
    pub resize_factor_before_upscale: Option<f64>,
    /// `"ModelFilePath"` of the chain; used to detect the native scale (`4x_...`).
    pub model_file_path: Option<String>,
}

/// Which side gets the extra pixel when the total width padding is odd.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OddWidthPad {
    Left,
    Right,
}

impl FromStr for OddWidthPad {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s {
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            _ => Err(()),
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Round-half-to-even (same as Python's `round`), clamped to >= 1.
/// Non-finite input yields 1.
fn round_min1(x: f64) -> usize {
    if !x.is_finite() {
        return 1;
    }
    let r = x.round_ties_even();
    if r < 1.0 {
        1
    } else {
        r as usize // saturating cast
    }
}

/// Concrete scale factor, derived from width/height targets if no scale was given.
pub fn resolve_target_scale(
    target_scale: Option<f64>,
    target_width: usize,
    target_height: usize,
    original_width: usize,
    original_height: usize,
) -> f64 {
    if let Some(s) = target_scale {
        return s;
    }
    if target_height != 0 {
        return target_height as f64 / original_height as f64;
    }
    if target_width != 0 {
        return target_width as f64 / original_width as f64;
    }
    2.0
}

/// Native model scale, read from a filename like `4x_Something.pth`. Defaults to 1.
pub fn get_native_scale(model_file_path: Option<&str>, verbose: bool) -> usize {
    let model_filename: String = model_file_path
        .filter(|p| !p.is_empty())
        .and_then(|p| Path::new(p).file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    // Equivalent of re.match(r"^(\d+)x", name, re.IGNORECASE)
    let digits_len = model_filename
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    let detected = if digits_len > 0 && model_filename[digits_len..].starts_with(['x', 'X']) {
        model_filename[..digits_len].parse::<usize>().ok()
    } else {
        None
    };

    let native_scale = match detected {
        Some(s) => {
            if verbose {
                println!(
                    "[Smart Padding] Detected native model scale {}x from filename: '{}'",
                    s, model_filename
                );
                let _ = std::io::stdout().flush();
            }
            s
        }
        None => {
            if verbose {
                println!(
                    "[Smart Padding] Could not detect native scale from filename '{}'. Defaulting to 1x.",
                    model_filename
                );
                let _ = std::io::stdout().flush();
            }
            1
        }
    };
    native_scale
}

/// d_pre: the 'resize factor before upscale' expressed as 1/d_pre.
pub fn get_pre_downscale_divisor(chain: Option<&ChainDef>) -> usize {
    let resize_factor_before = chain
        .and_then(|c| c.resize_factor_before_upscale)
        .unwrap_or(100.0);
    if resize_factor_before > 0.0 {
        round_min1(100.0 / resize_factor_before)
    } else {
        1
    }
}

/// d_post: how much the native-upscaled image must be shrunk to hit the target.
pub fn get_post_downscale_divisor(
    native_scale: usize,
    width: usize,
    d_pre: usize,
    target_width: usize,
    target_scale: Option<f64>,
) -> usize {
    if target_width != 0 {
        return round_min1(
            (native_scale as f64 * width as f64) / (d_pre as f64 * target_width as f64),
        );
    }
    if let Some(ts) = target_scale {
        return round_min1(native_scale as f64 / (d_pre as f64 * ts));
    }
    1
}

/// Everything `add_smart_padding` needs, derived from the matched chain.
pub fn compute_padding_params(
    chain: Option<&ChainDef>,
    model_file_path: Option<&str>,
    original_width: usize,
    original_height: usize,
    target_scale: Option<f64>,
    target_width: usize,
    target_height: usize,
    verbose: bool,
) -> PaddingParams {
    let current_target_scale = resolve_target_scale(
        target_scale,
        target_width,
        target_height,
        original_width,
        original_height,
    );
    let d_pre = get_pre_downscale_divisor(chain);
    let native_scale = get_native_scale(model_file_path, verbose);
    let d_post = get_post_downscale_divisor(
        native_scale,
        original_width,
        d_pre,
        target_width,
        Some(current_target_scale),
    );
    PaddingParams {
        d_pre,
        d_post,
        native_scale,
        target_scale: current_target_scale,
    }
}

/// Ready-made [`SmartPadding`] (the trait the webtoon module needs) backed by
/// the functions in this file and [`ChainDef`]. If your pipeline has its own chain
/// type, implement the trait yourself and call these functions instead.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultSmartPadding;

impl SmartPadding for DefaultSmartPadding {
    type Chain = ChainDef;

    fn resolve_target_scale(
        &self,
        target_scale: Option<f64>,
        target_width: usize,
        target_height: usize,
        width: usize,
        height: usize,
    ) -> Option<f64> {
        Some(resolve_target_scale(
            target_scale,
            target_width,
            target_height,
            width,
            height,
        ))
    }

    fn pre_downscale_divisor(&self, chain: &ChainDef) -> usize {
        get_pre_downscale_divisor(Some(chain))
    }

    fn post_downscale_divisor(
        &self,
        native_scale: usize,
        width: usize,
        d_pre: usize,
        target_width: usize,
        target_scale: Option<f64>,
    ) -> usize {
        get_post_downscale_divisor(native_scale, width, d_pre, target_width, target_scale)
    }

    fn native_scale(&self, chain: &ChainDef) -> usize {
        get_native_scale(chain.model_file_path.as_deref(), false)
    }
}

// ---------------------------------------------------------------------------
// Dynamic smart padding
// ---------------------------------------------------------------------------

/// Smallest pad such that `(dim+pad) % d_pre == 0` and
/// `((dim+pad)/d_pre * native_scale) % d_post == 0`. Returns 0 if none is found.
fn get_required_padding(dim: usize, d_pre: usize, d_post: usize, native_scale: usize) -> usize {
    let max_search_space = 50usize.max(d_pre * d_post + 1);
    for pad in 0..max_search_space {
        let new_dim = dim + pad;
        if new_dim % d_pre == 0 {
            let up_dim = (new_dim / d_pre) * native_scale;
            if up_dim % d_post == 0 {
                return pad;
            }
        }
    }
    0
}

/// Highest repeat count of any single pixel value in the given edge.
fn dominant_freq<'a, T: Eq + Hash + 'a>(pixels: impl Iterator<Item = &'a [T]>) -> usize {
    let mut counts: HashMap<&[T], usize> = HashMap::new();
    for p in pixels {
        *counts.entry(p).or_insert(0) += 1;
    }
    counts.values().copied().max().unwrap_or(0)
}

/// Calculates and applies exact edge padding so the canvas is perfectly
/// divisible by both the pre-upscale fraction and the post-upscale fraction.
/// Operates on the raw buffer, so it is 100% lossless. Takes the image by value
/// and returns it untouched (no copy) if no padding is needed.
/// Errors only if `d_pre` or `d_post` is zero.
///
/// `force_bottom` / `force_odd_w_pad` are the "webtoon" overrides.
pub fn add_smart_padding<T>(
    image: Image<T>,
    d_pre: usize,
    d_post: usize,
    native_scale: usize,
    force_bottom: bool,
    force_odd_w_pad: Option<OddWidthPad>,
) -> Result<Image<T>, WebtoonError>
where
    T: Copy + Eq + Hash,
{
    if d_pre == 0 {
        return Err(WebtoonError::ZeroDivisor("d_pre"));
    }
    if d_post == 0 {
        return Err(WebtoonError::ZeroDivisor("d_post"));
    }

    let (w, h, c) = (image.width, image.height, image.channels);

    let pad_w = get_required_padding(w, d_pre, d_post, native_scale);
    let pad_h = get_required_padding(h, d_pre, d_post, native_scale);

    if pad_w == 0 && pad_h == 0 {
        return Ok(image);
    }

    let (mut top_pad, mut bottom_pad, mut left_pad, mut right_pad) =
        (0usize, 0usize, 0usize, 0usize);

    // Width padding
    if pad_w > 0 {
        if pad_w % 2 == 0 {
            left_pad = pad_w / 2;
            right_pad = pad_w / 2;
        } else {
            let half = pad_w / 2;
            // Webtoon strict override: force odd pixel to the voted side
            match force_odd_w_pad {
                Some(OddWidthPad::Left) => {
                    left_pad = half + 1;
                    right_pad = half;
                }
                Some(OddWidthPad::Right) => {
                    right_pad = half + 1;
                    left_pad = half;
                }
                None => {
                    let freq_l = dominant_freq((0..h).map(|y| image.pixel(0, y)));
                    let freq_r = dominant_freq((0..h).map(|y| image.pixel(w - 1, y)));
                    if freq_l > freq_r {
                        left_pad = half + 1;
                        right_pad = half;
                    } else {
                        right_pad = half + 1;
                        left_pad = half;
                    }
                }
            }
        }
    }

    // Height padding
    if pad_h > 0 {
        if force_bottom {
            bottom_pad = pad_h;
            top_pad = 0;
        } else if pad_h % 2 == 0 {
            top_pad = pad_h / 2;
            bottom_pad = pad_h / 2;
        } else {
            let freq_t = dominant_freq(image.row(0).chunks_exact(c));
            let freq_b = dominant_freq(image.row(h - 1).chunks_exact(c));
            let half = pad_h / 2;
            if freq_t > freq_b {
                top_pad = half + 1;
                bottom_pad = half;
            } else {
                bottom_pad = half + 1;
                top_pad = half;
            }
        }
    }

    // Apply padding losslessly (BORDER_REPLICATE equivalent)
    let new_w = w + left_pad + right_pad;
    let new_h = h + top_pad + bottom_pad;
    let mut out: Vec<T> = Vec::with_capacity(new_w * new_h * c);
    for y in 0..new_h {
        let sy = y.saturating_sub(top_pad).min(h - 1);
        let src = image.row(sy);
        let first = &src[..c];
        let last = &src[(w - 1) * c..];
        for _ in 0..left_pad {
            out.extend_from_slice(first);
        }
        out.extend_from_slice(src);
        for _ in 0..right_pad {
            out.extend_from_slice(last);
        }
    }

    crate::progress::log(&format!(
        "smart padding: {w}x{h}, native {native_scale}x, downscale 1/{d_pre} before and 1/{d_post} after"
    ));
    if pad_w > 0 {
        let txt = match force_odd_w_pad {
            Some(OddWidthPad::Left) => " [Webtoon Override: Left]",
            Some(OddWidthPad::Right) => " [Webtoon Override: Right]",
            None => "",
        };
        crate::progress::log(&format!(
            "smart padding: width +{pad_w}px (left {left_pad}px, right {right_pad}px){txt}"
        ));
    }
    if pad_h > 0 {
        let txt = if force_bottom {
            " [Webtoon Override: Bottom Only]"
        } else {
            ""
        };
        crate::progress::log(&format!(
            "smart padding: height +{pad_h}px (top {top_pad}px, bottom {bottom_pad}px){txt}"
        ));
    }

    Ok(Image {
        width: new_w,
        height: new_h,
        channels: c,
        data: out,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_scale_parsing() {
        assert_eq!(get_native_scale(Some("models/4x_Foo.pth"), false), 4);
        assert_eq!(get_native_scale(Some("2X_bar.pth"), false), 2);
        assert_eq!(get_native_scale(Some("Foo_4x.pth"), false), 1);
        assert_eq!(get_native_scale(None, false), 1);
        assert_eq!(get_native_scale(Some(""), false), 1);
    }

    #[test]
    fn divisors() {
        let chain = ChainDef {
            resize_factor_before_upscale: Some(50.0),
            model_file_path: None,
        };
        assert_eq!(get_pre_downscale_divisor(Some(&chain)), 2);
        assert_eq!(get_pre_downscale_divisor(None), 1);
        // 4 / (1 * 2.0) = 2
        assert_eq!(get_post_downscale_divisor(4, 100, 1, 0, Some(2.0)), 2);
        // Python round(2.5) == 2 (half-to-even)
        assert_eq!(get_post_downscale_divisor(5, 100, 1, 0, Some(2.0)), 2);
    }

    #[test]
    fn pads_to_exact_divisibility() {
        // d_pre=2, d_post=3, native=4: need w%2==0 and (w/2*4)%3==0 -> w multiple of 6
        let img = Image::new(5, 4, 1, vec![7u8; 20]).unwrap();
        let out = add_smart_padding(img, 2, 3, 4, false, None).unwrap();
        assert_eq!(out.width, 6);
        assert_eq!(out.height, 6);
        assert_eq!(out.data.len(), 36);
        assert!(out.data.iter().all(|&v| v == 7));
    }

    #[test]
    fn no_padding_returns_same() {
        let img = Image::new(6, 6, 3, vec![1u8; 108]).unwrap();
        let out = add_smart_padding(img.clone(), 2, 3, 4, false, None).unwrap();
        assert_eq!(out, img);
    }

    #[test]
    fn force_bottom_and_odd_left() {
        // 1x1 image, d_pre=1, d_post=4, native=1 -> need dim % 4 == 0 -> pad 3 each axis
        let img = Image::new(1, 1, 1, vec![9u8]).unwrap();
        let out = add_smart_padding(img, 1, 4, 1, true, Some(OddWidthPad::Left)).unwrap();
        assert_eq!((out.width, out.height), (4, 4));
    }

    #[test]
    fn zero_divisor_is_an_error() {
        let img = Image::new(2, 2, 1, vec![0u8; 4]).unwrap();
        assert!(add_smart_padding(img.clone(), 0, 1, 1, false, None).is_err());
        assert!(add_smart_padding(img, 1, 0, 1, false, None).is_err());
    }

    #[test]
    fn works_with_u16() {
        let img = Image::new(5, 5, 1, vec![40000u16; 25]).unwrap();
        let out = add_smart_padding(img, 2, 4, 2, false, None).unwrap();
        assert_eq!((out.width, out.height), (8, 8));
        assert!(out.data.iter().all(|&v| v == 40000));
    }

    // ---- Reference values below were produced by running the original smart_padding.py ----

    #[test]
    fn scale_and_native_reference() {
        assert_eq!(resolve_target_scale(None, 0, 0, 100, 50), 2.0);
        assert_eq!(resolve_target_scale(None, 0, 200, 100, 50), 4.0);
        assert_eq!(resolve_target_scale(None, 300, 0, 100, 50), 3.0);
        assert_eq!(resolve_target_scale(Some(1.5), 10, 10, 1, 1), 1.5);
        let cases: [(Option<&str>, usize); 7] = [
            (Some("4x_Foo.pth"), 4),
            (Some("/a/b/2X-Bar.safetensors"), 2),
            (Some("model.pth"), 1),
            (Some(""), 1),
            (None, 1),
            (Some("C:/x/8x"), 8),
            (Some("x/12x_a"), 12),
        ];
        for (p, want) in cases {
            assert_eq!(get_native_scale(p, false), want, "{p:?}");
        }
    }

    #[test]
    fn divisors_reference() {
        let pre = |rf: f64| {
            get_pre_downscale_divisor(Some(&ChainDef {
                resize_factor_before_upscale: Some(rf),
                model_file_path: None,
            }))
        };
        for (rf, want) in [
            (50.0, 2),
            (75.0, 1),
            (0.0, 1),
            (33.0, 3),
            (40.0, 2),
            (200.0, 1),
        ] {
            assert_eq!(pre(rf), want, "rf={rf}");
        }
        assert_eq!(get_pre_downscale_divisor(Some(&ChainDef::default())), 1);
        let post: [((usize, usize, usize, usize, Option<f64>), usize); 9] = [
            ((4, 800, 2, 1600, None), 1),
            ((4, 800, 1, 0, Some(2.0)), 2),
            ((2, 801, 2, 500, None), 2),
            ((4, 800, 2, 0, None), 1),
            ((4, 800, 2, 0, Some(0.3)), 7),
            ((2, 1000, 1, 0, Some(0.5)), 4),
            ((4, 100, 1, 150, None), 3),
            ((1, 100, 1, 250, None), 1),
            ((2, 100, 4, 0, Some(1.0)), 1),
        ];
        for ((ns, w, dp, tw, ts), want) in post {
            assert_eq!(
                get_post_downscale_divisor(ns, w, dp, tw, ts),
                want,
                "{ns} {w} {dp} {tw} {ts:?}"
            );
        }
    }

    fn mk(w: usize, h: usize, c: usize, left_const: bool, top_const: bool) -> Image<u8> {
        let mut data = vec![0u8; w * h * c];
        for y in 0..h {
            for x in 0..w {
                for k in 0..c {
                    data[(y * w + x) * c + k] = ((x * 7 + y * 13 + k * 5) % 251) as u8;
                }
            }
        }
        if left_const {
            for y in 0..h {
                for k in 0..c {
                    data[(y * w) * c + k] = 9;
                }
            }
        }
        if top_const {
            for x in 0..w {
                for k in 0..c {
                    data[x * c + k] = 9;
                }
            }
        }
        Image::new(w, h, c, data).unwrap()
    }

    fn checksum(img: &Image<u8>) -> u64 {
        img.data
            .iter()
            .fold(0u64, |h, &v| (h * 31 + v as u64) % 1_000_000_007)
    }

    #[test]
    fn padding_matches_python() {
        use OddWidthPad::{Left, Right};
        // (w, h, c, d_pre, d_post, native, force_bottom, force_odd, left_const, top_const)
        //   -> (out_w, out_h, checksum)
        #[allow(clippy::type_complexity)]
        let cases: Vec<(
            (
                usize,
                usize,
                usize,
                usize,
                usize,
                usize,
                bool,
                Option<OddWidthPad>,
                bool,
                bool,
            ),
            (usize, usize, u64),
        )> = vec![
            (
                (7, 5, 3, 2, 4, 2, false, None, false, false),
                (8, 8, 965692150),
            ),
            (
                (7, 5, 3, 2, 4, 2, false, None, true, false),
                (8, 8, 4242742),
            ),
            (
                (7, 5, 3, 2, 4, 2, true, Some(Left), false, false),
                (8, 8, 980887079),
            ),
            (
                (7, 5, 3, 2, 4, 2, false, Some(Right), false, false),
                (8, 8, 965692150),
            ),
            (
                (6, 9, 1, 2, 4, 2, false, None, false, true),
                (8, 12, 325704566),
            ),
            (
                (5, 5, 4, 2, 4, 2, false, None, false, false),
                (8, 8, 389819714),
            ),
            (
                (8, 8, 3, 2, 4, 2, false, None, false, false),
                (8, 8, 744367761),
            ),
            (
                (10, 7, 3, 3, 5, 4, false, None, true, true),
                (15, 15, 473583755),
            ),
            (
                (9, 11, 2, 3, 5, 4, true, None, false, false),
                (15, 15, 278824671),
            ),
            (
                (4, 3, 3, 1, 1, 1, false, None, false, false),
                (4, 3, 75800496),
            ),
        ];
        for ((w, h, c, dp, dq, ns, fb, fo, lc, tc), (ow, oh, sum)) in cases {
            let out = add_smart_padding(mk(w, h, c, lc, tc), dp, dq, ns, fb, fo).unwrap();
            assert_eq!((out.width, out.height), (ow, oh), "{w}x{h}x{c} dims");
            assert_eq!(
                checksum(&out),
                sum,
                "{w}x{h}x{c} fb={fb} fo={fo:?} lc={lc} tc={tc}"
            );
        }
    }
}
