//! One image through the pipeline: [`prepare`] (decode, gray detection, chain, pre-resize, levels)
//! → [`infer`] (the model) → [`finish`] (final resize, encode).

use yosh_image::decode::{self, is_grayscale, is_opaque, rgba_to_luma, rgba_to_rgb};
use yosh_image::resize::{self, Resizer};

use crate::chain;
use crate::encode::{self, Out};
use crate::levels;
use crate::settings::{Chain, Format, Target};
use crate::tiles::Tile;
use crate::upscaler::Upscaler;
use crate::wavelet_color_fix::{self, Dim};

/// The workflow settings every image needs.
pub struct Job {
    pub chains: Vec<Chain>,
    pub threshold: i32,
    pub target: Target,
    pub format: Format,
    pub quality: u8,
    /// JPEG XL's distance, in place of `quality` for jxl.
    pub distance: Option<f32>,
    pub lossless: bool,
}

/// An image between stages: 8-bit interleaved, `channels` 1 (gray), 2 (gray + alpha), 3 (RGB) or 4
/// (RGBA, straight alpha).
pub struct Work {
    pub w: u32,
    pub h: u32,
    pub channels: u8,
    pub pixels: Vec<u8>,
    /// Original RGB pixels for a color image that will be run through a model.
    pub color_reference: Option<ColorReference>,
    /// The size the final size goes by: the decoded size, or the chain's pre-resized size (a
    /// pre-resize says what the page's real resolution is, so 4x is 4x of that).
    pub base: (u32, u32),
    pub chain: Option<Chain>,
}

pub struct ColorReference {
    pub w: u32,
    pub h: u32,
    pub pixels: Vec<u8>,
}

fn luma_alpha(rgba: &[u8]) -> Vec<u8> {
    let luma = rgba_to_luma(rgba);
    luma.iter().zip(rgba.as_chunks::<4>().0).flat_map(|(&y, p)| [y, p[3]]).collect()
}

fn describe(c: &Chain) -> String {
    let n = if c.chain_number.is_empty() { String::new() } else { format!(" {}", c.chain_number) };
    format!("chain{n}: {}", if c.model_file_path.is_empty() { "No Model" } else { &c.model_file_path })
}

/// Decode, detect gray, pick the chain, and apply its pre-upscale steps. A gray page handled by a
/// chain becomes one luma channel (plus alpha if it has any); an opaque color page drops alpha.
pub fn prepare(bytes: &[u8], job: &Job, name: &str, resizer: &mut Resizer) -> Result<Work, String> {
    let img = decode::decode(bytes)?;
    let (w, h) = (img.w, img.h);
    let stored_gray = img.channels == 1;
    let opaque = stored_gray || is_opaque(&img.pixels);
    let gray = stored_gray || is_grayscale(&img.pixels, job.threshold);
    let target = chain::limit(job.target, (w, h));
    let scale = chain::required_scale(target, (w, h));
    let chain = chain::select(&job.chains, (w, h), gray, scale).cloned();
    let has_model = chain.as_ref().is_some_and(|c| {
        let model = c.model_file_path.trim();
        !model.is_empty() && model != "No Model"
    });
    let color_reference = (!gray && has_model).then(|| ColorReference {
        w,
        h,
        pixels: rgba_to_rgb(&img.pixels),
    });
    let scale_s = if job.target == Target::Native {
        "model scale".to_string()
    } else if target != job.target {
        format!("{:.3}x, limited to {scale}x", chain::required_scale(job.target, (w, h)))
    } else {
        format!("{scale:.3}x")
    };
    match &chain {
        Some(c) => crate::progress::log(&format!("{name}: {w}x{h} {}, {scale_s}, {}", if gray { "gray" } else { "color" }, describe(c))),
        None => crate::progress::log(&format!("{name}: {w}x{h} {}, no chain matches; resizing only", if gray { "gray" } else { "color" })),
    }

    let (channels, mut pixels) = if stored_gray {
        (1, img.pixels)
    } else if chain.is_some() && gray {
        if opaque { (1, rgba_to_luma(&img.pixels)) } else { (2, luma_alpha(&img.pixels)) }
    } else if opaque {
        (3, rgba_to_rgb(&img.pixels))
    } else {
        (4, img.pixels)
    };
    let (mut cw, mut ch) = (w, h);

    if let Some(c) = &chain {
        if let Some((tw, th)) = chain::pre_resize(c, (w, h)) {
            // Lanczos, not the Dot Gain resize the final step uses for gray pages: the MangaJaNai
            // models are trained on this kind of downscale, so they do better with it.
            pixels = resize::lanczos(&pixels, channels, (w, h), (tw, th), resizer)?;
            (cw, ch) = (tw, th);
        }
        if c.auto_adjust_levels && channels <= 2 {
            let n = channels as usize;
            let luma: Vec<u8> = pixels.iter().step_by(n).copied().collect();
            let (black, white) = levels::find_levels(&luma);
            crate::progress::log(&format!("Auto adjusted levels: new black level = {black}; new white level = {white}"));
            if n == 1 {
                levels::apply(&mut pixels, black, white);
            } else {
                let mut l = luma;
                levels::apply(&mut l, black, white);
                for (px, v) in pixels.as_chunks_mut::<2>().0.iter_mut().zip(l) {
                    px[0] = v;
                }
            }
        }
    }
    Ok(Work { w: cw, h: ch, channels, pixels, color_reference, base: (cw, ch), chain })
}

/// Run the chain's model, if it has one.
pub fn infer(mut work: Work, up: &mut Upscaler) -> Result<Work, String> {
    let Some(c) = &work.chain else { return Ok(work) };
    let model = c.model_file_path.trim();
    if model.is_empty() || model == "No Model" {
        return Ok(work);
    }
    let path = up.resolve(model).ok_or_else(|| format!("model not found: {model}"))?;
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
        return Err(format!("{model} is not an ONNX model; convert it to ONNX to use it with MangaJaNai GUI 2.0"));
    }
    let color_reference = work.color_reference.take();
    let tile = Tile::from_setting(&c.model_tile_size);
    let (mut out, scale) = if work.channels == 2 || work.channels == 4 {
        up.upscale_with_alpha(&path, tile, work.w, work.h, work.channels, &work.pixels)?
    } else {
        up.upscale(&path, tile, work.w, work.h, work.channels, &work.pixels)?
    };
    work.w *= scale;
    work.h *= scale;
    if let Some(reference) = color_reference {
        // GPU only: the fix runs on the GPU the model ran on, on the 8-bit buffers directly.
        out = wavelet_color_fix::maybe_apply_wavelet_color_fix(
            || up.wavelet_gpu(),
            out,
            Dim::new(work.w as usize, work.h as usize, work.channels as usize),
            &reference.pixels,
            Dim::new(reference.w as usize, reference.h as usize, 3),
            Some(model),
            5,
        );
    }
    work.pixels = out;
    Ok(work)
}

/// `(w, h)` shrunk to fit `max` on both sides, keeping its shape, if it doesn't fit.
fn fit_within((w, h): (u32, u32), max: Option<u32>) -> Option<(u32, u32)> {
    let max = max?;
    if w <= max && h <= max {
        return None;
    }
    let s = max as f64 / w.max(h) as f64;
    let side = |v: u32| ((v as f64 * s).round() as u32).clamp(1, max);
    Some((side(w), side(h)))
}

/// Bring the image to its final size and encode it. Gray goes through the linear-light Dot Gain
/// resize (screentone-safe), color through Lanczos3; alpha always through Lanczos3. An image larger
/// than the format can store is shrunk to fit it.
pub fn finish(work: Work, job: &Job, name: &str, resizer: &mut Resizer) -> Result<Vec<u8>, String> {
    let Work { w, h, channels, mut pixels, base, .. } = work;
    let (mut fw, mut fh) = (w, h);
    // the 8x limit goes by the size the final size is measured from (the pre-resized size, if any)
    let wanted = chain::final_size(chain::limit(job.target, base), base, (w, h));
    let size = wanted.unwrap_or((w, h));
    let fitted = fit_within(size, job.format.max_side());
    if let Some((tw, th)) = fitted {
        crate::progress::log(&format!(
            "{name}: {}x{} is larger than {} allows ({} px a side); saved at {tw}x{th} (PNG and JPEG XL keep the full size)",
            size.0,
            size.1,
            job.format.name(),
            job.format.max_side().unwrap_or(0)
        ));
    }
    if let Some((tw, th)) = fitted.or(wanted) {
        pixels = match channels {
            1 => resize::gray_linear(&pixels, (w, h), (tw, th), resizer)?,
            2 => {
                let luma: Vec<u8> = pixels.iter().step_by(2).copied().collect();
                let alpha: Vec<u8> = pixels.iter().skip(1).step_by(2).copied().collect();
                let luma = resize::gray_linear(&luma, (w, h), (tw, th), resizer)?;
                let alpha = resize::lanczos(&alpha, 1, (w, h), (tw, th), resizer)?;
                luma.into_iter().zip(alpha).flat_map(|(y, a)| [y, a]).collect()
            }
            c => resize::lanczos(&pixels, c, (w, h), (tw, th), resizer)?,
        };
        (fw, fh) = (tw, th);
    }
    encode::encode(&Out { w: fw, h: fh, channels, pixels }, job.format, job.quality, job.distance, job.lossless)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(target: Target, pre_resize_height: i32) -> Job {
        let chain = Chain {
            is_grayscale: true,
            is_color: true,
            resize_height_before_upscale: Some(pre_resize_height),
            model_file_path: "No Model".into(),
            ..Chain::default()
        };
        Job { chains: vec![chain], threshold: 12, target, format: Format::Png, quality: 80, distance: None, lossless: false }
    }

    fn size_after(job: &Job) -> (u32, u32) {
        size_of(job, (400, 800))
    }

    fn size_of(job: &Job, (w, h): (u32, u32)) -> (u32, u32) {
        let page = Out { w, h, channels: 1, pixels: vec![128; (w * h) as usize] };
        let bytes = encode::encode(&page, Format::Png, 80, None, false).unwrap();
        let mut resizer = Resizer::new();
        let work = prepare(&bytes, job, "page", &mut resizer).unwrap();
        let out = decode::decode(&finish(work, job, "page", &mut resizer).unwrap()).unwrap();
        (out.w, out.h)
    }

    #[test]
    fn keeps_original_color_reference_before_pre_resize() {
        let pixels = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let bytes = encode::encode(
            &Out { w: 2, h: 2, channels: 3, pixels: pixels.clone() },
            Format::Png,
            80,
            None,
            false,
        )
        .unwrap();
        let chain = Chain {
            is_color: true,
            model_file_path: "2x_color.onnx".into(),
            resize_height_before_upscale: Some(1),
            ..Chain::default()
        };
        let job = Job {
            chains: vec![chain],
            threshold: 12,
            target: Target::Scale(2.0),
            format: Format::Png,
            quality: 80,
            distance: None,
            lossless: false,
        };
        let work = prepare(&bytes, &job, "color", &mut Resizer::new()).unwrap();
        let reference = work.color_reference.unwrap();

        assert_eq!((reference.w, reference.h), (2, 2));
        assert_eq!(reference.pixels, pixels);
        assert_eq!((work.w, work.h), (1, 1));
    }

    #[test]
    fn scale_is_measured_from_the_pre_resized_size() {
        assert_eq!(size_after(&job(Target::Scale(2.0), 400)), (400, 800), "2x of 200x400, not of 400x800");
        assert_eq!(size_after(&job(Target::Scale(2.0), 0)), (800, 1600), "no pre-resize: 2x of the file");
        assert_eq!(size_after(&job(Target::Height(1000), 400)), (500, 1000), "pixel targets don't change");
    }

    #[test]
    fn a_banner_is_enlarged_at_most_8x() {
        let j = job(Target::Height(1680), 0);
        assert_eq!(size_of(&j, (800, 59)), (6400, 472), "not 22780x1680");
        assert_eq!(size_of(&j, (976, 1417)), (1157, 1680), "a page reaches the target");
        // with a pre-resize the limit goes by the pre-resized size, like the final size does
        assert_eq!(size_of(&job(Target::Height(1680), 100), (400, 800)), (400, 800), "100 tall needs 16.8x: 8x of 50x100");
    }

    #[test]
    fn too_large_for_the_format_is_shrunk_to_fit() {
        assert_eq!(fit_within((21000, 1680), Some(16383)), Some((16383, 1311)));
        assert_eq!(fit_within((800, 20000), Some(16383)), Some((655, 16383)));
        assert_eq!(fit_within((16383, 16383), Some(16383)), None);
        assert_eq!(fit_within((100000, 5), None), None);
        let mut j = job(Target::Scale(1.0), 0);
        j.format = Format::Webp;
        assert_eq!(size_of(&j, (16384, 2)), (16383, 2), "an image already past the limit, with no resize wanted");
    }
}
