//! Wavelet Color Fix (GPU only)
//! ============================
//! Restores the colors of an upscaled image using the original (pre-upscale) image as the color
//! reference: high-frequency detail from the upscaled image, low-frequency color from the original.
//!
//! There is no CPU implementation. The work runs as wgpu compute shaders on the same physical GPU
//! the libaji context uses (matched by its PCI location when available, see [`WaveletGpu::open`]).
//! libaji itself only exposes model inference, so this is a second, independent GPU context on that
//! device.
//!
//! Math:
//! * a-trous blur with [[1,2,1],[2,4,2],[1,2,1]]/16, done as two 1-D passes ([1,2,1]/4),
//!   radii 1, 2, 4, ... 2^(levels-1), replicate borders (= coordinate clamping);
//! * `out = target - lowpass(target) + lowpass(box_resize(source))`, clamped to 0..=1, per color
//!   channel; channels beyond the first three (alpha) are copied from the target.
//!
//! How large images are handled
//! ----------------------------
//! * The target is processed in rectangular **core tiles**. Each tile is expanded by a halo of
//!   `2^levels - 1` pixels (the whole blur cascade's reach) on every side, clamped to the real image
//!   edges, so the blur is exact inside the core and replicates only at the real edges.
//! * Per tile, only the needed **source region** is uploaded (repacked to the color channels). The
//!   box-resize weights use global coordinates, so tiles produce exactly the single-pass values.
//! * Tile size is planned ([`plan_tile`]) so that *every* GPU allocation of a call (source region,
//!   target tile, three f32 planes, output, readback, parameters, dummy) fits the memory budget and
//!   each buffer fits the adapter's buffer and storage-binding limits. If even the minimum tile
//!   ([`MIN_CORE`] square, less for small images) can't fit, planning fails with an explicit error;
//!   the minimum is never silently exceeded.
//! * A GPU out-of-memory or buffer-size failure releases the buffers and retries with a tile of half
//!   the area, up to [`MAX_RETRIES`] times or until the minimum tile fails. Validation errors, bad
//!   input and device errors are not retried.
//! * Tiled results are bit-identical to a single pass (same shader arithmetic per pixel).
//!
//! Remaining limits: the target and source must exist in host RAM; a single image side times the
//! other image's largest side must fit in u32 (the shader's exact integer box weights); and the GPU
//! must be reachable through Vulkan/DX12 by wgpu.

use std::borrow::Cow;
use std::ffi::OsString;
use std::fmt;
use std::io::Write;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

/// Models whose output colors are already correct; the fix is skipped for these.
pub const WAVELET_DISABLED_MODELS: &[&str] = &["scunet_color_real_psnr"];

/// Default per-call GPU memory budget when the device's VRAM is unknown. It competes with the loaded
/// model, so it stays modest. See [`budget_for_vram`].
const DEFAULT_BUDGET: u64 = 192 << 20;
/// Smallest core tile side the planner and the retry loop go down to (less for smaller images).
pub const MIN_CORE: usize = 64;
/// Most OOM retries per call. Each halves the tile area, so this reaches [`MIN_CORE`] from far
/// larger than any GPU-sized image.
pub const MAX_RETRIES: usize = 16;
const MAX_LEVELS: usize = 16;
/// Buffers are kept under 2 GiB so byte offsets stay inside the shader's u32 indexing.
const MAX_BUFFER_CAP: u64 = 1 << 31;
const PARAM_WORDS: usize = 20;
const PARAM_BYTES: usize = PARAM_WORDS * 4;
const DUMMY_BYTES: u64 = 16;

/// Width, height and interleaved channel count of an 8-bit image buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim {
    pub w: usize,
    pub h: usize,
    pub channels: usize,
}

impl Dim {
    pub fn new(w: usize, h: usize, channels: usize) -> Self {
        Self { w, h, channels }
    }
    fn checked_bytes(self) -> Option<usize> {
        self.w.checked_mul(self.h)?.checked_mul(self.channels)
    }
}

#[derive(Debug)]
pub enum WaveletError {
    EmptyImage,
    BadBuffer(&'static str),
    ChannelMismatch { target: usize, source: usize },
    TooLarge(&'static str),
    /// No tile fits the limits (an explicit, non-retryable planning failure).
    Plan(String),
    /// Out of GPU memory, or a buffer over a size limit: the only retryable failure.
    OutOfMemory(String),
    /// Anything else the GPU reported (validation, device, mapping): never retried.
    Gpu(String),
}

impl fmt::Display for WaveletError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyImage => write!(f, "image has a zero dimension"),
            Self::BadBuffer(which) => write!(f, "{which} buffer length does not match its dimensions"),
            Self::ChannelMismatch { target, source } => write!(
                f,
                "source has {source} channels but target needs at least {target} color channels"
            ),
            Self::TooLarge(what) => write!(f, "too large for the GPU path: {what}"),
            Self::Plan(e) => write!(f, "cannot plan a GPU tile: {e}"),
            Self::OutOfMemory(e) => write!(f, "GPU out of memory: {e}"),
            Self::Gpu(e) => write!(f, "GPU error: {e}"),
        }
    }
}

impl std::error::Error for WaveletError {}

fn gpu<E: fmt::Display>(what: &str) -> impl FnOnce(E) -> WaveletError + '_ {
    move |e| WaveletError::Gpu(format!("{what}: {e}"))
}

fn u32_of(v: usize) -> Result<u32, WaveletError> {
    u32::try_from(v).map_err(|_| WaveletError::TooLarge("value exceeds the shader's u32 index range"))
}

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------

/// All storage buffers are `array<u32>`: bytes are unpacked by shift, floats by bitcast.
/// Slots: b1..b3 read-only inputs, b4 the output. Unused slots are bound to a dummy buffer.
///
/// Per tile: `ew`x`eh` is the expanded (halo) tile, whose top-left is global (`ex0`,`ey0`); the
/// core `cw`x`chh` at global (`cx0`,`cy0`) is what gets written. The source region (`srw` wide,
/// top-left source pixel (`srx0`,`sry0`), `nc` channels) holds every source pixel the expanded
/// tile's box-resize reads.
const SHADER: &str = r#"
struct P {
  ew: u32, eh: u32, ch: u32, nc: u32,
  radius: u32, ex0: u32, ey0: u32, full_w: u32,
  full_h: u32, sw: u32, sh: u32, srx0: u32,
  sry0: u32, srw: u32, cx0: u32, cy0: u32,
  cw: u32, chh: u32, out_words: u32, pad: u32,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> b1: array<u32>;
@group(0) @binding(2) var<storage, read> b2: array<u32>;
@group(0) @binding(3) var<storage, read> b3: array<u32>;
@group(0) @binding(4) var<storage, read_write> b4: array<u32>;

fn byte1(i: u32) -> u32 { return (b1[i >> 2u] >> ((i & 3u) * 8u)) & 255u; }
fn asf(x: u32) -> f32 { return bitcast<f32>(x); }
fn ceil_div(n: u32, d: u32) -> u32 { return n / d + select(0u, 1u, n % d != 0u); }
fn gid1(wid: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
  return (wid.y * nwg.x + wid.x) * 256u + lid.x;
}

// b1 = target tile bytes (tight, ew x eh x ch) -> b4 = f32 planes [c][row][x]
@compute @workgroup_size(256)
fn unpack_t(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = gid1(wid, nwg, lid);
  let plane = p.ew * p.eh;
  if (i >= p.nc * plane) { return; }
  let c = i / plane;
  let r = i - c * plane;
  b4[i] = bitcast<u32>(f32(byte1(r * p.ch + c)) / 255.0);
}

// b1 = source region bytes (tight, srw x ? x nc) -> b4 = source box-resized to the target size
@compute @workgroup_size(256)
fn resize_s(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = gid1(wid, nwg, lid);
  let plane = p.ew * p.eh;
  if (i >= p.nc * plane) { return; }
  let c = i / plane;
  let r = i - c * plane;
  let yl = r / p.ew;
  let xl = r - yl * p.ew;
  let x = p.ex0 + xl;
  let y = p.ey0 + yl;
  let dw = p.full_w;
  let dh = p.full_h;
  // Exact integer box weights in GLOBAL coordinates: destination pixel x covers source
  // [x*sw/dw, (x+1)*sw/dw), so a tile gets the same values a whole-image pass would.
  let lox = x * p.sw;
  let hix = lox + p.sw;
  let loy = y * p.sh;
  let hiy = loy + p.sh;
  let sx0 = lox / dw;
  let sx1 = min(ceil_div(hix, dw), p.sw);
  let sy0 = loy / dh;
  let sy1 = min(ceil_div(hiy, dh), p.sh);
  var acc = 0.0;
  for (var jy = sy0; jy < sy1; jy++) {
    let wy = min((jy + 1u) * dh, hiy) - max(jy * dh, loy);
    var row = 0.0;
    for (var jx = sx0; jx < sx1; jx++) {
      let wx = min((jx + 1u) * dw, hix) - max(jx * dw, lox);
      row += f32(wx) * f32(byte1(((jy - p.sry0) * p.srw + (jx - p.srx0)) * p.nc + c));
    }
    acc += f32(wy) * row;
  }
  b4[i] = bitcast<u32>(acc / (f32(p.sw) * f32(p.sh) * 255.0));
}

@compute @workgroup_size(256)
fn blur_h(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = gid1(wid, nwg, lid);
  let plane = p.ew * p.eh;
  if (i >= p.nc * plane) { return; }
  let c = i / plane;
  let r = i - c * plane;
  let x = r % p.ew;
  let rowbase = i - x;
  let l = select(0u, x - p.radius, x >= p.radius);
  let rr = min(x + p.radius, p.ew - 1u);
  b4[i] = bitcast<u32>(0.25 * asf(b1[rowbase + l]) + 0.5 * asf(b1[i]) + 0.25 * asf(b1[rowbase + rr]));
}

@compute @workgroup_size(256)
fn blur_v(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = gid1(wid, nwg, lid);
  let plane = p.ew * p.eh;
  if (i >= p.nc * plane) { return; }
  let c = i / plane;
  let r = i - c * plane;
  let yl = r / p.ew;
  let x = r - yl * p.ew;
  let up = select(0u, yl - p.radius, yl >= p.radius);
  let dn = min(yl + p.radius, p.eh - 1u);
  let col = c * plane + x;
  b4[i] = bitcast<u32>(0.25 * asf(b1[col + up * p.ew]) + 0.5 * asf(b1[i]) + 0.25 * asf(b1[col + dn * p.ew]));
}

// b1 = target tile bytes, b2 = lowpass(target), b3 = lowpass(source)
// -> b4 = core output bytes (tight, cw x chh x ch), four bytes per word
@compute @workgroup_size(256)
fn finish(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
  let k = gid1(wid, nwg, lid);
  if (k >= p.out_words) { return; }
  let total = p.cw * p.chh * p.ch;
  let plane = p.ew * p.eh;
  var word = 0u;
  for (var j = 0u; j < 4u; j++) {
    let o = k * 4u + j;
    if (o >= total) { continue; }
    let pix = o / p.ch;
    let c = o - pix * p.ch;
    let oy = pix / p.cw;
    let ox = pix - oy * p.cw;
    let pos = (p.cy0 + oy - p.ey0) * p.ew + (p.cx0 + ox - p.ex0);
    var b = byte1(pos * p.ch + c);
    if (c < p.nc) {
      let idx = c * plane + pos;
      let t = f32(b) / 255.0;
      let v = clamp(t - asf(b2[idx]) + asf(b3[idx]), 0.0, 1.0);
      b = u32(floor(v * 255.0 + 0.5));
    }
    word |= b << (j * 8u);
  }
  b4[k] = word;
}
"#;

// ---------------------------------------------------------------------------
// Geometry, memory planning, retries (pure: no GPU needed, unit-tested)
// ---------------------------------------------------------------------------

/// Core tile size in target pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileSize {
    pub w: usize,
    pub h: usize,
}

/// Half-open pixel rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl Rect {
    fn w(&self) -> usize {
        self.x1 - self.x0
    }
    fn h(&self) -> usize {
        self.y1 - self.y0
    }
}

/// What the planner works against. Injected in tests.
#[derive(Clone, Copy, Debug)]
pub struct PlanLimits {
    /// Largest single buffer, which is also the largest storage binding, in bytes.
    pub max_buffer: u64,
    /// Everything one call may allocate on the GPU, in bytes.
    pub budget: u64,
    /// Distance between per-pass parameter blocks (the adapter's uniform offset alignment).
    pub stride: usize,
    /// Smallest core tile side.
    pub min_core: usize,
}

#[derive(Clone, Copy, Debug)]
struct Geometry {
    t: Dim,
    s: Dim,
    nc: usize,
    levels: usize,
    halo: usize,
}

impl Geometry {
    fn new(t: Dim, s: Dim, levels: usize) -> Result<Self, WaveletError> {
        if t.w == 0 || t.h == 0 || t.channels == 0 || s.w == 0 || s.h == 0 || s.channels == 0 {
            return Err(WaveletError::EmptyImage);
        }
        let nc = t.channels.min(3);
        if s.channels < nc {
            return Err(WaveletError::ChannelMismatch { target: nc, source: s.channels });
        }
        if levels > MAX_LEVELS {
            return Err(WaveletError::TooLarge("too many wavelet levels"));
        }
        if t.checked_bytes().is_none() || s.checked_bytes().is_none() {
            return Err(WaveletError::TooLarge("image byte size overflows"));
        }
        // The shader's exact integer box weights multiply a coordinate by the other image's size.
        let ratio = (s.w.max(s.h) as u128) * (t.w.max(t.h) as u128);
        if ratio > u128::from(u32::MAX) {
            return Err(WaveletError::TooLarge("source/target size product exceeds u32"));
        }
        Ok(Self { t, s, nc, levels, halo: (1usize << levels) - 1 })
    }
}

/// Every GPU allocation one tile attempt makes, for the worst-case (interior) tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sizes {
    /// Expanded tile (core + halo, clamped to the image).
    ew: usize,
    eh: usize,
    /// Bound on the source region an expanded tile reads.
    rw: usize,
    rh: usize,
    plane: u64,
    tin: u64,
    sin: u64,
    out: u64,
    uni: u64,
    total: u64,
    largest: u64,
}

fn buf(bytes: u64) -> Result<u64, WaveletError> {
    bytes
        .max(DUMMY_BYTES)
        .checked_next_multiple_of(4)
        .ok_or(WaveletError::TooLarge("buffer size overflows"))
}

fn sizes(g: &Geometry, tile: TileSize, stride: usize) -> Result<Sizes, WaveletError> {
    let ovf = || WaveletError::TooLarge("tile size arithmetic overflows");
    let (w, h, ch, nc) = (g.t.w as u64, g.t.h as u64, g.t.channels as u64, g.nc as u64);
    let (sw, sh) = (g.s.w as u64, g.s.h as u64);
    let halo2 = (g.halo as u64) * 2;
    let ew = (tile.w as u64).checked_add(halo2).ok_or_else(ovf)?.min(w);
    let eh = (tile.h as u64).checked_add(halo2).ok_or_else(ovf)?.min(h);
    let tw = (tile.w as u64).min(w);
    let th = (tile.h as u64).min(h);
    // ceil(ew * sw / w) + 1 bounds the source span of ew consecutive destination pixels.
    let rw = ew.checked_mul(sw).ok_or_else(ovf)?.div_ceil(w).checked_add(1).ok_or_else(ovf)?.min(sw);
    let rh = eh.checked_mul(sh).ok_or_else(ovf)?.div_ceil(h).checked_add(1).ok_or_else(ovf)?.min(sh);

    let px = ew.checked_mul(eh).ok_or_else(ovf)?;
    let plane = buf(px.checked_mul(nc * 4).ok_or_else(ovf)?)?;
    let tin = buf(px.checked_mul(ch).ok_or_else(ovf)?)?;
    let sin = buf(rw.checked_mul(rh).ok_or_else(ovf)?.checked_mul(nc).ok_or_else(ovf)?)?;
    let out = buf(tw.checked_mul(th).ok_or_else(ovf)?.checked_mul(ch).ok_or_else(ovf)?)?;
    let passes = (3 + 4 * g.levels) as u64;
    let uni = buf(passes.checked_mul(stride as u64).ok_or_else(ovf)?)?;

    // 3 planes (target, source, scratch), target tile, source region, output + readback, params, dummy.
    let total = [plane, plane, plane, tin, sin, out, out, uni, DUMMY_BYTES]
        .iter()
        .try_fold(0u64, |a, &b| a.checked_add(b))
        .ok_or_else(ovf)?;
    let largest = plane.max(tin).max(sin).max(out).max(uni);
    Ok(Sizes {
        ew: usize::try_from(ew).map_err(|_| ovf())?,
        eh: usize::try_from(eh).map_err(|_| ovf())?,
        rw: usize::try_from(rw).map_err(|_| ovf())?,
        rh: usize::try_from(rh).map_err(|_| ovf())?,
        plane,
        tin,
        sin,
        out,
        uni,
        total,
        largest,
    })
}

fn min_tile(g: &Geometry, lim: &PlanLimits) -> TileSize {
    TileSize { w: lim.min_core.max(1).min(g.t.w), h: lim.min_core.max(1).min(g.t.h) }
}

/// Shrinks the larger tile side by `num/den` (never below `min`); `None` once at the minimum.
fn shrink(tile: TileSize, min: TileSize, num: u128, den: u128) -> Option<TileSize> {
    let cut = |v: usize, m: usize| ((v as u128 * num / den) as usize).max(m);
    if tile.w >= tile.h && tile.w > min.w {
        Some(TileSize { w: cut(tile.w, min.w), h: tile.h })
    } else if tile.h > min.h {
        Some(TileSize { w: tile.w, h: cut(tile.h, min.h) })
    } else if tile.w > min.w {
        Some(TileSize { w: cut(tile.w, min.w), h: tile.h })
    } else {
        None
    }
}

/// The largest tile (starting from the whole image, or `cap`) whose allocations all fit the budget
/// and the buffer limit. Never returns a tile that exceeds either: if even the minimum tile doesn't
/// fit, that is an error.
fn plan_tile(g: &Geometry, lim: &PlanLimits, cap: Option<TileSize>) -> Result<TileSize, WaveletError> {
    let min = min_tile(g, lim);
    let mut tile = TileSize { w: g.t.w, h: g.t.h };
    if let Some(c) = cap {
        tile = TileSize { w: tile.w.min(c.w.max(min.w)), h: tile.h.min(c.h.max(min.h)) };
    }
    loop {
        let s = sizes(g, tile, lim.stride)?;
        if s.total <= lim.budget && s.largest <= lim.max_buffer {
            return Ok(tile);
        }
        match shrink(tile, min, 3, 4) {
            Some(next) => tile = next,
            None => {
                return Err(WaveletError::Plan(format!(
                    "the minimum tile ({}x{} core, {}x{} with halo) needs {} bytes in total and {} in its largest buffer, \
                     but the budget is {} bytes and the largest buffer may be {} bytes",
                    tile.w, tile.h, s.ew, s.eh, s.total, s.largest, lim.budget, lim.max_buffer
                )));
            }
        }
    }
}

/// Runs `attempt` with `start`, halving the tile area after each recoverable OOM/size failure,
/// until it succeeds, `max_retries` is spent or the minimum tile has failed. Returns the value, the
/// tile that worked and the number of retries. Every other error is returned at once.
fn with_retries<T>(
    start: TileSize,
    min: TileSize,
    max_retries: usize,
    mut attempt: impl FnMut(TileSize) -> Result<T, WaveletError>,
    mut on_retry: impl FnMut(TileSize, TileSize, usize, &str),
) -> Result<(T, TileSize, usize), WaveletError> {
    let (mut tile, mut retries) = (start, 0usize);
    loop {
        match attempt(tile) {
            Ok(v) => return Ok((v, tile, retries)),
            Err(WaveletError::OutOfMemory(why)) => {
                let next = if retries < max_retries { shrink(tile, min, 1, 2) } else { None };
                match next {
                    Some(n) => {
                        retries += 1;
                        on_retry(tile, n, retries, &why);
                        tile = n;
                    }
                    None => {
                        return Err(WaveletError::OutOfMemory(format!(
                            "{why}; gave up at {}x{} tiles after {retries} retries (minimum {}x{})",
                            tile.w, tile.h, min.w, min.h
                        )));
                    }
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// wgpu reports a buffer over the size limits as a *validation* error; those are recoverable by
/// planning smaller tiles. Every other validation error is a bug and is not retried. (The planner
/// keeps buffers under the limits, so this is a second line of defence; it matches wgpu's wording.)
fn classify_validation(msg: &str) -> WaveletError {
    let m = msg.to_ascii_lowercase();
    let size_limit = m.contains("maximum buffer size")
        || m.contains("max_buffer_size")
        || m.contains("max_storage_buffer_binding_size")
        || m.contains("maximum storage buffer binding size")
        || (m.contains("binding size") && (m.contains("larger than") || m.contains("greater than") || m.contains("exceeds")));
    if size_limit {
        WaveletError::OutOfMemory(format!("buffer size limit: {msg}"))
    } else {
        WaveletError::Gpu(format!("validation: {msg}"))
    }
}

fn grid(w: usize, h: usize, tile: TileSize) -> Vec<Rect> {
    let mut v = Vec::new();
    let mut y = 0;
    while y < h {
        let y1 = y.saturating_add(tile.h.max(1)).min(h);
        let mut x = 0;
        while x < w {
            let x1 = x.saturating_add(tile.w.max(1)).min(w);
            v.push(Rect { x0: x, y0: y, x1, y1 });
            x = x1;
        }
        y = y1;
    }
    v
}

/// The core plus `halo` on every side, clamped to the image: replicate borders happen only at the
/// real edges, and inside the core the blur never reads a clamped value.
fn expand(core: Rect, halo: usize, w: usize, h: usize) -> Rect {
    Rect {
        x0: core.x0.saturating_sub(halo),
        y0: core.y0.saturating_sub(halo),
        x1: core.x1.saturating_add(halo).min(w),
        y1: core.y1.saturating_add(halo).min(h),
    }
}

/// Source pixels `[floor(lo*s/d), min(ceil(hi*s/d), s))` that destination pixels `lo..hi` read.
fn source_span(lo: usize, hi: usize, s_len: usize, d_len: usize) -> (usize, usize) {
    let (s, d) = (s_len as u128, d_len as u128);
    let a = (lo as u128 * s / d) as usize;
    let b = ((hi as u128 * s + d - 1) / d).min(s) as usize;
    (a, b)
}

// ---------------------------------------------------------------------------
// GPU context
// ---------------------------------------------------------------------------

/// What one successful call did, for diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub tile: TileSize,
    pub tiles: usize,
    pub retries: usize,
}

pub struct WaveletGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    unpack: wgpu::ComputePipeline,
    resize: wgpu::ComputePipeline,
    blur_h: wgpu::ComputePipeline,
    blur_v: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    limits: PlanLimits,
    /// Test/diagnostic cap on the first tile tried.
    max_tile: Option<TileSize>,
    pub description: String,
}

fn backend_rank(b: wgpu::Backend) -> u8 {
    match (b, cfg!(windows)) {
        (wgpu::Backend::Dx12, true) | (wgpu::Backend::Vulkan, false) => 0,
        (wgpu::Backend::Vulkan, true) | (wgpu::Backend::Dx12, false) => 1,
        _ => 2,
    }
}

fn names_match(adapter: &str, want: &str) -> bool {
    let (a, w) = (adapter.trim().to_lowercase(), want.trim().to_lowercase());
    a == w || a.contains(&w) || w.contains(&a)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PciLocation {
    domain: u32,
    bus: u8,
    device: u8,
}

fn libaji_pci_location(id: u64) -> Option<PciLocation> {
    (id >> 63 != 0).then_some(PciLocation {
        domain: ((id >> 32) & 0x7fff_ffff) as u32,
        bus: ((id >> 8) & 0xff) as u8,
        device: (id & 0xff) as u8,
    })
}

fn parse_pci_location(id: &str) -> Option<PciLocation> {
    let mut parts = id.trim().split(':');
    let domain = u32::from_str_radix(parts.next()?, 16).ok()?;
    let bus = u8::from_str_radix(parts.next()?, 16).ok()?;
    let device_function = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (device, function) = device_function.split_once('.')?;
    let device = u8::from_str_radix(device, 16).ok()?;
    u8::from_str_radix(function, 16).ok()?;
    Some(PciLocation {
        domain,
        bus,
        device,
    })
}

#[derive(Clone, Debug)]
struct AdapterCandidate {
    index: usize,
    name: String,
    backend: wgpu::Backend,
    pci: Option<PciLocation>,
}

fn choose_preferred(candidates: &[&AdapterCandidate], reason: &str) -> Result<usize, String> {
    let Some(best_rank) = candidates.iter().map(|c| backend_rank(c.backend)).min() else {
        return Err(format!("no Vulkan/DX12 adapter matches {reason}"));
    };
    let mut preferred = candidates
        .iter()
        .filter(|c| backend_rank(c.backend) == best_rank);
    let candidate = preferred
        .next()
        .ok_or_else(|| format!("no Vulkan/DX12 adapter matches {reason}"))?;
    if preferred.next().is_some() {
        return Err(format!(
            "ambiguous wgpu adapters for {reason}; refusing to guess"
        ));
    }
    Ok(candidate.index)
}

/// Select by libaji's stable PCI domain/bus/device id where both APIs expose it. Wgpu's DX12
/// backend can report the same PCI address for identical cards, so duplicate addresses within one
/// backend are treated as ambiguous. If PCI identity is unavailable (e.g. a DirectML LUID), fall
/// back to the GPU name only when it selects exactly one adapter on the preferred backend.
fn select_adapter(
    candidates: &[AdapterCandidate],
    gpu_name: Option<&str>,
    device_id: Option<u64>,
) -> Result<usize, String> {
    if candidates.is_empty() {
        return Err("no Vulkan/DX12 hardware adapters are available".into());
    }

    if let Some(id) = device_id {
        if let Some(location) = libaji_pci_location(id) {
            let hits: Vec<_> = candidates
                .iter()
                .filter(|c| c.pci == Some(location))
                .collect();
            if !hits.is_empty() {
                let reliable: Vec<_> = hits
                    .iter()
                    .copied()
                    .filter(|candidate| {
                        candidates
                            .iter()
                            .filter(|other| {
                                other.backend == candidate.backend && other.pci == candidate.pci
                            })
                            .count()
                            == 1
                    })
                    .collect();
                if reliable.is_empty() {
                    return Err(format!(
                        "wgpu reports an ambiguous PCI location for libaji device {id:#018x}; \
                         refusing to select a possibly different GPU"
                    ));
                }
                return choose_preferred(&reliable, &format!("libaji PCI location {location:?}"));
            }
            if candidates.iter().any(|candidate| candidate.pci.is_some()) {
                return Err(format!(
                    "wgpu PCI addresses do not match libaji device {id:#018x}; \
                     refusing to select a possibly different GPU"
                ));
            }
        }
    }

    if let Some(name) = gpu_name.filter(|n| !n.trim().is_empty()) {
        let exact: Vec<_> = candidates
            .iter()
            .filter(|c| c.name.trim().eq_ignore_ascii_case(name.trim()))
            .collect();
        let hits = if exact.is_empty() {
            candidates
                .iter()
                .filter(|c| names_match(&c.name, name))
                .collect()
        } else {
            exact
        };
        return choose_preferred(&hits, &format!("GPU name '{name}'"));
    }

    candidates
        .iter()
        .min_by_key(|c| (backend_rank(c.backend), c.index))
        .map(|c| c.index)
        .ok_or_else(|| "no Vulkan/DX12 hardware adapters are available".into())
}

/// A per-call budget scaled to the GPU: 1/16 of VRAM, between 128 and 512 MiB (the default when
/// VRAM is unknown). The wavelet buffers coexist with the loaded model, so this stays small.
pub fn budget_for_vram(vram_bytes: u64) -> u64 {
    if vram_bytes == 0 {
        return DEFAULT_BUDGET;
    }
    (vram_bytes / 16).clamp(128 << 20, 512 << 20)
}

impl WaveletGpu {
    /// Opens a compute device on libaji's physical GPU. It first matches the stable PCI location
    /// shared by libaji and wgpu; if unavailable, it accepts a name match only when unambiguous.
    /// Software adapters are never used. With no identity (tests), it takes the preferred adapter.
    ///
    /// This fails rather than falling back to another GPU or the CPU.
    pub fn open(gpu_name: Option<&str>, device_id: Option<u64>) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapters: Vec<wgpu::Adapter> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
                .into_iter()
                .filter(|a| {
                    matches!(
                        a.get_info().device_type,
                        wgpu::DeviceType::DiscreteGpu
                            | wgpu::DeviceType::IntegratedGpu
                            | wgpu::DeviceType::VirtualGpu
                    )
                })
                .collect();
        let candidates: Vec<_> = adapters
            .iter()
            .enumerate()
            .map(|(index, adapter)| {
                let info = adapter.get_info();
                AdapterCandidate {
                    index,
                    name: info.name,
                    backend: info.backend,
                    pci: parse_pci_location(&info.device_pci_bus_id),
                }
            })
            .collect();
        let index = select_adapter(&candidates, gpu_name, device_id).map_err(|e| {
            format!(
                "{e}. On Linux containers Vulkan needs NVIDIA_DRIVER_CAPABILITIES to include \"graphics\""
            )
        })?;
        let adapter = adapters
            .into_iter()
            .nth(index)
            .ok_or_else(|| "selected wgpu adapter disappeared during enumeration".to_string())?;

        let info = adapter.get_info();
        let hw = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wavelet color fix"),
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: hw.max_storage_buffer_binding_size,
                max_buffer_size: hw.max_buffer_size,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }))
        .map_err(|e| format!("request_device on {}: {e}", info.name))?;
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            crate::progress::info(&format!("wavelet GPU error: {e}"))
        }));

        let max_buffer = hw
            .max_buffer_size
            .min(u64::from(hw.max_storage_buffer_binding_size))
            .min(MAX_BUFFER_CAP);
        let stride = PARAM_BYTES.next_multiple_of(hw.min_uniform_buffer_offset_alignment as usize);

        let ro = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wavelet layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(PARAM_BYTES as u64),
                    },
                    count: None,
                },
                ro(1),
                ro(2),
                ro(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wavelet shaders"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADER)),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            unpack: pipeline("unpack_t"),
            resize: pipeline("resize_s"),
            blur_h: pipeline("blur_h"),
            blur_v: pipeline("blur_v"),
            finish: pipeline("finish"),
            layout,
            device,
            queue,
            limits: PlanLimits { max_buffer, budget: DEFAULT_BUDGET, stride, min_core: MIN_CORE },
            max_tile: None,
            description: format!("{} ({:?}, PCI {})", info.name, info.backend, info.device_pci_bus_id),
        })
    }

    /// Per-call GPU memory budget in bytes (see [`budget_for_vram`]).
    pub fn with_budget(mut self, bytes: u64) -> Self {
        self.limits.budget = bytes;
        self
    }

    /// Smallest core tile side (default [`MIN_CORE`]); tests lower it to tile tiny images.
    pub fn with_min_core(mut self, side: usize) -> Self {
        self.limits.min_core = side.max(1);
        self
    }

    /// Caps the first tile tried (tests use it to force 2D tiling).
    pub fn with_max_tile(mut self, tile: TileSize) -> Self {
        self.max_tile = Some(tile);
        self
    }

    /// Applies the fix and returns the fixed 8-bit image.
    pub fn apply(&self, target: &[u8], t: Dim, source: &[u8], s: Dim, levels: usize) -> Result<Vec<u8>, WaveletError> {
        self.apply_reported(target, t, source, s, levels).map(|(img, _)| img)
    }

    /// [`WaveletGpu::apply`], also reporting the tile used and the retries it took.
    pub fn apply_reported(
        &self,
        target: &[u8],
        t: Dim,
        source: &[u8],
        s: Dim,
        levels: usize,
    ) -> Result<(Vec<u8>, Report), WaveletError> {
        self.apply_with_hook(target, t, source, s, levels, &mut |_| Ok(()))
    }

    /// `before_attempt` runs at the start of every attempt with its tile size; an error from it is
    /// treated like the attempt's own (tests inject simulated OOM here).
    fn apply_with_hook(
        &self,
        target: &[u8],
        t: Dim,
        source: &[u8],
        s: Dim,
        levels: usize,
        before_attempt: &mut dyn FnMut(TileSize) -> Result<(), WaveletError>,
    ) -> Result<(Vec<u8>, Report), WaveletError> {
        let g = Geometry::new(t, s, levels)?;
        if Some(target.len()) != t.checked_bytes() {
            return Err(WaveletError::BadBuffer("target"));
        }
        if Some(source.len()) != s.checked_bytes() {
            return Err(WaveletError::BadBuffer("source"));
        }
        let start = plan_tile(&g, &self.limits, self.max_tile)?;
        let min = min_tile(&g, &self.limits);
        let ((image, tiles), tile, retries) = with_retries(
            start,
            min,
            MAX_RETRIES,
            |tile| {
                before_attempt(tile)?;
                self.attempt(target, &g, source, tile)
            },
            |failed, next, n, why| {
                crate::progress::log(&format!(
                    "Wavelet Color Fix: GPU memory limit at {}x{} tiles ({why}); retry {n}/{MAX_RETRIES} with {}x{}",
                    failed.w, failed.h, next.w, next.h
                ));
            },
        )?;
        Ok((image, Report { tile, tiles, retries }))
    }

    /// One attempt at one tile size, with OOM and validation errors captured as errors. All its
    /// buffers are gone when it returns; after a failure the device is polled so they are really
    /// freed before a smaller retry.
    fn attempt(&self, target: &[u8], g: &Geometry, source: &[u8], tile: TileSize) -> Result<(Vec<u8>, usize), WaveletError> {
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.run_tiles(target, g, source, tile);
        let validation = pollster::block_on(validation_scope.pop());
        let oom = pollster::block_on(oom_scope.pop());
        let outcome = if let Some(e) = oom {
            Err(WaveletError::OutOfMemory(e.to_string()))
        } else if let Some(e) = validation {
            Err(classify_validation(&e.to_string()))
        } else {
            result
        };
        if outcome.is_err() {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
        outcome
    }

    fn run_tiles(&self, target: &[u8], g: &Geometry, source: &[u8], tile: TileSize) -> Result<(Vec<u8>, usize), WaveletError> {
        let (w, h, ch, nc, levels) = (g.t.w, g.t.h, g.t.channels, g.nc, g.levels);
        let sz = sizes(g, tile, self.limits.stride)?;
        let stride = self.limits.stride;

        use wgpu::BufferUsages as U;
        let make = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let tin = make("target tile", sz.tin, U::STORAGE | U::COPY_DST);
        let sin = make("source region", sz.sin, U::STORAGE | U::COPY_DST);
        let plane_t = make("target plane", sz.plane, U::STORAGE);
        let plane_s = make("source plane", sz.plane, U::STORAGE);
        let tmp = make("scratch plane", sz.plane, U::STORAGE);
        let out = make("output bytes", sz.out, U::STORAGE | U::COPY_SRC);
        let readback = make("readback", sz.out, U::MAP_READ | U::COPY_DST);
        let uni = make("params", sz.uni, U::UNIFORM | U::COPY_DST);
        let dummy = make("dummy", DUMMY_BYTES, U::STORAGE);

        let bind = |a: &wgpu::Buffer, b: &wgpu::Buffer, c: &wgpu::Buffer, d: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uni,
                            offset: 0,
                            size: NonZeroU64::new(PARAM_BYTES as u64),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: d.as_entire_binding() },
                ],
            })
        };
        let bg_unpack = bind(&tin, &dummy, &dummy, &plane_t);
        let bg_resize = bind(&sin, &dummy, &dummy, &plane_s);
        let bg_t_h = bind(&plane_t, &dummy, &dummy, &tmp);
        let bg_t_v = bind(&tmp, &dummy, &dummy, &plane_t);
        let bg_s_h = bind(&plane_s, &dummy, &dummy, &tmp);
        let bg_s_v = bind(&tmp, &dummy, &dummy, &plane_s);
        let bg_fin = bind(&tin, &plane_t, &plane_s, &out);

        let mut result = vec![0u8; target.len()];
        let mut stage: Vec<u8> = Vec::new();
        let cores = grid(w, h, tile);
        for core in &cores {
            let ext = expand(*core, g.halo, w, h);
            let (ew, eh) = (ext.w(), ext.h());
            let (srx0, srx1) = source_span(ext.x0, ext.x1, g.s.w, w);
            let (sry0, sry1) = source_span(ext.y0, ext.y1, g.s.h, h);
            let (srw, srh) = (srx1 - srx0, sry1 - sry0);
            let (cw, chh) = (core.w(), core.h());
            if ew > sz.ew || eh > sz.eh || srw > sz.rw || srh > sz.rh {
                return Err(WaveletError::Plan("a tile exceeds the planned buffer sizes".into()));
            }

            // Target tile (expanded), tightly packed.
            stage.clear();
            for y in ext.y0..ext.y1 {
                let a = (y * w + ext.x0) * ch;
                stage.extend_from_slice(&target[a..a + ew * ch]);
            }
            stage.resize(stage.len().next_multiple_of(4), 0);
            self.queue.write_buffer(&tin, 0, &stage);

            // Only the source pixels this tile's box-resize reads, color channels only.
            stage.clear();
            for y in sry0..sry1 {
                for x in srx0..srx1 {
                    let a = (y * g.s.w + x) * g.s.channels;
                    stage.extend_from_slice(&source[a..a + nc]);
                }
            }
            stage.resize(stage.len().next_multiple_of(4), 0);
            self.queue.write_buffer(&sin, 0, &stage);

            let out_total = cw * chh * ch;
            let out_words = out_total.div_ceil(4);
            let params = |radius: usize| -> Result<[u32; PARAM_WORDS], WaveletError> {
                Ok([
                    u32_of(ew)?,
                    u32_of(eh)?,
                    u32_of(ch)?,
                    u32_of(nc)?,
                    u32_of(radius)?,
                    u32_of(ext.x0)?,
                    u32_of(ext.y0)?,
                    u32_of(w)?,
                    u32_of(h)?,
                    u32_of(g.s.w)?,
                    u32_of(g.s.h)?,
                    u32_of(srx0)?,
                    u32_of(sry0)?,
                    u32_of(srw)?,
                    u32_of(core.x0)?,
                    u32_of(core.y0)?,
                    u32_of(cw)?,
                    u32_of(chh)?,
                    u32_of(out_words)?,
                    0,
                ])
            };
            let n_planes = u32_of(nc * ew * eh)?;
            let mut passes: Vec<(&wgpu::ComputePipeline, &wgpu::BindGroup, u32, [u32; PARAM_WORDS])> = vec![
                (&self.unpack, &bg_unpack, n_planes, params(0)?),
                (&self.resize, &bg_resize, n_planes, params(0)?),
            ];
            for i in 0..levels {
                let r = 1usize << i;
                passes.push((&self.blur_h, &bg_t_h, n_planes, params(r)?));
                passes.push((&self.blur_v, &bg_t_v, n_planes, params(r)?));
                passes.push((&self.blur_h, &bg_s_h, n_planes, params(r)?));
                passes.push((&self.blur_v, &bg_s_v, n_planes, params(r)?));
            }
            passes.push((&self.finish, &bg_fin, u32_of(out_words)?, params(0)?));

            let mut pb = vec![0u8; passes.len() * stride];
            for (k, (_, _, _, pr)) in passes.iter().enumerate() {
                for (j, v) in pr.iter().enumerate() {
                    pb[k * stride + j * 4..][..4].copy_from_slice(&v.to_ne_bytes());
                }
            }
            self.queue.write_buffer(&uni, 0, &pb);

            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                for (k, (pipe, bg, threads, _)) in passes.iter().enumerate() {
                    let groups = threads.div_ceil(256).max(1);
                    let gx = groups.min(65535);
                    let gy = groups.div_ceil(gx);
                    if gy > 65535 {
                        return Err(WaveletError::TooLarge("dispatch exceeds the workgroup limit"));
                    }
                    cp.set_pipeline(pipe);
                    cp.set_bind_group(0, *bg, &[u32_of(k * stride)?]);
                    cp.dispatch_workgroups(gx, gy, 1);
                }
            }
            let copy_len = (out_words * 4) as u64;
            enc.copy_buffer_to_buffer(&out, 0, &readback, 0, copy_len);
            self.queue.submit([enc.finish()]);

            let slice = readback.slice(..copy_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(gpu("poll"))?;
            rx.recv().map_err(gpu("map callback"))?.map_err(gpu("map"))?;
            {
                let data = slice.get_mapped_range().map_err(gpu("mapped range"))?;
                let row = cw * ch;
                for oy in 0..chh {
                    let dst = ((core.y0 + oy) * w + core.x0) * ch;
                    result[dst..dst + row].copy_from_slice(&data[oy * row..(oy + 1) * row]);
                }
            }
            readback.unmap();
        }
        Ok((result, cores.len()))
    }
}

// ---------------------------------------------------------------------------
// Pipeline entry point and error reporting
// ---------------------------------------------------------------------------

/// Where wavelet failures are logged, from an environment lookup (injected for tests):
/// `MANGAJANAI_ERROR_LOG` if set; else Windows `%LOCALAPPDATA%\MangaJaNaiCLI\error.log`; else
/// `$XDG_STATE_HOME/mangajanai/error.log` or `~/.local/state/mangajanai/error.log`; else a file in
/// the temp directory.
fn error_log_path_from(get: &dyn Fn(&str) -> Option<OsString>, windows: bool, temp: &Path) -> PathBuf {
    let non_empty = |k: &str| get(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(p) = non_empty("MANGAJANAI_ERROR_LOG") {
        return p;
    }
    if windows {
        if let Some(d) = non_empty("LOCALAPPDATA") {
            return d.join("MangaJaNaiCLI").join("error.log");
        }
    } else if let Some(d) = non_empty("XDG_STATE_HOME") {
        return d.join("mangajanai").join("error.log");
    } else if let Some(d) = non_empty("HOME") {
        return d.join(".local").join("state").join("mangajanai").join("error.log");
    }
    temp.join("mangajanai-error.log")
}

fn error_log_path() -> PathBuf {
    error_log_path_from(&|k| std::env::var_os(k), cfg!(windows), &std::env::temp_dir())
}

fn append_log(path: &Path, msg: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "[unix {secs}] {msg}")
}

/// Final failure: the progress line (as before), a plain warning on stderr so it shows in normal
/// CLI output, and a log file in a user-writable place (temp dir if that fails).
fn report_failure(msg: &str) {
    let mut path = error_log_path();
    if let Err(first) = append_log(&path, msg) {
        let fallback = std::env::temp_dir().join("mangajanai-error.log");
        match append_log(&fallback, msg) {
            Ok(()) => path = fallback,
            Err(e) => {
                crate::progress::info(msg);
                eprintln!("warning: {msg}");
                eprintln!("warning: could not write the error log ({}: {first}; {}: {e})", path.display(), fallback.display());
                return;
            }
        }
    }
    crate::progress::info(msg);
    eprintln!("warning: {msg} (logged to {})", path.display());
}

/// True if the model's output colors are already right (the fix is skipped).
pub fn is_disabled_for(model_file_path: &str) -> bool {
    let model = model_file_path.to_ascii_lowercase();
    WAVELET_DISABLED_MODELS.iter().any(|m| model.contains(m))
}

/// Pipeline entry point for color images. `open_gpu` is only called when the fix will actually run.
///
/// There is no CPU path: if the GPU can't be opened or the run fails (after its memory retries),
/// the failure is reported (progress line, stderr, log file) and the un-fixed image is returned.
pub fn maybe_apply_wavelet_color_fix<'a>(
    open_gpu: impl FnOnce() -> Result<&'a WaveletGpu, String>,
    image: Vec<u8>,
    image_dim: Dim,
    original: &[u8],
    original_dim: Dim,
    model_file_path: Option<&str>,
    levels: usize,
) -> Vec<u8> {
    apply_or_report(open_gpu, image, image_dim, original, original_dim, model_file_path, levels, &mut report_failure)
}

fn apply_or_report<'a>(
    open_gpu: impl FnOnce() -> Result<&'a WaveletGpu, String>,
    image: Vec<u8>,
    image_dim: Dim,
    original: &[u8],
    original_dim: Dim,
    model_file_path: Option<&str>,
    levels: usize,
    on_failure: &mut dyn FnMut(&str),
) -> Vec<u8> {
    if let Some(p) = model_file_path
        && is_disabled_for(p)
    {
        crate::progress::log(&format!("Wavelet Color Fix disabled for model: {p}"));
        return image;
    }
    let outcome = open_gpu()
        .map_err(|e| format!("GPU unavailable: {e}"))
        .and_then(|g| {
            g.apply_reported(&image, image_dim, original, original_dim, levels)
                .map_err(|e| e.to_string())
        });
    match outcome {
        Ok((fixed, report)) => {
            crate::progress::log("Applied Wavelet Color Fix (GPU)");
            if report.tiles > 1 || report.retries > 0 {
                crate::progress::log(&format!(
                    "Wavelet Color Fix: {} tile(s) of {}x{}, {} memory retries",
                    report.tiles, report.tile.w, report.tile.h, report.retries
                ));
            }
            fixed
        }
        Err(e) => {
            on_failure(&format!("Failed to apply Wavelet Color Fix: {e}"));
            image
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Tests without `#[ignore]` need no GPU. The ignored ones need a real one:
/// `cargo test wavelet_color_fix::tests -- --ignored --nocapture`.
/// The CPU reference below only checks the shaders; it is not compiled into the program.
#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    // ---- planning, grid and retry logic (no GPU) ---------------------------------------------

    fn geo(t: (usize, usize, usize), s: (usize, usize, usize), levels: usize) -> Result<Geometry, WaveletError> {
        Geometry::new(Dim::new(t.0, t.1, t.2), Dim::new(s.0, s.1, s.2), levels)
    }

    fn lim(budget: u64, max_buffer: u64) -> PlanLimits {
        PlanLimits { max_buffer, budget, stride: 256, min_core: MIN_CORE }
    }

    #[test]
    fn small_image_is_one_tile() {
        let g = geo((300, 200, 3), (100, 70, 3), 5).unwrap();
        let t = plan_tile(&g, &lim(192 << 20, 1 << 30), None).unwrap();
        assert_eq!(t, TileSize { w: 300, h: 200 });
    }

    #[test]
    fn budget_shrinks_the_tile_and_counts_every_buffer() {
        let g = geo((8192, 8192, 4), (2048, 2048, 3), 5).unwrap();
        let l = lim(192 << 20, 1 << 30);
        let t = plan_tile(&g, &l, None).unwrap();
        assert!(t.w < 8192 && t.h < 8192, "needs 2D tiling: {t:?}");
        let s = sizes(&g, t, l.stride).unwrap();
        assert!(s.total <= l.budget, "{} > {}", s.total, l.budget);
        // total really includes source region, tile, 3 planes, output + readback, params, dummy
        assert_eq!(s.total, 3 * s.plane + s.tin + s.sin + 2 * s.out + s.uni + DUMMY_BYTES);
    }

    #[test]
    fn buffer_limit_alone_forces_smaller_tiles() {
        let g = geo((6000, 6000, 3), (1500, 1500, 3), 5).unwrap();
        let l = lim(1 << 40, 1 << 20);
        let t = plan_tile(&g, &l, None).unwrap();
        let s = sizes(&g, t, l.stride).unwrap();
        assert!(s.largest <= l.max_buffer);
        assert!(t.w < 6000 || t.h < 6000);
    }

    #[test]
    fn very_wide_image_is_tiled_across_the_width() {
        let g = geo((60_000, 40, 3), (15_000, 10, 3), 5).unwrap();
        let l = lim(8 << 20, 1 << 30);
        let t = plan_tile(&g, &l, None).unwrap();
        assert!(t.w < 60_000, "{t:?}");
        assert_eq!(t.h, 40);
        assert!(sizes(&g, t, l.stride).unwrap().total <= l.budget);
    }

    #[test]
    fn an_impossible_budget_is_an_error_never_an_oversized_tile() {
        let g = geo((5000, 5000, 3), (1250, 1250, 3), 5).unwrap();
        match plan_tile(&g, &lim(1024, 1 << 30), None) {
            Err(WaveletError::Plan(m)) => assert!(m.contains("minimum tile"), "{m}"),
            other => panic!("{other:?}"),
        }
        // whatever the budget, a returned tile always fits it
        for budget in [1u64 << 10, 1 << 16, 1 << 20, 5 << 20, 50 << 20, 400 << 20] {
            let l = lim(budget, 1 << 30);
            match plan_tile(&g, &l, None) {
                Ok(t) => assert!(sizes(&g, t, l.stride).unwrap().total <= budget, "budget {budget}"),
                Err(WaveletError::Plan(_)) => {}
                Err(e) => panic!("{e}"),
            }
        }
    }

    #[test]
    fn the_minimum_tile_is_not_clamped_up_past_the_budget() {
        // Old behaviour: clamp(min_rows, ..) picked min_rows even when the budget was smaller.
        let g = geo((20_000, 20_000, 4), (5000, 5000, 3), 5).unwrap();
        let l = lim(100 << 10, 1 << 30);
        assert!(matches!(plan_tile(&g, &l, None), Err(WaveletError::Plan(_))));
    }

    #[test]
    fn size_arithmetic_overflow_is_rejected_before_allocating() {
        assert!(matches!(geo((usize::MAX / 2, 4, 3), (1, 1, 3), 5), Err(WaveletError::TooLarge(_))));
        assert!(matches!(geo((4, 4, 3), (usize::MAX / 2, 4, 3), 5), Err(WaveletError::TooLarge(_))));
        assert!(matches!(geo((70_000, 70_000, 3), (70_000, 70_000, 3), 5), Err(WaveletError::TooLarge(_))), "u32 product");
        assert!(matches!(geo((4, 4, 3), (4, 4, 3), 17), Err(WaveletError::TooLarge(_))));
        assert!(matches!(geo((0, 4, 3), (4, 4, 3), 5), Err(WaveletError::EmptyImage)));
        assert!(matches!(geo((4, 4, 3), (4, 4, 2), 5), Err(WaveletError::ChannelMismatch { .. })));
        // an absurd tile size can't overflow the planner either
        let g = geo((4, 4, 3), (4, 4, 3), 5).unwrap();
        assert!(sizes(&g, TileSize { w: usize::MAX, h: usize::MAX }, 256).is_err());
    }

    #[test]
    fn cores_partition_the_image_and_halos_clamp_at_real_edges() {
        for (w, h, tile) in [(61, 47, (16, 16)), (37, 83, (20, 13)), (5, 5, (64, 64)), (1, 1, (4, 4)), (100, 3, (7, 2))] {
            let tile = TileSize { w: tile.0, h: tile.1 };
            let cores = grid(w, h, tile);
            let mut seen = vec![0u8; w * h];
            for c in &cores {
                assert!(c.x1 <= w && c.y1 <= h && c.w() >= 1 && c.h() >= 1 && c.w() <= tile.w && c.h() <= tile.h);
                for y in c.y0..c.y1 {
                    for x in c.x0..c.x1 {
                        seen[y * w + x] += 1;
                    }
                }
                let e = expand(*c, 7, w, h);
                assert_eq!(e.x0, c.x0.saturating_sub(7));
                assert_eq!(e.y0, c.y0.saturating_sub(7));
                assert_eq!(e.x1, (c.x1 + 7).min(w));
                assert_eq!(e.y1, (c.y1 + 7).min(h));
                // away from a real edge the halo is the full 7
                if c.x0 >= 7 {
                    assert_eq!(c.x0 - e.x0, 7);
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{w}x{h} {tile:?}");
        }
    }

    #[test]
    fn source_span_covers_exactly_what_the_resize_reads() {
        for (s, d) in [(13usize, 61usize), (97, 61), (61, 61), (1, 7), (7, 1), (64, 47)] {
            for (lo, hi) in [(0, d), (0, d.min(5)), (d / 3, d - d / 3), (d - 1, d)] {
                if lo >= hi {
                    continue;
                }
                let (a, b) = source_span(lo, hi, s, d);
                assert!(a < b && b <= s);
                let bound = ((hi - lo) * s).div_ceil(d) + 1;
                assert!(b - a <= bound.min(s), "span {} > bound {bound}", b - a);
                for x in lo..hi {
                    let (xa, xb) = source_span(x, x + 1, s, d);
                    assert!(a <= xa && xb <= b, "pixel {x} reads {xa}..{xb}, span {a}..{b}");
                }
            }
        }
    }

    #[test]
    fn retries_halve_the_tile_until_it_fits() {
        let min = TileSize { w: 8, h: 8 };
        let tried = RefCell::new(Vec::new());
        let retry_log = RefCell::new(Vec::new());
        let (v, tile, retries) = with_retries(
            TileSize { w: 400, h: 300 },
            min,
            MAX_RETRIES,
            |t| {
                tried.borrow_mut().push(t);
                if t.w * t.h > 10_000 { Err(WaveletError::OutOfMemory("simulated".into())) } else { Ok("done") }
            },
            |from, to, n, why| retry_log.borrow_mut().push((from, to, n, why.to_string())),
        )
        .unwrap();
        assert_eq!(v, "done");
        assert!(tile.w * tile.h <= 10_000);
        assert_eq!(retries, tried.borrow().len() - 1);
        assert_eq!(retry_log.borrow().len(), retries);
        // each retry at most halves the area of the previous try
        for pair in tried.borrow().windows(2) {
            assert!(pair[1].w * pair[1].h < pair[0].w * pair[0].h);
        }
        assert!(retry_log.borrow().iter().all(|(_, _, _, why)| why == "simulated"));
    }

    #[test]
    fn retries_stop_at_the_minimum_with_a_clear_error() {
        let min = TileSize { w: 8, h: 8 };
        let attempts = Cell::new(0);
        let r = with_retries(
            TileSize { w: 64, h: 64 },
            min,
            MAX_RETRIES,
            |_| -> Result<(), _> {
                attempts.set(attempts.get() + 1);
                Err(WaveletError::OutOfMemory("always".into()))
            },
            |_, _, _, _| {},
        );
        match r {
            Err(WaveletError::OutOfMemory(m)) => {
                assert!(m.contains("gave up at 8x8 tiles"), "{m}");
                assert!(m.contains("retries"), "{m}");
            }
            other => panic!("{other:?}"),
        }
        assert!(attempts.get() >= 2 && attempts.get() <= MAX_RETRIES + 1);
        // and the retry budget caps it even when the minimum is far away
        attempts.set(0);
        let r = with_retries(
            TileSize { w: 1 << 20, h: 1 << 20 },
            TileSize { w: 1, h: 1 },
            3,
            |_| -> Result<(), _> {
                attempts.set(attempts.get() + 1);
                Err(WaveletError::OutOfMemory("always".into()))
            },
            |_, _, _, _| {},
        );
        assert!(r.is_err());
        assert_eq!(attempts.get(), 4);
    }

    #[test]
    fn only_memory_and_buffer_size_failures_are_retried() {
        let min = TileSize { w: 8, h: 8 };
        for err in [
            WaveletError::Gpu("device lost".into()),
            WaveletError::Gpu("validation: shader".into()),
            WaveletError::BadBuffer("target"),
            WaveletError::Plan("x".into()),
            WaveletError::TooLarge("x"),
        ] {
            let attempts = Cell::new(0);
            let mut err = Some(err);
            let r = with_retries(
                TileSize { w: 64, h: 64 },
                min,
                MAX_RETRIES,
                |_| -> Result<(), _> {
                    attempts.set(attempts.get() + 1);
                    Err(err.take().unwrap())
                },
                |_, _, _, _| panic!("must not retry"),
            );
            assert!(r.is_err());
            assert_eq!(attempts.get(), 1);
        }
    }

    #[test]
    fn validation_errors_are_classified() {
        for m in [
            "Buffer size 5000000000 is greater than the maximum buffer size (2147483648)",
            "Binding size 3000000000 of Buffer is larger than the maximum storage buffer binding size",
        ] {
            assert!(matches!(classify_validation(m), WaveletError::OutOfMemory(_)), "{m}");
        }
        for m in ["Shader entry point 'blur_h' is invalid", "Bind group 0 is missing binding 3", "device lost"] {
            assert!(matches!(classify_validation(m), WaveletError::Gpu(_)), "{m}");
        }
    }

    #[test]
    fn budget_follows_vram() {
        assert_eq!(budget_for_vram(0), DEFAULT_BUDGET);
        assert_eq!(budget_for_vram(1 << 30), 128 << 20);
        assert_eq!(budget_for_vram(8 << 30), 512 << 20);
        assert_eq!(budget_for_vram(100 << 30), 512 << 20);
    }

    #[test]
    fn error_log_goes_to_a_user_writable_place() {
        let none = |_: &str| -> Option<OsString> { None };
        let temp = Path::new("/tmp");
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| OsString::from(*v))
        };
        assert_eq!(error_log_path_from(&none, false, temp), PathBuf::from("/tmp/mangajanai-error.log"));
        assert_eq!(
            error_log_path_from(&env(&[("HOME", "/home/u")]), false, temp),
            PathBuf::from("/home/u/.local/state/mangajanai/error.log")
        );
        assert_eq!(
            error_log_path_from(&env(&[("HOME", "/home/u"), ("XDG_STATE_HOME", "/s")]), false, temp),
            PathBuf::from("/s/mangajanai/error.log")
        );
        assert_eq!(
            error_log_path_from(&env(&[("LOCALAPPDATA", "C:/L")]), true, temp),
            PathBuf::from("C:/L").join("MangaJaNaiCLI").join("error.log")
        );
        assert_eq!(
            error_log_path_from(&env(&[("MANGAJANAI_ERROR_LOG", "/x/e.log"), ("HOME", "/h")]), false, temp),
            PathBuf::from("/x/e.log")
        );
        assert_ne!(error_log_path(), PathBuf::from("/workspace/error.log"));
    }

    // ---- wrapper: enabled vs disabled path ---------------------------------------------------

    fn pattern(w: usize, h: usize, ch: usize) -> Vec<u8> {
        (0..w * h * ch).map(|i| ((i * 37 + (i / w) * 11) % 251) as u8).collect()
    }

    #[test]
    fn disabled_model_returns_the_exact_bytes_and_never_opens_the_gpu() {
        let target = pattern(17, 9, 3);
        let source = pattern(4, 3, 3);
        let opened = Cell::new(false);
        let failures = RefCell::new(Vec::new());
        for model in [
            r"C:\models\SCUNET_COLOR_REAL_PSNR.onnx",
            "/m/scunet_color_real_psnr.onnx",
        ] {
            let out = apply_or_report(
                || {
                    opened.set(true);
                    Err("the GPU must not be opened for a disabled model".into())
                },
                target.clone(),
                Dim::new(17, 9, 3),
                &source,
                Dim::new(4, 3, 3),
                Some(model),
                5,
                &mut |m| failures.borrow_mut().push(m.to_string()),
            );
            assert_eq!(out, target, "{model}");
        }
        assert!(!opened.get());
        assert!(failures.borrow().is_empty());
    }

    #[test]
    fn enabled_model_without_a_gpu_returns_the_original_and_reports() {
        // No CPU fallback: an unavailable GPU leaves the image untouched and says so.
        let target = pattern(17, 9, 3);
        let source = pattern(4, 3, 3);
        let failures = RefCell::new(Vec::new());
        let out = apply_or_report(
            || Err("no adapter".into()),
            target.clone(),
            Dim::new(17, 9, 3),
            &source,
            Dim::new(4, 3, 3),
            Some("2x_color.onnx"),
            5,
            &mut |m| failures.borrow_mut().push(m.to_string()),
        );
        assert_eq!(out, target);
        let f = failures.borrow();
        assert_eq!(f.len(), 1);
        assert!(f[0].contains("GPU unavailable: no adapter"), "{}", f[0]);
    }

    #[test]
    fn disabled_model_stem_is_case_insensitive() {
        assert!(is_disabled_for(r"C:\models\SCUNET_COLOR_REAL_PSNR.onnx"));
        assert!(!is_disabled_for("2x_color.onnx"));
    }

    fn adapter_candidate(
        index: usize,
        name: &str,
        backend: wgpu::Backend,
        pci: &str,
    ) -> AdapterCandidate {
        AdapterCandidate {
            index,
            name: name.into(),
            backend,
            pci: parse_pci_location(pci),
        }
    }

    fn libaji_pci_id(domain: u32, bus: u8, device: u8) -> u64 {
        (1 << 63) | (u64::from(domain) << 32) | (u64::from(bus) << 8) | u64::from(device)
    }

    #[test]
    fn pci_location_selects_the_right_identically_named_gpu() {
        let candidates = [
            adapter_candidate(
                0,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:01:00.0",
            ),
            adapter_candidate(
                1,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:08:00.0",
            ),
        ];
        let id = libaji_pci_id(0, 8, 0);
        assert_eq!(
            select_adapter(&candidates, Some("NVIDIA GeForce GTX 1080"), Some(id)).unwrap(),
            1
        );
    }

    #[test]
    fn duplicate_pci_reports_from_one_backend_fail_closed() {
        let candidates = [
            adapter_candidate(
                0,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:01:00.0",
            ),
            adapter_candidate(
                1,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:01:00.0",
            ),
        ];
        let id = libaji_pci_id(0, 1, 0);
        let error =
            select_adapter(&candidates, Some("NVIDIA GeForce GTX 1080"), Some(id)).unwrap_err();
        assert!(error.contains("ambiguous PCI"), "{error}");
    }

    #[test]
    fn mismatched_pci_addresses_do_not_fall_back_to_a_name_match() {
        let candidates = [
            adapter_candidate(
                0,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:01:00.0",
            ),
            adapter_candidate(
                1,
                "NVIDIA GeForce GTX 1080",
                wgpu::Backend::Dx12,
                "0000:02:00.0",
            ),
        ];
        let id = libaji_pci_id(0, 8, 0);
        let error =
            select_adapter(&candidates, Some("NVIDIA GeForce GTX 1080"), Some(id)).unwrap_err();
        assert!(error.contains("PCI addresses do not match"), "{error}");
    }

    #[test]
    fn name_fallback_rejects_multiple_same_backend_matches() {
        let candidates = [
            adapter_candidate(0, "NVIDIA GeForce GTX 1080", wgpu::Backend::Dx12, ""),
            adapter_candidate(1, "NVIDIA GeForce GTX 1080", wgpu::Backend::Dx12, ""),
        ];
        let error =
            select_adapter(&candidates, Some("NVIDIA GeForce GTX 1080"), Some(0x1234)).unwrap_err();
        assert!(error.contains("ambiguous"), "{error}");
    }

    // ---- GPU tests -----------------------------------------------------------------------------

    fn open() -> WaveletGpu {
        WaveletGpu::open(None, None).expect("these tests need a Vulkan/DX12 GPU")
    }

    fn reference(t: &[u8], td: Dim, s: &[u8], sd: Dim, levels: usize) -> Vec<u8> {
        let (w, h, ch) = (td.w, td.h, td.channels);
        let mut out = t.to_vec();
        for c in 0..ch.min(3) {
            let mut sp = vec![0f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    let (lox, hix, loy, hiy) = (x * sd.w, (x + 1) * sd.w, y * sd.h, (y + 1) * sd.h);
                    let mut acc = 0f64;
                    for jy in loy / h..((hiy + h - 1) / h).min(sd.h) {
                        let wy = ((jy + 1) * h).min(hiy) - (jy * h).max(loy);
                        for jx in lox / w..((hix + w - 1) / w).min(sd.w) {
                            let wx = ((jx + 1) * w).min(hix) - (jx * w).max(lox);
                            acc += (wx * wy) as f64 * s[(jy * sd.w + jx) * sd.channels + c] as f64;
                        }
                    }
                    sp[y * w + x] = acc / (sd.w * sd.h) as f64 / 255.0;
                }
            }
            let tp: Vec<f64> = (0..w * h).map(|i| t[i * ch + c] as f64 / 255.0).collect();
            let low = |p: &[f64]| {
                let mut cur = p.to_vec();
                for l in 0..levels {
                    let r = 1usize << l;
                    let mut tmp = cur.clone();
                    for y in 0..h {
                        for x in 0..w {
                            tmp[y * w + x] = 0.25 * cur[y * w + x.saturating_sub(r)]
                                + 0.5 * cur[y * w + x]
                                + 0.25 * cur[y * w + (x + r).min(w - 1)];
                        }
                    }
                    for y in 0..h {
                        for x in 0..w {
                            cur[y * w + x] = 0.25 * tmp[y.saturating_sub(r) * w + x]
                                + 0.5 * tmp[y * w + x]
                                + 0.25 * tmp[(y + r).min(h - 1) * w + x];
                        }
                    }
                }
                cur
            };
            let (tl, sl) = (low(&tp), low(&sp));
            for i in 0..w * h {
                out[i * ch + c] = ((tp[i] - tl[i] + sl[i]).clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            }
        }
        out
    }

    fn close(a: &[u8], b: &[u8]) {
        assert_eq!(a.len(), b.len());
        let worst = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
        assert!(worst <= 1, "max byte difference {worst}");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn matches_reference_rgb_and_rgba() {
        let gpu = open();
        for ch in [3, 4] {
            let (td, sd) = (Dim::new(61, 47, ch), Dim::new(13, 11, 3));
            let (t, s) = (pattern(61, 47, ch), pattern(13, 11, 3));
            close(&gpu.apply(&t, td, &s, sd, 5).unwrap(), &reference(&t, td, &s, sd, 5));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn source_larger_and_smaller_than_target() {
        let gpu = open();
        for (td, sd) in [
            (Dim::new(20, 17, 3), Dim::new(53, 41, 3)),
            (Dim::new(61, 47, 3), Dim::new(7, 5, 4)),
            (Dim::new(33, 29, 4), Dim::new(33, 29, 3)),
        ] {
            let (t, s) = (pattern(td.w, td.h, td.channels), pattern(sd.w, sd.h, sd.channels));
            close(&gpu.apply(&t, td, &s, sd, 3).unwrap(), &reference(&t, td, &s, sd, 3));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn two_d_tiles_equal_the_single_pass_and_the_reference() {
        // odd sizes, edge tiles, RGB/RGBA, source larger and smaller than the target
        let cases = [
            ((61, 47, 3), (13, 11, 3), 3, (16, 16)),
            ((61, 47, 4), (97, 71, 3), 3, (20, 13)),
            ((37, 83, 3), (37, 83, 3), 2, (9, 32)),
            ((45, 31, 4), (9, 7, 4), 4, (11, 11)),
            ((29, 29, 3), (5, 5, 3), 5, (7, 29)),
        ];
        for (t, s, levels, tile) in cases {
            let (td, sd) = (Dim::new(t.0, t.1, t.2), Dim::new(s.0, s.1, s.2));
            let (tb, sb) = (pattern(t.0, t.1, t.2), pattern(s.0, s.1, s.2));
            let (single, r1) = open().apply_reported(&tb, td, &sb, sd, levels).unwrap();
            assert_eq!(r1.tiles, 1);
            let tile = TileSize { w: tile.0, h: tile.1 };
            let (tiled, r2) = open()
                .with_min_core(4)
                .with_max_tile(tile)
                .apply_reported(&tb, td, &sb, sd, levels)
                .unwrap();
            assert_eq!(r2.tiles, t.0.div_ceil(tile.w) * t.1.div_ceil(tile.h), "{t:?} {tile:?}");
            assert!(r2.tiles > 1 && r2.retries == 0);
            assert_eq!(single, tiled, "tiled differs from the single pass: {t:?} {s:?} {tile:?}");
            close(&tiled, &reference(&tb, td, &sb, sd, levels));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_small_budget_plans_real_tiles_and_stays_identical() {
        let (td, sd) = (Dim::new(40, 300, 4), Dim::new(10, 75, 3));
        let (t, s) = (pattern(40, 300, 4), pattern(10, 75, 3));
        let whole = open().apply(&t, td, &s, sd, 3).unwrap();
        let (banded, rep) = open()
            .with_min_core(8)
            .with_budget(120 << 10)
            .apply_reported(&t, td, &s, sd, 3)
            .unwrap();
        assert!(rep.tiles > 1, "{rep:?}");
        assert_eq!(whole, banded);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn simulated_oom_retries_with_smaller_tiles_and_gives_the_same_image() {
        let (td, sd) = (Dim::new(61, 47, 3), Dim::new(13, 11, 3));
        let (t, s) = (pattern(61, 47, 3), pattern(13, 11, 3));
        let expected = open().apply(&t, td, &s, sd, 3).unwrap();

        let gpu = open().with_min_core(4);
        let tried = RefCell::new(Vec::new());
        let (img, rep) = gpu
            .apply_with_hook(&t, td, &s, sd, 3, &mut |tile| {
                tried.borrow_mut().push(tile);
                if tile.w * tile.h > 24 * 24 { Err(WaveletError::OutOfMemory("simulated".into())) } else { Ok(()) }
            })
            .unwrap();
        assert!(rep.retries >= 1 && rep.tiles > 1, "{rep:?}");
        assert!(rep.tile.w * rep.tile.h <= 24 * 24);
        assert_eq!(tried.borrow().len(), rep.retries + 1);
        assert_eq!(img, expected);

        // a non-memory failure is not retried
        let attempts = Cell::new(0);
        let r = gpu.apply_with_hook(&t, td, &s, sd, 3, &mut |_| {
            attempts.set(attempts.get() + 1);
            Err(WaveletError::Gpu("device lost".into()))
        });
        assert!(matches!(r, Err(WaveletError::Gpu(_))));
        assert_eq!(attempts.get(), 1);

        // persistent OOM ends in an explicit error, not a panic or a bad image
        let r = gpu.apply_with_hook(&t, td, &s, sd, 3, &mut |_| Err(WaveletError::OutOfMemory("simulated".into())));
        match r {
            Err(WaveletError::OutOfMemory(m)) => assert!(m.contains("gave up"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    /// Deterministic images with a guaranteed non-zero correction: the target is a checkerboard
    /// around a low-frequency color, the source is a different, smooth color field.
    fn synthetic_target(w: usize, h: usize, ch: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * ch);
        for y in 0..h {
            for x in 0..w {
                let checker = (((x / 3) + (y / 3)) % 2) as u8 * 80;
                for c in 0..ch {
                    v.push(if c < 3 { 60 + checker + (c as u8) * 15 } else { 255 });
                }
            }
        }
        v
    }

    fn synthetic_source(w: usize, h: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&[(200 + (x % 5)) as u8, (130 + (y % 7)) as u8, (30 + (x + y) % 9) as u8]);
            }
        }
        v
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn wrapper_enabled_changes_the_image_and_disabled_does_not() {
        let gpu = open();
        for ch in [3usize, 4] {
            let (w, h) = (48, 40);
            let td = Dim::new(w, h, ch);
            let sd = Dim::new(12, 10, 3);
            let target = synthetic_target(w, h, ch);
            let source = synthetic_source(12, 10);
            let failures = RefCell::new(Vec::<String>::new());

            // identical inputs both times; only the model name differs
            let run = |model: &str| {
                apply_or_report(
                    || Ok(&gpu),
                    target.clone(),
                    td,
                    &source,
                    sd,
                    Some(model),
                    5,
                    &mut |m| failures.borrow_mut().push(m.to_string()),
                )
            };
            let enabled = run("2x_color.onnx");
            let disabled = run(r"C:\models\SCUNET_COLOR_REAL_PSNR.onnx");
            assert!(failures.borrow().is_empty(), "{:?}", failures.borrow());

            // disabled: byte-for-byte the unmodified upscaled image
            assert_eq!(disabled, target);

            // enabled: really corrected (many pixels differ), and equal to the CPU reference
            let changed = enabled.chunks(ch).zip(target.chunks(ch)).filter(|(a, b)| a != b).count();
            assert!(changed * 4 >= w * h, "only {changed} of {} pixels changed", w * h);
            close(&enabled, &reference(&target, td, &source, sd, 5));
            assert_ne!(enabled, disabled);
            if ch == 4 {
                assert!(enabled.chunks(4).all(|p| p[3] == 255), "alpha must be copied unchanged");
            }
        }
    }
}
