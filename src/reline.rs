//! Adapter to ReLine's upscale-only pipeline for standalone CLI `.pth` models.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use serde_json::json;
use yosh_image::decode::{self, rgba_to_luma, rgba_to_rgb};

use crate::tiles::Tile;

const PYTORCH_INDEX: &str = "https://download.pytorch.org/whl/cu124";
const PYPI_INDEX: &str = "https://pypi.org/simple";
const DEFAULT_TILE_SIZE: u32 = 800;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);
static RUNTIME: OnceLock<Result<Runtime, String>> = OnceLock::new();

#[derive(Clone)]
struct Runtime {
    worker: PathBuf,
    python: PathBuf,
    uv: PathBuf,
    requirements: PathBuf,
    packages: PathBuf,
    ready_marker: PathBuf,
    reline_version: String,
    torch_version: String,
}

#[derive(Deserialize)]
struct Manifest {
    python: String,
    uv: String,
    reline_version: String,
    torch_version: String,
}

#[derive(Deserialize)]
struct Response {
    ready: Option<bool>,
    ok: Option<bool>,
    error: Option<String>,
}

pub struct RelineWorker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    root: PathBuf,
    input_dir: PathBuf,
    output_dir: PathBuf,
    model: PathBuf,
    tile_size: u32,
    next_image: u64,
}

impl RelineWorker {
    pub fn spawn(model: &Path, tile: Tile, device_name: &str) -> Result<Self, String> {
        let cuda_uuid = crate::nvml::cuda_uuid_for_name(device_name)?;
        let runtime = runtime()?;
        if !runtime.ready_marker.is_file() {
            return Err(
                "app-local ReLine packages are not installed; run a .pth upscale to install them"
                    .into(),
            );
        }
        let tile_size = tile_size(tile);
        let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("mangajanai-reline-{}-{id}", std::process::id()));
        let input_dir = root.join("input");
        let output_dir = root.join("output");
        std::fs::create_dir_all(&input_dir)
            .map_err(|e| format!("creating ReLine input folder: {e}"))?;
        std::fs::create_dir_all(&output_dir)
            .map_err(|e| format!("creating ReLine output folder: {e}"))?;
        let config_path = root.join("reline.json");
        let config = pipeline_config(model, &input_dir, &output_dir, tile_size);
        if let Err(error) = std::fs::write(
            &config_path,
            serde_json::to_vec_pretty(&config).map_err(|e| e.to_string())?,
        ) {
            let _ = std::fs::remove_dir_all(&root);
            return Err(format!("writing ReLine configuration: {error}"));
        }

        let mut child = match Command::new(&runtime.python)
            .arg(&runtime.worker)
            .arg("--config")
            .arg(&config_path)
            .arg("--device-name")
            .arg(device_name)
            .current_dir(&root)
            .env("CUDA_VISIBLE_DEVICES", cuda_uuid)
            .env("PYTHONPATH", &runtime.packages)
            .env("PYTHONNOUSERSITE", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&root);
                return Err(format!("starting ReLine's bundled Python worker: {error}"));
            }
        };
        let input = child
            .stdin
            .take()
            .ok_or("ReLine worker stdin was unavailable")?;
        let output = child
            .stdout
            .take()
            .ok_or("ReLine worker stdout was unavailable")?;
        let mut worker = Self {
            child,
            input,
            output: BufReader::new(output),
            root,
            input_dir,
            output_dir,
            model: model.to_path_buf(),
            tile_size,
            next_image: 0,
        };
        match worker.read_response() {
            Ok(response) if response.ready == Some(true) => Ok(worker),
            Ok(response) => {
                let error = response
                    .error
                    .unwrap_or_else(|| "worker did not become ready".into());
                Err(format!(
                    "ReLine could not load the .pth model on the selected GPU: {error}"
                ))
            }
            Err(error) => Err(format!("ReLine worker failed to initialize: {error}")),
        }
    }

    pub fn matches(&self, model: &Path, tile: Tile) -> bool {
        self.model == model && self.tile_size == tile_size(tile)
    }

    pub fn upscale(
        &mut self,
        width: u32,
        height: u32,
        channels: u8,
        pixels: &[u8],
    ) -> Result<(Vec<u8>, u32), String> {
        if channels != 1 && channels != 3 {
            return Err(format!(
                "ReLine expects grayscale or RGB input, got {channels} channels"
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels as usize))
            .ok_or("input image is too large for ReLine")?;
        if width == 0 || height == 0 || expected != pixels.len() {
            return Err("invalid image buffer for ReLine".into());
        }

        self.clear_images()?;
        self.next_image += 1;
        let name = format!("page-{:08}", self.next_image);
        let input_path = self.input_dir.join(format!("{name}.png"));
        let output_path = self.output_dir.join(format!("{name}.png"));
        let result = (|| {
            write_png(&input_path, width, height, channels, pixels)?;
            self.input
                .write_all(b"{\"op\":\"run\"}\n")
                .map_err(|e| format!("sending image to ReLine: {e}"))?;
            self.input
                .flush()
                .map_err(|e| format!("sending image to ReLine: {e}"))?;
            let response = self.read_response()?;
            if response.ok != Some(true) {
                return Err(response
                    .error
                    .unwrap_or_else(|| "ReLine failed to upscale the image".into()));
            }
            let bytes = std::fs::read(&output_path)
                .map_err(|e| format!("ReLine did not write {}: {e}", output_path.display()))?;
            let image = decode::decode(&bytes)?;
            let (out_channels, output) = if channels == 1 {
                if image.channels == 1 {
                    (1, image.pixels)
                } else {
                    (1, rgba_to_luma(&image.pixels))
                }
            } else if image.channels == 1 {
                (3, image.pixels.iter().flat_map(|&v| [v, v, v]).collect())
            } else {
                (3, rgba_to_rgb(&image.pixels))
            };
            if out_channels != channels {
                return Err("ReLine returned an unexpected channel count".into());
            }
            if image.w % width != 0 || image.h % height != 0 {
                return Err(format!(
                    "ReLine output size {}x{} is not an integer scale of {width}x{height}",
                    image.w, image.h
                ));
            }
            let scale_x = image.w / width;
            let scale_y = image.h / height;
            if scale_x == 0 || scale_x != scale_y {
                return Err(format!(
                    "ReLine returned inconsistent image scale: {}x{} from {width}x{height}",
                    image.w, image.h
                ));
            }
            Ok((output, scale_x))
        })();
        let cleanup = self.clear_images();
        match (result, cleanup) {
            (Ok(output), Ok(())) => Ok(output),
            (Err(error), Ok(())) => Err(error),
            (Ok(_), Err(error)) => Err(format!(
                "ReLine image completed but temporary files could not be removed: {error}"
            )),
            (Err(error), Err(cleanup)) => Err(format!(
                "{error}; additionally failed to remove ReLine temporary files: {cleanup}"
            )),
        }
    }

    fn clear_images(&self) -> Result<(), String> {
        for dir in [&self.input_dir, &self.output_dir] {
            for entry in std::fs::read_dir(dir)
                .map_err(|e| format!("reading ReLine temporary folder: {e}"))?
            {
                let path = entry
                    .map_err(|e| format!("reading ReLine temporary folder: {e}"))?
                    .path();
                if path.is_file() {
                    std::fs::remove_file(&path)
                        .map_err(|e| format!("removing {}: {e}", path.display()))?;
                } else {
                    return Err(format!(
                        "unexpected directory in ReLine temporary folder: {}",
                        path.display()
                    ));
                }
            }
        }
        Ok(())
    }

    fn read_response(&mut self) -> Result<Response, String> {
        let mut line = String::new();
        let count = self
            .output
            .read_line(&mut line)
            .map_err(|e| format!("reading ReLine response: {e}"))?;
        if count == 0 {
            let status = self
                .child
                .try_wait()
                .ok()
                .flatten()
                .map(|s| s.to_string())
                .unwrap_or_else(|| "still running".into());
            return Err(format!(
                "ReLine worker closed its protocol stream ({status})"
            ));
        }
        serde_json::from_str(&line).map_err(|e| format!("invalid ReLine worker response: {e}"))
    }
}

impl Drop for RelineWorker {
    fn drop(&mut self) {
        let _ = self.input.write_all(b"{\"op\":\"shutdown\"}\n");
        let _ = self.input.flush();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn tile_size(tile: Tile) -> u32 {
    match tile {
        Tile::Auto => DEFAULT_TILE_SIZE,
        Tile::Fixed(width, height) => width.min(height),
    }
}

fn pipeline_config(model: &Path, input: &Path, output: &Path, tile_size: u32) -> serde_json::Value {
    json!([
        {
            "type": "folder_reader",
            "options": {
                "path": input,
                "recursive": false,
                "mode": "dynamic"
            }
        },
        {
            "type": "upscale",
            "options": {
                "model": model,
                "dtype": "F32",
                "tiler": "exact",
                "exact_tiler_size": tile_size,
                "allow_cpu_upscale": false
            }
        },
        {
            "type": "folder_writer",
            "options": {
                "path": output,
                "format": "png"
            }
        }
    ])
}

fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    channels: u8,
    pixels: &[u8],
) -> Result<(), String> {
    let file =
        std::fs::File::create(path).map_err(|e| format!("creating ReLine input PNG: {e}"))?;
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(if channels == 1 {
        png::ColorType::Grayscale
    } else {
        png::ColorType::Rgb
    });
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("writing ReLine input PNG: {e}"))?;
    writer
        .write_image_data(pixels)
        .map_err(|e| format!("writing ReLine input PNG: {e}"))
}

fn runtime() -> Result<Runtime, String> {
    RUNTIME.get_or_init(initialize_runtime).clone()
}

pub(crate) fn ensure_for_cli() -> Result<(), String> {
    install_packages(&runtime()?)
}

fn initialize_runtime() -> Result<Runtime, String> {
    let root = runtime_root()?;
    let manifest_path = root.join("runtime.json");
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| {
            format!(
                "reading bundled ReLine runtime manifest {}: {e}",
                manifest_path.display()
            )
        })?)
        .map_err(|e| format!("invalid bundled ReLine runtime manifest: {e}"))?;
    let python = root.join(manifest.python);
    let uv = root.join(manifest.uv);
    let worker = root.join("reline_worker.py");
    let requirements = root.join("reline-requirements.txt");
    for (name, path) in [
        ("Python", &python),
        ("uv", &uv),
        ("worker", &worker),
        ("package pins", &requirements),
    ] {
        if !path.is_file() {
            return Err(format!(
                "bundled ReLine {name} is missing: {}",
                path.display()
            ));
        }
    }
    let support_dir = support_dir()?;
    let packages = support_dir.join(format!(
        "packages-reline-{}-torch-{}",
        manifest.reline_version, manifest.torch_version
    ));
    let ready_marker = packages.join(".mangajanai-ready");
    Ok(Runtime {
        worker,
        python,
        uv,
        requirements,
        packages,
        ready_marker,
        reline_version: manifest.reline_version,
        torch_version: manifest.torch_version,
    })
}

fn runtime_root() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os("MANGAJANAI_RELINE_RUNTIME") {
        return Ok(PathBuf::from(path));
    }
    let name = "reline-runtime";
    let packaged = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.join(name)));
    if let Some(path) = packaged
        .as_ref()
        .filter(|path| path.join("runtime.json").is_file())
    {
        return Ok(path.clone());
    }
    let development = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(name);
    if development.join("runtime.json").is_file() {
        return Ok(development);
    }
    Err(format!(
        "bundled ReLine Python runtime not found; build it with `python python/build_reline_runtime.py` (looked for {})",
        packaged.unwrap_or_else(|| PathBuf::from(name)).display()
    ))
}

fn support_dir() -> Result<PathBuf, String> {
    Ok(app_data_dir()?.join("MangaJaNaiCLI").join("reline"))
}

fn app_data_dir() -> Result<PathBuf, String> {
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .ok_or_else(|| {
                "LOCALAPPDATA is not set; cannot store app-local ReLine support".into()
            });
    }
    if let Some(path) = std::env::var_os("XDG_DATA_HOME") {
        return Ok(PathBuf::from(path));
    }
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".local").join("share"))
        .ok_or_else(|| "HOME is not set; cannot store app-local ReLine support".into())
}

fn install_packages(runtime: &Runtime) -> Result<(), String> {
    if runtime.ready_marker.is_file() {
        return Ok(());
    }
    let support_dir = runtime
        .packages
        .parent()
        .ok_or("app-local ReLine package folder has no parent")?;
    std::fs::create_dir_all(support_dir)
        .map_err(|e| format!("creating app-local ReLine folder: {e}"))?;
    if runtime.packages.exists() {
        std::fs::remove_dir_all(&runtime.packages)
            .map_err(|e| format!("removing incomplete app-local ReLine runtime: {e}"))?;
    }
    let temp = support_dir.join(format!(
        ".reline-install-{}-{}",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&temp)
        .map_err(|e| format!("creating temporary ReLine package folder: {e}"))?;

    let result = (|| {
        eprintln!(
            "First .pth use: downloading ReLine {} and CUDA PyTorch {} into {} (one-time, several GB).",
            runtime.reline_version,
            runtime.torch_version,
            runtime.packages.display()
        );
        let status = Command::new(&runtime.uv)
            .arg("pip")
            .arg("install")
            .arg("--python")
            .arg(&runtime.python)
            .arg("--target")
            .arg(&temp)
            .arg("--index-url")
            .arg(PYTORCH_INDEX)
            .arg("--extra-index-url")
            .arg(PYPI_INDEX)
            .arg("--index-strategy")
            .arg("unsafe-best-match")
            .arg("--link-mode")
            .arg("copy")
            .arg("--no-cache")
            .arg("--requirement")
            .arg(&runtime.requirements)
            .status()
            .map_err(|e| format!("starting the app-local ReLine/PyTorch download: {e}"))?;
        if !status.success() {
            return Err(format!(
                "app-local ReLine/PyTorch installation failed ({status})"
            ));
        }
        verify_packages(runtime, &temp)?;
        std::fs::write(temp.join(".mangajanai-ready"), b"ready\n")
            .map_err(|e| format!("marking app-local ReLine runtime ready: {e}"))?;
        match std::fs::rename(&temp, &runtime.packages) {
            Ok(()) => Ok(()),
            Err(_error) if runtime.ready_marker.is_file() => {
                std::fs::remove_dir_all(&temp)
                    .map_err(|e| format!("cleaning duplicate ReLine install: {e}"))?;
                Ok(())
            }
            Err(error) => Err(format!("activating app-local ReLine runtime: {error}")),
        }
    })();

    if let Err(error) = result {
        if temp.exists()
            && let Err(cleanup) = std::fs::remove_dir_all(&temp)
        {
            return Err(format!(
                "{error}; additionally failed to clean temporary ReLine packages: {cleanup}"
            ));
        }
        return Err(error);
    }
    Ok(())
}

fn verify_packages(runtime: &Runtime, packages: &Path) -> Result<(), String> {
    let output = Command::new(&runtime.python)
        .arg("-c")
        .arg(
            "import importlib.metadata as m; from reline import Pipeline; import torch; "
                .to_owned()
                + "print(m.version('reline')); print(torch.__version__)",
        )
        .env("PYTHONPATH", packages)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .map_err(|e| format!("checking app-local ReLine/PyTorch packages: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "app-local ReLine/PyTorch verification failed ({}): {}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let versions: Vec<_> = stdout.lines().map(str::trim).collect();
    if versions.len() < 2
        || versions[versions.len() - 2] != runtime.reline_version
        || versions[versions.len() - 1] != runtime.torch_version
    {
        return Err(format!(
            "app-local package versions do not match the pins (expected ReLine {} and PyTorch {}, got {versions:?})",
            runtime.reline_version, runtime.torch_version
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_pipeline_only_reads_upscales_and_writes_png() {
        let config = pipeline_config(
            Path::new("model.pth"),
            Path::new("input"),
            Path::new("output"),
            800,
        );
        assert_eq!(config.as_array().unwrap().len(), 3);
        assert_eq!(config[0]["type"], "folder_reader");
        assert_eq!(config[0]["options"]["mode"], "dynamic");
        assert_eq!(config[1]["type"], "upscale");
        assert_eq!(config[1]["options"]["model"], "model.pth");
        assert_eq!(config[1]["options"]["tiler"], "exact");
        assert_eq!(config[1]["options"]["exact_tiler_size"], 800);
        assert_eq!(config[1]["options"]["allow_cpu_upscale"], false);
        assert_eq!(config[2]["type"], "folder_writer");
        assert_eq!(config[2]["options"]["format"], "png");
    }

    #[test]
    fn reline_tile_uses_eight_hundred_by_default_and_the_shorter_fixed_side() {
        assert_eq!(tile_size(Tile::Auto), 800);
        assert_eq!(tile_size(Tile::Fixed(1024, 704)), 704);
    }

    #[test]
    fn installed_packages_are_reused_without_running_uv_again() {
        let root = std::env::temp_dir().join(format!(
            "mangajanai-reline-reuse-{}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let packages = root.join("packages");
        std::fs::create_dir_all(&packages).unwrap();
        let ready_marker = packages.join(".mangajanai-ready");
        std::fs::write(&ready_marker, b"ready\n").unwrap();
        let runtime = Runtime {
            worker: root.join("worker.py"),
            python: root.join("python.exe"),
            uv: root.join("uv.exe"),
            requirements: root.join("requirements.txt"),
            packages,
            ready_marker,
            reline_version: "1.5.3".into(),
            torch_version: "2.6.0+cu124".into(),
        };

        assert!(install_packages(&runtime).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }
}
