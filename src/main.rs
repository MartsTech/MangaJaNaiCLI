//! mangajanai_upscale: MangaJaNai GUI's upscaling backend (it replaces 1.x's PyTorch backend). The
//! same program as `mangajanai`; see `cli.rs`.

fn main() {
    mangajanai_cli::cli::main(false);
}
