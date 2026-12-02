//! mangajanai: batch image and manga upscaling from the command line. The same program as
//! `mangajanai_upscale` (MangaJaNai GUI's backend); see `cli.rs`.

fn main() {
    mangajanai_cli::cli::main(true);
}
