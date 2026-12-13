//! Lets the image's frigate-stream find FFmpeg's shared libraries, which live
//! next to the bundled ffmpeg rather than on the system library path.

fn main() {
    println!("cargo:rerun-if-env-changed=FRIGATE_STREAM_FFMPEG_RPATH");

    if let Ok(dir) = std::env::var("FRIGATE_STREAM_FFMPEG_RPATH")
        && !dir.is_empty()
    {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
    }
}
