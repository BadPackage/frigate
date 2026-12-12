//! A WebRTC viewer whose signaling has ended costs next to no CPU. Its own
//! test binary, so the process's CPU time is this test's alone. Needs ffmpeg
//! with libx264 on the PATH.

mod webrtc_peer;

use std::time::{Duration, Instant};

use str0m::format::Codec;
use str0m::{Event, Output};
use webrtc_peer::{connect, ffmpeg_missing, receive, source};

/// User plus system CPU time of this process (ffmpeg, a child, excluded).
fn cpu_time() -> Duration {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let tv = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

/// The WHEP style answer drops the candidate channel at once: a peer that
/// kept polling it would spin a core for as long as it played.
#[tokio::test(flavor = "multi_thread")]
async fn a_viewer_without_signaling_stays_idle() {
    if ffmpeg_missing() {
        return;
    }

    let (mut rtc, socket, _guard) = connect(&source("-an"), 18559).await;
    let started = Instant::now();
    let mut measured: Option<(Instant, Duration)> = None;
    let mut frames = 0;

    while started.elapsed() < Duration::from_secs(20)
        && measured.is_none_or(|(at, _)| at.elapsed() < Duration::from_secs(3))
    {
        let deadline = loop {
            match rtc.poll_output().unwrap() {
                Output::Timeout(at) => break at,
                Output::Transmit(t) => {
                    socket.send_to(&t.contents, t.destination).await.unwrap();
                }
                Output::Event(Event::MediaData(data))
                    if data.params.spec().codec == Codec::H264 =>
                {
                    frames += 1;
                    // measured from the first frame, once the peer is playing
                    measured.get_or_insert_with(|| (Instant::now(), cpu_time()));
                }
                Output::Event(_) => {}
            }
        };
        receive(&mut rtc, &socket, deadline).await;
    }

    let (at, cpu_at) = measured.expect("no video arrived");
    let used = cpu_time() - cpu_at;
    let wall = at.elapsed();
    assert!(frames > 25, "only {frames} frames");
    assert!(
        used < wall / 2,
        "{used:?} of CPU in {wall:?} of playing: something spins"
    );
}
