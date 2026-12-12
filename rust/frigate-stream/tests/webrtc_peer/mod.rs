//! A str0m viewer of a test stream served by frigate-stream's WebRTC
//! server, shared by the WebRTC test binaries.

#![allow(dead_code)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use frigate_stream::config::Hwaccel;
use frigate_stream::hub::{Context, Hub};
use frigate_stream::rtsp;
use frigate_stream::webrtc::WebRtc;
use str0m::change::SdpAnswer;
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Input, Rtc, RtcConfig};
use tokio::net::UdpSocket;

pub fn source(audio: &str) -> String {
    source_with_gop(audio, 25)
}

pub fn source_with_gop(audio: &str, gop: u32) -> String {
    format!(
        "exec:ffmpeg -hide_banner -loglevel error -re \
         -f lavfi -i testsrc2=size=320x180:rate=25 -f lavfi -i sine=sample_rate=16000 \
         -c:v libx264 -g {gop} -keyint_min {gop} -sc_threshold 0 -bf 0 -tune zerolatency \
         -preset ultrafast -pix_fmt yuv420p {audio} -f rtsp -rtsp_transport tcp {{output}}"
    )
}

pub fn has_sps(data: &[u8]) -> bool {
    data.windows(5)
        .any(|w| w == [0, 0, 0, 1, 0x67] || w[1..] == [0, 0, 1, 0x67])
}

pub fn ffmpeg_missing() -> bool {
    let missing = std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_err();
    if missing {
        eprintln!("skipped: no ffmpeg");
    }
    missing
}

/// A server playing `source` as stream "test", and a viewer that sent it an
/// offer and took its answer. The hub and server live as long as the guard.
pub async fn connect(source: &str, port: u16) -> (Rtc, UdpSocket, impl Sized + use<>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rtsp_port = listener.local_addr().unwrap().port();
    let ctx = Arc::new(Context::new(
        tokio::runtime::Handle::current(),
        "ffmpeg".into(),
        Hwaccel::None,
        Some(rtsp_port),
        None,
        Duration::from_secs(2),
    ));
    let hub = Arc::new(Hub::new(ctx));
    hub.set("test", vec![source.into()]);
    tokio::spawn(rtsp::serve(listener, hub.clone(), None));

    let listen = format!("127.0.0.1:{port}");
    let webrtc = WebRtc::start(&listen, std::slice::from_ref(&listen), "")
        .await
        .unwrap();

    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let local = socket.local_addr().unwrap();
    // like a browser, which offers G.711 next to Opus
    let mut rtc = RtcConfig::new()
        .enable_pcma(true, false)
        .enable_pcmu(true, false)
        .build(Instant::now());
    rtc.add_local_candidate(Candidate::host(local, "udp").unwrap());
    let mut change = rtc.sdp_api();
    change.add_media(MediaKind::Video, Direction::RecvOnly, None, None, None);
    change.add_media(MediaKind::Audio, Direction::RecvOnly, None, None, None);
    let (offer, pending) = change.apply().unwrap();

    let answer = webrtc
        .answer(hub.get("test").unwrap(), &offer.to_sdp_string(), None)
        .await
        .unwrap();
    rtc.sdp_api()
        .accept_answer(pending, SdpAnswer::from_sdp_string(&answer).unwrap())
        .unwrap();

    (rtc, socket, (hub, webrtc))
}

/// Feeds the viewer what arrived on its socket until its next timeout.
pub async fn receive(rtc: &mut Rtc, socket: &UdpSocket, deadline: Instant) {
    let local = socket.local_addr().unwrap();
    let mut buf = vec![0u8; 2048];
    let wait = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(1));

    match tokio::time::timeout(wait, socket.recv_from(&mut buf)).await {
        Ok(Ok((n, source))) => {
            let input = Input::Receive(
                Instant::now(),
                Receive {
                    proto: Protocol::Udp,
                    source,
                    destination: local,
                    contents: buf[..n].try_into().unwrap(),
                },
            );
            rtc.handle_input(input).unwrap();
        }
        _ => rtc.handle_input(Input::Timeout(Instant::now())).unwrap(),
    }
}
