//! A WebRTC viewer, played by a second str0m peer, receives the camera's
//! video and audio in real time. Needs ffmpeg with libx264 on the PATH.

use std::sync::Arc;
use std::time::{Duration, Instant};

use frigate_stream::config::Hwaccel;
use frigate_stream::hub::{Context, Hub};
use frigate_stream::rtsp;
use frigate_stream::webrtc::WebRtc;
use str0m::change::SdpAnswer;
use str0m::format::Codec;
use str0m::media::{Direction, MediaKind};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, Input, Output, RtcConfig};
use tokio::net::UdpSocket;

fn source(audio: &str) -> String {
    format!(
        "exec:ffmpeg -hide_banner -loglevel error -re \
         -f lavfi -i testsrc2=size=320x180:rate=25 -f lavfi -i sine=sample_rate=16000 \
         -c:v libx264 -g 25 -bf 0 -tune zerolatency -preset ultrafast -pix_fmt yuv420p \
         {audio} -f rtsp -rtsp_transport tcp {{output}}"
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_viewer_receives_h264_and_g711() {
    view(&source("-c:a pcm_alaw -ar 8000 -ac 1"), 18556, Codec::PCMA).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn aac_reaches_a_viewer_as_opus() {
    view(&source("-c:a aac -ar 16000 -ac 1"), 18557, Codec::Opus).await;
}

async fn view(source: &str, port: u16, audio_codec: Codec) {
    if std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_err()
    {
        eprintln!("skipped: no ffmpeg");
        return;
    }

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

    // the viewer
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

    let mut video = (0, false, None);
    let mut audio = (0, None);
    // when the first audio arrived, and the media time of the first and last
    let mut audio_span: Option<(Instant, f64, f64)> = None;
    let started = Instant::now();
    let mut buf = vec![0u8; 2048];

    while started.elapsed() < Duration::from_secs(20)
        && audio_span.is_none_or(|(first, _, _)| first.elapsed() < PLAYED)
    {
        let deadline = loop {
            match rtc.poll_output().unwrap() {
                Output::Timeout(at) => break at,
                // once media flows the viewer goes quiet, as browsers mostly
                // are: the server can't rely on its packets to keep sending
                Output::Transmit(t) => {
                    if audio_span.is_none() {
                        socket.send_to(&t.contents, t.destination).await.unwrap();
                    }
                }
                Output::Event(Event::MediaData(data)) => match data.params.spec().codec {
                    Codec::H264 => {
                        video.0 += 1;
                        // a key frame comes first, with its parameter sets
                        if video.0 == 1 {
                            video.1 = data
                                .data
                                .windows(5)
                                .any(|w| w == [0, 0, 0, 1, 0x67] || w[1..] == [0, 0, 1, 0x67]);
                        }
                        video.2 = Some(data.params.spec().codec);
                    }
                    codec => {
                        audio.0 += 1;
                        audio.1 = Some(codec);
                        let time = data.time.as_seconds();
                        let span = audio_span.get_or_insert((Instant::now(), time, time));
                        span.2 = time;
                    }
                },
                Output::Event(_) => {}
            }
        };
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

    // media arrives as fast as the camera makes it: a viewer that got a
    // seventh of it once still passed a count of 10 frames
    let (_, first, last) = audio_span.expect("no audio arrived");
    let played = PLAYED.as_secs_f64();
    assert!(
        last - first > played * 0.75,
        "{:.2}s of audio arrived in {played}s",
        last - first
    );
    assert!(
        video.0 as f64 > 25.0 * played * 0.75,
        "{} video frames arrived in {played}s",
        video.0
    );
    assert!(video.1, "the first frame has no SPS");
    assert_eq!(video.2, Some(Codec::H264));
    assert_eq!(audio.1, Some(audio_codec));
}

/// How long the viewer plays once audio arrives.
const PLAYED: Duration = Duration::from_secs(4);
