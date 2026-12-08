---
id: stream_server
title: Troubleshooting the stream server
---

import ConfigTabs from "@site/src/components/ConfigTabs";
import TabItem from "@theme/TabItem";
import NavPath from "@site/src/components/NavPath";

This page covers common problems with live view and the built-in [stream server](/configuration/stream_server) and how to resolve them, whether your cameras were added with the setup wizard or configured by hand.

When a stream won't play or behaves oddly, the most important first step is to figure out **where** in the pipeline it breaks. Frigate's live view is a chain (_camera → stream server → your browser_), and each stage fails for different reasons. Work through the checks below in order, then jump to the matching problem category.

## Start by isolating the problem

### 1. Read the stream server logs

Access the stream server logs in the Frigate UI under <NavPath path="Logs" /> in the sidebar (select the **Stream** tab). If the stream server cannot connect to your camera you will usually see a clear error here: `401 Unauthorized` (bad or incorrectly encoded credentials), `Connection refused` / `timeout` (wrong IP, port, or the camera is at its connection limit), or `404 Not Found` (wrong RTSP path, or the referenced stream name does not exist).

### 2. Play the RTSP restream outside the browser

If the logs look clean, open the restream in a player such as VLC: `rtsp://<frigate_host>:8554/back`. This takes the browser out of the equation entirely.

- **If nothing plays here**, the problem is between the camera and the stream server (codec, credentials, or transport), _not_ your browser. Fix it at the source before touching anything in Frigate.
- **If it plays here but Frigate's live view does not**, the problem is browser/codec related. Frigate prefers MSE and only attempts WebRTC when MSE fails. If neither plays, your browser cannot decode the codec (commonly H.265, see [H.265 / HEVC cameras](#h265--hevc-cameras)); if only WebRTC fails, you have a [WebRTC codec or network problem](#webrtc).

If you set `restream.rtsp.username` and `restream.rtsp.password`, include them in the URL. When running Frigate as a Home Assistant App, the RTSP port has to be enabled first (see [Home Assistant ports](#home-assistant-and-port-access)).

### 3. Inspect the negotiated codecs

You can view detailed stream info, including the exact video and audio codecs the stream server negotiated with the camera, at `http://frigate_ip:5000/api/restream/streams` (or `http://frigate_ip:5000/api/restream/streams/back` for a single camera). This is the authoritative answer to "what is my camera actually sending?" and is far more reliable than guessing from the camera's web UI.

### 4. Fix the codec with the FFmpeg module

If the restream plays in VLC but not in your browser, the video or audio codec is unsupported. Browsers can reliably play **H.264** video and **AAC** audio; many cannot play H.265/HEVC, and some camera audio (G.711/PCM, MJPEG containers, etc.) is not playable at all. The fix is to have the stream server re-encode the stream with FFmpeg.

In the Frigate UI this is the **Use compatibility mode (ffmpeg)** toggle on a stream source; in YAML it is the `ffmpeg:` prefix on the source URL.

<ConfigTabs>
<TabItem value="ui">

1. Navigate to <NavPath path="Settings > System > Restreams" /> and expand your camera's stream.
2. On the source you want to convert, click the **Use compatibility mode (ffmpeg)** button (the sliders icon next to the URL). This routes the source through FFmpeg and reveals the transcoding options.
3. Set **Video** to **Transcode to H.264** if your browser can't play the camera's video codec (e.g. H.265). Leave it on **Copy** to pass the video through untouched. This is much cheaper and should be your default whenever only the audio needs converting.
4. Set **Audio** to **Transcode to AAC** (for MSE) or **Transcode to Opus** (for WebRTC) if the camera's audio codec is unsupported. Leave it on **Copy** to keep the original, or **Exclude** to drop audio entirely.
5. When transcoding **video**, set **Hardware acceleration** to **Automatic (recommended)** so the encode runs on your GPU instead of the CPU. See [hardware-accelerated transcoding](#hardware-accelerated-transcoding).
6. **Save** the section, then reload the live view.

</TabItem>
<TabItem value="yaml">

```yaml
restream:
  streams:
    back:
      - rtsp://user:password@10.0.10.10:554/cam/realmonitor?channel=1&subtype=2
      # transcode video to H.264 on the GPU; only needed if the browser can't play the source codec
      - "ffmpeg:back#video=h264#hardware"
```

To convert audio only (leaving video untouched), or to convert both:

```yaml
restream:
  streams:
    back:
      - rtsp://user:password@10.0.10.10:554/cam/realmonitor?channel=1&subtype=2
      - "ffmpeg:back#audio=aac" # audio only, preferred when the video already plays
      # or, to convert both video and audio:
      # - "ffmpeg:back#video=h264#audio=aac#hardware"
```

</TabItem>
</ConfigTabs>

:::warning

The transcoding modifiers (`#video=`, `#audio=`, `#hardware`, …) **only take effect on a source that is prefixed with `ffmpeg:`**. Adding them to a bare `rtsp://…#audio=opus` source does nothing: the stream server ignores them. Likewise, when a source references another stream by name (e.g. `ffmpeg:back#audio=aac`), the name must match the stream key **exactly** (it is case sensitive), or the transcode is silently never produced. This is the single most common configuration mistake. In the Frigate UI, the **Use compatibility mode (ffmpeg)** toggle adds the `ffmpeg:` prefix for you.

A bare `rtsp://` source reads one modifier of its own, `#transport=` (`tcp`, the default, or `udp`), which does nothing on an `ffmpeg:` source.

:::

Transcoding video is resource intensive. Always prefer `#video=copy` (the **Copy** option) and only convert the track that is actually unsupported. If you must transcode video and have no hardware encoder available, the built-in jsmpeg view may be the better option.

## Live view is black, buffering, or stuck in "low-bandwidth mode"

When the live view shows a black screen, spins forever, or repeatedly drops to the lower-quality jsmpeg player ("low-bandwidth mode"), the stream almost always contains something the browser cannot decode over MSE, usually H.265 video or a non-AAC audio track. Confirm it by checking the codecs the stream server reports (see [Inspect the negotiated codecs](#3-inspect-the-negotiated-codecs)).

The fix is to produce an **H.264 + AAC** stream, either by changing your camera's firmware codecs or by transcoding in the stream server (see [Fix the codec with the FFmpeg module](#4-fix-the-codec-with-the-ffmpeg-module)). A few other things worth checking:

- **Set the camera's I-frame (keyframe) interval to match its frame rate** (or "1x" on Reolink), and avoid "smart"/"+" codecs like _H.264+_ or _H.265+_. A long keyframe interval delays the first decodable frame past Frigate's startup timeout, which forces the fallback to jsmpeg. See [camera settings recommendations](/configuration/live#camera-settings-recommendations).
- **A spinner that never clears, even though video plays in VLC**, is often an unplayable _audio_ track stalling playback. Drop or transcode the audio (see below).
- **Remote/VPN viewing that buffers** while the LAN is fine is usually latency/jitter exceeding MSE's startup buffer. Set up [WebRTC](/configuration/live#webrtc-extra-configuration), which drops late frames instead of buffering.

The general live-view behavior (smart streaming, the MSE → WebRTC → jsmpeg fallback chain, and how to read browser console errors) is documented in detail in the [Live view FAQ](/configuration/live#live-view-faq).

## H.265 / HEVC cameras

H.265/HEVC playback in the browser is unreliable and version-dependent. WebRTC does not support H.265 on some browsers, and MSE/HEVC support varies by browser, OS, and whether a hardware decoder is present. An H.265 stream that plays fine in VLC and in Frigate's recordings can still be blank in a live view.

For dependable live viewing, use **H.264** for the stream the live view consumes:

- Point the live view at the camera's H.264 **substream** and keep the H.265 main stream for recording only, or
- Transcode H.265 → H.264 with the FFmpeg module and `#hardware` (software HEVC transcoding is very CPU heavy).

Treat browser HEVC playback as best-effort. See also [H.265 cameras via Safari](/configuration/camera_specific#h265-cameras-via-safari).

## No audio in Live view

Live view audio has strict codec requirements that differ by player: **MSE requires AAC, PCMA, or PCMU**, and **WebRTC requires Opus, PCMA, or PCMU**. Many cameras default to a codec outside these sets (or to PCM/G.711), so the player loads video only and no audio control appears.

The most robust approach is to provide both an AAC track (for MSE) and an Opus track (for WebRTC) on the same stream by transcoding audio with the FFmpeg module while copying the video:

<ConfigTabs>
<TabItem value="ui">

1. Navigate to <NavPath path="Settings > System > Restreams" /> and expand the camera's stream.
2. Add a second **Source** that references the stream by name (e.g. the URL `ffmpeg:back`), enable **Use compatibility mode (ffmpeg)**, and set **Audio** to **Transcode to Opus** for WebRTC support.
3. Keep the original source as **Source 1** so MSE can use the camera's AAC (or transcode the first source's audio to AAC if the camera doesn't provide it).
4. **Save** the section.

</TabItem>
<TabItem value="yaml">

```yaml
restream:
  streams:
    back:
      - rtsp://user:password@10.0.10.10:554/cam/realmonitor?channel=1&subtype=2 # video + AAC for MSE
      - "ffmpeg:back#audio=opus" # adds an Opus track for WebRTC
```

If the camera's native audio isn't AAC either, transcode both:

```yaml
restream:
  streams:
    back:
      - "ffmpeg:rtsp://user:password@10.0.10.10:554/live0#video=copy#audio=aac" # video copy + AAC for MSE
      - "ffmpeg:back#audio=opus" # Opus for WebRTC
```

</TabItem>
</ConfigTabs>

Setting the camera firmware to AAC (and H.264) avoids transcoding entirely and is always preferable when the camera supports it. For more detail and examples, see [Audio Support](/configuration/live#audio-support).

## WebRTC

WebRTC is only attempted when MSE fails; the "All Cameras" dashboard never uses it. When it doesn't work, the cause is almost always one of:

- **Codec mismatch**: WebRTC carries H.264, and H.265 only in browsers that support it. The stream server converts AAC audio to Opus itself.
- **Port `8555` not reachable, or no candidates set**: WebRTC needs UDP port `8555` open and a reachable candidate advertised. On Docker installs, the container's own addresses are usually unreachable from your browser. Without candidates the server also offers the host name you opened Frigate at, which works when that host forwards UDP `8555` to Frigate; otherwise list your host's LAN IP under `restream.webrtc.candidates`. See [WebRTC extra configuration](/configuration/live#webrtc-extra-configuration).

Two-way talk is not supported by the stream server yet.

## High CPU usage

The stream server does the work the per-camera FFmpeg processes used to do: it reads every camera, decodes the detect stream and writes recording segments, so it shows up in <NavPath path="System metrics > General" /> as the **stream server** process. Decoding uses your GPU when `ffmpeg.hwaccel_args` selects one. If its CPU usage is still high, it is almost always transcoding video in software: an FFmpeg source with a video codec modifier like `#video=h264` but **no** `#hardware` re-encodes on the CPU.

To keep CPU usage down:

- Only transcode the track that is genuinely unsupported, and use `#video=copy` to pass video through untouched whenever possible.
- When you must transcode video, always add `#hardware` (the **Automatic** hardware option in the UI) so the encode runs on the GPU. See [hardware-accelerated transcoding](#hardware-accelerated-transcoding) below.
- Don't restream a high-resolution main stream just to feed the live view: even with `#video=copy`, muxing a 4K/8MP+ stream is inherently expensive. Use the camera's lower-resolution substream for live and detect, and let Frigate pull the main stream directly for recording.

## Connection, authentication, and complex passwords

If the stream server logs `401 Unauthorized` for a URL that works in VLC, the password almost certainly contains reserved URL characters. **Frigate URL-encodes passwords for its own `cameras.ffmpeg.inputs`, but it does not touch what you write under `restream.streams`**: that URL is used as written. You must URL-encode special characters yourself in the `restream.streams` section (`@` → `%40`, `#` → `%23`, `?` → `%3F`, `%` → `%25`, etc.).

Note the asymmetry: under `cameras.ffmpeg.inputs` you should use the **raw** password (Frigate encodes it for you). Pre-encoding it there causes a double-encode and fails. See [Handling Complex Passwords](/configuration/restream#handling-complex-passwords).

Repeated `401`/`Connection refused` errors can also mean the camera hit its **concurrent connection limit** or triggered a login lockout. Routing all roles through a single [RTSP restream](/configuration/restream#reduce-connections-to-camera) means the camera only ever sees one connection from Frigate.

## Stream names must match everywhere

A surprising number of "the better live options aren't available" or `404 Not Found` problems come down to a name mismatch. The same string must be used consistently:

- the **restream name** (`restream.streams.<name>`),
- any `ffmpeg:<name>#…` source that references it,
- the camera's restream input path (`rtsp://127.0.0.1:8554/<name>`), and
- the camera name itself (so Frigate auto-maps it for MSE/WebRTC), or an explicit `live -> streams` mapping pointing at the restream **name** (never a path).

If you rename or remove a restream while experimenting and the live stream selector then shows a blank entry, clear your browser's site data for the Frigate URL. The selected stream is cached per-device in local storage.

## Camera-specific behavior

Several camera brands have well-known streaming quirks. Rather than repeat them here, see the [camera-specific configuration](/configuration/camera_specific) page, which covers them in detail. The highlights:

- **Reolink**: RTSP is unreliable on many models; the **http-flv** stream through the FFmpeg module is recommended, and you must enable HTTP/RTMP in the camera and **reboot** it. 6MP+ models stream H.265 over http-flv-enhanced, which requires FFmpeg 8.0 or newer. See [Reolink Cameras](/configuration/camera_specific#reolink-cameras).
- **TP-Link Tapo**: use the camera's RTSP URL; go2rtc's `tapo://` source is not supported.
- **Ubiquiti/UniFi Protect**: use the `rtspx://` scheme (not `rtsps://…?enableSrtp`); it is read through FFmpeg.
- **Amcrest/Dahua**: use the `/cam/realmonitor?channel=1&subtype=N` scheme, where `subtype=0` is the main stream. See [Amcrest & Dahua](/configuration/camera_specific#amcrest--dahua).

## Non-RTSP sources and the FFmpeg module

The stream server reads well-formed RTSP H.264/H.265 itself. `rtsps://`, `rtspx://`, HTTP, HTTP-FLV and RTMP sources are read through FFmpeg automatically. Unusual codecs, or a camera whose RTSP stream the stream server can't parse, need the FFmpeg module: prefix the source with `ffmpeg:`, at the cost of slightly slower startup. An `ffmpeg:rtsp://…` source that only copies the video is read by the stream server itself, which avoids FFmpeg's added delay; if the camera connects but keeps failing right away, the stream server switches that source to FFmpeg after three attempts. MJPEG and other non-H.264 sources additionally need `#video=h264` (with `#hardware`) before they can be used for the `record`, `detect`, or restream roles. See [MJPEG Cameras](/configuration/camera_specific#mjpeg-cameras) for a complete example.

## Hardware-accelerated transcoding

A source with `#hardware` transcodes on the GPU that `ffmpeg.hwaccel_args` selects: NVIDIA GPUs use NVENC, and AMD GPUs use VAAPI on `/dev/dri/renderD128`. To pick the backend for one source, name it: `#hardware=cuda` or `#hardware=vaapi`. The device must be passed into the container (e.g. `devices: - /dev/dri:/dev/dri` in Docker Compose for VAAPI).

```yaml
restream:
  streams:
    back:
      - "ffmpeg:rtsp://user:password@10.0.10.10:554/live0#video=h264#hardware"
```

The `ffmpeg` options of go2rtc, such as `ffmpeg.global` or `ffmpeg.bin`, are not used by the stream server.

## Home Assistant and port access

When running Frigate as a Home Assistant App, the RTSP restream (port `8554`) and WebRTC (port `8555`) are **disabled and hidden by default**. To use them (for example to open a restream in an app like VLC), go to <NavPath path="Settings > Apps > Frigate > Configuration > Network" />, click **Show disabled ports**, enable the port you need, and save. Use the host's IP address rather than an mDNS name like `homeassistant.local`.

If live view works in the Frigate UI but not in Home Assistant, the most common cause is the restream name not matching the camera name: name the primary restream exactly like the camera, or add a `live -> streams` mapping, so the integration can resolve the restream.
