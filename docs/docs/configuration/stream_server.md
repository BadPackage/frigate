---
id: stream_server
title: Stream server
---

import ConfigTabs from "@site/src/components/ConfigTabs";
import TabItem from "@theme/TabItem";
import NavPath from "@site/src/components/NavPath";

Frigate's built-in stream server connects to each camera once and shares that connection with everything that needs it: detection, recording, audio detection and live view. It powers:

- MSE and WebRTC live view with audio, at higher resolutions and frame rates than the jsmpeg stream, which is limited to the detect stream and has no audio
- Live streams for cameras in the Home Assistant integration
- An RTSP restream on port `8554` for other consumers, so they don't open their own connections to your cameras

The streams it serves are configured in the `restream` section. Stream sources use [go2rtc's source syntax](https://github.com/AlexxIT/go2rtc/tree/v1.10.0#module-streams), so configs written for go2rtc keep working. Before 0.19 this section was called `go2rtc`; Frigate renames it in your config file when it starts.

:::tip[Most users don't need to configure restreams by hand]

The [**camera setup wizard**](cameras.md#adding-a-camera-with-the-add-camera-wizard) is the recommended way to add cameras. Click **Add Camera** in <NavPath path="Settings > Global configuration > Camera management" />, and the wizard probes your camera and writes its configuration for you, including the restream and the live stream mapping.

This guide is mainly useful if you are **upgrading from an older version and have existing cameras without a restream**, or if you want to fine-tune a stream by hand (for example, to transcode a codec your browser can't play). The [stream server troubleshooting guide](/troubleshooting/stream_server) applies regardless of how your cameras were added.

:::

## Adding a restream manually

If you added your cameras with the wizard, the restream is already configured. You can skip straight to [troubleshooting](/troubleshooting/stream_server). The steps below are for upgrading users with existing cameras that don't have a restream yet, or for anyone who prefers to configure a stream by hand.

Add the stream you want to use for live view. Avoid changing any other parts of your config at this step.

The stream server reads `rtsp://` sources itself. Other sources, such as `rtsps://`, HTTP, HTTP-FLV and RTMP, are read through FFmpeg, as are sources prefixed with `ffmpeg:`, which can also transcode (see [Fix the codec with the FFmpeg module](/troubleshooting/stream_server#4-fix-the-codec-with-the-ffmpeg-module)). go2rtc's camera-specific sources, such as `tapo://`, `onvif://` or `homekit://`, are not supported: use the camera's RTSP URL instead.

:::tip

For the best experience, give the restream the same name as your camera so that Frigate will automatically map it and be able to use better live view options for the camera.

See [the live view docs](/configuration/live#setting-streams-for-live-ui) for more information.

:::

<ConfigTabs>
<TabItem value="ui">

Navigate to <NavPath path="Settings > System > Restreams" /> and click **Add stream**. Give the stream a name (use the camera's name so Frigate can auto-map it - for example, if your camera's name is `back`, use `back` as the stream name), then paste the camera's stream URL into the **Source** field. Save the section.

</TabItem>
<TabItem value="yaml">

```yaml
restream:
  streams:
    back:
      - rtsp://user:password@10.0.10.10:554/cam/realmonitor?channel=1&subtype=2
```

</TabItem>
</ConfigTabs>

After adding this to the config, restart Frigate and try to watch the live stream for a single camera by clicking on it from the dashboard. It should look much clearer and more fluent than the original jsmpeg stream.

### Next steps

1. If the stream you added is also used by Frigate for the `record` or `detect` role, you can migrate your config to pull from the RTSP restream to reduce the number of connections to your camera as shown [here](/configuration/restream#reduce-connections-to-camera).
2. You can [set up WebRTC](/configuration/live#webrtc-extra-configuration) for lower latency over remote or unreliable connections. Note that WebRTC only supports specific audio formats and may require opening ports on your router.

## Troubleshooting

If your stream won't play, has no audio, uses excessive CPU, or otherwise misbehaves, see the dedicated [stream server troubleshooting guide](/troubleshooting/stream_server). It walks through how to isolate where the problem is and covers the most common issues: unsupported codecs, H.265/HEVC, audio, WebRTC, hardware-accelerated transcoding, and camera-specific quirks.
