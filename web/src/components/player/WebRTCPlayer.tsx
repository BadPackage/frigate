import { baseUrl } from "@/api/baseUrl";
import {
  LiveHealthSample,
  LivePlayerError,
  PlayerStatsType,
  TwoWayTalkError,
  VideoResolutionType,
} from "@/types/live";
import { FrigateConfig } from "@/types/frigateConfig";
import { webRTCIceServers } from "@/utils/webrtcUtil";
import {
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react";
import useSWR from "swr";

// A stall first reconnects in place: the parent's fallback is a lower stream
// or jsmpeg, which can add latency. Only stalls that keep
// coming back are reported.
const STALL_RECONNECTS = 2;
const STALL_RECONNECT_WINDOW_MS = 60000;

// A stall is a connection that decodes no new frame for this long. The video
// element's progress events can't tell one: with a MediaStream source,
// browsers fire a single one just after playback starts.
const STALL_MS = 3000;
const FIRST_FRAME_MS = 5000;

type WebRtcPlayerProps = {
  className?: string;
  camera: string;
  playbackEnabled?: boolean;
  audioEnabled?: boolean;
  volume?: number;
  microphoneEnabled?: boolean;
  iOSCompatFullScreen?: boolean; // ios doesn't support fullscreen divs so we must support the video element
  pip?: boolean;
  getStats?: boolean;
  setStats?: (stats: PlayerStatsType) => void;
  setFullResolution?: React.Dispatch<React.SetStateAction<VideoResolutionType>>;
  onPlaying?: () => void;
  onError?: (error: LivePlayerError) => void;
  onHealthSample?: (sample: LiveHealthSample) => void;
  onMicrophoneError?: (error: TwoWayTalkError) => void;
};

export default function WebRtcPlayer({
  className,
  camera,
  playbackEnabled = true,
  audioEnabled = false,
  volume,
  microphoneEnabled = false,
  iOSCompatFullScreen = false,
  pip = false,
  getStats = false,
  setStats,
  setFullResolution,
  onPlaying,
  onError,
  onHealthSample,
  onMicrophoneError,
}: WebRtcPlayerProps) {
  // metadata

  const { data: config } = useSWR<FrigateConfig>("config");

  // Keyed on the serialized list so an unrelated config update doesn't
  // reconnect every WebRTC player.
  const iceServersKey = JSON.stringify(
    config?.restream?.webrtc?.ice_servers ?? [],
  );
  const iceServers = useMemo(
    () => webRTCIceServers(JSON.parse(iceServersKey)),
    [iceServersKey],
  );

  const wsURL = useMemo(() => {
    return `${baseUrl.replace(/^http/, "ws")}live/webrtc/api/ws?src=${camera}`;
  }, [camera]);

  // error handler
  const handleError = useCallback(
    (error: LivePlayerError, description: string = "Unknown error") => {
      // eslint-disable-next-line no-console
      console.error(
        `${camera} - WebRTC error '${error}': ${description} See the documentation: https://docs.frigate.video/configuration/live/#live-player-error-messages`,
      );
      onError?.(error);
    },
    [camera, onError],
  );

  // camera states

  const videoRef = useRef<HTMLVideoElement | null>(null);
  // Separate sendonly-audio connection for two-way talk: the stream server only wires the
  // backchannel from a connection's initial offer.
  const micPcRef = useRef<RTCPeerConnection | undefined>(undefined);
  const micWsRef = useRef<WebSocket | null>(null);
  const [connection, setConnection] = useState(0);
  const [peer, setPeer] = useState<RTCPeerConnection>();
  const reconnectsRef = useRef<number[]>([]);

  const PeerConnection = useCallback(
    async (media: string) => {
      if (!videoRef.current) {
        return;
      }

      const pc = new RTCPeerConnection({
        bundlePolicy: "max-bundle",
        iceServers,
      });

      const localTracks = [];

      if (/camera|microphone/.test(media)) {
        const tracks = await getMediaTracks("user", {
          video: media.indexOf("camera") >= 0,
          audio: media.indexOf("microphone") >= 0,
        });
        tracks.forEach((track) => {
          pc.addTransceiver(track, { direction: "sendonly" });
          if (track.kind === "video") localTracks.push(track);
        });
      }

      if (media.indexOf("display") >= 0) {
        const tracks = await getMediaTracks("display", {
          video: true,
          audio: media.indexOf("speaker") >= 0,
        });
        tracks.forEach((track) => {
          pc.addTransceiver(track, { direction: "sendonly" });
          if (track.kind === "video") localTracks.push(track);
        });
      }

      if (/video|audio/.test(media)) {
        const tracks = ["video", "audio"]
          .filter((kind) => media.indexOf(kind) >= 0)
          .map((kind) => {
            const { receiver } = pc.addTransceiver(kind, {
              direction: "recvonly",
            });
            // live view favors latency over smoothness: ask for the
            // smallest playout delay the network allows
            if ("jitterBufferTarget" in receiver) {
              receiver.jitterBufferTarget = 0;
            }
            return receiver.track;
          });
        localTracks.push(...tracks);
      }

      videoRef.current.srcObject = new MediaStream(localTracks);
      return pc;
    },
    [videoRef, iceServers],
  );

  async function getMediaTracks(
    media: string,
    constraints: MediaStreamConstraints,
  ) {
    try {
      const stream =
        media === "user"
          ? await navigator.mediaDevices.getUserMedia(constraints)
          : await navigator.mediaDevices.getDisplayMedia(constraints);
      return stream.getTracks();
    } catch {
      return [];
    }
  }

  // Offer/answer/ICE exchange over the WebSocket; shared by both connections.
  const startSignaling = useCallback((pc: RTCPeerConnection, ws: WebSocket) => {
    ws.addEventListener("open", () => {
      pc.addEventListener("icecandidate", (ev) => {
        if (!ev.candidate) return;
        ws.send(
          JSON.stringify({
            type: "webrtc/candidate",
            value: ev.candidate.candidate,
          }),
        );
      });

      pc.createOffer()
        .then((offer) => pc.setLocalDescription(offer))
        .then(() => {
          ws.send(
            JSON.stringify({
              type: "webrtc/offer",
              value: pc.localDescription?.sdp,
            }),
          );
        });
    });

    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "webrtc/candidate") {
        pc.addIceCandidate({ candidate: msg.value, sdpMid: "0" });
      } else if (msg.type === "webrtc/answer") {
        pc.setRemoteDescription({ type: "answer", sdp: msg.value });
      }
    });
  }, []);

  useEffect(() => {
    if (!videoRef.current) {
      return;
    }

    if (!playbackEnabled) {
      return;
    }

    let cancelled = false;
    let pc: RTCPeerConnection | undefined;
    let ws: WebSocket | undefined;

    // No mic here. It's a separate connection, so toggling talk never reloads.
    PeerConnection("video+audio").then((created) => {
      pc = created;
      if (!pc) {
        return;
      }
      if (cancelled) {
        pc.close();
        return;
      }

      ws = new WebSocket(wsURL);
      startSignaling(pc, ws);
      setPeer(pc);
    });

    return () => {
      cancelled = true;
      ws?.close();
      pc?.close();
      setPeer(undefined);
    };
  }, [
    camera,
    wsURL,
    startSignaling,
    PeerConnection,
    videoRef,
    playbackEnabled,
    connection,
  ]);

  const onStalled = useEffectEvent((firstFrame = false) => {
    // A replacement peer can time out while the network is still down.
    // Only a cold start should skip the remaining reconnect attempts.
    if (firstFrame && reconnectsRef.current.length === 0) {
      handleError("stalled", "WebRTC connection timed out.");
      return;
    }

    const now = Date.now();
    reconnectsRef.current = reconnectsRef.current.filter(
      (at) => now - at < STALL_RECONNECT_WINDOW_MS,
    );

    if (reconnectsRef.current.length < STALL_RECONNECTS) {
      reconnectsRef.current.push(now);
      setConnection((n) => n + 1);
      return;
    }

    handleError(
      "stalled",
      "Media playback has stalled after 3 seconds due to insufficient buffering or a network interruption.",
    );
  });

  // Scope both failure signals to the same peer. A late stats response
  // must not spend another retry after a connection state change.
  useEffect(() => {
    if (!playbackEnabled) {
      reconnectsRef.current = [];
      return;
    }
    if (!peer) return;

    let done = false;
    let lastDecoded = 0;
    let lastChange = Date.now();
    let disconnectedAt: number | undefined;

    const reconnect = (firstFrame = false) => {
      if (done) return;
      done = true;
      onStalled(firstFrame);
    };

    const checkConnection = () => {
      if (peer.connectionState === "failed") {
        reconnect();
      }
      disconnectedAt =
        peer.connectionState === "disconnected" ? Date.now() : undefined;
    };
    peer.addEventListener("connectionstatechange", checkConnection);
    checkConnection();

    const interval = setInterval(async () => {
      if (done) return;
      const video = videoRef.current;
      if (!video || document.visibilityState !== "visible") {
        lastChange = Date.now();
        if (disconnectedAt !== undefined) disconnectedAt = lastChange;
        return;
      }

      // Some browsers pause the video or omit framesDecoded when ICE
      // disconnects. Give ICE a chance to recover independently of stats.
      if (
        disconnectedAt !== undefined &&
        Date.now() - disconnectedAt >= STALL_MS
      ) {
        reconnect();
        return;
      }
      if (lastDecoded > 0 && video.paused) {
        lastChange = Date.now();
        return;
      }

      const report = await peer.getStats().catch(() => undefined);
      if (done) return;

      let decoded = 0;
      let counted = true;
      report?.forEach((stat) => {
        if (stat.type === "inbound-rtp" && stat.kind === "video") {
          counted = stat.framesDecoded !== undefined;
          decoded = stat.framesDecoded ?? 0;
        }
      });

      if (!counted || decoded !== lastDecoded) {
        lastDecoded = decoded;
        lastChange = Date.now();
        return;
      }

      const timeout = lastDecoded > 0 ? STALL_MS : FIRST_FRAME_MS;
      if (Date.now() - lastChange >= timeout) {
        reconnect(lastDecoded === 0);
      }
    }, 1000);

    return () => {
      done = true;
      peer.removeEventListener("connectionstatechange", checkConnection);
      clearInterval(interval);
    };
  }, [playbackEnabled, peer]);

  // Backchannel connection, alive only while the mic is on.
  useEffect(() => {
    if (!microphoneEnabled || !playbackEnabled) {
      return;
    }

    let cancelled = false;

    (async () => {
      const tracks = await getMediaTracks("user", {
        video: false,
        audio: true,
      });

      if (cancelled) {
        tracks.forEach((track) => track.stop());
        return;
      }

      if (tracks.length === 0) {
        onMicrophoneError?.("microphone");
        return;
      }

      const pc = new RTCPeerConnection({
        bundlePolicy: "max-bundle",
        iceServers,
      });
      tracks.forEach((track) =>
        pc.addTransceiver(track, { direction: "sendonly" }),
      );

      micPcRef.current = pc;
      const ws = new WebSocket(wsURL);
      micWsRef.current = ws;
      startSignaling(pc, ws);

      // the stream server sends an error instead of an answer when it can't attach the
      // microphone to the camera's backchannel.
      ws.addEventListener("message", (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type !== "error" || cancelled) {
          return;
        }
        // eslint-disable-next-line no-console
        console.error(
          `${camera} - Two-way talk error: ${msg.value} See the documentation: https://docs.frigate.video/configuration/live/#two-way-talk`,
        );
        onMicrophoneError?.("refused");
      });
    })();

    return () => {
      cancelled = true;
      micPcRef.current?.getSenders().forEach((sender) => sender.track?.stop());
      if (micWsRef.current) {
        micWsRef.current.close();
        micWsRef.current = null;
      }
      if (micPcRef.current) {
        micPcRef.current.close();
        micPcRef.current = undefined;
      }
    };
  }, [
    microphoneEnabled,
    playbackEnabled,
    wsURL,
    startSignaling,
    iceServers,
    camera,
    onMicrophoneError,
  ]);

  // ios compat

  const [iOSCompatControls, setiOSCompatControls] = useState(false);

  // control pip

  useEffect(() => {
    if (!videoRef.current || !pip) {
      return;
    }

    videoRef.current.requestPictureInPicture();
  }, [pip, videoRef]);

  // control volume

  useEffect(() => {
    if (!videoRef.current || volume == undefined) {
      return;
    }

    videoRef.current.volume = volume;
  }, [volume, videoRef]);

  const handleLoadedData = () => {
    if (videoRef.current) {
      setFullResolution?.({
        width: videoRef.current.videoWidth,
        height: videoRef.current.videoHeight,
      });
    }
    onPlaying?.();
  };

  // stats and health samples

  const onHealthSampleRef = useRef(onHealthSample);
  useEffect(() => {
    onHealthSampleRef.current = onHealthSample;
  }, [onHealthSample]);
  const sampleHealth = onHealthSample !== undefined;

  useEffect(() => {
    if (!peer || (!getStats && !sampleHealth)) return;

    let lastBytesReceived = 0;
    let lastTimestamp = 0;
    let lastFreezeSeconds: number | undefined;
    let lastJitterDelay = 0;
    let lastJitterEmitted = 0;

    const interval = setInterval(async () => {
      if (
        peer.connectionState !== "closed" &&
        videoRef.current &&
        !videoRef.current.paused
      ) {
        const report = await peer.getStats();
        let bytesReceived = 0;
        let timestamp = 0;
        let framesReceived = 0;
        let framesDecoded = 0;
        let freezeSeconds: number | undefined;
        let jitterDelay = 0;
        let jitterEmitted = 0;

        report.forEach((stat) => {
          if (stat.type === "inbound-rtp" && stat.kind === "video") {
            bytesReceived = stat.bytesReceived;
            timestamp = stat.timestamp;
            framesReceived = stat.framesReceived;
            framesDecoded = stat.framesDecoded;
            freezeSeconds = stat.totalFreezesDuration;
            jitterDelay = stat.jitterBufferDelay ?? 0;
            jitterEmitted = stat.jitterBufferEmittedCount ?? 0;
          }
        });

        const emitted = jitterEmitted - lastJitterEmitted;
        const bufferDelay =
          emitted > 0
            ? ((jitterDelay - lastJitterDelay) / emitted) * 1000
            : undefined;
        lastJitterDelay = jitterDelay;
        lastJitterEmitted = jitterEmitted;

        const timeDiff = (timestamp - lastTimestamp) / 1000; // in seconds

        if (getStats) {
          const bitrate =
            timeDiff > 0
              ? (bytesReceived - lastBytesReceived) / timeDiff / 1000
              : 0; // in kBps

          setStats?.({
            streamType: "WebRTC",
            bandwidth: Math.round(bitrate),
            totalFrames: framesReceived,
            droppedFrames: undefined,
            decodedFrames: framesDecoded,
            droppedFrameRate: undefined,
            bufferDelay,
          });
        }

        if (
          sampleHealth &&
          lastTimestamp > 0 &&
          timeDiff > 0 &&
          document.visibilityState === "visible"
        ) {
          // freeze time does not depend on the camera's frame rate. A
          // freeze is credited only when it ends, so media goes negative
          // to carry its full length. Browsers without the field report
          // full delivery and rely on the stall watchdog
          const frozen =
            freezeSeconds !== undefined && lastFreezeSeconds !== undefined
              ? Math.max(0, freezeSeconds - lastFreezeSeconds)
              : 0;

          onHealthSampleRef.current?.({
            bytes: bytesReceived - lastBytesReceived,
            mediaSeconds: timeDiff - frozen,
            wallSeconds: timeDiff,
          });
        }

        lastBytesReceived = bytesReceived;
        lastTimestamp = timestamp;
        lastFreezeSeconds = freezeSeconds;
      }
    }, 1000);

    return () => {
      clearInterval(interval);
      if (getStats) {
        setStats?.({
          streamType: "-",
          bandwidth: 0,
          totalFrames: 0,
          droppedFrames: undefined,
          decodedFrames: 0,
          droppedFrameRate: 0,
        });
      }
    };
    // setStats is the parent's and need not restart sampling
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [peer, getStats, sampleHealth]);

  return (
    <video
      ref={videoRef}
      className={className}
      controls={iOSCompatControls}
      autoPlay
      playsInline
      muted={!audioEnabled}
      onLoadedData={handleLoadedData}
      onClick={
        iOSCompatFullScreen
          ? () => setiOSCompatControls(!iOSCompatControls)
          : undefined
      }
      onError={(e) => {
        if (
          // @ts-expect-error code does exist
          e.target.error.code == MediaError.MEDIA_ERR_NETWORK
        ) {
          handleError("startup", "Browser reported a network error.");
        }
      }}
    />
  );
}
