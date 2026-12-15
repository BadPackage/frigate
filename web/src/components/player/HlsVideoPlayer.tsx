import {
  MutableRefObject,
  ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import Hls, { HlsConfig } from "hls.js";
import { isDesktop, isMobile } from "react-device-detect";
import { TransformComponent, TransformWrapper } from "react-zoom-pan-pinch";
import VideoControls from "./VideoControls";
import { VideoResolutionType } from "@/types/live";
import { toast } from "sonner";
import { useOverlayState } from "@/hooks/use-overlay-state";
import { useUserPersistence } from "@/hooks/use-user-persistence";
import { cn } from "@/lib/utils";
import { ASPECT_VERTICAL_LAYOUT, RecordingPlayerError } from "@/types/record";
import { useTranslation } from "react-i18next";
import ObjectTrackOverlay from "@/components/overlay/ObjectTrackOverlay";

// Android native hls does not seek correctly
const USE_NATIVE_HLS = false;
const HLS_MIME_TYPE = "application/vnd.apple.mpegurl" as const;
const DEFAULT_MAX_BUFFER_LENGTH_S = 10;
const DEFAULT_MAX_BUFFER_SIZE_B = 20 * 1000 * 1000;
// Media buffered ahead of and behind the playhead, in bytes, while playing
// faster than 1x. Together they stay well under the browser's SourceBuffer
// quota (about 150 MB for video in Chrome); past it every append fails and
// hls.js flushes and refetches, stalling at the rates the buffer is for.
const SCALED_FORWARD_BUFFER_B = 60 * 1000 * 1000;
const SCALED_BACK_BUFFER_B = 30 * 1000 * 1000;

// Played fast, a high resolution stream can need more frames decoded per
// second than the browser manages: playback then stalls with plenty
// buffered and no loading indicator. A stall like that switches to
// keyframes-only segments (the VOD server's keyframes=1) until the rate
// drops below the one it happened at. From KEY_FRAMES_ANY_STALL_RATE up
// any stall during playback does, since keyframes also cut the bytes a
// connection has to carry at that rate several times over.
const DECODE_BOUND_AHEAD_S = 2;
const KEY_FRAMES_ANY_STALL_RATE = 4;
// a seek decodes from the keyframe before its target, so the stall right
// after one says nothing about keeping up
const SEEK_SETTLE_MS = 1000;
// A rate change can briefly starve the decoder while the buffer refills.
// Only discard full-frame media if playback stays blocked.
const KEY_FRAMES_STALL_MS = 500;
const MEDIA_SEGMENT_URL = /\.m4s(\?|$)/;

function playlistStream(playlist: string): string {
  return playlist.match(/\/vod\/[^/]+\/(main|sub)\/start\//)?.[1] ?? "auto";
}

function keyFramesOnlyUrl(url: string): string {
  return `${url}${url.includes("?") ? "&" : "?"}keyframes=1`;
}

function bufferedAhead(video: HTMLVideoElement): number {
  const time = video.currentTime;

  for (let i = 0; i < video.buffered.length; i++) {
    if (video.buffered.start(i) <= time && video.buffered.end(i) >= time) {
      return video.buffered.end(i) - time;
    }
  }

  return 0;
}

/**
 * Buffer targets for a playback rate. hls.js counts its forward buffer in
 * media seconds, so at 16x the 1x buffer drains in a sixteenth of the wall
 * time and is scaled with the rate. Media seconds cost bytes at the
 * stream's bitrate, so the scaled targets are capped in bytes once the
 * bitrate is known.
 */
function scaledBufferConfig(
  baseLength: number,
  playbackRate: number,
  bitrate: number | undefined,
): Pick<
  HlsConfig,
  | "maxBufferLength"
  | "maxBufferSize"
  | "maxMaxBufferLength"
  | "backBufferLength"
> {
  const scale = Math.max(1, playbackRate);
  const known = bitrate !== undefined && bitrate > 0;
  const bytesToSeconds = (bytes: number) =>
    known ? Math.max(baseLength, (8 * bytes) / bitrate) : Infinity;
  const forwardCap = bytesToSeconds(SCALED_FORWARD_BUFFER_B);

  return {
    maxBufferLength: Math.min(baseLength * scale, forwardCap),
    // hls.js buffers whichever of length and size reaches further, so the
    // size stays at its 1x value and the length carries the scaling
    maxBufferSize: DEFAULT_MAX_BUFFER_SIZE_B,
    maxMaxBufferLength: Math.min(600, forwardCap),
    backBufferLength:
      scale > 1 ? bytesToSeconds(SCALED_BACK_BUFFER_B) : Infinity,
  };
}

const unsupportedErrorCodes: number[] = [
  MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED,
  MediaError.MEDIA_ERR_DECODE,
];

export interface HlsSource {
  playlist: string;
  startPosition?: number;
}

type HlsVideoPlayerProps = {
  videoRef: MutableRefObject<HTMLVideoElement | null>;
  containerRef?: React.MutableRefObject<HTMLDivElement | null>;
  visible: boolean;
  currentSource: HlsSource;
  hotKeys: boolean;
  supportsFullscreen: boolean;
  fullscreen: boolean;
  frigateControls?: boolean;
  hideControls?: boolean;
  inpointOffset?: number;
  onClipEnded?: (currentTime: number) => void;
  onClipPrevious?: (diff: number) => void;
  onPlayerLoaded?: () => void;
  onTimeUpdate?: (time: number) => void;
  onPlaying?: () => void;
  onSeekToTime?: (timestamp: number, play?: boolean) => void;
  setFullResolution?: React.Dispatch<React.SetStateAction<VideoResolutionType>>;
  onSnapshot?: (playTime: number) => Promise<void> | void;
  toggleFullscreen?: () => void;
  onError?: (error: RecordingPlayerError) => void;
  onStallStart?: () => void;
  onStallEnd?: () => void;
  onSeekStart?: () => void;
  // demand: how many times the level's bitrate playback needs now, from
  // the playback rate and keyframes-only segments
  onBandwidthSample?: (
    estimateBps: number,
    levelBitrateBps?: number,
    demand?: number,
  ) => void;
  onFatalNetworkError?: () => boolean;
  onFatalCodecError?: () => boolean;
  initialBandwidthEstimate?: number;
  bufferLength?: number;
  isDetailMode?: boolean;
  camera?: string;
  currentTimeOverride?: number;
  transformedOverlay?: ReactNode;
};

export default function HlsVideoPlayer({
  videoRef,
  containerRef,
  visible,
  currentSource,
  hotKeys,
  supportsFullscreen,
  fullscreen,
  frigateControls = true,
  hideControls = false,
  inpointOffset = 0,
  onClipEnded,
  onClipPrevious,
  onPlayerLoaded,
  onTimeUpdate,
  onPlaying,
  onSeekToTime,
  setFullResolution,
  onSnapshot,
  toggleFullscreen,
  onError,
  onStallStart,
  onStallEnd,
  onSeekStart,
  onBandwidthSample,
  onFatalNetworkError,
  onFatalCodecError,
  initialBandwidthEstimate,
  bufferLength,
  isDetailMode = false,
  camera,
  currentTimeOverride,
  transformedOverlay,
}: HlsVideoPlayerProps) {
  const { t } = useTranslation("components/player");

  // for detail stream context in History
  const currentTime = currentTimeOverride;

  // playback

  const hlsRef = useRef<Hls>(undefined);
  // kept in a ref so changing callback identities do not recreate the
  // Hls instance; the setup effect must only re-run on source changes
  const qualitySignalsRef = useRef({
    onStallStart,
    onStallEnd,
    onSeekStart,
    onBandwidthSample,
    onFatalNetworkError,
    onFatalCodecError,
    initialBandwidthEstimate,
  });
  // must resolve before the first render: a mount-effect flip would run
  // the first source effect in native mode, briefly handing iOS a native
  // HLS src that hls.js then tears away mid-load
  const [useHlsCompat, setUseHlsCompat] = useState(() => {
    if (
      USE_NATIVE_HLS &&
      document.createElement("video").canPlayType(HLS_MIME_TYPE)
    ) {
      return false;
    }
    return Hls.isSupported();
  });
  const [loadedMetadata, setLoadedMetadata] = useState(false);
  const bufferTimeout = useRef<NodeJS.Timeout>(undefined);
  const keyFramesTimeout = useRef<NodeJS.Timeout>(undefined);
  const clearStallTimers = useCallback(() => {
    clearTimeout(bufferTimeout.current);
    clearTimeout(keyFramesTimeout.current);
    bufferTimeout.current = undefined;
    keyFramesTimeout.current = undefined;
  }, []);

  useEffect(() => clearStallTimers, [currentSource, clearStallTimers]);
  // native HLS playback has no MSE, so it recovers from pipeline errors
  // by reloading the source; one attempt per source
  const nativeRetryRef = useRef(0);
  // a ref rather than an effect-scoped counter so the element error
  // handler can hold its toast while a recovery is still possible
  const mediaRecoveryBudgetRef = useRef(0);
  // hls.js and the element can both report one failure, so each source
  // toasts at most once
  const failureReportedRef = useRef(false);

  const reportPlaybackFailure = useCallback(
    (code: number, message: string) => {
      if (failureReportedRef.current) {
        return;
      }

      failureReportedRef.current = true;
      toast.error(t("toast.error.playRecordingsFailed", { code, message }), {
        position: "top-center",
      });
    },
    [t],
  );
  const reportPlaybackFailureRef = useRef(reportPlaybackFailure);

  useEffect(() => {
    reportPlaybackFailureRef.current = reportPlaybackFailure;
  }, [reportPlaybackFailure]);

  // a quality switch changes the buffer length a commit before the new
  // source arrives, so it updates the live instance instead of rebuilding
  // it on the outgoing playlist
  const bufferLengthRef = useRef(bufferLength);

  const applyBufferConfig = useCallback(() => {
    const hls = hlsRef.current;
    if (!hls) {
      return;
    }

    Object.assign(
      hls.config,
      scaledBufferConfig(
        bufferLengthRef.current ?? DEFAULT_MAX_BUFFER_LENGTH_S,
        videoRef.current?.playbackRate ?? 1,
        hls.levels?.[0]?.bitrate,
      ),
    );
  }, [hlsRef, videoRef]);

  useEffect(() => {
    bufferLengthRef.current = bufferLength;
    applyBufferConfig();
  }, [bufferLength, applyBufferConfig]);

  const keyFramesOnlyRef = useRef(false);
  const keyFramesRateRef = useRef(0);
  const lastSeekRef = useRef(0);
  const playedRef = useRef(false);
  const streamRef = useRef<string>(undefined);

  const setKeyFramesOnly = useCallback(
    (on: boolean) => {
      if (keyFramesOnlyRef.current === on) {
        return;
      }

      keyFramesOnlyRef.current = on;
      keyFramesRateRef.current = on ? (videoRef.current?.playbackRate ?? 1) : 0;

      // Everything buffered goes and loads again in the new form, and the
      // seek in place restarts the decoder: one that already read past
      // replaced media waits for it forever, or keeps showing one picture
      // per keyframe at the slower rate
      const hls = hlsRef.current;
      const video = videoRef.current;
      if (hls && video) {
        const time = video.currentTime;
        hls.currentLevel = Math.max(0, hls.currentLevel);
        video.currentTime = time;
      }
    },
    [hlsRef, videoRef],
  );

  const onRateChange = useCallback(() => {
    clearStallTimers();
    applyBufferConfig();

    const rate = videoRef.current?.playbackRate ?? 1;
    if (keyFramesOnlyRef.current && rate < keyFramesRateRef.current) {
      setKeyFramesOnly(false);
    }
  }, [applyBufferConfig, clearStallTimers, setKeyFramesOnly, videoRef]);

  const applyVideoDimensions = useCallback(
    (width: number, height: number) => {
      if (setFullResolution) {
        setFullResolution({ width, height });
      }
      setVideoDimensions({ width, height });
      if (height > 0) {
        setTallCamera(width / height < ASPECT_VERTICAL_LAYOUT);
      }
    },
    [setFullResolution],
  );

  const handleLoadedMetadata = useCallback(() => {
    setLoadedMetadata(true);
    if (!videoRef.current) {
      return;
    }

    const width = videoRef.current.videoWidth;
    const height = videoRef.current.videoHeight;

    // iOS Safari occasionally reports 0x0 for videoWidth/videoHeight
    // Poll with requestAnimationFrame until dimensions become available (or timeout).
    if (width > 0 && height > 0) {
      applyVideoDimensions(width, height);
      return;
    }

    let attempts = 0;
    const maxAttempts = 120; // ~2 seconds at 60fps
    const tryGetDims = () => {
      if (!videoRef.current) return;
      const w = videoRef.current.videoWidth;
      const h = videoRef.current.videoHeight;
      if (w > 0 && h > 0) {
        applyVideoDimensions(w, h);
        return;
      }
      if (attempts < maxAttempts) {
        attempts += 1;
        requestAnimationFrame(tryGetDims);
      }
    };
    requestAnimationFrame(tryGetDims);
  }, [videoRef, applyVideoDimensions]);

  useEffect(() => {
    qualitySignalsRef.current = {
      onStallStart,
      onStallEnd,
      onSeekStart,
      onBandwidthSample,
      onFatalNetworkError,
      onFatalCodecError,
      initialBandwidthEstimate,
    };
  }, [
    onStallStart,
    onStallEnd,
    onSeekStart,
    onBandwidthSample,
    onFatalNetworkError,
    onFatalCodecError,
    initialBandwidthEstimate,
  ]);

  useEffect(() => {
    if (!videoRef.current) {
      return;
    }

    // loadedMetadata is intentionally NOT reset here: on a source swap
    // the element already holds a decoded frame, and keeping it visible
    // bridges the gap while the new source loads
    const currentPlaybackRate = videoRef.current.playbackRate;
    failureReportedRef.current = false;
    playedRef.current = false;

    const stream = playlistStream(currentSource.playlist);
    if (streamRef.current !== stream) {
      streamRef.current = stream;
      keyFramesOnlyRef.current = false;
      keyFramesRateRef.current = 0;
    }

    if (!useHlsCompat) {
      nativeRetryRef.current = 0;
      mediaRecoveryBudgetRef.current = 0;
      videoRef.current.src = currentSource.playlist;
      videoRef.current.load();
      return;
    }

    // Base HLS configuration
    const hlsConfig: Partial<HlsConfig> = {
      ...scaledBufferConfig(
        bufferLengthRef.current ?? DEFAULT_MAX_BUFFER_LENGTH_S,
        currentPlaybackRate,
        undefined,
      ),
      startPosition: currentSource.startPosition,
      xhrSetup: (xhr, url) => {
        if (keyFramesOnlyRef.current && MEDIA_SEGMENT_URL.test(url)) {
          xhr.open("GET", keyFramesOnlyUrl(url), true);
        }
      },
    };

    // every quality switch and chunk change recreates the instance, so
    // seed it to keep measured throughput across source swaps
    const seedEstimate = qualitySignalsRef.current.initialBandwidthEstimate;
    if (seedEstimate !== undefined && seedEstimate > 0) {
      hlsConfig.abrEwmaDefaultEstimate = seedEstimate;
    }

    const hls = new Hls(hlsConfig);
    hlsRef.current = hls;
    let networkRecoveryAttempts = 0;
    mediaRecoveryBudgetRef.current = 1;
    hls.on(Hls.Events.ERROR, (_event, data) => {
      if (data.fatal) {
        if (data.type === Hls.ErrorTypes.NETWORK_ERROR) {
          // prefer a quality downswitch; fall back to restarting loading
          const handled =
            qualitySignalsRef.current.onFatalNetworkError?.() ?? false;
          if (!handled && networkRecoveryAttempts < 2) {
            networkRecoveryAttempts += 1;
            hls.startLoad();
          }
        } else if (data.type === Hls.ErrorTypes.MEDIA_ERROR) {
          // retrying the same codec cannot succeed, so a codec error
          // prefers a quality downswitch over recovery
          const isCodecError =
            data.details ===
              Hls.ErrorDetails.BUFFER_INCOMPATIBLE_CODECS_ERROR ||
            data.details === Hls.ErrorDetails.BUFFER_ADD_CODEC_ERROR;
          if (isCodecError) {
            // with no stream to fall back to, the element may never raise
            // an error of its own, so report the failure here
            if (!qualitySignalsRef.current.onFatalCodecError?.()) {
              reportPlaybackFailureRef.current(
                MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED,
                data.details,
              );
            }
            return;
          }
          if (mediaRecoveryBudgetRef.current > 0) {
            mediaRecoveryBudgetRef.current -= 1;
            hls.recoverMediaError();
          }
        }
        return;
      }

      // hls.js reports each stall episode only once, so STALL_RESOLVED
      // below is what closes it
      if (data.details === Hls.ErrorDetails.BUFFER_STALLED_ERROR) {
        qualitySignalsRef.current.onStallStart?.();
      }
    });
    hls.on(Hls.Events.STALL_RESOLVED, () => {
      qualitySignalsRef.current.onStallEnd?.();
    });
    // the master playlist carries the bitrate the byte caps need
    hls.on(Hls.Events.MANIFEST_PARSED, applyBufferConfig);
    hls.on(Hls.Events.FRAG_LOADED, (_event, data) => {
      // manifests are single-variant, so the bitrate is always level 0
      const bitrate = hls.levels?.[0]?.bitrate || undefined;
      const rate = videoRef.current?.playbackRate ?? 1;
      // keyframes only carry a share of the stream's bytes, measured on
      // the segment just loaded
      const { duration } = data.frag;
      const share =
        keyFramesOnlyRef.current && bitrate && duration > 0
          ? Math.min(1, (8 * data.frag.stats.loaded) / duration / bitrate)
          : 1;
      qualitySignalsRef.current.onBandwidthSample?.(
        hls.bandwidthEstimate,
        bitrate,
        rate * share,
      );
    });
    hls.attachMedia(videoRef.current);
    hls.loadSource(currentSource.playlist);
    videoRef.current.playbackRate = currentPlaybackRate;

    return () => {
      // we must destroy the hlsRef every time the source changes
      // so that we can create a new HLS instance with startPosition
      // set at the optimal point in time
      if (hlsRef.current) {
        hlsRef.current.destroy();
      }
    };
  }, [videoRef, hlsRef, useHlsCompat, currentSource, applyBufferConfig]);

  // state handling

  const onPlayPause = useCallback(
    (play: boolean) => {
      if (!videoRef.current) {
        return;
      }

      if (play) {
        videoRef.current.play();
      } else {
        videoRef.current.pause();
      }
    },
    [videoRef],
  );

  // controls

  const [tallCamera, setTallCamera] = useState(false);
  const [isPlaying, setIsPlaying] = useState(true);
  const [persistedMuted, setPersistedMuted] = useUserPersistence(
    "hlsPlayerMuted",
    true,
  );
  const [temporaryMuted, setTemporaryMuted] = useState(false);
  const [volume, setVolume] = useOverlayState("playerVolume", 1.0);
  const [defaultPlaybackRate] = useUserPersistence("playbackRate", 1);
  const [playbackRate, setPlaybackRate] = useOverlayState(
    "playbackRate",
    defaultPlaybackRate ?? 1,
  );
  const [mobileCtrlTimeout, setMobileCtrlTimeout] = useState<NodeJS.Timeout>();
  const [controls, setControls] = useState(isMobile);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [isSnapshotLoading, setIsSnapshotLoading] = useState(false);
  const [zoomScale, setZoomScale] = useState(1.0);
  const [videoDimensions, setVideoDimensions] = useState<{
    width: number;
    height: number;
  }>({ width: 0, height: 0 });

  const muted = persistedMuted || temporaryMuted;

  const onSetMuted = useCallback(
    (muted: boolean) => {
      setTemporaryMuted(false);
      setPersistedMuted(muted);
    },
    [setPersistedMuted],
  );

  useEffect(() => {
    if (!isDesktop) {
      return;
    }

    const callback = (e: MouseEvent) => {
      if (!videoRef.current) {
        return;
      }

      const rect = videoRef.current.getBoundingClientRect();

      if (
        e.clientX > rect.left &&
        e.clientX < rect.right &&
        e.clientY > rect.top &&
        e.clientY < rect.bottom
      ) {
        setControls(true);
      } else {
        setControls(controlsOpen);
      }
    };
    window.addEventListener("mousemove", callback);
    return () => {
      window.removeEventListener("mousemove", callback);
    };
  }, [videoRef, controlsOpen]);

  const getVideoTime = useCallback(() => {
    const currentTime = videoRef.current?.currentTime;

    if (!currentTime) {
      return undefined;
    }

    return currentTime + inpointOffset;
  }, [videoRef, inpointOffset]);

  const handleSnapshot = useCallback(async () => {
    const frameTime = getVideoTime();

    if (!frameTime || !onSnapshot) {
      return;
    }

    setIsSnapshotLoading(true);
    try {
      await onSnapshot(frameTime);
    } finally {
      setIsSnapshotLoading(false);
    }
  }, [getVideoTime, onSnapshot]);

  return (
    <TransformWrapper
      minScale={1.0}
      wheel={{ step: 0.005 }}
      onZoom={(zoom) => setZoomScale(zoom.state.scale)}
      disabled={!frigateControls}
    >
      {frigateControls && (
        <VideoControls
          className={cn(
            "absolute left-1/2 z-50 -translate-x-1/2",
            tallCamera ? "bottom-12" : "bottom-5",
          )}
          video={videoRef.current}
          isPlaying={isPlaying}
          show={visible && !hideControls && (controls || controlsOpen)}
          muted={muted}
          volume={volume}
          features={{
            volume: true,
            seek: true,
            playbackRate: true,
            snapshot: !!onSnapshot,
            fullscreen: supportsFullscreen,
          }}
          setControlsOpen={setControlsOpen}
          setMuted={onSetMuted}
          playbackRate={playbackRate ?? 1}
          hotKeys={hotKeys}
          onPlayPause={onPlayPause}
          onSeek={(diff) => {
            const currentTime = videoRef.current?.currentTime;

            if (!videoRef.current || currentTime == undefined) {
              return;
            }

            const newTime = currentTime + diff;

            if (newTime < 0 && onClipPrevious) {
              onClipPrevious(diff);
            } else {
              videoRef.current.currentTime = Math.max(0, newTime);
            }
          }}
          onSetPlaybackRate={(rate) => {
            setPlaybackRate(rate, true);

            if (videoRef.current) {
              videoRef.current.playbackRate = rate;
            }
          }}
          onSnapshot={onSnapshot ? handleSnapshot : undefined}
          snapshotLoading={isSnapshotLoading}
          fullscreen={fullscreen}
          toggleFullscreen={toggleFullscreen}
          containerRef={containerRef}
        />
      )}
      <TransformComponent
        wrapperStyle={{
          display: visible ? undefined : "none",
          width: "100%",
          height: "100%",
        }}
        wrapperProps={{
          onClick: isDesktop ? undefined : () => setControls(!controls),
        }}
        contentStyle={{
          width: "100%",
          height: isMobile ? "100%" : undefined,
        }}
      >
        <div className="relative size-full">
          {transformedOverlay}
          {isDetailMode &&
            camera &&
            currentTime != null &&
            loadedMetadata &&
            videoDimensions.width > 0 &&
            videoDimensions.height > 0 && (
              <div
                className={cn(
                  "absolute inset-0 z-50",
                  isDesktop
                    ? "size-full"
                    : "mx-auto flex items-center justify-center portrait:max-h-[50dvh]",
                )}
                style={{
                  aspectRatio: `${videoDimensions.width} / ${videoDimensions.height}`,
                }}
              >
                <ObjectTrackOverlay
                  camera={camera}
                  showBoundingBoxes={!isPlaying}
                  currentTime={currentTime}
                  videoWidth={videoDimensions.width}
                  videoHeight={videoDimensions.height}
                  className="absolute inset-0 z-10"
                  onSeekToTime={(timestamp, play) => {
                    if (onSeekToTime) {
                      onSeekToTime(timestamp, play);
                    }
                  }}
                />
              </div>
            )}
          <video
            ref={videoRef}
            className={`size-full rounded-lg bg-black md:rounded-2xl ${loadedMetadata ? "" : "invisible"} cursor-pointer`}
            preload="auto"
            autoPlay
            controls={!frigateControls}
            playsInline
            muted={muted}
            onClick={
              isDesktop
                ? () => {
                    if (zoomScale == 1.0) onPlayPause(!isPlaying);
                  }
                : undefined
            }
            onVolumeChange={() => {
              if (!videoRef.current) {
                return;
              }

              setVolume(videoRef.current.volume ?? 1.0, true);

              if (frigateControls) {
                if (videoRef.current.muted && !persistedMuted) {
                  setTemporaryMuted(true);
                } else if (!videoRef.current.muted && temporaryMuted) {
                  setTemporaryMuted(false);
                }
              } else {
                setPersistedMuted(videoRef.current.muted);
              }
            }}
            onPlay={() => {
              setIsPlaying(true);

              if (isMobile) {
                setControls(true);
                setMobileCtrlTimeout(
                  setTimeout(() => setControls(false), 4000),
                );
              }
            }}
            onRateChange={onRateChange}
            onPlaying={() => {
              clearStallTimers();
              playedRef.current = true;
              qualitySignalsRef.current.onStallEnd?.();
              onPlaying?.();
            }}
            onPause={() => {
              setIsPlaying(false);
              clearStallTimers();

              // paused time must never count as stall time
              qualitySignalsRef.current.onStallEnd?.();

              if (isMobile && mobileCtrlTimeout) {
                clearTimeout(mobileCtrlTimeout);
              }
            }}
            onSeeking={() => {
              clearStallTimers();
              lastSeekRef.current = Date.now();
              // iOS ManagedMediaSource gates hls.js fragment loading off
              // while paused and never resumes it on seek, so a seek
              // into unbuffered media would never complete
              hlsRef.current?.resumeBuffering();
              qualitySignalsRef.current.onSeekStart?.();
            }}
            onWaiting={() => {
              const video = videoRef.current;
              if (!video || video.paused) {
                return;
              }

              if (
                useHlsCompat &&
                playedRef.current &&
                !keyFramesOnlyRef.current &&
                !keyFramesTimeout.current &&
                video.playbackRate > 1 &&
                Date.now() - lastSeekRef.current > SEEK_SETTLE_MS &&
                (video.playbackRate >= KEY_FRAMES_ANY_STALL_RATE ||
                  bufferedAhead(video) >= DECODE_BOUND_AHEAD_S)
              ) {
                const rate = video.playbackRate;
                keyFramesTimeout.current = setTimeout(() => {
                  keyFramesTimeout.current = undefined;
                  if (
                    !video.paused &&
                    !video.seeking &&
                    video.playbackRate === rate
                  ) {
                    setKeyFramesOnly(true);
                  }
                }, KEY_FRAMES_STALL_MS);
              }

              // the only stall signal under native HLS playback, which
              // emits no hls.js events
              qualitySignalsRef.current.onStallStart?.();

              if (onError && !bufferTimeout.current) {
                bufferTimeout.current = setTimeout(() => {
                  bufferTimeout.current = undefined;
                  if (
                    document.visibilityState === "visible" &&
                    videoRef.current
                  ) {
                    onError("stalled");
                  }
                }, 3000);
              }
            }}
            onProgress={() => {
              clearTimeout(bufferTimeout.current);
              bufferTimeout.current = undefined;
            }}
            onTimeUpdate={() => {
              if (!onTimeUpdate) {
                return;
              }

              const frameTime = getVideoTime();

              if (frameTime) {
                onTimeUpdate(frameTime);
              }
            }}
            onLoadedData={() => {
              onPlayerLoaded?.();
              handleLoadedMetadata();

              if (videoRef.current) {
                if (playbackRate) {
                  videoRef.current.playbackRate = playbackRate;
                }

                if (volume) {
                  videoRef.current.volume = volume;
                }
              }
            }}
            onEnded={() => {
              if (onClipEnded) {
                onClipEnded(getVideoTime() ?? 0);
              }
            }}
            onError={(e) => {
              const mediaError = (e.target as HTMLVideoElement).error;

              if (!mediaError) {
                return;
              }

              // an intentional source swap aborts the in-flight load;
              // that abort is not an error the user can act on
              if (mediaError.code === MediaError.MEDIA_ERR_ABORTED) {
                return;
              }

              // hold the toast while the fatal handler still has a retry
              // left; a failed recovery raises a second element error
              if (hlsRef.current && mediaRecoveryBudgetRef.current > 0) {
                return;
              }

              if (!hlsRef.current && videoRef.current) {
                if (
                  unsupportedErrorCodes.includes(mediaError.code) &&
                  Hls.isSupported()
                ) {
                  setLoadedMetadata(false);
                  setUseHlsCompat(true);
                  return;
                }

                // native pipeline errors around source swaps are usually
                // transient, and hls.js is no fallback without MSE
                if (nativeRetryRef.current < 1) {
                  nativeRetryRef.current += 1;
                  videoRef.current.load();
                  return;
                }
              }

              reportPlaybackFailure(mediaError.code, mediaError.message);
            }}
          />
        </div>
      </TransformComponent>
    </TransformWrapper>
  );
}
