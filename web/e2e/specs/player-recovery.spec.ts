import { test, expect } from "@playwright/test";
import { build } from "esbuild";

// Mount the real players with controllable media events and no camera.
test.beforeEach(async ({ page }) => {
  await page.clock.install();
  await page.route("**/player-test", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.goto("/player-test");
});

async function playerScript(source: string) {
  const bundle = await build({
    stdin: { contents: source, loader: "tsx", resolveDir: process.cwd() },
    bundle: true,
    write: false,
    jsx: "automatic",
    define: { "import.meta.env": "{}", "process.env.NODE_ENV": '"production"' },
  });
  return bundle.outputFiles[0].text;
}

test("WebRTC retries after a disconnected peer and a first-frame timeout @mobile", async ({
  page,
}) => {
  await page.addScriptTag({
    content: await playerScript(`
    import { createRoot } from "react-dom/client";
    import LivePlayer from "./src/components/player/LivePlayer";
    import { WsSendContext } from "./src/api/wsContext";
    import { useState } from "react";
    window.WebSocket = class extends EventTarget { close() {} };
    let count = 0;
    window.RTCPeerConnection = class extends RTCPeerConnection {
      constructor(config) {
        super(config);
        this.id = ++count;
        document.body.dataset.peers = count;
        window.peer = this;
      }
      async getStats() {
        return [{ type: "inbound-rtp", kind: "video", framesDecoded: this.id === 2 ? undefined : Date.now() }];
      }
    };
    function Camera() {
      const [mode, setMode] = useState("webrtc");
      return <LivePlayer streamName="test" preferredLiveMode={mode}
        cameraConfig={{name: "test", live: {streams: {Main:"test"}}, detect: {width:640,height:480}}}
        showStillWithoutActivity={false}
        onError={() => setMode("jsmpeg")} onResetLiveMode={() => setMode("webrtc")} />;
    }
    createRoot(document.body).render(<WsSendContext value={() => {}}><Camera /></WsSendContext>);
  `),
  });
  const body = page.locator("body");
  await expect(body).toHaveAttribute("data-peers", "1");
  await page.clock.runFor(1500);
  await page.evaluate(() => {
    const { peer } = window as Window & { peer: RTCPeerConnection };
    Object.defineProperty(peer, "connectionState", { value: "disconnected" });
    peer.dispatchEvent(new Event("connectionstatechange"));
  });
  await page.clock.runFor(2000);
  await expect(body).toHaveAttribute("data-peers", "1");
  await page.clock.runFor(2000);
  await expect(body).toHaveAttribute("data-peers", "2");
  await page.clock.runFor(6000);
  await expect(body).toHaveAttribute("data-peers", "3");
  await page.clock.runFor(6000);
  await page.locator("video").dispatchEvent("loadeddata");
  await expect(page.locator("video")).not.toHaveClass(/hidden/);
  await page.evaluate(() => {
    const { peer } = window as Window & { peer: RTCPeerConnection };
    Object.defineProperty(peer, "connectionState", { value: "failed" });
    peer.dispatchEvent(new Event("connectionstatechange"));
  });
  await expect(page.locator("video")).toHaveCount(0);
  await page.clock.runFor(61000);
  await expect(body).toHaveAttribute("data-peers", "4");
});

test("Review keeps full frames after a brief wait at 4x @mobile", async ({
  page,
}) => {
  await page.addScriptTag({
    content: await playerScript(`
    import { createRoot } from "react-dom/client";
    import { createRef } from "react";
    import { MemoryRouter } from "react-router-dom";
    import Hls from "hls.js";
    import HlsVideoPlayer from "./src/components/player/HlsVideoPlayer";
    Hls.prototype.attachMedia = function(video) {
      Object.defineProperty(video, "paused", {value: false});
      document.body.dataset.ready = "true";
    };
    Hls.prototype.loadSource = function() {
      window.segment = () => {
        let url = "test.m4s";
        this.config.xhrSetup({open: (_, target) => url = target}, url);
        return url;
      };
    };
    createRoot(document.body).render(<MemoryRouter><HlsVideoPlayer videoRef={createRef()}
      visible frigateControls={false} currentSource={{playlist: "test.m3u8"}} />
      </MemoryRouter>);
  `),
  });
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");
  const video = page.locator("video");
  const rate = (value: number) =>
    video.evaluate((v: HTMLVideoElement, speed) => {
      v.playbackRate = speed;
      v.dispatchEvent(new Event("ratechange"));
    }, value);
  const segment = () =>
    page.evaluate(() =>
      (window as Window & { segment: () => string }).segment(),
    );
  await rate(16);
  await video.dispatchEvent("playing");
  await video.dispatchEvent("waiting");
  await page.clock.runFor(700);
  expect(await segment()).toBe("test.m4s?keyframes=1");
  await rate(0.5);
  await video.dispatchEvent("playing");
  expect(await segment()).toBe("test.m4s");
  await page.clock.runFor(1500);
  await rate(4);
  await video.dispatchEvent("waiting");
  await page.clock.runFor(100);
  await video.dispatchEvent("playing");
  await page.clock.runFor(700);
  expect(await segment()).toBe("test.m4s");
});
