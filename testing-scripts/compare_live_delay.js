// Paste into DevTools on the single-camera Live view. Keep the tab visible.
// Uses the existing video and local detection snapshots. No images are saved.
(async () => {
  const camera = "room_main";
  const videos = [...document.querySelectorAll("video")].filter(
    (v) => !v.paused && v.videoWidth && v.getClientRects().length,
  );
  if (videos.length !== 1 || document.fullscreenElement)
    return "Open one playing camera and exit fullscreen first.";
  const video = videos[0];
  const url = new URL(window.baseUrl || "/", location.origin);
  if (url.origin !== location.origin) return "Unexpected Frigate base URL.";
  url.pathname =
    url.pathname.replace(/\/?$/, "/") +
    "api/" +
    encodeURIComponent(camera) +
    "/latest.jpg";
  url.search = "?height=240&store=0";
  const panel = document.createElement("div");
  panel.style.cssText =
    "position:fixed;inset:5%;z-index:2147483647;background:#111;color:white;padding:16px;text-align:center;overflow:auto;font:18px system-ui";
  const cue = document.createElement("div");
  cue.style.cssText = "font-size:26px;margin:12px";
  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:12px;justify-content:center";
  const close = document.createElement("button");
  close.textContent = "Close";
  close.style.cssText =
    "padding:8px 18px;background:#444;color:white;border-radius:6px";
  close.onclick = () => panel.remove();
  panel.append(close, cue, row);
  document.body.append(panel);
  const started = performance.now();
  const end = started + 24000;
  function feed(label) {
    const box = document.createElement("div");
    box.style.width = "48%";
    const title = document.createElement("div");
    title.textContent = label;
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = Math.round((320 * video.videoHeight) / video.videoWidth);
    canvas.style.width = "100%";
    box.append(title, canvas);
    row.append(box);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const samples = [];
    const small = document.createElement("canvas");
    small.width = 48;
    small.height = 36;
    const reduced = small.getContext("2d", { willReadFrequently: true });
    function draw(image) {
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      reduced.drawImage(canvas, 0, 0, 48, 36);
      const pixels = reduced.getImageData(0, 0, 48, 36).data;
      const values = new Float32Array(48 * 36);
      for (let i = 0; i < values.length; i++) values[i] = pixels[4 * i + 1];
      samples.push({ time: performance.now() - started, values });
    }
    return { draw, samples };
  }

  // Subtract each pixel's own average so walls and other stationary areas
  // don't dominate the match. Keep changes localized to small moving objects.
  function center(samples) {
    const mean = new Float32Array(samples[0].values.length);
    for (const { values } of samples)
      for (let i = 0; i < mean.length; i++)
        mean[i] += values[i] / samples.length;
    for (const sample of samples) {
      let energy = 0;
      for (let i = 0; i < mean.length; i++) {
        const delta = sample.values[i] - mean[i];
        const value = Math.sign(delta) * Math.max(0, Math.abs(delta) - 2);
        sample.values[i] = value;
        energy += value * value;
      }
      sample.energy = energy;
    }
  }

  function compare(live, detect) {
    const fallback = {
      liveBehindDetectionMs: null,
      note: "No unique match. Compare the two views visually.",
    };
    if (live.length < 100 || detect.length < 40)
      return { ...fallback, note: "Too few video or snapshot samples." };
    center(live);
    center(detect);
    const scores = [];
    // Compare each snapshot to the closest video sample at each candidate lag.
    for (let lag = -6000; lag <= 6000; lag += 50) {
      let index = 0,
        dot = 0,
        left = 0,
        right = 0,
        count = 0;
      for (const d of detect) {
        const target = d.time + lag;
        while (index + 1 < live.length && live[index + 1].time <= target)
          index++;
        const v =
          live[index + 1] &&
          live[index + 1].time - target < target - live[index].time
            ? live[index + 1]
            : live[index];
        if (Math.abs(v.time - target) > 100) continue;
        count++;
        left += v.energy;
        right += d.energy;
        for (let i = 0; i < v.values.length; i++)
          dot += v.values[i] * d.values[i];
      }
      if (count >= 40 && left > 0 && right > 0)
        scores.push({ lag, score: dot / Math.sqrt(left * right) });
    }
    scores.sort((a, b) => b.score - a.score);
    const best = scores[0];
    if (!best || best.score < 0.45 || Math.abs(best.lag) === 6000)
      return fallback;
    const alternative = scores.find((s) => Math.abs(s.lag - best.lag) > 600);
    if (!alternative || best.score - alternative.score < 0.06) return fallback;
    return {
      liveBehindDetectionMs: best.lag,
      note: "Positive means the live player showed movement later. Approximate, relative timing only.",
    };
  }
  const live = feed("Live player");
  const detect = feed("Detection snapshot");
  const requests = [];
  let busy = false,
    error = "";
  async function snapshot() {
    busy = true;
    const start = performance.now();
    try {
      url.searchParams.set("cache", Date.now());
      const response = await fetch(url, {
        cache: "no-store",
        mode: "same-origin",
        signal: AbortSignal.timeout(2500),
      });
      if (!response.ok || response.headers.has("X-Frigate-Offline"))
        throw new Error();
      const image = await createImageBitmap(await response.blob());
      detect.draw(image);
      image.close();
      requests.push(performance.now() - start);
    } catch {
      error =
        "Detection snapshot unavailable. Check the camera name and connection.";
    } finally {
      busy = false;
    }
  }
  try {
    let next = started;
    while (panel.isConnected && performance.now() < end && !error) {
      if (document.hidden || video.paused)
        return "Interrupted. Keep the player visible and playing.";
      const now = performance.now();
      cue.textContent =
        "Move naturally in view of the camera. " +
        Math.ceil((end - now) / 1000) +
        " s left";
      live.draw(video);
      if (!busy && now >= next) {
        next = now + 200;
        void snapshot();
      }
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    if (!panel.isConnected) return "Canceled.";
    while (busy) await new Promise((resolve) => setTimeout(resolve, 25));
    if (error) return error;
    const result = {
      player:
        video.srcObject instanceof MediaStream ? "MediaStream" : "URL / MSE",
      ...compare(live.samples, detect.samples),
      medianSnapshotRequestMs: Math.round(
        requests.sort((a, b) => a - b)[Math.floor(requests.length / 2)],
      ),
    };
    console.log(JSON.stringify(result, null, 2));
    return result;
  } finally {
    panel.remove();
  }
})();
