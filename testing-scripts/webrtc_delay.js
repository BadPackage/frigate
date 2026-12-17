// Run in DevTools on the single-camera live view. This only reads frame
// timing metadata from existing video elements. It makes no network requests.
(async () => {
  const videos = Array.from(document.querySelectorAll("video")).filter(
    (v) =>
      v.srcObject instanceof MediaStream &&
      v.srcObject.getVideoTracks().length &&
      !v.paused &&
      v.getClientRects().length,
  );
  if (!videos.length)
    return "No playing MediaStream video. Open the WebRTC camera view.";
  if (!videos[0].requestVideoFrameCallback)
    return "Frame timing unavailable in this browser.";

  function summarize(values) {
    if (!values.length) return "unavailable";
    values.sort((a, b) => a - b);
    const percentile = (p) =>
      Math.round(values[Math.floor((values.length - 1) * p)]);
    return {
      samples: values.length,
      medianMs: percentile(0.5),
      p95Ms: percentile(0.95),
    };
  }

  const reports = await Promise.all(
    videos.map(
      (video, index) =>
        new Promise((resolve) => {
          const received = [],
            estimated = [],
            gaps = [];
          let last,
            handle,
            frames = 0;
          function frame(_, metadata) {
            frames++;
            const display = metadata.expectedDisplayTime;
            if (Number.isFinite(metadata.receiveTime))
              received.push(display - metadata.receiveTime);
            // The sender is Frigate. This estimate does not include camera ingest.
            if (Number.isFinite(metadata.captureTime))
              estimated.push(display - metadata.captureTime);
            if (last !== undefined) gaps.push(display - last);
            last = display;
            handle = video.requestVideoFrameCallback(frame);
          }
          handle = video.requestVideoFrameCallback(frame);
          setTimeout(() => {
            video.cancelVideoFrameCallback(handle);
            resolve({
              video: index + 1,
              frames,
              receiveToDisplay: summarize(received),
              estimatedSenderToDisplay: summarize(estimated),
              largestDisplayGapMs: gaps.length
                ? Math.round(Math.max(...gaps))
                : null,
            });
          }, 10000);
        }),
    ),
  );
  const report = JSON.stringify(reports, null, 2);
  console.log(report);
  return report;
})();
