/**
 * Live at the end of the recording timeline -- HIGH tier.
 *
 * The Live button in the recording view switches the main player to the
 * camera's live stream in place instead of leaving for the Live page, and
 * a second press goes back to the newest recordings. Dragging the timeline
 * handlebar to its newest end goes live too.
 */

import { test, expect, type FrigateApp } from "../fixtures/frigate-test";

const playbackTime = Math.floor(Date.now() / 1000) - 300;

async function openRecordingView(
  frigateApp: FrigateApp,
  timestamp: number = playbackTime,
) {
  // The recording view pulls these while the timeline renders; the preview
  // server 500s on them, which the error collector would flag.
  await frigateApp.page.route("**/api/*/recordings**", (route) =>
    route.fulfill({ json: [] }),
  );
  await frigateApp.page.route("**/api/recordings/unavailable**", (route) =>
    route.fulfill({ json: [] }),
  );
  await frigateApp.page.route("**/api/*/recordings/coverage**", (route) =>
    route.fulfill({
      json: {
        spans: [
          {
            start_time: playbackTime - 3600,
            end_time: playbackTime + 600,
            streams: ["main"],
          },
        ],
        codecs_compatible: true,
        streams: {
          main: {
            video_codec: "h264",
            audio_rate: null,
            audio_codec: null,
            has_audio: false,
            bitrate: 2_000_000,
          },
        },
      },
    }),
  );

  await frigateApp.goto(`/review?timestamp=front_door_${timestamp}`);
}

test.describe("Recording view — live at the end of the timeline @high @mobile", () => {
  test("the Live button shows live in place and toggles back", async ({
    frigateApp,
  }) => {
    await openRecordingView(frigateApp);
    const page = frigateApp.page;

    const goLive = page.getByRole("button", { name: "Watch this camera live" });
    await expect(goLive).toBeVisible({ timeout: 10_000 });
    await goLive.click();

    // still the recording view, now with the live badge over the player
    await expect(page).toHaveURL(/\/review/);
    await expect(page.getByText("Live", { exact: true }).first()).toBeVisible();
    const back = page.getByRole("button", { name: "Back to recordings" });
    await expect(back).toBeVisible();

    await back.click();
    await expect(
      page.getByRole("button", { name: "Watch this camera live" }),
    ).toBeVisible();
    await expect(page).toHaveURL(/\/review/);
  });

  test("dragging the handlebar to the newest end goes live", async ({
    frigateApp,
  }) => {
    if (frigateApp.isMobile) {
      test.skip();
      return;
    }

    // a minute back, so the newest end is on screen without scrolling
    await openRecordingView(frigateApp, Math.floor(Date.now() / 1000) - 60);
    const page = frigateApp.page;

    await expect(
      page.getByRole("button", { name: "Watch this camera live" }),
    ).toBeVisible({ timeout: 10_000 });

    const handlebar = page.getByRole("scrollbar").first();
    const box = await handlebar.boundingBox();
    const timeline = await handlebar.locator("..").boundingBox();
    if (!box || !timeline) {
      throw new Error("the timeline has no bounding box");
    }

    const x = box.x + box.width / 2;
    await page.mouse.move(x, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(x, timeline.y + 1, { steps: 20 });
    await page.mouse.up();

    await expect(
      page.getByRole("button", { name: "Back to recordings" }),
    ).toBeVisible({ timeout: 5_000 });
    await expect(page).toHaveURL(/\/review/);
  });
});
