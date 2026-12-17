/**
 * Setup wizard hardware tests -- HIGH tier.
 *
 * Covers the detector step's probed radio list and the models: payload it
 * writes for GPUs and the CPU, the hwaccel step's
 * Auto option writing the preset derived from the chosen hardware, and the
 * completion screen only restarting when a saved step requires it.
 */

import { test, expect } from "../../fixtures/frigate-test";
import type { Page } from "@playwright/test";
import { gotoDetectorStep, installFirstRun } from "../../helpers/setup-wizard";

const NVIDIA_HARDWARE = [
  {
    key: "onnx:nvidia",
    detector: "onnx",
    name: "NVIDIA GeForce RTX 3060",
    units: [{ device: "onnx:0", label: "NVIDIA GeForce RTX 3060" }],
    count: 1,
    unlimited: true,
  },
  {
    key: "cpu",
    detector: "onnx",
    name: "CPU",
    units: [{ device: "onnx:CPU", label: "CPU" }],
    count: 1,
    unlimited: true,
  },
];

type SavedConfig = {
  config_data?: {
    models?: { devices: string[]; path?: string }[];
    detect?: { enabled?: boolean };
    ffmpeg?: { hwaccel_args?: string | string[] };
  };
};

async function captureSaves(page: Page): Promise<SavedConfig[]> {
  const saves: SavedConfig[] = [];
  await page.route("**/api/config/set**", (route) => {
    saves.push(route.request().postDataJSON() as SavedConfig);
    return route.fulfill({ json: { success: true, require_restart: true } });
  });
  return saves;
}

async function captureRestarts(page: Page): Promise<string[]> {
  const calls: string[] = [];
  await page.route("**/api/restart", (route) => {
    calls.push(route.request().url());
    return route.fulfill({ json: { success: true, message: "Restarting" } });
  });
  return calls;
}

test.describe("setup wizard hardware @high @mobile", () => {
  test("lists probed hardware and writes a models config", async ({
    frigateApp,
    page,
  }) => {
    await installFirstRun(frigateApp, page, {
      hwaccel: {
        recommended: "vaapi",
        available: [
          { key: "vaapi", presets: { any: "preset-vaapi" } },
          { key: "nvidia", presets: { any: "preset-nvidia" } },
        ],
      },
    });
    const saves = await captureSaves(page);

    await frigateApp.gotoAndWait("/", "text=Welcome to Frigate");
    await gotoDetectorStep(page);

    // the default hardware mock reports two NVIDIA GPUs and the CPU
    await expect(
      page.getByRole("radio", { name: /NVIDIA GPU \(2\)/ }),
    ).toBeChecked();
    await expect(page.getByText("Recommended")).toBeVisible();
    await page.getByRole("radio", { name: /^CPU/ }).click();

    await page.getByRole("button", { name: "Next" }).click();

    await expect(page.getByText("Hardware Acceleration")).toBeVisible();

    const detectorSave = saves.find((save) => save.config_data?.models);
    expect(detectorSave?.config_data?.models).toEqual([
      { devices: ["onnx:CPU"] },
    ]);
    expect(detectorSave?.config_data?.detect).toEqual({ enabled: true });

    // VAAPI decodes any codec, so one global value covers every camera
    await expect(page.getByText("Will use VAAPI (AMD)")).toBeVisible();
    await page.getByRole("button", { name: "Next" }).click();

    await expect
      .poll(
        () =>
          saves.find((save) => save.config_data?.ffmpeg)?.config_data?.ffmpeg,
      )
      .toEqual({
        hwaccel_args: "preset-vaapi",
      });

    // the saved steps only take effect after a restart
    const restarts = await captureRestarts(page);
    await page.getByRole("button", { name: "Skip" }).click();
    await expect(page.getByText("You're done!")).toBeVisible();

    await expect(
      page.getByText("Frigate needs to restart to apply your settings"),
    ).toBeVisible();
    await page.getByRole("button", { name: "Apply & Restart" }).click();

    await expect(page.getByText("Starting Frigate...")).toBeVisible();
    await expect.poll(() => restarts).toHaveLength(1);
  });

  test("writes a models config for a GPU", async ({ frigateApp, page }) => {
    await installFirstRun(frigateApp, page, {
      hardware: NVIDIA_HARDWARE,
    });
    const saves = await captureSaves(page);

    await frigateApp.gotoAndWait("/", "text=Welcome to Frigate");
    await gotoDetectorStep(page);

    await expect(
      page.getByRole("radio", { name: /NVIDIA GeForce RTX 3060/ }),
    ).toBeChecked();

    // the default model runs on any hardware, so no model is asked for
    await page.getByRole("button", { name: "Next" }).click();
    await expect(page.getByText("Hardware Acceleration")).toBeVisible();

    const detectorSave = saves.find((save) => save.config_data?.models);
    expect(detectorSave?.config_data?.models).toEqual([
      { devices: ["onnx:0"] },
    ]);
  });

  test("offers only the presets the hardware supports", async ({
    frigateApp,
    page,
  }) => {
    await installFirstRun(frigateApp, page, {
      hardware: NVIDIA_HARDWARE,
      hwaccel: {
        recommended: "nvidia",
        available: [{ key: "nvidia", presets: { any: "preset-nvidia" } }],
      },
    });
    await captureSaves(page);

    await frigateApp.gotoAndWait("/", "text=Welcome to Frigate");
    await gotoDetectorStep(page);
    await page.getByRole("button", { name: "Next" }).click();
    await expect(page.getByText("Hardware Acceleration")).toBeVisible();

    // an NVIDIA box has no business being offered VAAPI decoding
    await expect(
      page.getByRole("radio", { name: "CUDA (NVIDIA)" }),
    ).toBeVisible();
    await expect(page.getByRole("radio", { name: /VAAPI/ })).toBeHidden();

    // Auto and None are always available
    await expect(page.getByRole("radio", { name: "Auto" })).toBeVisible();
    await expect(
      page.getByRole("radio", { name: "None (software decoding)" }),
    ).toBeVisible();
  });

  test("None writes an explicit empty hwaccel list", async ({
    frigateApp,
    page,
  }) => {
    await installFirstRun(frigateApp, page);
    const saves = await captureSaves(page);

    await frigateApp.gotoAndWait("/", "text=Welcome to Frigate");
    await gotoDetectorStep(page);
    await page.getByRole("button", { name: "Next" }).click();
    await expect(page.getByText("Hardware Acceleration")).toBeVisible();

    await page.getByRole("radio", { name: "None (software decoding)" }).click();
    await page.getByRole("button", { name: "Next" }).click();

    await expect
      .poll(
        () =>
          saves.find((save) => save.config_data?.ffmpeg)?.config_data?.ffmpeg,
      )
      .toEqual({ hwaccel_args: [] });
  });
});
