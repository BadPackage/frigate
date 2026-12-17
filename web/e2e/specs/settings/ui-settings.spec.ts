import { test, expect } from "../../fixtures/frigate-test";
import { viewerProfile } from "../../fixtures/mock-data/profile";

test.describe("Settings directory @high @mobile", () => {
  test("a camera editor survives refresh and Back returns to its topic", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/settings");
    await page.getByRole("button", { name: "Select a camera" }).click();
    await page.getByRole("menuitemradio", { name: "Backyard" }).click();
    await page.getByRole("link", { name: /Recordings and review/ }).click();
    await page.getByRole("link", { name: "Recording Camera" }).click();
    await expect(page).toHaveURL(/page=cameraRecording&camera=backyard/);
    await page.reload();
    await expect(
      page.getByRole("button", { name: "Select a camera" }),
    ).toContainText(/backyard/i);
    await expect(
      page.getByRole("link", { name: "View defaults" }),
    ).toBeVisible();
    await page.goBack();
    await expect(
      page.getByRole("link", { name: "Recording Defaults" }),
    ).toBeVisible();
  });

  test("search finds configuration fields and restores the query on Back", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/settings");
    const search = page.getByRole("searchbox");
    await search.fill("unknown-setting-xyz");
    await expect(page.getByText(/No matching settings/)).toBeVisible();
    await search.fill("hwaccel_args");
    await page.getByRole("link", { name: "FFmpeg Defaults" }).click();
    await expect(page).toHaveURL(/page=globalFfmpeg/);
    await page.goBack();
    await expect(search).toHaveValue("hwaccel_args");
  });

  test("viewers only see personal settings, even on an admin link", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.installDefaults({ profile: viewerProfile() });
    await page.goto("/settings?page=users");
    await expect(page.locator('a[href*="page=uiSettings"]')).toBeVisible();
    await expect(page.locator('a[href*="page=notifications"]')).toBeVisible();
    await expect(page.locator('a[href*="page="]')).toHaveCount(2);
    await page.getByRole("searchbox").fill("FFmpeg");
    await expect(page.getByText(/No matching settings/)).toBeVisible();
  });
});
