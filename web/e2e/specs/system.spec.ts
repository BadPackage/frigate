/**
 * System page tests -- MEDIUM tier (promoted to cover migrated
 * RestartDialog test from radix-overlay-regressions.spec.ts).
 *
 * Tab switching, version + last-refreshed display, and the
 * RestartDialog cancel flow.
 */

import { test, expect, FrigateApp } from "../fixtures/frigate-test";
import {
  expectBodyInteractive,
  waitForBodyInteractive,
} from "../helpers/overlay-interaction";
import { systemTab } from "../helpers/system-tabs";
import { BASE_STATS } from "../fixtures/mock-data/stats";

async function selectTab(frigateApp: FrigateApp, name: string) {
  await systemTab(frigateApp, name).click();
}

async function expectTabActive(frigateApp: FrigateApp, name: string) {
  await expect(systemTab(frigateApp, name)).toHaveAttribute(
    "data-state",
    "on",
    {
      timeout: 5_000,
    },
  );
}

test.describe("System — tabs @medium", () => {
  test("general tab is active by default via #general hash", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    if (!frigateApp.isMobile) {
      await expect(systemTab(frigateApp, "storage")).toBeVisible();
      await expect(systemTab(frigateApp, "cameras")).toBeVisible();
    }
  });

  test("Storage tab activates and deactivates General", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "off",
    );
  });

  test("Cameras tab activates", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "cameras");
    await expectTabActive(frigateApp, "cameras");
  });

  test("general tab shows version and last-refreshed", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await expect(frigateApp.page.getByText("0.15.0-test")).toBeVisible();

    if (frigateApp.isMobile) {
      await expect(frigateApp.page.getByText(/Last refreshed/)).toHaveCount(0);
      await expect(frigateApp.page.getByText(/Just now|ago/)).toBeVisible();
    } else {
      await expect(frigateApp.page.getByText(/Last refreshed/)).toBeVisible();
    }
  });

  test("storage tab renders content after switching", async ({
    frigateApp,
  }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
    await expect(
      frigateApp.page.getByText("/tmp/cache", { exact: true }),
    ).toBeVisible();
  });

  test("cameras tab renders each configured camera", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "cameras");
    await expectTabActive(frigateApp, "cameras");
    // Cameras tab lists every camera from config/stats. The default
    // mock has front_door, backyard, garage.
    for (const cam of ["front_door", "backyard", "garage"]) {
      await expect(
        frigateApp.page
          .getByText(new RegExp(cam.replace("_", ".?"), "i"))
          .first(),
      ).toBeVisible({ timeout: 10_000 });
    }
  });

  test("enrichments tab renders when semantic search is enabled", async ({
    frigateApp,
  }) => {
    // Override config to guarantee the enrichments tab is present.
    // System.tsx shows the tab when semantic_search.enabled === true.
    await frigateApp.installDefaults({
      config: { semantic_search: { enabled: true } },
    });
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "enrichments");
    await expectTabActive(frigateApp, "enrichments");
  });
});

test.describe("System — RestartDialog @medium", () => {
  test.skip(
    ({ frigateApp }) => frigateApp.isMobile,
    "Sidebar menu is desktop-only",
  );

  test("cancelling restart leaves body interactive", async ({ frigateApp }) => {
    await frigateApp.goto("/");

    const sidebarTriggers = frigateApp.page
      .locator('[role="complementary"] [aria-haspopup="menu"]')
      .or(frigateApp.page.locator('aside [aria-haspopup="menu"]'));
    const triggerCount = await sidebarTriggers.count();
    expect(triggerCount).toBeGreaterThan(0);

    let opened = false;
    for (let i = 0; i < triggerCount; i++) {
      const trigger = sidebarTriggers.nth(i);
      await trigger.click().catch(() => {});
      const restartItem = frigateApp.page
        .getByRole("menuitem", { name: /restart/i })
        .first();
      const visible = await expect(restartItem)
        .toBeVisible({ timeout: 300 })
        .then(() => true)
        .catch(() => false);
      if (visible) {
        await restartItem.click();
        opened = true;
        break;
      }
      await frigateApp.page.keyboard.press("Escape").catch(() => {});
    }
    expect(opened).toBe(true);

    const cancel = frigateApp.page.getByRole("button", { name: /cancel/i });
    await expect(cancel).toBeVisible({ timeout: 3_000 });
    await cancel.click();

    await waitForBodyInteractive(frigateApp.page);
    await expectBodyInteractive(frigateApp.page);

    const postCancelTrigger = sidebarTriggers.first();
    await postCancelTrigger.click();
    await expect(
      frigateApp.page
        .locator('[role="menu"], [data-radix-menu-content]')
        .first(),
    ).toBeVisible({ timeout: 3_000 });
  });
});

test.describe("System — mobile @medium @mobile", () => {
  test.skip(({ frigateApp }) => !frigateApp.isMobile, "Mobile-only");

  test("tabs render at mobile viewport", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toBeVisible({
      timeout: 15_000,
    });
  });

  test("switching tabs works at mobile viewport", async ({ frigateApp }) => {
    await frigateApp.goto("/system#general");
    await expect(systemTab(frigateApp, "general")).toHaveAttribute(
      "data-state",
      "on",
      { timeout: 15_000 },
    );
    await selectTab(frigateApp, "storage");
    await expectTabActive(frigateApp, "storage");
  });

  test("header and active tabs fit on a narrow phone", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await page.setViewportSize({ width: 320, height: 740 });
    await frigateApp.goto("/system#general");
    const title = page.getByRole("heading", { name: "System", exact: true });
    const refreshed = page.getByText(/Just now|ago/);
    await expect(title).toBeVisible();
    await expect(refreshed).toBeVisible();
    const box = await title.boundingBox();
    expect(box!.x + box!.width).toBeLessThan(
      (await refreshed.boundingBox())!.x,
    );
    for (const name of ["cameras", "logs", "health"]) {
      await selectTab(frigateApp, name);
      await expectTabActive(frigateApp, name);
      await expect(systemTab(frigateApp, name)).toBeInViewport({ ratio: 1 });
    }
  });
});

test("System shows current stats before history loads @medium", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  let release!: () => void;
  const waitForHistory = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route("**/api/stats/history**", async (route) => {
    await waitForHistory;
    await route.fallback();
  });
  try {
    await frigateApp.goto("/system#general");
    await expect(page.getByText("75.5ms", { exact: true })).toBeVisible();
  } finally {
    release();
  }
});

test("System reports detector latency, queue pressure and allocated VRAM @medium", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  const runner = {
    pid: 200,
    inference_speed: 14.27,
    provider: "CUDA 0",
    cpu: "23.4",
    mem: "26.6",
    rss_mib: 1089.5,
    latency: {
      samples: 256,
      p50_ms: 13.12,
      p95_ms: 17.3,
      p99_ms: 20.9,
      queue_p95_ms: 2.41,
    },
  };
  const sample = {
    ...BASE_STATS,
    service: {
      ...BASE_STATS.service,
      last_updated: BASE_STATS.service.last_updated + 60,
    },
    detectors: { onnx: runner, "onnx#2": { ...runner, provider: "CPU" } },
    gpu_usages: {
      RTX: {
        vendor: "nvidia",
        gpu: "12%",
        mem: "5%",
        vram_used_mib: 3072,
        vram_total_mib: 8192,
        vram_percent: 37.5,
      },
    },
    dropped_fps: 0.1,
    skipped_fps: 0.4,
  };
  await page.route("**/api/stats/history**", (route) =>
    route.fulfill({
      json: [
        { ...sample, service: BASE_STATS.service, gpu_usages: undefined },
        sample,
      ],
    }),
  );
  await frigateApp.goto("/system#general");
  for (const text of [
    "CUDA 0",
    "13.12ms",
    "17.3ms",
    "20.9ms",
    "2.41ms",
    "0.1 fps",
    "0.4 fps",
    "37.5%",
    "3072 / 8192 MiB",
  ]) {
    await expect(page.getByText(text, { exact: true }).first()).toBeVisible();
  }
  await expect(page.getByText("1089.5 MiB", { exact: true })).toBeVisible();
  await expect(page.getByText("5%", { exact: true })).toHaveCount(0);
});
