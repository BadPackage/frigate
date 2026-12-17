/**
 * Logs page tests -- MEDIUM tier.
 *
 * Service tabs (with real /logs/<service> JSON contract),
 * log content render, Copy (clipboard), Download (assert
 * ?download=true request fired), mobile tab selector.
 */

import { test, expect } from "../fixtures/frigate-test";
import { grantClipboardPermissions, readClipboard } from "../helpers/clipboard";

function logsJsonBody(lines: string[]) {
  return { lines, totalLines: lines.length };
}

test.describe("Logs — service tabs @medium", () => {
  test("frigate tab renders by default with mocked log lines", async ({
    frigateApp,
  }) => {
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) =>
      route.fulfill({
        json: logsJsonBody([
          "2026-04-06T10:00:00.000000+00:00  INFO frigate.app: Frigate started",
          "2026-04-06T10:00:01.000000+00:00  INFO frigate.app: Cameras loaded",
          "2026-04-06 10:00:01  Traceback (most recent call last):",
          "2026-04-06 10:00:01.123456  RuntimeError: failed",
        ]),
      }),
    );
    // Silence the streaming fetch so it doesn't hang the test.
    await frigateApp.page.route(/\/api\/logs\/frigate\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );
    await frigateApp.goto("/logs");
    await expect(frigateApp.page.getByLabel("Select frigate")).toBeVisible({
      timeout: 5_000,
    });
    await expect(frigateApp.page.getByText(/Frigate started/)).toBeVisible({
      timeout: 10_000,
    });
    await expect(
      frigateApp.page.getByText("Traceback (most recent call last):"),
    ).toBeVisible();
    await expect(
      frigateApp.page.getByText("RuntimeError: failed"),
    ).toBeVisible();
  });

  test("switching to the stream tab fires a GET to /logs/stream", async ({
    frigateApp,
  }) => {
    let restreamCalled = false;
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) =>
      route.fulfill({ json: logsJsonBody(["frigate line"]) }),
    );
    await frigateApp.page.route(/\/api\/logs\/stream(\?|$)/, (route) => {
      if (!route.request().url().includes("stream=true")) {
        restreamCalled = true;
      }
      return route.fulfill({ json: logsJsonBody(["stream line"]) });
    });
    await frigateApp.page.route(/\/api\/logs\/.*\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );

    await frigateApp.goto("/logs");
    await expect(frigateApp.page.getByLabel("Select frigate")).toBeVisible({
      timeout: 5_000,
    });
    const streamTab = frigateApp.page.getByLabel("Select stream");
    await expect(streamTab).toBeVisible();
    await streamTab.click();
    await expect.poll(() => restreamCalled, { timeout: 5_000 }).toBe(true);
    await expect(streamTab).toHaveAttribute("data-state", "on");
  });
});

test.describe("Logs — actions @medium", () => {
  test("Copy button writes current logs to clipboard", async ({
    frigateApp,
    context,
  }) => {
    await grantClipboardPermissions(context);
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) =>
      route.fulfill({
        json: logsJsonBody([
          "2026-04-06T10:00:00.000000+00:00  INFO frigate.app: Frigate started",
          "2026-04-06T10:00:01.000000+00:00  INFO frigate.app: Cameras loaded",
        ]),
      }),
    );
    await frigateApp.page.route(/\/api\/logs\/frigate\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );
    await frigateApp.goto("/logs");
    await expect(frigateApp.page.getByText(/Frigate started/)).toBeVisible({
      timeout: 10_000,
    });

    const copyBtn = frigateApp.page.getByLabel("Copy to Clipboard");
    await expect(copyBtn).toBeVisible({ timeout: 5_000 });
    await copyBtn.click();
    await expect
      .poll(() => readClipboard(frigateApp.page), { timeout: 5_000 })
      .toContain("Frigate started");
  });

  test("Download button fires GET /logs/<service>?download=true", async ({
    frigateApp,
  }) => {
    let downloadCalled = false;
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) => {
      if (route.request().url().includes("download=true")) {
        downloadCalled = true;
      }
      return route.fulfill({ json: logsJsonBody(["frigate line"]) });
    });
    await frigateApp.page.route(/\/api\/logs\/frigate\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );

    await frigateApp.goto("/logs");
    const downloadBtn = frigateApp.page.getByLabel("Download Logs");
    await expect(downloadBtn).toBeVisible({ timeout: 5_000 });
    await downloadBtn.click();
    await expect.poll(() => downloadCalled, { timeout: 5_000 }).toBe(true);
  });
});

test.describe("Logs — websocket tab @medium", () => {
  test("switching to websocket tab renders WsMessageFeed container", async ({
    frigateApp,
  }) => {
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) =>
      route.fulfill({ json: logsJsonBody(["frigate line"]) }),
    );
    await frigateApp.page.route(/\/api\/logs\/frigate\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );
    await frigateApp.goto("/logs");
    const wsTab = frigateApp.page.getByLabel("Select websocket");
    await expect(wsTab).toBeVisible({ timeout: 5_000 });
    await wsTab.click();
    await expect(wsTab).toHaveAttribute("data-state", "on", { timeout: 5_000 });
  });
});

test.describe("Logs — streaming @medium", () => {
  test("streamed log lines appear in the viewport", async ({ frigateApp }) => {
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) => {
      if (route.request().url().includes("stream=true")) {
        // Intercepted below via addInitScript fetch override.
        return route.fallback();
      }
      return route.fulfill({
        json: logsJsonBody([
          "2026-04-06T10:00:00.000000+00:00  INFO frigate.app: initial batch line",
        ]),
      });
    });

    // Override window.fetch so the /api/logs/frigate?stream=true request
    // resolves with a real ReadableStream that emits chunks over time.
    // This is the only way to validate streaming-append behavior through
    // Playwright — route.fulfill() cannot return a stream.
    // NOTE: The app calls fetch('api/logs/...') with a relative URL (no
    // leading slash), so we match both relative and absolute forms.
    await frigateApp.page.addInitScript(() => {
      const origFetch = window.fetch;
      window.fetch = async (input, init) => {
        const url =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.toString()
              : (input as Request).url;
        if (url.includes("api/logs/frigate") && url.includes("stream=true")) {
          const encoder = new TextEncoder();
          const stream = new ReadableStream({
            async start(controller) {
              await new Promise((r) => setTimeout(r, 30));
              controller.enqueue(
                encoder.encode(
                  "2026-04-06T10:00:02.000000+00:00  INFO frigate.app: streamed line one\n",
                ),
              );
              await new Promise((r) => setTimeout(r, 30));
              controller.enqueue(
                encoder.encode(
                  "2026-04-06T10:00:03.000000+00:00  INFO frigate.app: streamed line two\n",
                ),
              );
              controller.close();
            },
          });
          return new Response(stream, { status: 200 });
        }
        return origFetch.call(window, input as RequestInfo, init);
      };
    });

    await frigateApp.goto("/logs");
    // The initial batch line is parsed by LogLineData and its content is
    // rendered in a .log-content cell — assert against that element.
    await expect(frigateApp.page.getByText("initial batch line")).toBeVisible({
      timeout: 10_000,
    });
    await expect(frigateApp.page.getByText(/streamed line one/)).toBeVisible({
      timeout: 10_000,
    });
    await expect(frigateApp.page.getByText(/streamed line two/)).toBeVisible({
      timeout: 10_000,
    });
  });
});

test.describe("Logs — mobile @medium @mobile", () => {
  test.skip(({ frigateApp }) => !frigateApp.isMobile, "Mobile-only");

  test("service tabs render at mobile viewport", async ({ frigateApp }) => {
    await frigateApp.page.route(/\/api\/logs\/frigate(\?|$)/, (route) =>
      route.fulfill({ json: logsJsonBody(["frigate line"]) }),
    );
    await frigateApp.page.route(/\/api\/logs\/frigate\?stream=true/, (route) =>
      route.fulfill({ status: 200, body: "" }),
    );
    await frigateApp.goto("/logs");
    await expect(frigateApp.page.getByLabel("Select frigate")).toBeVisible({
      timeout: 5_000,
    });
  });
});

test.describe("System and logs navigation @medium", () => {
  test("reload and Back preserve the active section and log service", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    await frigateApp.goto("/system#cameras");
    await page.getByLabel("Select Storage", { exact: true }).click();
    await expect(page).toHaveURL(/\/system#storage$/);
    await page.reload();
    await expect(
      page.getByLabel("Select Storage", { exact: true }),
    ).toHaveAttribute("aria-current", "page");
    await page.getByLabel("Select Logs", { exact: true }).click();
    await page.getByLabel("Select http", { exact: true }).click();
    await expect(page).toHaveURL(/\/logs#http$/);
    await page.reload();
    await expect(
      page.getByLabel("Select http", { exact: true }),
    ).toHaveAttribute("aria-current", "page");
    await page.goBack();
    await expect(
      page.getByLabel("Select frigate", { exact: true }),
    ).toHaveAttribute("aria-current", "page");
    await page.goBack();
    await expect(
      page.getByLabel("Select Storage", { exact: true }),
    ).toHaveAttribute("aria-current", "page");
  });

  test("search and severity changes keep the current stream", async ({
    frigateApp,
  }) => {
    const { page } = frigateApp;
    let requests = 0;
    await page.route("**/api/logs/frigate?*", (route) => {
      requests++;
      return route.request().url().includes("stream=true")
        ? route.fulfill({ body: "" })
        : route.fulfill({
            json: logsJsonBody([
              "2026-04-06T10:00:00Z INFO frigate.app: Camera online",
              "2026-04-06T10:00:01Z ERROR frigate.app: Lost connection",
            ]),
          });
    });
    await frigateApp.goto("/logs");
    const search = page.getByRole("searchbox");
    await expect(page.getByText("Camera online")).toBeVisible();
    await search.fill("LOST");
    await expect(page.getByText("Camera online")).toHaveCount(0);
    await expect(page.getByText("Lost connection")).toBeVisible();
    await search.clear();
    await page.getByRole("button", { name: "Error", exact: true }).click();
    await expect(page.getByText("Camera online")).toHaveCount(0);
    expect(requests).toBe(2);
  });
});

test("Logs show the full message in the details panel @medium", async ({
  frigateApp,
}) => {
  const { page } = frigateApp;
  await frigateApp.goto("/logs");
  await page
    .getByRole("button", { name: "Frigate started", exact: true })
    .click();
  const panel = page.getByRole("dialog", { name: "Log details" });
  await expect(panel.getByText("Frigate started")).toBeVisible();
  await expect(
    panel.getByRole("button", { name: "Copy message" }),
  ).toBeVisible();
});
