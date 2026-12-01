import { writeFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";
import type { Page, TestInfo } from "@playwright/test";
import type {} from "../src/features/studio/model/studio-debug-api";

async function waitForDebug(page: Page) {
  await expect
    .poll(() => page.evaluate(() => window.__ASTRO_DEBUG__?.status()), { timeout: 45_000 })
    .toMatchObject({ state: "ready" });
}

async function attachEvidence(page: Page, testInfo: TestInfo) {
  const report = await page
    .evaluate(
      () =>
        window.__ASTRO_DEBUG__?.snapshot({ arrays: true }) ?? {
          status: { state: "unavailable" },
          reason: "Debug API was not installed.",
          url: location.href,
        },
    )
    .catch((cause: unknown) => ({ captureError: String(cause) }));
  const reportPath = testInfo.outputPath("astro-debug-report.json");
  await writeFile(reportPath, JSON.stringify(report, null, 2));
  await testInfo.attach("astro-debug-report.json", {
    path: reportPath,
    contentType: "application/json",
  });
  const screenshotPath = testInfo.outputPath("studio.png");
  await page.screenshot({ path: screenshotPath, fullPage: true });
  await testInfo.attach("studio.png", { path: screenshotPath, contentType: "image/png" });
}

const diagnostics = new WeakMap<
  Page,
  { console: string[]; pageErrors: string[]; failedRequests: string[] }
>();
test.beforeEach(async ({ page, baseURL }) => {
  const log = {
    console: [] as string[],
    pageErrors: [] as string[],
    failedRequests: [] as string[],
  };
  diagnostics.set(page, log);
  page.on("console", (message) => {
    if (log.console.length < 200) log.console.push(`${message.type()}: ${message.text()}`);
  });
  page.on("pageerror", (error) => log.pageErrors.push(error.message));
  page.on("requestfailed", (request) =>
    log.failedRequests.push(
      `${request.method()} ${request.url()}: ${request.failure()?.errorText}`,
    ),
  );
  // The fixture workflow must remain offline: prevent accidental archive/external calls.
  await page.route("**/*", (route) =>
    new URL(route.request().url()).origin === new URL(baseURL!).origin
      ? route.continue()
      : route.abort(),
  );
});
test.afterEach(async ({ page }, testInfo) => {
  await testInfo.attach("browser-diagnostics.json", {
    body: JSON.stringify(diagnostics.get(page), null, 2),
    contentType: "application/json",
  });
  if (!testInfo.attachments.some((attachment) => attachment.name === "astro-debug-report.json"))
    await attachEvidence(page, testInfo);
});

test("offline Pi Mensae fixture reaches the real chart and matches native Lightkurve", async ({
  page,
}, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/?debug=pi-mensae");
  try {
    await waitForDebug(page);
    await expect(page.getByTestId("debug-reference")).toHaveText("Native reference: pass");
    const comparison = await page.evaluate(() => window.__ASTRO_DEBUG__!.compareReference());
    expect(comparison).toMatchObject({
      status: "pass",
      columns: {
        time: { actualCount: 1806, pass: true },
        flux: { pass: true },
        fluxError: { pass: true },
      },
    });
    await expect(
      page.getByRole("group", {
        name: "Binned Folded Flux: Relative flux against Phase Offset (days)",
        exact: true,
      }),
    ).toBeVisible();
    const chart = page.getByRole("group", {
      name: "Binned Folded Flux: Relative flux against Phase Offset (days)",
      exact: true,
    });
    // Verify rendered uncertainty glyphs, not just numerical arrays in a worker.
    await expect(chart.locator(".recharts-errorBar")).toHaveCount(1806);
    // Vertical SVG strokes have zero-width bounding boxes: check geometry, not toBeVisible().
    expect(
      await chart.locator(".recharts-errorBar line").evaluateAll((lines) =>
        lines.some((line) => {
          const y1 = Number(line.getAttribute("y1")),
            y2 = Number(line.getAttribute("y2"));
          return (
            Number.isFinite(y1 + y2) &&
            Math.abs(y1 - y2) > 0 &&
            Number.parseFloat(getComputedStyle(line).strokeWidth) > 0
          );
        }),
      ),
    ).toBe(true);
    expect(await chart.locator(".recharts-scatter-symbol").count()).toBe(1806);
    const report = await page.evaluate(() => window.__ASTRO_DEBUG__!.snapshot());
    expect(report).toMatchObject({
      folding: {
        execution: expect.arrayContaining([
          expect.objectContaining({
            operation: "lightcurve.bin",
            implementationId:
              process.env.VITE_ASTRO_BIN_IMPLEMENTATION === "rust-wasm"
                ? "rust-wasm"
                : "typescript",
          }),
        ]),
      },
    });
    expect(report).toMatchObject({
      charts: expect.arrayContaining([
        expect.objectContaining({ title: "Binned Folded Flux", sourceRows: 1806, drawnRows: 1806 }),
      ]),
    });
    expect(
      await page.evaluate(() => window.__ASTRO_DEBUG__!.chart("Binned Folded Flux", { limit: 1 })),
    ).toMatchObject({
      totalPoints: 1806,
      points: [
        expect.objectContaining({ sourceRow: 0, filteredRow: 0, fluxError: expect.any(Number) }),
      ],
    });
    expect(errors).toEqual([]);
  } finally {
    await attachEvidence(page, testInfo);
  }
});

test("original workflow can be diagnosed and corrected through the normal UI", async ({
  page,
}, testInfo) => {
  await page.goto("/?debug=pi-mensae&recipe=original");
  try {
    await waitForDebug(page);
    const api = await page.evaluateHandle(() => window.__ASTRO_DEBUG__!);
    expect(await page.evaluate(() => window.__ASTRO_DEBUG__!.compareReference())).toMatchObject({
      status: "unavailable",
    });
    const original = await page.evaluate(() => window.__ASTRO_DEBUG__!.snapshot());
    expect(original).toMatchObject({
      saved: { analysis: { customPeriod: 6.27, search: { windowLength: 101 } } },
      stages: { flattened: { summary: { time: { count: expect.any(Number) } } } },
    });
    await page.getByRole("button", { name: "Fold Settings", exact: true }).click();
    await page.getByRole("button", { name: "Apply Pi Mensae tutorial", exact: true }).click();
    await expect(page.getByTestId("debug-reference")).toHaveText("Native reference: pass", {
      timeout: 45_000,
    });
    await waitForDebug(page);
    expect(await api.evaluate((debug) => debug.compareReference())).toMatchObject({
      status: "pass",
    });
    // A period/epoch regression should be caught by comparing the actual changed browser output.
    await page.getByRole("button", { name: "Fold Settings", exact: true }).click();
    await page.getByRole("spinbutton", { name: "Epoch (days)", exact: true }).fill("1326");
    await page.getByRole("button", { name: "Apply Settings", exact: true }).click();
    await expect(page.getByTestId("debug-reference")).toHaveText("Native reference: fail", {
      timeout: 45_000,
    });
    await waitForDebug(page);
    expect(await api.evaluate((debug) => debug.compareReference())).toMatchObject({
      status: "fail",
    });
    await api.dispose();
  } finally {
    await attachEvidence(page, testInfo);
  }
});

test("paged reads and report export never mutate scientific data", async ({ page }) => {
  await page.goto("/?debug=pi-mensae");
  await waitForDebug(page);
  const first = await page.evaluate(() => window.__ASTRO_DEBUG__!.rows("binned", { limit: 2 }));
  expect(first).toMatchObject({
    totalRows: 1806,
    offset: 0,
    rows: [expect.objectContaining({ row: 0 }), expect.objectContaining({ row: 1 })],
  });
  await page.evaluate(() => {
    const value = window.__ASTRO_DEBUG__!.rows("binned", { limit: 2 }) as {
      rows: { flux: number }[];
    };
    value.rows[0].flux = 0;
  });
  expect(await page.evaluate(() => window.__ASTRO_DEBUG__!.rows("binned", { limit: 2 }))).toEqual(
    first,
  );
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export debug report" }).click();
  expect((await download).suggestedFilename()).toBe("astro-debug-report.json");
});

test("manual FITS inspection works without a fixture and normal mode has no debug API", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Light Curve Studio" })).toBeAttached();
  expect(await page.evaluate(() => window.__ASTRO_DEBUG__)).toBeUndefined();
  await expect(page.getByRole("complementary", { name: "Studio data debugger" })).toHaveCount(0);
  await page.goto("/?debug=1");
  await expect
    .poll(() => page.evaluate(() => window.__ASTRO_DEBUG__?.status()))
    .toMatchObject({ state: "empty" });
  await page
    .locator('input[type="file"]')
    .setInputFiles(
      new URL("../tests/fixtures/pi-mensae-sector1-lc.fits.gz", import.meta.url).pathname,
    );
  await waitForDebug(page);
  await page.getByText("Inspect stages and console API", { exact: true }).click();
  await page.getByLabel("Debug data stage").selectOption("raw");
  await expect(page.getByTestId("debug-stage-rows")).toContainText('"row": 0');
  await page.getByRole("button", { name: "Next rows", exact: true }).click();
  await expect(page.getByTestId("debug-stage-rows")).toContainText('"row": 20');
  expect(await page.evaluate(() => window.__ASTRO_DEBUG__!.snapshot())).toMatchObject({
    display: { normalizeFlux: true },
    stages: { display: expect.any(Object) },
  });
  const scientific = await page.evaluate(() =>
    window.__ASTRO_DEBUG__!.rows("clipped", { limit: 2 }),
  );
  await page.getByRole("checkbox", { name: "Normalize Flux", exact: true }).uncheck();
  await expect
    .poll(() => page.evaluate(() => window.__ASTRO_DEBUG__!.snapshot()))
    .toMatchObject({ display: { normalizeFlux: false } });
  expect(await page.evaluate(() => window.__ASTRO_DEBUG__!.rows("clipped", { limit: 2 }))).toEqual(
    scientific,
  );
});
