/** Stdin/stdout protocol bridge to an isolated real Chromium worker. */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";
import type { BrowserBenchmarkPayload } from "./browser-benchmark.worker";
import type { BenchmarkProvider, BenchmarkRequest, BenchmarkResponse } from "./benchmark-protocol";

export type BrowserImplementation = BrowserBenchmarkPayload["implementation"];
const root = fileURLToPath(new URL("../../", import.meta.url));
const hash = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

export async function runBrowserBenchmark(
  request: BenchmarkRequest,
  implementation: BrowserImplementation,
): Promise<BenchmarkResponse> {
  if (
    request.schemaVersion !== 1 ||
    !request.case?.id ||
    !request.case.operation ||
    !request.case.options ||
    typeof request.datasetPath !== "string"
  )
    throw new Error("Invalid benchmark protocol request.");
  if (implementation !== "rust-wasm" && implementation !== "typescript")
    throw new Error("Unknown browser implementation.");
  const provider: BenchmarkProvider = {
    id: implementation === "rust-wasm" ? "browser-wasm" : "browser-typescript",
    version: "uninitialized",
    runtime: "Chromium dedicated worker",
    timingBoundary:
      "resident folded input; synchronous production bin adapter; includes WASM copies/materialization/free; excludes browser/module startup, folding, worker transport and serialization",
  };
  if (request.case.operation !== "lightcurve.bin")
    return {
      schemaVersion: 1,
      provider,
      caseId: request.case.id,
      status: "unsupported",
      reason:
        "Browser benchmark currently supports lightcurve.bin only; no fallback to another runtime.",
    };
  // Everything in this process is control/IO work, never a numerical timing.
  const dataset: unknown = JSON.parse(readFileSync(request.datasetPath, "utf8"));
  const directory = mkdtempSync(join(tmpdir(), "astro-browser-benchmark-"));
  let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
  const server = createServer();
  try {
    const bundle = join(directory, "worker.js");
    execFileSync(
      process.execPath,
      [
        "build",
        join(root, "scripts/astro-benchmark/browser-benchmark.worker.ts"),
        "--target=browser",
        `--outfile=${bundle}`,
        "--external=@astro-lc/astro-wasm",
        "--external=@astro-lc/astro-wasm/*",
      ],
      { cwd: root, stdio: ["ignore", "ignore", "pipe"] },
    );
    const resources = new Map<string, { body: Buffer; type: string }>([
      [
        "/",
        {
          body: Buffer.from("<!doctype html><title>Astro benchmark host</title>"),
          type: "text/html",
        },
      ],
      ["/worker.js", { body: readFileSync(bundle), type: "text/javascript" }],
    ]);
    provider.workerBundleSha256 = hash(readFileSync(bundle));
    provider.version = provider.workerBundleSha256 as string;
    provider.dependencyLockSha256 = hash(readFileSync(join(root, "bun.lock")));
    provider.adapterFingerprint = hash(readFileSync(fileURLToPath(import.meta.url)));
    provider.bundler = `Bun ${process.versions.bun ?? "unknown"}`;
    provider.headless = true;
    try {
      provider.gitRevision = execFileSync("git", ["rev-parse", "HEAD"], {
        cwd: root,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "ignore"],
      }).trim();
    } catch {
      /* Source archive without Git metadata. */
    }
    if (implementation === "rust-wasm") {
      for (const [name, type] of [
        ["astro_wasm.js", "text/javascript"],
        ["astro_wasm_bg.wasm", "application/wasm"],
      ]) {
        const body = readFileSync(join(root, "packages/astro-wasm/generated", name));
        resources.set(`/${name}`, { body, type });
        provider[name.endsWith(".wasm") ? "wasmSha256" : "bindingsSha256"] = hash(body);
      }
    }
    server.on("request", (req, res) => {
      const resource = resources.get(req.url ?? "");
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      res.setHeader("Cache-Control", "no-store");
      if (!resource) {
        res.writeHead(404).end();
        return;
      }
      res.setHeader("Content-Type", resource.type);
      res.end(resource.body);
    });
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    const address = server.address();
    if (!address || typeof address === "string")
      throw new Error("Browser benchmark server did not bind.");
    browser = await chromium.launch({ headless: true });
    provider.runtime = `Chromium ${browser.version()} dedicated worker`;
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${address.port}/`);
    const payload: BrowserBenchmarkPayload = { request, dataset, implementation, provider };
    return await page.evaluate(
      (data) =>
        new Promise<BenchmarkResponse>((resolve, reject) => {
          const worker = new Worker("/worker.js", { type: "module" });
          const timeout = setTimeout(() => {
            worker.terminate();
            reject(new Error("Browser benchmark worker timed out."));
          }, 120_000);
          worker.onmessage = ({ data: response }: MessageEvent<BenchmarkResponse>) => {
            clearTimeout(timeout);
            worker.terminate();
            resolve(response);
          };
          worker.onerror = (error) => {
            clearTimeout(timeout);
            worker.terminate();
            reject(new Error(error.message));
          };
          worker.postMessage(data);
        }),
      payload,
    );
  } finally {
    try {
      await browser?.close();
    } finally {
      try {
        if (server.listening)
          await new Promise<void>((resolve, reject) =>
            server.close((error) => (error ? reject(error) : resolve())),
          );
      } finally {
        rmSync(directory, { recursive: true, force: true });
      }
    }
  }
}

if ((import.meta as ImportMeta & { main?: boolean }).main) {
  let request: BenchmarkRequest | undefined;
  const implementation = (process.argv[2] ?? "rust-wasm") as BrowserImplementation;
  try {
    request = JSON.parse(readFileSync(0, "utf8")) as BenchmarkRequest;
    const result = await runBrowserBenchmark(request, implementation);
    process.stdout.write(`${JSON.stringify(result)}\n`);
    if (result.status === "error") process.exitCode = 1;
  } catch (error) {
    process.stdout.write(
      `${JSON.stringify({ schemaVersion: 1, provider: { id: implementation === "rust-wasm" ? "browser-wasm" : "browser-typescript", version: "uninitialized", runtime: "Chromium" }, caseId: request?.case?.id ?? "invalid-request", status: "error", error: error instanceof Error ? error.message : String(error) } satisfies BenchmarkResponse)}\n`,
    );
    process.exitCode = 1;
  }
}
