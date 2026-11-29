/** Render strict array outcomes without recoloring a diagnosed mismatch as exact. */
import {
  lightkurveApplicationSourceHashes,
  lightkurveHarnessSourceHashes,
} from "./parity-application-sources";
const root = new URL("../../", import.meta.url);
const read = async (path: string) => Bun.file(new URL(path, root)).json();
const algorithm = await read("docs/lightkurve-algorithm-results.json");
const worker = await read("docs/lightkurve-worker-after-fixes.json");
const baseline = await read("docs/lightkurve-parity-results.json");
const ledger = await read("docs/lightkurve-algorithm-triage.json");
if (
  algorithm.matrixSha256 !== worker.matrixSha256 ||
  algorithm.matrixSha256 !== ledger.matrixSha256 ||
  JSON.stringify(algorithm.applicationSourceHashes) !==
    JSON.stringify(worker.applicationSourceHashes) ||
  JSON.stringify(algorithm.applicationSourceHashes) !==
    JSON.stringify(ledger.applicationSourceHashes) ||
  JSON.stringify(algorithm.applicationSourceHashes) !==
    JSON.stringify(await lightkurveApplicationSourceHashes()) ||
  JSON.stringify(algorithm.harnessSourceHashes) !==
    JSON.stringify(await lightkurveHarnessSourceHashes())
)
  throw new Error(
    "Summary requires reports and ledger from the same matrix and application sources",
  );
for (const receipt of [
  ledger.algorithmReport,
  ledger.workerReport,
  ledger.baselineReport,
  ledger.frontendInputReport,
]) {
  if (
    !receipt ||
    Bun.CryptoHasher.hash(
      "sha256",
      await Bun.file(new URL(receipt.path, root)).arrayBuffer(),
      "hex",
    ) !== receipt.sha256
  )
    throw new Error("Summary requires unchanged, classified comparison reports");
}
const escape = (value: string) =>
  value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll('"', "&quot;");
const categories = [
  ["exact", "Exact flux + time", "var(--success,#21835b)"],
  ["mismatch", "Array mismatch", "var(--destructive,#c84944)"],
  ["app-error", "Application error", "var(--warning,#b77d20)"],
  [
    "no-array",
    "No comparison array",
    "color-mix(in srgb,var(--foreground,#20252c) 28%,transparent)",
  ],
] as const;
const row = (label: string, report: any) => {
  const total = report.results.length;
  const counts = {
    exact: report.counts.exact ?? 0,
    mismatch: report.counts.mismatch ?? 0,
    "app-error": report.counts["app-error"] ?? 0,
    "no-array":
      total -
      (report.counts.exact ?? 0) -
      (report.counts.mismatch ?? 0) -
      (report.counts["app-error"] ?? 0),
  };
  return `<div class="row"><div class="label">${escape(label)}</div><div class="bar" role="img" aria-label="${escape(
    Object.entries(counts)
      .map(([key, value]) => `${key}: ${value}`)
      .join(", "),
  )}">${categories.map(([key, title, color]) => (counts[key] ? `<span title="${title}: ${counts[key]}" style="width:${(100 * counts[key]) / total}%;background:${color}"></span>` : "")).join("")}</div><div class="numbers">${counts.exact.toLocaleString()} exact · ${counts.mismatch.toLocaleString()} mismatch · ${counts["app-error"]} app error · ${counts["no-array"]} no array</div></div>`;
};
const html = `<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#20252c);font:14px/1.45 var(--font-sans,system-ui,sans-serif)}h1{font-size:19px;line-height:1.25;margin:0 0 6px;font-weight:650}p{margin:0 0 15px;color:var(--muted-foreground,#616a76)}.row{margin:17px 0}.label{font-weight:600;margin-bottom:6px}.bar{display:flex;width:100%;height:22px;overflow:hidden;border-radius:3px;gap:1px}.numbers{font-size:12px;color:var(--muted-foreground,#616a76);margin-top:5px}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;margin:13px 0 18px}.key{display:flex;gap:6px;align-items:center}.swatch{width:9px;height:9px;border-radius:2px}table{border-collapse:collapse;width:100%;font-size:12px}td{padding:5px 0;border-top:1px solid var(--border,#e0e4e8)}td:last-child{text-align:right;font-variant-numeric:tabular-nums}code{font-size:11px}.note{font-size:12px;margin:14px 0 0}a{color:inherit}
</style></head><body><p>${algorithm.results.length.toLocaleString()} configurations · 3 targets · 8 cached data products · SAP, PLD, SFF</p>
${row("Original Create Layer worker", baseline)}${row("Current Create Layer worker", worker)}${row("Current algorithm with native input storage", algorithm)}
<div class="legend">${categories.map(([, title, color]) => `<span class="key"><i class="swatch" style="background:${color}"></i>${title}</span>`).join("")}</div>
<table aria-label="Current case dispositions">${Object.entries(ledger.counts)
  .map(
    ([key, value]) =>
      `<tr><td><code>cases[].disposition=${escape(key)}</code></td><td>${Number(value).toLocaleString()}</td></tr>`,
  )
  .join("")}</table>
<p class="note">Bars use raw <code>counts</code> from each exact-comparison report. A frontend skip remains a mismatch or error in the bars. “No array” includes matched rejections, upstream failures, and unsupported sources. <code>unresolvedCases=${ledger.unresolvedCases}</code> is a separate classification check.</p></body></html>`;
const output = new URL("docs/lightkurve-parity-summary.html", root);
await Bun.write(output, html);
const formatter = Bun.spawn(["bunx", "oxfmt", output.pathname], {
  stdout: "ignore",
  stderr: "pipe",
});
const [formatStatus, formatError] = await Promise.all([
  formatter.exited,
  new Response(formatter.stderr).text(),
]);
if (formatStatus !== 0) throw new Error(`Summary formatting failed: ${formatError}`);
console.log(output.pathname);
