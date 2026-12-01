import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";

const root = fileURLToPath(new URL("../../", import.meta.url));
const version = "0.2.130";
function run(command: string[]) {
  const result = Bun.spawnSync(command, { cwd: root, stdout: "pipe", stderr: "inherit" });
  if (result.exitCode !== 0) throw new Error(`Failed: ${command.join(" ")}`);
  return result.stdout.toString().trim();
}
if (run(["wasm-bindgen", "--version"]) !== `wasm-bindgen ${version}`)
  throw new Error(
    `Install matching bindings: cargo install wasm-bindgen-cli --version ${version} --locked`,
  );
run([
  "cargo",
  "build",
  "--locked",
  "--release",
  "-p",
  "astro-wasm",
  "--target",
  "wasm32-unknown-unknown",
  "--target-dir",
  resolve(root, "target"),
]);
const output = resolve(root, "packages/astro-wasm/generated");
await mkdir(output, { recursive: true });
run([
  "wasm-bindgen",
  "--target",
  "web",
  "--out-dir",
  output,
  resolve(root, "target/wasm32-unknown-unknown/release/astro_wasm.wasm"),
]);
const notices = await Promise.all(
  ["LICENSE-ASTROPY", "LICENSE-LIGHTKURVE"].map(
    async (name) =>
      `${name}\n\n${await readFile(resolve(root, "crates/astro-lightcurve", name), "utf8")}`,
  ),
);
for (const name of (await readdir(resolve(root, "crates/astro-wasm/licenses"))).sort())
  notices.push(
    `${name}\n\n${await readFile(resolve(root, "crates/astro-wasm/licenses", name), "utf8")}`,
  );
await writeFile(resolve(output, "third-party-notices.txt"), notices.join("\n\n"));
