import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { resolve } from "node:path";
import { homedir } from "node:os";

const root = fileURLToPath(new URL("../../", import.meta.url));
const version = "0.2.130";
const installBindings = `cargo install wasm-bindgen-cli --version ${version} --locked`;
function findCargoTool(name: string, installCommand: string) {
  const cargoHome = process.env.CARGO_HOME || resolve(homedir(), ".cargo");
  const executable = Bun.which(name) || Bun.which(resolve(cargoHome, "bin", name));
  if (!executable) throw new Error(`Missing ${name}. Install it with: ${installCommand}`);
  return executable;
}
const wasmBindgen = findCargoTool("wasm-bindgen", installBindings);
const cargo = findCargoTool("cargo", "install rustup from https://rustup.rs/");
function run(command: string[]) {
  const result = Bun.spawnSync(command, { cwd: root, stdout: "pipe", stderr: "inherit" });
  if (result.exitCode !== 0) throw new Error(`Failed: ${command.join(" ")}`);
  return result.stdout.toString().trim();
}
if (run([wasmBindgen, "--version"]) !== `wasm-bindgen ${version}`)
  throw new Error(`Install matching bindings: ${installBindings}`);
run([
  cargo,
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
  wasmBindgen,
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
