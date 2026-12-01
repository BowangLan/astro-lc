"""Build saved Rust/PyO3 sources without fast-anything's local recording cache.

Run using the Python interpreter that will execute python-fast-provider/provider.py.
The native/ trees retain fast-anything's verified ports; crates/astro-python owns bin bindings.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

HERE = Path(__file__).resolve().parent
OPERATIONS = ("bin", "bls", "cbv", "flatten", "lomb_scargle", "pld", "sff")


def build_targets(operations):
    """Transit reuses the existing flatten extension and shared bin/helper binding."""
    targets = []
    for operation in operations:
        targets.extend(("flatten", "bin") if operation == "transit" else (operation,))
    return list(dict.fromkeys(targets))


def build(operation: str) -> None:
    root = HERE / "python-fast-provider" / "ops" / operation
    crate = HERE.parents[1] / "crates" / "astro-python" if operation == "bin" else root / "native"
    target = root / ".fast" / "target-preserved"
    env = {**os.environ, "PYO3_PYTHON": sys.executable, "CARGO_TARGET_DIR": str(target)}
    # Run inside the crate so Cargo discovers the binding crate's .cargo/config.toml.
    result = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--message-format=json"],
        cwd=crate, env=env, check=True, text=True, stdout=subprocess.PIPE,
    )
    artifact = None
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-artifact" and "cdylib" in message["target"]["crate_types"]:
            artifact = next(Path(p) for p in message["filenames"] if Path(p).suffix in {".dylib", ".so", ".dll"})
    if artifact is None:
        raise RuntimeError(f"Cargo returned no cdylib for {operation}")
    module = artifact.stem.removeprefix("lib")
    libdir = root / ".fast" / "lib"
    libdir.mkdir(parents=True, exist_ok=True)
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")
    destination = libdir / (module + suffix)
    shutil.copy2(artifact, destination)
    # Verify the installed artifact resolves its host symbols before reporting success.
    subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(libdir)!r}); __import__({module!r})"],
        check=True,
    )
    print(f"{operation}: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=(*OPERATIONS, "transit"), action="append")
    parser.add_argument("--python-only", action="store_true", help="Skip standalone Rust binary")
    args = parser.parse_args()
    if not args.python_only:
        subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path",
                        str(HERE / "rust-provider" / "Cargo.toml"),
                        "--target-dir", str(HERE.parents[1] / "target")], check=True)
    for operation in build_targets(args.operation or OPERATIONS):
        build(operation)


if __name__ == "__main__":
    main()
