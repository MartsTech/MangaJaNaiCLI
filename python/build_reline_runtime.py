#!/usr/bin/env python3
"""Bundle CPython and uv; ReLine/PyTorch install lazily on the first .pth run."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "target" / "reline-runtime"


def pinned_version(package):
    requirements = ROOT / "python" / "reline-requirements.txt"
    prefix = f"{package}=="
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(prefix):
            return line.strip()[len(prefix):]
    raise RuntimeError(f"{package} must have an exact version pin in {requirements}")


def find_python(root):
    name = "python.exe" if sys.platform == "win32" else "python3.12"
    candidates = sorted(root.rglob(name), key=lambda path: len(path.parts))
    if not candidates:
        raise RuntimeError(f"uv did not install a standalone {name} under {root}")
    return candidates[0]


def main():
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is required to build the bundled Python runtime")

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    python_root = OUTPUT / "python"
    python_root.mkdir(parents=True)
    environment = os.environ.copy()
    environment["UV_PYTHON_INSTALL_DIR"] = str(python_root)
    subprocess.run([uv, "python", "install", "3.12"], check=True, env=environment)
    python = find_python(python_root)
    version = subprocess.run(
        [str(python), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not version.startswith("Python 3.12."):
        raise RuntimeError(f"expected bundled Python 3.12, found {version}")

    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    shutil.copy2(uv, OUTPUT / uv_name)
    shutil.copy2(ROOT / "python" / "reline_worker.py", OUTPUT / "reline_worker.py")
    shutil.copy2(
        ROOT / "python" / "reline-requirements.txt",
        OUTPUT / "reline-requirements.txt",
    )
    manifest = {
        "python": python.relative_to(OUTPUT).as_posix(),
        "uv": uv_name,
        "python_version": version,
        "reline_version": pinned_version("reline"),
        "torch_version": pinned_version("torch"),
    }
    (OUTPUT / "runtime.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "python" / "verify_reline_runtime.py"),
            str(OUTPUT),
        ],
        check=True,
    )
    print(f"Bundled {version} and uv in {OUTPUT}; ReLine/PyTorch are lazy app-local packages")


if __name__ == "__main__":
    main()
