#!/usr/bin/env python3
"""Verify the bundled Python/uv sidecar and its pinned optional packages."""

import json
import os
import subprocess
import sys
from pathlib import Path


def pinned_version(requirements, package):
    prefix = f"{package}=="
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(prefix):
            return line.strip()[len(prefix):]
    raise RuntimeError(f"{package} has no exact version pin in {requirements}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_reline_runtime.py RUNTIME_FOLDER")

    root = Path(sys.argv[1]).resolve()
    manifest = json.loads((root / "runtime.json").read_text(encoding="utf-8"))
    python = root / manifest["python"]
    uv = root / manifest["uv"]
    worker = root / "reline_worker.py"
    requirements = root / "reline-requirements.txt"
    for label, path in [
        ("Python", python),
        ("uv", uv),
        ("ReLine worker", worker),
        ("package pins", requirements),
    ]:
        if not path.is_file():
            raise RuntimeError(f"bundled {label} is missing: {path}")

    version = subprocess.run(
        [str(python), "--version"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if version != manifest["python_version"]:
        raise RuntimeError(f"bundled Python version mismatch: {version} != {manifest['python_version']}")
    subprocess.run([str(uv), "--version"], check=True, capture_output=True, text=True)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    environment["PYTHONNOUSERSITE"] = "1"
    optional_packages = subprocess.run(
        [
            str(python),
            "-s",
            "-c",
            "import importlib.util, sys; "
            "found = [name for name in ('reline', 'torch') "
            "if importlib.util.find_spec(name) is not None]; "
            "print(', '.join(found)); sys.exit(bool(found))",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    if optional_packages.returncode:
        raise RuntimeError(
            "ReLine/PyTorch must not be bundled in the Python sidecar: "
            f"{optional_packages.stdout.strip()}"
        )
    for package in ("reline", "torch"):
        pinned = pinned_version(requirements, package)
        if pinned != manifest[f"{package}_version"]:
            raise RuntimeError(f"{package} pin differs from runtime.json: {pinned}")
    print(
        f"Verified bundled {version} and uv without ReLine/PyTorch; pins are "
        f"ReLine {manifest['reline_version']} / PyTorch {manifest['torch_version']} in {root}"
    )


if __name__ == "__main__":
    main()
