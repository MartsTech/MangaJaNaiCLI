#!/usr/bin/env python3
"""Keep a configured ReLine pipeline alive and serve one-image folder jobs over stdio."""

import argparse
import contextlib
import json
import sys
import traceback


def send(value):
    sys.stdout.buffer.write(json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device-name", required=True)
    args = parser.parse_args()

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; ReLine .pth inference does not allow CPU fallback")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one CUDA GPU after device selection")
        actual_name = torch.cuda.get_device_name(0).strip()
        if actual_name.casefold() != args.device_name.strip().casefold():
            raise RuntimeError(
                f"selected GPU mismatch: MangaJaNai selected '{args.device_name}', CUDA exposed '{actual_name}'"
            )

        with contextlib.redirect_stdout(sys.stderr):
            from reline import Pipeline

            with open(args.config, encoding="utf-8") as config_file:
                pipeline = Pipeline.from_json(json.load(config_file))
    except BaseException as error:
        traceback.print_exc(file=sys.stderr)
        send({"ready": False, "error": str(error)})
        return 2

    send({"ready": True, "device": actual_name})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("op") == "shutdown":
                break
            if request.get("op") != "run":
                raise RuntimeError("unknown worker operation")
            with contextlib.redirect_stdout(sys.stderr):
                pipeline.process_linear(with_tqdm=False)
            send({"ok": True})
        except BaseException as error:
            traceback.print_exc(file=sys.stderr)
            send({"ok": False, "error": str(error)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
