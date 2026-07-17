"""Helper for fetching pretrained assets.

Weights and tokenizer assets are resolved through :mod:`utils.storage`, which
supports local paths and ``hf://<repo_id>/<file>`` URIs. Edit ``ASSETS`` below
to point at wherever you host the weights (a local directory or a Hugging Face
model repo), then run ``python download.py``.
"""

import argparse
import shutil

from utils.storage import resolve_path

# Map of ``source`` -> ``local destination``. ``source`` may be a local path or
# an ``hf://<repo_id>/<file>`` URI.
ASSETS = {
    # "hf://<your-org>/<your-repo>/bert_base_config.json": "./bert_base_config.json",
    # "hf://<your-org>/<your-repo>/image_dinov2_256.pth": "./ckpt/image_dinov2_256.pth",
}


def main():
    parser = argparse.ArgumentParser(description="Fetch pretrained assets (local path or hf:// URI).")
    parser.add_argument("--src", type=str, default=None, help="a single source (local path or hf:// URI)")
    parser.add_argument("--dst", type=str, default=None, help="local destination for --src")
    args = parser.parse_args()

    if args.src:
        local = resolve_path(args.src)
        if args.dst and local != args.dst:
            shutil.copy(local, args.dst)
            print(f"fetched {args.src} -> {args.dst}")
        else:
            print(f"resolved {args.src} -> {local}")
        return

    if not ASSETS:
        print("No assets configured. Edit ASSETS in download.py or pass --src/--dst.")
        return

    for src, dst in ASSETS.items():
        local = resolve_path(src)
        if local != dst:
            shutil.copy(local, dst)
        print(f"fetched {src} -> {dst}")


if __name__ == "__main__":
    main()
