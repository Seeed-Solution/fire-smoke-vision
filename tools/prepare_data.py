#!/usr/bin/env python3
"""Download and prepare D-Fire dataset in YOLO format for fire-smoke-vision."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import yaml


def prepare_dfire(out_dir: Path) -> Path:
    """Download `Stevebirth/fire-ulm-dfire` from Hugging Face and emit `data.yaml`."""
    from huggingface_hub import snapshot_download

    raw_dir = out_dir / "dfire_raw"
    snapshot_download(
        repo_id="Stevebirth/fire-ulm-dfire",
        repo_type="dataset",
        local_dir=str(raw_dir),
    )

    # Normalize directory layout if needed; locate train/val image dirs.
    train_imgs = next((p for p in raw_dir.rglob("images") if "train" in str(p).lower()), None)
    val_imgs = next((p for p in raw_dir.rglob("images") if any(k in str(p).lower() for k in ("val", "valid", "test"))), None)
    if train_imgs is None or val_imgs is None:
        raise RuntimeError(f"Could not locate train/val image directories inside {raw_dir}")

    data_yaml = out_dir / "data.yaml"
    cfg = {
        "path": str(raw_dir.resolve()),
        "train": str(train_imgs.relative_to(raw_dir)),
        "val": str(val_imgs.relative_to(raw_dir)),
        "names": {0: "smoke", 1: "fire"},
    }
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Prepared D-Fire dataset config: {data_yaml}")
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="Output dataset root")
    ap.add_argument("--clean", action="store_true", help="Remove existing output dir first")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_dfire(out_dir)


if __name__ == "__main__":
    main()
