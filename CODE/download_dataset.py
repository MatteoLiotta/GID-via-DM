#!/usr/bin/env python3
"""Download the shared Google Drive Dataset folder once, then reuse it.

The public Drive link points to a parent folder containing ``Dataset``. Files
are downloaded into a resumable staging directory. The final ``Dataset`` path
is created only after gdown reports success, so an interrupted first download
cannot be mistaken for a complete dataset on the next run.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_DRIVE_URL = (
    "https://drive.google.com/drive/folders/"
    "1Dwpz5f6EYz_LqreqvHNm03u2O6Hl1GTz?usp=drive_link"
)
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def count_images(directory: Path) -> int:
    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def dataset_is_ready(directory: Path) -> bool:
    return directory.is_dir() and any(
        path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        for path in directory.rglob("*")
    )


def find_downloaded_dataset(staging: Path, dataset_name: str) -> Path:
    candidates = sorted(
        (
            path
            for path in staging.rglob(dataset_name)
            if path.is_dir() and dataset_is_ready(path)
        ),
        key=lambda path: len(path.relative_to(staging).parts),
    )
    if candidates:
        shallowest_depth = len(candidates[0].relative_to(staging).parts)
        shallowest = [
            path
            for path in candidates
            if len(path.relative_to(staging).parts) == shallowest_depth
        ]
        if len(shallowest) == 1:
            return shallowest[0]
        raise RuntimeError(
            f"The Drive download contains multiple '{dataset_name}' folders: {shallowest}"
        )
    raise RuntimeError(
        f"Download completed but no non-empty '{dataset_name}' folder was found in {staging}."
    )


def _remove_empty_target(target: Path) -> None:
    if not target.exists():
        return
    if not target.is_dir():
        raise RuntimeError(f"Dataset target exists but is not a directory: {target}")
    try:
        target.rmdir()
    except OSError as error:
        raise RuntimeError(
            f"Dataset target exists but contains no images: {target}. "
            "Move or remove it before retrying."
        ) from error


def ensure_dataset(
    project_root: str | Path,
    url: str = DEFAULT_DRIVE_URL,
    dataset_name: str = "Dataset",
) -> Path:
    """Return the local Dataset path, downloading it only when absent."""
    root = Path(project_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / dataset_name
    lock_path = root / ".dataset-download.lock"
    staging = root / ".dataset_download.partial"

    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if dataset_is_ready(target):
            print(f"Dataset already present; skipping download: {target}")
            return target

        _remove_empty_target(target)
        if importlib.util.find_spec("gdown") is None:
            raise RuntimeError(
                "gdown is required for the first dataset download. "
                "Run: pip install -r CODE/requirements.txt"
            )

        staging.mkdir(parents=True, exist_ok=True)
        print(f"Dataset missing; downloading shared Drive folder into {staging}")
        command = [
            sys.executable,
            "-m",
            "gdown",
            url,
            "--folder",
            "--continue",
            "-O",
            str(staging),
        ]
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Dataset download failed with exit code {error.returncode}. "
                f"Partial files remain in {staging} and will be resumed next run."
            ) from error

        downloaded_dataset = find_downloaded_dataset(staging, dataset_name)
        os.replace(downloaded_dataset, target)
        (target / ".download_complete").write_text(url + "\n", encoding="utf-8")
        if staging.exists():
            shutil.rmtree(staging)

        image_count = count_images(target)
        print(f"Dataset download complete ({image_count} images): {target}")
        return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root where Dataset/ will be created",
    )
    parser.add_argument("--url", default=DEFAULT_DRIVE_URL)
    parser.add_argument("--dataset-name", default="Dataset")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ensure_dataset(args.project_root, args.url, args.dataset_name)


if __name__ == "__main__":
    main()
