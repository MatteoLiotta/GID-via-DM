"""Image discovery, random patch training data, and batched inference data."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _paths_from_text_file(path: Path) -> Iterable[Path]:
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line).expanduser()
        if not candidate.is_absolute():
            relative_to_list = path.parent / candidate
            candidate = relative_to_list if relative_to_list.exists() else candidate
        yield candidate


def discover_images(roots: Sequence[str | Path]) -> List[Path]:
    """Resolve image files from directories, individual images, or text manifests."""
    images: List[Path] = []
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if root.is_file() and root.suffix.lower() == ".txt":
            candidates = _paths_from_text_file(root)
        elif root.is_file():
            candidates = (root,)
        elif root.is_dir():
            candidates = root.rglob("*")
        else:
            raise FileNotFoundError(f"Dataset path does not exist: {root}")
        images.extend(
            path.resolve()
            for path in candidates
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    unique = sorted(set(images))
    if not unique:
        raise RuntimeError(f"No supported images found in: {list(map(str, roots))}")
    return unique


def load_grayscale(path: Path) -> torch.Tensor:
    """Load one image as a CHW float tensor in the paper's [0, 255] domain."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32).copy()
    return torch.from_numpy(array).unsqueeze(0)


class ImagePatchDataset(Dataset[torch.Tensor]):
    """Random grayscale crops, with flips/90-degree rotations as augmentation."""

    def __init__(
        self,
        roots: Sequence[str | Path],
        patch_size: int = 128,
        patches_per_image: int = 8,
        augment: bool = True,
    ) -> None:
        self.images = discover_images(roots)
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images) * self.patches_per_image

    def __getitem__(self, index: int) -> torch.Tensor:
        image = load_grayscale(self.images[index % len(self.images)])
        _, height, width = image.shape

        pad_height = max(0, self.patch_size - height)
        pad_width = max(0, self.patch_size - width)
        if pad_height or pad_width:
            image = functional.pad(image, (0, pad_width, 0, pad_height), mode="replicate")
            _, height, width = image.shape

        top = random.randint(0, height - self.patch_size)
        left = random.randint(0, width - self.patch_size)
        image = image[:, top : top + self.patch_size, left : left + self.patch_size]

        if self.augment:
            if random.random() < 0.5:
                image = image.flip(-1)
            if random.random() < 0.5:
                image = image.flip(-2)
            image = torch.rot90(image, random.randrange(4), dims=(-2, -1))
        return image.contiguous()


class InferenceImageDataset(Dataset[Dict[str, object]]):
    def __init__(self, input_path: str | Path) -> None:
        root = Path(input_path).expanduser()
        self.input_root = root if root.is_dir() else root.parent
        self.images = discover_images((root,))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.images[index]
        image = load_grayscale(path)
        try:
            relative_path = path.relative_to(self.input_root.resolve())
        except ValueError:
            relative_path = Path(path.name)
        return {
            "image": image,
            "path": path,
            "relative_path": relative_path,
            "size": tuple(image.shape[-2:]),
        }


def padded_inference_collate(
    examples: Sequence[Dict[str, object]], multiple: int = 8
) -> Dict[str, object]:
    """Pad variable-size images so a DataLoader still processes a true batch."""
    heights = [int(example["size"][0]) for example in examples]  # type: ignore[index]
    widths = [int(example["size"][1]) for example in examples]  # type: ignore[index]
    max_height = ((max(heights) + multiple - 1) // multiple) * multiple
    max_width = ((max(widths) + multiple - 1) // multiple) * multiple
    batch = []
    for example in examples:
        image = example["image"]
        assert isinstance(image, torch.Tensor)
        height, width = image.shape[-2:]
        batch.append(
            functional.pad(image, (0, max_width - width, 0, max_height - height), mode="replicate")
        )
    return {
        "images": torch.stack(batch),
        "paths": [example["path"] for example in examples],
        "relative_paths": [example["relative_path"] for example in examples],
        "sizes": list(zip(heights, widths)),
    }
