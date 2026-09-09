"""Image discovery, RGB conversion, patch extraction and augmentation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def find_images(roots: str | Path | Sequence[str | Path]) -> list[Path]:
    """Recursively find supported images"""
    if isinstance(roots, (str, Path)):
        roots = [roots] # This make go throw different code path
    files: list[Path] = [] # Make a list of Path objects to store the found image files
    for root in roots:
        path = Path(root).expanduser() # Convert the root to user home directory
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS: 
            files.append(path) # If the path is a file, add it to the list
        elif path.is_dir(): # If path is a directory, search for image files recursively

            # Search for everything in the directory and its subdirectories
            # But only keep the files that are images
            files.extend( 
                item for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
    return sorted(set(files)) # Necessary to remove duplicates and sort


def split_image_paths(
    roots: str | Path | Sequence[str | Path],
    validation_fraction: float = 0.15,
    seed: int = 1234,
) -> tuple[list[Path], list[Path]]:
    """Split source images into train and validation sets without patch leakage."""
    images = find_images(roots)
    if len(images) < 2:
        raise ValueError("At least two source images are required for a leakage-free train/validation split")
    generator = random.Random(seed)
    generator.shuffle(images)

    validation_count = max(1, round(len(images) * validation_fraction))
    validation_count = min(validation_count, len(images) - 1)

    return images[validation_count:], images[:validation_count]


class ImagePatchDatasetGray(Dataset[torch.Tensor]):
    """Return grayscale patches normalized from ``[0, 255]`` to ``[-1, 1]``."""

    def __init__(
        self,
        roots: str | Path | Sequence[str | Path],
        patch_size: int,
        patches_per_image: int,
        augment: bool = True,
        image_paths: Sequence[str | Path] | None = None,
    ) -> None:

        if patch_size < 1 or patches_per_image < 1:
            raise ValueError("patch_size and patches_per_image must be positive")

        # Use the given root to find the images path
        # It returns a list of images
        self.images = (
            [Path(path) for path in image_paths]
            if image_paths is not None
            else find_images(roots)
        )
        if not self.images:
            raise FileNotFoundError(f"No supported images found in {roots!r}")   
        
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment     

    def __len__(self) -> int:
        # Define the lenght to use it as an iterable object
        return len(self.images) * self.patches_per_image

    def _prepare(self, image: Image.Image) -> Image.Image:
        # Move the image in the correct direction and convert it to grayscale
        image = ImageOps.exif_transpose(image).convert("L") 

        # Recovere the size and scale it to the required dimensione (usually to 128x128)
        width, height = image.size
        scale = max(self.patch_size / width, self.patch_size / height, 1.0)

        # If the images are not perfectably scalable (pixel can't be integers), we need to round it
        if scale > 1.0: 
            size = (round(width * scale), round(height * scale))
            image = image.resize(size, Image.Resampling.BICUBIC)
        
        return image

    def __getitem__(self, index: int) -> torch.Tensor:
        """During the iteration it return each time a 'different' image. 
        It applies crop, augumentation, rotation and normalization"""

        # Allow to go throw the same dataset if the steps are higher than the size of the dataset
        path = self.images[index % len(self.images)] 

        # Prepare the selected image
        with Image.open(path) as source:
            image = self._prepare(source)

        # Further transformation
        if self.augment:

            # Apply a crop with the required patch_size
            image = TF.crop(
                image,
                random.randint(0, image.height - self.patch_size),
                random.randint(0, image.width - self.patch_size),
                self.patch_size,
                self.patch_size,
            )
            if random.random() < 0.5:
                image = TF.hflip(image)
            if random.random() < 0.5:
                image = TF.vflip(image)

            # Rotate only in one of the 4 main orientation
            image = image.rotate(random.choice((0, 90, 180, 270)))
        else:
            image = TF.center_crop(
                image,
                [self.patch_size, self.patch_size],
            )

        # image -> tensor in [0,1] -> tensor in [-1,1]
        return TF.to_tensor(image).mul(2.0).sub(1.0)    
    
class ImagePatchDatasetRGB(Dataset[torch.Tensor]):
    """Return RGB patches normalized from ``[0, 255]`` to ``[-1, 1]``."""

    def __init__(
        self,
        roots: str | Path | Sequence[str | Path],
        patch_size: int = 128,
        patches_per_image: int = 1,
        augment: bool = True,
        image_paths: Sequence[str | Path] | None = None,
    ) -> None:

        if patch_size < 1 or patches_per_image < 1:
            raise ValueError("patch_size and patches_per_image must be positive")

        # Use the given root to find the images path
        # It returns a list of images
        self.images = (
            [Path(path) for path in image_paths]
            if image_paths is not None
            else find_images(roots)
        )
        if not self.images:
            raise FileNotFoundError(f"No supported images found in {roots!r}")   
        
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment  

    def __len__(self) -> int:
        # Define the lenght to use it as an iterable object
        return len(self.images) * self.patches_per_image

    def _prepare(self, image: Image.Image) -> Image.Image:
        # Move the image in the correct direction and convert it to grayscale
        image = ImageOps.exif_transpose(image).convert("RGB") 

        # Recovere the size and scale it to the required dimensione (usually to 128x128)
        width, height = image.size
        scale = max(self.patch_size / width, self.patch_size / height, 1.0)

        # If the images are not perfectably scalable (pixel can't be integers), we need to round it
        if scale > 1.0: 
            size = (round(width * scale), round(height * scale))
            image = image.resize(size, Image.Resampling.BICUBIC)
        
        return image

    def __getitem__(self, index: int) -> torch.Tensor:
        """During the iteration it return each time a 'different' image. 
        It applies crop, augumentation, rotation and normalization"""

        # Allow to go throw the same dataset if the steps are higher than the size of the dataset
        path = self.images[index % len(self.images)] 

        # Prepare the selected image
        with Image.open(path) as source:
            image = self._prepare(source)

        # Further transformation
        if self.augment:

            # Apply a crop with the required patch_size
            image = TF.crop(
                image,
                random.randint(0, image.height - self.patch_size),
                random.randint(0, image.width - self.patch_size),
                self.patch_size,
                self.patch_size,
            )
            if random.random() < 0.5:
                image = TF.hflip(image)
            if random.random() < 0.5:
                image = TF.vflip(image)

            # Rotate only in one of the 4 main orientation
            image = image.rotate(random.choice((0, 90, 180, 270)))
        else:
            image = TF.center_crop(
                image,
                [self.patch_size, self.patch_size],
            )
        

        # image -> tensor in [0,1] -> tensor in [-1,1]
        return TF.to_tensor(image).mul(2.0).sub(1.0)
