from parameters import *
from dataset_construction import *
# Fixed project dataset: check/download automatically when this module is imported.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ensure_dataset(PROJECT_ROOT)


def get_images() -> List[Path]:
    """Return all supported images from the fixed Dataset/ directory."""
    images = sorted(
        path.resolve()
        for path in DATASET_PATH.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

    if not images:
        raise RuntimeError(f"No supported images found in {DATASET_PATH}")

    return images


def load_grayscale(path: Path) -> torch.Tensor:
    """Load one image as a CHW float tensor in the [0, 255] domain."""
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32).copy()

    return torch.from_numpy(array).unsqueeze(0)


class ImagePatchDataset(Dataset):
    """Random grayscale crops from the fixed training dataset."""

    def __init__(
        self,
        patch_size: int = 128,
        patches_per_image: int = 8,
        augment: bool = True,
    ) -> None:
        self.images = get_images()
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
            image = functional.pad(
                image,
                (0, pad_width, 0, pad_height),
                mode="replicate",
            )
            _, height, width = image.shape

        top = random.randint(0, height - self.patch_size)
        left = random.randint(0, width - self.patch_size)

        image = image[
            :,
            top : top + self.patch_size,
            left : left + self.patch_size,
        ]

        if self.augment:
            if random.random() < 0.5:
                image = image.flip(-1)
            if random.random() < 0.5:
                image = image.flip(-2)

            image = torch.rot90(
                image,
                random.randrange(4),
                dims=(-2, -1),
            )

        return image.contiguous()


def discover_inference_images(input_path: str | Path) -> List[Path]:
    """Resolve one image or all supported images inside a directory."""
    root = Path(input_path).expanduser()

    if root.is_file():
        images = [root] if root.suffix.lower() in IMAGE_SUFFIXES else []
    elif root.is_dir():
        images = [
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
    else:
        raise FileNotFoundError(f"Input path does not exist: {root}")

    images = sorted(path.resolve() for path in images)

    if not images:
        raise RuntimeError(f"No supported images found in {root}")

    return images


class InferenceImageDataset(Dataset):
    """Dataset for inference on one image or an arbitrary image directory."""

    def __init__(self, input_path: str | Path) -> None:
        root = Path(input_path).expanduser()
        self.input_root = root if root.is_dir() else root.parent
        self.images = discover_inference_images(root)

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
    examples: Sequence[Dict[str, object]],
    multiple: int = 8,
) -> Dict[str, object]:
    """Pad variable-size images so a DataLoader can process a true batch."""
    heights = [int(example["size"][0]) for example in examples]
    widths = [int(example["size"][1]) for example in examples]

    max_height = ((max(heights) + multiple - 1) // multiple) * multiple
    max_width = ((max(widths) + multiple - 1) // multiple) * multiple

    batch = []

    for example in examples:
        image = example["image"]
        assert isinstance(image, torch.Tensor)

        height, width = image.shape[-2:]

        batch.append(
            functional.pad(
                image,
                (0, max_width - width, 0, max_height - height),
                mode="replicate",
            )
        )

    return {
        "images": torch.stack(batch),
        "paths": [example["path"] for example in examples],
        "relative_paths": [example["relative_path"] for example in examples],
        "sizes": list(zip(heights, widths)),
    }
