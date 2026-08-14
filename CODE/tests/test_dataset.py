from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import ImagePatchDataset, discover_images


class DatasetTests(unittest.TestCase):
    def test_directory_and_manifest_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "one.png"
            Image.fromarray(np.full((12, 10), 128, dtype=np.uint8)).save(image_path)
            manifest = root / "images.txt"
            manifest.write_text("one.png\n", encoding="utf-8")
            self.assertEqual(discover_images((root,)), [image_path.resolve()])
            dataset = ImagePatchDataset((manifest,), patch_size=16, patches_per_image=2)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(tuple(dataset[0].shape), (1, 16, 16))


if __name__ == "__main__":
    unittest.main()
