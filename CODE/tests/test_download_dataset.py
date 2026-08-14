from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from download_dataset import dataset_is_ready, ensure_dataset, find_downloaded_dataset


class DownloadDatasetTests(unittest.TestCase):
    def test_existing_dataset_skips_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "Dataset" / "DIV2K_train_HR" / "0001.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"test")
            result = ensure_dataset(root, url="https://invalid.example/not-used")
            self.assertEqual(result, root / "Dataset")
            self.assertTrue(dataset_is_ready(result))

    def test_finds_nested_dataset_after_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory)
            image = staging / "shared-folder" / "Dataset" / "images" / "one.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"test")
            self.assertEqual(
                find_downloaded_dataset(staging, "Dataset"),
                staging / "shared-folder" / "Dataset",
            )


if __name__ == "__main__":
    unittest.main()
