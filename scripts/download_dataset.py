# Download the COCO-2017 dataset using FiftyOne's dataset zoo
# 5000 instances, are enough for our purposes, since we take different 128x128 crops each time.

import fiftyone as fo
import fiftyone.zoo as foz

fo.config.dataset_zoo_dir = "./datacoco"

dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    max_samples=5000,
    shuffle=True,
    seed=42,
)