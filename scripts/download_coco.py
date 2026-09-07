import fiftyone as fo
import fiftyone.zoo as foz
fo.config.dataset_zoo_dir = "./data/Dataset"

dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    max_samples=5000,
    shuffle=True,
    seed=42,
)
