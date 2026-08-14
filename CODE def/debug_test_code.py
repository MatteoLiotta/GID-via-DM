from pathlib import Path
from dataset_construction import *

DATASET_PATH = Path(__file__).resolve().parent.parent / "Dataset"

print("Dataset path:", DATASET_PATH)
print("Exists:", DATASET_PATH.exists())

train_dataset = ImagePatchDataset(
    roots=[DATASET_PATH],
    patch_size=128,
    patches_per_image=8,
    augment=True,
)

save_training_patches(train_dataset)

print("Number of training samples:", len(train_dataset))
print("One patch shape:", train_dataset[0].shape)
