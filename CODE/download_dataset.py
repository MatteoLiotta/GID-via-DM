### File dedicated to downloading the shared Google Drive dataset folder into a local Dataset/ directory.
from parameters import *


def count_images(directory):
    ## Count the number of image files in a directory and its subdirectories.
    return sum(
        1 # Count each image file
        for path in directory.rglob("*") #  Recursively search for files in the directory
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES #  Check if the file has a valid image suffix
    )


def ensure_dataset(project_root):
    """Return Dataset/, downloading it only if it does not already exist."""

    # Check if the dataset directory already exists
    root = Path(project_root).expanduser().resolve()
    target = root / "Dataset"

    # If the dataset directory already exists, skip downloading
    if target.is_dir():
        print(f"Dataset already present; skipping download: {target}")

        # Count the number of images in the downloaded dataset
        image_count = count_images(target)
        print(f"Dataset download complete: {target} ({image_count} images)")
        return target

    # Create the dataset directory and download the dataset from Google Drive
    root.mkdir(parents=True, exist_ok=True)
    print(f"Dataset missing; downloading to: {target}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gdown",
            DEFAULT_DRIVE_URL,
            "--folder",
            "-O",
            str(target),
        ],
        check=True,
    )

    return target



### EXECUTION 
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--project-root",
    default=str(Path(__file__).resolve().parent.parent),
)
args = parser.parse_args()
ensure_dataset(args.project_root)