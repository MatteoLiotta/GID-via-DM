import argparse
import fcntl
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

DEFAULT_DRIVE_URL = "https://drive.google.com/drive/folders/1Dwpz5f6EYz_LqreqvHNm03u2O6Hl1GTz?usp=drive_link"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

