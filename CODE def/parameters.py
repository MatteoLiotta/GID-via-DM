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
from typing import Any, Dict, Tuple, List, Sequence, Iterable
import random
import numpy as np
import math
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

DEFAULT_DRIVE_URL = "https://drive.google.com/drive/folders/1Dwpz5f6EYz_LqreqvHNm03u2O6Hl1GTz?usp=drive_link"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

### IMAGE PARAMS
PATCH_SIZE = 128
ROOTS = ["Dataset"]
PATCHES_PER_IMAGE = 8
AUGMENT = True

### MODEL PARAMS
IMAGE_CHANNELS = 1
BASE_CHANNELS = 64
CHANNEL_MULTIPLIERS = (1, 2, 4, 8)
NUM_RES_BLOCKS = 2
TIME_EMBEDDING_DIM = 256
DROPOUT = 0.0
ATTENTION_LEVELS = (3,)
ATTENTION_HEADS = 4
GRADIENT_CHECKPOINTING = False

### NOISE PARAMS
NOISE = "gaussian"
DIFFUSION_STEPS = 20
GAUSSIAN_SIGMA = 25.0
GAMMA_ALPHA = 26.0
POISSON_LAMBDA = 0.2
INTENSITY_MAX = 255.0