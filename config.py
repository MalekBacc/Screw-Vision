
from pathlib import Path
import torch

# Project directories
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
ASSETS_DIR = BASE_DIR / "assets"

# Device configuration
DEVICE = torch.device("cpu")

# CNN models
MODEL_PATHS = {
    "ResNet18": CHECKPOINT_DIR / "resnet18_best_v2.pth",
    "EfficientNet-B0": CHECKPOINT_DIR / "efficientnet_b0_best.pth",
    "MobileNetV3-Small": CHECKPOINT_DIR / "mobilenet_v3_small_best.pth",
}

# PatchCore files
PATCHCORE_PATH = CHECKPOINT_DIR / "patchcore_screw.pth"
PATCHCORE_THRESHOLDS_PATH = CHECKPOINT_DIR / "patchcore_thresholds.json"

# Image configuration
IMAGE_SIZE = 320

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["Normal", "Defective"]

# Application
APP_NAME = "SCREW VISION"
APP_VERSION = "1.0.0"
