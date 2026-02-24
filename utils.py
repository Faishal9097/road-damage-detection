"""
Utility functions for Road Damage Detection project
(Local dataset – no changes required)
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
import yaml
import numpy as np
import random
import torch
import time


# ============================
# LOGGING
# ============================

def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Setup logger with consistent formatting
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(log_dir / f"{name}.log")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


# ============================
# RANDOM SEED
# ============================

def set_random_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


# ============================
# CONFIG I/O
# ============================

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration file"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], config_path: Path):
    """Save configuration to YAML"""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)


# ============================
# IOU + NMS
# ============================

def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Calculate Intersection over Union (IoU)
    Supports [x1,y1,x2,y2] or [xc,yc,w,h]
    """

    if box1[2] <= 1 and box1[3] <= 1:
        box1 = np.array([
            box1[0] - box1[2] / 2,
            box1[1] - box1[3] / 2,
            box1[0] + box1[2] / 2,
            box1[1] + box1[3] / 2
        ])
        box2 = np.array([
            box2[0] - box2[2] / 2,
            box2[1] - box2[3] / 2,
            box2[0] + box2[2] / 2,
            box2[1] + box2[3] / 2
        ])

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def non_max_suppression(
    boxes: List[np.ndarray],
    scores: List[float],
    iou_threshold: float = 0.5
) -> List[int]:
    """Simple Non-Max Suppression"""

    if not boxes:
        return []

    boxes = np.array(boxes)
    scores = np.array(scores)
    order = scores.argsort()[::-1]

    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        ious = np.array([
            calculate_iou(boxes[i], boxes[j])
            for j in order[1:]
        ])

        order = order[1:][ious <= iou_threshold]

    return keep


# ============================
# VISUALIZATION HELPERS
# ============================

def create_color_map(num_classes: int) -> np.ndarray:
    """Create color map for visualization"""
    import matplotlib.pyplot as plt
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    return (colors[:, :3] * 255).astype(int)


# ============================
# TIME HELPERS
# ============================

def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


class Timer:
    """Simple timing context manager"""

    def __init__(self, name: str = "Task"):
        self.name = name
        self.start = None

    def __enter__(self):
        self.start = time.time()
        print(f"⏱️  Starting {self.name}...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start
        print(f"✅ {self.name} completed in {format_time(elapsed)}")

    @property
    def elapsed(self):
        return time.time() - self.start if self.start else 0


# ============================
# SYSTEM INFO
# ============================

def get_gpu_info() -> Dict[str, Any]:
    info = {
        "available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": None,
        "memory_allocated": None,
        "memory_reserved": None,
    }

    if info["available"]:
        info["device_name"] = torch.cuda.get_device_name(0)
        info["memory_allocated"] = torch.cuda.memory_allocated(0) / 1024**3
        info["memory_reserved"] = torch.cuda.memory_reserved(0) / 1024**3

    return info


def print_system_info():
    import platform
    import psutil

    print("=" * 50)
    print("SYSTEM INFORMATION")
    print("=" * 50)
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"CPU cores: {psutil.cpu_count(logical=True)}")
    mem = psutil.virtual_memory()
    print(f"RAM: {mem.total / 1024**3:.1f} GB")

    gpu = get_gpu_info()
    if gpu["available"]:
        print(f"GPU: {gpu['device_name']}")
        print(f"GPU Memory Allocated: {gpu['memory_allocated']:.2f} GB")
    else:
        print("GPU: Not available")

    print("=" * 50)


def check_dependencies():
    required = [
        "torch", "torchvision", "ultralytics", "opencv-python",
        "numpy", "pandas", "matplotlib", "Pillow", "tqdm", "pyyaml"
    ]

    missing = []
    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)

    if missing:
        print("❌ Missing packages:")
        for m in missing:
            print(" ", m)
        return False

    print("✅ All dependencies installed")
    return True


if __name__ == "__main__":
    print_system_info()
    check_dependencies()
