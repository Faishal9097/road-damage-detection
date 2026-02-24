"""
Dataset analysis and visualization
Updated for LOCAL dataset usage
"""

import sys
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import json
from collections import defaultdict
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from config import DATA_DIR, CLASS_NAMES
from utils import setup_logger

logger = setup_logger(__name__)


class DatasetAnalyzer:
    """Analyzes and visualizes the local road damage dataset"""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)
        self.class_names = CLASS_NAMES
        self.results = {}

    # ============================
    # CLASS DISTRIBUTION ANALYSIS
    # ============================

    def analyze_class_distribution(self) -> Dict:
        print("Analyzing class distribution...")

        for split in ["train", "val"]:
            split_stats = {
                "total_instances": 0,
                "class_counts": defaultdict(int),
                "images_with_class": defaultdict(set),
                "per_image_stats": [],
            }

            labels_dir = self.data_dir / split / "labels"
            if not labels_dir.exists():
                continue

            label_files = list(labels_dir.glob("*.txt"))

            for label_file in tqdm(label_files, desc=f"{split} labels"):
                with open(label_file) as f:
                    lines = f.readlines()

                per_image_counts = defaultdict(int)

                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        class_id = int(parts[0])
                        split_stats["class_counts"][class_id] += 1
                        split_stats["images_with_class"][class_id].add(label_file.stem)
                        per_image_counts[class_id] += 1
                        split_stats["total_instances"] += 1

                split_stats["per_image_stats"].append(
                    {
                        "image_id": label_file.stem,
                        "total_objects": len(lines),
                        "class_counts": dict(per_image_counts),
                    }
                )

            self.results[split] = split_stats

        return self.results

    # ============================
    # IMAGE STATISTICS
    # ============================

    def analyze_image_statistics(self, sample_size: int = 500) -> Dict:
        print("Analyzing image statistics...")

        stats = {
            "widths": [],
            "heights": [],
            "areas": [],
            "aspect_ratios": [],
            "channels": [],
        }

        for split in ["train", "val"]:
            img_dir = self.data_dir / split / "images"
            if not img_dir.exists():
                continue

            images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
            images = images[:sample_size]

            for img_file in tqdm(images, desc=f"{split} images"):
                img = cv2.imread(str(img_file))
                if img is None:
                    continue

                h, w = img.shape[:2]
                c = img.shape[2] if len(img.shape) == 3 else 1

                stats["widths"].append(w)
                stats["heights"].append(h)
                stats["areas"].append(w * h)
                stats["aspect_ratios"].append(w / h)
                stats["channels"].append(c)

        for k in stats:
            stats[k] = np.array(stats[k])

        summary = {}
        if len(stats["widths"]) > 0:
            summary = {
                "total_images": len(stats["widths"]),
                "mean_width": np.mean(stats["widths"]),
                "mean_height": np.mean(stats["heights"]),
                "mean_area": np.mean(stats["areas"]),
                "mean_aspect_ratio": np.mean(stats["aspect_ratios"]),
                "min_width": np.min(stats["widths"]),
                "max_width": np.max(stats["widths"]),
                "min_height": np.min(stats["heights"]),
                "max_height": np.max(stats["heights"]),
            }

        self.results["image_stats"] = stats
        self.results["image_stats_summary"] = summary
        return summary

    # ============================
    # BOUNDING BOX STATISTICS
    # ============================

    def analyze_bounding_boxes(self, sample_size: int = 1000) -> Dict:
        print("Analyzing bounding boxes...")

        bbox = {
            "widths": [],
            "heights": [],
            "areas": [],
            "aspect_ratios": [],
            "class_ids": [],
            "per_class": defaultdict(list),
        }

        for split in ["train", "val"]:
            label_dir = self.data_dir / split / "labels"
            if not label_dir.exists():
                continue

            label_files = list(label_dir.glob("*.txt"))[:sample_size]

            for file in tqdm(label_files, desc=f"{split} bboxes"):
                with open(file) as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 5:
                            cid = int(parts[0])
                            _, _, w, h = map(float, parts[1:5])

                            bbox["widths"].append(w)
                            bbox["heights"].append(h)
                            bbox["areas"].append(w * h)
                            bbox["aspect_ratios"].append(w / h if h else 0)
                            bbox["class_ids"].append(cid)
                            bbox["per_class"][cid].append(w * h)

        for k in ["widths", "heights", "areas", "aspect_ratios", "class_ids"]:
            bbox[k] = np.array(bbox[k])

        summary = {}
        if len(bbox["areas"]) > 0:
            summary = {
                "total_bboxes": len(bbox["areas"]),
                "mean_width": np.mean(bbox["widths"]),
                "mean_height": np.mean(bbox["heights"]),
                "mean_area": np.mean(bbox["areas"]),
                "mean_aspect_ratio": np.mean(bbox["aspect_ratios"]),
            }

        self.results["bbox_stats"] = bbox
        self.results["bbox_summary"] = summary
        return summary

    # ============================
    # REPORT GENERATION
    # ============================

    def generate_comprehensive_report(self, output_dir: Path = Path("reports")):
        output_dir.mkdir(exist_ok=True)

        self.analyze_class_distribution()
        self.analyze_image_statistics()
        self.analyze_bounding_boxes()

        # Convert NumPy types to Python native types for JSON serialization
        report = {
            "dataset_path": str(self.data_dir),
            "num_classes": int(len(self.class_names)),  # Convert to int
            "classes": self.class_names,
            "image_statistics": self._convert_numpy_to_python(self.results.get("image_stats_summary", {})),
            "bbox_statistics": self._convert_numpy_to_python(self.results.get("bbox_summary", {})),
            "class_distribution": {
                split: {int(k): int(v) for k, v in self.results[split]["class_counts"].items()}
                for split in self.results
                if split in ["train", "val"]
            },
        }

        report_path = output_dir / "dataset_analysis_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"✅ Report saved to {report_path}")
        return report

    def _convert_numpy_to_python(self, data):
        """Recursively convert NumPy types to Python native types"""
        if isinstance(data, dict):
            return {k: self._convert_numpy_to_python(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._convert_numpy_to_python(item) for item in data]
        elif isinstance(data, (np.integer, np.int32, np.int64)):
            return int(data)
        elif isinstance(data, (np.floating, np.float32, np.float64)):
            return float(data)
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, np.bool_):
            return bool(data)
        else:
            return data

# ============================
# CLI ENTRY POINT
# ============================

def main():
    analyzer = DatasetAnalyzer()
    analyzer.generate_comprehensive_report()


if __name__ == "__main__":
    main()
