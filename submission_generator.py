"""
Submission file generator for Road Damage Detection
Updated for LOCAL dataset usage
"""

import sys
from pathlib import Path
import zipfile
import json
import numpy as np
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from config import DATA_DIR, PREDICTIONS_DIR, CLASS_NAMES
from utils import setup_logger
from inference import RoadDamageDetector

logger = setup_logger(__name__)


class SubmissionGenerator:
    """Generates submission files"""

    def __init__(self, model_path: str | None = None):
        self.detector = RoadDamageDetector(model_path)
        self.predictions_dir = PREDICTIONS_DIR / "submission"
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

    # ============================
    # GENERATE PREDICTIONS
    # ============================

    def generate_predictions(self) -> bool:
        print("\n" + "=" * 60)
        print("GENERATING SUBMISSION PREDICTIONS")
        print("=" * 60)

        test_dir = DATA_DIR / "test" / "images"
        if not test_dir.exists():
            logger.error(f"Test images directory not found: {test_dir}")
            return False

        test_images = list(test_dir.glob("*"))
        if not test_images:
            logger.error("No test images found")
            return False

        print(f"Found {len(test_images)} test images")

        results = []

        for img_path in tqdm(test_images, desc="Running inference"):
            # Change this line (around line 47):
            inference = self.detector.model.predict(
                source=str(img_path),
                conf=self.detector.conf_threshold,
                iou=self.detector.iou_threshold,
                imgsz=self.detector.image_size,
                device=self.detector.device,
                verbose=False,
                # ADD THIS:
                augment=True,  # Enable Test Time Augmentation for submissions
            )

            pred_file = self.predictions_dir / f"{img_path.stem}.txt"

            detections = 0
            with open(pred_file, "w") as f:
                if inference and inference[0].boxes is not None:
                    boxes = inference[0].boxes
                    detections = len(boxes)

                    for box, conf, cls in zip(
                        boxes.xywhn, boxes.conf, boxes.cls
                    ):
                        f.write(
                            f"{int(cls)} "
                            f"{box[0]:.6f} {box[1]:.6f} "
                            f"{box[2]:.6f} {box[3]:.6f} "
                            f"{conf:.6f}\n"
                        )

            results.append({
                "image": img_path.name,
                "detections": detections,
                "prediction_file": pred_file.name,
            })

        self._create_submission_summary(results)
        return True

    # ============================
    # ZIP CREATION
    # ============================

    def create_submission_zip(self, zip_name="submission.zip"):
        files = list(self.predictions_dir.glob("*.txt"))
        if not files:
            logger.error("No prediction files found")
            return None

        zip_path = PREDICTIONS_DIR / zip_name
        print(f"\n📦 Creating ZIP: {zip_path}")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for f in tqdm(files, desc="Adding files"):
                zipf.write(f, f.name)

        print(f"✅ ZIP created ({len(files)} files)")
        self._create_submission_info(zip_path, len(files))
        return zip_path

    # ============================
    # VALIDATION
    # ============================

    def validate_submission_format(self) -> bool:
        print("\n🔍 Validating submission format...")

        files = list(self.predictions_dir.glob("*.txt"))
        if not files:
            logger.error("No files to validate")
            return False

        errors = []

        for file in tqdm(files, desc="Validating"):
            with open(file) as f:
                for line_num, line in enumerate(f, 1):
                    parts = line.strip().split()
                    if len(parts) != 6:
                        errors.append(f"{file.name} line {line_num}: invalid format")
                        continue

                    try:
                        cls = int(parts[0])
                        vals = list(map(float, parts[1:]))

                        if cls < 0 or cls >= len(CLASS_NAMES):
                            errors.append(f"{file.name} line {line_num}: invalid class")

                        if not all(0 <= v <= 1 for v in vals):
                            errors.append(f"{file.name} line {line_num}: values out of range")

                    except Exception as e:
                        errors.append(f"{file.name} line {line_num}: {e}")

        if errors:
            print(f"\n❌ {len(errors)} validation errors found")
            for e in errors[:10]:
                print(" ", e)
            return False

        print("✅ Submission format valid")
        return True

    # ============================
    # SUMMARY
    # ============================

    def _create_submission_summary(self, results: list):
        import pandas as pd

        df = pd.DataFrame(results)
        summary_path = self.predictions_dir / "submission_summary.csv"
        df.to_csv(summary_path, index=False)

        stats = {
            "total_images": len(df),
            "images_with_detections": int((df["detections"] > 0).sum()),
            "total_detections": int(df["detections"].sum()),
            "avg_detections_per_image": float(df["detections"].mean()),
        }

        stats_path = self.predictions_dir / "submission_statistics.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        print("\n📊 Submission Summary")
        for k, v in stats.items():
            print(f"{k}: {v}")

    def _create_submission_info(self, zip_path: Path, file_count: int):
        info = {
            "zip_file": zip_path.name,
            "file_count": file_count,
            "confidence_threshold": self.detector.conf_threshold,
            "iou_threshold": self.detector.iou_threshold,
            "image_size": self.detector.image_size,
            "classes": CLASS_NAMES,
        }

        info_path = PREDICTIONS_DIR / "submission_info.json"
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

        print(f"📋 Submission info saved to {info_path}")

    # ============================
    # FULL PIPELINE
    # ============================

    def run_full_submission_pipeline(self):
        if not self.generate_predictions():
            return False

        if not self.validate_submission_format():
            print("⚠️ Validation failed. Fix errors before submission.")
            return False

        zip_path = self.create_submission_zip()
        if not zip_path:
            return False

        print("\n" + "=" * 60)
        print("✅ SUBMISSION READY")
        print("=" * 60)
        print(f"Submission ZIP: {zip_path}")
        return True


# ============================
# CLI
# ============================

def main():
    import argparse

    parser = argparse.ArgumentParser("Submission Generator")
    parser.add_argument("--model", type=str)
    parser.add_argument("--validate", action="store_true")

    args = parser.parse_args()

    generator = SubmissionGenerator(args.model)

    if args.validate:
        generator.validate_submission_format()
    else:
        generator.run_full_submission_pipeline()


if __name__ == "__main__":
    main()
