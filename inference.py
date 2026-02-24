"""
Inference script for Road Damage Detection
Updated for LOCAL dataset usage
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from ultralytics import YOLO
from config import DATA_DIR, PREDICTIONS_DIR, RESULTS_DIR, MODEL_CONFIG, CLASS_NAMES
from utils import setup_logger

logger = setup_logger(__name__)


class RoadDamageDetector:
    """Road damage detection using trained YOLO model"""

    def __init__(self, model_path: Path | str | None = None):

        # Auto-load latest trained model if not provided
        if model_path is None:
            exp_dirs = sorted(RESULTS_DIR.glob("yolo_exp_*"))
            if exp_dirs:
                model_path = exp_dirs[-1] / "train" / "weights" / "best.pt"

        if model_path and Path(model_path).exists():
            logger.info(f"Loading model from {model_path}")
            self.model = YOLO(str(model_path))
        else:
            logger.warning("No trained model found. Loading yolov8m.pt")
            self.model = YOLO("yolov8m.pt")

        self.conf_threshold = MODEL_CONFIG["conf_threshold"]
        self.iou_threshold = MODEL_CONFIG["iou_threshold"]
        self.image_size = MODEL_CONFIG["image_size"]
        self.device = MODEL_CONFIG["device"]

        self.colors = plt.cm.tab10(np.linspace(0, 1, len(CLASS_NAMES)))

    # ============================
    # SINGLE IMAGE
    # ============================

    def predict_image(self, image_path: Path, save_result=True, output_dir=None):
        if not image_path.exists():
            logger.error(f"Image not found: {image_path}")
            return None

        results = self.model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        predictions = []

        if results and results[0].boxes is not None:
            for box, conf, cls in zip(
                results[0].boxes.xyxy,
                results[0].boxes.conf,
                results[0].boxes.cls,
            ):
                predictions.append({
                    "class_id": int(cls),
                    "class_name": CLASS_NAMES[int(cls)],
                    "confidence": float(conf),
                    "bbox": {
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                    },
                })

        if save_result:
            output_dir = output_dir or (PREDICTIONS_DIR / "visualizations")
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path = output_dir / f"{image_path.stem}_detected.jpg"
            self._visualize_predictions(image_path, predictions, out_path)

        return {
            "image_path": str(image_path),
            "predictions": predictions,
            "total_detections": len(predictions),
        }

    # ============================
    # BATCH MODE
    # ============================

    def predict_batch(self, image_dir: Path):
        if not image_dir.exists():
            logger.error("Image directory not found")
            return []

        images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
        if not images:
            logger.warning("No images found")
            return []

        output_dir = PREDICTIONS_DIR / "batch_results"
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for img in tqdm(images, desc="Running inference"):
            res = self.predict_image(img, save_result=True, output_dir=output_dir)
            if res:
                results.append(res)

        return results

    # ============================
    # TEST SET
    # ============================

    def predict_test_set(self):
        test_dir = DATA_DIR / "test" / "images"
        if not test_dir.exists():
            logger.error("Test directory not found")
            return None

        output_dir = PREDICTIONS_DIR / "test_predictions"
        output_dir.mkdir(parents=True, exist_ok=True)

        for img in tqdm(list(test_dir.glob("*")), desc="Test inference"):
            self.model.predict(
                source=str(img),
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                device=self.device,
                save_txt=True,
                save_conf=True,
                project=str(output_dir),
                name="preds",
                exist_ok=True,
                verbose=False,
            )

        print(f"✅ Test predictions saved to {output_dir}")

    # ============================
    # VISUALIZATION
    # ============================

    def _visualize_predictions(self, image_path, predictions, output_path):
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except:
            font = ImageFont.load_default()

        for pred in predictions:
            bbox = pred["bbox"]
            cid = pred["class_id"]
            conf = pred["confidence"]
            color = tuple(int(255 * c) for c in self.colors[cid][:3])

            draw.rectangle(
                [(bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"])],
                outline=color,
                width=3,
            )

            label = f"{pred['class_name']} {conf:.2f}"
            draw.text((bbox["x1"], bbox["y1"] - 15), label, fill=color, font=font)

        img.save(output_path)

    # ============================
    # DEMO
    # ============================

    def demo(self, num_samples=6):
        train_dir = DATA_DIR / "train" / "images"
        images = list(train_dir.glob("*"))[:num_samples]

        demo_dir = PREDICTIONS_DIR / "demo"
        demo_dir.mkdir(parents=True, exist_ok=True)

        for img in images:
            result = self.predict_image(img, save_result=True, output_dir=demo_dir)
            print(f"{img.name}: {result['total_detections']} detections")

    def predict_test_set_with_tta(self):
        """Generate predictions with Test Time Augmentation (boosts accuracy)"""
        test_dir = DATA_DIR / "test" / "images"
        if not test_dir.exists():
            logger.error("Test directory not found")
            return None

        output_dir = PREDICTIONS_DIR / "test_predictions_tta"
        output_dir.mkdir(parents=True, exist_ok=True)

        for img in tqdm(list(test_dir.glob("*")), desc="Test inference with TTA"):
            self.model.predict(
                source=str(img),
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                device=self.config["device"],
                save_txt=True,
                save_conf=True,
                project=str(output_dir),
                name="preds",
                exist_ok=True,
                verbose=False,
                augment=True,  # ← THIS LINE ADDS TEST TIME AUGMENTATION
            )

        print(f"✅ Test predictions with TTA saved to {output_dir}")
        return output_dir

# ============================
# CLI
# ============================

def main():
    import argparse

    parser = argparse.ArgumentParser("Road Damage Detection Inference")
    parser.add_argument("--image", type=str)
    parser.add_argument("--dir", type=str)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--model", type=str)

    args = parser.parse_args()

    detector = RoadDamageDetector(args.model)

    if args.image:
        detector.predict_image(Path(args.image))
    elif args.dir:
        detector.predict_batch(Path(args.dir))
    elif args.test:
        detector.predict_test_set()
    else:
        detector.demo()


if __name__ == "__main__":
    main()
