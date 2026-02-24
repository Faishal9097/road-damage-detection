"""
Model training script for Road Damage Detection
Updated for LOCAL dataset usage
"""

import sys
from pathlib import Path
from datetime import datetime
import yaml
import warnings

warnings.filterwarnings("ignore")

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from ultralytics import YOLO
from config import DATA_DIR, RESULTS_DIR, MODEL_CONFIG, CLASS_NAMES
from utils import setup_logger

logger = setup_logger(__name__)


class ModelTrainer:
    """Handles model training for road damage detection"""

    def __init__(self, config: dict = None):
        self.config = config or MODEL_CONFIG.copy()
        self.model = None
        self.results = None

        # Experiment directory
        self.experiment_name = f"yolo_exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.exp_dir = RESULTS_DIR / self.experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Experiment directory created: {self.exp_dir}")

    # ============================
    # DATASET YAML
    # ============================

    def prepare_data_config(self) -> Path:
        """Create YOLO dataset.yaml"""

        dataset_yaml = self.exp_dir / "dataset.yaml"

        content = f"""
path: {DATA_DIR.absolute()}
train: train/images
val: val/images
test: test/images

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""

        with open(dataset_yaml, "w") as f:
            f.write(content.strip())

        logger.info(f"Dataset config created at {dataset_yaml}")
        return dataset_yaml

    # ============================
    # TRAINING
    # ============================

    def train_model(self) -> bool:
        print("\n" + "=" * 60)
        print("🚀 TRAINING ROAD DAMAGE DETECTION MODEL (YOLOv8N – FAST MODE)")
        print("=" * 60)

        dataset_yaml = self.prepare_data_config()

        # 🔥 LOAD LARGE MODEL (ACCURACY MODEL, SPEED COMPROMISED)
        try:
            print("\nLoading model: yolov8m.pt (Large model, speed-optimized settings)")
            self.model = YOLO("yolov8m.pt")
            self.config["model_name"] = "yolov8m.pt"
        except Exception as e:
            logger.error(f"Failed to load YOLOv8m model: {e}")
            return False

        print("\nTraining Configuration:")
        print(f" Model        : {self.config['model_name']}")
        print(f" Epochs       : {self.config['epochs']}")
        print(f" Batch Size   : {self.config['batch_size']}")
        print(f" Image Size   : {self.config['image_size']}")
        print(f" Device       : {self.config['device']}")
        print(f" Learning Rate: {self.config['learning_rate']}")
        print(" Mode         : FAST YOLOv8M (accuracy traded for speed)")

        # 🚀 FASTEST POSSIBLE YOLOv8M TRAINING ARGS
        train_args = {
            "data": str(dataset_yaml),

            # 🔥 SHORT TRAINING
            "epochs": self.config["epochs"],
            "patience": self.config["patience"],
            "batch": self.config["batch_size"],
            "imgsz": self.config["image_size"],
            "device": self.config["device"],

            "fraction": 1.0,  # 100% of dataset

            "mosaic": 0.8,
            "mixup": 0.15,
            "copy_paste": 0.1,
            "auto_augment": "randaugment",

            "hsv_h": 0.015,
            "hsv_s": 0.7,
            "hsv_v": 0.4,
            "degrees": 3.0,
            "translate": 0.1,
            "scale": 0.5,
            "shear": 2.0,
            "fliplr": 0.5,

            # 🔥 FREEZE MOST OF THE LARGE BACKBONE
            "freeze": 0,  # VERY important for YOLOv8M speed

            # Optimizer (YOLO best practice)
            "optimizer": "SGD",                     #Recommended AdamW
            "lr0": self.config["learning_rate"],    #Recommended 0.001
            "lrf": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,                 #Recommended 0.01
            # Performance
            "amp": True,
            "cache": False,  # avoids RAM/disk issues
            "workers": 4,
            "val": True,
            "save": True,
            "save_period": 5,

            #Sees objects at different resolutions
            "multi_scale": True,

            "box": 7.5,
            "cls": 1.0,
            "dfl": 1.5,

            # 🔥 MINIMAL OUTPUT
            "project": str(self.exp_dir),
            "name": "train",
            "exist_ok": True,
            "plots": True,
            "verbose": True,
        }

        try:
            self.results = self.model.train(**train_args)
            logger.info("Fast YOLOv8M training completed successfully")
            return True
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return False

    # ============================
    # VALIDATION
    # ============================

    def validate_model(self):
        if self.model is None:
            best_model = self.exp_dir / "train" / "weights" / "best.pt"
            if not best_model.exists():
                logger.error("No trained model found for validation.")
                return None
            self.model = YOLO(str(best_model))

        print("\n🔍 Validating model...")

        try:
            metrics = self.model.val(
                data=str(self.exp_dir / "dataset.yaml"),
                imgsz=self.config["image_size"],
                batch=16,
                conf=self.config["conf_threshold"],
                iou=self.config["iou_threshold"],
                device=self.config["device"],
                plots=True,
            )

            if hasattr(metrics, "box"):
                print("\nValidation Metrics:")
                print(f" mAP50-95 : {metrics.box.map:.4f}")
                print(f" mAP50    : {metrics.box.map50:.4f}")
                print(f" Precision: {metrics.box.mean_results()[0]:.4f}")
                print(f" Recall   : {metrics.box.mean_results()[1]:.4f}")

            return metrics

        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return None

    # ============================
    # EXPORT
    # ============================

    def export_model(self, format: str = "onnx"):
        if self.model is None:
            best_model = self.exp_dir / "train" / "weights" / "best.pt"
            if not best_model.exists():
                logger.error("No trained model found for export.")
                return False
            self.model = YOLO(str(best_model))

        print(f"\n📤 Exporting model to {format.upper()}")

        try:
            path = self.model.export(
                format=format,
                imgsz=self.config["image_size"],
                simplify=True,
                device=self.config["device"],
            )
            logger.info(f"Model exported to {path}")
            return path
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return False

    # ============================
    # FULL PIPELINE
    # ============================

    def run_full_pipeline(self):
        print("\n" + "=" * 60)
        print("FULL TRAINING PIPELINE")
        print("=" * 60)

        if not self.train_model():
            return False

        self.validate_model()
        self.export_model("onnx")

        print("\n" + "=" * 60)
        print("✅ TRAINING PIPELINE COMPLETE")
        print("=" * 60)
        return True


# ============================
# CLI
# ============================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train Road Damage Detection model")
    parser.add_argument("--model", type=str, default=MODEL_CONFIG["model_name"])
    parser.add_argument("--epochs", type=int, default=MODEL_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=MODEL_CONFIG["batch_size"])
    parser.add_argument("--image-size", type=int, default=MODEL_CONFIG["image_size"])
    parser.add_argument("--device", type=str, default=MODEL_CONFIG["device"])

    args = parser.parse_args()

    config = MODEL_CONFIG.copy()
    config.update({
        "model_name": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "device": args.device,
    })

    trainer = ModelTrainer(config)
    trainer.run_full_pipeline()


if __name__ == "__main__":
    main()
