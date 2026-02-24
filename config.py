"""
This file acts as the central control file of the project. It defines where the dataset is located, where outputs should be saved, what classes the model predicts, and how the model should train and infer (epochs, batch size, device, thresholds).
All other files import this file so the entire project runs with consistent paths and settings, without hard-coding values in multiple places.
"""
#Configuration file for Road Damage Detection Project
import os
from pathlib import Path
DATASET_SOURCE_PATH = Path("dataset")


# Base project directory
BASE_DIR = Path(__file__).parent

# Working directories
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PREDICTIONS_DIR = BASE_DIR / "predictions"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

# Create required directories
for dir_path in [
    DATA_DIR, MODELS_DIR, RESULTS_DIR,
    PREDICTIONS_DIR, REPORTS_DIR, LOGS_DIR
]:
    dir_path.mkdir(parents=True, exist_ok=True)


# DATASET STRUCTURE

DATASET_STRUCTURE = {
    'train': {
        'images': DATA_DIR / "train" / "images",
        'labels': DATA_DIR / "train" / "labels"
    },
    'val': {
        'images': DATA_DIR / "val" / "images",
        'labels': DATA_DIR / "val" / "labels"
    },
    'test': {
        'images': DATA_DIR / "test" / "images",
        'labels': DATA_DIR / "test" / "labels"  # optional / may be empty
    }
}

# Create dataset subdirectories
for split in DATASET_STRUCTURE:
    for subfolder in DATASET_STRUCTURE[split]:
        DATASET_STRUCTURE[split][subfolder].mkdir(parents=True, exist_ok=True)


# CLASS CONFIGURATION

CLASS_NAMES = [
    "Longitudinal Crack",
    "Transverse Crack",
    "Alligator Crack",
    "Other Corruption",
    "Pothole"
]

CLASS_MAPPING = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Other Corruption",
    4: "Pothole"
}


# MODEL CONFIGURATION

try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"


# Add the details of the configuration later.....
MODEL_CONFIG = {
    'model_name': 'yolov8m.pt',
    'num_classes': 5,
    'image_size': 480,      #Recommended 768 or 832 or 32x
    'batch_size': 8,
    'epochs': 20,            #Recommeneded 100 to 150
    'patience': 20,          #Increase patience as per need 20-25-40
    'learning_rate': 0.001,
    'device': 'cuda',
    'conf_threshold': 0.20, #Recommended 0.10
    'iou_threshold': 0.5
}






# CONFIG SUMMARY
# This config summary will repeat every time a module call the config file...

def print_config_summary():
    print("\n" + "=" * 60)
    print("ROAD DAMAGE DETECTION - CONFIG SUMMARY")
    print("=" * 60)
    print(f"Dataset Source Path : {DATASET_SOURCE_PATH}")
    print(f"Working Data Dir    : {DATA_DIR}")
    print(f"Model               : {MODEL_CONFIG['model_name']}")
    print(f"Device              : {MODEL_CONFIG['device']}")
    print(f"Image Size          : {MODEL_CONFIG['image_size']}")
    print(f"Batch Size          : {MODEL_CONFIG['batch_size']}")
    print(f"Epochs              : {MODEL_CONFIG['epochs']}")
    print(f"Classes             : {', '.join(CLASS_NAMES)}")
    print("=" * 60 + "\n")


if __name__ != "__main__":
    print_config_summary()
