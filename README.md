# 🛣️ Road Damage Detection using YOLOv8

An end-to-end deep learning pipeline for detecting road damages using
YOLOv8. This project includes dataset management, analysis, training,
inference, and automated submission generation.

------------------------------------------------------------------------

## 📌 Project Overview

Road infrastructure monitoring is crucial for public safety and smart
city planning. This project detects multiple types of road damage from
images using YOLOv8.

### 🎯 Detected Classes

-   Longitudinal Crack
-   Transverse Crack
-   Alligator Crack
-   Other Corruption
-   Pothole

------------------------------------------------------------------------

## 🧠 Model Details

-   Model: **YOLOv8m**
-   Framework: PyTorch + Ultralytics
-   Image Size: 480
-   Epochs: 20
-   Batch Size: 8
-   GPU Supported (CUDA)

------------------------------------------------------------------------

## 📊 Validation Results

  Metric      Score
  ----------- --------
  mAP@50-95   0.3347
  mAP@50      0.5992
  Precision   0.5894
  Recall      0.5655

------------------------------------------------------------------------

## 📂 Project Structure

    road-damage-detection/
    │
    ├── config.py                # Central configuration
    ├── main.py                  # Main entry point
    ├── data_manager.py          # Dataset setup & verification
    ├── dataset_analyzer.py      # Dataset statistics & report
    ├── model_trainer.py         # Training pipeline
    ├── inference.py             # Inference engine
    ├── submission_generator.py  # Submission creation
    ├── split.py                 # Dataset sampling utility
    ├── utils.py                 # Utility functions
    │
    ├── requirements.txt
    ├── README.md
    └── .gitignore

------------------------------------------------------------------------

## ⚙️ Installation

``` bash
git clone https://github.com/YOUR_USERNAME/road-damage-detection.git
cd road-damage-detection
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 📦 Dataset Setup

Place your dataset inside:

    dataset/
     ├── train/
     ├── val/
     └── test/

Verify dataset structure:

``` bash
python main.py --verify
```

Setup working dataset:

``` bash
python main.py --setup
```

------------------------------------------------------------------------

## 🚀 Usage

### Analyze Dataset

``` bash
python main.py --analyze
```

### Train Model

``` bash
python main.py --train
```

### Generate Submission

``` bash
python main.py --submit
```

### Run Complete Pipeline

``` bash
python main.py --all
```

------------------------------------------------------------------------

## 🧩 Features

-   Modular architecture
-   Automatic dataset verification
-   Dataset statistical analysis
-   YOLOv8 training pipeline
-   Test Time Augmentation (TTA)
-   Submission validation
-   ONNX model export support
-   GPU support

------------------------------------------------------------------------

## 🔧 Future Improvements

-   Hyperparameter tuning
-   Larger YOLOv8 variants (YOLOv8l / YOLOv8x)
-   Model pruning & optimization
-   Real-time deployment (Streamlit / Flask)
-   Integration with smart city systems

------------------------------------------------------------------------

## 👨‍💻 Author

**Faishal Abrar**\
B.Tech Student \| AI/ML Enthusiast

------------------------------------------------------------------------

## 📜 License

This project is for educational and research purposes.
