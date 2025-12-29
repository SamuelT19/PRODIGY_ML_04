# Hand Gesture Recognition System 🤚

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://www.tensorflow.org/)


A deep learning-based hand gesture recognition system that accurately identifies and classifies 10 different hand gestures from image data.

> [!IMPORTANT]
> **Large Files Notice**: Due to storage limits, the **2.3GB dataset** and **300MB+ pre-trained models** are not included directly in this repository. Follow the instructions below to download them or train your own.

## 📋 Project Overview

This project implements a comprehensive gesture recognition pipeline using Convolutional Neural Networks (CNN) and Transfer Learning with MobileNetV2. The system is trained on the **LeapGestRecog dataset**, which contains near-infrared images captured by the Leap Motion sensor.

### Gesture Classes

The system can recognize 10 different hand gestures from the Leap Motion sensor:

- Palm
- Fist
- L
- Fist Moved
- Thumb
- Index
- OK
- Palm Moved
- C
- Down

## 🎯 Features

- **Dual Model Architecture**: Baseline CNN and advanced Transfer Learning models
- **Comprehensive Data Pipeline**: Automated data preprocessing, augmentation, and splitting
- **Monitoring**: TensorBoard integration for training visualization
- **Evaluation**: Detailed confusion matrices, classification reports, and metrics
- **Real-time Prediction**: Support for single image, batch, and live video predictions

## 🛠️ Quick Start

### 1. Prerequisites & Installation

```bash
# Clone the repository
git clone https://github.com/SamuelT19/PRODIGY_ML_04.git
cd PRODIGY_ML_04

# Install dependencies
pip install -r requirements.txt
```

### 2. Obtain the Dataset (Required)

This script downloads and extracts the ~2.3 GB LeapGestRecog dataset from Kaggle.
```bash
python download_dataset.py
```
---

## 🚀 Usage

### 1. Preprocess Data
```bash
python data_preprocessing.py
```
This prepares the data splits and generates visualizations in the `outputs/` folder.

### 2. Train Model
```bash
# Advanced Transfer Learning Model (Recommended)
python train.py --model advanced --epochs 50 --batch-size 32
```

This script will:
- Explore and analyze the dataset
- Create train/validation/test splits (70/15/15)
- Generate visualization of gesture samples
- Create data augmentation pipeline
- Save processed data to `data/` directory

**Outputs:**
- `data/train.csv`, `data/val.csv`, `data/test.csv` - Data splits
- `data/class_mapping.json` - Gesture class mappings
- `outputs/gesture_samples.png` - Sample images from each class
- `outputs/gesture_distribution.png` - Distribution of images
- `outputs/augmentation_examples.png` - Data augmentation examples

### 3. Train Model

**Baseline CNN Model:**
```bash
python train.py --model baseline --epochs 50 --batch-size 32
```

**Advanced Transfer Learning Model (Recommended):**
```bash
python train.py --model advanced --epochs 50 --fine-tune-epochs 20 --batch-size 32
```

**Training Options:**
- `--model`: Choose `baseline` or `advanced`
- `--epochs`: Number of training epochs (default: 50)
- `--fine-tune-epochs`: Fine-tuning epochs for advanced model (default: 20)
- `--batch-size`: Batch size for training (default: 32)

**Outputs:**
- `models/{model}_model_best.keras` - Best model checkpoint
- `models/{model}_model_final.keras` - Final model after training
- `models/{model}_history.json` - Training history
- `outputs/{model}_training_history.png` - Training curves
- `logs/{model}_model/` - TensorBoard logs

**Monitor Training with TensorBoard:**
```bash
tensorboard --logdir logs/
```

### 4. Evaluate Model

```bash
python evaluate.py --model advanced --checkpoint best
```

**Evaluation Options:**
- `--model`: Model type (`baseline` or `advanced`)
- `--checkpoint`: Which checkpoint to evaluate (`best` or `final`)

**Outputs:**
- `outputs/{model}_confusion_matrix.png` - Confusion matrix visualization
- `outputs/{model}_per_class_metrics.png` - Per-class performance metrics
- `outputs/{model}_sample_predictions.png` - Sample predictions
- `outputs/{model}_classification_report.txt` - Detailed classification report
- `outputs/{model}_results.json` - Evaluation results summary

### 5. Make Predictions

**Single Image Prediction:**
```bash
python predict.py --model advanced --image path/to/image.png --top-k 3
```

**Batch Prediction:**
```bash
python predict.py --model advanced --batch path/to/images/ --top-k 3
```

### 6. Live Recognition (Webcam)

```bash
python predict_live.py --model advanced --camera 0
```
This script uses MediaPipe to detect your hand and perform real-time gesture recognition. 

### 7. Video Processing

```bash
python predict_video.py --model advanced --video path/to/video.mp4 --output result.mp4
```
Processes an existing video file, draws bounding boxes around hands, and labels predicted gestures.

**Outputs:**
- `outputs/prediction_{image_name}.png` - Prediction visualization
- `outputs/predictions/batch_predictions.json` - Batch prediction results
- `output_video.mp4` - Processed video (for `predict_video.py`)

## 🏗️ Model Architecture

### Baseline CNN

```
Input (224x224x3)
    ↓
Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Flatten → Dense(256) → BatchNorm → Dropout(0.5)
    ↓
Dense(128) → BatchNorm → Dropout(0.5)
    ↓
Dense(10, softmax)
```

**Parameters:** ~2.5M trainable parameters

### Advanced Model (Transfer Learning)

```
MobileNetV2 (pre-trained on ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(256, relu) → Dropout(0.5)
    ↓
BatchNormalization
    ↓
Dense(128, relu) → Dropout(0.3)
    ↓
Dense(10, softmax)
```

**Training Strategy:**
1. **Phase 1**: Train with frozen MobileNetV2 base (20-30 epochs)
2. **Phase 2**: Fine-tune top 30 layers with reduced learning rate (10-20 epochs)

**Parameters:** ~2.3M trainable, ~2.3M total

## 📁 Project Structure

```
PRODIGY_ML_04/
├── download_dataset.py          # Dataset download script
├── data_preprocessing.py        # Data preprocessing and exploration
├── model_baseline.py           # Baseline CNN architecture
├── model_advanced.py           # Transfer learning architecture
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
├── predict.py                  # Prediction script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── .gitignore                  # Git ignore rules
│
├── leapGestRecog/             # Dataset directory (after download)
│   ├── 00/                    # Subject 00
│   │   ├── 01_palm/          # Palm gesture images
│   │   ├── 02_l/             # L gesture images
│   │   └── ...
│   ├── 01/                    # Subject 01
│   └── ...
│
├── data/                       # Processed data
│   ├── train.csv              # Training split
│   ├── val.csv                # Validation split
│   ├── test.csv               # Test split
│   └── class_mapping.json     # Class label mappings
│
├── models/                     # Saved models
│   ├── baseline_model_best.keras
│   ├── advanced_model_best.keras
│   └── ...
│
├── outputs/                    # Visualizations and results
│   ├── gesture_samples.png
│   ├── confusion_matrix.png
│   └── ...
│
└── logs/                       # TensorBoard logs
    ├── baseline_model/
    └── advanced_model/
```

## 🔧 Data Augmentation

The training pipeline applies the following augmentations:
- **Rotation**: ±15 degrees
- **Width/Height Shift**: ±10%
- **Zoom**: ±10%
- **Horizontal Flip**: Yes
- **Brightness**: 0.8-1.2x
- **Normalization**: Pixel values scaled to [0, 1]

## 🎓 Key Techniques

1. **Transfer Learning**: Leverages MobileNetV2 pre-trained on ImageNet
2. **Data Augmentation**: Increases dataset diversity and prevents overfitting
3. **Batch Normalization**: Stabilizes training and improves convergence
4. **Dropout Regularization**: Prevents overfitting
5. **Learning Rate Scheduling**: Reduces learning rate on plateau
6. **Early Stopping**: Prevents overfitting by monitoring validation loss
7. **Model Checkpointing**: Saves best model based on validation accuracy

## 🚧 Troubleshooting

### Dataset Download Issues

If automatic download fails:
1. Manually download from [Kaggle](https://www.kaggle.com/gti-upm/leapgestrecog)
2. Extract to `./leapGestRecog/`
3. Run `python data_preprocessing.py`

### Memory Issues

If you encounter out-of-memory errors:
- Reduce batch size: `--batch-size 16` or `--batch-size 8`
- Use baseline model instead of advanced
- Close other applications

### Training Not Improving

- Check data preprocessing completed successfully
- Verify data splits are balanced
- Try different learning rates
- Increase number of epochs
- Review TensorBoard logs for insights

## 🔮 Future Improvements

- [ ] Mobile deployment (TensorFlow Lite)
- [ ] Additional gesture classes
- [ ] Multi-hand gesture recognition
- [ ] 3D hand pose estimation
- [ ] Integration with gesture control applications


**Built with ❤️ for intuitive human-computer interaction**
