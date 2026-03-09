# 🌿 AgroDetect AI – Plant Disease Classification Engine

> Transfer learning–based CNN system that classifies **38 plant disease classes** from leaf images using **MobileNetV2**, built with TensorFlow/Keras, OpenCV, and Flask.

---

## 📁 Project Structure

```
AgroDetect_AI/
├── app.py                  # Flask web application
├── train.py                # Model training script
├── evaluate.py             # Model evaluation script
├── predict.py              # CLI single-image prediction
├── demo_predict.py         # Quick demo (no dataset needed)
├── config.py               # All hyperparameters & paths
├── requirements.txt        # Python dependencies
├── utils/
│   ├── __init__.py
│   ├── data_loader.py      # Data generators & preprocessing
│   ├── model_builder.py    # Transfer learning model builder
│   ├── callbacks.py        # Training callbacks
│   └── visualise.py        # Plots, Grad-CAM, confusion matrix
├── models/                 # Saved model weights (auto-created)
├── data/
│   ├── train/              # Training images (class sub-folders)
│   ├── valid/              # Validation images
│   ├── test/               # Test images
│   └── sample_images/      # Quick-test images
├── static/
│   └── uploads/            # Web app uploads (auto-created)
└── templates/
    ├── index.html           # Upload page
    └── result.html          # Results page
```

---

## ⚙️ VS Code Terminal – Step-by-Step Setup

### 1. Open the project folder in VS Code
```bash
cd AgroDetect_AI
```

### 2. Create & activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📦 Dataset Setup (PlantVillage)

### Option A – Kaggle (recommended)
```bash
# Install Kaggle CLI (if not installed)
pip install kaggle

# Download dataset (~1.5 GB)
kaggle datasets download -d abdallahalidev/plantvillage-dataset
unzip plantvillage-dataset.zip -d data/
```

> After extraction, organise into:
> ```
> data/train/<ClassName>/image1.jpg ...
> data/valid/<ClassName>/image1.jpg ...
> data/test/<ClassName>/image1.jpg ...
> ```
> Split ratio: 80% train / 10% valid / 10% test

### Option B – Google Drive link from problem statement
Download from the link provided and extract to `data/`.

---

## 🚀 Running the Project

### Quick Demo (no dataset required)
```bash
python demo_predict.py
```

### Train the model
```bash
# Default: MobileNetV2, 20 epochs
python train.py

# Custom backbone / epochs
python train.py --backbone ResNet50 --epochs 30

# Skip fine-tuning phase
python train.py --no-finetune

# Enable TensorBoard logging
python train.py --tensorboard
```

### Evaluate trained model
```bash
python evaluate.py
python evaluate.py --model models/best_model.h5 --data-dir data/test
```

### Predict a single leaf image (CLI)
```bash
python predict.py --image data/sample_images/sample.jpg
python predict.py --image leaf.jpg --top-k 5
python predict.py --image leaf.jpg --gradcam
```

### Launch the Web Application
```bash
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.

---

## 🧠 Model Architecture

```
Input (224×224×3)
    └─ MobileNetV2 backbone (ImageNet weights, frozen initially)
           └─ GlobalAveragePooling2D
                  └─ BatchNormalization
                         └─ Dense(512, relu) + L2
                                └─ Dropout(0.3)
                                       └─ Dense(256, relu) + L2
                                              └─ Dropout(0.15)
                                                     └─ Dense(38, softmax)
```

### Training Strategy
| Phase | Backbone | Head | LR | Epochs |
|-------|----------|------|----|--------|
| 1 – Feature extraction | Frozen | Trainable | 1e-3 | 20 |
| 2 – Fine-tuning | Partially unfrozen (from layer 100) | Trainable | 1e-5 | 10 |

---

## 📊 Expected Results (PlantVillage)

| Metric | Value |
|--------|-------|
| Training Accuracy | ~97% |
| Validation Accuracy | ~95% |
| Test Accuracy | ~94% |
| Top-3 Accuracy | ~99% |

---

## 🌐 Web API

```bash
# Health check
curl http://127.0.0.1:5000/health

# Predict via API
curl -X POST -F "file=@leaf.jpg" http://127.0.0.1:5000/api/predict
```

Response:
```json
{
  "status": "success",
  "image": "abc123.jpg",
  "predictions": [
    {"plant": "Tomato", "disease": "Early blight", "confidence": 94.2, "is_healthy": false},
    ...
  ]
}
```

---

## 🔧 TensorBoard (optional)
```bash
tensorboard --logdir models/tb_logs
# Open http://localhost:6006
```

---

## 🌿 Supported Classes (38 total)

Covers **14 plant species**: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato — with healthy and diseased variants.

---

## 📄 References

- PlantVillage Dataset: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset  
- MobileNetV2 Paper: https://arxiv.org/abs/1801.04381  
- TensorFlow Transfer Learning Guide: https://www.tensorflow.org/tutorials/images/transfer_learning  
- OpenCV: https://opencv.org  
