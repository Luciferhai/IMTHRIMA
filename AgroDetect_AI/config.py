# ============================================================
#  AgroDetect AI – Configuration
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
STATIC_DIR      = os.path.join(BASE_DIR, "static")
UPLOAD_DIR      = os.path.join(STATIC_DIR, "uploads")

TRAIN_DIR       = os.path.join(DATA_DIR, "train")
VALID_DIR       = os.path.join(DATA_DIR, "valid")
TEST_DIR        = os.path.join(DATA_DIR, "test")

MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "agrodetect_mobilenet.h5")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.h5")

# ── Image settings ───────────────────────────────────────────
IMG_HEIGHT  = 224
IMG_WIDTH   = 224
IMG_SIZE    = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS    = 3

# ── Training hyper-parameters ────────────────────────────────
BATCH_SIZE      = 32
EPOCHS          = 20
FINE_TUNE_EPOCHS= 10
LEARNING_RATE   = 1e-3
FINE_TUNE_LR    = 1e-5
DROPOUT_RATE    = 0.3
VALIDATION_SPLIT= 0.2

# ── Model ────────────────────────────────────────────────────
MODEL_NAME      = "MobileNetV2"   # Options: MobileNetV2 | ResNet50 | VGG16 | EfficientNetB0
FINE_TUNE_AT    = 100             # layer index to start fine-tuning from

# ── PlantVillage disease classes ────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

NUM_CLASSES = len(CLASS_NAMES)

# ── Flask ────────────────────────────────────────────────────
FLASK_SECRET_KEY = "agrodetect_secret_2024"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}

# ensure dirs exist
for _dir in [MODEL_DIR, UPLOAD_DIR]:
    os.makedirs(_dir, exist_ok=True)
