#!/usr/bin/env python3
# ============================================================
#  AgroDetect AI – Single Image Prediction (CLI)
#  Usage:
#    python predict.py --image path/to/leaf.jpg
#    python predict.py --image leaf.jpg --top-k 5
#    python predict.py --image leaf.jpg --gradcam
# ============================================================

import argparse
import os
import sys
import numpy as np
import cv2
import tensorflow as tf

from config import BEST_MODEL_PATH, CLASS_NAMES, IMG_SIZE
from utils  import preprocess_image, make_gradcam_heatmap, overlay_gradcam


DISEASE_INFO = {
    "healthy": {
        "description": "The plant appears healthy. No disease detected.",
        "treatment":   "Continue regular care and monitoring.",
        "severity":    "None",
    },
    "Early_blight": {
        "description": "Caused by Alternaria solani; affects tomatoes, potatoes.",
        "treatment":   "Apply copper-based fungicide; remove affected leaves.",
        "severity":    "Moderate",
    },
    "Late_blight": {
        "description": "Caused by Phytophthora infestans; rapidly destructive.",
        "treatment":   "Apply systemic fungicide; improve air circulation.",
        "severity":    "High",
    },
    "Bacterial_spot": {
        "description": "Bacterial infection causing dark spots on leaves/fruit.",
        "treatment":   "Copper bactericide spray; avoid overhead irrigation.",
        "severity":    "Moderate",
    },
    "Powdery_mildew": {
        "description": "Fungal disease causing white powdery coating on leaves.",
        "treatment":   "Sulphur-based fungicide; prune for better airflow.",
        "severity":    "Low–Moderate",
    },
}


def get_disease_info(class_name: str) -> dict:
    for key, info in DISEASE_INFO.items():
        if key.lower() in class_name.lower():
            return info
    return {
        "description": "Specific information not available.",
        "treatment":   "Consult a local agricultural extension service.",
        "severity":    "Unknown",
    }


def parse_args():
    p = argparse.ArgumentParser(description="AgroDetect AI – Predict")
    p.add_argument("--image",   required=True, help="Path to leaf image")
    p.add_argument("--model",   default=BEST_MODEL_PATH)
    p.add_argument("--top-k",   type=int, default=3)
    p.add_argument("--gradcam", action="store_true",
                   help="Show Grad-CAM visualisation")
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.image):
        print(f"[ERROR] Image not found: {args.image}")
        sys.exit(1)

    if not os.path.isfile(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    # ── Load & preprocess ─────────────────────────────────────
    model     = tf.keras.models.load_model(args.model)
    img_array = preprocess_image(args.image)

    # ── Predict ───────────────────────────────────────────────
    preds     = model.predict(img_array, verbose=0)[0]
    top_k_idx = np.argsort(preds)[::-1][:args.top_k]

    print("\n" + "=" * 55)
    print(f"  Image  : {os.path.basename(args.image)}")
    print("=" * 55)
    print(f"\n  TOP-{args.top_k} PREDICTIONS\n")

    for rank, idx in enumerate(top_k_idx, 1):
        name  = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
        conf  = preds[idx] * 100
        plant, *disease_parts = name.split("___")
        disease = disease_parts[0].replace("_", " ") if disease_parts else "Unknown"
        print(f"  {rank}. [{conf:5.1f}%]  {plant} — {disease}")

    best_name = CLASS_NAMES[top_k_idx[0]] if top_k_idx[0] < len(CLASS_NAMES) else ""
    info      = get_disease_info(best_name)

    print("\n" + "-" * 55)
    print(f"  Severity   : {info['severity']}")
    print(f"  Description: {info['description']}")
    print(f"  Treatment  : {info['treatment']}")
    print("=" * 55)

    # ── Grad-CAM ──────────────────────────────────────────────
    if args.gradcam:
        # find last conv layer name dynamically
        last_conv = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv = layer.name
                break
            if hasattr(layer, "layers"):   # nested model
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        last_conv = sub.name
                        break
                if last_conv:
                    break

        if last_conv:
            print(f"\nGenerating Grad-CAM (layer: {last_conv}) …")
            heatmap   = make_gradcam_heatmap(img_array, model, last_conv,
                                              pred_index=int(top_k_idx[0]))
            orig_img  = cv2.imread(args.image)
            orig_img  = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            orig_img  = cv2.resize(orig_img, IMG_SIZE)
            overlay_gradcam(orig_img, heatmap)
        else:
            print("[WARN] Could not locate a Conv2D layer for Grad-CAM.")


if __name__ == "__main__":
    main()
