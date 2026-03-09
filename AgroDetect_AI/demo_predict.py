#!/usr/bin/env python3
# ============================================================
#  AgroDetect AI – Demo Prediction (no pre-trained weights needed)
#  Builds the MobileNetV2 model with ImageNet weights and runs
#  a single inference pass to verify the pipeline works.
#
#  Usage:  python demo_predict.py --image data/sample_images/sample.jpg
#          python demo_predict.py   (uses a synthetic noise image)
# ============================================================

import argparse
import os
import sys
import numpy as np
import tensorflow as tf

from config import CLASS_NAMES, IMG_SIZE


def build_demo_model(num_classes: int) -> tf.keras.Model:
    """Build MobileNetV2 with ImageNet weights + custom head."""
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras import layers, models

    base = MobileNetV2(weights="imagenet",
                       include_top=False,
                       input_shape=(224, 224, 3))
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(base.input, out, name="AgroDetect_Demo")


def demo_run(image_path: str | None):
    print("=" * 55)
    print("  AgroDetect AI – Demo Run (ImageNet weights)")
    print("=" * 55)

    model = build_demo_model(len(CLASS_NAMES))
    print(f"  Model built  → {model.name}")
    print(f"  Parameters   → {model.count_params():,}")
    print(f"  Output classes: {len(CLASS_NAMES)}")

    # Build or load image
    if image_path and os.path.isfile(image_path):
        import cv2
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE).astype("float32") / 255.0
        print(f"\n  Image loaded → {image_path}")
    else:
        print("\n  [INFO] No image found – using synthetic noise image.")
        img = np.random.rand(IMG_SIZE[0], IMG_SIZE[1], 3).astype("float32")

    img_batch = np.expand_dims(img, 0)

    preds     = model.predict(img_batch, verbose=0)[0]
    top5_idx  = np.argsort(preds)[::-1][:5]

    print("\n  TOP-5 PREDICTIONS (demo weights – not trained):")
    for rank, idx in enumerate(top5_idx, 1):
        name  = CLASS_NAMES[idx]
        plant, *dis = name.split("___")
        dis   = dis[0].replace("_", " ") if dis else "Unknown"
        print(f"  {rank}. [{preds[idx]*100:5.2f}%]  {plant} — {dis}")

    print("\n  ✅ Pipeline verified. Run  python train.py  to train on real data.")
    print("=" * 55)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=None, help="Optional leaf image path")
    args = p.parse_args()
    demo_run(args.image)
