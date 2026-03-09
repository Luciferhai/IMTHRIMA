#!/usr/bin/env python3
# ============================================================
#  AgroDetect AI – Evaluation Script
#  Usage:
#    python evaluate.py
#    python evaluate.py --model models/agrodetect_mobilenet.h5
#    python evaluate.py --data-dir data/test
# ============================================================

import argparse
import os
import sys
import numpy as np
import tensorflow as tf

from config import BEST_MODEL_PATH, TEST_DIR, CLASS_NAMES, BATCH_SIZE
from utils  import get_test_generator, plot_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser(description="AgroDetect AI – Evaluate")
    p.add_argument("--model",    default=BEST_MODEL_PATH)
    p.add_argument("--data-dir", default=TEST_DIR)
    p.add_argument("--batch",    type=int, default=BATCH_SIZE)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Load model ────────────────────────────────────────────
    if not os.path.isfile(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        print("Train the model first:  python train.py")
        sys.exit(1)

    print(f"Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    # ── Load test data ────────────────────────────────────────
    if not os.path.isdir(args.data_dir):
        print(f"[ERROR] Test directory not found: {args.data_dir}")
        sys.exit(1)

    test_gen = get_test_generator(test_dir=args.data_dir,
                                   batch_size=args.batch)

    # ── Evaluate ──────────────────────────────────────────────
    print("\nRunning evaluation …")
    loss, acc, *rest = model.evaluate(test_gen, verbose=1)
    print(f"\n  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    if rest:
        print(f"  Top-3 Accuracy: {rest[0] * 100:.2f}%")

    # ── Predictions ───────────────────────────────────────────
    print("\nGenerating predictions for confusion matrix …")
    test_gen.reset()
    preds = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes

    names  = list(test_gen.class_indices.keys())
    save_p = os.path.join(os.path.dirname(args.model), "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred,
                          class_names=names,
                          save_path=save_p)

    print(f"\n✅ Evaluation complete. Confusion matrix saved → {save_p}")


if __name__ == "__main__":
    main()
