#!/usr/bin/env python3
# ============================================================
#  AgroDetect AI – Training Script
#  Usage:
#    python train.py                        # default MobileNetV2
#    python train.py --backbone ResNet50
#    python train.py --backbone EfficientNetB0 --epochs 30
# ============================================================

import argparse
import os
import sys
import numpy as np
import tensorflow as tf

from config import (
    TRAIN_DIR, VALID_DIR, MODEL_DIR,
    EPOCHS, FINE_TUNE_EPOCHS, BATCH_SIZE,
    BEST_MODEL_PATH, MODEL_SAVE_PATH,
    MODEL_NAME, CLASS_NAMES, NUM_CLASSES,
    FINE_TUNE_AT,
)
from utils import (
    get_train_generator,
    build_transfer_model, compile_model, unfreeze_for_fine_tuning,
    get_callbacks,
    plot_training_history, plot_confusion_matrix,
)


# ── CLI ──────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="AgroDetect AI – Train")
    p.add_argument("--backbone",   default=MODEL_NAME,
                   choices=["MobileNetV2", "ResNet50",
                             "VGG16", "EfficientNetB0"])
    p.add_argument("--epochs",      type=int, default=EPOCHS)
    p.add_argument("--ft-epochs",   type=int, default=FINE_TUNE_EPOCHS)
    p.add_argument("--batch-size",  type=int, default=BATCH_SIZE)
    p.add_argument("--tensorboard", action="store_true",
                   help="Enable TensorBoard logging")
    p.add_argument("--no-finetune", action="store_true",
                   help="Skip the fine-tuning phase")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────
def main():
    args = parse_args()

    print("=" * 60)
    print(f"  AgroDetect AI  |  Backbone: {args.backbone}")
    print(f"  GPUs available: {len(tf.config.list_physical_devices('GPU'))}")
    print("=" * 60)

    # ── Data ─────────────────────────────────────────────────
    if not os.path.isdir(TRAIN_DIR):
        print(f"\n[ERROR] Training directory not found: {TRAIN_DIR}")
        print("Please download the PlantVillage dataset and place it under data/train/")
        print("See README.md for download instructions.")
        sys.exit(1)

    print("\n[1/4] Loading data …")
    train_gen, val_gen = get_train_generator(batch_size=args.batch_size)
    print(f"  Classes   : {train_gen.num_classes}")
    print(f"  Train imgs: {train_gen.samples}")
    print(f"  Val   imgs: {val_gen.samples}")

    # ── Build & compile ───────────────────────────────────────
    print("\n[2/4] Building model …")
    model = build_transfer_model(backbone_name=args.backbone,
                                  num_classes=train_gen.num_classes)
    model = compile_model(model)
    model.summary(line_length=90)

    # ── Phase-1: train head only ─────────────────────────────
    print("\n[3/4] Phase 1 – training classification head …")
    log_dir = os.path.join(MODEL_DIR, "tb_logs") if args.tensorboard else None
    callbacks = get_callbacks(model_path=BEST_MODEL_PATH, log_dir=log_dir)

    history1 = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Phase-2: fine-tune backbone ───────────────────────────
    if not args.no_finetune:
        print("\n[4/4] Phase 2 – fine-tuning backbone …")
        model = unfreeze_for_fine_tuning(model, fine_tune_at=FINE_TUNE_AT)
        ft_callbacks = get_callbacks(
            model_path=BEST_MODEL_PATH.replace(".h5", "_ft.h5"),
            patience=7,
            log_dir=log_dir,
        )

        history2 = model.fit(
            train_gen,
            epochs=args.ft_epochs,
            validation_data=val_gen,
            callbacks=ft_callbacks,
            verbose=1,
        )
    else:
        history2 = None

    # ── Save final model ──────────────────────────────────────
    model.save(MODEL_SAVE_PATH)
    print(f"\n✅ Model saved → {MODEL_SAVE_PATH}")

    # ── Plots ─────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend for servers

    plot_training_history(
        history1,
        save_path=os.path.join(MODEL_DIR, "training_curves_phase1.png"),
    )
    if history2:
        plot_training_history(
            history2,
            save_path=os.path.join(MODEL_DIR, "training_curves_phase2.png"),
        )

    print("\n🎉 Training complete!")


if __name__ == "__main__":
    main()
