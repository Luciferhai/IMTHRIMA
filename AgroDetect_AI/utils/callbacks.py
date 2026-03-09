# ============================================================
#  AgroDetect AI – Training Callbacks
# ============================================================

import os
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger
)
from config import BEST_MODEL_PATH, MODEL_DIR


def get_callbacks(model_path: str = BEST_MODEL_PATH,
                  patience: int = 5,
                  log_dir: str | None = None) -> list:
    """
    Returns a list of Keras callbacks for training:
      - ModelCheckpoint   → saves the best val_accuracy model
      - EarlyStopping     → stops training when val_loss stagnates
      - ReduceLROnPlateau → halves LR when val_loss plateaus
      - TensorBoard       → (optional) live metrics in browser
      - CSVLogger         → writes per-epoch metrics to CSV
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    checkpoint = ModelCheckpoint(
        filepath=model_path,
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
        mode="max",
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    )

    csv_path = os.path.join(MODEL_DIR, "training_log.csv")
    csv_log = CSVLogger(csv_path, append=False)

    cb_list = [checkpoint, early_stop, reduce_lr, csv_log]

    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        tb = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
        )
        cb_list.append(tb)

    return cb_list
