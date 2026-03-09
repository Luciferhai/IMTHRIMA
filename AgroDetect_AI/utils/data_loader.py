# ============================================================
#  AgroDetect AI – Data Loading & Augmentation Utilities
# ============================================================

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import (IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT,
                    TRAIN_DIR, VALID_DIR, TEST_DIR)


# ── Augmentation generators ─────────────────────────────────

def get_train_generator(train_dir: str = TRAIN_DIR,
                        batch_size: int = BATCH_SIZE,
                        img_size: tuple = IMG_SIZE):
    """
    Returns a heavily augmented training generator suitable for
    leaf-disease classification (colour shifts, flips, zoom, shear).
    """
    aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        channel_shift_range=20.0,
        fill_mode="nearest",
        validation_split=VALIDATION_SPLIT,
    )

    train_gen = aug.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_gen = aug.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    return train_gen, val_gen


def get_test_generator(test_dir: str = TEST_DIR,
                       batch_size: int = BATCH_SIZE,
                       img_size: tuple = IMG_SIZE):
    """Returns a rescale-only test generator (no augmentation)."""
    gen = ImageDataGenerator(rescale=1.0 / 255)
    return gen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )


def get_valid_generator(valid_dir: str = VALID_DIR,
                        batch_size: int = BATCH_SIZE,
                        img_size: tuple = IMG_SIZE):
    """Returns a dedicated validation generator from a separate folder."""
    gen = ImageDataGenerator(rescale=1.0 / 255)
    return gen.flow_from_directory(
        valid_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )


# ── tf.data pipeline (faster, preferred for large datasets) ─

def build_tf_dataset(directory: str,
                     img_size: tuple = IMG_SIZE,
                     batch_size: int = BATCH_SIZE,
                     augment: bool = False,
                     seed: int = 42):
    """
    Builds a tf.data.Dataset from an image directory.
    Applies AUTOTUNE prefetch for maximum GPU utilisation.
    """
    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=augment,
        seed=seed,
    )

    normalise = tf.keras.layers.Rescaling(1.0 / 255)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.3),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ]) if augment else None

    AUTOTUNE = tf.data.AUTOTUNE

    ds = ds.map(lambda x, y: (normalise(x), y), num_parallel_calls=AUTOTUNE)
    if augment and augmentation:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)


# ── Single-image preprocessing ───────────────────────────────

def preprocess_image(image_path: str, img_size: tuple = IMG_SIZE) -> np.ndarray:
    """
    Load and preprocess a single image for inference.
    Returns a normalised NumPy array of shape (1, H, W, 3).
    """
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


def preprocess_pil_image(pil_image, img_size: tuple = IMG_SIZE) -> np.ndarray:
    """Preprocess a PIL Image object for inference."""
    import numpy as np
    from PIL import Image
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    pil_image = pil_image.resize(img_size)
    arr = np.array(pil_image, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)
