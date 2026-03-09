# ============================================================
#  AgroDetect AI – Model Builder (Transfer Learning)
# ============================================================

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
from tensorflow.keras.applications import (
    MobileNetV2, ResNet50, VGG16, EfficientNetB0
)
from config import (
    IMG_HEIGHT, IMG_WIDTH, CHANNELS, NUM_CLASSES,
    LEARNING_RATE, FINE_TUNE_LR, FINE_TUNE_AT, DROPOUT_RATE,
    MODEL_NAME
)


# ── Base model factory ───────────────────────────────────────

BACKBONE_MAP = {
    "MobileNetV2":    MobileNetV2,
    "ResNet50":       ResNet50,
    "VGG16":          VGG16,
    "EfficientNetB0": EfficientNetB0,
}

INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, CHANNELS)


def _get_backbone(name: str = MODEL_NAME):
    """Return a frozen pre-trained backbone without the top classifier."""
    cls = BACKBONE_MAP.get(name)
    if cls is None:
        raise ValueError(f"Unknown backbone '{name}'. "
                         f"Choose from {list(BACKBONE_MAP)}")
    base = cls(weights="imagenet", include_top=False, input_shape=INPUT_SHAPE)
    base.trainable = False          # freeze all layers initially
    return base


# ── Main model builder ───────────────────────────────────────

def build_transfer_model(backbone_name: str = MODEL_NAME,
                         num_classes: int = NUM_CLASSES,
                         dropout: float = DROPOUT_RATE) -> tf.keras.Model:
    """
    Build a transfer-learning classifier on top of a frozen backbone.

    Architecture:
        Input → Backbone (frozen) → GlobalAvgPool → BN →
        Dense(512, relu) → Dropout → Dense(256, relu) → Dropout →
        Dense(num_classes, softmax)
    """
    base = _get_backbone(backbone_name)

    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="input_layer")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="dense_512")(x)
    x = layers.Dropout(dropout, name="drop_1")(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="dense_256")(x)
    x = layers.Dropout(dropout / 2, name="drop_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax",
                           name="output_layer")(x)

    model = models.Model(inputs, outputs,
                         name=f"AgroDetect_{backbone_name}")
    return model


def compile_model(model: tf.keras.Model,
                  learning_rate: float = LEARNING_RATE) -> tf.keras.Model:
    """Compile the model with Adam + categorical cross-entropy."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.TopKCategoricalAccuracy(k=3,
                                                          name="top3_acc")]
    )
    return model


# ── Fine-tuning helper ───────────────────────────────────────

def unfreeze_for_fine_tuning(model: tf.keras.Model,
                             fine_tune_at: int = FINE_TUNE_AT,
                             fine_tune_lr: float = FINE_TUNE_LR
                             ) -> tf.keras.Model:
    """
    Unfreeze layers in the backbone from `fine_tune_at` onwards
    and recompile with a lower learning rate.
    """
    backbone = None
    for layer in model.layers:
        if hasattr(layer, "layers"):   # find the nested backbone
            backbone = layer
            break

    if backbone is None:
        print("[WARNING] Could not locate backbone sub-model.")
        return model

    backbone.trainable = True
    for layer in backbone.layers[:fine_tune_at]:
        layer.trainable = False

    trainable = sum(1 for l in backbone.layers if l.trainable)
    print(f"[Fine-tune] Unfroze {trainable} backbone layers "
          f"(starting from layer {fine_tune_at})")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=fine_tune_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.TopKCategoricalAccuracy(k=3,
                                                          name="top3_acc")]
    )
    return model


# ── Lightweight CNN (no internet / no pretrained weights) ────

def build_custom_cnn(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    A compact CNN trained from scratch — useful for quick tests
    or environments without internet access for weight downloads.
    """
    model = models.Sequential([
        layers.Input(shape=INPUT_SHAPE),

        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="AgroDetect_CustomCNN")

    model.compile(
        optimizer=optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
