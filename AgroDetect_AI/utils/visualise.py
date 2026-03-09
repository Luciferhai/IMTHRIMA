# ============================================================
#  AgroDetect AI – Visualisation Utilities
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from config import MODEL_DIR, CLASS_NAMES


# ── Training curves ──────────────────────────────────────────

def plot_training_history(history, save_path: str | None = None):
    """Plot accuracy and loss curves from a Keras History object."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Acc",  linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    linewidth=2)
    axes[0].set_title("Model Accuracy", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss",   linewidth=2)
    axes[1].set_title("Model Loss", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved to {save_path}")
    plt.show()


# ── Confusion matrix ─────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred,
                          class_names: list = CLASS_NAMES,
                          save_path: str | None = None,
                          top_n: int = 20):
    """
    Plot confusion matrix for top_n classes (sorted by support).
    Full report is printed to stdout.
    """
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred,
                                target_names=class_names,
                                zero_division=0))

    # For readability, keep only top_n most-frequent classes
    unique, counts = np.unique(y_true, return_counts=True)
    top_idx = unique[np.argsort(-counts)[:top_n]]
    mask = np.isin(y_true, top_idx)
    yt, yp = np.array(y_true)[mask], np.array(y_pred)[mask]
    names_top = [class_names[i] for i in sorted(top_idx)]

    cm = confusion_matrix(yt, yp, labels=sorted(top_idx))
    cm_norm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(max(12, top_n // 2),
                                    max(10, top_n // 2)))
    sns.heatmap(cm_norm, annot=False, fmt=".2f", cmap="YlOrRd",
                xticklabels=names_top, yticklabels=names_top, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual",    fontsize=12)
    ax.set_title("Normalised Confusion Matrix", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0,             fontsize=7)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Saved to {save_path}")
    plt.show()


# ── Grad-CAM ─────────────────────────────────────────────────

def make_gradcam_heatmap(img_array: np.ndarray,
                         model: tf.keras.Model,
                         last_conv_layer_name: str,
                         pred_index: int | None = None) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for `img_array` (shape 1×H×W×C).
    Returns a 2-D heatmap (H×W), values in [0, 1].
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output,
                 model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads       = tape.gradient(class_channel, conv_outputs)
    pooled      = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap     = conv_outputs @ pooled[..., tf.newaxis]
    heatmap     = tf.squeeze(heatmap)
    heatmap     = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-9)
    return heatmap.numpy()


def overlay_gradcam(original_img: np.ndarray,
                    heatmap: np.ndarray,
                    alpha: float = 0.4,
                    save_path: str | None = None):
    """
    Overlay a Grad-CAM heatmap on the original image and display/save it.
    `original_img` should be uint8 (H×W×3).
    """
    import cv2
    heatmap_resized = cv2.resize(heatmap,
                                  (original_img.shape[1], original_img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    jet_colors = cm.get_cmap("jet")(heatmap_uint8)[:, :, :3]
    jet_colors = np.uint8(255 * jet_colors)

    superimposed = cv2.addWeighted(
        original_img, 1 - alpha,
        jet_colors,   alpha, 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_img);      axes[0].set_title("Original")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM Heatmap")
    axes[2].imshow(superimposed);       axes[2].set_title("Superimposed")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── Sample predictions grid ──────────────────────────────────

def plot_sample_predictions(images: np.ndarray,
                             true_labels: list,
                             pred_labels: list,
                             class_names: list = CLASS_NAMES,
                             n: int = 12):
    """Display a grid of images with true vs predicted labels."""
    n = min(n, len(images))
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for i in range(n):
        axes[i].imshow(images[i])
        true_name = class_names[true_labels[i]].split("___")[-1].replace("_", " ")
        pred_name = class_names[pred_labels[i]].split("___")[-1].replace("_", " ")
        colour = "green" if true_labels[i] == pred_labels[i] else "red"
        axes[i].set_title(f"T: {true_name}\nP: {pred_name}",
                          color=colour, fontsize=8)
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions  (green=correct, red=wrong)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
