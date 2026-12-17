"""MobileNetV2 Transfer Learning Training Pipeline for FreshVision AI.

Trains a multi-class CNN classifier on dataset/train and dataset/validation,
evaluates on dataset/test, and saves:
  - models/freshness_model.keras
  - models/class_names.json
  - models/training_history.json
  - models/evaluation_metrics.json

Usage:
    python train_model.py --epochs 15 --fine-tune-epochs 5 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
_LOCAL_KERAS_CACHE = _PROJECT_DIR / ".keras_cache"
if "KERAS_HOME" not in os.environ and _LOCAL_KERAS_CACHE.is_dir():
    os.environ["KERAS_HOME"] = str(_LOCAL_KERAS_CACHE)

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from utils.helpers import (
    CLASS_NAMES_PATH,
    DATASET_DIR,
    DEFAULT_MODEL_PATH,
    HISTORY_PATH,
    IMAGE_SIZE,
    METRICS_PATH,
    MODELS_DIR,
    check_dataset_status,
)


def build_mobilenetv2_model(num_classes: int, learning_rate: float = 1e-3) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Create a MobileNetV2 transfer-learning classifier.

    Building directly from base_model.input -> base_model.output keeps the last
    convolutional layer ('out_relu') at the top level of the model graph so
    Grad-CAM works cleanly without nested submodel disconnection issues.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model.output
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs, name="FreshVision_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def load_datasets(dataset_dir: Path, batch_size: int) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset | None, list[str]]:
    """Load train, validation, and optional test datasets with MobileNetV2 scaling."""
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "validation"
    test_dir = dataset_dir / "test"

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    class_names = list(train_raw.class_names)

    if val_dir.is_dir() and any(val_dir.iterdir()):
        val_raw = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            image_size=IMAGE_SIZE,
            batch_size=batch_size,
            shuffle=False,
            class_names=class_names,
        )
    else:
        raise FileNotFoundError(
            f"Validation directory '{val_dir}' is missing or empty. "
            "Run prepare_dataset.py or create train/validation/test splits first."
        )

    test_raw = None
    if test_dir.is_dir() and any(test_dir.iterdir()):
        test_raw = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            image_size=IMAGE_SIZE,
            batch_size=batch_size,
            shuffle=False,
            class_names=class_names,
        )

    # Data augmentation applied only to training images
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.12),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    def preprocess_train(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = augmentation(images, training=True)
        images = (tf.cast(images, tf.float32) / 127.5) - 1.0
        return images, labels

    def preprocess_eval(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = (tf.cast(images, tf.float32) / 127.5) - 1.0
        return images, labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw.map(preprocess_train, num_parallel_calls=autotune).prefetch(autotune)
    val_ds = val_raw.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = (
        test_raw.map(preprocess_eval, num_parallel_calls=autotune).prefetch(autotune)
        if test_raw is not None
        else None
    )
    return train_ds, val_ds, test_ds, class_names


def merge_histories(h1: dict[str, list[float]], h2: dict[str, list[float]] | None) -> dict[str, list[float]]:
    """Combine Stage 1 (feature extraction) and Stage 2 (fine-tuning) histories."""
    merged: dict[str, list[float]] = {k: [float(v) for v in vals] for k, vals in h1.items()}
    if h2:
        for k, vals in h2.items():
            merged.setdefault(k, []).extend(float(v) for v in vals)
    return merged


def evaluate_and_save_metrics(
    model: tf.keras.Model,
    eval_ds: tf.data.Dataset,
    class_names: list[str],
    split_name: str,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    """Compute confusion matrix, classification report, and accuracy on eval_ds."""
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch_images, batch_labels in eval_ds:
        probs = model.predict(batch_images, verbose=0)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    eval_loss, eval_acc = model.evaluate(eval_ds, verbose=0)
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics_payload = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "split": split_name,
        "num_samples": len(y_true),
        "accuracy": float(eval_acc),
        "loss": float(eval_loss),
        "class_names": class_names,
        "confusion_matrix": cm,
        "classification_report": report,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    return metrics_payload


def train(
    dataset_dir: Path = DATASET_DIR,
    epochs: int = 12,
    fine_tune_epochs: int = 5,
    batch_size: int = 32,
) -> None:
    """Run full transfer learning training and evaluation workflow."""
    status = check_dataset_status(dataset_dir)
    if not status["ready"]:
        raise RuntimeError(
            "Dataset is empty or incomplete. Place labelled images in "
            f"'{dataset_dir / 'train'}' and '{dataset_dir / 'validation'}' "
            "(or run prepare_dataset.py) before training."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, test_ds, class_names = load_datasets(dataset_dir, batch_size)
    print(f"Detected {len(class_names)} classes: {class_names}")

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    model, base_model = build_mobilenetv2_model(num_classes=len(class_names), learning_rate=1e-3)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(DEFAULT_MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\n--- Stage 1: Feature Extraction (Frozen MobileNetV2 Backbone) ---")
    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    history_stage2_dict = None
    if fine_tune_epochs > 0:
        print("\n--- Stage 2: Fine-Tuning Top MobileNetV2 Layers ---")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
        )
        history_stage2_dict = history_stage2.history

    # Preserve the best checkpoint weights saved by ModelCheckpoint
    if DEFAULT_MODEL_PATH.is_file():
        model = tf.keras.models.load_model(DEFAULT_MODEL_PATH)
    else:
        model.save(DEFAULT_MODEL_PATH)
    merged_history = merge_histories(history_stage1.history, history_stage2_dict)
    history_payload = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "architecture": "MobileNetV2",
        "image_size": list(IMAGE_SIZE),
        "class_names": class_names,
        "history": merged_history,
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    eval_ds = test_ds if test_ds is not None else val_ds
    split_name = "test" if test_ds is not None else "validation"
    metrics = evaluate_and_save_metrics(model, eval_ds, class_names, split_name)

    print(f"\nModel saved to: {DEFAULT_MODEL_PATH}")
    print(f"Evaluation ({split_name}) Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Metrics saved to: {METRICS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FreshVision AI MobileNetV2 model.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
