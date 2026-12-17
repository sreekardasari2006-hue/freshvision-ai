"""Standalone model evaluation script for FreshVision AI.

Loads models/freshness_model.keras, evaluates it on dataset/test (or dataset/validation),
prints the classification report, and saves models/evaluation_metrics.json.

Usage:
    python evaluate_model.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

_PROJECT_DIR = Path(__file__).resolve().parent
_LOCAL_KERAS_CACHE = _PROJECT_DIR / ".keras_cache"
if "KERAS_HOME" not in os.environ and _LOCAL_KERAS_CACHE.is_dir():
    os.environ["KERAS_HOME"] = str(_LOCAL_KERAS_CACHE)

import tensorflow as tf

from train_model import evaluate_and_save_metrics, load_datasets
from utils.helpers import (
    CLASS_NAMES_PATH,
    DATASET_DIR,
    DEFAULT_MODEL_PATH,
    METRICS_PATH,
    check_model_artifacts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained FreshVision AI model.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    artifacts = check_model_artifacts(args.model_path, CLASS_NAMES_PATH)
    if not artifacts["ready"]:
        raise FileNotFoundError(
            "Trained model or class_names.json is missing. Run 'python train_model.py' first."
        )

    _, val_ds, test_ds, class_names = load_datasets(args.dataset_dir, args.batch_size)
    eval_ds = test_ds if test_ds is not None else val_ds
    split_name = "test" if test_ds is not None else "validation"

    model = tf.keras.models.load_model(args.model_path)
    metrics = evaluate_and_save_metrics(model, eval_ds, class_names, split_name, METRICS_PATH)

    print(f"Evaluated on '{split_name}' ({metrics['num_samples']} images):")
    print(f"  Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"  Loss:     {metrics['loss']:.4f}")
    print(f"  Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
