"""Model loading, real CNN inference, and uncertainty handling for FreshVision AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import numpy as np

from modules.preprocessing import PreprocessedImageResult
from utils.helpers import (
    BASE_DIR,
    CLASS_NAMES_PATH,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_PATH,
    FOOD_CONFIDENCE_THRESHOLD,
    MARGIN_THRESHOLD,
    check_model_artifacts,
    get_confidence_indicator,
    parse_class_label,
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained Keras model or class mapping is missing."""


class UnsupportedFoodError(ValueError):
    """Raised when an image cannot be matched to a supported produce category."""


@dataclass
class PredictionResult:
    """Structured output returned by the FreshVision AI inference pipeline."""

    raw_class: str
    class_index: int
    food_category: str
    freshness: str  # "FRESH", "ROTTEN", or "UNCERTAIN"
    confidence: float
    confidence_pct: float
    food_confidence: float
    fresh_prob: float
    rotten_prob: float
    margin: float
    is_supported_food: bool
    is_uncertain: bool
    inspection_status: str
    confidence_indicator: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    class_probabilities: dict[str, float] = field(default_factory=dict)
    food_probabilities: dict[str, float] = field(default_factory=dict)


def load_trained_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> tuple[Any, list[str]]:
    """Load the trained Keras model and class labels from disk.

    Raises:
        ModelNotFoundError: If model file or class_names.json is missing.
        ImportError: If TensorFlow is not installed in the current environment.
    """
    status = check_model_artifacts(model_path, class_names_path)
    if not status["ready"]:
        raise ModelNotFoundError(
            f"Trained model not found at '{model_path}' or class mapping missing at "
            f"'{class_names_path}'. Please download/prepare a dataset and run "
            "'python train_model.py' first."
        )

    local_keras_cache = BASE_DIR / ".keras_cache"
    if "KERAS_HOME" not in os.environ and local_keras_cache.is_dir():
        os.environ["KERAS_HOME"] = str(local_keras_cache)

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    return model, status["class_names"]


def analyze_probabilities(
    probabilities: np.ndarray,
    class_names: list[str],
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    food_confidence_threshold: float = FOOD_CONFIDENCE_THRESHOLD,
    margin_threshold: float = MARGIN_THRESHOLD,
    quality_warnings: list[str] | None = None,
) -> PredictionResult:
    """Convert raw softmax class probabilities into a validated PredictionResult.

    Applies confidence, margin, and food-category checks so uncertain or
    out-of-distribution images trigger warnings instead of forced predictions.
    """
    probs = np.asarray(probabilities, dtype=np.float64).flatten()
    if probs.size != len(class_names) or probs.size < 2:
        raise ValueError(
            f"Probability vector length ({probs.size}) does not match "
            f"class_names length ({len(class_names)})."
        )

    # Ensure numerical normalization
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    sorted_indices = np.argsort(probs)[::-1]
    top_idx = int(sorted_indices[0])
    second_idx = int(sorted_indices[1])

    top_prob = float(probs[top_idx])
    second_prob = float(probs[second_idx])
    margin = top_prob - second_prob
    raw_class = class_names[top_idx]

    food_name, parsed_freshness = parse_class_label(raw_class)

    # Aggregate probabilities per food category and per freshness state
    food_probs: dict[str, float] = {}
    fresh_prob = 0.0
    rotten_prob = 0.0
    class_prob_map: dict[str, float] = {}

    for idx in sorted_indices:
        cls_name = class_names[int(idx)]
        p = float(probs[int(idx)])
        class_prob_map[cls_name] = p
        f_name, f_state = parse_class_label(cls_name)
        food_probs[f_name] = food_probs.get(f_name, 0.0) + p
        if f_state == "FRESH":
            fresh_prob += p
        elif f_state == "ROTTEN":
            rotten_prob += p

    food_probs = dict(sorted(food_probs.items(), key=lambda item: item[1], reverse=True))
    food_confidence = food_probs.get(food_name, top_prob)
    is_supported_food = food_name != "Unknown" and food_confidence >= food_confidence_threshold

    warnings: list[str] = list(quality_warnings or [])
    is_uncertain = False

    if not is_supported_food:
        is_uncertain = True
        warnings.append(
            "Unsupported or unrecognized image: The uploaded photo does not confidently match "
            "any trained fruit or vegetable category. Please upload a clear image of a supported item."
        )

    if top_prob < confidence_threshold:
        is_uncertain = True
        warnings.append(
            f"Low prediction confidence ({top_prob * 100:.1f}% < {confidence_threshold * 100:.0f}%). "
            "Try uploading a clearer, well-lit, close-up image of a single fruit or vegetable."
        )

    if margin < margin_threshold:
        is_uncertain = True
        second_food, second_state = parse_class_label(class_names[second_idx])
        warnings.append(
            f"Ambiguous classification: Top prediction ({food_name} - {parsed_freshness}: {top_prob*100:.1f}%) "
            f"is close to runner-up ({second_food} - {second_state}: {second_prob*100:.1f}%)."
        )

    if is_uncertain:
        final_freshness = "UNCERTAIN"
        inspection_status = "WARNING - UNCERTAIN / REVIEW REQUIRED"
    else:
        final_freshness = parsed_freshness
        inspection_status = (
            "PASSED - FRESH" if final_freshness == "FRESH" else "FLAGGED - ROTTEN"
        )

    indicator = get_confidence_indicator(top_prob)

    return PredictionResult(
        raw_class=raw_class,
        class_index=top_idx,
        food_category=food_name if is_supported_food else f"Uncertain ({food_name}?)",
        freshness=final_freshness,
        confidence=top_prob,
        confidence_pct=top_prob * 100.0,
        food_confidence=food_confidence,
        fresh_prob=fresh_prob,
        rotten_prob=rotten_prob,
        margin=margin,
        is_supported_food=is_supported_food,
        is_uncertain=is_uncertain,
        inspection_status=inspection_status,
        confidence_indicator=indicator,
        warnings=warnings,
        class_probabilities=class_prob_map,
        food_probabilities=food_probs,
    )


def predict_image(
    model: Any,
    class_names: list[str],
    preprocessed: PreprocessedImageResult,
) -> PredictionResult:
    """Run real CNN inference on a preprocessed image and return PredictionResult."""
    predictions = model.predict(preprocessed.model_input, verbose=0)
    probs = predictions[0]
    return analyze_probabilities(
        probabilities=probs,
        class_names=class_names,
        quality_warnings=preprocessed.quality_warnings,
    )
