"""Core constants, path helpers, label parsers, and status checks for FreshVision AI."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# Project directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
DATASET_DIR: Path = BASE_DIR / "dataset"
REPORTS_DIR: Path = BASE_DIR / "reports"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Key artifact paths
DEFAULT_MODEL_PATH: Path = MODELS_DIR / "freshness_model.keras"
CLASS_NAMES_PATH: Path = MODELS_DIR / "class_names.json"
HISTORY_PATH: Path = MODELS_DIR / "training_history.json"
METRICS_PATH: Path = MODELS_DIR / "evaluation_metrics.json"
INSPECTION_LOG_PATH: Path = REPORTS_DIR / "inspection_history.csv"
AUTH_DB_PATH: Path = REPORTS_DIR / "freshvision_accounts.db"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"

# Supported image extensions and model input size
ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
IMAGE_SIZE: tuple[int, int] = (224, 224)

# Initial target food categories from specification
DEFAULT_SUPPORTED_FOODS: list[str] = [
    "Apple",
    "Banana",
    "Orange",
    "Mango",
    "Tomato",
    "Potato",
    "Onion",
    "Cucumber",
]

# Decision thresholds (configurable for evaluation and tuning)
CONFIDENCE_THRESHOLD: float = 0.65       # Minimum top-1 probability for a reliable prediction
FOOD_CONFIDENCE_THRESHOLD: float = 0.60  # Minimum summed probability for the top food category
MARGIN_THRESHOLD: float = 0.12           # Minimum gap between top-1 and top-2 probabilities

# Explicit food-safety disclaimer required across UI and reports
FOOD_SAFETY_DISCLAIMER: str = (
    "IMPORTANT NOTICE: FreshVision AI is an image-based visual freshness screening "
    "prototype for educational and quality-triage demonstration. Model confidence reflects "
    "visual pattern similarity to training images only — it CANNOT detect invisible "
    "spoilage, pathogens, chemical contamination, or establish whether food is safe to eat."
)

_PLURAL_NORMALIZATION: dict[str, str] = {
    "apples": "Apple",
    "apple": "Apple",
    "bananas": "Banana",
    "banana": "Banana",
    "oranges": "Orange",
    "orange": "Orange",
    "mangoes": "Mango",
    "mangos": "Mango",
    "mango": "Mango",
    "tomatoes": "Tomato",
    "tomato": "Tomato",
    "tamto": "Tomato",
    "potatoes": "Potato",
    "potato": "Potato",
    "patato": "Potato",
    "onions": "Onion",
    "onion": "Onion",
    "cucumbers": "Cucumber",
    "cucumber": "Cucumber",
    "capsicums": "Capsicum",
    "capsicum": "Capsicum",
    "bellpeppers": "Bell Pepper",
    "bellpepper": "Bell Pepper",
    "bittergourds": "Bitter Gourd",
    "bittergourd": "Bitter Gourd",
    "bittergroud": "Bitter Gourd",
    "okras": "Okra",
    "okra": "Okra",
    "strawberries": "Strawberry",
    "strawberry": "Strawberry",
}


def ensure_project_directories() -> None:
    """Create required project directories if they do not already exist."""
    for directory in (
        MODELS_DIR,
        DATASET_DIR / "train",
        DATASET_DIR / "validation",
        DATASET_DIR / "test",
        REPORTS_DIR,
        ASSETS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def parse_class_label(raw_label: str) -> tuple[str, str]:
    """Parse a dataset class folder name into (food_name, freshness_status).

    Handles common Kaggle dataset naming conventions such as:
    - 'fresh_apple', 'rotten_banana'
    - 'freshapples', 'rottenoranges'
    - 'Fresh Tomato', 'Stale Potato'

    Returns:
        Tuple of (Food Name in Title Case, 'FRESH' | 'ROTTEN' | 'UNKNOWN').
    """
    cleaned = raw_label.strip().lower()
    freshness = "UNKNOWN"

    # Detect freshness prefix or token
    if re.search(r"(^|[_\-\s])fresh", cleaned) or cleaned.startswith("fresh"):
        freshness = "FRESH"
        cleaned = re.sub(r"^(fresh[_\-\s]*)", "", cleaned)
    elif re.search(r"(^|[_\-\s])(rotten|stale|spoiled|bad)", cleaned) or cleaned.startswith(
        ("rotten", "stale", "spoiled")
    ):
        freshness = "ROTTEN"
        cleaned = re.sub(r"^((rotten|stale|spoiled|bad)[_\-\s]*)", "", cleaned)

    cleaned_key = re.sub(r"[^a-z]", "", cleaned)
    if cleaned_key in _PLURAL_NORMALIZATION:
        food_name = _PLURAL_NORMALIZATION[cleaned_key]
    else:
        readable = re.sub(r"[_\-]+", " ", cleaned).strip()
        food_name = readable.title() if readable else "Unknown"

    return food_name, freshness


def get_supported_foods(class_names: list[str] | None = None) -> list[str]:
    """Return sorted list of food categories from trained classes or defaults."""
    if not class_names:
        return list(DEFAULT_SUPPORTED_FOODS)
    foods = {parse_class_label(label)[0] for label in class_names}
    foods.discard("Unknown")
    return sorted(foods) if foods else list(DEFAULT_SUPPORTED_FOODS)


def get_confidence_indicator(confidence: float) -> dict[str, str]:
    """Map a model confidence score (0.0 - 1.0) to UI status metadata."""
    pct = confidence * 100.0
    if confidence >= 0.85:
        return {
            "level": "High Model Confidence",
            "color": "#2E7D32",
            "badge": "HIGH",
            "note": (
                f"The CNN assigns {pct:.1f}% probability to this class. "
                "Remember: high visual confidence is not a food-safety certification."
            ),
        }
    if confidence >= CONFIDENCE_THRESHOLD:
        return {
            "level": "Moderate Model Confidence",
            "color": "#0F4C5C",
            "badge": "MODERATE",
            "note": (
                f"The CNN assigns {pct:.1f}% probability. Review the Grad-CAM heatmap "
                "to verify the model focused on the produce rather than the background."
            ),
        }
    return {
        "level": "Low Confidence / Uncertain",
        "color": "#C62828",
        "badge": "LOW / UNCERTAIN",
        "note": (
            f"Confidence is only {pct:.1f}% (below the {CONFIDENCE_THRESHOLD*100:.0f}% threshold). "
            "The image may be blurry, poorly lit, or outside supported food categories."
        ),
    }


def check_model_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
) -> dict[str, Any]:
    """Check whether the trained model and class mapping files exist."""
    model_exists = Path(model_path).is_file()
    classes_exist = Path(class_names_path).is_file()
    history_exists = HISTORY_PATH.is_file()
    metrics_exists = METRICS_PATH.is_file()

    class_names: list[str] = []
    if classes_exist:
        try:
            with open(class_names_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    class_names = [str(item) for item in data]
                elif isinstance(data, dict) and "class_names" in data:
                    class_names = [str(item) for item in data["class_names"]]
        except (OSError, json.JSONDecodeError):
            class_names = []

    ready = model_exists and classes_exist and len(class_names) >= 2
    return {
        "ready": ready,
        "model_exists": model_exists,
        "classes_exists": classes_exist,
        "history_exists": history_exists,
        "metrics_exists": metrics_exists,
        "model_path": str(model_path),
        "class_names": class_names,
    }


def check_dataset_status(dataset_dir: Path = DATASET_DIR) -> dict[str, Any]:
    """Inspect dataset/train, dataset/validation, and dataset/test folders."""
    splits: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "validation", "test"):
        split_path = Path(dataset_dir) / split_name
        class_counts: dict[str, int] = {}
        total_images = 0
        if split_path.is_dir():
            for entry in sorted(split_path.iterdir()):
                if entry.is_dir():
                    count = sum(
                        1
                        for file in entry.rglob("*")
                        if file.is_file() and file.suffix.lower() in ALLOWED_EXTENSIONS
                    )
                    class_counts[entry.name] = count
                    total_images += count
        splits[split_name] = {
            "exists": split_path.is_dir(),
            "num_classes": len(class_counts),
            "total_images": total_images,
            "class_counts": class_counts,
        }

    train_ready = (
        splits["train"]["num_classes"] >= 2 and splits["train"]["total_images"] > 0
    )
    return {"ready": train_ready, "splits": splits}


def load_json_if_exists(path: Path) -> dict[str, Any] | list[Any] | None:
    """Load a JSON file safely, returning None if missing or invalid."""
    if not Path(path).is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def generate_inspection_id() -> str:
    """Create a unique human-readable inspection identifier."""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"FV-{timestamp}-{suffix}"
