"""Image validation, quality inspection, and CNN preprocessing for FreshVision AI."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2  # type: ignore

    HAS_OPENCV = True
except ImportError:
    cv2 = None
    HAS_OPENCV = False

from utils.helpers import ALLOWED_EXTENSIONS, IMAGE_SIZE


class InvalidImageError(ValueError):
    """Raised when an uploaded or supplied file is not a valid supported image."""


@dataclass
class PreprocessedImageResult:
    """Container holding the validated image, model tensor, and metadata."""

    original_pil: Image.Image
    original_rgb: np.ndarray
    resized_rgb: np.ndarray
    model_input: np.ndarray
    width: int
    height: int
    image_format: str
    sharpness_score: float
    mean_brightness: float
    quality_warnings: list[str]


def validate_image_extension(filename: str | None) -> None:
    """Ensure the filename has an allowed image extension (.jpg, .jpeg, .png)."""
    if not filename:
        return
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file extension '{ext or 'none'}'. "
            f"Please upload a valid JPG, JPEG, or PNG image."
        )


def compute_sharpness_score(rgb_array: np.ndarray) -> float:
    """Estimate image sharpness using Laplacian variance (OpenCV if available, else NumPy)."""
    if HAS_OPENCV and cv2 is not None:
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Pure NumPy 2D discrete Laplacian fallback
    gray = np.dot(rgb_array[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(laplacian))


def load_and_validate_image(
    source: str | Path | bytes | BinaryIO | Image.Image,
    filename: str | None = None,
) -> tuple[Image.Image, str]:
    """Load an image from path, bytes, file-like object, or PIL Image and validate it.

    Returns:
        Tuple of (normalized RGB PIL Image, detected format string).
    """
    if isinstance(source, Image.Image):
        img = source.copy()
        detected_format = img.format or "PNG"
    else:
        if filename is None and isinstance(source, (str, Path)):
            filename = str(source)
        validate_image_extension(filename)

        try:
            if isinstance(source, (str, Path)):
                path = Path(source)
                if not path.is_file():
                    raise InvalidImageError(f"Image file not found: {path}")
                raw_bytes = path.read_bytes()
            elif isinstance(source, (bytes, bytearray)):
                raw_bytes = bytes(source)
            else:
                if hasattr(source, "seek"):
                    source.seek(0)
                raw_bytes = source.read()
        except OSError as exc:
            raise InvalidImageError(f"Could not read uploaded image: {exc}") from exc

        if not raw_bytes:
            raise InvalidImageError("The uploaded file is empty (0 bytes).")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                opened.verify()
            with Image.open(io.BytesIO(raw_bytes)) as opened_clean:
                detected_format = (opened_clean.format or "").upper()
                if detected_format not in {"JPEG", "JPG", "PNG"}:
                    raise InvalidImageError(
                        f"Invalid image format '{detected_format or 'UNKNOWN'}'. "
                        "Only JPG, JPEG, and PNG images are supported."
                    )
                # Fix EXIF orientation from phone cameras and convert to standard RGB
                img = ImageOps.exif_transpose(opened_clean).convert("RGB")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError(
                "Corrupted or unreadable image file. Please upload a valid JPG or PNG photo."
            ) from exc

    if img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    if width < 32 or height < 32:
        raise InvalidImageError(
            f"Image resolution ({width}x{height}) is too small for inspection. "
            "Please upload an image at least 32x32 pixels."
        )

    return img, detected_format


def preprocess_for_model(
    source: str | Path | bytes | BinaryIO | Image.Image,
    filename: str | None = None,
    target_size: tuple[int, int] = IMAGE_SIZE,
) -> PreprocessedImageResult:
    """Validate, resize, and normalize an image for MobileNetV2 inference.

    MobileNetV2 expects float32 pixel values scaled to [-1.0, 1.0]:
        normalized = (pixel / 127.5) - 1.0
    """
    pil_img, image_format = load_and_validate_image(source, filename=filename)
    width, height = pil_img.size
    original_rgb = np.array(pil_img, dtype=np.uint8)

    if HAS_OPENCV and cv2 is not None:
        resized_rgb = cv2.resize(
            original_rgb,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized_pil = pil_img.resize((target_size[1], target_size[0]), Image.Resampling.LANCZOS)
        resized_rgb = np.array(resized_pil, dtype=np.uint8)

    # MobileNetV2 preprocessing: scale [0, 255] -> [-1.0, 1.0]
    normalized = (resized_rgb.astype(np.float32) / 127.5) - 1.0
    model_input = np.expand_dims(normalized, axis=0)

    sharpness_score = compute_sharpness_score(resized_rgb)
    mean_brightness = float(np.mean(resized_rgb))

    warnings: list[str] = []
    if sharpness_score < 25.0:
        warnings.append(
            "The image appears blurry or low-detail, which may reduce prediction accuracy."
        )
    if mean_brightness < 35.0:
        warnings.append("The image is very dark; try capturing under brighter lighting.")
    elif mean_brightness > 235.0:
        warnings.append("The image is overexposed; glare may affect visual freshness detection.")

    return PreprocessedImageResult(
        original_pil=pil_img,
        original_rgb=original_rgb,
        resized_rgb=resized_rgb,
        model_input=model_input,
        width=width,
        height=height,
        image_format=image_format,
        sharpness_score=sharpness_score,
        mean_brightness=mean_brightness,
        quality_warnings=warnings,
    )
