"""Grad-CAM (Gradient-weighted Class Activation Mapping) explainability module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2  # type: ignore

    HAS_OPENCV = True
except ImportError:
    cv2 = None
    HAS_OPENCV = False

try:
    from matplotlib import cm as mpl_cm  # type: ignore

    HAS_MATPLOTLIB = True
except ImportError:
    mpl_cm = None
    HAS_MATPLOTLIB = False


@dataclass
class GradCAMResult:
    """Container for Grad-CAM heatmap, blended overlay, and plain-English explanation."""

    heatmap: np.ndarray
    overlay_rgb: np.ndarray
    layer_name: str
    focus_region: str
    high_attention_pct: float
    explanation: str


def find_last_conv_layer_name(model: Any) -> str:
    """Locate the final 4D convolutional activation layer for Grad-CAM.

    Prefers MobileNetV2's 'out_relu' layer when present, otherwise picks the last
    layer whose output tensor has rank 4 (batch, height, width, channels).
    """
    layer_names = [layer.name for layer in model.layers]
    if "out_relu" in layer_names:
        return "out_relu"

    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            try:
                output_shape = tuple(layer.output.shape)
            except Exception:
                output_shape = None
        if isinstance(output_shape, tuple) and len(output_shape) == 4:
            return layer.name

    raise ValueError(
        "Could not locate a 4D convolutional feature-map layer in the loaded model."
    )


def compute_gradcam_heatmap(
    model: Any,
    model_input: np.ndarray,
    class_index: int,
    last_conv_layer_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Compute a normalized [0, 1] Grad-CAM heatmap for the target class index."""
    import tensorflow as tf

    target_layer = last_conv_layer_name or find_last_conv_layer_name(model)
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(target_layer).output, model.output],
    )

    input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor, training=False)
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients are None; ensure model graph is differentiable.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32), target_layer


def apply_jet_colormap(heatmap_2d: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] 2D heatmap into an RGB uint8 Jet visualization."""
    clipped = np.clip(heatmap_2d, 0.0, 1.0)
    if HAS_OPENCV and cv2 is not None:
        uint8_map = np.uint8(255 * clipped)
        bgr_map = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
        return cv2.cvtColor(bgr_map, cv2.COLOR_BGR2RGB)

    if HAS_MATPLOTLIB and mpl_cm is not None:
        rgba = mpl_cm.get_cmap("jet")(clipped)
        return np.uint8(rgba[..., :3] * 255)

    # Minimal pure-NumPy Jet-style fallback
    r = np.clip(1.5 - np.abs(4.0 * clipped - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * clipped - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * clipped - 1.0), 0.0, 1.0)
    return np.uint8(np.stack([r, g, b], axis=-1) * 255)


def describe_heatmap_focus(
    heatmap: np.ndarray,
    food_category: str,
    freshness: str,
) -> tuple[str, float, str]:
    """Summarize where the Grad-CAM heatmap concentrates in simple, clear language."""
    norm_map = np.clip(heatmap, 0.0, 1.0)
    h, w = norm_map.shape
    high_attention_pct = float(np.mean(norm_map >= 0.55) * 100.0)

    # Locate peak activation coordinates in a 3x3 grid
    peak_y, peak_x = np.unravel_index(np.argmax(norm_map), norm_map.shape)
    vert = "upper" if peak_y < h / 3 else ("lower" if peak_y >= 2 * h / 3 else "middle")
    horiz = "left" if peak_x < w / 3 else ("right" if peak_x >= 2 * w / 3 else "center")

    if vert == "middle" and horiz == "center":
        focus_region = "central surface area"
    else:
        focus_region = f"{vert}-{horiz} region"

    if freshness == "ROTTEN":
        cue_text = (
            "Warm red/yellow zones typically highlight visual spoilage cues such as "
            "dark spots, bruising, mold patches, wrinkling, or surface discoloration."
        )
    elif freshness == "FRESH":
        cue_text = (
            "Warm red/yellow zones highlight intact skin color, smooth texture, and "
            "characteristic produce shape that matched healthy training examples."
        )
    else:
        cue_text = (
            "Because confidence is low, verify whether warm regions fall on the actual "
            "produce rather than the background, plate, or lighting glare."
        )

    explanation = (
        f"The AI model concentrated most strongly on the {focus_region} of the {food_category} "
        f"(with {high_attention_pct:.1f}% of the image showing high activation). {cue_text}"
    )
    return focus_region, high_attention_pct, explanation


def generate_gradcam_overlay(
    model: Any,
    model_input: np.ndarray,
    original_rgb: np.ndarray,
    class_index: int,
    food_category: str,
    freshness: str,
    alpha: float = 0.42,
    last_conv_layer_name: str | None = None,
) -> GradCAMResult:
    """Compute Grad-CAM heatmap and blend it onto the original RGB image."""
    heatmap, layer_name = compute_gradcam_heatmap(
        model=model,
        model_input=model_input,
        class_index=class_index,
        last_conv_layer_name=last_conv_layer_name,
    )
    return build_overlay_from_heatmap(
        heatmap=heatmap,
        original_rgb=original_rgb,
        layer_name=layer_name,
        food_category=food_category,
        freshness=freshness,
        alpha=alpha,
    )


def build_overlay_from_heatmap(
    heatmap: np.ndarray,
    original_rgb: np.ndarray,
    layer_name: str,
    food_category: str,
    freshness: str,
    alpha: float = 0.42,
) -> GradCAMResult:
    """Resize a 2D heatmap, apply Jet colormap, blend onto original_rgb, and explain it."""
    target_h, target_w = original_rgb.shape[:2]
    if HAS_OPENCV and cv2 is not None:
        resized_heatmap = cv2.resize(heatmap, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    else:
        pil_hm = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255))
        pil_hm = pil_hm.resize((target_w, target_h), Image.Resampling.BICUBIC)
        resized_heatmap = np.asarray(pil_hm, dtype=np.float32) / 255.0

    resized_heatmap = np.clip(resized_heatmap, 0.0, 1.0)
    colored_heatmap = apply_jet_colormap(resized_heatmap)

    blended = (
        original_rgb.astype(np.float32) * (1.0 - alpha)
        + colored_heatmap.astype(np.float32) * alpha
    )
    overlay_rgb = np.uint8(np.clip(blended, 0, 255))

    focus_region, high_attention_pct, explanation = describe_heatmap_focus(
        resized_heatmap, food_category=food_category, freshness=freshness
    )

    return GradCAMResult(
        heatmap=resized_heatmap,
        overlay_rgb=overlay_rgb,
        layer_name=layer_name,
        focus_region=focus_region,
        high_attention_pct=high_attention_pct,
        explanation=explanation,
    )
