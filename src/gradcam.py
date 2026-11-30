"""
==============================================================================
RetinaCare AI - Clinical Grad-CAM Explainability Engine
Generates spatial attribution heatmaps for VGG16 retinal screening across both:
  1. Local TensorFlow/Keras checkpoints (``models/vgg16.keras``) via GradientTape
  2. Vercel LiteRT runtime (``models/vgg16.tflite`` + ``vgg16_head_weights.npz``)
     via single-pass multi-output feature extraction + exact analytical NumPy backprop.
==============================================================================
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("RetinaCare.GradCAM")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HEAD_WEIGHTS_PATH = PROJECT_ROOT / "models" / "vgg16_head_weights.npz"

_HEAD_WEIGHTS_CACHE: Optional[Dict[str, np.ndarray]] = None
_HEAD_LOCK = threading.Lock()
_KERAS_GRADCAM_CACHE: Dict[int, Dict[str, Any]] = {}
_KERAS_LOCK = threading.Lock()


def _load_vgg16_head_weights() -> Optional[Dict[str, np.ndarray]]:
    """Loads cached analytical VGG16 classifier head weights for LiteRT Grad-CAM."""
    global _HEAD_WEIGHTS_CACHE
    with _HEAD_LOCK:
        if _HEAD_WEIGHTS_CACHE is not None:
            return _HEAD_WEIGHTS_CACHE
        if not DEFAULT_HEAD_WEIGHTS_PATH.is_file():
            return None
        data = np.load(str(DEFAULT_HEAD_WEIGHTS_PATH))
        _HEAD_WEIGHTS_CACHE = {k: np.array(data[k], copy=True) for k in data.files}
        return _HEAD_WEIGHTS_CACHE


def compute_analytical_gradcam_from_conv5_3(
    conv_map: np.ndarray,
    target_class_idx: int,
    head_weights: Optional[Dict[str, np.ndarray]] = None,
) -> Optional[np.ndarray]:
    """
    Computes exact VGG16 Grad-CAM attribution map (14x14) from ``block5_conv3``
    activations using pure NumPy backpropagation through the classifier head.
    """
    weights_dict = head_weights or _load_vgg16_head_weights()
    if weights_dict is None:
        return None

    act = np.asarray(conv_map, dtype=np.float32)
    if act.ndim == 4:
        act = act[0]
    if act.shape != (14, 14, 512):
        return None

    # Forward pass through VGG16 block5_pool (2x2 max-pool) -> GAP -> BatchNorm -> Dense head
    pooled = act.reshape(7, 2, 7, 2, 512).max(axis=(1, 3))
    gap = pooled.mean(axis=(0, 1))

    bn_scale = weights_dict["bn_gamma"] / np.sqrt(
        weights_dict["bn_var"] + float(weights_dict["bn_eps"][0])
    )
    bn_out = bn_scale * (gap - weights_dict["bn_mean"]) + weights_dict["bn_beta"]

    h1_pre = bn_out @ weights_dict["W1"] + weights_dict["c1"]
    h1 = np.maximum(h1_pre, 0.0)
    h2_pre = h1 @ weights_dict["W2"] + weights_dict["c2"]

    # Exact analytical backprop from pre-softmax target logit y^c to conv feature channels
    W3 = weights_dict["W3"]
    W2 = weights_dict["W2"]
    W1 = weights_dict["W1"]

    grad_h2 = W3[:, target_class_idx] * (h2_pre > 0).astype(np.float32)
    grad_h1 = (grad_h2 @ W2.T) * (h1_pre > 0).astype(np.float32)
    grad_bn = grad_h1 @ W1.T
    grad_gap = grad_bn * bn_scale

    # Sum of MaxPool gradients over each 2x2 cell equals 1.0 -> channel weights = d(y^c)/d(gap) / (14*14)
    channel_weights = grad_gap / (14.0 * 14.0)
    cam = np.maximum(np.sum(act * channel_weights[None, None, :], axis=-1), 0.0)
    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    return cam.astype(np.float32)


def _get_keras_vgg16_components(model: Any) -> Optional[Dict[str, Any]]:
    """Extracts and caches VGG16 sub-layers needed for single-pass GradientTape Grad-CAM."""
    model_id = id(model)
    with _KERAS_LOCK:
        if model_id in _KERAS_GRADCAM_CACHE:
            return _KERAS_GRADCAM_CACHE[model_id]

    try:
        import tensorflow as tf

        vgg_base = model.get_layer("vgg16")
        conv5_3 = vgg_base.get_layer("block5_conv3")
        pool5 = vgg_base.get_layer("block5_pool")
        conv_extractor = tf.keras.Model(inputs=vgg_base.input, outputs=conv5_3.output)

        components = {
            "tf": tf,
            "conv_extractor": conv_extractor,
            "pool5": pool5,
            "gap": model.get_layer("gap"),
            "head_bn": model.get_layer("head_bn"),
            "d256": model.get_layer("d256"),
            "d128": model.get_layer("d128"),
            "dr_out": model.get_layer("dr_out"),
        }
        with _KERAS_LOCK:
            _KERAS_GRADCAM_CACHE[model_id] = components
        return components
    except Exception as exc:
        logger.debug("Keras VGG16 Grad-CAM layer resolution skipped: %s", exc)
        return None


def compute_keras_vgg16_probs_and_gradcam(
    model: Any,
    input_tensor: np.ndarray,
    target_class_idx: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """
    Runs a single forward + GradientTape backward pass on local ``vgg16.keras``
    returning ``(probabilities_batch, cam_14x14, resolved_class_idx)``.
    """
    comps = _get_keras_vgg16_components(model)
    if comps is None:
        return None

    tf = comps["tf"]
    x_tf = tf.convert_to_tensor(input_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out = comps["conv_extractor"](x_tf, training=False)
        tape.watch(conv_out)
        p5 = comps["pool5"](conv_out)
        gap = comps["gap"](p5)
        bn = comps["head_bn"](gap, training=False)
        h1 = comps["d256"](bn)
        h2 = comps["d128"](h1)
        logits = tf.matmul(h2, comps["dr_out"].kernel) + comps["dr_out"].bias
        probs = tf.nn.softmax(logits, axis=-1)

        probs_np = probs.numpy()
        cls_idx = int(np.argmax(probs_np[0])) if target_class_idx is None else int(target_class_idx)
        target_logit = logits[:, cls_idx]

    grads = tape.gradient(target_logit, conv_out)
    if grads is None:
        return None

    conv_np = conv_out[0].numpy()
    grads_np = grads[0].numpy()
    weights = np.mean(grads_np, axis=(0, 1))
    cam = np.maximum(np.sum(conv_np * weights[None, None, :], axis=-1), 0.0)
    max_val = float(cam.max())
    if max_val > 1e-8:
        cam = cam / max_val
    return probs_np, cam.astype(np.float32), cls_idx


def render_gradcam_overlay(
    cam_2d: np.ndarray,
    base_rgb: np.ndarray,
    alpha_max: float = 0.56,
) -> np.ndarray:
    """
    Upsamples normalized 2D Grad-CAM map to ``base_rgb`` spatial dimensions and
    blends a TURBO clinical attribution overlay while keeping low-activation pixels clear.
    """
    h, w = base_rgb.shape[:2]
    cam_resized = cv2.resize(cam_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_norm = np.clip(cam_resized, 0.0, 1.0)

    heatmap_u8 = np.uint8(np.round(cam_norm * 255.0))
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_TURBO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Suppress background noise below 12% so healthy retina & optic vasculature remain crisp
    alpha = alpha_max * np.power(np.clip((cam_norm - 0.12) / 0.88, 0.0, 1.0), 0.85)
    alpha_3 = alpha[..., None]

    base_f = base_rgb.astype(np.float32)
    blended = base_f * (1.0 - alpha_3) + heatmap_rgb * alpha_3
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)
