"""Segmentation and localization metrics."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .postprocessing import box_dsc, box_iou, mask_to_box


def dice_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_pred).astype(bool)
    inter = float(np.logical_and(true, pred).sum())
    return (2.0 * inter + eps) / (float(true.sum() + pred.sum()) + eps)


def iou_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_pred).astype(bool)
    inter = float(np.logical_and(true, pred).sum())
    union = float(np.logical_or(true, pred).sum())
    return (inter + eps) / (union + eps)


def precision_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_pred).astype(bool)
    tp = float(np.logical_and(true, pred).sum())
    fp = float(np.logical_and(~true, pred).sum())
    return (tp + eps) / (tp + fp + eps)


def recall_score(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_pred).astype(bool)
    tp = float(np.logical_and(true, pred).sum())
    fn = float(np.logical_and(true, ~pred).sum())
    return (tp + eps) / (tp + fn + eps)


def true_negative_rate(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_pred).astype(bool)
    tn = float(np.logical_and(~true, ~pred).sum())
    fp = float(np.logical_and(~true, pred).sum())
    return (tn + eps) / (tn + fp + eps)


def relative_absolute_volume_difference(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    true_vol = float(np.asarray(y_true).astype(bool).sum())
    pred_vol = float(np.asarray(y_pred).astype(bool).sum())
    return abs(pred_vol - true_vol) / (true_vol + eps)


def brier_score(y_true: np.ndarray, probability: np.ndarray) -> float:
    return float(np.mean((np.asarray(probability, dtype=np.float32) - np.asarray(y_true, dtype=np.float32)) ** 2))


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask).astype(bool)
    if not np.any(mask):
        return mask
    eroded = ndi.binary_erosion(mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    return mask & ~eroded


def surface_distances(y_true: np.ndarray, y_pred: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    true_surface = _surface(y_true)
    pred_surface = _surface(y_pred)
    if not np.any(true_surface) or not np.any(pred_surface):
        return np.asarray([], dtype=np.float32)
    dt_true = ndi.distance_transform_edt(~true_surface, sampling=spacing)
    dt_pred = ndi.distance_transform_edt(~pred_surface, sampling=spacing)
    return np.concatenate([dt_true[pred_surface], dt_pred[true_surface]]).astype(np.float32)


def assd(y_true: np.ndarray, y_pred: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    distances = surface_distances(y_true, y_pred, spacing=spacing)
    return float("nan") if distances.size == 0 else float(distances.mean())


def hd95(y_true: np.ndarray, y_pred: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> float:
    distances = surface_distances(y_true, y_pred, spacing=spacing)
    return float("nan") if distances.size == 0 else float(np.percentile(distances, 95.0))


def segmentation_metrics(y_true: np.ndarray, y_pred: np.ndarray, probability: np.ndarray | None = None) -> dict[str, float]:
    metrics = {
        "dice": dice_score(y_true, y_pred),
        "iou": iou_score(y_true, y_pred),
        "voe": 1.0 - iou_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "tnr": true_negative_rate(y_true, y_pred),
        "ravd": relative_absolute_volume_difference(y_true, y_pred),
        "assd": assd(y_true, y_pred),
        "hd95": hd95(y_true, y_pred),
    }
    if probability is not None:
        metrics["brier"] = brier_score(y_true, probability)
    return metrics


def box_metrics_from_masks(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true_box = mask_to_box(y_true)
    pred_box = mask_to_box(y_pred)
    return {
        "box_iou": box_iou(pred_box, true_box),
        "box_dsc": box_dsc(pred_box, true_box),
    }

