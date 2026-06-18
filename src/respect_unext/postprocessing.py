"""Post-processing and box utilities used after probability thresholding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy import ndimage as ndi
except ImportError:  # pragma: no cover - exercised only in minimal environments.
    ndi = None


@dataclass(frozen=True)
class PostProcessConfig:
    threshold: float = 0.76
    mode: str = "largest_component"
    min_component_voxels: int = 16
    secondary_component_peak_threshold: float = 0.90
    secondary_component_mean_threshold: float = 0.65
    secondary_component_highconf_voxels: int = 4


def component_labels(mask: np.ndarray) -> tuple[np.ndarray, int]:
    mask = np.asarray(mask).astype(bool)
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    if ndi is not None:
        return ndi.label(mask, structure=structure)

    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    neighbors = [
        (di, dj, dk)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        for dk in (-1, 0, 1)
        if not (di == 0 and dj == 0 and dk == 0)
    ]
    for start in np.argwhere(mask):
        start_tuple = tuple(int(v) for v in start)
        if labels[start_tuple] != 0:
            continue
        current += 1
        stack = [start_tuple]
        labels[start_tuple] = current
        while stack:
            i, j, k = stack.pop()
            for di, dj, dk in neighbors:
                ni, nj, nk = i + di, j + dj, k + dk
                if (
                    0 <= ni < mask.shape[0]
                    and 0 <= nj < mask.shape[1]
                    and 0 <= nk < mask.shape[2]
                    and mask[ni, nj, nk]
                    and labels[ni, nj, nk] == 0
                ):
                    labels[ni, nj, nk] = current
                    stack.append((ni, nj, nk))
    return labels, current


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    labels, n_labels = component_labels(mask)
    if n_labels == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def conservative_component_filter(probability: np.ndarray, mask: np.ndarray, config: PostProcessConfig) -> np.ndarray:
    labels, n_labels = component_labels(mask)
    if n_labels == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(np.argmax(sizes))
    keep = labels == largest
    for component_id in range(1, n_labels + 1):
        if component_id == largest:
            continue
        component = labels == component_id
        voxels = probability[component]
        if voxels.size < config.min_component_voxels:
            continue
        peak = float(voxels.max())
        mean = float(voxels.mean())
        high = int(np.sum(voxels >= config.secondary_component_peak_threshold))
        if peak >= config.secondary_component_peak_threshold and (
            mean >= config.secondary_component_mean_threshold
            or high >= config.secondary_component_highconf_voxels
        ):
            keep |= component
    return keep


def apply_postprocessing(probability: np.ndarray, config: PostProcessConfig) -> np.ndarray:
    probability = np.asarray(probability, dtype=np.float32)
    mask = probability >= float(config.threshold)
    mode = config.mode.lower()
    if mode in {"identity", "none", "no_filter", "no_component_filtering"}:
        return mask.astype(np.uint8)
    if mode in {"largest_component", "largest_cc", "lcc"}:
        return largest_connected_component(mask).astype(np.uint8)
    if mode in {"conservative", "conservative_component_filtering"}:
        return conservative_component_filter(probability, mask, config).astype(np.uint8)
    raise ValueError(f"Unknown post-processing mode: {config.mode}")


def mask_to_box(mask: np.ndarray) -> tuple[int, int, int, int, int, int] | None:
    coords = np.argwhere(np.asarray(mask).astype(bool))
    if coords.size == 0:
        return None
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    return int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])


def box_iou(box_a, box_b) -> float:
    if box_a is None or box_b is None:
        return 0.0
    a = np.asarray(box_a, dtype=np.float32)
    b = np.asarray(box_b, dtype=np.float32)
    lo = np.maximum(a[[0, 2, 4]], b[[0, 2, 4]])
    hi = np.minimum(a[[1, 3, 5]], b[[1, 3, 5]])
    inter = np.maximum(hi - lo, 0.0)
    inter_vol = float(np.prod(inter))
    vol_a = float(np.prod(a[[1, 3, 5]] - a[[0, 2, 4]]))
    vol_b = float(np.prod(b[[1, 3, 5]] - b[[0, 2, 4]]))
    denom = vol_a + vol_b - inter_vol
    return 0.0 if denom <= 0.0 else inter_vol / denom


def box_dsc(box_a, box_b) -> float:
    iou = box_iou(box_a, box_b)
    return 0.0 if iou <= 0.0 else 2.0 * iou / (1.0 + iou)
