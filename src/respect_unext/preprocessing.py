"""Preprocessing utilities for triphasic Breast DCE MRI volumes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


ArrayLike = np.ndarray


@dataclass
class TriphasicPreprocessor:
    """Prepare P0, P1, and P2 volumes for ResPECT-UNeXt.

    The paper used a fixed axis layout step for BreastDCEDL MinCrop volumes.
    Set ``axis_permutation=None`` when arrays already use H x W x D order.
    """

    axis_permutation: tuple[int, int, int] | None = (1, 2, 0)
    normalize_nonzero: bool = True
    clip_range: tuple[float, float] = (-5.0, 5.0)
    expected_shape: tuple[int, int, int] = (160, 160, 32)

    def normalize_phase(self, phase: ArrayLike) -> np.ndarray:
        x = np.asarray(phase, dtype=np.float32)
        if not self.normalize_nonzero:
            return np.clip(x, *self.clip_range).astype(np.float32)
        mask = x != 0
        if np.any(mask):
            mean = float(x[mask].mean())
            std = float(x[mask].std())
            x = (x - mean) / (std + 1e-6)
        return np.clip(x, *self.clip_range).astype(np.float32)

    def orient(self, phase: ArrayLike) -> np.ndarray:
        x = np.asarray(phase)
        if self.axis_permutation is None:
            return x
        return np.transpose(x, self.axis_permutation)

    def prepare_arrays(self, p0: ArrayLike, p1: ArrayLike, p2: ArrayLike) -> np.ndarray:
        phases = [self.normalize_phase(self.orient(p)) for p in (p0, p1, p2)]
        shapes = {tuple(p.shape) for p in phases}
        if len(shapes) != 1:
            raise ValueError(f"P0, P1, and P2 must have the same shape, got {sorted(shapes)}")
        volume = np.stack(phases, axis=-1).astype(np.float32)
        if tuple(volume.shape[:3]) != self.expected_shape:
            raise ValueError(
                f"Expected spatial shape {self.expected_shape}, got {tuple(volume.shape[:3])}. "
                "Crop or pad the input before calling the model."
            )
        return volume

    def load_nifti_triplet(self, paths: Iterable[str | Path]) -> tuple[np.ndarray, object | None]:
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("nibabel is required for NIfTI loading. Install with `pip install nibabel`.") from exc
        paths = list(paths)
        if len(paths) != 3:
            raise ValueError("Expected exactly three paths for P0, P1, and P2.")
        images = [nib.load(str(path)) for path in paths]
        arrays = [img.get_fdata(dtype=np.float32) for img in images]
        return self.prepare_arrays(*arrays), images[0].affine


def center_crop_or_pad(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Center crop or zero pad a 3D or 4D volume to a spatial target shape."""

    x = np.asarray(volume)
    spatial = x.shape[:3]
    result_shape = target_shape + x.shape[3:]
    out = np.zeros(result_shape, dtype=x.dtype)
    src_slices = []
    dst_slices = []
    for src, tgt in zip(spatial, target_shape):
        if src >= tgt:
            start = (src - tgt) // 2
            src_slices.append(slice(start, start + tgt))
            dst_slices.append(slice(0, tgt))
        else:
            start = (tgt - src) // 2
            src_slices.append(slice(0, src))
            dst_slices.append(slice(start, start + src))
    out[tuple(dst_slices)] = x[tuple(src_slices)]
    return out

