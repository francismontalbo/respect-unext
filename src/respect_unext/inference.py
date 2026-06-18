"""Inference helpers for ResPECT-UNeXt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .config import InferenceConfig
from .postprocessing import PostProcessConfig, apply_postprocessing


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def gaussian_weight(window_size: tuple[int, int, int], sigma_scale: float = 0.125) -> np.ndarray:
    axes = []
    for size in window_size:
        center = (size - 1) / 2.0
        sigma = max(size * sigma_scale, 1e-6)
        coord = np.arange(size, dtype=np.float32)
        axes.append(np.exp(-0.5 * ((coord - center) / sigma) ** 2))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight = weight / np.max(weight)
    return np.maximum(weight, 1e-4).astype(np.float32)


def _starts(length: int, window: int, overlap: float) -> list[int]:
    if length <= window:
        return [0]
    step = max(1, int(round(window * (1.0 - overlap))))
    starts = list(range(0, max(length - window, 0) + 1, step))
    if starts[-1] != length - window:
        starts.append(length - window)
    return starts


@dataclass
class GaussianWindowInferer:
    window_size: tuple[int, int, int] = (160, 160, 32)
    overlap: float = 0.25

    def iter_slices(self, spatial_shape: tuple[int, int, int]) -> Iterator[tuple[slice, slice, slice]]:
        for i in _starts(spatial_shape[0], self.window_size[0], self.overlap):
            for j in _starts(spatial_shape[1], self.window_size[1], self.overlap):
                for k in _starts(spatial_shape[2], self.window_size[2], self.overlap):
                    yield (
                        slice(i, i + self.window_size[0]),
                        slice(j, j + self.window_size[1]),
                        slice(k, k + self.window_size[2]),
                    )


class ResPECTUNeXtSegmenter:
    """Small inference wrapper around a Keras ResPECT-UNeXt model."""

    def __init__(self, model, config: InferenceConfig | None = None):
        self.model = model
        self.config = config or InferenceConfig()
        self.inferer = GaussianWindowInferer(self.config.window_size, self.config.overlap)

    def _predict_window(self, window: np.ndarray) -> np.ndarray:
        batch = window[None, ...].astype(np.float32)
        output = self.model.predict(batch, verbose=0)
        if isinstance(output, dict):
            output = output["segmentation"]
        elif isinstance(output, (list, tuple)):
            output = output[0]
        output = np.asarray(output[0], dtype=np.float32)
        if output.shape[-1] == 1:
            output = output[..., 0]
        return sigmoid(output) if self.config.logits else output

    def predict_probability(self, volume: np.ndarray) -> np.ndarray:
        x = np.asarray(volume, dtype=np.float32)
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"Expected H x W x D x 3 input, got {x.shape}")
        spatial = tuple(int(v) for v in x.shape[:3])
        window_size = tuple(int(v) for v in self.config.window_size)

        if spatial == window_size:
            return self._predict_window(x)

        weights = gaussian_weight(window_size)
        accumulator = np.zeros(spatial, dtype=np.float32)
        normalizer = np.zeros(spatial, dtype=np.float32)
        for slc in self.inferer.iter_slices(spatial):
            window = x[slc + (slice(None),)]
            pred = self._predict_window(window)
            accumulator[slc] += pred * weights
            normalizer[slc] += weights
        return accumulator / np.maximum(normalizer, 1e-6)

    def predict_array(self, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probability = self.predict_probability(volume)
        pp_config = PostProcessConfig(
            threshold=self.config.threshold,
            mode=self.config.postprocess_mode,
            min_component_voxels=self.config.min_component_voxels,
            secondary_component_peak_threshold=self.config.secondary_component_peak_threshold,
            secondary_component_mean_threshold=self.config.secondary_component_mean_threshold,
            secondary_component_highconf_voxels=self.config.secondary_component_highconf_voxels,
        )
        mask = apply_postprocessing(probability, pp_config)
        return probability.astype(np.float32), mask.astype(np.uint8)

