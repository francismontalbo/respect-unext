"""Small checks for a fresh clone."""

from __future__ import annotations

import importlib.util

import numpy as np

from .config import InferenceConfig, ModelConfig
from .postprocessing import PostProcessConfig, apply_postprocessing, box_dsc, box_iou, mask_to_box
from .preprocessing import TriphasicPreprocessor


def tensorflow_available() -> bool:
    return importlib.util.find_spec("tensorflow") is not None


def run_lightweight_self_test() -> None:
    cfg = ModelConfig()
    assert cfg.input_shape == (160, 160, 32, 3)
    assert cfg.stage_widths == (12, 24, 44, 60)
    assert cfg.bridge_channels == 88
    assert cfg.prototypes == 8

    phase = np.ones((160, 160, 32), dtype=np.float32)
    volume = TriphasicPreprocessor(axis_permutation=None).prepare_arrays(phase, 2.0 * phase, 3.0 * phase)
    assert volume.shape == (160, 160, 32, 3)

    probability = np.zeros((8, 8, 4), dtype=np.float32)
    probability[1:4, 1:4, 1:3] = 0.9
    probability[7, 7, 3] = 0.95
    mask = apply_postprocessing(probability, PostProcessConfig(threshold=0.5, mode="largest_component"))
    assert int(mask.sum()) == 18

    box_mask = np.zeros((8, 8, 4), dtype=np.uint8)
    box_mask[1:4, 2:5, 1:3] = 1
    box = mask_to_box(box_mask)
    assert box == (1, 4, 2, 5, 1, 3)
    assert box_iou(box, box) == 1.0
    assert box_dsc(box, box) == 1.0

    inference = InferenceConfig()
    assert inference.window_size == (160, 160, 32)
    assert inference.overlap == 0.25

