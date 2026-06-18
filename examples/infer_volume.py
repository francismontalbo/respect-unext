"""Minimal array inference example."""

from __future__ import annotations

import numpy as np

from respect_unext import (
    InferenceConfig,
    ResPECTUNeXtSegmenter,
    build_respect_unext_best_deployment_model,
)


def main():
    volume = np.zeros((160, 160, 32, 3), dtype=np.float32)
    model = build_respect_unext_best_deployment_model()
    segmenter = ResPECTUNeXtSegmenter(
        model=model,
        config=InferenceConfig(threshold=0.76, postprocess_mode="largest_component"),
    )
    probability, mask = segmenter.predict_array(volume)
    print("probability shape:", probability.shape)
    print("mask shape:", mask.shape)


if __name__ == "__main__":
    main()

