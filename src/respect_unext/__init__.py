"""Public API for the ResPECT-UNeXt package."""

from .config import InferenceConfig, ModelConfig, PhaseNames
from .inference import GaussianWindowInferer, ResPECTUNeXtSegmenter
from .postprocessing import PostProcessConfig
from .preprocessing import TriphasicPreprocessor

__all__ = [
    "GaussianWindowInferer",
    "InferenceConfig",
    "ModelConfig",
    "PhaseNames",
    "PostProcessConfig",
    "ResPECTUNeXtSegmenter",
    "TriphasicPreprocessor",
    "build_respect_unext_best_deployment_model",
    "build_respect_unext_best_training_model",
    "build_respect_unext_simple",
    "respect_act_tf",
]


def __getattr__(name):
    if name in {
        "build_respect_unext_best_deployment_model",
        "build_respect_unext_best_training_model",
        "build_respect_unext_simple",
        "respect_act_tf",
    }:
        from . import architecture

        return getattr(architecture, name)
    raise AttributeError(f"module 'respect_unext' has no attribute {name!r}")

