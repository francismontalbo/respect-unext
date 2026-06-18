"""Model builder aliases for users who prefer ``respect_unext.model``."""

from .architecture import (
    EfficientNeXtBlock3D,
    ResPECTAct,
    ResPECTDecoderResidualAttention3D,
    ResPECTEncoderDecoderBlock3D,
    ResPECTPhaseStem3D,
    ResPECTSemanticBridge3D,
    build_respect_unext_best_deployment_model,
    build_respect_unext_best_training_model,
    build_respect_unext_simple,
)

__all__ = [
    "ResPECTAct",
    "EfficientNeXtBlock3D",
    "ResPECTDecoderResidualAttention3D",
    "ResPECTEncoderDecoderBlock3D",
    "ResPECTPhaseStem3D",
    "ResPECTSemanticBridge3D",
    "build_respect_unext_best_deployment_model",
    "build_respect_unext_best_training_model",
    "build_respect_unext_simple",
]
