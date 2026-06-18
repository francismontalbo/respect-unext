"""Neural network components for ResPECT-UNeXt."""

__all__ = [
    "EfficientNeXtBlock3D",
    "PhaseDynamicsStem3D",
    "ResPECTAct",
    "ResPECTBridgeLite3D",
    "ResPECTDecoderResidualAttention3D",
    "ResPECTEncoderDecoderBlock3D",
    "ResPECTPhaseStem3D",
    "ResPECTSemanticBridge3D",
    "build_respect_unext_best_deployment_model",
    "build_respect_unext_best_training_model",
    "build_respect_unext_simple",
    "respect_act_tf",
]


_EXPORTS = {
    "EfficientNeXtBlock3D": ("efficientnext", "EfficientNeXtBlock3D"),
    "PhaseDynamicsStem3D": ("phase_dynamics", "PhaseDynamicsStem3D"),
    "ResPECTAct": ("activations", "ResPECTAct"),
    "ResPECTBridgeLite3D": ("semantic_bridge", "ResPECTBridgeLite3D"),
    "ResPECTDecoderResidualAttention3D": ("builders", "ResPECTDecoderResidualAttention3D"),
    "ResPECTEncoderDecoderBlock3D": ("builders", "ResPECTEncoderDecoderBlock3D"),
    "ResPECTPhaseStem3D": ("builders", "ResPECTPhaseStem3D"),
    "ResPECTSemanticBridge3D": ("builders", "ResPECTSemanticBridge3D"),
    "build_respect_unext_best_deployment_model": ("builders", "build_respect_unext_best_deployment_model"),
    "build_respect_unext_best_training_model": ("builders", "build_respect_unext_best_training_model"),
    "build_respect_unext_simple": ("builders", "build_respect_unext_simple"),
    "respect_act_tf": ("activations", "respect_act_tf"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'respect_unext.nn' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = __import__(f"{__name__}.{module_name}", fromlist=[attr_name])
    return getattr(module, attr_name)
