"""Backward-compatible imports for the ResPECT-UNeXt architecture."""

from .activations import ResPECTAct, respect_act_tf
from .builders import (
    ResPECTDecoderResidualAttention3D,
    ResPECTEncoderDecoderBlock3D,
    ResPECTPhaseStem3D,
    ResPECTSemanticBridge3D,
    build_respect_unext_best_deployment_model,
    build_respect_unext_best_training_model,
    build_respect_unext_simple,
    load_respect_unext_simple_h5,
    respect_unext_reference_summary_dict,
    save_respect_unext_simple_h5,
    write_respect_unext_reference_summary,
)
from .constants import *
from .decoder import AttentionGate3D, StageResidualAttention3D, decoder_stage, downsample_project, upsample_project
from .efficientnext import EfficientNeXtBlock3D, MirrorMobileBlock3D
from .layers import CascadedChunkFFN, GlobalResponseNorm3D, SqueezeExcite3D, project_features
from .normalization import ChannelGroupNorm3D
from .phase_dynamics import PhaseDynamicsStem3D, PhasePromptStem3D
from .semantic_bridge import DenseSemanticMixer3D, LiteTokenMixer3D, PhaseAttnResidualSelector, ResPECTBridgeLite3D

__all__ = [name for name in globals() if not name.startswith("_")]
