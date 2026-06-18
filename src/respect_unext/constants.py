"""Constants and metadata for the manuscript reference model."""

from __future__ import annotations

from dataclasses import dataclass

NORM_EPS = 1e-5
MODEL_INPUT_SHAPE = (160, 160, 32, 3)
MODEL_WIDTHS = (12, 24, 44, 60)
STEM_CHANNELS = 12
BRIDGE_CHANNELS = 88
PROTOTYPES_BRIDGE = 8
SUPPORT_ANCHORS = 1
TOKEN_HEADS = 1
TOKEN_MLP_RATIO = 2.0

USE_STAGE_ATTN_RES = True
STAGE_ATTN_RES_CONTEXT_SCALE = 0.05
STAGE_ATTN_RES_MIX_INIT = 0.05
STAGE_ATTN_RES_USE_ENC3 = False
STAGE_ATTN_RES_USE_ENC4 = False
STAGE_ATTN_RES_USE_DEC4 = True
STAGE_ATTN_RES_USE_DEC3 = True
STAGE_ATTN_RES_USE_DEC2 = False
STAGE_ATTN_RES_DEC2_CONTEXT_SCALE = 0.015
STAGE_ATTN_RES_DEC2_MIX_INIT = 0.02

USE_ATTN_RES_BRIDGE = False
ATTN_RES_PHASE_SCALE = 0.05
ATTN_RES_MIX_INIT = 0.08
USE_STAGE_CAM_REFINER = False
STAGE_CAM_REFINER_INIT = 0.04
STAGE_CAM_REFINER_REDUCTION = 4
STAGE_CAM_REFINER_SPATIAL_KERNEL = (7, 7, 1)

BEST_EXPERIMENT_NAME = "respect_unext_tf_respectact_gn_decoderattnreswideproto_robustselect_fp32_v35"
BEST_MODEL_NAME = "respect_unext_tf_respectact_gn_decoderattnreswideproto_robustselect_v35"
BEST_DEPLOYMENT_THRESHOLD = 0.76
MANUSCRIPT_REFERENCE_DOCUMENT = "ResPECT_UNeXt_manuscript_FINAL_12.pdf"


@dataclass(frozen=True)
class ResPECTUNeXtReferenceConfig:
    input_shape: tuple[int, int, int, int] = MODEL_INPUT_SHAPE
    stem_channels: int = STEM_CHANNELS
    stage_widths: tuple[int, int, int, int] = MODEL_WIDTHS
    bridge_channels: int = BRIDGE_CHANNELS
    prototypes: int = PROTOTYPES_BRIDGE
    support_anchors: int = SUPPORT_ANCHORS
    token_heads: int = TOKEN_HEADS
    token_mlp_ratio: float = TOKEN_MLP_RATIO
    use_spacing_input: bool = False
    output_logits: bool = True
    deep_supervision: bool = True
    use_bridge_support_aux: bool = True


BEST_RESPECT_UNEXT_V35_CONFIG = ResPECTUNeXtReferenceConfig()

BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS = {
    "input_shape": BEST_RESPECT_UNEXT_V35_CONFIG.input_shape,
    "base_filters": int(BEST_RESPECT_UNEXT_V35_CONFIG.stem_channels),
    "stage_widths": tuple(int(v) for v in BEST_RESPECT_UNEXT_V35_CONFIG.stage_widths),
    "bridge_channels": int(BEST_RESPECT_UNEXT_V35_CONFIG.bridge_channels),
    "prototypes": int(BEST_RESPECT_UNEXT_V35_CONFIG.prototypes),
    "support_anchors": int(BEST_RESPECT_UNEXT_V35_CONFIG.support_anchors),
    "token_heads": int(BEST_RESPECT_UNEXT_V35_CONFIG.token_heads),
    "token_mlp_ratio": float(BEST_RESPECT_UNEXT_V35_CONFIG.token_mlp_ratio),
    "use_spacing_input": bool(BEST_RESPECT_UNEXT_V35_CONFIG.use_spacing_input),
    "deep_supervision": bool(BEST_RESPECT_UNEXT_V35_CONFIG.deep_supervision),
    "use_bridge_support_aux": bool(BEST_RESPECT_UNEXT_V35_CONFIG.use_bridge_support_aux),
    "output_logits": bool(BEST_RESPECT_UNEXT_V35_CONFIG.output_logits),
}

BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS = {
    **BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS,
    "deep_supervision": False,
    "use_bridge_support_aux": False,
}

PAPER_TO_CODE_MAP = {
    "3.2 Response-Conditioned Activation (ResPECTAct)": ["respect_act_tf", "ResPECTAct"],
    "3.3 Phase-Dynamics Stem Block": ["PhaseDynamicsStem3D"],
    "3.4 EfficientNeXt Block": ["EfficientNeXtBlock3D"],
    "3.5 Semantic Bridge": ["ResPECTBridgeLite3D", "DenseSemanticMixer3D"],
    "3.5.1 Restricted Positional Elastic Embedding (ResPE)": ["ResPECTBridgeLite3D.call"],
    "3.5.2 Conservative Cluster Transport Transformer (CCTT)": ["ResPECTBridgeLite3D.call", "DenseSemanticMixer3D.call"],
    "3.6 Feature Decoding and Recovery": ["decoder_stage", "AttentionGate3D", "StageResidualAttention3D"],
    "3.7 Overall Model Specification": ["BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS", "BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS"],
}

EQUATION_TO_CODE_MAP = {
    "Eq. (1)-(2) ResPECTAct": ["respect_act_tf"],
    "Eq. (3)-(11) Phase-Dynamics Stem": ["PhaseDynamicsStem3D.call"],
    "Eq. (12)-(15) EfficientNeXt Block": ["EfficientNeXtBlock3D.call"],
    "Eq. (16)-(22) ResPE support prior, coordinates, gate, and embedding": ["ResPECTBridgeLite3D.call"],
    "Eq. (23)-(30) CCTT descriptor, prototype transport, token refinement, and bridge return": [
        "ResPECTBridgeLite3D.call",
        "DenseSemanticMixer3D.call",
    ],
    "Eq. (31)-(35) decoder recovery and segmentation head": ["decoder_stage", "AttentionGate3D", "StageResidualAttention3D"],
}
