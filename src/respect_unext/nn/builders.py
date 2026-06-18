"""Model builders and summary helpers."""

from __future__ import annotations

import json
from pathlib import Path

from tensorflow.keras import layers, models

from ..constants import (
    ATTN_RES_MIX_INIT,
    ATTN_RES_PHASE_SCALE,
    BEST_DEPLOYMENT_THRESHOLD,
    BEST_EXPERIMENT_NAME,
    BEST_MODEL_NAME,
    BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS,
    BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS,
    BRIDGE_CHANNELS,
    EQUATION_TO_CODE_MAP,
    MANUSCRIPT_REFERENCE_DOCUMENT,
    MODEL_INPUT_SHAPE,
    MODEL_WIDTHS,
    PAPER_TO_CODE_MAP,
    PROTOTYPES_BRIDGE,
    STAGE_ATTN_RES_CONTEXT_SCALE,
    STAGE_ATTN_RES_DEC2_CONTEXT_SCALE,
    STAGE_ATTN_RES_DEC2_MIX_INIT,
    STAGE_ATTN_RES_MIX_INIT,
    STAGE_ATTN_RES_USE_DEC2,
    STAGE_ATTN_RES_USE_DEC3,
    STAGE_ATTN_RES_USE_DEC4,
    STAGE_ATTN_RES_USE_ENC3,
    STAGE_ATTN_RES_USE_ENC4,
    STEM_CHANNELS,
    SUPPORT_ANCHORS,
    TOKEN_HEADS,
    TOKEN_MLP_RATIO,
    USE_STAGE_ATTN_RES,
)
from .activations import ResPECTAct, respect_act_tf
from .decoder import StageResidualAttention3D, decoder_stage, downsample_project, upsample_project
from .efficientnext import EfficientNeXtBlock3D
from .phase_dynamics import PhaseDynamicsStem3D, PhasePromptStem3D
from .semantic_bridge import ResPECTBridgeLite3D

def build_respect_unext_simple(
    input_shape=None,
    base_filters=None,
    stem_channels=None,
    stage_widths=None,
    bridge_channels=None,
    num_classes=1,
    prototypes=None,
    support_anchors=1,
    token_heads=1,
    token_mlp_ratio=2.0,
    deep_supervision=False,
    mixed_supervision=False,
    use_bridge_support_aux=False,
    use_spacing_input=True,
    reference_spacing=(1.0, 1.0, 1.0),
    output_logits=True,
):
    if input_shape is None:
        input_shape = MODEL_INPUT_SHAPE
    if len(input_shape) == 3:
        input_shape = tuple(int(v) for v in input_shape) + (3,)
    else:
        input_shape = tuple(int(v) for v in input_shape)
    if input_shape[-1] != 3:
        raise ValueError(f"ResPECT-UNeXt expects 3 phases/channels, got input_shape={input_shape}")

    if stem_channels is None:
        stem_channels = int(base_filters) if base_filters is not None else int(STEM_CHANNELS)
    else:
        stem_channels = int(stem_channels)
    if stage_widths is None:
        stage_widths = tuple(int(v) for v in MODEL_WIDTHS)
    else:
        stage_widths = tuple(int(v) for v in stage_widths)
    if len(stage_widths) != 4:
        raise ValueError(f"Expected four stage widths, got {stage_widths}")
    bridge_channels = int(BRIDGE_CHANNELS if bridge_channels is None else bridge_channels)

    if prototypes is None:
        num_prototypes = int(PROTOTYPES_BRIDGE)
    elif isinstance(prototypes, (tuple, list)):
        num_prototypes = int(prototypes[-1])
    else:
        num_prototypes = int(prototypes)

    image = layers.Input(shape=input_shape, name="image")
    spacing = layers.Input(shape=(3,), name="spacing") if use_spacing_input else None

    stem, phase_code = PhaseDynamicsStem3D(stem_channels, code_dim=max(32, 2 * stem_channels), name="phase_stem")(image)

    ratio = 0.75
    local_ratio = 0.75
    e1 = EfficientNeXtBlock3D(stage_widths[0], stride=1, kernel=(3, 3, 1), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=False, use_se=False, name="enc1")(stem)
    e2 = EfficientNeXtBlock3D(stage_widths[1], stride=2, kernel=(3, 3, 1), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=False, use_se=False, name="enc2")(e1)
    e3 = EfficientNeXtBlock3D(stage_widths[2], stride=2, kernel=(3, 3, 3), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=True, use_se=True, name="enc3")(e2)
    if USE_STAGE_ATTN_RES and STAGE_ATTN_RES_USE_ENC3:
        e3_prev = downsample_project(e2, stage_widths[2], name="enc3_resprev")
        e3 = StageResidualAttention3D(stage_widths[2], context_scale=float(STAGE_ATTN_RES_CONTEXT_SCALE), mix_init=float(STAGE_ATTN_RES_MIX_INIT), name="enc3_resattn")([e3_prev, e3, phase_code])
    e4 = EfficientNeXtBlock3D(stage_widths[3], stride=2, kernel=(5, 5, 3), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=True, use_se=True, name="enc4")(e3)
    if USE_STAGE_ATTN_RES and STAGE_ATTN_RES_USE_ENC4:
        e4_prev = downsample_project(e3, stage_widths[3], name="enc4_resprev")
        e4 = StageResidualAttention3D(stage_widths[3], context_scale=float(STAGE_ATTN_RES_CONTEXT_SCALE), mix_init=float(STAGE_ATTN_RES_MIX_INIT), name="enc4_resattn")([e4_prev, e4, phase_code])

    bridge_in = EfficientNeXtBlock3D(bridge_channels, stride=2, kernel=(5, 5, 3), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=True, use_se=True, name="bridge_down")(e4)
    bridge_layer = ResPECTBridgeLite3D(
        bridge_channels,
        num_prototypes=num_prototypes,
        num_support_anchors=int(support_anchors),
        token_dim=min(64, bridge_channels),
        num_heads=max(1, int(token_heads)),
        ff_ratio=token_mlp_ratio,
        reference_spacing=reference_spacing,
        spacing_scale=16.0,
        bottleneck_ratio=ratio,
        local_ratio=local_ratio,
        name="respect_bridge",
    )
    if use_spacing_input:
        bridge, bridge_code, bridge_support_logits = bridge_layer([bridge_in, phase_code, spacing])
    else:
        bridge, bridge_code, bridge_support_logits = bridge_layer([bridge_in, phase_code])

    d4 = decoder_stage(bridge, e4, bridge_code, stage_widths[3], kernel=(5, 5, 3), use_start_conv=True, use_se=True, bottleneck_ratio=ratio, local_ratio=local_ratio, name="dec4")
    if USE_STAGE_ATTN_RES and STAGE_ATTN_RES_USE_DEC4:
        d4_prev = upsample_project(bridge, stage_widths[3], name="dec4_resprev")
        d4 = StageResidualAttention3D(stage_widths[3], context_scale=float(STAGE_ATTN_RES_CONTEXT_SCALE), mix_init=float(STAGE_ATTN_RES_MIX_INIT), name="dec4_resattn")([d4_prev, d4, bridge_code])
    d3 = decoder_stage(d4, e3, bridge_code, stage_widths[2], kernel=(3, 3, 3), use_start_conv=True, use_se=True, bottleneck_ratio=ratio, local_ratio=local_ratio, name="dec3")
    if USE_STAGE_ATTN_RES and STAGE_ATTN_RES_USE_DEC3:
        d3_prev = upsample_project(d4, stage_widths[2], name="dec3_resprev")
        d3 = StageResidualAttention3D(stage_widths[2], context_scale=float(STAGE_ATTN_RES_CONTEXT_SCALE), mix_init=float(STAGE_ATTN_RES_MIX_INIT), name="dec3_resattn")([d3_prev, d3, bridge_code])
    d2 = decoder_stage(d3, e2, bridge_code, stage_widths[1], kernel=(3, 3, 1), use_start_conv=False, use_se=False, bottleneck_ratio=ratio, local_ratio=local_ratio, name="dec2")
    if USE_STAGE_ATTN_RES and STAGE_ATTN_RES_USE_DEC2:
        d2_prev = upsample_project(d3, stage_widths[1], name="dec2_resprev")
        d2 = StageResidualAttention3D(stage_widths[1], context_scale=float(STAGE_ATTN_RES_DEC2_CONTEXT_SCALE), mix_init=float(STAGE_ATTN_RES_DEC2_MIX_INIT), name="dec2_resattn")([d2_prev, d2, bridge_code])
    d1 = decoder_stage(d2, e1, bridge_code, stage_widths[0], kernel=(3, 3, 1), use_start_conv=False, use_se=False, bottleneck_ratio=ratio, local_ratio=local_ratio, name="dec1")

    head = EfficientNeXtBlock3D(stage_widths[0], stride=1, kernel=(3, 3, 1), bottleneck_ratio=ratio, local_ratio=local_ratio, use_start_conv=False, use_se=False, name="head")(d1)
    logits = layers.Conv3D(num_classes, 1, padding="same", name="segmentation_logits")(head)

    if output_logits:
        segmentation = layers.Activation("linear", name="segmentation")(logits)
    elif num_classes == 1:
        segmentation = layers.Activation("sigmoid", name="segmentation")(logits)
    else:
        segmentation = layers.Softmax(axis=-1, name="segmentation")(logits)

    if deep_supervision or mixed_supervision or use_bridge_support_aux:
        outputs = {"segmentation": segmentation}
        if deep_supervision or mixed_supervision:
            aux2_logits = layers.Conv3D(num_classes, 1, padding="same", name="segmentation_aux2_logits")(d2)
            aux3_logits = layers.Conv3D(num_classes, 1, padding="same", name="segmentation_aux3_logits")(d3)
            if output_logits:
                outputs["segmentation_aux2"] = layers.Activation("linear", name="segmentation_aux2")(aux2_logits)
                outputs["segmentation_aux3"] = layers.Activation("linear", name="segmentation_aux3")(aux3_logits)
            elif num_classes == 1:
                outputs["segmentation_aux2"] = layers.Activation("sigmoid", name="segmentation_aux2")(aux2_logits)
                outputs["segmentation_aux3"] = layers.Activation("sigmoid", name="segmentation_aux3")(aux3_logits)
            else:
                outputs["segmentation_aux2"] = layers.Softmax(axis=-1, name="segmentation_aux2")(aux2_logits)
                outputs["segmentation_aux3"] = layers.Softmax(axis=-1, name="segmentation_aux3")(aux3_logits)
        if use_bridge_support_aux:
            outputs["lesion_support"] = layers.Activation("linear", name="lesion_support")(bridge_support_logits)
    else:
        outputs = segmentation

    model_inputs = {"image": image, "spacing": spacing} if use_spacing_input else image
    model = models.Model(inputs=model_inputs, outputs=outputs, name="ResPECT_UNeXt")
    model.respect_notes = {
        "phase_dynamics_stem": True,
        "mirrored_encoder_decoder": True,
        "factorized_deep_mobile_blocks": True,
        "dense_semantic_token_mixer": True,
        "respect_activation": True,
        "true_groupnorm_spatial": True,
        "restricted_support_semantic_bridge": True,
        "bridge_support_supervision": bool(use_bridge_support_aux),
    }
    return model

def save_respect_unext_simple_h5(filepath, weights_only=False, **build_kwargs):
    model = build_respect_unext_simple(**build_kwargs)
    if weights_only:
        model.save_weights(filepath)
    else:
        model.save(filepath)
    return model


def load_respect_unext_simple_h5(filepath, compile=False, **build_kwargs):
    model = build_respect_unext_simple(**build_kwargs)
    model.load_weights(filepath)
    if compile:
        return model
    return model


build_respect_unext_edge = build_respect_unext_simple

# Manuscript-friendly aliases. These do not change execution; they only make
# the paper-to-code mapping easier to follow for reviewers and co-authors.
ResPECTAct = respect_act_tf
ResPECTPhaseStem3D = PhaseDynamicsStem3D
ResPECTEncoderDecoderBlock3D = EfficientNeXtBlock3D
ResPECTSemanticBridge3D = ResPECTBridgeLite3D
ResPECTDecoderResidualAttention3D = StageResidualAttention3D


def build_respect_unext_best_training_model():
    """Build the manuscript reference ResPECT-UNeXt training graph."""
    return build_respect_unext_simple(**BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS)


def build_respect_unext_best_deployment_model():
    """Build the deployment graph used for final evaluation and manuscript reporting."""
    return build_respect_unext_simple(**BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS)


def respect_unext_reference_summary_dict():
    """Return a paper-aligned summary dictionary for the best ResPECT-UNeXt model."""
    model = build_respect_unext_best_deployment_model()
    return {
        "reference_name": "ResPECT-UNeXt manuscript reference architecture",
        "experiment_name": BEST_EXPERIMENT_NAME,
        "model_name": BEST_MODEL_NAME,
        "deployment_threshold": BEST_DEPLOYMENT_THRESHOLD,
        "parameter_count": int(model.count_params()),
        "input_shape": list(BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS["input_shape"]),
        "training_build_kwargs": BEST_RESPECT_UNEXT_V35_TRAINING_KWARGS,
        "deployment_build_kwargs": BEST_RESPECT_UNEXT_V35_DEPLOYMENT_KWARGS,
        "paper_to_code_map": PAPER_TO_CODE_MAP,
        "equation_to_code_map": EQUATION_TO_CODE_MAP,
        "manuscript_reference": MANUSCRIPT_REFERENCE_DOCUMENT,
        "notes": {
            "groupnorm_spatial_path": True,
            "respect_activation": True,
            "decoder_residual_attention": ["dec4", "dec3"],
            "bridge_prototypes": int(PROTOTYPES_BRIDGE),
        },
    }


def write_respect_unext_reference_summary(
    text_path: str | Path | None = None,
    json_path: str | Path | None = None,
):
    """Write a reproducible text and JSON summary beside this module by default."""
    module_dir = Path(__file__).resolve().parent
    text_path = module_dir / "respect_unext_best_model_summary.txt" if text_path is None else Path(text_path)
    json_path = module_dir / "respect_unext_best_model_summary.json" if json_path is None else Path(json_path)

    model = build_respect_unext_best_deployment_model()
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(respect_unext_reference_summary_dict(), indent=2), encoding="utf-8")
    return text_path, json_path


if __name__ == "__main__":
    txt_path, js_path = write_respect_unext_reference_summary()
    print(f"saved summary text: {txt_path}")
    print(f"saved summary json: {js_path}")
