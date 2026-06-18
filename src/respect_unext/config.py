"""Configuration objects for model construction and deployment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(frozen=True)
class PhaseNames:
    """Names of the three DCE MRI phases expected by ResPECT-UNeXt."""

    p0: str = "pre_contrast"
    p1: str = "early_post_contrast"
    p2: str = "late_post_contrast"


@dataclass(frozen=True)
class ModelConfig:
    """ResPECT-UNeXt model configuration."""

    input_shape: tuple[int, int, int, int] = (160, 160, 32, 3)
    stem_channels: int = 12
    stage_widths: tuple[int, int, int, int] = (12, 24, 44, 60)
    bridge_channels: int = 88
    prototypes: int = 8
    support_anchors: int = 1
    token_heads: int = 1
    token_mlp_ratio: float = 2.0
    use_spacing_input: bool = False
    output_logits: bool = True
    deep_supervision: bool = False
    use_bridge_support_aux: bool = False

    def build_kwargs(self) -> dict[str, Any]:
        return {
            "input_shape": self.input_shape,
            "base_filters": self.stem_channels,
            "stage_widths": self.stage_widths,
            "bridge_channels": self.bridge_channels,
            "prototypes": self.prototypes,
            "support_anchors": self.support_anchors,
            "token_heads": self.token_heads,
            "token_mlp_ratio": self.token_mlp_ratio,
            "use_spacing_input": self.use_spacing_input,
            "deep_supervision": self.deep_supervision,
            "use_bridge_support_aux": self.use_bridge_support_aux,
            "output_logits": self.output_logits,
        }


@dataclass(frozen=True)
class InferenceConfig:
    """Inference and deployment settings for lesion centered volumes."""

    window_size: tuple[int, int, int] = (160, 160, 32)
    overlap: float = 0.25
    threshold: float = 0.76
    postprocess_mode: str = "largest_component"
    logits: bool = True
    axis_permutation: tuple[int, int, int] | None = (1, 2, 0)
    normalize_nonzero: bool = True
    clip_range: tuple[float, float] = (-5.0, 5.0)
    min_component_voxels: int = 16
    secondary_component_peak_threshold: float = 0.90
    secondary_component_mean_threshold: float = 0.65
    secondary_component_highconf_voxels: int = 4

    @classmethod
    def from_json(cls, path: str | Path) -> "InferenceConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
