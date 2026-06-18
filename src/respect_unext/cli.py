"""Command line inference for ResPECT-UNeXt."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import InferenceConfig
from .inference import ResPECTUNeXtSegmenter
from .preprocessing import TriphasicPreprocessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ResPECT-UNeXt inference on triphasic NIfTI volumes.")
    parser.add_argument("--p0", required=True, help="Pre contrast NIfTI volume.")
    parser.add_argument("--p1", required=True, help="Early post contrast NIfTI volume.")
    parser.add_argument("--p2", required=True, help="Late post contrast NIfTI volume.")
    parser.add_argument("--weights", required=True, help="Keras weights file.")
    parser.add_argument("--out-mask", required=True, help="Output binary mask NIfTI path.")
    parser.add_argument("--out-prob", default=None, help="Optional output probability NIfTI path.")
    parser.add_argument("--threshold", type=float, default=0.76, help="Probability threshold.")
    parser.add_argument("--postprocess", default="largest_component", help="identity, largest_component, or conservative.")
    parser.add_argument("--no-axis-permutation", action="store_true", help="Disable default BreastDCEDL axis permutation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError("nibabel is required for CLI inference. Install with `pip install nibabel`.") from exc

    from .architecture import build_respect_unext_best_deployment_model

    axis = None if args.no_axis_permutation else (1, 2, 0)
    preprocessor = TriphasicPreprocessor(axis_permutation=axis)
    volume, affine = preprocessor.load_nifti_triplet([args.p0, args.p1, args.p2])

    model = build_respect_unext_best_deployment_model()
    model.load_weights(args.weights)
    config = InferenceConfig(threshold=args.threshold, postprocess_mode=args.postprocess, axis_permutation=axis)
    segmenter = ResPECTUNeXtSegmenter(model, config=config)
    probability, mask = segmenter.predict_array(volume)

    out_mask = Path(args.out_mask)
    out_mask.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), str(out_mask))
    if args.out_prob is not None:
        out_prob = Path(args.out_prob)
        out_prob.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(probability.astype(np.float32), affine), str(out_prob))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
