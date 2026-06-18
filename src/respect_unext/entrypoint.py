"""Command entrypoint with lazy TensorFlow imports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def command_info(_args: argparse.Namespace) -> int:
    from .config import InferenceConfig, ModelConfig
    from .selfcheck import tensorflow_available

    model = ModelConfig()
    inference = InferenceConfig()
    payload = {
        "model": {
            "input_shape": model.input_shape,
            "phase_order": ["P0 pre contrast", "P1 early post contrast", "P2 late post contrast"],
            "stage_widths": model.stage_widths,
            "bridge_channels": model.bridge_channels,
            "prototypes": model.prototypes,
            "token_heads": model.token_heads,
            "token_mlp_ratio": model.token_mlp_ratio,
        },
        "inference_defaults": {
            "window_size": inference.window_size,
            "overlap": inference.overlap,
            "threshold": inference.threshold,
            "postprocess_mode": inference.postprocess_mode,
        },
        "tensorflow_available": tensorflow_available(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def command_self_test(_args: argparse.Namespace) -> int:
    from .selfcheck import run_lightweight_self_test, tensorflow_available

    run_lightweight_self_test()
    print("ResPECT-UNeXt lightweight self-test passed.")
    if not tensorflow_available():
        print("TensorFlow not installed; model build skipped.")
    return 0


def command_summary(args: argparse.Namespace) -> int:
    from .selfcheck import tensorflow_available

    if not tensorflow_available():
        print("TensorFlow is required for model summary.", file=sys.stderr)
        return 2
    from .architecture import write_respect_unext_reference_summary

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text_path, json_path = write_respect_unext_reference_summary(
        text_path=out_dir / "respect_unext_model_summary.txt",
        json_path=out_dir / "respect_unext_model_summary.json",
    )
    print(text_path)
    print(json_path)
    return 0


def command_infer(args: argparse.Namespace) -> int:
    from .selfcheck import tensorflow_available

    if not tensorflow_available():
        print("TensorFlow is required for inference.", file=sys.stderr)
        return 2
    from .cli import main as infer_main

    forwarded = [
        "--p0",
        args.p0,
        "--p1",
        args.p1,
        "--p2",
        args.p2,
        "--weights",
        args.weights,
        "--out-mask",
        args.out_mask,
        "--threshold",
        str(args.threshold),
        "--postprocess",
        args.postprocess,
    ]
    if args.out_prob:
        forwarded.extend(["--out-prob", args.out_prob])
    if args.no_axis_permutation:
        forwarded.append("--no-axis-permutation")
    return infer_main(forwarded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ResPECT-UNeXt repository entrypoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="Print model and inference defaults.")
    info.set_defaults(func=command_info)

    self_test = subparsers.add_parser("self-test", help="Run lightweight checks.")
    self_test.set_defaults(func=command_self_test)

    summary = subparsers.add_parser("summary", help="Export a Keras model summary. Requires TensorFlow.")
    summary.add_argument("--out-dir", default="outputs", help="Directory for summary text and JSON files.")
    summary.set_defaults(func=command_summary)

    infer = subparsers.add_parser("infer", help="Run triphasic NIfTI inference. Requires TensorFlow.")
    infer.add_argument("--p0", required=True, help="Pre contrast NIfTI volume.")
    infer.add_argument("--p1", required=True, help="Early post contrast NIfTI volume.")
    infer.add_argument("--p2", required=True, help="Late post contrast NIfTI volume.")
    infer.add_argument("--weights", required=True, help="Keras weights file.")
    infer.add_argument("--out-mask", required=True, help="Output binary mask NIfTI path.")
    infer.add_argument("--out-prob", default=None, help="Optional output probability NIfTI path.")
    infer.add_argument("--threshold", type=float, default=0.76, help="Probability threshold.")
    infer.add_argument("--postprocess", default="largest_component", help="identity, largest_component, or conservative.")
    infer.add_argument("--no-axis-permutation", action="store_true", help="Disable default BreastDCEDL axis permutation.")
    infer.set_defaults(func=command_infer)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
