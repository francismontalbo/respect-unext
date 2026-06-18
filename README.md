# ResPECT-UNeXt

<p align="center">
  <img src="docs/assets/readme_banner.svg" alt="ResPECT-UNeXt overview banner" width="100%">
</p>

ResPECT-UNeXt is a TensorFlow/Keras implementation of a lightweight 3D network for lesion-centered breast dynamic contrast-enhanced MRI (DCE-MRI) tumor segmentation.

The package is organized for three common uses:

1. Build the manuscript reference architecture.
2. Run inference on triphasic lesion crops.
3. Reproduce the deployment pathway when paired with the retained weights, split files, and deployment records from the study.

This repository supports segmentation inside an already supplied lesion-focused crop. It does not perform full-breast lesion detection, crop generation, diagnosis, or clinical decision making.

## Visual Overview

The architecture protects triphasic enhancement evidence early, forms a compact lesion-support estimate at the bridge, transports context around that support, and returns the refined signal to the decoder for dense mask recovery.

<p align="center">
  <img src="docs/assets/architecture_flow.svg" alt="ResPECT-UNeXt architecture flow" width="100%">
</p>

The deployment utilities follow the same high-level inference path used for lesion-centered MinCrop volumes.

<p align="center">
  <img src="docs/assets/deployment_pathway.svg" alt="ResPECT-UNeXt deployment pathway" width="100%">
</p>

The reference model is designed to keep the 3D model compact while preserving strong internal overlap performance under the shared benchmark protocol.

<p align="center">
  <img src="docs/assets/performance_efficiency.svg" alt="ResPECT-UNeXt accuracy and parameter count comparison" width="100%">
</p>

## Model Summary

The reference model expects one triphasic DCE-MRI crop:

| Item | Value |
| --- | --- |
| Input tensor | `160 x 160 x 32 x 3` |
| Phase order | `P0, P1, P2` |
| `P0` | Pre-contrast baseline volume |
| `P1` | Early post-contrast volume |
| `P2` | Late post-contrast volume |
| Output | `160 x 160 x 32 x 1` tumor logit map |
| Default threshold | `0.76` |
| Default post-processing | Largest connected component |

Reference architecture settings:

| Setting | Value |
| --- | --- |
| Stage widths | `12, 24, 44, 60` |
| Stem channels | `12` |
| Bridge width | `88` |
| Prototypes | `8` |
| Token dimension | `64` |
| Token heads | `1` |
| Token MLP ratio | `2.0` |
| Deployment parameters | `0.975 M` |
| Deployment conv GFLOPs | `0.877` per `160 x 160 x 32` volume |

The main neural modules are:

- `ResPECTAct`, the response-conditioned activation.
- `PhaseDynamicsStem3D`, which encodes triphasic enhancement before major downsampling.
- `EfficientNeXtBlock3D`, the compact local feature block used in the encoder, decoder, bridge downsampling, and head.
- `ResPECTBridgeLite3D`, the ResPE-CCTT semantic bridge.
- `StageResidualAttention3D`, the residual decoder guidance module used at `dec4` and `dec3` in the reference configuration.

## Repository Layout

```text
respect-unext/
  configs/
    deployment.example.json
    respect_unext_v35.json
  docs/
    model_card.md
    reproducibility.md
  examples/
    infer_volume.py
  scripts/
    export_model_summary.py
  src/
    respect_unext/
      nn/
        activations.py
        phase_dynamics.py
        efficientnext.py
        semantic_bridge.py
        decoder.py
        builders.py
        layers.py
        normalization.py
      architecture.py
      builders.py
      config.py
      inference.py
      losses.py
      metrics.py
      postprocessing.py
      preprocessing.py
      cli.py
      entrypoint.py
  tests/
    test_lightweight_utils.py
  main.py
  pyproject.toml
  requirements.txt
  requirements-dev.txt
```

The `src/respect_unext/nn/` folder contains the implementation of the neural network. The top-level modules such as `respect_unext.architecture`, `respect_unext.builders`, and `respect_unext.activations` remain as compatibility exports.

## Open the Correct Repository in VS Code

This repository should be opened from its own folder, not from the parent manuscript workspace.

```powershell
cd D:\breast_paper_2026\repo_upload\respect-unext
code respect-unext.code-workspace
```

The folder contains its own `.git` directory and remote:

```bash
git remote -v
```

Expected remote:

```text
origin  https://github.com/francismontalbo/respect-unext.git
```

If VS Code still opens the parent workspace, close that window and open `respect-unext.code-workspace` directly.

## Installation

### Option 1. Editable Install for Development

```bash
git clone https://github.com/francismontalbo/respect-unext.git
cd respect-unext
python -m pip install --upgrade pip
python -m pip install -e .
```

### Option 2. Standard Local Install

```bash
python -m pip install .
```

### Option 3. Requirements File

Use this when your environment installs dependencies separately from package metadata.

```bash
python -m pip install -r requirements.txt
```

### Development Tools

```bash
python -m pip install -r requirements-dev.txt
```

The package metadata lives in `pyproject.toml`, which makes the project compatible with modern Python build tools and PyPI-style packaging.

## Requirements

Runtime dependencies:

- Python `>=3.9`
- TensorFlow `>=2.11`
- NumPy
- SciPy
- nibabel
- PyYAML
- tqdm

TensorFlow is required for model construction, model summary, and inference. Lightweight checks can run without TensorFlow.

## Quick Checks

Run these after installation:

```bash
python main.py info
python main.py self-test
```

`info` prints the reference model and inference defaults. `self-test` checks preprocessing, post-processing, metrics, and package utilities. If TensorFlow is not installed, the self-test skips model construction and reports that clearly.

You can also run:

```bash
respect-unext info
respect-unext self-test
```

## Build the Reference Model

```python
from respect_unext import build_respect_unext_best_deployment_model

model = build_respect_unext_best_deployment_model()
model.summary()
```

For the training graph with auxiliary outputs:

```python
from respect_unext import build_respect_unext_best_training_model

model = build_respect_unext_best_training_model()
```

The deployment graph outputs only the final segmentation logits. The training graph can include auxiliary decoder outputs and the bridge support output, matching the training-only supervision described in the manuscript.

## Export a Model Summary

```bash
respect-unext summary --out-dir outputs/model_summary
```

Equivalent root command:

```bash
python main.py summary --out-dir outputs/model_summary
```

This writes:

- `respect_unext_model_summary.txt`
- `respect_unext_model_summary.json`

TensorFlow must be installed for this command.

## Input Preparation

ResPECT-UNeXt expects three aligned 3D volumes in this order:

1. `P0`: pre-contrast.
2. `P1`: early post-contrast.
3. `P2`: late post-contrast.

The preprocessing utility applies the manuscript deployment preparation:

- fixed axis permutation `(1, 2, 0)` by default for BreastDCEDL MinCrop NIfTI layout,
- nonzero-voxel z-score normalization for each phase,
- clipping to `[-5, 5]`,
- stacking as `H x W x D x 3`.

The default expected spatial shape is `160 x 160 x 32`. If your arrays already use `H x W x D` order, disable the axis permutation.

```python
from respect_unext.preprocessing import TriphasicPreprocessor

preprocessor = TriphasicPreprocessor(axis_permutation=None)
volume = preprocessor.prepare_arrays(p0, p1, p2)
```

If an input crop has a different spatial shape, crop or pad it before model inference:

```python
from respect_unext.preprocessing import center_crop_or_pad

p0 = center_crop_or_pad(p0, (160, 160, 32))
p1 = center_crop_or_pad(p1, (160, 160, 32))
p2 = center_crop_or_pad(p2, (160, 160, 32))
```

## Array Inference

```python
import numpy as np

from respect_unext import InferenceConfig, ResPECTUNeXtSegmenter
from respect_unext import build_respect_unext_best_deployment_model

volume = np.zeros((160, 160, 32, 3), dtype=np.float32)

model = build_respect_unext_best_deployment_model()
model.load_weights("path/to/respect_unext.weights.h5")

config = InferenceConfig(
    threshold=0.76,
    postprocess_mode="largest_component",
)

segmenter = ResPECTUNeXtSegmenter(model, config)
probability, mask = segmenter.predict_array(volume)
```

`probability` is a float32 probability map with shape `160 x 160 x 32`. `mask` is a uint8 binary mask after thresholding and post-processing.

## NIfTI Inference

Use the installed console command:

```bash
respect-unext-infer \
  --p0 case_P0.nii.gz \
  --p1 case_P1.nii.gz \
  --p2 case_P2.nii.gz \
  --weights path/to/respect_unext.weights.h5 \
  --out-mask outputs/case_mask.nii.gz \
  --out-prob outputs/case_probability.nii.gz
```

Equivalent command through the root entrypoint:

```bash
python main.py infer \
  --p0 case_P0.nii.gz \
  --p1 case_P1.nii.gz \
  --p2 case_P2.nii.gz \
  --weights path/to/respect_unext.weights.h5 \
  --out-mask outputs/case_mask.nii.gz \
  --out-prob outputs/case_probability.nii.gz
```

For inputs already stored as `H x W x D`, add:

```bash
--no-axis-permutation
```

Available post-processing modes:

| Mode | Behavior |
| --- | --- |
| `identity` | Keep all thresholded foreground voxels. |
| `largest_component` | Keep only the largest 3D connected foreground component. |
| `conservative` | Keep the largest component and high-confidence secondary components that pass the configured size and probability checks. |

The default mode is `largest_component`.

## Configuration Files

`configs/respect_unext_v35.json` stores the reference architecture settings.

`configs/deployment.example.json` shows the expected structure for a deployment record. Use a deployment record to keep the selected threshold, post-processing rule, checkpoint or weights path, and finite-case handling tied to a reported evaluation.

Python configuration objects are available from `respect_unext.config`:

```python
from respect_unext.config import InferenceConfig, ModelConfig

model_config = ModelConfig()
inference_config = InferenceConfig()

print(model_config.stage_widths)
print(inference_config.threshold)
```

## Metrics and Post-processing Utilities

The package includes metric utilities for segmentation and box localization:

```python
from respect_unext.metrics import segmentation_metrics, box_metrics_from_masks

metrics = segmentation_metrics(y_true, y_pred, probability=probability)
box_metrics = box_metrics_from_masks(y_true, y_pred)
```

Available segmentation metrics include Dice, IoU, precision, recall, true negative rate, relative absolute volume difference, Brier score, ASSD, and HD95. Surface distances return `NaN` when either surface is empty, matching the finite-case handling used by the utility.

Post-processing utilities are available from `respect_unext.postprocessing`:

```python
from respect_unext.postprocessing import PostProcessConfig, apply_postprocessing

config = PostProcessConfig(threshold=0.76, mode="largest_component")
mask = apply_postprocessing(probability, config)
```

## Losses

The package exposes the dense losses used by the reference implementation:

```python
from respect_unext.losses import (
    balanced_bce_loss,
    boundary_loss,
    dense_segmentation_loss,
    dice_loss,
    tversky_loss,
)
```

These functions are provided for users who want to build training scripts around the architecture. This repository does not include the full manuscript training pipeline or the retained manuscript weights.

## Reproducing Manuscript-Style Evaluation

To reproduce manuscript-style evaluation, keep the following records together:

1. Public dataset version and registry file.
2. Fixed train, validation, and test split files.
3. Excluded-case audit.
4. Model configuration.
5. Trained weights or checkpoint.
6. Selected threshold and post-processing rule.
7. Per-case prediction records.
8. Per-case metric tables.
9. Python, TensorFlow, NumPy, SciPy, and nibabel versions.

This repository provides the architecture, inference utilities, preprocessing utilities, post-processing utilities, metrics, and package structure. Exact manuscript score reproduction also requires the retained weights and evaluation records from the study.

## Building a Wheel

```bash
python -m pip install -r requirements-dev.txt
python -m build
```

The resulting files appear in `dist/`.

To check package metadata before release:

```bash
python -m twine check dist/*
```

## Running Tests

```bash
python -m pytest
```

The test suite currently focuses on lightweight utilities that can run without TensorFlow. The GitHub Actions workflow installs the package without heavy TensorFlow dependencies for these checks and builds a wheel to validate package metadata.

## Development Notes

Recommended local workflow:

```bash
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python main.py self-test
python -m pytest
python -m build
```

Before committing:

```bash
git status
python main.py info
python main.py self-test
```

The `.gitignore` excludes weights, NIfTI files, local data folders, build artifacts, and Python caches. Do not commit patient data, trained weights, or private result records unless they are explicitly approved for public release.

## Troubleshooting

### VS Code Opens the Parent Folder

Open the workspace file directly:

```powershell
code D:\breast_paper_2026\repo_upload\respect-unext\respect-unext.code-workspace
```

Then confirm the Git root:

```bash
git rev-parse --show-toplevel
```

Expected output:

```text
D:/breast_paper_2026/repo_upload/respect-unext
```

### TensorFlow Is Missing

Install the package normally:

```bash
python -m pip install -e .
```

or install TensorFlow directly:

```bash
python -m pip install "tensorflow>=2.11"
```

Use a TensorFlow build that matches your operating system, Python version, CUDA version, and GPU driver.

### Input Shape Error

The model expects `160 x 160 x 32 x 3`. Check:

```python
print(volume.shape)
```

If your spatial shape differs, crop or pad to `(160, 160, 32)`.

### Phase Order Error

The expected order is `P0, P1, P2`. Do not pass the early or late post-contrast volume in place of the pre-contrast volume.

### Axis Layout Error

The default NIfTI loader applies `(1, 2, 0)`. If your data already uses `H x W x D`, run inference with:

```bash
--no-axis-permutation
```

## Scope and Safety

ResPECT-UNeXt is a research implementation for lesion-centered segmentation experiments. It should not be used for diagnosis, treatment planning, clinical triage, or autonomous medical decisions. Any clinical or workflow use would require separate validation, prospective testing, regulatory review, and institutional approval.

## Citation

Please cite the ResPECT-UNeXt manuscript and the public datasets used in your experiment.

```bibtex
@software{montalbo_respect_unext_2026,
  title = {ResPECT-UNeXt},
  author = {Montalbo, Francis},
  year = {2026},
  url = {https://github.com/francismontalbo/respect-unext}
}
```

## License

This project is released under the MIT License. See `LICENSE` for details.
