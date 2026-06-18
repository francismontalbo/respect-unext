# Model Card

## Model

ResPECT-UNeXt is a lightweight 3D segmentation model for lesion-centered breast DCE-MRI crops.

## Input

`160 x 160 x 32 x 3` float32 tensor in `P0, P1, P2` order.

- `P0`: pre contrast
- `P1`: early post contrast
- `P2`: late post contrast

## Output

One `160 x 160 x 32 x 1` tumor logit map. Inference utilities convert logits to probabilities, threshold the result, and apply optional component filtering.

## Intended use

Research use for tumor mask recovery inside a supplied lesion crop.

## Limits

- No full breast lesion search.
- No clinical diagnosis.
- Duke-style use evaluates box localization only when voxel masks are unavailable.

