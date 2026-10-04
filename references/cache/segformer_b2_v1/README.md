# Frozen SegFormer-B2 reference mask cache

This directory contains 200 model-derived reference masks: 100 Ouyang Xun regular-script references and 100 Wang Xizhi running-script references. Each `.npz` contains six binary channels (`vec1`–`vec5`, `keypoint`) at 512 × 512 resolution. These predictions are not human-annotated segmentation ground truth.

## Source and attribution

- Source dataset / provider: [Calli-Tongji / CalliTongji](https://www.modelscope.cn/datasets/CalliTongji/Calli-Tongji_A_Dataset_of_Historical_Calligraphy_Styles).
- Source license: [Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Retain source attribution and use these derived masks for noncommercial purposes under the same license.
- Source archive SHA-256: `bae995df68a3469fe486939dd42b209145ab56d10f580990380e25dcf9e2fbe9`.
- Per-reference provenance, source category, source member and review information: [`../../calli_tongji_beta_manifest.csv`](../../calli_tongji_beta_manifest.csv).
- Changes from source: the source character images were processed by the frozen `segformer-b2-v1` parser to generate six-channel binary masks. Original images are obtained separately from the source dataset.
- Parser checkpoint SHA-256: `64df27aafc0eeecc07c0ac52c6ff00eef6b290ae7baf964cd5cf786262f395ce`.

`index.json` retains the original generation metadata, including absolute checkpoint/config paths on the generation server. Cache paths are relative to this directory and work after cloning. The local checkpoint is `checkpoints/segformer_b2_v1/best.pt` (Git LFS); the local config is `configs/segformer_b2_v1_delivery.yaml`.

The frozen cache was added to Git on 2026-10-04 at the project maintainer's request. Its total size is approximately 2 MB, so it is stored in ordinary Git. Reproduction instructions are in [`../../../docs/calli_tongji_beta_reference_library.md`](../../../docs/calli_tongji_beta_reference_library.md).
