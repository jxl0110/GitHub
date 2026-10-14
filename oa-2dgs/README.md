# VA-2DGS: Visibility-Aware 2D Gaussian Splatting

Plant reconstruction code adapted from [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).
The directory name `oa-2dgs` preserves the local project name. This is a source snapshot of the plant-specific implementation, not the upstream official 2DGS repository.

## Main changes

- Foreground-mask-guided optimization: `weighted_loss.py` and `train.py`.
- Multi-view depth-consistency visibility estimation: `occlusion_aware.py`.
- Visibility-adaptive densification and conditional pruning: `scene/gaussian_model.py`.
- Alpha/silhouette supervision and final multi-view foreground pruning: `train.py`.

Adaptive gradient threshold: `tau_i = tau_g * (1 + (1 - v_i) * (beta - 1))`.
Low visibility raises the threshold for clone/split operations; it does not directly fill missing geometry.

## Environment

An NVIDIA GPU, compatible CUDA toolkit and C++ compiler are required to build the native extensions. The supplied `environment.yml` records the inherited Python 3.8 / PyTorch 2.0 environment. Match CUDA and compiler versions to your GPU installation.

```powershell
conda env create -f environment.yml
conda activate surfel_splatting
python -m pip install pytorch-msssim tensorboard
```

Both CUDA dependencies and the rasterizer's GLM headers are included as source under `submodules/`. They are vendored folders in this upload; recursive Git submodule checkout is not required. Build artifacts and precompiled binaries are excluded.

`pytorch-msssim` is needed to enable the masked SSIM loss. Without it, the original implementation falls back to a zero SSIM-loss term. TensorBoard logging is optional.

## Input layout

```text
scene/
  images/          # Undistorted RGB images
  masks/           # Matching grayscale masks: foreground white, background black
  sparse/0/        # COLMAP cameras.bin, images.bin, points3D.bin (or supported text files)
```

For example, image `0001.jpg` must have mask `0001.png`. Use the same geometry and resolution convention for images, masks and camera parameters. Decide consistently whether the pot/support belongs to foreground. Input data, masks and model weights are not distributed here. Prepare masks externally; BiRefNet inference is not bundled.

## Training

Run from this `oa-2dgs` directory. Replace the example paths with your own paths.

```powershell
# Current implementation without the plant-specific switches
python train.py -s 'D:/datasets/plant_scene' -m 'D:/runs/baseline' --eval --iterations 30000

# Foreground-mask configuration
python train.py -s 'D:/datasets/plant_scene' -m 'D:/runs/mask' --eval --iterations 30000 --use_mask

# VA-2DGS configuration
python train.py -s 'D:/datasets/plant_scene' -m 'D:/runs/va2dgs' --eval --iterations 30000 --use_mask --use_occlusion
```

Current defaults in `train.py`: visibility control starts at iteration 7000; boost 1.5; two source views; source-angle range 20–45 degrees; relative depth-consistency threshold 0.05; alpha weight 0.1. Other scheduling parameters are in `arguments/__init__.py`.

`--use_occlusion` alone does not guarantee an occlusion-only ablation: without foreground masks the training branch falls back to standard densification. Use both switches for the full method. Treat the no-switch run as this snapshot's baseline configuration, not proof of byte-for-byte equivalence to upstream 2DGS.

## Rendering and mesh export

```powershell
python render.py -m 'D:/runs/va2dgs' --iteration 30000
python metrics.py -m 'D:/runs/va2dgs'
```

`render.py` exports images and meshes by default. `--skip_mesh` disables mesh export. The optional `--use_fg_mask` flag replaces the rendered background with the reference-image background; record that setting separately and do not treat composited images as unmodified full-image rendering results.

The root utility scripts include local path assumptions. Inspect and configure them before using batch execution. Plant trait extraction scripts, datasets and published numerical tables are outside this source folder.

## Validation and reproducibility

This release was checked for Python syntax, required source-file presence and absence of datasets, weights, logs and compiled binaries. A new CUDA build or GPU training run has not been performed for this upload. This local snapshot is not guaranteed to reproduce every historical experiment without the matching configuration and data.

## Attribution and license

Based on Huang et al., *2D Gaussian Splatting for Geometrically Accurate Radiance Fields* (2024), and the original Gaussian Splatting ecosystem. See `README_UPSTREAM.md` for the upstream documentation and references. Upstream image assets are omitted from this code-only upload, so their relative image links in that archived README are unavailable.

Retained licenses:
- `LICENSE.md` (Gaussian-Splatting research/non-commercial terms).
- `submodules/diff-surfel-rasterization/LICENSE.md`.
- `submodules/simple-knn/LICENSE.md`.
- GLM and other third-party source notices/licenses in the vendored directories.

The upstream license and copyright notices remain applicable. This upload does not replace them with MIT or grant commercial permission.
