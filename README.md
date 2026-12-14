# VA-2DGS | Visibility-Aware 2D Gaussian Splatting

[Training and rendering](va-2dgs/README.md) · [Reproduce the examples](experiments/README.md)

The examples below cover two paired reconstructions and one segmented leaf. Each example contains measured XYZ coordinates, an archived figure, and Python code to recompute its measurements. The numbers apply only to the specimens shown.

## Method

![Figure 1. Acquisition, segmentation, reconstruction and evaluation](experiments/method/fig1.png)

[Visibility estimation](va-2dgs/occlusion_aware.py) uses the two highest valid votes when available. The [training entry point](va-2dgs/train.py) sets the relative depth threshold to 0.05. The [density control implementation](va-2dgs/scene/gaussian_model.py) applies the extra pruning conditions within the foreground.

![Figure 7. Visibility-aware density control](experiments/method/fig7.png)

## Matched-count coverage

[Data and analysis](experiments/coverage) · [Reproduction guide](experiments/README.md#coverage)

![Reference-to-center distances for broccoli and rice](experiments/coverage/response_figure_R2-4.png)

## Leaf measurement

[Coordinates and analysis](experiments/leaf_pca) · [Reproduction guide](experiments/README.md#leaf-measurement)

![Cabbage leaf and projected footprint](experiments/leaf_pca/response_figure_R2-5.png)
