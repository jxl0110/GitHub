# Reproducing the specimen examples

Run from the repository root with Python, NumPy, SciPy and Matplotlib. These CPU scripts start from archived coordinates. They do not run training or registration. Use standard Python with assertions enabled. Tested with Python 3.8, NumPy 1.24.3, SciPy 1.10.1 and Matplotlib 3.7.5.

```sh
python -m pip install numpy scipy matplotlib
python experiments/coverage/reproduce.py
python experiments/leaf_pca/reproduce.py
```

Both scripts write into their own generated/ directory. The response_figure PNGs are the archived images. Font metrics and PCA axis signs can change the appearance of new plots. The scripts check numerical agreement.

## Coverage

[Analysis](coverage/reproduce.py) · [Reference values and region bounds](coverage/broccoli_rice_coverage_plot_stats.json)

| Specimen | Centers per method | Region | 2DGS+Mask (mm) | VA-2DGS (mm) |
|---|---:|---|---:|---:|
| Broccoli 5 (XLH) | 109,390 | Whole retained scan | 3.53 | 3.04 |
| Broccoli 5 | 109,390 | Local | 3.42 | 3.10 |
| Rice 5 (SD) | 56,507 | Whole retained scan | 23.05 | 22.14 |
| Rice 5 | 56,507 | Local | 21.23 | 20.68 |

Each NPZ preserves the source PLY vertex order and float32 XYZ values. The keys are q (HyperScan reference), M (2DGS+Mask) and D (VA-2DGS). Other vertex attributes are omitted. Each geometry JSON stores the original PLY hashes, saved center counts, coordinate transforms, ROI threshold and archived scores. Machine-specific paths and command strings were removed. The PLY hashes identify the original files. SHA256SUMS covers the distributed inputs and figures.

The evaluation applies the recorded transform to the centers, projects both clouds into the scan basis, and keeps points above 15 mm. The matched comparison samples the larger set without replacement with seeds 0, 1 and 2. The smaller set is unchanged. These are sampling seeds for one trained pair per specimen. The figure uses the mean nearest-center distance for each reference point across these draws. Smaller distances indicate closer coverage. Colors saturate at 6 mm for broccoli and 40 mm for rice. The regional means use unclipped distances.

The script also checks native and 25,000-center scores against each seed record. Accuracy is the mean center-to-reference distance, coverage is the reverse distance, and CD averages these two unsquared distances. All distances are in millimeters.

## Leaf measurement

[Analysis](leaf_pca/reproduce.py) · [Source record](leaf_pca/source.json)

Cabbage specimen 01, segmented leaf 1. The xyz array contains 503,469 points in millimeters. The script fits the PCA basis using 500,000 evenly spaced indices, projects all points and trims the outer 0.1% at each end of both axes. It closes the occupied grid, retains the largest connected component and fills holes. Grid spans give length and width. Occupied area gives the single-sided planar footprint.

| Length | Width | Projected area |
|---:|---:|---:|
| 11.30 cm | 5.19 cm | 29.60 cm² |

The two analysis scripts adapt the archived geometry, trait and plotting routines to portable coordinate files. This release contains specimen-level measurements only.
