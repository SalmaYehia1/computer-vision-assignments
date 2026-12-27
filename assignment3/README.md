# Assignment 3 — What Is Around Me? Stereo 3D Reconstruction

Code in [`code/`](code) · results in [`results/`](results) · [Setup instructions](INSTRUCTIONS.md)

From a calibrated stereo camera on a car (Virtual KITTI 2 and KITTI), we build a 3D point cloud of the scene.

## Part 1: Two-view geometry (`geometry.py`)
- Camera **projection**, the **fundamental matrix** from calibration, and linear **triangulation**.
- Verified on 20 points: reprojection and 3D errors at machine precision (~1e-13), with plots of epipolar lines
  and of how triangulation degrades with pixel noise.

## Part 2: Stereo matching (`stereo.py`)
- **SSD block matching** along the epipolar line to get a disparity map.
- **Left–right consistency check** to remove unreliable pixels (occlusions, textureless regions).

| Window | Raw MAE (px) | Filtered MAE (px) | Coverage after filter |
|---|---|---|---|
| 5×5 | 4.02 | 1.91 | 82.5% |
| 9×9 | 2.84 | 1.51 | 88.9% |
| **15×15** | 2.34 | **1.47** | **92.5%** |

Larger windows are smoother and more reliable, at the cost of blurring depth edges.

## Part 3: Reconstruction (`reconstruction.py`)
- **Disparity → 3D points** using the camera intrinsics and baseline.
- **Camera → world** transforms along the car's trajectory, merged into one point cloud shown in an
  interactive HTML viewer.

## Bonus
**ZNCC** (zero-mean normalized cross-correlation) matching cost, which is robust to brightness differences
between the two cameras.
