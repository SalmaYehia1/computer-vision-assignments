# Assignment 2 — Where Am I? Visual Odometry from Aerial Images

Code in [`alexandria_flights/code/`](alexandria_flights/code) · results in [`alexandria_flights/results/`](alexandria_flights/results) · [Setup instructions](alexandria_flights/INSTRUCTIONS.md)

A drone flies over Alexandria and we estimate where it is from its camera images alone, on three synthetic
flights with ground truth (*corniche*, *loop*, *lost at sea*) and one real flight (*VPAIR*).

## Part 1: Features
Harris corner detection, patch descriptors with **orientation normalization**, and descriptor matching with a
ratio test.

## Part 2: Model fitting
Least-squares **similarity** and **homography** fits (with and without point normalization), then **RANSAC**.

| Model (RANSAC) | Error (px) | Avg. iterations | Inliers | Outliers |
|---|---|---|---|---|
| Similarity | 0.66 | 2.25 | 365 | 2% |
| Homography | 0.38 | 4.20 | 360 | 3% |

## Part 3: Odometry
Chaining frame-to-frame transforms into a path on the map. Drift grows over time:

| Flight | Model | Mean error (m) | Final error (m) |
|---|---|---|---|
| corniche | similarity | 279 | 581 |
| corniche | **homography** | **60** | **81** |
| loop | similarity | 1,044 | 1,414 |
| lost at sea | similarity | 1,650 | 2,998 (19 lost steps) |

## Part 4: Loop closure
Recognising previously seen places and correcting the whole path:

| Flight | Chained final error | **With loop closure** |
|---|---|---|
| loop | 1,414 m | **25 m** |
| lost at sea | 2,998 m | **237 m** |

## Bonus: lens distortion
Estimating the radial distortion coefficient κ and undistorting the frames: on the *loop* flight the homography
path error dropped from 160 px to **23 px** with a per-flight κ.
