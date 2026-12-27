# Computer Vision — Course Assignments

Four team assignments from the **Computer Vision** course (Fall 2026), Computer and Communications Engineering,
Faculty of Engineering, Alexandria University. Everything core is implemented from scratch in NumPy:
filtering and image pyramids, feature matching and robust model fitting, stereo 3D reconstruction, and the
evaluation of object detectors.

| # | Assignment | Main topics | Key result |
|---|---|---|---|
| 1 | [Image filtering, frequencies and seam carving](assignment1) | Convolution (loop, vectorized, separable), edges, Harris-style maps, DoG, hybrid images, Gaussian/Laplacian pyramids, multiresolution blending, seam carving | Hybrid images, the "oraple" blend and content-aware resizing with object removal |
| 2 | [Where am I? Visual odometry from aerial images](assignment2) | Harris corners, oriented descriptors, matching, similarity vs homography fitting, RANSAC, chained odometry, loop closure, lens distortion | Loop closure cuts final drift from **1,414 m to 25 m** |
| 3 | [What is around me? Stereo 3D reconstruction](assignment3) | Projection, fundamental matrix, triangulation, SSD block matching, left–right consistency, disparity to 3D, ZNCC bonus | Filtered disparity error **1.47 px** (15×15 window, 92% coverage) on KITTI-style data |
| 4 | [How good is a box? Object detection evaluation](assignment4) | IoU, NMS, greedy matching, precision–recall, AP / mAP@[.5:.95], error analysis | Our AP matches pycocotools to **±0.001** for Faster R-CNN, RetinaNet and SSDlite |

## Tech stack
Python · NumPy · OpenCV · Matplotlib · SciPy · PyTorch / torchvision (pretrained detectors) · Jupyter

## Repository layout
Each assignment folder has its own README with our approach and results. The course's setup instructions are
kept as `INSTRUCTIONS.md` inside the assignment's code folder.

## Team
Salma Yehia · Rawan Ibraheem · Youssef Keshk
