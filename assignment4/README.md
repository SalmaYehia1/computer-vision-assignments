# Assignment 4 — How Good Is a Box? Object Detection Evaluation

Code in [`Assignment4/code/`](Assignment4/code) · tables in [`Assignment4/results/tables/`](Assignment4/results/tables) · [Setup instructions](Assignment4/INSTRUCTIONS.md)

We evaluate three pretrained detectors (**Faster R-CNN**, **RetinaNet**, **SSDlite**) on a 500-image COCO subset,
implementing the full COCO evaluation ourselves.

## What we implemented
| File | Work |
|---|---|
| `boxes.py` | Box formats and **IoU** |
| `nms.py` | **Non-maximum suppression** |
| `matching.py` | Greedy matching of detections to ground-truth boxes |
| `metrics.py` | Precision–recall curves, **AP**, **mAP**, AP over IoU thresholds 0.50–0.95 |
| `errors.py` | Error analysis: duplicate, localization, class confusion, background |

## Results (GTX 1050 Ti)
| Detector | AP50 (ours) | AP50 (pycocotools) | AP@[.5:.95] (ours) | Time / image |
|---|---|---|---|---|
| Faster R-CNN | **0.604** | 0.604 | **0.388** | 0.30 s |
| RetinaNet | 0.568 | 0.569 | 0.374 | 0.32 s |
| SSDlite | 0.345 | 0.345 | 0.221 | **0.05 s** |

Our metrics match the official pycocotools values to within 0.001.

## Analysis
- **NMS sweep**: without NMS, Faster R-CNN's AP50 falls to 0.20 because of duplicate boxes; the best IoU threshold is 0.5.
- **Error analysis**: SSDlite's mistakes are mostly localization errors (27% of detections); Faster R-CNN has 64% correct detections.
- **Small objects**: SSDlite misses 92% of small objects vs 36% for Faster R-CNN.
- **Bonus (input size)**: a larger input finds more small objects (misses 67% → 36% from 400 to 1000 px) but is 3.3× slower.
