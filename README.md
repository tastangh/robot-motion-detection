# Robot Motion Detection (3x3 Grid)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![OpenCV](https://img.shields.io/badge/CV-OpenCV%20Homography%20%2B%20Harris-005A9C)
![CI](https://github.com/tastangh/robot-motion-detection/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

Classical computer-vision pipeline that detects per-second motion across a 3x3 arena of 9 robots over 60-second test videos. Locates the arena quadrilateral via Canny edge detection and contour polygon approximation, rectifies each frame to `360x360` via perspective homography, tracks frame-to-frame Harris corner count deltas inside each grid cell, and evaluates binary `(60 x 9)` predictions against four ground-truth reference logs (`2,160` total robot-seconds).

## Visual Proof

### 4-Video Benchmark & Test-1 Timeline Agreement (`2,160` Robot-Seconds)
![Four Video Benchmark](docs/assets/four-video-benchmark.png)

### Live Rectified 3x3 Arena Snapshot (`tusas-odev2-test1.mp4`)
![Rectified 3x3 Grid Snapshot](docs/assets/rectified-grid-snapshot.png)

## System Architecture

```mermaid
flowchart LR
    A["Test Videos (1..4)<br/>60s Arena Recordings"] --> B["GridHomographyRectifier<br/>Canny + 4-Corner Warp (360x360)"]
    B --> C["RobotMotionDetector<br/>3x3 Cell Harris Corner Deltas"]
    C --> D["Temporal Aggregator<br/>1s Window (ratio >= 0.20)"]
    D --> E["MotionEvaluator & CLI<br/>60x9 Accuracy & F1 vs Reference"]
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── tusas-odev2-referans1.txt .. referans4.txt
│   └── tusas-odev2-test1.mp4 .. test4.mp4
├── docs/assets/
│   ├── four-video-benchmark.png
│   └── rectified-grid-snapshot.png
├── src/robot_motion/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── detector.py
│   ├── evaluator.py
│   └── rectifier.py
├── tests/
│   └── test_motion_detector.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# Evaluate all 4 test videos headlessly
PYTHONPATH=src python3 -m robot_motion.cli --data-dir data

# Evaluate a single video
PYTHONPATH=src python3 -m robot_motion.cli --data-dir data --video-id 3
```

## Verified Results & Benchmarks

Live headless execution of `RobotMotionDetector` (`HARRIS_DIFF_THRESHOLD=3`, `MOTION_SECOND_RATIO=0.20`, `360x360` warp) against `data/tusas-odev2-referans{1..4}.txt`:

| Test Video | Correct / Total | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tusas-odev2-test1.mp4` | `393 / 540` | 72.78% | 0.636 | 0.489 | 0.553 |
| `tusas-odev2-test2.mp4` | `393 / 540` | 72.78% | 0.535 | 0.484 | 0.508 |
| `tusas-odev2-test3.mp4` | `412 / 540` | **76.30%** | 0.632 | **0.571** | **0.600** |
| `tusas-odev2-test4.mp4` | `392 / 540` | 72.59% | 0.577 | 0.503 | 0.538 |
| **Overall (4 Videos)** | **`1,590 / 2,160`** | **73.61%** | — | — | — |

## Limitations

- **Corner-Count Sensitivity to Illumination:** Harris corner counts react to sudden camera auto-exposure or shadow shifts, and slow in-place robot rotations with minimal texture change can fall below `HARRIS_DIFF_THRESHOLD=3`, reducing recall (`0.48–0.57`).
- **Start-Frame Alignment:** Synchronization relies on an initial motion-spike heuristic (`drop_diff_threshold=300000`) plus a 1-second offset; any sub-second alignment drift causes boundary mismatches across adjacent seconds.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
