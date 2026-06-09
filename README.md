# 🤖 Pick and Place — UR5e Webots Simulation

A vision-guided pick-and-place simulation built in **Webots** using a **Universal Robots UR5e** arm. The system uses a pinhole camera model, YOLO-based box detection, QR code scanning for sorting decisions, and ONNX-based depth estimation to compute 3D grasp poses in real time.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Description](#pipeline-description)
- [QR Code Sorting Logic](#qr-code-sorting-logic)
- [Contributors](#contributors)

---

## Overview

This project simulates an automated sorting cell where a UR5e robotic arm:

1. Detects objects on a conveyor/workspace using a camera feed and YOLO
2. Reads QR codes on each object to determine its destination
3. Estimates the 3D position of the object using depth estimation (ONNX model) and a pinhole camera model
4. Plans and executes pick-and-place trajectories using inverse kinematics

All logic runs inside a **Webots controller** with no external middleware (no ROS required).

---

## Features

- **YOLO object detection** — real-time bounding box detection on camera frames
- **QR code reading** — per-object scanning to route boxes to the correct bin
- **ONNX depth estimation** — monocular depth inference to recover 3D coordinates
- **Pinhole camera model** — pixel-to-ray back-projection for accurate 3D localization
- **Multi-face QR scanning** — robust detection across different box orientations
- **UR5e inverse kinematics** — joint-space trajectory planning for pick and place
- **Webots world file** — fully configured scene with robot, conveyor, bins, and boxes

---

## Project Structure

```
Pick-and-Place/
├── controllers/
│   └── pick_and_place/
│       └── pick_and_place.py   # Main Webots controller
├── qr_detections/              # QR code detection utilities
│   └── ...
└── worlds/
    └── pick_and_place.wbt      # Webots world scene
```

| Folder | Description |
|---|---|
| `controllers/` | Webots robot controller — perception, IK, motion execution |
| `qr_detections/` | QR scanning helpers and per-face detection logic |
| `worlds/` | Webots `.wbt` world file defining the full simulation scene |

---

## Requirements

- [Webots R2023b+](https://cyberbotics.com/) (or newer)
- Python 3.10+
- Python packages:
  - `numpy`
  - `opencv-python`
  - `onnxruntime`
  - `pyzbar` or `opencv-contrib-python` (for QR decoding)

Install dependencies:

```bash
pip install numpy opencv-python onnxruntime pyzbar
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/alwajdi10/Pick-and-Place.git
cd Pick-and-Place

# 2. Install Python dependencies
pip install numpy opencv-python onnxruntime pyzbar

# 3. Open Webots and load the world
#    File > Open World > worlds/pick_and_place.wbt
```

Make sure the controller path in the Webots robot node points to `controllers/pick_and_place/pick_and_place.py`.

---

## Usage

1. Launch **Webots** and open `worlds/pick_and_place.wbt`
2. Press the **Play** button to start the simulation
3. The UR5e arm will:
   - Capture a camera frame
   - Detect boxes via YOLO
   - Read the QR code on each detected box
   - Estimate the box's 3D position
   - Execute a pick-and-place motion to the assigned bin

---

## Pipeline Description

```
Camera Frame
     │
     ▼
YOLO Detection ──► Bounding boxes (u, v, w, h)
     │
     ▼
ONNX Depth Estimation ──► Per-pixel depth map
     │
     ▼
Pinhole Camera Model ──► 3D point (X, Y, Z) in camera frame
     │
     ▼
QR Code Reader ──► Destination label (bin A / bin B / ...)
     │
     ▼
Inverse Kinematics ──► Joint angles
     │
     ▼
UR5e Motion Execution ──► Pick → Transport → Place
```

### Pinhole Camera Model

The pixel coordinates `(u, v)` from the bounding box centroid are back-projected into 3D using:

```
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
```

where `Z` is the estimated depth at the centroid pixel, and `(fx, fy, cx, cy)` are the camera intrinsic parameters obtained from the Webots camera device.

---

## QR Code Sorting Logic

Each box in the scene carries a QR code encoding a routing label (e.g., `"bin_A"`, `"bin_B"`). The controller:

1. Crops the detected bounding box region from the image
2. Scans all visible faces for a readable QR code
3. Maps the decoded string to a predefined drop-off pose
4. Falls back to a default bin if no QR code is detected

---

## Contributors

| Name | Role |
|---|---|
| [alwajdi10](https://github.com/alwajdi10) | Simulation, computer vision, robot controller |
| École Polytechnique de Tunisie | Academic supervision |

---

> Built with [Webots](https://cyberbotics.com/) · [Universal Robots UR5e](https://www.universal-robots.com/) · [YOLO](https://github.com/ultralytics/ultralytics) · [ONNX Runtime](https://onnxruntime.ai/)
