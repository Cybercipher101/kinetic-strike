# 🎮 Gesture Gaming Tekken: AI-Powered Motion Controls

An immersive, webcam-driven control system designed to play combat games like **Tekken** using real-time body pose estimation and face tracking. By translating physical body motions and gestures into keyboard inputs at the OS level, this application turns your webcam into a high-fidelity game controller.

---

## 🛠️ Tech Stack

- **Core Language**: Python (>= 3.12)
- **Computer Vision**: 
  - **Google MediaPipe**: High-fidelity skeletal pose and joint landmark extraction.
  - **OpenCV (contrib)**: High-performance CSRT tracker and Background Subtraction (MOG2) for gesture-based motion blocks.
  - **imutils**: Lightweight image processing and video stream utility pipelines.
- **Hardware Integration**:
  - **pynput**: Direct OS-level keyboard interrupt simulation to bypass standard game input blockers.
- **Mathematical Utilities**:
  - **NumPy**: Fast vectorized calculations for joint angles, metric ratios, and coordinate scaling.

---

## 📐 System Architecture & Workflow

The system is designed with a dual-mode control architecture, allowing you to switch between full-skeletal pose tracking and localized face-tracking motion blocks.

```mermaid
graph TD
    %% Input Source
    A[Webcam Video Stream] --> B[Frame Processing]
    B -->|Mirror & Resize| C{Control Mode Selected}

    %% Pose-Based Path
    C -->|Pose Mode| D[Google MediaPipe Pose]
    D --> E[Limb & Nose Landmark Extraction]
    E --> F[Relative Trigger Boundary Calibration]
    F --> G[Joint Angle & Euclidean Distance Classifier]
    G --> H[Action Classification: Up/Down/Left/Right/Actions]
    H --> I[Central Input Simulator]

    %% Tracking-Based Path
    C -->|Gesture Mode| J[OpenCV CSRT Face Tracker]
    J --> K[Dynamic Face Center Alignment]
    K --> L[Reposition Motion Detection Boxes]
    L --> M[Background Subtractor MOG2]
    M --> N[Analyze Pixel Density changes]
    N --> O[Action Triggers: Movement & Strike Mappings]
    O --> I

    %% OS Input Emulation
    I --> P[pynput OS-level Keyboard Interrupts]
    P --> Q[Game Engine: Tekken]

    %% Style definitions
    style A fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style C fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style I fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style Q fill:#ffebee,stroke:#d32f2f,stroke-width:2px
```

---

## 📂 Project Directory Structure

```text
gesture-gaming-tekken/
├── .gitignore               # Excludes virtual envs, __pycache__, and config overrides
├── pyproject.toml           # Setuptools-based dependency specification
├── key_config.json          # Key mappings for gaming inputs
├── pose_config.json         # Settings & threshold configurations for Pose Mode
├── gesture_config.json      # Bounding box & face calibration parameters for Gesture Mode
├── core/
│   ├── __init__.py          # Core package declaration
│   ├── input.py             # pynput keyboard driver simulator
│   └── settings.py          # Key mapping serializer/deserializer
├── pose/
│   ├── __init__.py          # Pose package declaration
│   ├── utils.py             # Skeletal drawings, metric distance utilities, and screen mirroring
│   ├── setup.py             # Dynamic boundary calibration tool (cv2.selectROI)
│   └── pose.py              # MediaPipe skeleton pipeline and action state machine
└── track/
    ├── __init__.py          # Tracking package declaration
    ├── utils.py             # Drawing utilities and configuration file helpers
    ├── setup.py             # Face ROI selection configuration utility
    ├── motion_detector.py   # Motion detector (MOG2 background subtraction)
    └── tracking.py          # OpenCV CSRT tracking main loop
```

---

## ⚙️ Configuration Mappings

The project separates layout coordinates, sensitivity thresholds, and controls mapping into three main config files.

### 1. Key Mappings (`key_config.json`)
Maps Tekken action events to physical keys. Special keys (such as arrows) are serialized with a `__special_key__` prefix.
```json
{
    "up": "__special_key__up",
    "down": "__special_key__down",
    "left": "__special_key__left",
    "right": "__special_key__right",
    "punch": "u",
    "kick": "i",
    "kick2": "k",
    "block": "o"
}
```

### 2. Pose Settings (`pose_config.json`)
Configures detection zone offset bounds and cool-down timers for MediaPipe pose estimation:
```json
{
    "left_box_offset": 60,
    "right_box_offset": 60,
    "jump_threshold": 40,
    "crouch_threshold": 50,
    "punch_threshold": 40,
    "kick_threshold": 40,
    "action_cooldown": 0.35
}
```

### 3. Gesture Settings (`gesture_config.json`)
Maintains the initial coordinates for facial tracking and motion regions relative to the player's calibrated face center.
```json
{
    "face_region": [245, 87, 107, 136],
    "face_center": [298, 155],
    "regions_count": 2,
    "gesture_regions": [
        [460, 102, 107, 92],
        [319, 270, 80, 81]
    ]
}
```

---

## 🚀 Getting Started

### 1. Installation

Clone this repository to your local machine and install the dependencies:
```bash
# Install the package in editable mode with development dependencies
pip install -e .
```

### 2. Calibration & Running Pose Mode

Pose mode utilizes MediaPipe to trace your skeletal structure. For the best experience, calibrate your trigger zones before starting:

```bash
# Run calibration to define boundaries
python pose/setup.py

# Launch the game controller in Pose Mode
python pose/pose.py
```

### 3. Calibration & Running Face-Tracking Mode

Face-tracking mode maps motion boxes around your face, triggering actions whenever you move or punch/kick through those zones.

```bash
# Run interactive configuration to define the face region and motion boxes
python track/setup.py

# Launch the game controller in Gesture Mode
python track/tracking.py
```

---

## 💡 Enhancements & Customization

1. **Flexible Calibration Limits**: The Pose system uses a standard `40` frames window to calculate baseline skeleton values. You can modify this in `pose/pose.py` or read it dynamically from config.
2. **Smoothing Filter**: Implement a Simple Moving Average (SMA) filter on noise coordinates (`nose.y`) inside `pose/pose.py` to eliminate camera feed jitters.
3. **Visual UI Overlays**: Customize joint drawing colors and trigger boundaries by modifying the canvas visualizers inside `pose/utils.py`.
