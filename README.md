# Air Canvas Pro

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

**A professional hand-tracking drawing application using computer vision**

Draw in the air using only your hand gestures! No mouse or keyboard needed.

[Features](#-features) • [How it Works](#-how-it-works) • [Installation](#-installation) • [Usage](#-usage)

</div>

---

## 🎯 Project Overview

Air Canvas Pro is an innovative computer vision application that transforms your webcam into a digital canvas. Using advanced machine learning libraries, it tracks your hand movements and gestures to enable touch-free drawing and interaction.

### 🤖 Machine Learning Libraries Used

- **MediaPipe**: Google's ML framework for hand tracking and gesture recognition
  - 21 hand landmark detection
  - Real-time finger state classification
  - Robust tracking with minimal latency

- **OpenCV**: Computer vision library for image processing
  - Real-time video capture and processing
  - Drawing operations on canvas
  - UI rendering with glassmorphism effects

- **NumPy**: Numerical computing for data manipulation
  - Stroke point management
  - Array operations for smooth rendering

---

## ✨ Features

### 🖐️ Hand Gesture Control
- **Draw Mode**: Index finger up - draw freely on canvas
- **Select Mode**: Index + Middle fingers up - interact with UI
- **Stop Mode**: Fist or no fingers - pause drawing

### 🎨 Professional UI
- Glassmorphism design with smooth animations
- Gradient header with accent lines
- Hover effects with visual feedback
- Real-time button status indicators

### 🛠️ Drawing Tools
- **Brush**: Adjustable size (3px - 50px)
- **Eraser**: Large eraser for corrections
- **8 Premium Colors**: Hot pink, orange, gold, lime, violet, cyan, red, white
- **Undo/Redo**: Full history management
- **Clear**: Reset canvas instantly

### 🎯 Advanced Features
- **Smooth Drawing**: Interpolation system prevents gaps in strokes
- **Dwell-Click**: Hover-to-click interaction (0.4s dwell time)
- **Auto-Save**: Drawing saved when switching modes
- **Professional Hand Skeleton**: 3D joint visualization with gradient effects
- **Mode Indicators**: Real-time gesture mode display

---

## 🧠 How It Works

### Project Flow

```
1. Webcam Capture
   ↓
2. Frame Processing (OpenCV)
   ↓
3. Hand Detection (MediaPipe)
   ↓
4. Landmark Extraction (21 points)
   ↓
5. Gesture Recognition
   ↓
6. Mode Selection (Draw/Select/Stop)
   ↓
7. Canvas Rendering
   ↓
8. UI Overlay
   ↓
9. Display Output
```

### Technical Explanation

#### 1. **Hand Detection Pipeline**
- MediaPipe Hands model processes each frame
- Detects 21 hand landmarks (wrist, finger joints, tips)
- Returns normalized coordinates (0.0 - 1.0)

#### 2. **Gesture Recognition**
- **Angle-based detection**: Calculates angles between finger joints
- **Distance-based detection**: Measures finger tip distance from wrist
- **Finger state classification**: Determines if each finger is up/down
- Combines both methods for robust detection

#### 3. **Mode Switching Logic**
```
if fingers[1] and fingers[2]:  # Index + Middle up
    → SELECT MODE (UI interaction)
elif fingers[1] and not others:  # Only index up
    → DRAW MODE (Canvas drawing)
else:  # Fist or no fingers
    → IDLE MODE (Stop)
```

#### 4. **Drawing System**
- **Point Interpolation**: Fills gaps when hand moves fast
- **Stroke Management**: Each stroke stored as point list
- **History Stack**: Undo/redo functionality
- **Smooth Cursor**: Lerp-based movement smoothing

#### 5. **UI Interaction (Dwell-Click)**
- Cursor hovers over button → timer starts
- 0.4 second dwell → automatic click
- Visual progress ring shows countdown
- Button name displayed above cursor

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- Webcam
- (Optional) GPU for better performance

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/air-canvas-pro.git
cd air-canvas-pro
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Dependencies Detail
```
opencv-python==4.8.1.78    # Computer vision operations
numpy==1.24.3              # Numerical computing
mediapipe==0.10.8          # Hand tracking ML model
```

---

## 🚀 Usage

### Run Application
```bash
python airWrite.py
```

### Hand Controls

| Gesture | Mode | Action |
|---------|------|--------|
| Index + Middle UP | SELECT | Hover over buttons to click |
| Index ONLY UP | DRAW | Draw on canvas below header |
| Fist / No fingers | IDLE | Stop drawing |

### UI Buttons (Left to Right)

1. **ERASER** - Toggle between brush and eraser
2. **SIZE SLIDER** - Adjust brush size (hover anywhere)
3. **COLORS** - Select from 8 color options
4. **UNDO** - Undo last stroke (← arrow when available)
5. **REDO** - Redo undone stroke (→ arrow when available)
6. **CLEAR** - Clear all drawings (trash icon)

### Interaction Method
- **Hover-to-Click**: Point cursor at button
- Hold steady for **0.4 seconds**
- Yellow progress ring fills up
- Green flash = button clicked
- Button name appears above cursor

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit application |
| `+` | Increase brush size |
| `-` | Decrease brush size |
| `C` | Clear canvas |
| `Z` | Undo |
| `Y` | Redo |
| `E` | Toggle eraser |
| `1-8` | Select color by number |

---

## 💡 Tips for Best Experience

- **Lighting**: Ensure good lighting for accurate hand detection
- **Distance**: Keep hand 30-60cm from webcam
- **Movement**: Move slowly for smoother drawing
- **Mode Switching**: Use Select Mode to change tools
- **Auto-Save**: Drawing automatically saved when switching modes
- **Undo/Redo**: Use to correct mistakes easily

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Hand not detected | Check lighting, ensure hand visible in camera |
| Drawing gaps | Move hand more slowly |
| Buttons not clicking | Hold cursor steady for 0.4 seconds |
| Laggy performance | Close other applications, check CPU usage |
| Camera not opening | Check webcam permissions, ensure no other app using it |

---

## 📁 Project Structure

```
air-canvas-pro/
├── airWrite.py          # Main application file
├── requirements.txt     # Python dependencies
├── README.md           # Project documentation
└── venv/               # Virtual environment (created locally)
```

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **MediaPipe** by Google for hand tracking
- **OpenCV** for computer vision operations
- **NumPy** for numerical computing

---

<div align="center">

**Made with ❤️ using Computer Vision**

[⬆ Back to Top](#air-canvas-pro)

</div>
