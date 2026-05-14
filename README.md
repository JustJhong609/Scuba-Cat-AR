# 🐱🤿 SCUBA CAT AR - DAB EDITION

An interactive Augmented Reality (AR) experience where you can summon a trio of dancing Scuba Cats simply by **striking a DAB**!

![Scuba Cat](scuba_cat.gif) ![Scuba Cat](scuba_cat.gif) ![Scuba Cat](scuba_cat.gif) ![Scuba Cat](scuba_cat.gif)

## ✨ Features

- **Instant Activation:** No more waiting! The cats appear the moment your dab is detected.
- **Triple Cat Overlay:** Summons three cats—a large center cat and two smaller sidekicks—for triple the fun.
- **Advanced Pose Tracking:** Powered by the modern **MediaPipe Tasks API** for robust gesture recognition.
- **Smart HUD:** Real-time feedback on your arm positions to help you nail the gesture.
- **Automatic Asset Management:** Downloads the required Scuba Cat GIF and AI model files automatically on first run.

## 🛠️ Requirements

- Python 3.8+ (Tested on 3.14)
- A working webcam
- Internet connection (for the first run to download assets)

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone <repository-url>
cd scuba-cat-ar
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install opencv-python mediapipe numpy pillow
```

### 4. Run the Magic
```bash
python scuba_cat_ar.py
```

## 🎮 Controls

- **Strike a DAB (Left or Right):** Summons the Scuba Cats!
  - *How to Dab:* Raise one arm high and tuck the other across your face.
- **Q:** Quit the application.

## 📁 Project Structure

- `scuba_cat_ar.py`: The main Python script.
- `pose_landmarker.task`: The AI model for pose detection (auto-downloaded).
- `scuba_cat.gif`: The star of the show (auto-downloaded).

## 📜 License

This project is for fun and educational purposes. Scuba Cat GIF is property of its respective creator.
