# ISL Sign Language Detection

A computer vision-based project for recognizing Indian Sign Language (ISL) alphabet gestures (A–Z) using hand landmark detection and deep learning.

## Overview

This project uses a webcam to capture hand gestures, extracts hand landmarks using MediaPipe, and classifies them using a Dense Neural Network to recognize ISL alphabets.

## Tech Stack

- **Python** – Core programming
- **OpenCV** – Image processing and webcam access
- **MediaPipe** – Hand landmark detection
- **NumPy** – Numerical computations
- **TensorFlow & Keras** – Deep learning model
- **Scikit-learn** – Data preprocessing and splitting

## Workflow

`Image Collection → Hand Detection → Feature Extraction → Model Training → Alphabet Prediction`

## Project Structure

```text
SignDetection/
├── collectData.py
├── data.py
├── function.py
├── trainmodel.py
├── app.py
├── Image/
├── MP_Data/
├── model.json
├── model.h5
└── README.md
```

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/Sanskratisharma/Sign-Language-Detection.git
cd Sign-Language-Detection
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install opencv-python mediapipe numpy tensorflow scikit-learn
```

**4. Run the application**

```bash
python app.py
```

## Current Status

The project is under development, with a focus on recognizing all 26 ISL alphabets and improving real-time prediction accuracy and stability.

## Author

**Sanskrati Sharma**

[GitHub](https://github.com/Sanskratisharma)
