# ISL Sign Language Detection

A computer vision-based project for recognizing Indian Sign Language (ISL) alphabet gestures using hand landmark detection and deep learning.

## Overview

This project captures hand gestures through a webcam, extracts hand landmarks using MediaPipe, and classifies them using a Dense Neural Network to predict ISL alphabet gestures in real time.

## Screenshots

### Hand Detection
![Hand Detection](screenshots/hand-detection.png)

### Alphabet Prediction
![Alphabet Prediction](screenshots/alphabet-prediction.png)

## Tech Stack

- **Python** – Core programming language
- **OpenCV** – Image processing and webcam access
- **MediaPipe** – Hand landmark detection
- **NumPy** – Numerical computations
- **TensorFlow & Keras** – Deep learning model
- **Scikit-learn** – Data preprocessing and dataset splitting

## Workflow

`Image Collection → Hand Detection → Feature Extraction → Model Training → Alphabet Prediction`

## Project Structure

```text
Sign-Language-Detection/
│
├── screenshots/
│   ├── hand-detection.png
│   └── alphabet-prediction.png
│
├── Image/
├── MP_Data/
│
├── app.py
├── collectData.py
├── data.py
├── function.py
├── trainmodel.py
│
├── model.json
├── model.h5
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Sanskratisharma/Sign-Language-Detection.git
cd Sign-Language-Detection
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

## Current Status

The project is currently under development and being tested with selected ISL alphabet gestures. Further improvements focus on expanding alphabet recognition and enhancing real-time prediction accuracy and stability.

## Author

**Sanskrati Sharma**

[GitHub Profile](https://github.com/Sanskratisharma)
