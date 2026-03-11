# AI Exam Cheat Detection System

An AI-powered exam monitoring system that detects cheating behaviors using computer vision.

## Features

- Face detection
- Head movement detection (left/right)
- Phone detection using YOLO
- Cheating score calculation
- Real-time monitoring using Streamlit

## Technologies Used

- Python
- OpenCV
- MediaPipe
- YOLO
- Streamlit

## How it Works

The system monitors a student's face through webcam during an exam and detects suspicious actions such as:

- Looking left
- Looking right
- Looking down
- Using a phone

Each suspicious activity increases the **Cheating Score**.

## Installation

```bash
pip install -r requirements.txt