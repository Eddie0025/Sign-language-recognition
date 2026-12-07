

Hand Gesture Recognition System using MediaPipe & TensorFlow

PROJECT OVERVIEW
This project detects and classifies hand gestures in real-time using:
- MediaPipe for hand tracking (21 landmark points)
- A custom-trained neural network (TensorFlow / Keras)
- A webcam feed for live prediction

The model predicts one of several ASL (American Sign Language)-inspired gestures based on hand landmark positions.

DATASET
Gesture landmark dataset was created using `cvzone.HandTrackingModule` and `MediaPipe`.
Each row in `hand_gesture_landmarks.csv` contains:
- 63 values: x, y, z coordinates of 21 landmarks
- 1 label: gesture name (e.g., A, B, C, I LOVE YOU etc.)



INSTALLATION & DEPENDENCIES
Before running, install the required Python packages:


pip install opencv-python mediapipe tensorflow numpy scikit-learn pandas