# extract_landmarks_from_images.py
import cv2
import mediapipe as mp
import os
import csv

# Paths
dataset_path = "Data"
output_csv = "hand_gesture_landmarks.csv"

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1)
mp_drawing = mp.solutions.drawing_utils

# Prepare CSV
with open(output_csv, 'w', newline='') as f:
    csv_writer = csv.writer(f)
    for label_name in os.listdir(dataset_path):
        label_folder = os.path.join(dataset_path, label_name)
        if not os.path.isdir(label_folder):
            continue

        for img_file in os.listdir(label_folder):
            img_path = os.path.join(label_folder, img_file)
            img = cv2.imread(img_path)

            if img is None:
                print(f" Failed to load {img_path}")
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                landmarks = []
                for lm in hand.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                csv_writer.writerow([label_name] + landmarks)
                print(f" Saved {img_path}")
            else:
                print(f" No hand detected in {img_path}")
