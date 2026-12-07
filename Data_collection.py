import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize HandDetector with 2-hand support
detector = HandDetector(maxHands=2)

# Image capture settings
offset = 20
imgSize = 300
folder = "Data/HI"
counter = 0

# Create folder if it doesn't exist
os.makedirs(folder, exist_ok=True)

while True:
    success, img = cap.read()
    if not success:
        print(" Failed to grab frame from webcam.")
        break

    # Detect hands WITHOUT drawing overlays
    hands, _ = detector.findHands(img, draw=False)

    if hands:
        for hand in hands:
            x, y, w, h = hand['bbox']

            # Create blank white canvas
            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

            # Ensure coordinates stay within image bounds
            x1 = max(x - offset, 0)
            y1 = max(y - offset, 0)
            x2 = min(x + w + offset, img.shape[1])
            y2 = min(y + h + offset, img.shape[0])

            imgCrop = img[y1:y2, x1:x2]
            aspectRatio = h / w

            if aspectRatio > 1:
                k = imgSize / h
                wCal = min(math.ceil(k * w), imgSize)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = (imgSize - wCal) // 2
                imgWhite[:, wGap:wGap + imgResize.shape[1]] = imgResize
            else:
                k = imgSize / w
                hCal = min(math.ceil(k * h), imgSize)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = (imgSize - hCal) // 2
                imgWhite[hGap:hGap + imgResize.shape[0], :] = imgResize

            # Show the processed images
            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

    # Show original webcam feed (with no hand overlays)
    cv2.imshow("Image", img)

    key = cv2.waitKey(1)
    if key == ord("s") and hands:
        counter += 1
        filename = f'{folder}/Image_{time.time()}.jpg'
        cv2.imwrite(filename, imgWhite)
        print(f" Saved: {filename} ({counter})")
