# train_landmark_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import os

# Load data
df = pd.read_csv("hand_gesture_landmarks.csv")
X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

# Build model
model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(len(le.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=25)

# Save model and label mapping
os.makedirs("Model", exist_ok=True)
model.save("Model/best_model.h5")

with open("Model/labels.txt", "w") as f:
    for label in le.classes_:
        f.write(f"{label}\n")

print("Trained and saved best_model.h5 and labels.txt")
