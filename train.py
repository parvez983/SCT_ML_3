import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

# Path to dataset
DATASET_DIR = "train/PetImages"

# Image parameters
IMG_SIZE = 32  # smaller image size for speed

def load_data():
    X = []
    y = []

    for label, category in enumerate(["Cat", "Dog"]):
        folder = os.path.join(DATASET_DIR, category)
        for file in os.listdir(folder):
            file_path = os.path.join(folder, file)
            try:
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)  # grayscale
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                X.append(img.flatten())   # Flatten image to 1D
                y.append(label)           # 0 = Cat, 1 = Dog
            except Exception as e:
                print(f"Skipping {file_path}, error: {e}")
                continue

    return np.array(X), np.array(y)

print("Loading data...")
X, y = load_data()
print(f"Dataset loaded: {X.shape[0]} images, each {IMG_SIZE}x{IMG_SIZE} grayscale")

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train faster Linear SVM
print("Training Linear SVM (this will be much faster)...")
svm = LinearSVC(max_iter=5000)
svm.fit(X_train, y_train)

# Predict
y_pred = svm.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

import joblib

# Save model + scaler
joblib.dump(svm, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model and scaler saved!")
