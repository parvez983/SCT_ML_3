from flask import Flask, render_template, request
import os
import cv2
import numpy as np
import joblib
from werkzeug.utils import secure_filename

# ------------------------------
# Config
# ------------------------------
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = 32  # must match training

# ------------------------------
# Flask App
# ------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained model and scaler
svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ------------------------------
# Helper Functions
# ------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image(file_path):
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    features = img.flatten().reshape(1, -1)
    features = scaler.transform(features)
    return features

# ------------------------------
# Routes
# ------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            result = "No file part"
        else:
            file = request.files["file"]
            if file.filename == "":
                result = "No selected file"
            elif file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(file_path)

                # Predict
                features = prepare_image(file_path)
                prediction = svm.predict(features)[0]
                result = "Cat" if prediction == 0 else "Dog"

                # Remove file after prediction
                os.remove(file_path)
            else:
                result = "Invalid file type. Allowed: png, jpg, jpeg"

    return render_template("index.html", result=result)

# ------------------------------
# Run App
# ------------------------------
if __name__ == "__main__":
    app.run(debug=True)
