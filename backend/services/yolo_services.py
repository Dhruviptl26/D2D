from ultralytics import YOLO
import os

from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best.pt" # Path to your trained YOLO model

# Load the model once
model = YOLO(MODEL_PATH)

def run_yolo(image_path):
    results = model.predict(source=image_path, conf=0.5, save=True, verbose=False)
    return results
