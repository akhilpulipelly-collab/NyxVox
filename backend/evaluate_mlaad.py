
from pathlib import Path
import csv

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from ml import extract_features


# --------------------------------
# 1. Paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"
TEST_DIR = BASE_DIR / "mlaad_dataset" / "test"

CSV_PATH = BASE_DIR / "mlaad_evaluation_results.csv"

ALLOWED_AUDIO = {".wav", ".flac", ".ogg"}


# --------------------------------
# 2. Load existing model
# --------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError("model.joblib not found!")

print("Loading existing ASVspoof-trained model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")
print("Model classes:", model.classes_)


# --------------------------------
# 3. Evaluate MLAAD test folders
# --------------------------------

actual_labels = []
predicted_labels = []
results = []

skipped = 0

for label in ("real", "fake"):

    folder = TEST_DIR / label

    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    audio_files = sorted(
        file for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in ALLOWED_AUDIO
    )

    print(f"\nProcessing {label.upper()} recordings:")
    print("Files found:", len(audio_files))

    for index, audio_path in enumerate(audio_files, start=1):

        try:
            features = extract_features(str(audio_path))
            features = features.reshape(1, -1)

            prediction = str(model.predict(features)[0])

            probabilities = model.predict_proba(features)[0]

            confidence = float(np.max(probabilities)) * 100

            actual_labels.append(label)
            predicted_labels.append(prediction)

            results.append({
                "filename": audio_path.name,
                "actual": label,
                "predicted": prediction,
                "confidence": round(confidence, 2),
                "correct": prediction == label
            })

        except Exception as e:
            skipped += 1
            print("Skipped:", audio_path.name, "-", e)

        if index % 200 == 0:
            print(f"Processed: {index}/{len(audio_files)}")


# --------------------------------
# 4. Calculate evaluation metrics
# --------------------------------

if not actual_labels:
    raise ValueError("No valid MLAAD recordings were evaluated.")

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

precision = precision_score(
    actual_labels,
    predicted_labels,
    pos_label="fake",
    zero_division=0
)

recall = recall_score(
    actual_labels,
    predicted_labels,
    pos_label="fake",
    zero_division=0
)

f1 = f1_score(
    actual_labels,
    predicted_labels,
    pos_label="fake",
    zero_division=0
)

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=["real", "fake"]
)


# --------------------------------
# 5. Display results
# --------------------------------

print("\n====================================")
print("       MLAAD INDEPENDENT EVALUATION")
print("====================================")

print("Total evaluated:", len(actual_labels))
print("Correct predictions:", sum(
    a == p for a, p in zip(actual_labels, predicted_labels)
))
print("Incorrect predictions:", sum(
    a != p for a, p in zip(actual_labels, predicted_labels)
))
print("Skipped recordings:", skipped)

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("Precision (FAKE):", round(precision * 100, 2), "%")
print("Recall (FAKE):", round(recall * 100, 2), "%")
print("F1 Score (FAKE):", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print("Rows = Actual | Columns = Predicted")
print("Labels = [REAL, FAKE]")
print(cm)

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=["real", "fake"],
    zero_division=0
))


# --------------------------------
# 6. Save individual predictions
# --------------------------------

with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "actual",
            "predicted",
            "confidence",
            "correct"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("\nIndividual predictions saved to:")
print(CSV_PATH)

print("\nEvaluation completed.")
