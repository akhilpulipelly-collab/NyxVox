
from pathlib import Path
import json
import numpy as np
import librosa
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "combined_model.joblib"
MLAAD_MANIFEST = BASE_DIR / "mlaad_download_manifest.json"
DFADD_DIR = BASE_DIR / "demo_dataset"

SR = 16000


# --------------------------------
# 1. Feature extraction
# --------------------------------

def extract_features(path):

    y, sr = librosa.load(
        str(path),
        sr=SR,
        mono=True
    )

    if len(y) < SR:
        raise ValueError("Audio must be at least one second long.")

    y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=20
    )

    spectral_centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(y)

    features = []

    for matrix in (
        mfcc,
        spectral_centroid,
        spectral_rolloff,
        zcr
    ):
        features.extend(matrix.mean(axis=1).tolist())
        features.extend(matrix.std(axis=1).tolist())

    return np.asarray(features, dtype=np.float32)


# --------------------------------
# 2. Evaluation function
# --------------------------------

def evaluate_dataset(model, X, y, dataset_name):

    X = np.vstack(X)
    y = np.asarray(y)

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    precision = precision_score(
        y,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    cm = confusion_matrix(
        y,
        predictions,
        labels=["real", "fake"]
    )

    print("\n==========", dataset_name, "RESULTS ==========")

    print("Total recordings:", len(y))
    print("Actual genuine:", np.sum(y == "real"))
    print("Actual fake:", np.sum(y == "fake"))

    print("Predicted genuine:", np.sum(predictions == "real"))
    print("Predicted fake:", np.sum(predictions == "fake"))

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(cm)


# --------------------------------
# 3. Load combined model
# --------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError("combined_model.joblib not found.")

model = joblib.load(MODEL_PATH)

print("COMBINED MODEL LOADED SUCCESSFULLY")


# --------------------------------
# 4. Evaluate MLAAD test dataset
# --------------------------------

print("\nLOADING MLAAD TEST DATASET")

with open(MLAAD_MANIFEST, "r") as f:
    mlaad_data = json.load(f)

test_records = mlaad_data["test"]

X_mlaad = []
y_mlaad = []

skipped_mlaad = 0

for i, record in enumerate(test_records):

    for path_key, label in (
        ("real_local", "real"),
        ("fake_local", "fake")
    ):

        audio_path = BASE_DIR / record[path_key]

        try:
            features = extract_features(audio_path)

            X_mlaad.append(features)
            y_mlaad.append(label)

        except Exception as e:
            skipped_mlaad += 1
            print("Skipping:", audio_path.name, "-", e)

    if (i + 1) % 250 == 0:
        print("MLAAD test pairs processed:", i + 1)


print("\nMLAAD skipped recordings:", skipped_mlaad)

if len(X_mlaad) == 0:
    raise ValueError("No MLAAD test features extracted.")

evaluate_dataset(
    model,
    X_mlaad,
    y_mlaad,
    "MLAAD INDEPENDENT TEST"
)


# --------------------------------
# 5. Evaluate DFADD test dataset
# --------------------------------

print("\nLOADING DFADD TEST DATASET")

X_dfadd = []
y_dfadd = []

for label in ("real", "fake"):

    folder = DFADD_DIR / label

    if not folder.exists():
        raise FileNotFoundError(
            f"DFADD folder not found: {folder}"
        )

    for audio_path in folder.iterdir():

        if not audio_path.is_file():
            continue

        try:
            features = extract_features(audio_path)

            X_dfadd.append(features)
            y_dfadd.append(label)

        except Exception as e:
            print("Skipping:", audio_path.name, "-", e)


if len(X_dfadd) == 0:
    raise ValueError("No DFADD features extracted.")

evaluate_dataset(
    model,
    X_dfadd,
    y_dfadd,
    "DFADD INDEPENDENT TEST"
)


print("\n========== EVALUATION COMPLETED ==========")
