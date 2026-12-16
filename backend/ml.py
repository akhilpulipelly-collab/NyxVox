
from pathlib import Path
import json
import numpy as np
import librosa
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "training_dataset_v2"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
MODEL_PATH = BASE_DIR / "model.joblib"

SR = 16000


# --------------------------------
# 1. Extract audio features
# --------------------------------

def extract_features(path: str) -> np.ndarray:

    y, sr = librosa.load(path, sr=SR, mono=True)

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
# 2. Train model
# --------------------------------

def train_from_folders(dataset_dir=None):

    if dataset_dir is None:
        dataset_dir = DATASET_DIR

    base = Path(dataset_dir)
    manifest_path = base / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError("manifest.json not found.")

    with open(manifest_path, "r") as f:
        records = json.load(f)

    samples = []
    labels = []
    groups = []

    print("Extracting audio features...")

    for record in records:

        filename = record["filename"]
        label = record["label"]
        speaker = record["speaker_id"]

        audio_path = base / label / filename

        if not audio_path.exists():
            print("Missing file:", audio_path)
            continue

        try:
            features = extract_features(str(audio_path))

            samples.append(features)
            labels.append(label)
            groups.append(speaker)

        except Exception as e:
            print("Skipping:", filename, "-", e)

    if len(set(labels)) < 2:
        raise ValueError("Both genuine and fake recordings are required.")

    X = np.vstack(samples)
    y = np.asarray(labels)
    speakers = np.asarray(groups)

    print("\nFEATURE EXTRACTION COMPLETED")

    print("Total recordings:", len(y))
    print("Total speakers:", len(set(speakers)))

    # --------------------------------
    # 3. Speaker-independent splitting
    # --------------------------------

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=0.20,
        random_state=42
    )

    selected_split = None

    for train_idx, test_idx in splitter.split(X, y, speakers):

        y_train = y[train_idx]
        y_test = y[test_idx]

        if len(np.unique(y_train)) == 2 and len(np.unique(y_test)) == 2:
            selected_split = (train_idx, test_idx)
            break

    if selected_split is None:
        raise ValueError(
            "Could not find a speaker-independent split containing both classes."
        )

    train_idx, test_idx = selected_split

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_speakers = set(speakers[train_idx])
    test_speakers = set(speakers[test_idx])

    if train_speakers.intersection(test_speakers):
        raise ValueError("Speaker leakage detected!")

    print("\nTRAINING RECORDINGS:", len(y_train))
    print("TESTING RECORDINGS:", len(y_test))

    print("TRAINING SPEAKERS:", sorted(train_speakers))
    print("TESTING SPEAKERS:", sorted(test_speakers))

    print("OVERLAPPING SPEAKERS:", train_speakers & test_speakers)

    # --------------------------------
    # 4. Train Random Forest
    # --------------------------------

    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # --------------------------------
    # 5. Evaluate model
    # --------------------------------

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="fake",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["real", "fake"]
    ).tolist()

    print("\n========== MODEL RESULTS ==========")

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(cm)

    # --------------------------------
    # 6. Save model
    # --------------------------------

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")

    return {
        "samples": len(y),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "train_speakers": len(train_speakers),
        "test_speakers": len(test_speakers),
        "accuracy": round(float(accuracy) * 100, 2),
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1": round(float(f1) * 100, 2),
        "confusion_matrix": cm,
        "note": (
            "Metrics are measured using speaker-independent testing. "
            "The test speakers are not present in training. "
            "Results may not generalize to all real-world audio."
        )
    }


# --------------------------------
# 7. Predict audio
# --------------------------------

def predict_audio(path: str):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Train a model first by uploading a labelled dataset."
        )

    model = joblib.load(MODEL_PATH)

    features = extract_features(path).reshape(1, -1)

    probabilities = model.predict_proba(features)[0]

    classes = list(model.classes_)

    index = int(np.argmax(probabilities))

    return {
        "prediction": str(classes[index]).upper(),
        "confidence": round(float(probabilities[index]) * 100, 2),

        "probabilities": {
            str(c): round(float(p) * 100, 2)
            for c, p in zip(classes, probabilities)
        },

        "warning": (
            "This is an experimental baseline prediction, "
            "not forensic proof. Test with independent datasets "
            "before real-world use."
        )
    }
