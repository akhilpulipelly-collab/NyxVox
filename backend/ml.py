
from pathlib import Path
import json

import numpy as np
import librosa
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GroupShuffleSplit,
    train_test_split
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------
# 1. Paths and settings
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "training_dataset_v2"
MODEL_PATH = BASE_DIR / "model.joblib"

SR = 16000
ALLOWED_AUDIO = {".wav", ".flac", ".ogg"}


# --------------------------------
# 2. Extract audio features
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
# 3. Load dataset
# --------------------------------

def load_dataset(base: Path):

    manifest_path = base / "manifest.json"

    samples = []
    labels = []
    groups = []

    # Research dataset: manifest.json is available
    if manifest_path.exists():

        print("Dataset format: manifest.json")
        print("Using speaker-independent splitting.")

        with open(manifest_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        for record in records:

            filename = record["filename"]
            label = str(record["label"]).lower()
            speaker = record.get("speaker_id")

            if label not in {"real", "fake"}:
                print("Skipping invalid label:", label)
                continue

            if not speaker:
                raise ValueError(
                    "A manifest record is missing speaker_id. "
                    "Speaker-independent splitting cannot be guaranteed."
                )

            audio_path = base / label / filename

            if not audio_path.exists():
                print("Missing file:", audio_path)
                continue

            try:
                features = extract_features(str(audio_path))

                samples.append(features)
                labels.append(label)
                groups.append(str(speaker))

            except Exception as e:
                print("Skipping:", filename, "-", e)

        split_method = "speaker_independent"

    # User-uploaded dataset: real/ and fake/ folders
    else:

        print("Dataset format: real/ and fake/ folders")
        print("Using stratified splitting.")

        for label in ("real", "fake"):

            folder = base / label

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Required folder not found: {folder}"
                )

            audio_files = sorted(
                file for file in folder.rglob("*")
                if file.is_file()
                and file.suffix.lower() in ALLOWED_AUDIO
            )

            print(f"{label.upper()} recordings found:", len(audio_files))

            for audio_path in audio_files:

                try:
                    features = extract_features(str(audio_path))

                    samples.append(features)
                    labels.append(label)

                except Exception as e:
                    print("Skipping:", audio_path.name, "-", e)

        split_method = "stratified"

    if not samples:
        raise ValueError("No valid audio recordings were found.")

    if set(labels) != {"real", "fake"}:
        raise ValueError(
            "Both real and fake recordings are required. "
            "Check your dataset folders and audio files."
        )

    X = np.vstack(samples)
    y = np.asarray(labels)

    if split_method == "speaker_independent":
        groups = np.asarray(groups)

    return X, y, groups, split_method


# --------------------------------
# 4. Create train/test split
# --------------------------------

def create_split(X, y, groups, split_method):

    if split_method == "speaker_independent":

        splitter = GroupShuffleSplit(
            n_splits=100,
            test_size=0.20,
            random_state=42
        )

        selected_split = None

        for train_idx, test_idx in splitter.split(X, y, groups):

            if (
                len(np.unique(y[train_idx])) == 2
                and len(np.unique(y[test_idx])) == 2
            ):
                selected_split = (train_idx, test_idx)
                break

        if selected_split is None:
            raise ValueError(
                "Could not find a speaker-independent split "
                "containing both classes."
            )

        train_idx, test_idx = selected_split

        train_speakers = set(groups[train_idx])
        test_speakers = set(groups[test_idx])

        if train_speakers.intersection(test_speakers):
            raise ValueError("Speaker leakage detected!")

        print("\nTRAINING SPEAKERS:", len(train_speakers))
        print("TESTING SPEAKERS:", len(test_speakers))
        print("OVERLAPPING SPEAKERS:", train_speakers & test_speakers)

    else:

        indices = np.arange(len(y))

        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        print(
            "\nNote: Speaker independence cannot be verified "
            "for this uploaded dataset because speaker IDs "
            "were not provided."
        )

    return train_idx, test_idx


# --------------------------------
# 5. Train and evaluate model
# --------------------------------

def train_from_folders(dataset_dir=None):

    if dataset_dir is None:
        dataset_dir = DATASET_DIR

    base = Path(dataset_dir)

    if not base.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {base}"
        )

    print("\nExtracting audio features...")

    X, y, groups, split_method = load_dataset(base)

    print("\nFEATURE EXTRACTION COMPLETED")
    print("Total recordings:", len(y))
    print("Real recordings:", int(np.sum(y == "real")))
    print("Fake recordings:", int(np.sum(y == "fake")))

    train_idx, test_idx = create_split(
        X, y, groups, split_method
    )

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    print("\nTRAINING RECORDINGS:", len(y_train))
    print("TESTING RECORDINGS:", len(y_test))

    # Train Random Forest
    print("\nTraining Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=250,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Evaluate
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
    # Save model safely
    # --------------------------------

    TEMP_MODEL_PATH = MODEL_PATH.with_name("model_temp.joblib")

    try:
        joblib.dump(model, TEMP_MODEL_PATH)

        # Replace existing model only after successful save
        TEMP_MODEL_PATH.replace(MODEL_PATH)

        print("\nModel saved successfully:", MODEL_PATH)

    finally:
        if TEMP_MODEL_PATH.exists():
            TEMP_MODEL_PATH.unlink()

    # --------------------------------
    # Prepare training notes
    # --------------------------------

    if split_method == "speaker_independent":

        note = (
            "Metrics use speaker-independent testing. "
            "Test speakers are not present in training. "
            "Results may not generalize to all real-world audio."
        )

    else:

        note = (
            "Metrics use a stratified random split. "
            "Speaker independence is not guaranteed because "
            "speaker IDs were not provided. "
            "Results may not generalize to all real-world audio."
        )

    # --------------------------------
    # Return training metrics
    # --------------------------------

    return {
        "samples": len(y),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "split_method": split_method,
        "accuracy": round(float(accuracy) * 100, 2),
        "precision": round(float(precision) * 100, 2),
        "recall": round(float(recall) * 100, 2),
        "f1": round(float(f1) * 100, 2),
        "confusion_matrix": cm,
        "note": note
    }


# --------------------------------
# 6. Predict audio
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
        "confidence": round(
            float(probabilities[index]) * 100, 2
        ),
        "probabilities": {
            str(c): round(float(p) * 100, 2)
            for c, p in zip(classes, probabilities)
        },
        "warning": (
            "This is an experimental baseline prediction, "
            "not forensic proof. Results may not generalize "
            "to all real-world audio."
        )
    }
