
from pathlib import Path
import joblib
import numpy as np
import librosa
from collections import Counter

from ml import MODEL_PATH, SR

MODEL = joblib.load(MODEL_PATH)

def extract_features(audio_path, normalize_audio):
    y, sr = librosa.load(
        str(audio_path),
        sr=SR,
        mono=True
    )

    if len(y) < SR:
        raise ValueError("Audio too short")

    # Experiment: compare with and without normalization
    if normalize_audio:
        y = librosa.util.normalize(y)

    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=20
    )

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    features = []

    for matrix in (mfcc, centroid, rolloff, zcr):
        features.extend(matrix.mean(axis=1).tolist())
        features.extend(matrix.std(axis=1).tolist())

    return np.asarray(features, dtype=np.float32)


def evaluate(normalize_audio):
    X = []
    labels = []

    for label in ["real", "fake"]:
        folder = Path("demo_dataset") / label

        for audio in folder.glob("*.flac"):
            try:
                X.append(
                    extract_features(audio, normalize_audio)
                )
                labels.append(label)

            except Exception as e:
                print("Skipping:", audio.name, e)

    X = np.vstack(X)

    predictions = MODEL.predict(X)

    actual = np.array(labels)
    predicted = np.array(predictions)

    accuracy = np.mean(actual == predicted) * 100

    fake_indices = actual == "fake"
    fake_recall = np.mean(
        predicted[fake_indices] == "fake"
    ) * 100

    print("\nNormalization:", normalize_audio)
    print("Predictions:", Counter(predictions))
    print("Accuracy:", round(accuracy, 2), "%")
    print("Fake detection recall:", round(fake_recall, 2), "%")


print("CURRENT MODEL: NORMALIZATION EXPERIMENT")

evaluate(True)
evaluate(False)
