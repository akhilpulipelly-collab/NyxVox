
from pathlib import Path
import numpy as np
import librosa
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "combined_model.joblib"
DFADD_DIR = BASE_DIR / "demo_dataset"

SR = 16000


def extract_features(path):

    y, sr = librosa.load(path, sr=SR, mono=True)

    if len(y) < SR:
        raise ValueError("Audio must be at least one second long.")

    y = librosa.util.normalize(y)

    matrices = [
        librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20),
        librosa.feature.spectral_centroid(y=y, sr=sr),
        librosa.feature.spectral_rolloff(y=y, sr=sr),
        librosa.feature.zero_crossing_rate(y)
    ]

    features = []

    for matrix in matrices:
        features.extend(matrix.mean(axis=1))
        features.extend(matrix.std(axis=1))

    return np.asarray(features, dtype=np.float32)


model = joblib.load(MODEL_PATH)

fake_index = list(model.classes_).index("fake")
real_index = list(model.classes_).index("real")

results = {"real": [], "fake": []}

for label in ("real", "fake"):

    folder = DFADD_DIR / label

    for path in folder.iterdir():

        if not path.is_file():
            continue

        try:
            features = extract_features(str(path)).reshape(1, -1)

            probabilities = model.predict_proba(features)[0]

            results[label].append(probabilities)

        except Exception as e:
            print("Skipping:", path.name, "-", e)


print("\n========== DFADD PROBABILITY DIAGNOSTICS ==========")

for actual_label in ("real", "fake"):

    data = np.asarray(results[actual_label])

    if len(data) == 0:
        continue

    fake_probs = data[:, fake_index] * 100
    real_probs = data[:, real_index] * 100

    print("\nACTUAL:", actual_label.upper())
    print("Recordings:", len(data))
    print("Average REAL probability:", round(real_probs.mean(), 2), "%")
    print("Average FAKE probability:", round(fake_probs.mean(), 2), "%")
    print("Median FAKE probability:", round(np.median(fake_probs), 2), "%")
    print("Minimum FAKE probability:", round(fake_probs.min(), 2), "%")
    print("Maximum FAKE probability:", round(fake_probs.max(), 2), "%")

print("\nDIAGNOSTICS COMPLETED")
