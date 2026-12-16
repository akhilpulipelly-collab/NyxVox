
from pathlib import Path
import joblib
import numpy as np

from collections import Counter
from ml import extract_features, MODEL_PATH

BASE_DIR = Path("demo_dataset")

model = joblib.load(MODEL_PATH)

X = []
labels = []
filenames = []

for label in ["real", "fake"]:

    folder = BASE_DIR / label

    for audio in folder.iterdir():

        if audio.suffix.lower() not in [".wav", ".flac", ".ogg"]:
            continue

        try:
            features = extract_features(str(audio))

            X.append(features)
            labels.append(label)
            filenames.append(audio.name)

        except Exception as e:
            print("Skipping:", audio.name, e)

X = np.vstack(X)

predictions = model.predict(X)
probabilities = model.predict_proba(X)

print("\nMODEL CLASSES:", model.classes_)

print("\nPREDICTION COUNTS:")
print(Counter(predictions))

print("\nAVERAGE PREDICTION PROBABILITIES:")

for actual_label in ["real", "fake"]:

    indices = [
        i for i, label in enumerate(labels)
        if label == actual_label
    ]

    average = probabilities[indices].mean(axis=0)

    print("\nActual:", actual_label.upper())

    for cls, probability in zip(model.classes_, average):
        print(
            cls,
            ":",
            round(float(probability) * 100, 2),
            "%"
        )

print("\nSAMPLE PREDICTIONS:")

for i in range(min(10, len(X))):

    print(
        filenames[i],
        "| Actual:", labels[i],
        "| Predicted:", predictions[i],
        "| Probabilities:",
        probabilities[i]
    )
