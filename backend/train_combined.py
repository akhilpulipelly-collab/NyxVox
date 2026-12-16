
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


# --------------------------------
# 1. Paths and settings
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

ASV_DIR = BASE_DIR / "training_dataset_v2"
ASV_MANIFEST = ASV_DIR / "manifest.json"

MLAAD_MANIFEST = BASE_DIR / "mlaad_download_manifest.json"

MODEL_PATH = BASE_DIR / "combined_model.joblib"

SR = 16000


# --------------------------------
# 2. Extract audio features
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
# 3. Load ASVspoof dataset
# --------------------------------

print("\nLOADING ASVSPOOF DATASET")

with open(ASV_MANIFEST, "r") as f:
    asv_records = json.load(f)

asv_features = []
asv_labels = []
asv_speakers = []

for i, record in enumerate(asv_records):

    filename = record["filename"]
    label = record["label"]
    speaker = record["speaker_id"]

    audio_path = ASV_DIR / label / filename

    if not audio_path.exists():
        print("Missing:", audio_path)
        continue

    try:
        features = extract_features(audio_path)

        asv_features.append(features)
        asv_labels.append(label)
        asv_speakers.append(speaker)

    except Exception as e:
        print("Skipping:", filename, "-", e)

    if (i + 1) % 500 == 0:
        print("ASVspoof processed:", i + 1)


X_asv = np.vstack(asv_features)
y_asv = np.asarray(asv_labels)
groups = np.asarray(asv_speakers)

print("\nASVSPOOF FEATURE EXTRACTION COMPLETED")
print("Recordings:", len(y_asv))
print("Speakers:", len(set(groups)))


# --------------------------------
# 4. Speaker-independent split
# --------------------------------

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.20,
    random_state=42
)

selected_split = None

for train_idx, test_idx in splitter.split(
    X_asv,
    y_asv,
    groups
):

    if (
        len(np.unique(y_asv[train_idx])) == 2
        and len(np.unique(y_asv[test_idx])) == 2
    ):
        selected_split = (train_idx, test_idx)
        break

if selected_split is None:
    raise ValueError("Could not create a valid ASVspoof split.")

train_idx, test_idx = selected_split

X_asv_train = X_asv[train_idx]
y_asv_train = y_asv[train_idx]

X_asv_test = X_asv[test_idx]
y_asv_test = y_asv[test_idx]

train_speakers = set(groups[train_idx])
test_speakers = set(groups[test_idx])

if train_speakers.intersection(test_speakers):
    raise ValueError("Speaker leakage detected!")

print("\nASVSPOOF SPLIT")
print("Training recordings:", len(y_asv_train))
print("Validation recordings:", len(y_asv_test))
print("Training speakers:", len(train_speakers))
print("Validation speakers:", len(test_speakers))
print("Overlapping speakers:", len(train_speakers & test_speakers))


# --------------------------------
# 5. Load MLAAD training pairs
# --------------------------------

print("\nLOADING MLAAD TRAINING DATASET")

with open(MLAAD_MANIFEST, "r") as f:
    mlaad_data = json.load(f)

mlaad_records = mlaad_data["train"]

mlaad_features = []
mlaad_labels = []

for i, record in enumerate(mlaad_records):

    real_path = BASE_DIR / record["real_local"]
    fake_path = BASE_DIR / record["fake_local"]

    try:

        real_features = extract_features(real_path)
        fake_features = extract_features(fake_path)

        mlaad_features.append(real_features)
        mlaad_labels.append("real")

        mlaad_features.append(fake_features)
        mlaad_labels.append("fake")

    except Exception as e:
        print(
            "Skipping pair:",
            record["source_filename"],
            "-",
            e
        )

    if (i + 1) % 250 == 0:
        print("MLAAD pairs processed:", i + 1)


if not mlaad_features:
    raise ValueError("No MLAAD training features were extracted.")

X_mlaad = np.vstack(mlaad_features)
y_mlaad = np.asarray(mlaad_labels)

print("\nMLAAD FEATURE EXTRACTION COMPLETED")
print("Training recordings:", len(y_mlaad))
print("Training pairs processed:", len(y_mlaad) // 2)


# --------------------------------
# 6. Combine training datasets
# --------------------------------

X_train = np.vstack([
    X_asv_train,
    X_mlaad
])

y_train = np.concatenate([
    y_asv_train,
    y_mlaad
])

print("\n========== COMBINED DATASET ==========")

print("Total training recordings:", len(y_train))
print("Genuine recordings:", np.sum(y_train == "real"))
print("Fake recordings:", np.sum(y_train == "fake"))

print("ASVspoof validation recordings:", len(y_asv_test))

if len(np.unique(y_train)) != 2:
    raise ValueError("Combined training data must contain both classes.")


# --------------------------------
# 7. Train Random Forest
# --------------------------------

print("\nTRAINING COMBINED RANDOM FOREST MODEL...")

model = RandomForestClassifier(
    n_estimators=250,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# --------------------------------
# 8. Evaluate on ASVspoof validation
# --------------------------------

print("\nEVALUATING ON UNSEEN ASVSPOOF SPEAKERS")

predictions = model.predict(X_asv_test)

accuracy = accuracy_score(y_asv_test, predictions)

precision = precision_score(
    y_asv_test,
    predictions,
    pos_label="fake",
    zero_division=0
)

recall = recall_score(
    y_asv_test,
    predictions,
    pos_label="fake",
    zero_division=0
)

f1 = f1_score(
    y_asv_test,
    predictions,
    pos_label="fake",
    zero_division=0
)

cm = confusion_matrix(
    y_asv_test,
    predictions,
    labels=["real", "fake"]
)

print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nConfusion Matrix:")
print(cm)


# --------------------------------
# 9. Save new model
# --------------------------------

joblib.dump(model, MODEL_PATH)

print("\nNEW COMBINED MODEL SAVED!")
print("Location:", MODEL_PATH)

print("\nExisting model.joblib was not modified.")
