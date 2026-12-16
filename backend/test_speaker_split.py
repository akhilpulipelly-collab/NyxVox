
import json
from pathlib import Path
from collections import Counter
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path("training_dataset_v2")

with open(BASE_DIR / "manifest.json", "r") as f:
    records = json.load(f)

labels = [r["label"] for r in records]
groups = [r["speaker_id"] for r in records]

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.20,
    random_state=42
)

for train_idx, test_idx in splitter.split(
    records, labels, groups
):
    train_records = [records[i] for i in train_idx]
    test_records = [records[i] for i in test_idx]

    train_labels = Counter(r["label"] for r in train_records)
    test_labels = Counter(r["label"] for r in test_records)

    if len(train_labels) == 2 and len(test_labels) == 2:
        break
else:
    raise ValueError("Could not find a split containing both classes.")

train_speakers = {r["speaker_id"] for r in train_records}
test_speakers = {r["speaker_id"] for r in test_records}

print("TRAINING RECORDINGS:", len(train_records))
print("TESTING RECORDINGS:", len(test_records))

print("\nTRAINING LABELS:", dict(train_labels))
print("TESTING LABELS:", dict(test_labels))

print("\nTRAINING SPEAKERS:", sorted(train_speakers))
print("TESTING SPEAKERS:", sorted(test_speakers))

print("\nOVERLAPPING SPEAKERS:", train_speakers & test_speakers)
