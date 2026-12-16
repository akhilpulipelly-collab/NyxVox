
from pathlib import Path
import json
from collections import defaultdict

BASE_DIR = Path("training_dataset_v2")
manifest_path = BASE_DIR / "manifest.json"

with open(manifest_path, "r") as f:
    records = json.load(f)

if isinstance(records, dict):
    records = records.get("records", [])

speaker_data = defaultdict(lambda: {"real": 0, "fake": 0})

for record in records:
    speaker = record.get("speaker_id")
    label = str(record.get("label", "")).lower()

    if speaker is None:
        continue

    if label in ("real", "bonafide"):
        speaker_data[speaker]["real"] += 1
    elif label in ("fake", "spoof"):
        speaker_data[speaker]["fake"] += 1

print("\nSPEAKER DISTRIBUTION\n")

for speaker, counts in sorted(speaker_data.items()):
    total = counts["real"] + counts["fake"]

    print(f"Speaker: {speaker}")
    print(f"  Genuine: {counts['real']}")
    print(f"  Fake: {counts['fake']}")
    print(f"  Total: {total}\n")

print("TOTAL SPEAKERS:", len(speaker_data))
