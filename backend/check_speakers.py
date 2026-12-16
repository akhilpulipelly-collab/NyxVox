
from pathlib import Path
import json
from collections import defaultdict

with open("training_dataset/manifest.json", "r") as f:
    manifest = json.load(f)

speaker_counts = defaultdict(
    lambda: {"real": 0, "fake": 0}
)

for item in manifest:
    speaker = str(item["speaker_id"])
    label = item["label"]

    speaker_counts[speaker][label] += 1

print("SPEAKER DISTRIBUTION\n")

for speaker, counts in speaker_counts.items():
    total = counts["real"] + counts["fake"]

    print("Speaker:", speaker)
    print("  Genuine:", counts["real"])
    print("  Fake:", counts["fake"])
    print("  Total:", total)
    print()

print("TOTAL SPEAKERS:", len(speaker_counts))