
import json
from pathlib import Path

files = [
    "training_dataset_v2/manifest.json",
    "mlaad_download_manifest.json"
]

for filename in files:
    print("\nFILE:", filename)

    with open(filename, "r") as f:
        data = json.load(f)

    print("TYPE:", type(data).__name__)

    if isinstance(data, list):
        print("FIRST RECORD:", data[0])

    elif isinstance(data, dict):
        print("KEYS:", list(data.keys()))

        for key, value in data.items():
            if isinstance(value, list) and value:
                print("FIRST", key, "RECORD:", value[0])
                break
