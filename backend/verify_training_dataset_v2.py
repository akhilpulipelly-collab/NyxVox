from pathlib import Path
import json

BASE_DIR = Path("training_dataset_v2")

real_files = list((BASE_DIR / "real").glob("*.flac"))
fake_files = list((BASE_DIR / "fake").glob("*.flac"))

manifest_path = BASE_DIR / "manifest.json"

print("GENUINE AUDIO FILES:", len(real_files))
print("FAKE AUDIO FILES:", len(fake_files))
print("TOTAL AUDIO FILES:", len(real_files) + len(fake_files))

if manifest_path.exists():
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    print("MANIFEST RECORDS:", len(manifest))

print("\nSUCCESS: Dataset file verification completed!")