
from pathlib import Path
import json
import soundfile as sf

BASE_DIR = Path("training_dataset")

real_files = list((BASE_DIR / "real").glob("*.flac"))
fake_files = list((BASE_DIR / "fake").glob("*.flac"))

manifest_path = BASE_DIR / "manifest.json"

print("GENUINE AUDIO FILES:", len(real_files))
print("FAKE AUDIO FILES:", len(fake_files))
print("TOTAL AUDIO FILES:", len(real_files) + len(fake_files))

if not manifest_path.exists():
    print("\nERROR: manifest.json is missing.")
    raise SystemExit

with open(manifest_path, "r") as f:
    manifest = json.load(f)

print("MANIFEST RECORDS:", len(manifest))

# Check speaker information
missing_speakers = sum(
    1 for item in manifest
    if not item.get("speaker_id")
)

unique_speakers = set(
    item["speaker_id"]
    for item in manifest
    if item.get("speaker_id") is not None
)

print("UNIQUE SPEAKERS:", len(unique_speakers))
print("MISSING SPEAKER IDs:", missing_speakers)

# Verify one genuine and one fake audio file
for audio_file in [real_files[0], fake_files[0]]:
    audio, sr = sf.read(audio_file)

    print("\nAudio verification:", audio_file.name)
    print("Sample rate:", sr)
    print("Duration:", round(len(audio) / sr, 2), "seconds")

if (
    len(real_files) == 500
    and len(fake_files) == 500
    and len(manifest) == 1000
    and missing_speakers == 0
):
    print("\nSUCCESS: Training dataset verified!")
else:
    print("\nWARNING: Please check the dataset.")
