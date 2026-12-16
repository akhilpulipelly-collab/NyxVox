
from datasets import load_dataset, Audio
from pathlib import Path
import soundfile as sf
import io
import json

DATASET_NAME = "Bisher/ASVspoof_2019_LA"
SAMPLES_PER_CLASS = 2000

BASE_DIR = Path("training_dataset_v2")
REAL_DIR = BASE_DIR / "real"
FAKE_DIR = BASE_DIR / "fake"

REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)

counts = {
    "bonafide": 0,
    "spoof": 0
}

manifest = []

print("Connecting to ASVspoof 2019...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

dataset = dataset.cast_column(
    "audio",
    Audio(decode=False)
)

print("Dataset loaded. Downloading recordings...")

for row in dataset:

    label = row["key"]

    # Convert numeric ClassLabel into its name
    if isinstance(label, int):
        label = dataset.features["key"].int2str(label)

    label = str(label).lower()

    if label not in counts:
        continue

    # Stop when both categories reach 500
    if all(
        count >= SAMPLES_PER_CLASS
        for count in counts.values()
    ):
        break

    if counts[label] >= SAMPLES_PER_CLASS:
        continue

    audio = row["audio"]

    try:
        if audio["bytes"] is not None:
            audio_data = io.BytesIO(audio["bytes"])
        elif audio["path"] is not None:
            audio_data = audio["path"]
        else:
            continue

        audio_array, sample_rate = sf.read(audio_data)

        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        if label == "bonafide":
            folder = REAL_DIR
            output_label = "real"
        else:
            folder = FAKE_DIR
            output_label = "fake"

        filename = (
            f"{output_label}_{counts[label] + 1:04d}.flac"
        )

        output_path = folder / filename

        sf.write(
            str(output_path),
            audio_array,
            sample_rate,
            format="FLAC"
        )

        counts[label] += 1

        manifest.append({
            "filename": filename,
            "label": output_label,
            "speaker_id": row["speaker_id"],
            "system_id": row["system_id"]
        })

        print(
            f"{output_label}: "
            f"{counts[label]}/{SAMPLES_PER_CLASS}"
        )

    except Exception as exc:
        print("Skipping audio:", exc)

with open(BASE_DIR / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=4)

print("\nDownload completed!")
print("Genuine recordings:", counts["bonafide"])
print("Fake recordings:", counts["spoof"])
print("Total:", sum(counts.values()))
print("Dataset location:", BASE_DIR.resolve())
