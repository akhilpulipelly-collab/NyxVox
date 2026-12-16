
from datasets import load_dataset, Audio
from pathlib import Path
import soundfile as sf
import io

DATASET_NAME = "SpeechAntiSpoofingBenchmarks/DFADD"
SAMPLES_PER_CLASS = 100

BASE_DIR = Path("demo_dataset")
REAL_DIR = BASE_DIR / "real"
FAKE_DIR = BASE_DIR / "fake"

REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)

counts = {
    "bonafide": 0,
    "spoof": 0
}

print("Connecting to Hugging Face...")

dataset = load_dataset(
    DATASET_NAME,
    split="test",
    streaming=True
)

# Disable automatic audio decoding
dataset = dataset.cast_column(
    "audio",
    Audio(decode=False)
)

print("Dataset features:", dataset.features)
print("Downloading audio samples...")

for row in dataset:

    label = row["label"]

    # Convert numeric labels to their names
    if isinstance(label, int):
        label = dataset.features["label"].int2str(label)

    label = str(label).lower()

    if label not in counts:
        continue

    # Skip completed categories
    if counts[label] >= SAMPLES_PER_CLASS:
        if all(
            count >= SAMPLES_PER_CLASS
            for count in counts.values()
        ):
            break
        continue

    audio = row["audio"]

    # Read audio without TorchCodec
    if audio["bytes"] is not None:
        audio_data = io.BytesIO(audio["bytes"])
    elif audio["path"] is not None:
        audio_data = audio["path"]
    else:
        print("Audio data unavailable. Skipping.")
        continue

    audio_array, sample_rate = sf.read(audio_data)

    # Choose folder
    if label == "bonafide":
        output_folder = REAL_DIR
    else:
        output_folder = FAKE_DIR

    filename = f"{label}_{counts[label] + 1:03d}.flac"

    output_path = output_folder / filename

    # Save audio as FLAC
    sf.write(
        str(output_path),
        audio_array,
        sample_rate,
        format="FLAC"
    )

    counts[label] += 1

    print(
        f"Downloaded {label}: "
        f"{counts[label]}/{SAMPLES_PER_CLASS}"
    )

    if all(
        count >= SAMPLES_PER_CLASS
        for count in counts.values()
    ):
        break

print("\nDownload completed!")

print("Genuine samples:", counts["bonafide"])
print("Fake samples:", counts["spoof"])
print("Dataset location:", BASE_DIR.resolve())
