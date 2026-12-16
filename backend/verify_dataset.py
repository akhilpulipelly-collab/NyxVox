
from pathlib import Path
import soundfile as sf

base = Path("demo_dataset")

real_files = list((base / "real").glob("*.flac"))
fake_files = list((base / "fake").glob("*.flac"))

print("REAL VOICES:", len(real_files))
print("FAKE VOICES:", len(fake_files))
print("TOTAL:", len(real_files) + len(fake_files))

if real_files and fake_files:
    audio, sample_rate = sf.read(real_files[0])

    print("\nSample audio verification:")
    print("Filename:", real_files[0].name)
    print("Sample rate:", sample_rate)
    print("Audio duration:", round(len(audio) / sample_rate, 2), "seconds")

if len(real_files) == 100 and len(fake_files) == 100:
    print("\nSUCCESS: Dataset verified!")
else:
    print("\nWARNING: Dataset counts are incomplete.")
