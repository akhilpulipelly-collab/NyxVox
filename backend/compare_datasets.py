
from pathlib import Path
import numpy as np
import librosa

DATASETS = {
    "ASVSPOOF": Path("training_dataset_v2"),
    "DFADD": Path("demo_dataset")
}

def inspect_dataset(name, dataset_path):
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    for label in ["real", "fake"]:
        folder = dataset_path / label

        durations = []
        volumes = []
        sample_rates = []
        mfcc_values = []

        for audio in list(folder.glob("*.flac"))[:100]:
            try:
                y, sr = librosa.load(
                    str(audio),
                    sr=None,
                    mono=True
                )

                durations.append(len(y) / sr)
                volumes.append(float(np.sqrt(np.mean(y ** 2))))
                sample_rates.append(sr)

                y = librosa.resample(
                    y,
                    orig_sr=sr,
                    target_sr=16000
                )

                mfcc = librosa.feature.mfcc(
                    y=y,
                    sr=16000,
                    n_mfcc=20
                )

                mfcc_values.append(mfcc.mean(axis=1))

            except Exception as e:
                print("Skipping:", audio.name, e)

        if not durations:
            print(label, ": No usable audio")
            continue

        print(f"\n{label.upper()}")

        print("Files inspected:", len(durations))
        print("Average duration:", round(np.mean(durations), 2), "seconds")
        print("Average volume:", round(np.mean(volumes), 5))
        print("Sample rates:", set(sample_rates))

        average_mfcc = np.mean(mfcc_values, axis=0)

        print("Average MFCC values:")
        print(np.round(average_mfcc, 2))


for name, path in DATASETS.items():
    inspect_dataset(name, path)
