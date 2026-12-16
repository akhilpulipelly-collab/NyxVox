
import json
import re
import shutil
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

# Dataset details
REPO_ID = "mueller91/MLAAD-tiny"
REPO_TYPE = "dataset"

BASE_DIR = Path(__file__).resolve().parent
SPLIT_MANIFEST = BASE_DIR / "mlaad_split_manifest.json"
OUTPUT_DIR = BASE_DIR / "mlaad_dataset"
DOWNLOAD_MANIFEST = BASE_DIR / "mlaad_download_manifest.json"


def safe_name(name):
    """Make a filename safe for Windows."""
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", name)


def download_file(repo_path, destination):
    """Download one file, reusing existing files when possible."""

    if destination.exists() and destination.stat().st_size > 0:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(3):
        try:
            cached_path = hf_hub_download(
                repo_id=REPO_ID,
                repo_type=REPO_TYPE,
                filename=repo_path
            )

            shutil.copy2(cached_path, destination)
            return

        except Exception as error:
            print(f"\nDownload failed: {repo_path}")
            print(f"Attempt {attempt + 1}/3: {error}")

            if attempt == 2:
                raise

            time.sleep(3)


def main():
    if not SPLIT_MANIFEST.exists():
        raise FileNotFoundError(
            "mlaad_split_manifest.json not found!"
        )

    with open(SPLIT_MANIFEST, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    download_records = {
        "train": [],
        "test": []
    }

    total = sum(len(manifest[split]) * 2 for split in ("train", "test"))
    completed = 0

    print("MLAAD DOWNLOAD STARTED")
    print("----------------------")
    print("Total audio files:", total)

    for split in ("train", "test"):
        print(f"\nDownloading {split.upper()} files...")

        for pair in manifest[split]:
            source = pair["source_filename"]
            system = pair["tts_system"]

            real_repo_path = pair["genuine_path"]
            fake_repo_path = pair["fake_path"]

            real_name = source
            fake_name = (
                f"{Path(source).stem}__{safe_name(system)}"
                f"{Path(source).suffix}"
            )

            real_destination = (
                OUTPUT_DIR / split / "real" / real_name
            )

            fake_destination = (
                OUTPUT_DIR / split / "fake" / fake_name
            )

            download_file(real_repo_path, real_destination)
            completed += 1

            if completed % 50 == 0:
                print(f"Downloaded {completed}/{total}")

            download_file(fake_repo_path, fake_destination)
            completed += 1

            download_records[split].append({
                "source_filename": source,
                "tts_system": system,
                "real_local": str(
                    real_destination.relative_to(BASE_DIR)
                ),
                "fake_local": str(
                    fake_destination.relative_to(BASE_DIR)
                )
            })

            if completed % 50 == 0:
                print(f"Downloaded {completed}/{total}")

    with open(DOWNLOAD_MANIFEST, "w", encoding="utf-8") as file:
        json.dump(download_records, file, indent=4)

    print("\nDOWNLOAD COMPLETED!")
    print("-------------------")

    for split in ("train", "test"):
        print(f"{split.upper()} pairs:", len(download_records[split]))

    print("Total audio files:", completed)
    print("Dataset folder:", OUTPUT_DIR)
    print("Download manifest:", DOWNLOAD_MANIFEST)


if __name__ == "__main__":
    main()
