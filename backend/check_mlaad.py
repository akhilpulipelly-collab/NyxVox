
from huggingface_hub import HfApi
from pathlib import PurePosixPath
from collections import defaultdict

api = HfApi()

files = api.list_repo_files(
    repo_id="mueller91/MLAAD-tiny",
    repo_type="dataset"
)

extensions = (".wav", ".flac", ".mp3", ".ogg")

genuine = set()
systems = defaultdict(set)

for file in files:
    if not file.lower().endswith(extensions):
        continue

    filename = PurePosixPath(file).name

    if file.startswith("original/en/"):
        genuine.add(filename)

    elif file.startswith("fake/en/"):
        parts = file.split("/")
        system = parts[2]
        systems[system].add(filename)

print("GENUINE SOURCE FILES:", len(genuine))
print("NUMBER OF TTS SYSTEMS:", len(systems))

print("\nSYSTEM-WISE ANALYSIS")
print("-" * 65)

for system, filenames in sorted(systems.items()):
    matched = len(filenames.intersection(genuine))

    print(
        f"{system}: "
        f"Fake={len(filenames)}, "
        f"Matched genuine={matched}"
    )
