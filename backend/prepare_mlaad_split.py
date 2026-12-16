
from huggingface_hub import HfApi
from pathlib import PurePosixPath
from collections import defaultdict, Counter
import random
import json
import re

DATASET = "mueller91/MLAAD-tiny"
SEED = 42

api = HfApi()

files = api.list_repo_files(
    repo_id=DATASET,
    repo_type="dataset"
)

extensions = (".wav", ".flac", ".mp3", ".ogg")

genuine = set()
fake_by_source = defaultdict(dict)


# Extract book name from an audio filename.
# Example:
# dorothy_and_wizard_oz_01_f000006.wav
# becomes:
# dorothy_and_wizard_oz

def get_book(filename):
    stem = filename.rsplit(".", 1)[0]

    # Remove the final audio segment number.
    stem = re.sub(r"_f\d+$", "", stem)

    # Remove chapter number and optional quality/author suffix.
    return re.sub(r"_\d+.*$", "", stem)


# Extract chapter name.
# Example:
# dorothy_and_wizard_oz_01_f000006.wav
# becomes:
# dorothy_and_wizard_oz_01

def get_chapter(filename):
    stem = filename.rsplit(".", 1)[0]

    # Remove only the audio segment number.
    return re.sub(r"_f\d+$", "", stem)


# Collect genuine filenames and fake paths by source and system.

for file in files:
    if not file.lower().endswith(extensions):
        continue

    filename = PurePosixPath(file).name

    if file.startswith("original/en/"):
        genuine.add(filename)

    elif file.startswith("fake/en/"):
        parts = file.split("/")
        system = parts[2]
        fake_by_source[filename][system] = file


# Keep sources having both genuine and fake audio.

sources = sorted(genuine.intersection(fake_by_source))

# Get all TTS systems.

systems = sorted({
    system
    for source in sources
    for system in fake_by_source[source]
})

rng = random.Random(SEED)


# STEP 1: Divide TTS systems into two disjoint groups.

systems_copy = systems.copy()
rng.shuffle(systems_copy)

train_systems = set(systems_copy[:32])
test_systems = set(systems_copy[32:])


# STEP 2: Group source recordings by book.

book_sources = defaultdict(list)

for source in sources:
    book = get_book(source)
    book_sources[book].append(source)

print("\nBOOK GROUP VERIFICATION")
print("-----------------------")

for book, book_files in sorted(book_sources.items()):
    print(f"\nBOOK: {book}")
    print("Number of recordings:", len(book_files))
    print("Examples:", book_files[:3])

# STEP 3: Divide BOOKS, not individual recordings.

books = sorted(book_sources.keys())
rng.shuffle(books)

mid = len(books) // 2

train_books = set(books[:mid])
test_books = set(books[mid:])


# Collect source filenames belonging to each book group.

train_sources = [
    source
    for book in train_books
    for source in book_sources[book]
]

test_sources = [
    source
    for book in test_books
    for source in book_sources[book]
]


# STEP 4: Create genuine/fake pairs.

def create_pairs(source_list, allowed_systems):
    pairs = []

    for source in sorted(source_list):

        available = [
            system
            for system in fake_by_source[source]
            if system in allowed_systems
        ]

        if not available:
            continue

        system = rng.choice(sorted(available))

        pairs.append({
            "source_filename": source,
            "genuine_path": f"original/en/{source}",
            "fake_path": fake_by_source[source][system],
            "tts_system": system
        })

    return pairs


train_pairs = create_pairs(train_sources, train_systems)
test_pairs = create_pairs(test_sources, test_systems)


# STEP 5: Prepare manifest.

manifest = {
    "seed": SEED,
    "train_systems": sorted(train_systems),
    "test_systems": sorted(test_systems),
    "train": train_pairs,
    "test": test_pairs
}

with open("mlaad_split_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)


# STEP 6: Verify that there is no leakage.

train_pair_sources = {
    pair["source_filename"] for pair in train_pairs
}

test_pair_sources = {
    pair["source_filename"] for pair in test_pairs
}

train_chapters = {
    get_chapter(pair["source_filename"]) for pair in train_pairs
}

test_chapters = {
    get_chapter(pair["source_filename"]) for pair in test_pairs
}

train_used_books = {
    get_book(pair["source_filename"]) for pair in train_pairs
}

test_used_books = {
    get_book(pair["source_filename"]) for pair in test_pairs
}


# STEP 7: Print results.

print("\nMLAAD SPLIT SUMMARY")
print("-------------------")

print("Total TTS systems:", len(systems))
print("Training systems:", len(train_systems))
print("Testing systems:", len(test_systems))

print("Total books:", len(books))
print("Training books:", len(train_books))
print("Testing books:", len(test_books))

print("\nTRAINING PAIRS:", len(train_pairs))
print("TESTING PAIRS:", len(test_pairs))

print("\nTRAINING LABEL COUNTS:")
print("Genuine:", len(train_pairs))
print("Fake:", len(train_pairs))

print("\nTESTING LABEL COUNTS:")
print("Genuine:", len(test_pairs))
print("Fake:", len(test_pairs))

print("\nLEAKAGE VERIFICATION")
print("--------------------")

print("Overlapping source files:",
      len(train_pair_sources & test_pair_sources))

print("Overlapping chapters:",
      len(train_chapters & test_chapters))

print("Overlapping books:",
      len(train_used_books & test_used_books))

print("Overlapping TTS systems:",
      len(train_systems & test_systems))

print("\nTRAINING TTS DISTRIBUTION:")
print(Counter(pair["tts_system"] for pair in train_pairs))

print("\nTESTING TTS DISTRIBUTION:")
print(Counter(pair["tts_system"] for pair in test_pairs))

print("\nMANIFEST SAVED: mlaad_split_manifest.json")
