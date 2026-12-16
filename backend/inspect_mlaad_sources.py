
import json
import re
from collections import Counter

with open("mlaad_split_manifest.json", "r", encoding="utf-8") as f:
    manifest = json.load(f)

def get_chapter(filename):
    stem = filename.rsplit(".", 1)[0]
    return re.sub(r"_f\d+$", "", stem)


def get_book(filename):
    stem = filename.rsplit(".", 1)[0]
    return re.sub(r"_\d+_f\d+$", "", stem)

train = manifest["train"]
test = manifest["test"]

train_chapters = {
    get_chapter(p["source_filename"]) for p in train
}
test_chapters = {
    get_chapter(p["source_filename"]) for p in test
}

train_books = {
    get_book(p["source_filename"]) for p in train
}
test_books = {
    get_book(p["source_filename"]) for p in test
}

print("TRAINING CHAPTERS:", len(train_chapters))
print("TESTING CHAPTERS:", len(test_chapters))
print("OVERLAPPING CHAPTERS:", len(train_chapters & test_chapters))

print("\nTRAINING BOOKS:", len(train_books))
print("TESTING BOOKS:", len(test_books))
print("OVERLAPPING BOOKS:", len(train_books & test_books))

print("\nTRAINING TTS SYSTEM DISTRIBUTION:")
print(Counter(p["tts_system"] for p in train))

print("\nTESTING TTS SYSTEM DISTRIBUTION:")
print(Counter(p["tts_system"] for p in test))
