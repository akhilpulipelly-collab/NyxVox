
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, BadZipFile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil
import json
import os
import uuid

from ml import train_from_folders, predict_audio


# --------------------------------
# 1. App and paths
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATASET_DIR = DATA_DIR / "active_dataset"
METRICS_PATH = DATA_DIR / "training_metrics.json"

MODEL_PATH = BASE_DIR / "model.joblib"

MAX_UPLOAD_SIZE = 500 * 1024 * 1024       # 500 MB
MAX_EXTRACTED_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB
MAX_ZIP_FILES = 50000

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="NyxVox API",
    version="0.1.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# 2. Helper functions
# --------------------------------

def save_metrics(metrics):
    """Save training metrics without leaving a partially written file."""

    temp_path = METRICS_PATH.with_name("training_metrics_temp.json")

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4, default=str)

        temp_path.replace(METRICS_PATH)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def find_dataset_folders(extract_dir):
    """
    Find real/ and fake/ folders.

    Supports:
        dataset.zip
        ├── real/
        └── fake/

    Also supports:
        dataset.zip
        └── dataset/
            ├── real/
            └── fake/
    """

    if (extract_dir / "real").is_dir() and (extract_dir / "fake").is_dir():
        return extract_dir / "real", extract_dir / "fake"

    for child in extract_dir.iterdir():
        if child.is_dir():
            real_dir = child / "real"
            fake_dir = child / "fake"

            if real_dir.is_dir() and fake_dir.is_dir():
                return real_dir, fake_dir

    raise ValueError(
        "ZIP must contain real/ and fake/ folders, "
        "either at its root or inside one parent folder."
    )


def validate_zip_entry(info):
    """Reject unsafe ZIP paths and symbolic links."""

    name = info.filename

    if not name or "\\" in name:
        raise ValueError("ZIP contains an invalid file path.")

    path = PurePosixPath(name)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError("ZIP contains an unsafe file path.")

    if path.parts and ":" in path.parts[0]:
        raise ValueError("ZIP contains an unsafe file path.")

    # Detect symbolic links from Unix ZIP metadata.
    unix_mode = (info.external_attr >> 16) & 0o170000

    if unix_mode == 0o120000:
        raise ValueError("ZIP symbolic links are not allowed.")


def extract_zip_safely(zip_path, destination):
    """Validate and extract a ZIP while enforcing size limits."""

    with ZipFile(zip_path, "r") as archive:

        entries = archive.infolist()

        if len(entries) > MAX_ZIP_FILES:
            raise ValueError("ZIP contains too many files.")

        total_size = 0

        for info in entries:
            validate_zip_entry(info)

            if info.file_size < 0:
                raise ValueError("ZIP contains an invalid file size.")

            total_size += info.file_size

            if info.file_size > MAX_EXTRACTED_SIZE:
                raise ValueError("A file inside the ZIP is too large.")

        if total_size > MAX_EXTRACTED_SIZE:
            raise ValueError(
                "Extracted dataset exceeds the 2 GB size limit."
            )

        bad_file = archive.testzip()

        if bad_file:
            raise ValueError("ZIP is corrupted.")

        destination.mkdir(parents=True, exist_ok=True)

        for info in entries:

            relative_path = PurePosixPath(info.filename)

            target = destination.joinpath(*relative_path.parts)

            # Final path must remain inside destination.
            try:
                target.resolve().relative_to(destination.resolve())
            except ValueError:
                raise ValueError("ZIP contains an unsafe file path.")

            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)

            with archive.open(info, "r") as source:
                with open(target, "wb") as output:
                    shutil.copyfileobj(source, output)


# --------------------------------
# 3. Home
# --------------------------------

@app.get("/")
def home():
    return {"message": "NyxVox API is running"}


# --------------------------------
# 4. Health check
# --------------------------------

@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists()
    }


# --------------------------------
# 5. Training metrics
# --------------------------------

@app.get("/api/training-metrics")
def get_training_metrics():

    if not METRICS_PATH.exists():
        return {
            "available": False,
            "message": "No training metrics available yet."
        }

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        return {
            "available": True,
            "metrics": metrics
        }

    except (OSError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Could not read training metrics."
        )


# --------------------------------
# 6. Upload dataset and train
# --------------------------------

@app.post("/api/train")
async def train(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".zip":
        raise HTTPException(
            status_code=400,
            detail="Please upload a ZIP dataset."
        )

    upload_path = UPLOAD_DIR / f"dataset_{uuid.uuid4().hex}.zip"

    candidate_dir = DATA_DIR / f"candidate_{uuid.uuid4().hex}"
    backup_dir = DATA_DIR / f"backup_{uuid.uuid4().hex}"

    dataset_moved = False
    previous_dataset_backed_up = False

    try:

        # Save upload in chunks and enforce upload size.
        uploaded_size = 0

        with open(upload_path, "wb") as destination:

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                uploaded_size += len(chunk)

                if uploaded_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="ZIP upload exceeds the 500 MB limit."
                    )

                destination.write(chunk)

        if uploaded_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded ZIP file is empty."
            )

        # Extract into a temporary candidate directory.
        try:
            extract_zip_safely(upload_path, candidate_dir)

            real_dir, fake_dir = find_dataset_folders(candidate_dir)

            real_files = [
                p for p in real_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS
            ]

            fake_files = [
                p for p in fake_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS
            ]

            if not real_files or not fake_files:
                raise ValueError(
                    "Both real/ and fake/ folders must contain "
                    "at least one supported audio file."
                )

        except (BadZipFile, OSError, ValueError) as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid dataset ZIP: {str(e)}"
            )

        # Move the old dataset aside only after validation.
        if DATASET_DIR.exists():
            DATASET_DIR.replace(backup_dir)
            previous_dataset_backed_up = True

        # Move the validated candidate into the active location.
        candidate_dir.replace(DATASET_DIR)
        dataset_moved = True

        # Locate the real/fake directories in the active dataset.
        real_dir, fake_dir = find_dataset_folders(DATASET_DIR)

        # Train using the existing ML implementation.
        metrics = train_from_folders(real_dir, fake_dir)

        # Save metrics after successful training.
        save_metrics(metrics)

        # Training succeeded. The previous dataset is no longer needed.
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        return {
            "message": "Model trained successfully!",
            "metrics": metrics
        }

    except HTTPException:
        # Restore the old dataset if it was replaced.
        if dataset_moved and DATASET_DIR.exists():
            shutil.rmtree(DATASET_DIR)

        if previous_dataset_backed_up and backup_dir.exists():
            backup_dir.replace(DATASET_DIR)

        raise

    except Exception as e:
        # Restore the old dataset if training failed.
        if dataset_moved and DATASET_DIR.exists():
            shutil.rmtree(DATASET_DIR)

        if previous_dataset_backed_up and backup_dir.exists():
            backup_dir.replace(DATASET_DIR)

        raise HTTPException(
            status_code=500,
            detail=f"Training failed: {str(e)}"
        )

    finally:
        await file.close()

        if upload_path.exists():
            upload_path.unlink()

        if candidate_dir.exists():
            shutil.rmtree(candidate_dir)

        if backup_dir.exists():
            shutil.rmtree(backup_dir)


# --------------------------------
# 7. Predict audio
# --------------------------------

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please select an audio file."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only WAV, FLAC and OGG files are supported."
        )

    temp_path = None

    try:

        with NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_path = Path(temp_file.name)

            uploaded_size = 0

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                uploaded_size += len(chunk)

                if uploaded_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Audio upload exceeds the 500 MB limit."
                    )

                temp_file.write(chunk)

        if uploaded_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty."
            )

        result = predict_audio(temp_path)

        return result

    except HTTPException:
        raise

    except FileNotFoundError:
        raise HTTPException(
            status_code=400,
            detail="Model not found. Please train the model first."
        )

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:
        await file.close()

        if temp_path and temp_path.exists():
            temp_path.unlink()
