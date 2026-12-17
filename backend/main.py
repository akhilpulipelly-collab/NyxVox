
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, BadZipFile
import shutil
import os
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ml import train_from_folders, predict_audio


# --------------------------------
# 1. Application setup
# --------------------------------

app = FastAPI(title="NyxVox API", version="0.1.0")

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
# 2. Paths and settings
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATASET_DIR = DATA_DIR / "active_dataset"

METRICS_PATH = DATA_DIR / "training_metrics.json"
MODEL_PATH = BASE_DIR / "model.joblib"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_AUDIO = {".wav", ".flac", ".ogg"}


# --------------------------------
# 3. Home and health endpoints
# --------------------------------

@app.get("/")
def home():
    return {"message": "NyxVox API is running"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists()
    }


# --------------------------------
# 4. Retrieve saved training metrics
# --------------------------------

@app.get("/api/training-metrics")
def get_training_metrics():

    if not METRICS_PATH.exists():
        return None

    try:
        with METRICS_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        raise HTTPException(
            500,
            "Could not read saved training metrics."
        )


# --------------------------------
# 5. Train model
# --------------------------------

@app.post("/api/train")
async def train(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(
            400,
            "Please upload a ZIP dataset."
        )

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    DATASET_DIR.mkdir(parents=True)

    zip_path = UPLOAD_DIR / "dataset.zip"

    with zip_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        with ZipFile(zip_path) as archive:

            # Reject unsafe ZIP paths.
            for member in archive.namelist():

                target = (DATASET_DIR / member).resolve()

                if (
                    DATASET_DIR.resolve() not in target.parents
                    and target != DATASET_DIR.resolve()
                ):
                    raise HTTPException(
                        400,
                        "Invalid ZIP contents."
                    )

            archive.extractall(DATASET_DIR)

    except BadZipFile:
        raise HTTPException(
            400,
            "The uploaded file is not a valid ZIP archive."
        )

    # Support real/ and fake/ folders at the ZIP root,
    # or inside one enclosing folder.

    candidates = [DATASET_DIR] + [
        p for p in DATASET_DIR.iterdir() if p.is_dir()
    ]

    dataset_root = next(
        (
            p for p in candidates
            if (p / "real").is_dir()
            and (p / "fake").is_dir()
        ),
        None
    )

    if dataset_root is None:
        raise HTTPException(
            400,
            "ZIP must contain real/ and fake/ folders."
        )

    try:

        # Run the existing training function.
        result = train_from_folders(str(dataset_root))

        # Save the latest training evaluation.
        with METRICS_PATH.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        print("\nTraining metrics saved:", METRICS_PATH)

        return result

    except ValueError as exc:
        raise HTTPException(400, str(exc))


# --------------------------------
# 6. Predict audio
# --------------------------------

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    suffix = Path(file.filename or "audio.wav").suffix.lower()

    if suffix not in ALLOWED_AUDIO:
        raise HTTPException(
            400,
            "For this first version, upload WAV, FLAC or OGG audio."
        )

    temp_path = None

    try:

        with NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            shutil.copyfileobj(file.file, temp)
            temp_path = temp.name

        return predict_audio(temp_path)

    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc))

    except Exception as exc:
        raise HTTPException(
            400,
            f"Could not analyze audio: {exc}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
