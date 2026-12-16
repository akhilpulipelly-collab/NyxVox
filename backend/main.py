from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, BadZipFile
import shutil
import os
from fastapi.responses import FileResponse

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ml import train_from_folders, predict_audio

app = FastAPI(title="NyxVox API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
DATASET_DIR = DATA_DIR / "active_dataset"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_AUDIO = {".wav", ".flac", ".ogg"}
# Demo dataset location
DEMO_DATASET_DIR = Path(__file__).resolve().parent / "demo_dataset"

@app.get("/")
def home():
    return {"message": "NyxVox API is running"}

@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": Path("model.joblib").exists()}

@app.post("/api/train")
async def train(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, "Please upload a ZIP dataset.")
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True)
    zip_path = UPLOAD_DIR / "dataset.zip"
    with zip_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        with ZipFile(zip_path) as archive:
            # Reject paths that could write outside the dataset folder.
            for member in archive.namelist():
                target = (DATASET_DIR / member).resolve()
                if DATASET_DIR.resolve() not in target.parents and target != DATASET_DIR.resolve():
                    raise HTTPException(400, "Invalid ZIP contents.")
            archive.extractall(DATASET_DIR)
    except BadZipFile:
        raise HTTPException(400, "The uploaded file is not a valid ZIP archive.")
    # Support either real/ and fake/ at ZIP root, or one enclosing folder.
    candidates = [DATASET_DIR] + [p for p in DATASET_DIR.iterdir() if p.is_dir()]
    dataset_root = next((p for p in candidates if (p / "real").is_dir() and (p / "fake").is_dir()), None)
    if dataset_root is None:
        raise HTTPException(400, "ZIP must contain real/ and fake/ folders.")
    try:
        result = train_from_folders(str(dataset_root))
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in ALLOWED_AUDIO:
        raise HTTPException(400, "For this first version, upload WAV, FLAC or OGG audio.")
    temp_path = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            shutil.copyfileobj(file.file, temp)
            temp_path = temp.name
        return predict_audio(temp_path)
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc))
    except Exception as exc:
        raise HTTPException(400, f"Could not analyze audio: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/api/demo-dataset")
def get_demo_dataset():

    real_dir = DEMO_DATASET_DIR / "real"
    fake_dir = DEMO_DATASET_DIR / "fake"

    if not real_dir.is_dir() or not fake_dir.is_dir():
        raise HTTPException(404, "Demo dataset not found.")

    real_files = sorted(real_dir.glob("*.flac"))
    fake_files = sorted(fake_dir.glob("*.flac"))

    return {
        "total_samples": len(real_files) + len(fake_files),
        "real_count": len(real_files),
        "fake_count": len(fake_files),

        "samples": [
            {
                "filename": file.name,
                "label": "real",
                "audio_url": f"/api/demo-dataset/real/{file.name}"
            }
            for file in real_files
        ] + [
            {
                "filename": file.name,
                "label": "fake",
                "audio_url": f"/api/demo-dataset/fake/{file.name}"
            }
            for file in fake_files
        ]
    }


@app.get("/api/demo-dataset/{category}/{filename}")
def play_demo_audio(category: str, filename: str):

    if category not in {"real", "fake"}:
        raise HTTPException(400, "Invalid audio category.")

    if not filename.endswith(".flac") or Path(filename).name != filename:
        raise HTTPException(400, "Invalid filename.")

    audio_path = DEMO_DATASET_DIR / category / filename

    if not audio_path.is_file():
        raise HTTPException(404, "Audio file not found.")

    return FileResponse(
        path=audio_path,
        media_type="audio/flac",
        filename=filename
    )