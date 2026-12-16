# NyxVox – Voice Detection System

NyxVox is a web-based voice detection project designed to classify audio recordings as genuine human speech or fake/synthetic speech.

## Technologies Used

- **Frontend:** React, Vite, CSS
- **Backend:** Python, FastAPI
- **Machine Learning:** Scikit-learn, Librosa
- **Audio Processing:** MFCC and spectral features

## Project Requirements

- Python 3.10 or 3.11 recommended
- Node.js 18+ (or newer LTS)
- npm
- A microphone for browser recording

## Start the Backend

Open a terminal in the project directory:

```bash
cd backend
python -m venv venv
```

Activate the virtual environment in Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn main:app --reload
```

Backend: http://localhost:8000

API documentation: http://localhost:8000/docs

## Start the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite, normally:

http://localhost:5173

## Dataset Information

The project uses audio datasets containing genuine and spoofed recordings for training and evaluation.

Downloaded datasets and trained model files are excluded from GitHub using `.gitignore` because of their size.

## Important Limitations

- This is a learning and research project, not a validated forensic detector.
- Predictions should not be used for high-stakes decisions.
- Performance on one dataset does not guarantee performance on other datasets.
- Independent evaluation is important to measure generalization to unseen speakers and synthesis systems.
- The quality and diversity of training data affect model performance.

## Project Status

NyxVox is under active development. Machine learning experiments, model evaluation, and frontend/backend improvements are ongoing.