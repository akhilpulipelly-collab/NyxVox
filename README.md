# NyxVox starter

## Requirements
- Python 3.10 or 3.11 recommended
- Node.js 18+ (or newer LTS)
- A microphone for browser recording

## Start the backend (terminal 1)
```bash
cd nyxvox/backend
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Backend runs at http://localhost:8000. API docs: http://localhost:8000/docs

## Start the frontend (terminal 2)
```bash
cd nyxvox/frontend
npm install
npm run dev
```
Open the local URL printed by Vite, normally http://localhost:5173.

## Dataset ZIP format
The ZIP must contain:
```text
dataset.zip
├── real/
│   ├── human_001.wav
│   └── human_002.wav
└── fake/
    ├── synthetic_001.wav
    └── synthetic_002.wav
```
At least two readable WAV, FLAC or OGG files per class are required. The backend extracts MFCC and spectral summary features and trains a Random Forest baseline with a held-out split.

## Important limitations
- This is a learning/research MVP, not a validated forensic detector.
- Do not use its output for identity verification, financial decisions, or other high-stakes decisions.
- A random train/test split can overestimate performance when samples from the same speaker or source appear in both sets. For serious evaluation, split by speaker/source and test on an independent dataset.
- The model is only as good as its labelled training data. Use balanced, diverse samples from different speakers, devices, codecs and synthesis systems.
- Browser recording is converted to WAV before upload. If your browser cannot decode its MediaRecorder format, try Chrome or Edge.
- The first version accepts WAV, FLAC and OGG uploads for analysis.
- The "default dataset" feature is not pre-populated with audio in this starter. Add legally usable labelled sample recordings to the same real/fake folder structure and package them as a demo ZIP. Do not label generated placeholder audio as genuine human speech.
