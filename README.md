# NyxVox – Voice Authenticity Detection Platform

<p align="center">
  <strong>Know the voice. Trust the signal.</strong>
</p>

NyxVox is an AI-powered voice authenticity detection platform designed to analyze audio recordings and identify patterns associated with real human speech and AI-generated voices.

The platform provides an interactive web application where users can upload audio files, record their own voice, train a machine-learning model using labeled datasets, and view prediction results.

> **Disclaimer:** NyxVox is an experimental voice-detection system. Its predictions are not forensic proof and should not be treated as definitive evidence of audio authenticity.

---

## Table of Contents

- [Features](#features)
- [Application Screenshots](#application-screenshots)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Machine Learning Methodology](#machine-learning-methodology)
- [Model Evaluation](#model-evaluation)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Dataset Format](#dataset-format)
- [API Endpoints](#api-endpoints)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Features

- **Audio Analysis:** Upload audio recordings and receive REAL or FAKE predictions.
- **Voice Recording:** Record audio directly through the browser microphone and analyze it.
- **Dataset Training:** Upload labeled datasets in ZIP format to train the detection model.
- **Prediction Confidence:** View REAL and FAKE confidence scores for analyzed recordings.
- **Evaluation Dashboard:** View accuracy, precision, recall, F1-score, and confusion matrix.
- **Interactive Dashboard:** Navigate through the application's main workflows.
- **REST API:** Communicate with the machine-learning backend through FastAPI endpoints.

---

## Application Screenshots

### 1. Overview Dashboard

The main dashboard displays application status, model availability, training information, and the latest prediction.

![NyxVox Overview](screenshots/overview.webp)

### 2. Upload Dataset

Upload a ZIP file containing labeled real and AI-generated audio recordings to train the model.

![NyxVox Dataset Upload](screenshots/upload-dataset.webp)

### 3. Record Voice

Record a voice sample directly through the browser microphone and submit it for analysis.

![NyxVox Voice Recording](screenshots/record-voice.webp)

### 4. Analyze Audio

Upload an audio recording and view the model's REAL or FAKE classification and confidence scores.

![NyxVox Audio Analysis](screenshots/analyze-audio.webp)

### 5. Results Dashboard

Review the latest prediction, model evaluation metrics, and confusion matrix.

![NyxVox Results](screenshots/results.webp)

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn, Random Forest |
| Audio Processing | Librosa, SoundFile |
| Numerical Processing | NumPy |
| Model Storage | Joblib |
| API Communication | REST API |

---

## System Architecture

NyxVox consists of a React frontend, FastAPI backend, audio-processing pipeline, and machine-learning model.

```mermaid
flowchart TD
    A["User"] --> B["React Frontend"]
    B --> C["FastAPI Backend"]

    C --> D["Audio Upload / Recording"]
    D --> E["Audio Preprocessing"]
    E --> F["Feature Extraction<br/>46 Audio Features"]

    F --> G["Random Forest Model"]
    G --> H["REAL / FAKE Prediction"]
    H --> I["Confidence Scores"]

    I --> C
    C --> B
    B --> J["Results Dashboard"]

    K["Labeled Dataset ZIP"] --> C
    C --> L["Dataset Validation & Training"]
    L --> G
```

### Architecture Components

1. **React Frontend:** Handles user interaction, audio uploads, voice recording, and result visualization.
2. **FastAPI Backend:** Processes API requests and manages communication with the machine-learning pipeline.
3. **Audio Preprocessing:** Loads recordings, converts them to mono, and processes them at 16 kHz.
4. **Feature Extraction:** Extracts MFCC and spectral features from audio recordings.
5. **Random Forest Model:** Classifies extracted audio features into REAL or FAKE categories.
6. **Results Dashboard:** Displays predictions, confidence scores, and model evaluation metrics.

---

## How It Works

NyxVox follows these steps to analyze an audio recording:

1. The user uploads an audio file or records their voice through the browser.
2. The frontend sends the audio to the FastAPI backend.
3. The backend loads and preprocesses the recording.
4. The audio feature extraction pipeline generates 46 numerical features.
5. The trained Random Forest classifier analyzes these features.
6. The backend returns the predicted class and confidence scores.
7. The frontend displays the analysis results.

---

## Machine Learning Methodology

NyxVox currently uses a **Random Forest Classifier** for voice authenticity detection.

### Audio Feature Extraction

The model extracts the following audio features:

- 20 Mel-Frequency Cepstral Coefficients (MFCCs).
- Spectral Centroid.
- Spectral Rolloff.
- Zero-Crossing Rate.

The mean and standard deviation are calculated for each feature.

This produces a total of **46 features per audio recording**.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of estimators | 250 |
| Sampling rate | 16,000 Hz |
| Audio channels | Mono |
| Feature count | 46 |
| Class labels | REAL, FAKE |
| Class balancing | Balanced class weights |

The model is trained using labeled real and AI-generated audio recordings.

---

## Model Evaluation

The current model achieved the following results on an internal stratified random test split:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.62% |
| Precision | 99.74% |
| Recall | 99.49% |
| F1-score | 99.62% |

### Evaluation Details

- Total samples: 3,954
- Training samples: 3,163
- Testing samples: 791

### Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

```text
                 Predicted
                 Fake   Real

Actual Fake       399      1
Actual Real         2    389
```

### Evaluation Limitations

The reported metrics come from a stratified random split. Speaker independence was not guaranteed because speaker IDs were unavailable for this evaluation.

Independent evaluation on the MLAAD dataset showed substantially weaker performance. This indicates that the model has difficulty generalizing to unfamiliar voice-generation systems and different audio distributions.

Therefore:

- The internal evaluation scores should not be interpreted as real-world detection accuracy.
- Performance may vary across speakers, recording devices, audio quality, and voice-generation systems.
- Prediction confidence scores should not be interpreted as calibrated probabilities.

---

## Project Structure

```text
NyxVox/
│
├── backend/
│   ├── main.py
│   ├── ml.py
│   ├── requirements.txt
│   ├── model.joblib          # Generated locally after training
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── style.css
│   ├── package.json
│   └── ...
│
├── screenshots/
│   ├── overview.webp
│   ├── upload-dataset.webp
│   ├── record-voice.webp
│   ├── analyze-audio.webp
│   └── results.webp
│
├── .gitignore
└── README.md
```

**Note:** The trained model, downloaded datasets, virtual environment, uploaded files, and experimental artifacts are excluded from Git. The `model.joblib` file is generated locally after training.

---

## Installation and Setup

### Prerequisites

- Python with versions compatible with the listed dependencies.
- Node.js and npm.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/akhilpulipelly-collab/NyxVox.git

cd NyxVox
```

### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the backend dependencies:

```bash
pip install -r requirements.txt
```

Start the backend server:

```bash
uvicorn main:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 3. Frontend Setup

Open a separate terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the local URL displayed by Vite, usually:

`http://localhost:5173`

### 4. Train the Model

The trained model file is not included in the GitHub repository.

To generate a model:

1. Start the backend and frontend.
2. Open the NyxVox application.
3. Navigate to **Upload Dataset**.
4. Upload a ZIP dataset containing labeled real and fake audio recordings.
5. Start the training process.
6. After successful training, the model is saved locally and can be used for predictions.

See [Dataset Format](#dataset-format) for the required folder structure.

---

## Dataset Format

The uploaded ZIP file must contain two folders:

- `real/` – Human voice recordings.
- `fake/` – AI-generated voice recordings.

Example:

```text
dataset.zip
│
├── real/
│   ├── human_001.wav
│   ├── human_002.wav
│   └── ...
│
└── fake/
    ├── ai_001.wav
    ├── ai_002.wav
    └── ...
```

Supported audio formats:

- WAV
- FLAC
- OGG

The application expects readable audio recordings of at least one second.

---

## API Endpoints

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Backend status |
| GET | `/api/health` | Check API and model availability |
| GET | `/api/training-metrics` | Retrieve model evaluation metrics |
| POST | `/api/train` | Upload a dataset and train the model |
| POST | `/api/predict` | Analyze an audio recording |

Interactive API documentation is available at:

`http://127.0.0.1:8000/docs`

---

## Limitations

- The model may not generalize well to unfamiliar AI voice-generation systems.
- Prediction performance can vary depending on recording quality, background noise, speakers, and audio-generation methods.
- Internal test metrics do not guarantee real-world performance.
- Speaker-independent evaluation has not been established for the current reported internal metrics.
- Prediction confidence scores are not necessarily calibrated probabilities.
- NyxVox is an experimental detection tool, not a forensic verification system.

---

## Future Improvements

- Improve cross-dataset generalization.
- Evaluate using speaker-independent testing.
- Explore deep-learning-based audio classification approaches.
- Improve prediction confidence calibration.
- Expand training and evaluation datasets.
- Improve robustness against background noise and different recording conditions.

---

## Author

**Project:** NyxVox – Voice Authenticity Detection Platform

**GitHub Repository:**  
https://github.com/akhilpulipelly-collab/NyxVox

**Know the voice. Trust the signal.**