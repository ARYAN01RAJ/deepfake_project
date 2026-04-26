# Multimodal Deepfake and Misinformation Detection Using XceptionNet, Whisper, and LLMs

> **Note:** "This work focuses on the design and explainability of a multimodal forensic pipeline rather than training state-of-the-art detectors. All models are modular and replaceable."

This project presents a **multimodal AI-based forensic system** for detecting **deepfakes and misinformation in video content**.
It integrates **computer vision**, **speech processing**, and **large language models (LLMs)** into an explainable and modular pipeline, deployed using a **FastAPI backend** and a **web-based frontend dashboard**.

---

## 🔍 Key Features

* Visual deepfake detection using CNN-based architectures
* Audio extraction and speech-to-text transcription using Whisper
* Semantic claim extraction and verification using LLMs and RAG
* Explainable forensic reporting with confidence scores
* Web-based frontend for transparent analysis visualization

---

## 🏗️ System Architecture

The system follows a **three-tier architecture**:

1. **Frontend Layer**

   * Built with HTML, CSS, and JavaScript
   * Handles video upload, progress visualization, and result presentation

2. **Backend Layer**

   * Implemented using FastAPI
   * Manages file uploads, invokes the AI pipeline, and returns structured JSON results

3. **Core AI Pipeline**

   * Performs multimodal analysis:

     * Visual deepfake detection
     * Audio transcription
     * Claim extraction and semantic verification
   * Generates interpretable forensic reports

---

## 📁 Project Structure

* `backend/` – FastAPI backend and frontend static files
* `core/` – Core AI pipeline (visual, audio, semantic modules)
* `uploads/` – Temporary storage for uploaded videos
* `results/` – Generated analysis outputs (JSON reports)
* `test_eval/` – Local testing images and datasets
* `umm_model/` – Cached model weights (e.g. HuggingFace standard checkpoints)

deepfake_project/
│
├── backend/                          # FastAPI backend (API + serving frontend)
│   ├── app.py                        # Main FastAPI application
│   ├── __init__.py
│   └── static/                       # Frontend (HTML/CSS/JS)
│       ├── index.html
│       ├── style.css
│       └── script.js
│
├── core/                             # Core AI forensic pipeline (existing code)
│   ├── run.py                        # CLI entry point (used by backend)
│   │
│   ├── controllers/
│   │   ├── pipeline.py               # Orchestrates full multimodal pipeline
│   │   └── __init__.py
│   │
│   ├── models/
│   │   ├── visual.py                 # CNN-based deepfake detection
│   │   ├── audio.py                  # Audio extraction + ASR
│   │   ├── semantic.py               # Claim extraction & verification
│   │   └── __init__.py
│   │
│   ├── utils/
│   │   ├── io.py                     # File I/O helpers
│   │   ├── hashing.py                # File integrity checks
│   │   └── __init__.py
│   │
│   └── eval/                         # Evaluation scripts
│       ├── eval_visual.py            # Visual model evaluation
│       ├── eval_semantic.py          # Claim verification evaluation
│       └── __init__.py
│
├── uploads/                          # Temporarily stored uploaded videos
│
├── results/                          # Analysis outputs (JSON, TXT reports)
│
├── requirements.txt                  # Python dependencies
│
├── README.md                         # Project documentation (below)
│
├── PROJECT_CONTEXT.md                # High-level project intent & scope
├── SYSTEM_STATE.md                   # Environment + reproducibility info
└── IMPLEMENTATION_REPORT.md          # Detailed technical implementation


---

## ⚙️ Installation

### 1. Install System Dependencies (FFmpeg)
Before installing Python packages, you must install **FFmpeg**, which is required by `openai-whisper` for audio extraction:
* **Windows:** `winget install ffmpeg` (or install manually and ensure it's on your PATH)
* **Mac/Homebrew:** `brew install ffmpeg`
* **Linux (Debian/Ubuntu):** `sudo apt update && sudo apt install ffmpeg`

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Running the Application



### Start the FastAPI Backend

```bash
uvicorn backend.app:app --reload
```


### Access the System

* Frontend UI:
  👉 [http://127.0.0.1:8000](http://127.0.0.1:8000)
* API Docs (Swagger):
  👉 [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🔁 End-to-End Workflow

1. User uploads a video via the frontend
2. Backend stores the video and assigns a unique ID
3. Core pipeline extracts frames and audio
4. Visual deepfake detection is performed
5. Audio is transcribed and claims are extracted
6. Claims are verified using external evidence
7. Results are compiled into a forensic report
8. Frontend displays verdict, scores, and explanations

---

## 📊 Output Format (Example)

```json
{
  "deepfake_analysis": {
    "avg_score": 0.55,
    "verdict": "Uncertain"
  },
  "semantic_verification": [
    {
      "claim": "The hottest place on Earth is Death Valley",
      "verdict": "TRUE",
      "confidence": 7.2
    }
  ],
  "final_verdict": "MISLEADING CONTENT"
}
```

---

## 🧪 Evaluation

* Visual models evaluated using frame-level confidence stability
* Semantic verification evaluated via claim–evidence consistency
* Results emphasize **explainability over binary classification**

---

## 🚀 Future Enhancements

* Real-time video stream analysis
* Multilingual speech and claim verification
* Blockchain-based media provenance
* Live WebSocket-based progress updates

---

## 📌 Conclusion

This system demonstrates how **LLMs and multimodal AI** can be combined to move beyond simple deepfake detection toward **transparent, interpretable, and forensic-grade video verification** suitable for journalists, moderators, and researchers.
