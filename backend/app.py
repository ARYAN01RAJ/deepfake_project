from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import uuid
import os

from core.controllers.pipeline import Pipeline

app = FastAPI(title="Video Forensic Verification API")

# -----------------------
# CORS (safe for dev)
# -----------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Static frontend
# -----------------------
BASE_DIR = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE_DIR, "static")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

# -----------------------
# Uploads
# -----------------------
UPLOAD_DIR = os.path.join(BASE_DIR, "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

pipeline = Pipeline()

# -----------------------
# Analyze endpoint
# -----------------------
@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{video_id}_{file.filename}")

    with open(save_path, "wb") as f:
        f.write(await file.read())

    result = pipeline.run(
        video_path=save_path,
        outdir=os.path.join("results", video_id)
    )

    return {
        "video_id": video_id,
        "result": result
    }
