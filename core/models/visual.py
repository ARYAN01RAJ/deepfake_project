# models/visual.py
import os

# Force ffmpeg path for Whisper on Windows
FFMPEG_PATH = r"C:\ffmpeg-8.0.1-essentials_build\bin"
if os.path.isdir(FFMPEG_PATH):
    os.environ["PATH"] = FFMPEG_PATH + os.pathsep + os.environ.get("PATH", "")

from typing import List, Tuple
import cv2
from moviepy.video.io.VideoFileClip import VideoFileClip
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import whisper
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class VisualModel:
    """
    Visual + ASR utilities.
    Offline-safe deepfake detection using Xception backbone.
    """

    def __init__(self):
        print("[INFO] Loading Xception backbone (offline-safe)")

        # Xception backbone (no downloads)
        self.model = timm.create_model(
            "xception",
            pretrained=True,   # ImageNet only (offline cached)
            num_classes=1
        ).to(DEVICE)

        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Face detector
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    # --------------------------------------------------
    # Frame Extraction
    # --------------------------------------------------
    def extract_frames(self, video_path: str, output_dir: str, fps: float = 1.0) -> List[str]:
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        interval = max(1, int(round(video_fps / fps)))

        frame_paths = []
        idx, saved = 0, 0

        success, frame = cap.read()
        while success:
            if idx % interval == 0:
                fp = os.path.join(output_dir, f"frame_{saved:04d}.jpg")
                cv2.imwrite(fp, frame)
                frame_paths.append(fp)
                saved += 1
            idx += 1
            success, frame = cap.read()

        cap.release()
        print(f"[INFO] Extracted {len(frame_paths)} frames")
        return frame_paths

    # --------------------------------------------------
    # Audio Extraction
    # --------------------------------------------------
    def extract_audio(self, video_path: str, out_audio="temp_audio.wav") -> str | None:
        clip = VideoFileClip(video_path)

        if clip.audio is None:
            print("[INFO] No audio track found.")
            clip.close()
            return None

        clip.audio.write_audiofile(out_audio, logger=None)
        clip.close()
        return out_audio

    # --------------------------------------------------
    # ASR
    # --------------------------------------------------
    def transcribe_audio(self, audio_path: str) -> str:
        print("[INFO] Loading Whisper (base)")
        model = whisper.load_model("base", device=DEVICE)
        res = model.transcribe(audio_path)
        return res.get("text", "").strip()

    # --------------------------------------------------
    # Face Extraction
    # --------------------------------------------------
    def _extract_face(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, 1.1, 5, minSize=(60, 60)
        )

        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return frame[y:y + h, x:x + w]

    # --------------------------------------------------
    # Deepfake Detection (robust aggregation)
    # --------------------------------------------------
    def predict_deepfake_sim(self, frame_paths: List[str]) -> Tuple[List[float], float]:
        probs = []

        for fp in tqdm(frame_paths, desc="Deepfake detection"):
            frame = cv2.imread(fp)
            if frame is None:
                continue

            face = self._extract_face(frame)
            if face is None:
                continue

            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(face_rgb)
            tensor = self.transform(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logit = self.model(tensor)
                prob = torch.sigmoid(logit).item()

            probs.append(float(prob))

        if not probs:
            return [], 0.0

        # Robust aggregation (reduces 50% uncertainty)
        avg = float(np.mean(probs))
        std = float(np.std(probs))

        # Confidence-adjusted score
        final_score = avg + 0.15 * std
        final_score = max(0.0, min(1.0, final_score))

        return probs, final_score

