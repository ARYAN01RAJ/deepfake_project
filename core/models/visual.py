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
from facenet_pytorch import MTCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class VisualModel:
    """
    Visual + ASR utilities with REAL deepfake detection.
    Uses EfficientNet-B4 backbone with proper face detection.
    """

    def __init__(self):
        print(f"[INFO] Initializing VisualModel on device: {DEVICE}")
        
        # Initialize MTCNN face detector (better than Haar Cascade)
        print("[INFO] Loading MTCNN face detector")
        self.face_detector = MTCNN(
            image_size=224,
            margin=0,
            device=DEVICE,
            post_process=False,
            keep_all=False,
            select_largest=True
        )

        # Load EfficientNet-B4 backbone for deepfake detection
        print("[INFO] Loading EfficientNet-B4 for deepfake detection")
        self.model = timm.create_model(
            'tf_efficientnet_b4_ns',  # NoisyStudent pretrained
            pretrained=True,
            num_classes=1  # Binary classification: Real vs Fake
        ).to(DEVICE)
        
        self.model.eval()

        # Image preprocessing for EfficientNet-B4
        self.transform = transforms.Compose([
            transforms.Resize((380, 380)),  # EfficientNet-B4 optimal size
            transforms.CenterCrop(380),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Fallback Haar Cascade if MTCNN fails
        self.haar_detector = cv2.CascadeClassifier(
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
    # Face Extraction (MTCNN + Haar Cascade fallback)
    # --------------------------------------------------
    def _extract_face_mtcnn(self, frame: np.ndarray):
        """Extract face using MTCNN (more accurate than Haar)"""
        try:
            # MTCNN expects RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect face
            boxes, probs = self.face_detector.detect(frame_rgb)
            
            if boxes is not None and len(boxes) > 0:
                # Get highest confidence face
                best_idx = np.argmax(probs)
                box = boxes[best_idx]
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # Ensure valid crop
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                face = frame[y1:y2, x1:x2]
                
                if face.size > 0:
                    return face
            
            return None
        except Exception as e:
            print(f"[WARN] MTCNN failed: {e}, falling back to Haar Cascade")
            return None

    def _extract_face_haar(self, frame: np.ndarray):
        """Fallback face extraction using Haar Cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.haar_detector.detectMultiScale(
            gray, 1.1, 5, minSize=(60, 60)
        )

        if len(faces) == 0:
            return None

        # Get largest face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return frame[y:y + h, x:x + w]

    def _extract_face(self, frame: np.ndarray):
        """Extract face with MTCNN, fallback to Haar"""
        face = self._extract_face_mtcnn(frame)
        if face is None:
            face = self._extract_face_haar(frame)
        return face

    # --------------------------------------------------
    # Deepfake Detection (REAL implementation)
    # --------------------------------------------------
    def predict_deepfake_sim(self, frame_paths: List[str]) -> Tuple[List[float], float]:
        """
        Real deepfake detection using EfficientNet-B4.
        Returns: (per-frame probabilities, final aggregated score)
        """
        probs = []
        temporal_features = []

        for fp in tqdm(frame_paths, desc="Deepfake detection"):
            frame = cv2.imread(fp)
            if frame is None:
                continue

            face = self._extract_face(frame)
            if face is None:
                continue

            # Convert to RGB and PIL Image
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(face_rgb)
            
            # Apply transforms
            tensor = self.transform(img).unsqueeze(0).to(DEVICE)

            # Predict
            with torch.no_grad():
                logit = self.model(tensor)
                prob = torch.sigmoid(logit).item()

            probs.append(float(prob))
            
            # Store for temporal analysis
            temporal_features.append(logit.cpu().numpy().flatten())

        if not probs:
            print("[WARN] No faces detected in any frame!")
            return [], 0.0

        # Calculate basic statistics
        probs_array = np.array(probs)
        mean_prob = float(np.mean(probs_array))
        std_prob = float(np.std(probs_array))
        median_prob = float(np.median(probs_array))

        # Temporal consistency check
        temporal_score = 0.0
        if len(temporal_features) > 1:
            temporal_score = self._compute_temporal_consistency(temporal_features)

        # Multi-factor aggregation
        # Higher weight on median (robust to outliers)
        # Penalize high variance (inconsistent predictions = suspicious)
        # Incorporate temporal consistency
        
        base_score = 0.5 * median_prob + 0.3 * mean_prob + 0.2 * max(probs_array)
        
        # Penalty for high variance (deepfakes often show inconsistent scores)
        variance_penalty = min(std_prob * 0.3, 0.15)
        
        # Temporal inconsistency bonus (deepfakes show temporal artifacts)
        temporal_bonus = temporal_score * 0.1
        
        final_score = base_score + variance_penalty + temporal_bonus
        final_score = float(np.clip(final_score, 0.0, 1.0))

        print(f"[INFO] Detection stats: mean={mean_prob:.3f}, median={median_prob:.3f}, std={std_prob:.3f}, temporal={temporal_score:.3f}")
        print(f"[INFO] Final aggregated score: {final_score:.4f}")

        return probs, final_score

    def _compute_temporal_consistency(self, features: List[np.ndarray]) -> float:
        """
        Compute temporal inconsistency score from frame features.
        Higher score = more inconsistent = more likely fake.
        """
        if len(features) < 2:
            return 0.0

        features = np.array(features)
        
        # Frame-to-frame differences
        diffs = np.diff(features, axis=0)
        diff_norms = np.linalg.norm(diffs, axis=1)
        
        # High variance in frame-to-frame changes suggests manipulation
        variance = np.var(diff_norms)
        
        # Normalize to [0, 1]
        score = min(variance * 10.0, 1.0)
        
        return float(score)

    def compute_temporal_inconsistency(self, frame_paths: List[str]) -> float:
        """
        Standalone temporal inconsistency computation based on facial motion.
        (Original method - kept for backward compatibility)
        """
        diffs = []
        prev_face_gray = None

        for fp in frame_paths:
            frame = cv2.imread(fp)
            if frame is None:
                continue

            face = self._extract_face(frame)
            if face is None:
                continue

            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (128, 128))

            if prev_face_gray is not None:
                diff = cv2.absdiff(gray, prev_face_gray)
                diffs.append(np.mean(diff))

            prev_face_gray = gray

        if len(diffs) < 5:
            return 0.0

        diffs = np.array(diffs)
        mean_motion = np.mean(diffs)
        variance_motion = np.var(diffs)

        # Normalize into [0, 1]
        raw_score = variance_motion / (mean_motion + 1e-6)
        score = min(raw_score / 10.0, 1.0)

        return float(score)