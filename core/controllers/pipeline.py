# controllers/pipeline.py
import os
from datetime import datetime
from typing import List
from core.utils.io import ensure_dir, write_json, write_text


class Pipeline:
    def __init__(self, auto_install=True):
        self.auto_install = auto_install
        # Lazy imports to avoid importing heavy libs at module import time
        # from models.visual import VisualModel
        # from models.retrieval import Retriever
        # # your semantic module filename seemed to be models/semantic.py
        # # ensure it defines a class/function named SemanticVerifier (adjust name if different)
        # from models.semantic import SemanticVerifier
        # from views.reporting import Reporter

        from core.models.visual import VisualModel
        from core.models.retrieval import Retriever
        from core.models.semantic import SemanticVerifier
        from core.views.reporting import Reporter

        self.visual = VisualModel()
        self.retriever = Retriever()
        self.semantic = SemanticVerifier()
        self.reporter = Reporter()

    def run(self, video_path: str, outdir: str, fps: float = 1.0, max_claims: int = 16):
        ensure_dir(outdir)
        frames_dir = os.path.join(outdir, "frames")
        ensure_dir(frames_dir)

        print("[RUN] Pipeline start:", video_path)
        # 1. Frames
        frame_paths = self.visual.extract_frames(video_path, frames_dir, fps=fps)

        # 2. Audio / ASR
        audio_path = self.visual.extract_audio(video_path, out_audio=os.path.join(outdir, "temp_audio.wav"))
        if audio_path is not None:
            transcript = self.visual.transcribe_audio(audio_path)
        else:
            transcript = ""

        write_text(os.path.join(outdir, "transcript.txt"), transcript)

        # 3. Claims
        claims = self.semantic.extract_claims(transcript, max_claims=max_claims)

        # 4. Visual detection
        frame_probs, avg_score = self.visual.predict_deepfake_sim(frame_paths)
        visual_verdict = "Likely DEEPFAKE" if avg_score > 0.6 else ("Likely REAL" if avg_score < 0.5 else "Uncertain")
        deepfake_info = {"avg_score": round(float(avg_score),4), "verdict": visual_verdict, "sampled_scores": frame_probs}

        # 5. Retrieval + Semantic verification
        factual_results = self.semantic.verify_claims_factual(claims, retriever=self.retriever)

        # 6. Reporting
        now = datetime.utcnow().isoformat()
        final = self.reporter.generate_reports(
            video_path=video_path,
            deepfake_info=deepfake_info,
            factual_results=factual_results,
            outdir=outdir,
            timestamp=now
        )
        print("[DONE] Pipeline finished. Outputs in:", outdir)
        return final
