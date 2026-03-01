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
        frame_probs, avg_score, _ = self.visual.predict_deepfake_sim(frame_paths, frames_dir=frames_dir)
        visual_verdict = "Likely DEEPFAKE" if avg_score > 0.6 else ("Likely REAL" if avg_score < 0.5 else "Uncertain")
        deepfake_info = {
            "avg_score": round(float(avg_score), 4), 
            "verdict": visual_verdict, 
            "sampled_scores": frame_probs
        }

        # 5. Retrieval + Semantic verification
        factual_results = self.semantic.verify_claims_factual(claims, retriever=self.retriever)

        # --- UNIFIED VERDICT & TRUST SCORE ENGINE ---
        total_claims = len(factual_results)
        true_count = len([c for c in factual_results if c.get("verdict") == "TRUE"])
        false_count = len([c for c in factual_results if c.get("verdict") == "LIKELY FALSE"])
        unverified_count = len([c for c in factual_results if c.get("verdict") == "UNVERIFIED"])

        if total_claims == 0:
            claims_predominant = "UNKNOWN"
            claim_credibility = 0.5 # Neutral
        else:
            claim_credibility = (true_count * 1.0 + unverified_count * 0.5 + false_count * 0.0) / total_claims
            if false_count > true_count and false_count >= unverified_count:
                claims_predominant = "FALSE"
            elif true_count > false_count and true_count >= unverified_count:
                claims_predominant = "TRUE"
            elif unverified_count > true_count and unverified_count > false_count:
                claims_predominant = "UNVERIFIED"
            else:
                claims_predominant = "MIXED"

        # Logic Matrix
        is_visual_fake = (avg_score > 0.6)
        is_claims_false = (claims_predominant == "FALSE")
        
        if not is_visual_fake and not is_claims_false:
            if claims_predominant == "MIXED":
                primary_verdict = "AUTHENTIC (With Mixed Claims)"
            else:
                primary_verdict = "AUTHENTIC"
            short_summary = "The video appears visually authentic, and the spoken claims are either true, unverified, or non-existent."
        elif not is_visual_fake and is_claims_false:
            primary_verdict = "MANIPULATED (Out of Context / Cheap Fake)"
            short_summary = "The video footage appears real, but the spoken claims are predominantly false. This suggests real footage is being used to spread misinformation."
        elif is_visual_fake and not is_claims_false:
            primary_verdict = "MANIPULATED (Deepfake Person)"
            short_summary = "The person's face in the video appears to be a deepfake, although the factual claims spoken were not demonstrably false."
        else: # is_visual_fake and is_claims_false
            primary_verdict = "FULLY SYNTHETIC / HIGHLY DECEPTIVE"
            short_summary = "Both the visual footage and the spoken claims are highly suspicious. This is likely a fully synthetic deepfake spreading misinformation."
            
        # Trust Score calculation
        trust_score_pct = (0.5 * (1.0 - avg_score) + 0.5 * claim_credibility) * 100.0
        trust_score_pct = round(max(0.0, min(100.0, trust_score_pct)), 1)
        
        video_integrity_report = {
            "primary_verdict": primary_verdict,
            "trust_score_percent": trust_score_pct,
            "short_summary": short_summary,
            "claim_stats": {
                "total": total_claims,
                "true": true_count,
                "false": false_count,
                "unverified": unverified_count
            }
        }

        # 6. Reporting
        now = datetime.utcnow().isoformat()
        final = self.reporter.generate_reports(
            video_path=video_path,
            video_integrity=video_integrity_report,
            deepfake_info=deepfake_info,
            factual_results=factual_results,
            outdir=outdir,
            timestamp=now
        )
        print("[DONE] Pipeline finished. Outputs in:", outdir)
        return final
