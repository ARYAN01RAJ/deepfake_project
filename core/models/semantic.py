# models/semantic.py
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer, util, CrossEncoder
from transformers import pipeline
from tqdm import tqdm
import numpy as np
import os

# Model names (tune to your memory / GPU)
SENTENCE_MODEL = os.getenv("SENTENCE_MODEL", "all-MiniLM-L6-v2")
CROSS_ENCODER = os.getenv("CROSS_ENCODER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
NLI_MODEL = os.getenv("NLI_MODEL", "roberta-large-mnli")

class SemanticVerifier:
    def __init__(self, sentence_model=SENTENCE_MODEL, cross_encoder=CROSS_ENCODER, nli_model=NLI_MODEL):
        self.sentence_model_name = sentence_model
        self.cross_encoder_name = cross_encoder
        self.nli_model_name = nli_model

        self.SIM: Optional[SentenceTransformer] = None
        self.RERANK: Optional[CrossEncoder] = None
        self.NLI: Optional[Any] = None

    def ensure_models(self):
        if self.SIM is None:
            print("[INFO] Loading sentence bi-encoder:", self.sentence_model_name)
            self.SIM = SentenceTransformer(self.sentence_model_name)
        if self.RERANK is None:
            try:
                print("[INFO] Loading cross-encoder:", self.cross_encoder_name)
                self.RERANK = CrossEncoder(self.cross_encoder_name)
            except Exception as e:
                print("[WARN] CrossEncoder load failed, continuing without re-ranker:", e)
                self.RERANK = None
        if self.NLI is None:
            try:
                print("[INFO] Loading NLI model:", self.nli_model_name)
                device = 0 if __import__("torch").cuda.is_available() else -1
                self.NLI = pipeline("text-classification", model=self.nli_model_name, device=device)
            except Exception as e:
                print("[WARN] NLI pipeline load failed, continuing without NLI:", e)
                self.NLI = None
        return self.SIM, self.RERANK, self.NLI

    def extract_claims(self, transcript: str, max_claims: int = 12) -> List[str]:
        # conservative splitting, merging short fragments
        sents = [s.strip() for s in __import__("re").split(r'(?<=[\.\?\!])\s+', transcript) if s.strip()]
        out = []
        for s in sents:
            parts = __import__("re").split(r'\s+[,;]\s+', s)
            for p in parts:
                p = " ".join(p.split())
                if len(p) >= 8:
                    out.append(p)
        # dedupe semantically
        SIM, _, _ = self.ensure_models()
        if not out:
            return []
        embeddings = SIM.encode(out, convert_to_tensor=True)
        keep = []
        for i, s in enumerate(out):
            if i == 0:
                keep.append(s)
                continue
            sim = util.cos_sim(embeddings[i], SIM.encode(keep[-1], convert_to_tensor=True)).item()
            if sim < 0.88:
                keep.append(s)
            if len(keep) >= max_claims:
                break
        return keep[:max_claims]

    def verify_claims_factual(self, claims: List[str], retriever, true_thresh=0.72, unsure_thresh=0.50) -> List[Dict[str,Any]]:
        SIM, RERANK, NLI = self.ensure_models()
        results = []
        for claim in tqdm(claims, desc="Factual Verification"):
            cand_sources = retriever.search(claim)
            candidates_text = [ (c.get("snippet") or "") for c in cand_sources if (c.get("snippet") or "").strip() ]
            urls = [c.get("url") for c in cand_sources]
            best_score = 0.0
            best_idx = -1
            best_text = ""
            best_url = None

            # optional rerank by cross-encoder
            if RERANK and candidates_text:
                pairs = [(claim, t) for t in candidates_text]
                try:
                    scores = RERANK.predict(pairs)
                    best_idx = int(np.argmax(scores))
                    best_score = float(scores[best_idx])
                    best_text = candidates_text[best_idx]
                    best_url = urls[best_idx] if best_idx < len(urls) else None
                except Exception:
                    best_idx = -1
                    best_score = 0.0

            # fallback: bi-encoder cos-sim
            if best_idx == -1 and candidates_text:
                emb_claim = SIM.encode(claim, convert_to_tensor=True)
                emb_cands = SIM.encode(candidates_text, convert_to_tensor=True)
                sims = util.cos_sim(emb_claim, emb_cands).cpu().numpy().flatten()
                best_idx = int(np.argmax(sims))
                best_score = float(sims[best_idx])
                best_text = candidates_text[best_idx]
                best_url = urls[best_idx] if best_idx < len(urls) else None

            # NLI check (entailment/contradiction)
            nli_verdict = None
            if NLI and best_idx != -1:
                try:
                    out = NLI(f"{claim}", best_text[:512])
                    label = out[0]["label"]
                    score = out[0].get("score", 0.0)
                    if label.upper() == "ENTAILMENT" and score > 0.7:
                        nli_verdict = ("ENTAILMENT", float(score))
                    elif label.upper() == "CONTRADICTION" and score > 0.7:
                        nli_verdict = ("CONTRADICTION", float(score))
                    else:
                        nli_verdict = ("NEUTRAL", float(score))
                except Exception:
                    nli_verdict = None

            combined_score = best_score
            if nli_verdict:
                if nli_verdict[0] == "ENTAILMENT":
                    combined_score = max(combined_score, 0.9 * nli_verdict[1] + 0.1 * combined_score)
                elif nli_verdict[0] == "CONTRADICTION":
                    combined_score = min(combined_score, 1.0 - nli_verdict[1])

            if combined_score >= true_thresh:
                verdict = "TRUE"
            elif combined_score >= unsure_thresh:
                verdict = "UNVERIFIED"
            else:
                verdict = "LIKELY FALSE"

            results.append({
                "claim": claim,
                "verdict": verdict,
                "confidence": round(float(combined_score), 4),
                "supporting_source": {"url": best_url, "snippet": (best_text[:600] if best_idx != -1 else "") if candidates_text else ""},
                "nli": (nli_verdict or None)
            })
        return results
