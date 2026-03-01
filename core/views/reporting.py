# views/reporting.py
import os, json
from datetime import datetime
from typing import Dict, Any, List

class Reporter:
    def __init__(self):
        pass

    def generate_reports(self, video_path: str, video_integrity: Dict[str,Any], deepfake_info: Dict[str,Any], factual_results: List[Dict[str,Any]], outdir: str, timestamp: str = None) -> Dict[str,Any]:
        os.makedirs(outdir, exist_ok=True)
        txt_path = os.path.join(outdir, "forensic_report.txt")
        json_path = os.path.join(outdir, "forensic_report.json")
        final_json_path = os.path.join(outdir, "final_output.json")

        ts = timestamp or datetime.utcnow().isoformat()

        lines = []
        lines.append("=== LLM-Assisted Forensic Explanation Report ===")
        lines.append(f"Video file: {video_path}")
        lines.append(f"Timestamp: {ts} (UTC)")
        lines.append("")
        lines.append("=== Video Integrity Report ===")
        lines.append(f"- primary_verdict: {video_integrity.get('primary_verdict')}")
        lines.append(f"- trust_score: {video_integrity.get('trust_score_percent')}%")
        lines.append(f"- summary: {video_integrity.get('short_summary')}")
        lines.append("")
        lines.append("=== Visual Deepfake Analysis ===")
        lines.append(f"- avg_fake_score: {deepfake_info.get('avg_score'):.4f}")
        lines.append(f"- visual_verdict: {deepfake_info.get('verdict')}")
        lines.append("")
        lines.append("=== Semantic / Factual Verification ===")
        for r in factual_results:
            lines.append(f"Claim: {r.get('claim')}")
            lines.append(f" Verdict: {r.get('verdict')} (confidence={r.get('confidence')})")
            ss = r.get("supporting_source") or {}
            if ss and ss.get("url"):
                lines.append(f" Source: {ss.get('url')}")
                lines.append(f" Excerpt: {ss.get('snippet','')[:400]}")
            lines.append("")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        final_struct = {
            "video": video_path,
            "timestamp": ts,
            "video_integrity_report": video_integrity,
            "deepfake_analysis": deepfake_info,
            "semantic_verification": factual_results
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(factual_results, f, indent=2, ensure_ascii=False)

        with open(final_json_path, "w", encoding="utf-8") as f:
            json.dump(final_struct, f, indent=2, ensure_ascii=False)

        return final_struct
