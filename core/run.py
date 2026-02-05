#!/usr/bin/env python3
# run.py - CLI entry point for the MVC pipeline
# Important: set TRANSFORMERS_NO_TF before any imports that could load transformers/tensorflow.
import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
from controllers.pipeline import Pipeline

def main():
    p = argparse.ArgumentParser(description="Deepfake + Retrieval-backed Factual Verification (MVC)")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument("--outdir", default="./results", help="Output directory")
    p.add_argument("--fps", type=float, default=1.0, help="Frames per second to sample")
    p.add_argument("--max_claims", type=int, default=16, help="Max claims to keep")
    p.add_argument("--no-install", action="store_true", help="Do not auto-install missing dependencies")
    args = p.parse_args()

    pipeline = Pipeline(auto_install=not args.no_install)
    pipeline.run(args.video, args.outdir, fps=args.fps, max_claims=args.max_claims)

if __name__ == "__main__":
    main()
