# utils/setup.py
import torch
import os

# Choose device centrally
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Optionally expose convenient helper to force CPU in debugging:
FORCE_CPU = os.getenv("FORCE_CPU", "0") == "1"
if FORCE_CPU:
    DEVICE = "cpu"


from setuptools import setup, find_packages

setup(
    name="deepfake_forensic_verification",
    version="0.1.0",
    description="Deepfake + Retrieval-backed Factual Verification pipeline (offline)",
    author="You",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "tqdm",
        "requests",
        "moviepy",
        "Pillow",
        "opencv-python",
        "transformers",
        "sentence-transformers",
        "ddgs",
        "wikipedia",
        "openai-whisper"
    ],
    entry_points={
        "console_scripts": [
            "dfverify=run:main"
        ]
    }
)
