"""Configuration and constants for the local Audio Stem Separator."""

from __future__ import annotations

import os
from pathlib import Path

# Project directories (all kept strictly inside this project folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
OPENVINO_CACHE_DIR = MODELS_DIR / "openvino_cache_f32"

for _dir in (UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR, OPENVINO_CACHE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Keep downloaded PyTorch / HuggingFace model weights inside the project directory
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(MODELS_DIR / "huggingface" / "hub"))
# Workaround: disable hf_xet on Windows to prevent silent hangs during first-time model downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Supported audio input & output formats
ALLOWED_INPUT_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a"}
ALLOWED_OUTPUT_FORMATS = {"wav", "mp3"}
MAX_UPLOAD_SIZE_MB = 300
TARGET_SAMPLE_RATE = 44100
MP3_BITRATE = "320k"

# Separation mode definitions
MODES = {
    "2": {
        "id": "2",
        "label": "2 Stem",
        "subtitle": "Vocals + Instrumental",
        "engine": "demucs",
        "model": "htdemucs",
        "two_stems": "vocals",
        "stems": ["vocals", "instrumental"],
    },
    "4": {
        "id": "4",
        "label": "4 Stem",
        "subtitle": "Vocals, Drums, Bass, Other",
        "engine": "demucs",
        "model": "htdemucs",
        "two_stems": None,
        "stems": ["vocals", "drums", "bass", "other"],
    },
    "6": {
        "id": "6",
        "label": "6 Stem",
        "subtitle": "Vocals, Drums, Bass, Guitar, Piano, Other",
        "engine": "demucs",
        "model": "htdemucs_6s",
        "two_stems": None,
        "stems": ["vocals", "drums", "bass", "guitar", "piano", "other"],
    },
    "6-roformer": {
        "id": "6-roformer",
        "label": "6 Stem Ultra",
        "subtitle": "BS-RoFormer-SW • Gitar & Piano lebih tajam",
        "engine": "roformer_onnx",
        "model": "bs_roformer_sw_6stem_fp16",
        "two_stems": None,
        "stems": ["vocals", "drums", "bass", "guitar", "piano", "other"],
    },
}

# BS-RoFormer-SW 6-stem ONNX configuration (verified exact parity with OpenVINO GPU & CPU)
ROFORMER_ONNX_REPO = "elicwhite/bs-roformer-sw-6stem-onnx"
ROFORMER_ONNX_FILE = "bs_roformer_sw_6stem_fp16.onnx"
ROFORMER_STEMS = ["bass", "drums", "other", "vocals", "guitar", "piano"]
ROFORMER_CHUNK_SAMPLES = 176400  # 4.0 seconds @ 44.1 kHz (fixed rotary embedding trace)
ROFORMER_N_FFT = 2048
ROFORMER_HOP_LENGTH = 512
ROFORMER_WIN_LENGTH = 2048
ROFORMER_OVERLAP = 0.25

STEM_METADATA = {
    "vocals": {"label": "Vocals", "label_id": "Vokal", "color": "#f43f5e", "icon": "mic"},
    "instrumental": {"label": "Instrumental", "label_id": "Instrumental", "color": "#38bdf8", "icon": "music"},
    "drums": {"label": "Drums", "label_id": "Drum", "color": "#f59e0b", "icon": "drum"},
    "bass": {"label": "Bass", "label_id": "Bass", "color": "#a855f7", "icon": "wave"},
    "guitar": {"label": "Guitar", "label_id": "Gitar", "color": "#10b981", "icon": "guitar"},
    "piano": {"label": "Piano", "label_id": "Piano", "color": "#06b6d4", "icon": "piano"},
    "other": {"label": "Other", "label_id": "Lainnya", "color": "#64748b", "icon": "layers"},
}

# Memory-safe chunking defaults tuned for 16 GB RAM / Intel Arc iGPU
DEFAULT_SEGMENT_SECONDS = 7.0
MIN_SEGMENT_SECONDS = 3.0
MAX_SEGMENT_SECONDS = 7.8  # Hybrid Transformer Demucs max native segment length is ~7.8s
DEFAULT_OVERLAP = 0.25
# Long songs are also processed in outer windows (minutes) to keep peak RAM low
LONG_AUDIO_CHUNK_MINUTES = 3.0
LONG_AUDIO_THRESHOLD_SECONDS = 300.0  # > 5 minutes triggers outer streaming chunks
