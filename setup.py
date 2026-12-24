"""Cross-platform setup script for StemLab (Windows, macOS, Linux).

Automatically detects GPU hardware (NVIDIA CUDA, Intel Arc XPU, Apple Silicon MPS, or CPU)
and installs the matching PyTorch wheel plus all project dependencies into `.venv`.

Usage:
    python setup.py
    python setup.py --backend cuda|xpu|mps|cpu
    python setup.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"


def _venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        proc = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=5)
        return proc.returncode == 0 and "GPU" in (proc.stdout or "")
    except Exception:
        return False


def _has_intel_arc_gpu() -> bool:
    system = platform.system()
    if system == "Windows":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            out = (proc.stdout or "").lower()
            return "intel" in out and ("arc" in out or "iris" in out)
        except Exception:
            return False
    if system == "Linux":
        lspci = shutil.which("lspci")
        if lspci:
            try:
                proc = subprocess.run([lspci], capture_output=True, text=True, timeout=5)
                out = (proc.stdout or "").lower()
                return "intel" in out and "arc" in out
            except Exception:
                return False
    return False


def detect_backend() -> str:
    system = platform.system()
    machine = platform.machine().lower()

    if system == "Darwin" and ("arm" in machine or "aarch64" in machine):
        return "mps"
    if _has_nvidia_gpu():
        return "cuda"
    if _has_intel_arc_gpu():
        return "xpu"
    return "cpu"


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    print(f"> {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup StemLab across Windows, macOS, and Linux.")
    parser.add_argument(
        "--backend",
        choices=["auto", "cuda", "xpu", "mps", "cpu"],
        default="auto",
        help="Pilih backend PyTorch (default: auto-detect).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan perintah tanpa mengeksekusi.")
    parser.add_argument(
        "--intel-extras",
        action="store_true",
        help="Instal OpenVINO & ONNX Runtime DirectML (Windows) sebagai tambahan opsional.",
    )
    args = parser.parse_args()

    backend = detect_backend() if args.backend == "auto" else args.backend
    system = platform.system()

    print("=" * 64)
    print("  StemLab — Cross-Platform Setup")
    print("=" * 64)
    print(f"  OS              : {system} ({platform.machine()})")
    print(f"  Python          : {platform.python_version()}")
    print(f"  Backend Terpilih: {backend.upper()}")
    print("=" * 64)

    py = _venv_python()
    if not py.exists():
        print("\n[1/4] Membuat virtual environment di .venv ...")
        run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)], dry_run=args.dry_run)
    else:
        print("\n[1/4] Menggunakan virtual environment .venv yang sudah ada.")

    print("\n[2/4] Memperbarui pip dan menginstal dependensi inti...")
    run_cmd([str(py), "-m", "pip", "install", "--upgrade", "pip"], dry_run=args.dry_run)
    run_cmd([str(py), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], dry_run=args.dry_run)

    print(f"\n[3/4] Menginstal PyTorch untuk backend '{backend}'...")
    if backend == "cuda":
        run_cmd(
            [str(py), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu128"],
            dry_run=args.dry_run,
        )
    elif backend == "xpu":
        run_cmd(
            [str(py), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/xpu"],
            dry_run=args.dry_run,
        )
        if args.intel_extras or system == "Windows":
            extras_file = ROOT / "requirements-intel-arc.txt"
            if extras_file.exists():
                run_cmd([str(py), "-m", "pip", "install", "-r", str(extras_file)], dry_run=args.dry_run)
    elif backend == "mps":
        # Default macOS PyPI torch wheel includes Apple Silicon Metal (MPS) support
        run_cmd([str(py), "-m", "pip", "install", "torch"], dry_run=args.dry_run)
    else:
        # CPU-only wheel (smaller download on non-GPU systems)
        if system == "Darwin":
            run_cmd([str(py), "-m", "pip", "install", "torch"], dry_run=args.dry_run)
        else:
            run_cmd(
                [str(py), "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"],
                dry_run=args.dry_run,
            )

    print("\n[4/4] Menginstal Demucs (tanpa menimpa build PyTorch)...")
    run_cmd([str(py), "-m", "pip", "install", "demucs"], dry_run=args.dry_run)

    # Keep caches inside the project directory
    os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
    os.environ.setdefault("HF_HOME", str(ROOT / "models" / "huggingface"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(ROOT / "models" / "huggingface" / "hub"))

    print("\n[SELESAI] Setup berhasil!")
    if system == "Windows":
        print("Jalankan aplikasi dengan: start.bat")
    else:
        print("Jalankan aplikasi dengan: chmod +x start.sh && ./start.sh")


if __name__ == "__main__":
    main()
