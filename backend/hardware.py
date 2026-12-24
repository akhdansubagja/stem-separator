"""Cross-platform hardware acceleration detection (CUDA, Intel Arc XPU, Apple MPS, OpenVINO, DirectML) and FFmpeg check."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def detect_ffmpeg() -> dict[str, Any]:
    """Detect FFmpeg from system PATH first, then fall back to imageio-ffmpeg binary."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        version = _get_ffmpeg_version(system_ffmpeg)
        return {
            "available": True,
            "path": system_ffmpeg,
            "source": "system_path",
            "version": version,
        }

    # Fallback: bundled static FFmpeg from imageio-ffmpeg inside .venv
    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            version = _get_ffmpeg_version(bundled)
            return {
                "available": True,
                "path": bundled,
                "source": "imageio_ffmpeg",
                "version": version,
            }
    except Exception as exc:
        logger.debug("imageio-ffmpeg not available: %s", exc)

    return {
        "available": False,
        "path": None,
        "source": None,
        "version": None,
        "hint": (
            "FFmpeg tidak ditemukan. Instal FFmpeg sesuai OS Anda "
            "(Windows: `winget install Gyan.FFmpeg`, macOS: `brew install ffmpeg`, "
            "Linux: `sudo apt install ffmpeg`), atau pastikan paket `imageio-ffmpeg` terpasang."
        ),
    }


def _get_ffmpeg_version(exe_path: str) -> str | None:
    try:
        proc = subprocess.run(
            [exe_path, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.splitlines()[0].strip()
    except Exception:
        pass
    return None


def get_ffmpeg_exe() -> str:
    """Return path to FFmpeg executable or raise RuntimeError with guidance."""
    info = detect_ffmpeg()
    if not info["available"] or not info["path"]:
        raise RuntimeError(info.get("hint", "FFmpeg tidak tersedia."))
    return str(info["path"])


def detect_torch_cuda() -> dict[str, Any]:
    """Check NVIDIA CUDA availability in PyTorch."""
    info: dict[str, Any] = {
        "available": False,
        "device_name": None,
        "torch_version": None,
        "error": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = None
            try:
                p = torch.cuda.get_device_properties(0)
                props = {
                    "total_memory_mb": round(getattr(p, "total_memory", 0) / (1024 * 1024)),
                    "compute_capability": f"{getattr(p, 'major', '?')}.{getattr(p, 'minor', '?')}",
                }
            except Exception:
                pass
            t = torch.zeros((2, 2), device="cuda")
            _ = (t + 1).sum().item()
            del t
            info.update({"available": True, "device_name": name, "properties": props})
        else:
            info["error"] = "CUDA tidak tersedia di build PyTorch/perangkat ini."
    except Exception as exc:
        info["error"] = str(exc)
    return info


def detect_torch_xpu() -> dict[str, Any]:
    """Check native PyTorch Intel Arc (XPU) availability."""
    info: dict[str, Any] = {
        "available": False,
        "device_name": None,
        "torch_version": None,
        "error": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and xpu_mod.is_available():
            name = xpu_mod.get_device_name(0)
            props = None
            try:
                p = xpu_mod.get_device_properties(0)
                props = {
                    "total_memory_mb": round(getattr(p, "total_memory", 0) / (1024 * 1024)),
                    "driver_version": getattr(p, "driver_version", None),
                }
            except Exception:
                pass
            # Run a tiny smoke tensor op to ensure the driver & kernels truly work
            t = torch.zeros((2, 2), device="xpu")
            _ = (t + 1).sum().item()
            del t
            info.update({
                "available": True,
                "device_name": name,
                "properties": props,
            })
        else:
            info["error"] = "Intel XPU tidak tersedia di build PyTorch/perangkat ini."
    except Exception as exc:
        info["error"] = str(exc)
    return info


def detect_torch_mps() -> dict[str, Any]:
    """Check Apple Silicon Metal (MPS) availability in PyTorch."""
    info: dict[str, Any] = {
        "available": False,
        "device_name": None,
        "torch_version": None,
        "error": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            t = torch.zeros((2, 2), device="mps")
            _ = (t + 1).sum().item()
            del t
            info.update({
                "available": True,
                "device_name": f"Apple Silicon GPU ({platform.processor() or platform.machine()})",
            })
        else:
            info["error"] = "Apple MPS tidak tersedia di perangkat ini."
    except Exception as exc:
        info["error"] = str(exc)
    return info


def detect_openvino() -> dict[str, Any]:
    """Check OpenVINO runtime and detected devices (CPU, GPU/Intel Arc, NPU)."""
    info: dict[str, Any] = {
        "available": False,
        "version": None,
        "devices": [],
        "device_names": {},
        "has_gpu": False,
        "has_npu": False,
        "error": None,
    }
    try:
        import openvino as ov  # type: ignore

        core = ov.Core()
        devices = list(core.available_devices)
        device_names: dict[str, str] = {}
        for dev in devices:
            try:
                device_names[dev] = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                device_names[dev] = dev
        info.update({
            "available": True,
            "version": getattr(ov, "__version__", None),
            "devices": devices,
            "device_names": device_names,
            "has_gpu": any(d.startswith("GPU") for d in devices),
            "has_npu": any(d.startswith("NPU") for d in devices),
        })
    except Exception as exc:
        info["error"] = str(exc)
    return info


def detect_onnx_directml() -> dict[str, Any]:
    """Check ONNX Runtime DirectML execution provider availability (Windows)."""
    info: dict[str, Any] = {
        "available": False,
        "version": None,
        "providers": [],
        "error": None,
    }
    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
        info.update({
            "available": "DmlExecutionProvider" in providers,
            "version": getattr(ort, "__version__", None),
            "providers": providers,
        })
    except Exception as exc:
        info["error"] = str(exc)
    return info


def get_memory_info() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    return {
        "total_gb": round(vm.total / (1024 ** 3), 2),
        "available_gb": round(vm.available / (1024 ** 3), 2),
        "used_gb": round(vm.used / (1024 ** 3), 2),
        "percent": vm.percent,
    }


def select_best_device(requested: str = "auto") -> tuple[str, str]:
    """Choose the best execution device for PyTorch inference.

    Priority when requested == 'auto':
      1. 'cuda' (NVIDIA GPU)
      2. 'xpu'  (Intel Arc / Xe GPU)
      3. 'mps'  (Apple Silicon GPU)
      4. 'cpu'  (Universal CPU fallback)
    """
    req = (requested or "auto").lower().strip()
    if req == "cpu":
        return "cpu", "CPU (Manual)"

    detectors = [
        ("cuda", detect_torch_cuda, lambda name: f"NVIDIA CUDA ({name})"),
        ("xpu", detect_torch_xpu, lambda name: f"Intel Arc iGPU — XPU ({name})"),
        ("mps", detect_torch_mps, lambda name: f"Apple Silicon MPS ({name})"),
    ]

    for dev_key, detector, formatter in detectors:
        if req in ("auto", dev_key):
            info = detector()
            if info["available"]:
                return dev_key, formatter(info["device_name"])
            if req == dev_key:
                logger.warning("%s diminta tetapi tidak tersedia (%s). Fallback ke CPU.", dev_key.upper(), info.get("error"))
                return "cpu", f"CPU (Fallback — {dev_key.upper()} tidak tersedia)"

    return "cpu", "CPU (Fallback — GPU tidak terdeteksi)"


def get_system_report() -> dict[str, Any]:
    """Build a full diagnostics report for /api/system and startup logging."""
    ffmpeg = detect_ffmpeg()
    cuda = detect_torch_cuda()
    xpu = detect_torch_xpu()
    mps = detect_torch_mps()
    openvino = detect_openvino()
    directml = detect_onnx_directml()
    recommended_device, recommended_label = select_best_device("auto")

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "memory": get_memory_info(),
        "ffmpeg": ffmpeg,
        "acceleration": {
            "torch_cuda": cuda,
            "torch_xpu": xpu,
            "torch_mps": mps,
            "openvino": openvino,
            "onnxruntime_directml": directml,
        },
        "recommended_device": recommended_device,
        "recommended_label": recommended_label,
    }


def log_startup_diagnostics() -> dict[str, Any]:
    report = get_system_report()
    print("\n" + "=" * 66)
    print("  STEMLAB — DIAGNOSTIK SISTEM & AKSELERASI HARDWARE")
    print("=" * 66)
    print(f"  OS            : {report['os']}")
    print(f"  Python        : {report['python']}")
    mem = report["memory"]
    print(f"  RAM           : {mem['available_gb']} GB tersedia / {mem['total_gb']} GB total")

    ff = report["ffmpeg"]
    if ff["available"]:
        print(f"  FFmpeg        : OK [{ff['source']}] -> {ff['path']}")
    else:
        print("  FFmpeg        : TIDAK DITEMUKAN!")
        print(f"                  {ff.get('hint')}")

    acc = report["acceleration"]
    cuda = acc["torch_cuda"]
    if cuda["available"]:
        print(f"  NVIDIA CUDA   : AKTIF — {cuda['device_name']} (torch {cuda['torch_version']})")
    else:
        print("  NVIDIA CUDA   : Tidak aktif")

    xpu = acc["torch_xpu"]
    if xpu["available"]:
        print(f"  Intel XPU     : AKTIF — {xpu['device_name']} (torch {xpu['torch_version']})")
    else:
        print("  Intel XPU     : Tidak aktif")

    mps = acc["torch_mps"]
    if mps["available"]:
        print(f"  Apple MPS     : AKTIF — {mps['device_name']} (torch {mps['torch_version']})")
    else:
        print("  Apple MPS     : Tidak aktif")

    ov = acc["openvino"]
    if ov["available"]:
        print(f"  OpenVINO      : {ov['version']} — devices: {', '.join(ov['devices'])}")
    else:
        print("  OpenVINO      : Tidak terpasang (opsional)")

    dml = acc["onnxruntime_directml"]
    if dml["available"]:
        print(f"  ONNX DirectML : AKTIF (onnxruntime {dml['version']})")
    else:
        print("  ONNX DirectML : Tidak aktif (opsional)")

    print("-" * 66)
    print(f"  Backend Aktif : {report['recommended_label']}")
    print("=" * 66 + "\n")
    return report
