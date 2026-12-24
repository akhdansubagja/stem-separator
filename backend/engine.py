"""Demucs HT stem separation engine with multi-GPU acceleration (CUDA/XPU/MPS), CPU fallback, and memory-safe chunking."""

from __future__ import annotations

import gc
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import torch

from .audio_utils import compute_waveform_peaks, decode_to_wav, export_stem_file
from .config import (
    DEFAULT_OVERLAP,
    DEFAULT_SEGMENT_SECONDS,
    LONG_AUDIO_CHUNK_MINUTES,
    LONG_AUDIO_THRESHOLD_SECONDS,
    MAX_SEGMENT_SECONDS,
    MIN_SEGMENT_SECONDS,
    MODES,
    TARGET_SAMPLE_RATE,
)
from .hardware import select_best_device

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str, dict[str, Any] | None], None]

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL_NAME: str | None = None
_CACHED_MODEL: Any = None


def _clear_memory() -> None:
    gc.collect()
    for mod_name in ("cuda", "xpu"):
        mod = getattr(torch, mod_name, None)
        if mod is not None:
            try:
                if mod.is_available():
                    mod.empty_cache()
            except Exception:
                pass
    mps_mod = getattr(torch, "mps", None)
    if mps_mod is not None:
        try:
            if getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
                mps_mod.empty_cache()
        except Exception:
            pass


def unload_model_cache() -> None:
    global _CACHED_MODEL_NAME, _CACHED_MODEL
    with _MODEL_LOCK:
        _CACHED_MODEL = None
        _CACHED_MODEL_NAME = None
    _clear_memory()


_unload_model_cache = unload_model_cache


def _load_model(model_name: str, progress_cb: ProgressCallback | None = None) -> Any:
    """Load and cache a single Demucs model at a time to protect 16 GB RAM."""
    global _CACHED_MODEL_NAME, _CACHED_MODEL
    from demucs.pretrained import get_model

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_NAME == model_name:
            if progress_cb:
                progress_cb("Loading Model", 12.0, f"Menggunakan model '{model_name}' dari cache memori...", None)
            return _CACHED_MODEL

        # Evict previous model before loading a new one
        if _CACHED_MODEL is not None:
            _CACHED_MODEL = None
            _CACHED_MODEL_NAME = None
            _clear_memory()

        if progress_cb:
            progress_cb(
                "Loading Model",
                6.0,
                f"Memuat model AI '{model_name}' (unduhan otomatis jika pertama kali)...",
                None,
            )

        model = get_model(model_name)
        model.eval()
        _CACHED_MODEL = model
        _CACHED_MODEL_NAME = model_name
        return model


def _estimate_model_max_segment(model: Any, requested_segment: float) -> float:
    """Clamp segment length to what the loaded HTDemucs model supports natively."""
    seg = max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, float(requested_segment)))
    # BagOfModels exposes .models list; HTDemucs exposes .segment (seconds)
    sub_models = getattr(model, "models", [model])
    native_limits = []
    for sm in sub_models:
        s = getattr(sm, "segment", None)
        if isinstance(s, (int, float)) and s > 0:
            native_limits.append(float(s))
    if native_limits:
        seg = min(seg, min(native_limits))
    return round(seg, 2)


def _count_bag_models(model: Any) -> int:
    models = getattr(model, "models", None)
    if models is not None:
        return max(1, len(models))
    return 1


def _separate_tensor(
    model: Any,
    mix_np: np.ndarray,
    *,
    device: str,
    segment_seconds: float,
    shifts: int,
    on_fraction: Callable[[float], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run normalized Demucs separation on a float32 array of shape (channels, samples)."""
    from demucs.apply import apply_model

    total_samples = int(mix_np.shape[1])
    mix_tensor = torch.from_numpy(np.ascontiguousarray(mix_np, dtype=np.float32))

    # Standard Demucs mixture normalization (prevents clipping/drift on quiet or loud masters)
    ref = mix_tensor.mean(0)
    ref_mean = ref.mean()
    ref_std = ref.std()
    if float(ref_std) < 1e-8:
        ref_std = torch.tensor(1.0, dtype=torch.float32)
    norm_mix = ((mix_tensor - ref_mean) / ref_std).unsqueeze(0)  # (1, C, T)

    num_models = _count_bag_models(model)
    seg_samples = max(1, int(segment_seconds * float(getattr(model, "samplerate", TARGET_SAMPLE_RATE))))
    # Track rough completion via Demucs' callback hook
    state_tracker = {"done_steps": 0, "total_steps": 0}
    hop_samples = max(1, int(seg_samples * (1.0 - DEFAULT_OVERLAP)))
    est_chunks = max(1, int(np.ceil(max(total_samples - seg_samples, 0) / hop_samples)) + 1)
    state_tracker["total_steps"] = num_models * max(1, shifts) * est_chunks

    def _demucs_cb(cb_data: dict[str, Any]) -> None:
        if on_fraction is None:
            return
        try:
            if cb_data.get("state") == "end":
                state_tracker["done_steps"] += 1
                frac = min(0.99, state_tracker["done_steps"] / max(1, state_tracker["total_steps"]))
                on_fraction(frac)
        except Exception:
            pass

    safe_segment = _estimate_model_max_segment(model, segment_seconds)

    # Keep model on CPU between segments; apply_model moves chunks cleanly to target device
    with torch.inference_mode():
        out = apply_model(
            model,
            norm_mix,
            shifts=shifts,
            split=True,
            overlap=DEFAULT_OVERLAP,
            progress=False,
            device=torch.device(device),
            num_workers=0,
            segment=safe_segment,
            callback=_demucs_cb if on_fraction is not None else None,
        )

    # out shape: (1, num_sources, C, T) -> CPU numpy
    out_cpu = out[0].detach().cpu() * ref_std + ref_mean
    del out, norm_mix, mix_tensor
    if device != "cpu":
        _clear_memory()

    sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
    stems: dict[str, np.ndarray] = {}
    for idx, name in enumerate(sources):
        stems[name] = out_cpu[idx].numpy().astype(np.float32, copy=False)
    del out_cpu
    return stems


def _separate_with_fallback(
    model: Any,
    mix_np: np.ndarray,
    *,
    device: str,
    device_label: str,
    segment_seconds: float,
    shifts: int,
    progress_cb: ProgressCallback | None,
    prog_start: float,
    prog_end: float,
    chunk_label: str = "",
) -> tuple[dict[str, np.ndarray], str, str]:
    """Run separation on selected device with automatic fallback from GPU (CUDA/XPU/MPS) to CPU."""

    def _emit_frac(frac: float) -> None:
        if progress_cb:
            pct = prog_start + frac * (prog_end - prog_start)
            msg = f"Memproses audio di {device_label}{chunk_label}... ({int(frac * 100)}%)"
            progress_cb("Processing Audio", pct, msg, {"device_used": device, "device_label": device_label})

    try:
        stems = _separate_tensor(
            model,
            mix_np,
            device=device,
            segment_seconds=segment_seconds,
            shifts=shifts,
            on_fraction=_emit_frac,
        )
        return stems, device, device_label
    except Exception as exc:
        if device == "cpu":
            raise
        logger.warning("Akselerasi %s gagal (%s). Fallback otomatis ke CPU...", device, exc)
        _clear_memory()
        fb_device = "cpu"
        fb_label = f"CPU (Fallback otomatis dari {device.upper()})"
        if progress_cb:
            progress_cb(
                "Processing Audio",
                prog_start,
                f"GPU {device.upper()} mengalami kendala, beralih otomatis ke CPU...{chunk_label}",
                {"device_used": fb_device, "device_label": fb_label},
            )

        def _emit_fb_frac(frac: float) -> None:
            if progress_cb:
                pct = prog_start + frac * (prog_end - prog_start)
                msg = f"Memproses audio di {fb_label}{chunk_label}... ({int(frac * 100)}%)"
                progress_cb("Processing Audio", pct, msg, {"device_used": fb_device, "device_label": fb_label})

        stems = _separate_tensor(
            model,
            mix_np,
            device=fb_device,
            segment_seconds=segment_seconds,
            shifts=shifts,
            on_fraction=_emit_fb_frac,
        )
        return stems, fb_device, fb_label


def _separate_long_wav(
    model: Any,
    wav_path: Path,
    *,
    total_frames: int,
    sample_rate: int,
    device: str,
    device_label: str,
    segment_seconds: float,
    shifts: int,
    progress_cb: ProgressCallback | None,
) -> tuple[dict[str, np.ndarray], str, str]:
    """Process long audio (>5 min) in overlapping outer windows to keep peak RAM safely under 16 GB."""
    sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
    chunk_samples = int(LONG_AUDIO_CHUNK_MINUTES * 60 * sample_rate)
    xfade_samples = int(2.0 * sample_rate)  # 2-second linear crossfade between windows
    hop_samples = max(1, chunk_samples - xfade_samples)

    accum: dict[str, np.ndarray] = {
        s: np.zeros((2, total_frames), dtype=np.float32) for s in sources
    }

    starts = list(range(0, total_frames, hop_samples))
    active_device, active_label = device, device_label

    with sf.SoundFile(str(wav_path), "r") as snd:
        for i, start in enumerate(starts):
            end = min(total_frames, start + chunk_samples)
            snd.seek(start)
            block = snd.read(end - start, dtype="float32", always_2d=True).T  # (2, N)

            p0 = 15.0 + (i / len(starts)) * 68.0
            p1 = 15.0 + ((i + 1) / len(starts)) * 68.0
            chunk_label = f" [bagian {i + 1}/{len(starts)}]"

            part_stems, active_device, active_label = _separate_with_fallback(
                model,
                block,
                device=active_device,
                device_label=active_label,
                segment_seconds=segment_seconds,
                shifts=shifts,
                progress_cb=progress_cb,
                prog_start=p0,
                prog_end=p1,
                chunk_label=chunk_label,
            )

            length = end - start
            for s in sources:
                piece = part_stems[s]
                if i > 0 and xfade_samples > 0 and length > xfade_samples:
                    ramp = np.linspace(0.0, 1.0, xfade_samples, dtype=np.float32)[None, :]
                    accum[s][:, start : start + xfade_samples] = (
                        accum[s][:, start : start + xfade_samples] * (1.0 - ramp)
                        + piece[:, :xfade_samples] * ramp
                    )
                    accum[s][:, start + xfade_samples : end] = piece[:, xfade_samples:]
                else:
                    accum[s][:, start:end] = piece

            del block, part_stems
            _clear_memory()
            if end >= total_frames:
                break

    return accum, active_device, active_label


def run_separation(
    *,
    src_path: Path,
    out_dir: Path,
    mode: str,
    output_format: str = "wav",
    requested_device: str = "auto",
    segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
    shifts: int = 1,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """End-to-end separation pipeline: dispatches to Demucs HT or BS-RoFormer-SW (ONNX)."""
    mode_cfg = MODES[mode]
    engine_type = mode_cfg.get("engine", "demucs")

    if engine_type == "roformer_onnx":
        # Evict cached Demucs model before loading BS-RoFormer-SW to keep RAM safe
        unload_model_cache()
        from .roformer_engine import run_roformer_separation

        return run_roformer_separation(
            src_path=src_path,
            out_dir=out_dir,
            mode=mode,
            output_format=output_format,
            requested_device=requested_device,
            progress_cb=progress_cb,
        )

    # Evict cached RoFormer session before loading Demucs to keep RAM safe
    try:
        from .roformer_engine import unload_roformer_cache

        unload_roformer_cache()
    except Exception:
        pass

    t_start = time.time()
    model_name = mode_cfg["model"]
    target_stems = mode_cfg["stems"]
    two_stems = mode_cfg["two_stems"]

    device, device_label = select_best_device(requested_device)
    if progress_cb:
        progress_cb(
            "Loading Model",
            3.0,
            f"Menyiapkan backend: {device_label}",
            {"device_used": device, "device_label": device_label},
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    decoded_wav = out_dir / "_input_44k.wav"

    try:
        # 1. Decode to uniform 44.1 kHz stereo float32 WAV
        if progress_cb:
            progress_cb("Loading Model", 5.0, "Mendekode file audio ke 44.1 kHz stereo...", None)
        _, meta = decode_to_wav(src_path, decoded_wav, TARGET_SAMPLE_RATE)
        duration = float(meta["duration"])
        total_frames = int(meta["frames"])
        sample_rate = int(meta["sample_rate"])

        # 2. Load Demucs model (cached)
        model = _load_model(model_name, progress_cb=progress_cb)

        # 3. Run inference (with automatic outer chunking for songs > 5 minutes)
        if progress_cb:
            progress_cb(
                "Processing Audio",
                15.0,
                f"Memulai pemisahan {mode} stem menggunakan {model_name} di {device_label}...",
                {"device_used": device, "device_label": device_label, "duration": duration},
            )

        if duration > LONG_AUDIO_THRESHOLD_SECONDS:
            raw_stems, used_device, used_label = _separate_long_wav(
                model,
                decoded_wav,
                total_frames=total_frames,
                sample_rate=sample_rate,
                device=device,
                device_label=device_label,
                segment_seconds=segment_seconds,
                shifts=shifts,
                progress_cb=progress_cb,
            )
        else:
            audio_data, sr = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
            mix_np = audio_data.T  # (2, samples)
            del audio_data
            raw_stems, used_device, used_label = _separate_with_fallback(
                model,
                mix_np,
                device=device,
                device_label=device_label,
                segment_seconds=segment_seconds,
                shifts=shifts,
                progress_cb=progress_cb,
                prog_start=15.0,
                prog_end=84.0,
            )
            del mix_np
            sample_rate = int(sr)

        # 4. Assemble target stems (handle 2-stem vocals + instrumental)
        final_stems: dict[str, np.ndarray] = {}
        if two_stems == "vocals":
            vocals = raw_stems["vocals"]
            instrumental = np.zeros_like(vocals, dtype=np.float32)
            for k, arr in raw_stems.items():
                if k != "vocals":
                    instrumental += arr
            final_stems["vocals"] = vocals
            final_stems["instrumental"] = instrumental
        else:
            for name in target_stems:
                if name in raw_stems:
                    final_stems[name] = raw_stems[name]
        del raw_stems
        _clear_memory()

        # 5. Export each stem & compute compact waveform peaks
        exported: list[dict[str, Any]] = []
        total_out = len(final_stems)
        for idx, (stem_name, arr) in enumerate(final_stems.items()):
            pct = 85.0 + (idx / max(1, total_out)) * 13.0
            if progress_cb:
                progress_cb(
                    "Exporting Stems",
                    pct,
                    f"Mengekspor {stem_name}.{output_format} ({idx + 1}/{total_out})...",
                    {"device_used": used_device, "device_label": used_label},
                )
            filename = f"{stem_name}.{output_format}"
            stem_path = out_dir / filename
            export_stem_file(arr, sample_rate, stem_path, output_format)
            peaks = compute_waveform_peaks(arr, num_bars=220)
            exported.append({
                "name": stem_name,
                "filename": filename,
                "size_bytes": stem_path.stat().st_size,
                "peaks": peaks,
            })

        del final_stems
        _clear_memory()

        elapsed = round(time.time() - t_start, 2)
        return {
            "duration": duration,
            "sample_rate": sample_rate,
            "device_used": used_device,
            "device_label": used_label,
            "model": model_name,
            "stems": exported,
            "elapsed_seconds": elapsed,
        }
    finally:
        # Remove temporary decoded 44.1 kHz WAV to keep disk usage lean
        if decoded_wav.exists():
            try:
                decoded_wav.unlink(missing_ok=True)
            except Exception:
                pass
