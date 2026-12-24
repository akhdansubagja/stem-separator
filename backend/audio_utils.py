"""Audio decoding, metadata probing, stem export (WAV/MP3 320kbps), and waveform peaks."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .config import MP3_BITRATE, TARGET_SAMPLE_RATE
from .hardware import get_ffmpeg_exe

logger = logging.getLogger(__name__)

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe_audio_info(file_path: Path) -> dict[str, Any]:
    """Read duration, sample rate, and channel count for any supported audio file."""
    size_bytes = file_path.stat().st_size

    # Fast path via libsndfile (handles WAV, FLAC, and modern MP3)
    try:
        info = sf.info(str(file_path))
        return {
            "duration": round(float(info.duration), 3),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "size_bytes": size_bytes,
            "format": file_path.suffix.lower().lstrip("."),
        }
    except Exception:
        pass

    # Universal fallback via FFmpeg stderr (handles M4A/AAC and exotic MP3s)
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(file_path)],
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=_NO_WINDOW,
    )
    stderr = proc.stderr or ""
    duration = 0.0
    m = _DURATION_RE.search(stderr)
    if m:
        hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
        duration = hours * 3600 + mins * 60 + secs

    sr_match = re.search(r"(\d{4,6})\s*Hz", stderr)
    sample_rate = int(sr_match.group(1)) if sr_match else TARGET_SAMPLE_RATE
    channels = 1 if re.search(r"\bmono\b", stderr, re.IGNORECASE) else 2

    return {
        "duration": round(duration, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "size_bytes": size_bytes,
        "format": file_path.suffix.lower().lstrip("."),
    }


def decode_to_wav(src_path: Path, dst_wav: Path, sample_rate: int = TARGET_SAMPLE_RATE) -> tuple[Path, dict[str, Any]]:
    """Decode any input audio (.mp3/.wav/.flac/.m4a) to stereo float32 WAV at 44.1 kHz."""
    ffmpeg = get_ffmpeg_exe()
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(src_path),
        "-vn",
        "-ac", "2",
        "-ar", str(sample_rate),
        "-c:a", "pcm_f32le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown FFmpeg error").strip()
        raise RuntimeError(f"Gagal membaca/mengonversi file audio dengan FFmpeg: {err}")

    info = sf.info(str(dst_wav))
    meta = {
        "duration": round(float(info.duration), 3),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
    }
    return dst_wav, meta


def compute_waveform_peaks(audio_ch_first: np.ndarray, num_bars: int = 220) -> list[float]:
    """Compute normalized waveform bar amplitudes in [0.0, 1.0] from shape (channels, samples)."""
    if audio_ch_first.size == 0:
        return [0.0] * num_bars

    # Average stereo to mono magnitude safely without creating huge extra copies
    if audio_ch_first.ndim == 2:
        mono = np.mean(np.abs(audio_ch_first), axis=0)
    else:
        mono = np.abs(audio_ch_first)

    total = mono.shape[0]
    if total < num_bars:
        vals = np.interp(np.linspace(0, max(total - 1, 0), num_bars), np.arange(total), mono)
    else:
        step = total // num_bars
        trimmed = mono[: step * num_bars].reshape(num_bars, step)
        # Blend RMS and peak slightly so transients stay visible
        rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
        peak = np.max(trimmed, axis=1)
        vals = 0.65 * peak + 0.35 * rms

    max_val = float(np.max(vals))
    if max_val > 1e-6:
        vals = vals / max_val
    return [round(float(v), 3) for v in np.clip(vals, 0.0, 1.0)]


def _prevent_clipping(audio: np.ndarray, max_peak: float = 0.99) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > max_peak:
        audio = audio * (max_peak / peak)
    return audio


def export_stem_file(
    audio_ch_first: np.ndarray,
    sample_rate: int,
    out_path: Path,
    output_format: str = "wav",
) -> Path:
    """Export a separated stem (shape: channels, samples) as 16-bit WAV or 320kbps MP3."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_audio = _prevent_clipping(np.asarray(audio_ch_first, dtype=np.float32))
    interleaved = safe_audio.T  # shape: (samples, channels)

    fmt = output_format.lower().strip()
    if fmt == "wav":
        sf.write(str(out_path), interleaved, sample_rate, subtype="PCM_16")
        return out_path

    if fmt == "mp3":
        # Prefer FFmpeg libmp3lame 320kbps for broad compatibility; fallback to lameenc
        try:
            ffmpeg = get_ffmpeg_exe()
            tmp_wav = out_path.with_suffix(".tmp.wav")
            try:
                sf.write(str(tmp_wav), interleaved, sample_rate, subtype="PCM_16")
                cmd = [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-i", str(tmp_wav),
                    "-c:a", "libmp3lame",
                    "-b:a", MP3_BITRATE,
                    str(out_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr or "FFmpeg MP3 encode failed")
            finally:
                if tmp_wav.exists():
                    tmp_wav.unlink(missing_ok=True)
            return out_path
        except Exception as exc:
            logger.warning("FFmpeg MP3 encoding gagal (%s), mencoba lameenc fallback.", exc)
            return _export_mp3_lameenc(interleaved, sample_rate, out_path)

    raise ValueError(f"Format output tidak didukung: {output_format}")


def _export_mp3_lameenc(interleaved: np.ndarray, sample_rate: int, out_path: Path) -> Path:
    import lameenc  # type: ignore

    pcm16 = np.clip(interleaved * 32767.0, -32768, 32767).astype(np.int16)
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(320)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(interleaved.shape[1] if interleaved.ndim == 2 else 1)
    encoder.set_quality(2)  # High quality
    mp3_bytes = encoder.encode(pcm16.tobytes())
    mp3_bytes += encoder.flush()
    out_path.write_bytes(mp3_bytes)
    return out_path
