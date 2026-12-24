"""BS-RoFormer-SW 6-stem separation engine (ONNX) optimized for Intel Arc via OpenVINO GPU,
with cross-platform CUDA / CoreML / OpenVINO CPU / ONNX CPU fallbacks.

Note:
- DirectML is intentionally skipped for BS-RoFormer-SW because parity testing against
  the PyTorch reference showed noticeable numerical drift (cosine ~0.89).
- OpenVINO GPU MUST use `INFERENCE_PRECISION_HINT="f32"` because default FP16 overflows
  (past 65,504) on normal mastered music STFT magnitudes (producing all-NaN -> silent DC
  files). With `f32`, OpenVINO GPU achieves cosine 1.000000 with zero NaN at ~2.9s/chunk.
"""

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
    MODES,
    OPENVINO_CACHE_DIR,
    ROFORMER_CHUNK_SAMPLES,
    ROFORMER_HOP_LENGTH,
    ROFORMER_N_FFT,
    ROFORMER_ONNX_FILE,
    ROFORMER_ONNX_REPO,
    ROFORMER_OVERLAP,
    ROFORMER_STEMS,
    ROFORMER_WIN_LENGTH,
    TARGET_SAMPLE_RATE,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str, dict[str, Any] | None], None]

_ROFORMER_LOCK = threading.Lock()
_CACHED_RUNNER: dict[str, Any] | None = None  # {kind, device_used, device_label, obj, ...}


def unload_roformer_cache() -> None:
    global _CACHED_RUNNER
    with _ROFORMER_LOCK:
        _CACHED_RUNNER = None
    gc.collect()


def _download_model_path(progress_cb: ProgressCallback | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    if progress_cb:
        progress_cb(
            "Loading Model",
            6.0,
            "Menyiapkan model BS-RoFormer-SW 6-stem (~336 MB, unduhan otomatis pertama kali)...",
            None,
        )
    path = hf_hub_download(repo_id=ROFORMER_ONNX_REPO, filename=ROFORMER_ONNX_FILE)
    return Path(path)


def _build_openvino_runner(model_path: Path, ov_device: str) -> dict[str, Any]:
    import openvino as ov  # type: ignore

    core = ov.Core()
    if ov_device not in core.available_devices:
        raise RuntimeError(f"OpenVINO device '{ov_device}' tidak tersedia ({core.available_devices}).")

    OPENVINO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(OPENVINO_CACHE_DIR)})

    ov_model = core.read_model(str(model_path))
    compile_cfg: dict[str, str] = {}
    if ov_device == "GPU":
        # Mandatory: prevent FP16 overflow (NaN -> silent output) on real mastered audio
        compile_cfg["INFERENCE_PRECISION_HINT"] = "f32"
    compiled = core.compile_model(ov_model, ov_device, compile_cfg)
    infer_request = compiled.create_infer_request()
    out_real = compiled.outputs[0]
    out_imag = compiled.outputs[1]

    if ov_device == "GPU":
        dev_name = str(core.get_property("GPU", "FULL_DEVICE_NAME"))
        device_used = "ov_gpu"
        device_label = f"Intel Arc iGPU — OpenVINO GPU FP32 ({dev_name})"
    else:
        device_used = "cpu"
        device_label = "CPU (OpenVINO)"

    return {
        "kind": "openvino",
        "ov_device": ov_device,
        "device_used": device_used,
        "device_label": device_label,
        "core": core,
        "compiled": compiled,
        "request": infer_request,
        "out_real": out_real,
        "out_imag": out_imag,
    }


def _build_ort_runner(model_path: Path, provider: str) -> dict[str, Any]:
    import onnxruntime as ort  # type: ignore

    avail = ort.get_available_providers()
    if provider not in avail:
        raise RuntimeError(f"ONNX Runtime provider '{provider}' tidak tersedia ({avail}).")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=[provider])

    if provider == "CUDAExecutionProvider":
        device_used = "cuda"
        device_label = "NVIDIA CUDA (ONNX Runtime)"
    elif provider == "CoreMLExecutionProvider":
        device_used = "coreml"
        device_label = "Apple CoreML (ONNX Runtime)"
    else:
        device_used = "cpu"
        device_label = "CPU (ONNX Runtime)"

    return {
        "kind": "ort",
        "provider": provider,
        "device_used": device_used,
        "device_label": device_label,
        "session": sess,
        "inp_names": [i.name for i in sess.get_inputs()],
        "out_names": [o.name for o in sess.get_outputs()],
    }


def _candidate_backends(requested_device: str) -> list[tuple[str, str]]:
    """Ordered backend candidates ensuring high numerical accuracy across platforms."""
    req = (requested_device or "auto").lower().strip()
    if req == "cpu":
        return [("openvino", "CPU"), ("ort", "CPUExecutionProvider")]
    if req == "cuda":
        return [("ort", "CUDAExecutionProvider"), ("openvino", "CPU"), ("ort", "CPUExecutionProvider")]
    if req == "mps":
        return [("ort", "CoreMLExecutionProvider"), ("openvino", "CPU"), ("ort", "CPUExecutionProvider")]
    # auto / xpu: OpenVINO GPU (Intel Arc, cos=0.999999 @ 1.46s/chunk) first,
    # then CUDA / CoreML, then accurate CPU fallbacks.
    return [
        ("openvino", "GPU"),
        ("ort", "CUDAExecutionProvider"),
        ("ort", "CoreMLExecutionProvider"),
        ("openvino", "CPU"),
        ("ort", "CPUExecutionProvider"),
    ]


def _get_or_create_runner(
    model_path: Path,
    requested_device: str,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    global _CACHED_RUNNER
    candidates = _candidate_backends(requested_device)

    with _ROFORMER_LOCK:
        if _CACHED_RUNNER is not None:
            cached_pair = (
                (_CACHED_RUNNER["kind"], _CACHED_RUNNER.get("ov_device") or _CACHED_RUNNER.get("provider"))
            )
            if cached_pair in candidates:
                if progress_cb:
                    progress_cb(
                        "Loading Model",
                        14.0,
                        f"Menggunakan BS-RoFormer-SW dari cache ({_CACHED_RUNNER['device_label']})...",
                        {
                            "device_used": _CACHED_RUNNER["device_used"],
                            "device_label": _CACHED_RUNNER["device_label"],
                        },
                    )
                return _CACHED_RUNNER
            _CACHED_RUNNER = None
            gc.collect()

        last_err: Exception | None = None
        for kind, target in candidates:
            try:
                if progress_cb:
                    hint = (
                        " (kompilasi pertama kali ~35–45 detik, lalu di-cache)"
                        if kind == "openvino" and target == "GPU"
                        else ""
                    )
                    progress_cb(
                        "Loading Model",
                        9.0,
                        f"Menginisialisasi BS-RoFormer-SW di {kind.upper()} {target}{hint}...",
                        None,
                    )
                runner = (
                    _build_openvino_runner(model_path, target)
                    if kind == "openvino"
                    else _build_ort_runner(model_path, target)
                )
                _CACHED_RUNNER = runner
                logger.info("BS-RoFormer-SW aktif pada: %s", runner["device_label"])
                return runner
            except Exception as exc:
                last_err = exc
                logger.info("Backend BS-RoFormer-SW (%s/%s) dilewati: %s", kind, target, exc)

        raise RuntimeError(f"Tidak ada backend inferensi yang tersedia untuk BS-RoFormer-SW: {last_err}")


def _run_chunk(runner: dict[str, Any], spec_real: np.ndarray, spec_imag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if runner["kind"] == "openvino":
        out = runner["request"].infer({"spec_real": spec_real, "spec_imag": spec_imag})
        out_r = np.asarray(out[runner["out_real"]], dtype=np.float32)
        out_i = np.asarray(out[runner["out_imag"]], dtype=np.float32)
    else:
        inp_names = runner["inp_names"]
        out_names = runner["out_names"]
        outs = runner["session"].run(out_names, {inp_names[0]: spec_real, inp_names[1]: spec_imag})
        out_r = np.asarray(outs[0], dtype=np.float32)
        out_i = np.asarray(outs[1], dtype=np.float32)

    if not (np.isfinite(out_r).all() and np.isfinite(out_i).all()):
        raise RuntimeError(
            f"Overflow numerik (NaN/Inf) terdeteksi pada backend {runner.get('device_label', '?')}."
        )
    return out_r, out_i


def _separate_overlap_add(
    runner: dict[str, Any],
    mix_np: np.ndarray,
    *,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, np.ndarray]:
    """Run BS-RoFormer-SW on stereo (2, N) float32 array using 4s chunks and smooth overlap-add."""
    total_samples = int(mix_np.shape[1])
    chunk_len = ROFORMER_CHUNK_SAMPLES
    hop_len = max(1, int(round(chunk_len * (1.0 - ROFORMER_OVERLAP))))

    # Pad short tracks up to one chunk
    if total_samples < chunk_len:
        starts = [0]
    else:
        starts = list(range(0, total_samples - chunk_len + 1, hop_len))
        if starts[-1] + chunk_len < total_samples:
            starts.append(total_samples - chunk_len)

    # Raised-cosine (Hann-like) window with small floor to avoid divide-by-zero at boundaries
    fade_win = np.hanning(chunk_len).astype(np.float32)
    fade_win = np.maximum(fade_win, 1e-4)

    accum = np.zeros((len(ROFORMER_STEMS), 2, total_samples), dtype=np.float32)
    weight_sum = np.zeros(total_samples, dtype=np.float32)

    hann_torch = torch.hann_window(ROFORMER_WIN_LENGTH, dtype=torch.float32)
    num_chunks = len(starts)

    for idx, start in enumerate(starts):
        end = min(total_samples, start + chunk_len)
        valid_len = end - start

        chunk = np.zeros((2, chunk_len), dtype=np.float32)
        chunk[:, :valid_len] = mix_np[:, start:end]

        # Exact PyTorch STFT matching model export contract
        chunk_t = torch.from_numpy(chunk)
        spec = torch.stft(
            chunk_t,
            n_fft=ROFORMER_N_FFT,
            hop_length=ROFORMER_HOP_LENGTH,
            win_length=ROFORMER_WIN_LENGTH,
            window=hann_torch,
            center=True,
            normalized=False,
            return_complex=True,
        )
        sr_in = np.ascontiguousarray(spec.real.unsqueeze(0).numpy(), dtype=np.float32)
        si_in = np.ascontiguousarray(spec.imag.unsqueeze(0).numpy(), dtype=np.float32)

        out_r, out_i = _run_chunk(runner, sr_in, si_in)
        # Shape: (1, 6, 2, 1025, 345) -> (6, 2, 1025, 345)
        out_complex = torch.complex(torch.from_numpy(out_r[0]), torch.from_numpy(out_i[0]))

        # iSTFT per stem back to (2, chunk_len)
        stem_wavs = np.empty((len(ROFORMER_STEMS), 2, chunk_len), dtype=np.float32)
        for s_idx in range(len(ROFORMER_STEMS)):
            wav = torch.istft(
                out_complex[s_idx],
                n_fft=ROFORMER_N_FFT,
                hop_length=ROFORMER_HOP_LENGTH,
                win_length=ROFORMER_WIN_LENGTH,
                window=hann_torch,
                center=True,
                normalized=False,
                length=chunk_len,
            )
            stem_wavs[s_idx] = wav.numpy()

        # Blend into accumulator (use flat weight at song edges when only 1 chunk covers them)
        w = np.ones(valid_len, dtype=np.float32) if num_chunks == 1 else fade_win[:valid_len]
        accum[:, :, start:end] += stem_wavs[:, :, :valid_len] * w[None, None, :]
        weight_sum[start:end] += w

        if progress_cb:
            frac = (idx + 1) / num_chunks
            pct = 16.0 + frac * 68.0
            progress_cb(
                "Processing Audio",
                pct,
                f"Memproses BS-RoFormer-SW di {runner['device_label']} — chunk {idx + 1}/{num_chunks} ({int(frac * 100)}%)",
                {"device_used": runner["device_used"], "device_label": runner["device_label"]},
            )

    safe_w = np.maximum(weight_sum, 1e-6)[None, None, :]
    accum /= safe_w

    stems_dict: dict[str, np.ndarray] = {}
    for s_idx, name in enumerate(ROFORMER_STEMS):
        stems_dict[name] = accum[s_idx]
    return stems_dict


def run_roformer_separation(
    *,
    src_path: Path,
    out_dir: Path,
    mode: str,
    output_format: str = "wav",
    requested_device: str = "auto",
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """End-to-end BS-RoFormer-SW 6-stem pipeline: decode -> load ONNX -> overlap-add -> export."""
    t_start = time.time()
    mode_cfg = MODES[mode]
    target_stems = mode_cfg["stems"]

    out_dir.mkdir(parents=True, exist_ok=True)
    decoded_wav = out_dir / "_input_44k.wav"

    try:
        if progress_cb:
            progress_cb("Loading Model", 4.0, "Mendekode file audio ke 44.1 kHz stereo...", None)
        _, meta = decode_to_wav(src_path, decoded_wav, TARGET_SAMPLE_RATE)
        duration = float(meta["duration"])

        model_path = _download_model_path(progress_cb=progress_cb)
        runner = _get_or_create_runner(model_path, requested_device, progress_cb=progress_cb)

        used_device = runner["device_used"]
        used_label = runner["device_label"]

        audio_data, sr = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
        mix_np = audio_data.T  # (2, samples)
        del audio_data

        if progress_cb:
            progress_cb(
                "Processing Audio",
                16.0,
                f"Memulai pemisahan 6 stem (BS-RoFormer-SW) di {used_label}...",
                {"device_used": used_device, "device_label": used_label, "duration": duration},
            )

        try:
            raw_stems = _separate_overlap_add(runner, mix_np, progress_cb=progress_cb)
        except Exception as exc:
            if used_device == "cpu":
                raise
            logger.warning("BS-RoFormer-SW gagal di %s (%s). Fallback ke CPU...", used_label, exc)
            unload_roformer_cache()
            cpu_runner = _get_or_create_runner(model_path, "cpu", progress_cb=progress_cb)
            used_device = cpu_runner["device_used"]
            used_label = f"CPU (Fallback otomatis dari {runner['device_used'].upper()})"
            raw_stems = _separate_overlap_add(cpu_runner, mix_np, progress_cb=progress_cb)

        del mix_np
        gc.collect()

        # Export stems in clean canonical UI order (vocals, drums, bass, guitar, piano, other)
        exported: list[dict[str, Any]] = []
        ordered_names = [n for n in target_stems if n in raw_stems]
        total_out = len(ordered_names)
        for idx, stem_name in enumerate(ordered_names):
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
            arr = raw_stems[stem_name]
            export_stem_file(arr, int(sr), stem_path, output_format)
            peaks = compute_waveform_peaks(arr, num_bars=220)
            exported.append({
                "name": stem_name,
                "filename": filename,
                "size_bytes": stem_path.stat().st_size,
                "peaks": peaks,
            })

        del raw_stems
        gc.collect()

        elapsed = round(time.time() - t_start, 2)
        return {
            "duration": duration,
            "sample_rate": int(sr),
            "device_used": used_device,
            "device_label": used_label,
            "model": mode_cfg["model"],
            "stems": exported,
            "elapsed_seconds": elapsed,
        }
    finally:
        if decoded_wav.exists():
            try:
                decoded_wav.unlink(missing_ok=True)
            except Exception:
                pass
