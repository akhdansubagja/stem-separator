"""FastAPI application for the local Audio Stem Separator."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .audio_utils import probe_audio_info
from .config import (
    ALLOWED_INPUT_EXTENSIONS,
    ALLOWED_OUTPUT_FORMATS,
    DEFAULT_SEGMENT_SECONDS,
    FRONTEND_DIR,
    MAX_SEGMENT_SECONDS,
    MAX_UPLOAD_SIZE_MB,
    MIN_SEGMENT_SECONDS,
    MODES,
    UPLOADS_DIR,
)
from .hardware import get_system_report, log_startup_diagnostics
from .jobs import job_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_startup_diagnostics()
    yield


app = FastAPI(
    title="StemLab — Local Audio Stem Separator",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _media_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".mp3":
        return "audio/mpeg"
    if ext == ".wav":
        return "audio/wav"
    if ext == ".flac":
        return "audio/flac"
    if ext == ".m4a":
        return "audio/mp4"
    if ext == ".zip":
        return "application/zip"
    return "application/octet-stream"


async def _save_upload(upload: UploadFile) -> dict[str, Any]:
    original_name = Path(upload.filename or "audio.mp3").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_INPUT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format file '{ext}' tidak didukung. Gunakan: {', '.join(sorted(ALLOWED_INPUT_EXTENSIONS))}",
        )

    file_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOADS_DIR / file_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    dst_path = upload_dir / original_name

    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    written = 0
    try:
        with dst_path.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Ukuran file melebihi batas maksimal {MAX_UPLOAD_SIZE_MB} MB.",
                    )
                out.write(chunk)
    except HTTPException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Gagal menyimpan file: {exc}") from exc
    finally:
        await upload.close()

    if written == 0:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="File audio kosong.")

    try:
        audio_info = probe_audio_info(dst_path)
    except Exception as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Tidak dapat membaca metadata audio: {exc}") from exc

    meta = {
        "file_id": file_id,
        "filename": original_name,
        "path": str(dst_path),
        **audio_info,
    }
    job_manager.register_upload(file_id, meta)
    return {k: v for k, v in meta.items() if k != "path"}


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Frontend tidak ditemukan</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/system")
async def api_system() -> dict[str, Any]:
    return get_system_report()


@app.get("/api/modes")
async def api_modes() -> dict[str, Any]:
    return {"modes": list(MODES.values())}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    return await _save_upload(file)


@app.post("/api/separate")
async def api_separate(
    file_id: str | None = Form(None),
    file: UploadFile | None = File(None),
    mode: str = Form("6"),
    output_format: str = Form("wav"),
    device: str = Form("auto"),
    segment: float = Form(DEFAULT_SEGMENT_SECONDS),
) -> dict[str, Any]:
    mode = mode.strip()
    if mode not in MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Mode tidak valid: '{mode}'. Pilih: {', '.join(MODES.keys())}.",
        )

    output_format = output_format.lower().strip()
    if output_format not in ALLOWED_OUTPUT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Format output tidak valid: '{output_format}'. Pilih wav atau mp3.")

    device = device.lower().strip()
    if device not in {"auto", "cuda", "xpu", "mps", "cpu"}:
        device = "auto"

    segment_clamped = max(MIN_SEGMENT_SECONDS, min(MAX_SEGMENT_SECONDS, float(segment)))

    if file is not None:
        upload_meta = await _save_upload(file)
        resolved = job_manager.get_upload(upload_meta["file_id"])
    elif file_id:
        resolved = job_manager.get_upload(file_id.strip())
    else:
        raise HTTPException(status_code=400, detail="Harap kirim file_id atau file audio.")

    if not resolved:
        raise HTTPException(status_code=404, detail="File audio tidak ditemukan. Silakan upload ulang.")

    job = job_manager.create_job(
        file_id=resolved["file_id"],
        filename=resolved["filename"],
        source_path=resolved["path"],
        mode=mode,
        output_format=output_format,
        requested_device=device,
        segment=segment_clamped,
        duration=float(resolved.get("duration", 0.0)),
    )
    return job.to_public_dict()


@app.get("/api/jobs")
async def api_list_jobs() -> list[dict[str, Any]]:
    return job_manager.list_jobs()


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> dict[str, Any]:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    return job.to_public_dict()


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")

    loop = asyncio.get_running_loop()
    q = job_manager.subscribe(job_id, loop)

    async def event_stream():
        try:
            initial = job.to_public_dict()
            yield f"data: {json.dumps(initial)}\n\n"
            if initial["status"] in ("done", "error"):
                return

            while True:
                try:
                    payload = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {payload}\n\n"
                    parsed = json.loads(payload)
                    if parsed.get("status") in ("done", "error"):
                        return
                except asyncio.TimeoutError:
                    # Heartbeat keeps localhost SSE connection alive
                    current = job_manager.get_job(job_id)
                    if not current:
                        return
                    data = current.to_public_dict()
                    yield f"data: {json.dumps(data)}\n\n"
                    if data["status"] in ("done", "error"):
                        return
        finally:
            job_manager.unsubscribe(job_id, q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/stream/{stem_name}")
async def api_stream_stem(job_id: str, stem_name: str) -> FileResponse:
    res = job_manager.get_stem_file(job_id, stem_name)
    if not res:
        raise HTTPException(status_code=404, detail="Stem tidak ditemukan.")
    path, _ = res
    return FileResponse(path=str(path), media_type=_media_type_for(path))


@app.get("/api/jobs/{job_id}/download/{stem_name}")
async def api_download_stem(job_id: str, stem_name: str) -> FileResponse:
    res = job_manager.get_stem_file(job_id, stem_name)
    if not res:
        raise HTTPException(status_code=404, detail="Stem tidak ditemukan.")
    path, dl_name = res
    return FileResponse(path=str(path), media_type=_media_type_for(path), filename=dl_name)


@app.get("/api/jobs/{job_id}/download-all")
async def api_download_all(job_id: str) -> FileResponse:
    res = job_manager.get_or_build_zip(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Arsip ZIP belum tersedia untuk job ini.")
    zip_path, dl_name = res
    return FileResponse(path=str(zip_path), media_type="application/zip", filename=dl_name)


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str) -> dict[str, Any]:
    deleted = job_manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
    return {"deleted": True, "job_id": job_id}
