"""Background job manager with single-worker queue, SSE broadcasts, ZIP export, and cleanup."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import shutil
import threading
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import MODES, OUTPUTS_DIR, STEM_METADATA, UPLOADS_DIR
from .engine import run_separation

logger = logging.getLogger(__name__)


def sanitize_filename(name: str) -> str:
    stem = Path(name).stem
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" .")
    return cleaned[:80] or "audio"


@dataclass
class JobState:
    job_id: str
    file_id: str
    filename: str
    source_path: str
    mode: str
    model: str
    output_format: str
    requested_device: str
    segment: float
    duration: float = 0.0
    status: str = "queued"  # queued | running | done | error
    stage: str = "Loading Model"
    progress: float = 0.0
    message: str = "Menunggu giliran proses..."
    device_used: str = ""
    device_label: str = ""
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_seconds: float = 0.0
    stems: list[dict[str, Any]] = field(default_factory=list)
    zip_path: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        elapsed = self.elapsed_seconds
        if self.status == "running" and self.started_at is not None:
            elapsed = round(time.time() - self.started_at, 1)
        data = asdict(self)
        data.pop("source_path", None)
        data.pop("zip_path", None)
        data["elapsed_seconds"] = round(elapsed, 1)
        return data


class JobManager:
    """Thread-safe job queue running one inference job at a time to protect 16 GB RAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}
        self._uploads: dict[str, dict[str, Any]] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._work_queue: queue.Queue[str] = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, name="stem-worker", daemon=True)
        self._worker.start()

    # ---------- Uploads registry ----------
    def register_upload(self, file_id: str, meta: dict[str, Any]) -> None:
        with self._lock:
            self._uploads[file_id] = meta

    def get_upload(self, file_id: str) -> dict[str, Any] | None:
        with self._lock:
            meta = self._uploads.get(file_id)
            if meta and Path(meta["path"]).exists():
                return dict(meta)
        # Recover if server restarted while file is still inside uploads/<file_id>/
        candidate_dir = UPLOADS_DIR / file_id
        if candidate_dir.exists() and candidate_dir.is_dir():
            files = [p for p in candidate_dir.iterdir() if p.is_file()]
            if files:
                p = files[0]
                return {
                    "file_id": file_id,
                    "filename": p.name,
                    "path": str(p),
                    "duration": 0.0,
                }
        return None

    # ---------- Job lifecycle ----------
    def create_job(
        self,
        *,
        file_id: str,
        filename: str,
        source_path: str,
        mode: str,
        output_format: str,
        requested_device: str,
        segment: float,
        duration: float = 0.0,
    ) -> JobState:
        mode_cfg = MODES[mode]
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            file_id=file_id,
            filename=filename,
            source_path=source_path,
            mode=mode,
            model=mode_cfg["model"],
            output_format=output_format,
            requested_device=requested_device,
            segment=segment,
            duration=duration,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._work_queue.put(job_id)
        return job

    def get_job(self, job_id: str) -> JobState | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_public_dict() for j in jobs[:25]]

    def get_stem_file(self, job_id: str, stem_name: str) -> tuple[Path, str] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            for stem in job.stems:
                if stem["name"] == stem_name:
                    path = OUTPUTS_DIR / job_id / stem["filename"]
                    if path.exists():
                        safe_base = sanitize_filename(job.filename)
                        dl_name = f"{safe_base}_{stem['name']}.{job.output_format}"
                        return path, dl_name
        return None

    def get_or_build_zip(self, job_id: str) -> tuple[Path, str] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status != "done":
                return None
            safe_base = sanitize_filename(job.filename)
            suffix = "6stem_roformer" if job.mode == "6-roformer" else f"{job.mode}stems"
            dl_name = f"{safe_base}_{suffix}.zip"
            job_dir = OUTPUTS_DIR / job_id
            zip_path = job_dir / dl_name
            stems_copy = list(job.stems)

        if zip_path.exists():
            return zip_path, dl_name

        job_dir.mkdir(parents=True, exist_ok=True)
        tmp_zip = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for stem in stems_copy:
                stem_path = job_dir / stem["filename"]
                if stem_path.exists():
                    zf.write(stem_path, arcname=f"{safe_base}_{stem['name']}.{job.output_format}")
        tmp_zip.replace(zip_path)

        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].zip_path = str(zip_path)
        return zip_path, dl_name

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.pop(job_id, None)
        job_dir = OUTPUTS_DIR / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
        return job is not None

    # ---------- SSE Subscriptions ----------
    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, sq) for (lp, sq) in subs if sq is not q]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def _notify(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            payload = json.dumps(job.to_public_dict())
            subs = list(self._subscribers.get(job_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(_safe_put, q, payload)
            except Exception:
                pass

    # ---------- Worker ----------
    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for k, v in kwargs.items():
                setattr(job, k, v)
        self._notify(job_id)

    def _worker_loop(self) -> None:
        while True:
            job_id = self._work_queue.get()
            try:
                self._process_job(job_id)
            except Exception as exc:
                logger.exception("Unhandled error in job %s", job_id)
                self._update(
                    job_id,
                    status="error",
                    stage="Error",
                    message=str(exc),
                    error=str(exc),
                    finished_at=time.time(),
                )
            finally:
                self._work_queue.task_done()

    def _process_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return

        started = time.time()
        self._update(
            job_id,
            status="running",
            stage="Loading Model",
            progress=2.0,
            message="Menyiapkan pemisahan audio...",
            started_at=started,
        )

        out_dir = OUTPUTS_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        def on_progress(stage: str, progress: float, message: str, extra: dict[str, Any] | None = None) -> None:
            updates: dict[str, Any] = {
                "stage": stage,
                "progress": round(float(progress), 1),
                "message": message,
            }
            if extra:
                updates.update(extra)
            self._update(job_id, **updates)

        try:
            result = run_separation(
                src_path=Path(job.source_path),
                out_dir=out_dir,
                mode=job.mode,
                output_format=job.output_format,
                requested_device=job.requested_device,
                segment_seconds=job.segment,
                progress_cb=on_progress,
            )

            stems_public: list[dict[str, Any]] = []
            for s in result["stems"]:
                meta = STEM_METADATA.get(s["name"], {"label": s["name"].title(), "label_id": s["name"].title(), "color": "#64748b", "icon": "music"})
                stems_public.append({
                    "name": s["name"],
                    "label": meta["label"],
                    "label_id": meta["label_id"],
                    "color": meta["color"],
                    "icon": meta["icon"],
                    "filename": s["filename"],
                    "size_bytes": s["size_bytes"],
                    "peaks": s["peaks"],
                    "stream_url": f"/api/jobs/{job_id}/stream/{s['name']}",
                    "download_url": f"/api/jobs/{job_id}/download/{s['name']}",
                })

            finished = time.time()
            self._update(
                job_id,
                status="done",
                stage="Done",
                progress=100.0,
                message=f"Selesai memisahkan {len(stems_public)} stem ({result['device_label']}).",
                duration=result["duration"],
                device_used=result["device_used"],
                device_label=result["device_label"],
                stems=stems_public,
                finished_at=finished,
                elapsed_seconds=round(finished - started, 1),
            )
        except Exception as exc:
            finished = time.time()
            logger.exception("Job %s failed", job_id)
            self._update(
                job_id,
                status="error",
                stage="Error",
                message=f"Gagal: {exc}",
                error=str(exc),
                finished_at=finished,
                elapsed_seconds=round(finished - started, 1),
            )


def _safe_put(q: asyncio.Queue, item: str) -> None:
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        try:
            q.get_nowait()
            q.put_nowait(item)
        except Exception:
            pass


job_manager = JobManager()
