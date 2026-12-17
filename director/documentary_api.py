"""Documentary-mode API and queue, isolated from the Lifestyle queue and config writes."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .config import DEFAULT_CONFIG_PATH, IMAGE_EXTENSIONS, ExtractionConfig
from .documentary_pipeline import (
    AUDIO_EXTENSIONS,
    DOC_EXTENSIONS,
    documentary_directories,
    ensure_documentary_directories,
    run_documentary_pipeline,
)
from .media_registry import list_project_videos

router = APIRouter()
_QUEUE_PATH = DEFAULT_CONFIG_PATH.parent / "documentary_queue.json"
_ALLOWED_UPLOADS = {
    "subject_reference": IMAGE_EXTENSIONS,
    "narrator_reference": IMAGE_EXTENSIONS,
    "evidence": IMAGE_EXTENSIONS | DOC_EXTENSIONS,
    "script": {".txt", ".md", ".docx"},
    "voiceover": AUDIO_EXTENSIONS,
}


class DocumentaryProjectRequest(BaseModel):
    folder: str


class DocumentaryRemoveRequest(BaseModel):
    task_id: str


class DocumentaryQueue:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.items: list[dict[str, Any]] = []
        self.logs: deque[dict[str, str]] = deque(maxlen=100)
        self.running = False
        self.worker: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(_QUEUE_PATH.read_text(encoding="utf-8"))
            self.items = [row for row in data.get("items", []) if isinstance(row, dict)]
            self.logs.extend(row for row in data.get("logs", []) if isinstance(row, dict))
            for item in self.items:
                if item.get("status") == "processing":
                    item.update(status="pending", stage="queued", message="Waiting to resume Documentary workflow", updated_at=time.time())
            self._save_locked()
        except FileNotFoundError:
            return
        except Exception:
            self.items = []
            self.logs.clear()

    def _save_locked(self) -> None:
        _QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = _QUEUE_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps({"items": self.items, "logs": list(self.logs)}, indent=2), encoding="utf-8")
        os.replace(temp, _QUEUE_PATH)

    def log(self, level: str, message: str) -> None:
        with self.lock:
            self.logs.append({"ts": time.strftime("%H:%M:%S"), "level": level, "text": message})
            self._save_locked()


queue = DocumentaryQueue()


def documentary_is_running() -> bool:
    with queue.lock:
        return queue.running


def _folder_info(folder: str) -> tuple[Path, dict[str, Path], int]:
    target = Path(folder).expanduser().resolve()
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Project folder not found: {target}")
    videos = list_project_videos(ExtractionConfig(input_folder=str(target)))
    if not videos:
        raise HTTPException(status_code=400, detail=f"No source videos found in {target}.")
    paths = ensure_documentary_directories(target)
    return target, paths, len(videos)


def _public_item(item: dict[str, Any]) -> dict[str, Any]:
    return {key: item.get(key) for key in (
        "task_id", "folder", "name", "status", "stage", "message", "video_count",
        "subject_reference_count", "narrator_reference_count", "evidence_count",
        "script_count", "voiceover_count", "progress_percent", "updated_at", "result",
    )}


@router.get("/api/documentary/state")
def get_documentary_state(request: Request) -> dict[str, Any]:
    busy_check = getattr(request.app.state, "lifestyle_pipeline_is_busy", None)
    lifestyle_busy = bool(busy_check()) if callable(busy_check) else False
    with queue.lock:
        items = [_public_item(item) for item in queue.items]
        return {"mode": "documentary", "running": queue.running, "lifestyle_busy": lifestyle_busy, "items": items, "logs": list(queue.logs)}


@router.post("/api/documentary/browse")
def browse_documentary_folder() -> dict[str, Any]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title="Choose a Documentary project folder")
        root.destroy()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Folder picker error: {exc}") from exc
    if not folder:
        return {"cancelled": True}
    return {"cancelled": False, "folder": str(Path(folder).resolve())}


@router.post("/api/documentary/add")
def add_documentary_project(req: DocumentaryProjectRequest) -> dict[str, Any]:
    target, paths, video_count = _folder_info(req.folder)
    folder_key = str(target).casefold()
    with queue.lock:
        existing = next((item for item in queue.items if str(item.get("folder", "")).casefold() == folder_key and item.get("status") in {"pending", "processing", "needs_inputs", "error"}), None)
        if existing:
            raise HTTPException(status_code=409, detail=f"{target.name} is already in the Documentary queue.")
        item = {
            "task_id": uuid.uuid4().hex, "folder": str(target), "name": target.name,
            "status": "pending", "stage": "queued", "message": "Waiting in Documentary queue",
            "video_count": video_count,
            "subject_reference_count": sum(1 for p in paths["subject_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            "narrator_reference_count": sum(1 for p in paths["narrator_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            "evidence_count": sum(1 for p in paths["evidence_sources"].iterdir() if p.is_file()),
            "script_count": sum(1 for p in paths["scripts"].iterdir() if p.is_file()),
            "voiceover_count": sum(1 for p in paths["voiceovers"].iterdir() if p.is_file()),
            "progress_percent": 0, "created_at": time.time(), "updated_at": time.time(), "result": None,
        }
        queue.items.append(item)
        queue.logs.append({"ts": time.strftime("%H:%M:%S"), "level": "info", "text": f"Added {target.name} to Documentary Mode."})
        queue._save_locked()
    return {"item": _public_item(item)}


@router.post("/api/documentary/upload")
async def upload_documentary_assets(
    folder: str = Form(...),
    kind: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    if kind not in _ALLOWED_UPLOADS:
        raise HTTPException(status_code=400, detail="Choose a supported Documentary asset type.")
    target = Path(folder).expanduser().resolve()
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Project folder not found.")
    with queue.lock:
        active = next((row for row in queue.items if str(row.get("folder", "")).casefold() == str(target).casefold() and row.get("status") == "processing"), None)
        if active:
            raise HTTPException(status_code=409, detail="Project materials are locked while this Documentary project is processing.")
    paths = ensure_documentary_directories(target)
    dest_key = {
        "subject_reference": "subject_references", "narrator_reference": "narrator_references",
        "evidence": "evidence_sources", "script": "scripts", "voiceover": "voiceovers",
    }[kind]
    saved = []
    for upload in files:
        name = Path(upload.filename or "upload").name
        suffix = Path(name).suffix.lower()
        if suffix not in _ALLOWED_UPLOADS[kind]:
            raise HTTPException(status_code=400, detail=f"Unsupported {kind} file: {name}")
        dest = paths[dest_key] / name
        if dest.exists():
            dest = paths[dest_key] / f"{dest.stem}_{uuid.uuid4().hex[:8]}{dest.suffix}"
        with dest.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                out.write(chunk)
        saved.append(dest.name)
    with queue.lock:
        item = next((row for row in queue.items if str(row.get("folder", "")).casefold() == str(target).casefold()), None)
        if item:
            item["subject_reference_count"] = sum(1 for p in paths["subject_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            item["narrator_reference_count"] = sum(1 for p in paths["narrator_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            item["evidence_count"] = sum(1 for p in paths["evidence_sources"].iterdir() if p.is_file())
            item["script_count"] = sum(1 for p in paths["scripts"].iterdir() if p.is_file())
            item["voiceover_count"] = sum(1 for p in paths["voiceovers"].iterdir() if p.is_file())
            item["updated_at"] = time.time()
            queue._save_locked()
    return {"saved": saved, "kind": kind}


@router.post("/api/documentary/remove")
def remove_documentary_project(req: DocumentaryRemoveRequest) -> dict[str, Any]:
    with queue.lock:
        item = next((row for row in queue.items if row.get("task_id") == req.task_id), None)
        if not item:
            raise HTTPException(status_code=404, detail="Documentary project not found.")
        if item.get("status") == "processing":
            raise HTTPException(status_code=409, detail="A Documentary project cannot be removed while it is processing.")
        queue.items = [row for row in queue.items if row.get("task_id") != req.task_id]
        queue._save_locked()
    return {"removed": True}


def _run_documentary_queue() -> None:
    try:
        while True:
            with queue.lock:
                item = next((row for row in queue.items if row.get("status") == "pending"), None)
                if not item:
                    break
                item_id = item["task_id"]
                item.update(status="processing", stage="preparing", message="Preparing isolated Documentary output folders", updated_at=time.time())
                queue._save_locked()

            def progress(message: str, percent: float) -> None:
                with queue.lock:
                    current = next((row for row in queue.items if row.get("task_id") == item_id), None)
                    if current:
                        current.update(stage="processing", message=message, progress_percent=round(percent, 1), updated_at=time.time())
                        queue._save_locked()

            try:
                folder = Path(item["folder"])
                result = run_documentary_pipeline(folder, progress=progress)
                with queue.lock:
                    current = next(row for row in queue.items if row.get("task_id") == item_id)
                    current.update(status="completed", stage="review", message="Subject cuts and evidence matches are ready for review", progress_percent=100, result={"subject_clip_count": result["subject_clip_count"], "evidence_count": result["evidence_count"], "evidence_match_count": result["timeline"]["evidence_match_count"], "needs_review_count": result["timeline"]["needs_review_count"]}, updated_at=time.time())
                    queue.logs.append({"ts": time.strftime("%H:%M:%S"), "level": "success", "text": f"Completed Documentary preparation for {current['name']}."})
                    queue._save_locked()
            except Exception as exc:
                with queue.lock:
                    current = next((row for row in queue.items if row.get("task_id") == item_id), None)
                    if current:
                        current.update(status="needs_inputs" if "subject reference" in str(exc).lower() else "error", stage="review", message=str(exc), updated_at=time.time())
                        queue.logs.append({"ts": time.strftime("%H:%M:%S"), "level": "error", "text": f"{current['name']}: {exc}"})
                        queue._save_locked()
    finally:
        with queue.lock:
            queue.running = False
            queue.worker = None
            queue._save_locked()


@router.post("/api/documentary/start")
def start_documentary_queue(request: Request) -> dict[str, Any]:
    busy_check = getattr(request.app.state, "lifestyle_pipeline_is_busy", None)
    if callable(busy_check) and busy_check():
        raise HTTPException(status_code=409, detail="Lifestyle Mode is currently cutting or processing its queue. Documentary Mode is queued separately and can start after that job finishes.")
    with queue.lock:
        if queue.running:
            return {"started": False, "reason": "Documentary queue is already running."}
        for item in queue.items:
            if item.get("status") in {"error", "needs_inputs"}:
                item.update(status="pending", stage="queued", message="Queued to retry Documentary workflow", updated_at=time.time())
        if not any(item.get("status") == "pending" for item in queue.items):
            raise HTTPException(status_code=409, detail="Add a Documentary project to the queue first.")
        queue.running = True
        queue.worker = threading.Thread(target=_run_documentary_queue, daemon=True, name="director-documentary-queue")
        queue.worker.start()
        return {"started": True}


def _find_item(task_id: str) -> dict[str, Any]:
    with queue.lock:
        item = next((row.copy() for row in queue.items if row.get("task_id") == task_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Documentary project not found.")
    return item


@router.get("/api/documentary/items/{task_id}/timeline")
def get_documentary_timeline(task_id: str) -> dict[str, Any]:
    item = _find_item(task_id)
    paths = documentary_directories(Path(item["folder"]))
    if not paths["project"].is_file():
        raise HTTPException(status_code=404, detail="Documentary evidence map is not ready yet.")
    return json.loads(paths["project"].read_text(encoding="utf-8"))


@router.get("/api/documentary/items/{task_id}/evidence/{filename}")
def get_documentary_evidence(task_id: str, filename: str) -> FileResponse:
    item = _find_item(task_id)
    safe_name = Path(filename).name
    path = documentary_directories(Path(item["folder"]))["evidence_frames"] / safe_name
    if safe_name != filename or not path.is_file():
        raise HTTPException(status_code=404, detail="Evidence preview not found.")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/api/documentary/items/{task_id}/asset/{filename}")
def get_documentary_evidence_asset(task_id: str, filename: str) -> FileResponse:
    item = _find_item(task_id)
    safe_name = Path(filename).name
    path = documentary_directories(Path(item["folder"]))["evidence_sources"] / safe_name
    if safe_name != filename or path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise HTTPException(status_code=404, detail="Evidence image not found.")
    return FileResponse(path)
