"""FastAPI local web dashboard backend for Kataclip AI."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .arranger import (
    arrange_beats_multitrack,
    arrange_beats_to_clips,
    classify_editor_image_assets,
    export_filmora_timeline,
    load_available_clips_for_arranger,
    load_timeline_project,
    normalize_category,
    save_timeline_project,
)
from .broll_engine import BROLL_PRESETS, BrollEngine
from .config import (
    DEFAULT_CONFIG_PATH,
    ExtractionConfig,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ensure_project_folders,
)
from .cta_sfx import ensure_cta_effects, find_cta_effect_events
from .curator import curate_project_clips, label_project_clips
from .documentary_api import documentary_is_running, router as documentary_router
from .extractor import ProgressEvent, SoloExtractor, load_manifest, resolve_record_file, save_manifest
from .face_engine import FaceEngine
from .filmora_wfp import export_filmora_wfp_project
from .logo_blur import apply_clip_blur_state
from .media_registry import (
    add_linked_videos,
    list_project_videos,
    remove_video_from_project,
    resolve_project_video,
    video_id_for_path,
)
from .subtitle_blur import blur_existing_clip_file, restore_original_clip_file
from .video_utils import _find_binary, generate_thumbnail, probe_video
from .voiceover_engine import (
    WordTimestamp,
    align_script_to_words,
    build_reading_momentum_beats,
    extract_script_text,
    probe_audio_duration,
    transcribe_voiceover_words,
)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma"}

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    if not DEFAULT_CONFIG_PATH.exists():
        cfg.save()
    yield


app = FastAPI(title="Kataclip AI — Solo Subject Auto-Cutter", version="0.1.0", lifespan=_lifespan)
app.include_router(documentary_router)

# Shared runtime state
_engine_lock = threading.Lock()
_shared_engine: Optional[FaceEngine] = None
_shared_broll_engine: Optional[BrollEngine] = None
_ref_check_cache: dict[str, dict[str, Any]] = {}
_video_info_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}  # path -> (mtime_ns, size, info)
_video_cache_lock = threading.Lock()
_thumb_semaphore = threading.Semaphore(3)


class JobState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.job_id = 0
        self.project_folder = ""
        self.running = False
        self.stage = "idle"
        self.message = "Ready"
        self.percent = 0.0
        self.video_index = 0
        self.total_videos = 0
        self.video_name = ""
        self.scene_index = 0
        self.total_scenes = 0
        self.clips_extracted = 0
        self.queued_video_ids: list[str] = []
        self.initial_video_ids: list[str] = []
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.logs: deque[dict[str, Any]] = deque(maxlen=150)
        self.cancel_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            elapsed = 0.0
            if self.started_at:
                end_t = self.finished_at if (not self.running and self.finished_at) else time.time()
                elapsed = round(max(0.0, end_t - self.started_at), 1)
            return {
                "job_id": self.job_id,
                "project_folder": self.project_folder,
                "running": self.running,
                "stage": self.stage,
                "message": self.message,
                "percent": self.percent,
                "video_index": self.video_index,
                "total_videos": self.total_videos,
                "video_name": self.video_name,
                "scene_index": self.scene_index,
                "total_scenes": self.total_scenes,
                "clips_extracted": self.clips_extracted,
                "queued_video_ids": list(self.queued_video_ids),
                "initial_video_ids": list(self.initial_video_ids),
                "error": self.error,
                "elapsed_sec": elapsed,
                "logs": list(self.logs),
            }

    def add_log(self, level: str, text: str) -> None:
        with self.lock:
            self.logs.append({"ts": time.strftime("%H:%M:%S"), "level": level, "text": text})


job = JobState()


class ProjectQueueState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.stop_requested = False
        self.current_task_id: Optional[str] = None
        self.current_project_folder = ""
        self.current_stage = "idle"
        self.worker_thread: Optional[threading.Thread] = None
        self.items: list[dict[str, Any]] = []
        self.logs: deque[dict[str, Any]] = deque(maxlen=100)


project_queue = ProjectQueueState()


def _lifestyle_pipeline_is_busy() -> bool:
    with project_queue.lock:
        queue_busy = project_queue.running
    return queue_busy or bool(job.snapshot().get("running"))


app.state.lifestyle_pipeline_is_busy = _lifestyle_pipeline_is_busy
_PROJECT_QUEUE_PATH = DEFAULT_CONFIG_PATH.parent / "project_queue.json"


def _save_project_queue_locked() -> None:
    payload = {
        "items": project_queue.items,
        "logs": list(project_queue.logs),
    }
    tmp_path = _PROJECT_QUEUE_PATH.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(_PROJECT_QUEUE_PATH)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _load_project_queue() -> None:
    if not _PROJECT_QUEUE_PATH.is_file():
        return
    try:
        payload = json.loads(_PROJECT_QUEUE_PATH.read_text(encoding="utf-8"))
        items = payload.get("items", []) if isinstance(payload, dict) else []
        project_queue.items = [item for item in items if isinstance(item, dict)]
        for item in project_queue.items:
            if item.get("status") in {"cutting", "alignment"}:
                item["status"] = "pending"
                item["message"] = "Kataclip AI restarted before this project finished; ready to resume."
        logs = payload.get("logs", []) if isinstance(payload, dict) else []
        project_queue.logs.extend(item for item in logs if isinstance(item, dict))
        with project_queue.lock:
            _save_project_queue_locked()
    except Exception:
        project_queue.items = []
        project_queue.logs.clear()


def _queue_log(level: str, message: str) -> None:
    with project_queue.lock:
        project_queue.logs.append({"ts": time.strftime("%H:%M:%S"), "level": level, "text": message})
        _save_project_queue_locked()


_load_project_queue()


def _get_engine(cfg: ExtractionConfig) -> FaceEngine:
    global _shared_engine
    with _engine_lock:
        if _shared_engine is None or _shared_engine.model_name != cfg.face_model:
            _shared_engine = FaceEngine(model_name=cfg.face_model, det_size=cfg.det_size)
        return _shared_engine


def _get_broll_engine(cfg: ExtractionConfig) -> BrollEngine:
    global _shared_broll_engine
    with _engine_lock:
        if (
            _shared_broll_engine is None
            or _shared_broll_engine.model_name != cfg.broll_model
            or _shared_broll_engine.pretrained != cfg.broll_pretrained
        ):
            _shared_broll_engine = BrollEngine(
                model_name=cfg.broll_model, pretrained=cfg.broll_pretrained
            )
        return _shared_broll_engine


def _find_clip_file(cfg: ExtractionConfig, safe_filename: str) -> Optional[Path]:
    """Locate a clip by filename across solo_clips/ and broll_clips/*/."""
    solo_candidate = cfg.output_path / safe_filename
    if solo_candidate.exists():
        return solo_candidate
    if cfg.broll_output_path.exists():
        for match in cfg.broll_output_path.rglob(safe_filename):
            if match.is_file():
                return match
    return None


def _safe_filename(name: str) -> str:
    base = Path(name).name
    if not base or base in {".", ".."} or "/" in base or "\\" in base:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return base


class OpenFolderRequest(BaseModel):
    folder: str  # "project" | "raw_videos" | "reference_faces" | "solo_clips" | "broll_clips"


class SelectProjectRequest(BaseModel):
    folder: str


class QueueAddProjectRequest(BaseModel):
    folder: str


class QueueRemoveProjectRequest(BaseModel):
    task_id: str


class LinkVideosRequest(BaseModel):
    paths: list[str]


class StartJobRequest(BaseModel):
    config: Optional[dict[str, Any]] = None


class CurateClipsRequest(BaseModel):
    category: Optional[str] = None
    max_clips_per_setup: Optional[int] = None
    max_clips_per_source: Optional[int] = None
    setup_similarity_threshold: Optional[float] = None
    remove_still_images: Optional[bool] = None


class BlurSubtitlesBatchRequest(BaseModel):
    category: Optional[str] = None


class ClipBlurRequest(BaseModel):
    target: str  # "logos" | "subtitles"
    action: str  # "blur" | "unblur"
    filenames: Optional[list[str]] = None
    category: Optional[str] = None


class SaveScriptRequest(BaseModel):
    script_text: str


class SelectVoiceoverRequest(BaseModel):
    filename: str


class ArrangeTimelineRequest(BaseModel):
    script_text: Optional[str] = None
    target_long_split_sec: Optional[float] = None
    cooldown_sec: Optional[float] = None
    use_clip_matching: bool = True
    auto_cta_sfx: bool = True
    whisper_model: str = "base"


class SwapBeatClipRequest(BaseModel):
    index: int
    clip_filename: str


class DeleteBeatRequest(BaseModel):
    index: int


class SaveTimelineRequest(BaseModel):
    video_tracks: list[dict[str, Any]]
    audio_tracks: list[dict[str, Any]]
    script_text: Optional[str] = None


class SwapTimelineBeatsRequest(BaseModel):
    first_index: int
    second_index: int


def _pick_videos_dialog(initial_dir: str = "") -> list[str]:
    """Open a native OS multi-file video picker in the foreground (zero copy)."""
    script = (
        "import json, sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); r.update(); "
        "r.lift(); r.focus_force(); "
        "files = filedialog.askopenfilenames("
        "parent=r, "
        "title='Import Videos (Link Only — No Copying)', "
        "initialdir=(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None), "
        "filetypes=[('Video Files', '*.mp4 *.mov *.mkv *.webm *.avi *.m4v'), ('All Files', '*.*')]); "
        "r.destroy(); print(json.dumps(list(files)))"
    )
    res = subprocess.run(
        [sys.executable, "-c", script, initial_dir],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "Could not open file picker")
    out = res.stdout.strip()
    return json.loads(out) if out else []


def _pick_folder_dialog(initial_dir: str = "") -> Optional[str]:
    """Open a native OS folder selection dialog in the foreground."""
    script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); r.update(); "
        "r.lift(); r.focus_force(); "
        "p = filedialog.askdirectory("
        "parent=r, "
        "title='Select Person / Project Video Folder', "
        "initialdir=(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else None)); "
        "r.destroy(); print(p or '')"
    )
    res = subprocess.run(
        [sys.executable, "-c", script, initial_dir],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "Could not open folder picker")
    chosen = res.stdout.strip()
    return chosen or None


def _apply_project_folder(folder: str) -> dict[str, Any]:
    with project_queue.lock:
        if project_queue.running:
            raise HTTPException(status_code=409, detail="Cannot switch the active folder while the project queue is running.")
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Cannot switch project folders while an extraction job is running.",
            )

    cfg = ExtractionConfig.load()
    cleaned = folder.strip()
    if cleaned:
        target = cfg.resolve_path(cleaned)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Folder not found: {target}")
        if not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Path is not a folder: {target}")
        cfg.set_project_folder(str(target))
    else:
        cfg.project_folder = ""

    cfg.selected_videos = []
    ensure_project_folders(cfg)
    cfg.save()
    return {
        "project_folder": str(cfg.input_path),
        "project_name": cfg.input_path.name,
        "recent_folders": cfg.recent_folders,
        "paths": {
            "project": str(cfg.input_path),
            "raw_videos": str(cfg.input_path),
            "reference_faces": str(cfg.reference_path),
            "solo_clips": str(cfg.output_path),
            "broll_clips": str(cfg.broll_output_path),
        },
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Open the launcher first so current and queued projects are visible on startup."""
    html_path = STATIC_DIR / "queue.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Project launcher UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/favicon.svg")
def favicon() -> FileResponse:
    logo_path = STATIC_DIR / "director-mark.svg"
    if not logo_path.is_file():
        raise HTTPException(status_code=404, detail="Kataclip AI logo not found")
    return FileResponse(logo_path, media_type="image/svg+xml")


@app.get("/favicon.ico")
def favicon_ico() -> FileResponse:
    icon_path = STATIC_DIR / "favicon.ico"
    if not icon_path.is_file():
        raise HTTPException(status_code=404, detail="Kataclip AI browser icon not found")
    return FileResponse(icon_path, media_type="image/vnd.microsoft.icon")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page() -> HTMLResponse:
    html_path = STATIC_DIR / "queue.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Kataclip AI dashboard UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/documentary", response_class=HTMLResponse)
@app.get("/documentary/dashboard", response_class=HTMLResponse)
def documentary_dashboard_page() -> HTMLResponse:
    html_path = STATIC_DIR / "documentary.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Documentary dashboard not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/workstation", response_class=HTMLResponse)
def workstation_page() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Kataclip AI workstation UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/editor", response_class=HTMLResponse)
def editor_page() -> HTMLResponse:
    html_path = STATIC_DIR / "editor.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Kataclip AI Editor UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/queue", response_class=HTMLResponse)
def project_queue_page() -> HTMLResponse:
    html_path = STATIC_DIR / "queue.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Project queue UI not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)

    raw_count = len(list_project_videos(cfg))
    ref_count = sum(
        1 for p in cfg.reference_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    clip_count = sum(
        1 for p in cfg.output_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    broll_count = sum(
        1
        for p in cfg.broll_output_path.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    return {
        "ffmpeg_available": _find_binary("ffmpeg") is not None,
        "ffprobe_available": _find_binary("ffprobe") is not None,
        "model_loaded": _shared_engine is not None and _shared_engine.is_loaded,
        "broll_model_loaded": _shared_broll_engine is not None and _shared_broll_engine.is_loaded,
        "project_folder": str(cfg.input_path),
        "project_name": cfg.input_path.name,
        "using_project_subfolders": cfg.active_project_path is not None,
        "recent_folders": cfg.recent_folders,
        "paths": {
            "project": str(cfg.input_path),
            "raw_videos": str(cfg.input_path),
            "reference_faces": str(cfg.reference_path),
            "solo_clips": str(cfg.output_path),
            "broll_clips": str(cfg.broll_output_path),
        },
        "counts": {
            "raw_videos": raw_count,
            "reference_faces": ref_count,
            "solo_clips": clip_count,
            "broll_clips": broll_count,
        },
        "job": job.snapshot(),
    }


@app.post("/api/project/browse")
def browse_project_folder() -> dict[str, Any]:
    with project_queue.lock:
        if project_queue.running:
            raise HTTPException(status_code=409, detail="Cannot switch the active folder while the project queue is running.")
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Cannot switch project folders while an extraction job is running.",
            )
    cfg = ExtractionConfig.load()
    initial = str(cfg.input_path) if cfg.input_path.exists() else ""
    try:
        chosen = _pick_folder_dialog(initial)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Folder dialog error: {exc}") from exc

    if not chosen:
        return {"cancelled": True}

    result = _apply_project_folder(chosen)
    result["cancelled"] = False
    return result


@app.post("/api/project/select")
def select_project_folder(req: SelectProjectRequest) -> dict[str, Any]:
    return _apply_project_folder(req.folder)


@app.get("/api/broll/presets")
def get_broll_presets() -> dict[str, Any]:
    return {
        "presets": [
            {"key": p.key, "label": p.label, "prompts": list(p.prompts)}
            for p in BROLL_PRESETS.values()
        ]
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return ExtractionConfig.load().to_dict()


@app.post("/api/config")
def update_config(payload: dict[str, Any]) -> dict[str, Any]:
    with project_queue.lock:
        if project_queue.running:
            raise HTTPException(status_code=409, detail="Project settings are locked while the project queue is running.")
    current = ExtractionConfig.load().to_dict()
    current.update(payload)
    cfg = ExtractionConfig.from_dict(current)
    ensure_project_folders(cfg)
    cfg.save()
    return cfg.to_dict()


# --- Reference Photos ---


@app.get("/api/references")
def list_references() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    items = []
    for p in sorted(cfg.reference_path.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            cache_key = str(p.resolve())
            cached = _ref_check_cache.get(cache_key)
            items.append(
                {
                    "filename": p.name,
                    "size_kb": round(p.stat().st_size / 1024, 1),
                    "url": f"/api/references/file/{p.name}",
                    "checked": cached is not None,
                    "has_face": cached["has_face"] if cached else None,
                    "face_count": cached["face_count"] if cached else None,
                    "error": cached["error"] if cached else "",
                }
            )
    return {"items": items}


@app.post("/api/references/upload")
async def upload_references(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    saved = []
    for uf in files:
        fname = _safe_filename(uf.filename or "photo.jpg")
        if Path(fname).suffix.lower() not in IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image type: {fname}. Use JPG, PNG, or WEBP.",
            )
        dest = cfg.reference_path / fname
        with dest.open("wb") as out:
            while chunk := await uf.read(1024 * 1024):
                out.write(chunk)
        _ref_check_cache.pop(str(dest.resolve()), None)
        saved.append(fname)
    return {"saved": saved}


@app.post("/api/references/check")
def check_references() -> dict[str, Any]:
    """Verify every photo in reference_faces/ has a detectable face."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    return _verify_project_reference_faces(cfg)


def _verify_project_reference_faces(cfg: ExtractionConfig) -> dict[str, Any]:
    ensure_project_folders(cfg)
    paths = [p for p in sorted(cfg.reference_path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not paths:
        return {
            "results": [],
            "verified": not cfg.extract_solo,
            "skipped": not cfg.extract_solo,
            "message": "No reference images found. Add and verify a face photo before solo extraction." if cfg.extract_solo else "Face verification is not required while solo extraction is off.",
        }
    engine = _get_engine(cfg)
    engine.load_model()
    results = []
    for path in paths:
        result = engine.inspect_single_reference(path).to_dict()
        _ref_check_cache[str(path.resolve())] = result
        results.append(result)
    invalid = [result["filename"] for result in results if not result.get("has_face")]
    return {
        "results": results,
        "verified": not invalid,
        "skipped": False,
        "message": "All reference images contain a detectable face." if not invalid else f"No clear face detected in: {', '.join(invalid)}",
    }


@app.post("/api/queue/verify-faces")
def verify_queue_project_faces(req: QueueAddProjectRequest) -> dict[str, Any]:
    info = _inspect_queue_project(req.folder)
    cfg = ExtractionConfig.load()
    project_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    project_cfg.set_project_folder(info["folder"])
    result = _verify_project_reference_faces(project_cfg)
    with project_queue.lock:
        for item in project_queue.items:
            if str(item.get("folder", "")).lower() != info["folder"].lower():
                continue
            item.update(
                video_count=info["video_count"],
                reference_count=info["reference_count"],
                script_count=info["script_count"],
                voiceover_count=info["voiceover_count"],
                faces_verified=bool(result.get("verified")),
                updated_at=time.time(),
            )
            if result.get("verified") and item.get("verification_failed"):
                item.update(status="pending", progress_percent=0, message="Reference faces verified; ready to cut.", verification_failed=False)
        _save_project_queue_locked()
    return {"project": info["name"], **result}


@app.get("/api/references/file/{filename}")
def get_reference_file(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = cfg.reference_path / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="Reference image not found")
    return FileResponse(target)


@app.delete("/api/references/{filename}")
def delete_reference(filename: str) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = cfg.reference_path / safe
    _ref_check_cache.pop(str(target.resolve()), None)
    if target.exists():
        target.unlink()
    return {"deleted": safe}


# --- Raw Videos ---


def _meta_cache_path(cfg: ExtractionConfig) -> Path:
    meta_dir = cfg.output_path / ".director"
    meta_dir.mkdir(parents=True, exist_ok=True)
    return meta_dir / "video_meta_cache.json"


def _load_disk_meta_cache(cfg: ExtractionConfig) -> None:
    path = _meta_cache_path(cfg)
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            with _video_cache_lock:
                for k, v in raw.items():
                    if k not in _video_info_cache and isinstance(v, dict) and "info" in v:
                        _video_info_cache[k] = (
                            int(v.get("mtime_ns", 0)),
                            int(v.get("size", 0)),
                            v["info"],
                        )
    except Exception:
        pass


def _save_disk_meta_cache(cfg: ExtractionConfig, keys: list[str]) -> None:
    path = _meta_cache_path(cfg)
    payload: dict[str, Any] = {}
    with _video_cache_lock:
        for k in keys:
            entry = _video_info_cache.get(k)
            if entry:
                payload[k] = {"mtime_ns": entry[0], "size": entry[1], "info": entry[2]}
    try:
        path.write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def _probe_single_video(p: Path) -> tuple[str, int, int, dict[str, Any]]:
    cache_key = str(p.resolve())
    st = p.stat()
    try:
        info_dict = probe_video(p).to_dict()
    except Exception:
        info_dict = {
            "path": str(p),
            "filename": p.name,
            "duration": 0.0,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "size_bytes": st.st_size,
            "size_mb": round(st.st_size / (1024 * 1024), 2),
            "codec": "",
        }
    return cache_key, st.st_mtime_ns, st.st_size, info_dict


@app.get("/api/videos")
def list_videos(refresh: bool = Query(default=False)) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    _load_disk_meta_cache(cfg)
    project_videos = list_project_videos(cfg)

    # Only probe videos that are genuinely new or changed on disk (mtime_ns or size changed)
    to_probe: list[Path] = []
    stats_by_path: dict[str, tuple[int, int, float]] = {}
    for p, _ in project_videos:
        cache_key = str(p.resolve())
        st = p.stat()
        stats_by_path[cache_key] = (st.st_mtime_ns, st.st_size, st.st_mtime)
        with _video_cache_lock:
            cached = _video_info_cache.get(cache_key)
        if not cached or cached[0] != st.st_mtime_ns or cached[1] != st.st_size:
            to_probe.append(p)

    if to_probe:
        workers = min(6, len(to_probe))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for cache_key, mtime_ns, size_b, info_dict in pool.map(_probe_single_video, to_probe):
                with _video_cache_lock:
                    _video_info_cache[cache_key] = (mtime_ns, size_b, info_dict)
        _save_disk_meta_cache(cfg, list(stats_by_path.keys()))

    items = []
    for p, source_kind in project_videos:
        cache_key = str(p.resolve())
        _, _, mtime = stats_by_path[cache_key]
        with _video_cache_lock:
            info_dict = _video_info_cache[cache_key][2]
        vid = video_id_for_path(p)
        item = dict(info_dict)
        item["video_id"] = vid
        item["source_kind"] = source_kind
        item["parent_folder"] = p.parent.name
        item["preview_url"] = f"/api/videos/preview/{vid}"
        item["thumb_url"] = f"/api/videos/thumb/{vid}?v={int(mtime)}"
        items.append(item)
    return {"items": items, "folder": str(cfg.input_path)}


@app.post("/api/videos/import-dialog")
def import_videos_dialog() -> dict[str, Any]:
    """Pick 1 or more videos anywhere on disk and link them without copying."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    initial = str(cfg.input_path) if cfg.input_path.exists() else ""
    try:
        paths = _pick_videos_dialog(initial)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File dialog error: {exc}") from exc
    if not paths:
        return {"cancelled": True, "linked": []}
    added = add_linked_videos(cfg, paths)
    return {"cancelled": False, "linked": [str(p) for p in added]}


@app.post("/api/videos/link")
def link_videos(req: LinkVideosRequest) -> dict[str, Any]:
    """Link existing video paths on disk into the active project (zero copy)."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    added = add_linked_videos(cfg, req.paths)
    return {"linked": [str(p) for p in added]}


@app.get("/api/videos/thumb/{id_or_name}")
def get_video_thumb(id_or_name: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    target = resolve_project_video(cfg, id_or_name)
    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    stat = target.stat()
    key = hashlib.sha1(f"{target.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")).hexdigest()[:16]
    thumb_path = cfg.output_path / ".director" / "source_thumbs" / f"{key}.jpg"
    if not thumb_path.exists():
        with _thumb_semaphore:
            if not thumb_path.exists():
                ok = generate_thumbnail(target, 1.5, thumb_path, width=320)
                if not ok:
                    ok = generate_thumbnail(target, 0.1, thumb_path, width=320)
                if not ok:
                    raise HTTPException(status_code=404, detail="Could not create thumbnail")
    return FileResponse(thumb_path, media_type="image/jpeg")


@app.get("/api/videos/preview/{id_or_name}")
def preview_video(id_or_name: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    target = resolve_project_video(cfg, id_or_name)
    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(target)


@app.post("/api/videos/upload")
async def upload_videos(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    saved = []
    for uf in files:
        fname = _safe_filename(uf.filename or "video.mp4")
        if Path(fname).suffix.lower() not in VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video type: {fname}. Use MP4, MOV, MKV, or WEBM.",
            )
        dest = cfg.input_path / fname
        with dest.open("wb") as out:
            while chunk := await uf.read(4 * 1024 * 1024):
                out.write(chunk)
        _video_info_cache.pop(str(dest.resolve()), None)
        saved.append(fname)
    return {"saved": saved}


@app.delete("/api/videos/{id_or_name}")
def delete_video(id_or_name: str) -> dict[str, Any]:
    """Remove video from Project Media without deleting the original file from disk (Filmora-style)."""
    cfg = ExtractionConfig.load()
    target = resolve_project_video(cfg, id_or_name)
    if target is None:
        return {"removed": id_or_name}
    _video_info_cache.pop(str(target.resolve()), None)
    remove_video_from_project(cfg, target)
    return {"removed": target.name, "kept_on_disk": True}


# --- Extraction Job ---


@app.post("/api/jobs/start")
def start_job(req: Optional[StartJobRequest] = None) -> dict[str, Any]:
    with project_queue.lock:
        queue_worker_call = project_queue.running and threading.current_thread() is project_queue.worker_thread
        if project_queue.running and not queue_worker_call:
            raise HTTPException(status_code=409, detail="The project queue is running.")
    if documentary_is_running():
        raise HTTPException(status_code=409, detail="Documentary Mode is processing. Start Lifestyle cutting after the Documentary queue finishes.")
    with job.lock:
        if job.running:
            raise HTTPException(status_code=409, detail="An extraction job is already running.")

    base_cfg = ExtractionConfig.load().to_dict()
    if req and req.config:
        base_cfg.update(req.config)
    cfg = ExtractionConfig.from_dict(base_cfg)
    ensure_project_folders(cfg)
    if cfg.extract_solo and not queue_worker_call:
        verification = _verify_project_reference_faces(cfg)
        if not verification.get("verified"):
            raise HTTPException(status_code=400, detail=verification.get("message", "Verify reference faces before cutting."))
    cfg.save()

    with job.lock:
        job.job_id += 1
        job.project_folder = str(cfg.input_path)
        job.running = True
        job.stage = "starting"
        job.message = f"Initializing extraction in {cfg.input_path.name}..."
        job.percent = 0.0
        job.video_index = 0
        job.total_videos = 0
        job.video_name = ""
        job.scene_index = 0
        job.total_scenes = 0
        job.clips_extracted = 0
        job.queued_video_ids = []
        job.initial_video_ids = [
            video_id_for_path(path) for path, _kind in list_project_videos(cfg)
        ]
        job.error = None
        job.started_at = time.time()
        job.finished_at = None
        job.logs.clear()
        job.cancel_event.clear()

    def _on_progress(ev: ProgressEvent) -> None:
        with job.lock:
            job.stage = ev.stage
            job.message = ev.message
            job.percent = ev.percent
            job.video_index = ev.video_index
            job.total_videos = ev.total_videos
            job.video_name = ev.video_name
            job.scene_index = ev.scene_index
            job.total_scenes = ev.total_scenes
            job.clips_extracted = ev.clips_extracted
            if ev.stage in {"loading_model", "loading_references", "detecting_scenes", "queueing", "cutting", "curating", "done", "cancelled"}:
                level = "success" if ev.stage in {"cutting", "curating", "done"} else "info"
                job.logs.append({"ts": time.strftime("%H:%M:%S"), "level": level, "text": ev.message})

    def _worker() -> None:
        extractor: Optional[SoloExtractor] = None
        try:
            engine = _get_engine(cfg)
            broll_engine = _get_broll_engine(cfg)
            extractor = SoloExtractor(
                cfg,
                engine=engine,
                broll_engine=broll_engine,
                progress_cb=_on_progress,
                cancel_event=job.cancel_event,
            )
            extractor.run()
        except Exception as exc:
            with job.lock:
                job.stage = "error"
                job.error = str(exc)
                job.message = f"Error: {exc}"
                job.logs.append({"ts": time.strftime("%H:%M:%S"), "level": "error", "text": str(exc)})
        finally:
            with job.lock:
                if extractor is not None:
                    job.queued_video_ids = list(extractor.queued_video_ids)
                job.running = False
                job.finished_at = time.time()

    t = threading.Thread(target=_worker, daemon=True)
    job.thread = t
    t.start()
    return {"started": True, "job": job.snapshot()}


@app.post("/api/jobs/cancel")
def cancel_job() -> dict[str, Any]:
    job.cancel_event.set()
    job.add_log("warn", "Cancellation requested — stopping after current frame...")
    return {"cancelling": True}


@app.get("/api/jobs/status")
def job_status() -> dict[str, Any]:
    return job.snapshot()


# --- Extracted Clips ---


@app.get("/api/clips")
def list_clips() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    known = {item["filename"] for item in manifest}

    # Include any pre-existing clips in solo_clips/
    for p in sorted(cfg.output_path.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.name not in known:
            manifest.append(
                {
                    "clip_id": p.stem,
                    "filename": p.name,
                    "thumbnail": "",
                    "source_video": "unknown",
                    "start_sec": 0.0,
                    "end_sec": 0.0,
                    "duration_sec": 0.0,
                    "avg_similarity": 0.0,
                    "avg_face_pct": 0.0,
                    "avg_sharpness": 0.0,
                    "quality_score": 0.0,
                    "created_at": "",
                    "category": "solo",
                    "category_label": "Solo Person",
                    "output_root": "solo",
                    "relative_path": p.name,
                }
            )

    # Include any pre-existing clips in broll_clips/<topic>/
    for p in sorted(cfg.broll_output_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.name not in known:
            rel = p.relative_to(cfg.broll_output_path).as_posix()
            topic_key = p.parent.name if p.parent != cfg.broll_output_path else "broll"
            label = BROLL_PRESETS[topic_key].label if topic_key in BROLL_PRESETS else topic_key.replace("_", " ").title()
            manifest.append(
                {
                    "clip_id": p.stem,
                    "filename": p.name,
                    "thumbnail": "",
                    "source_video": "unknown",
                    "start_sec": 0.0,
                    "end_sec": 0.0,
                    "duration_sec": 0.0,
                    "avg_similarity": 0.0,
                    "avg_face_pct": 0.0,
                    "avg_sharpness": 0.0,
                    "quality_score": 0.0,
                    "created_at": "",
                    "category": topic_key,
                    "category_label": label,
                    "output_root": "broll",
                    "relative_path": rel,
                }
            )

    manifest_sorted = list(reversed(manifest))
    originals_dir = cfg.output_path / ".director" / "originals"
    for item in manifest_sorted:
        fpath = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
        ver = int(fpath.stat().st_mtime_ns // 1_000_000) if fpath.exists() else 0
        item["video_url"] = f"/api/clips/video/{item['filename']}?v={ver}"
        thumb = item.get("thumbnail", "")
        thumb_path = cfg.output_path / ".director" / "thumbs" / thumb if thumb else None
        if thumb_path and thumb_path.exists():
            tver = int(thumb_path.stat().st_mtime_ns // 1_000_000)
            item["thumb_url"] = f"/api/clips/thumb/{thumb}?v={tver}"
        else:
            item["thumb_url"] = ""
        can_restore = (originals_dir / item["filename"]).exists()
        item["can_restore"] = can_restore
        item["logo_blurred"] = bool(item.get("logo_blurred", False))
        item["subtitle_blurred"] = bool(item.get("subtitle_blurred", False))
    return {"items": manifest_sorted}


@app.post("/api/clips/classify")
def classify_project_clips() -> dict[str, Any]:
    """AI-group the active project's clips without moving, renaming, or deleting files."""
    if _lifestyle_pipeline_is_busy():
        raise HTTPException(
            status_code=409,
            detail="Wait for the current project to finish cutting before grouping its clips.",
        )
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    return label_project_clips(cfg, broll_engine=_get_broll_engine(cfg))


@app.get("/api/clips/video/{filename}")
def stream_clip(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = _find_clip_file(cfg, safe)
    if not target:
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(target, media_type="video/mp4")


@app.get("/api/clips/thumb/{filename}")
def get_clip_thumb(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = cfg.output_path / ".director" / "thumbs" / safe
    if not target.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(target, media_type="image/jpeg")


@app.delete("/api/clips/{filename}")
def delete_clip(filename: str) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = _find_clip_file(cfg, safe)
    if target and target.exists():
        target.unlink()

    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    backup_file = cfg.output_path / ".director" / "originals" / safe
    if backup_file.exists():
        backup_file.unlink(missing_ok=True)
    updated = []
    for item in manifest:
        if item.get("filename") == safe:
            thumb = item.get("thumbnail")
            if thumb:
                tp = cfg.output_path / ".director" / "thumbs" / thumb
                if tp.exists():
                    tp.unlink()
        else:
            updated.append(item)
    save_manifest(cfg.output_path, updated)
    return {"deleted": safe}


def _update_clip_thumb_and_manifest(
    cfg: ExtractionConfig,
    safe_filename: str,
    clip_path: Path,
    *,
    subtitle_blurred: Optional[bool] = None,
    logo_blurred: Optional[bool] = None,
) -> None:
    thumbs_dir = cfg.output_path / ".director" / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    dur = 0.0
    thumb_name = f"{clip_path.stem}.jpg"
    updated = False
    for item in manifest:
        if item.get("filename") == safe_filename:
            if subtitle_blurred is not None:
                item["subtitle_blurred"] = subtitle_blurred
            if logo_blurred is not None:
                item["logo_blurred"] = logo_blurred
            dur = float(item.get("duration_sec") or 0.0)
            if item.get("thumbnail"):
                thumb_name = str(item["thumbnail"])
            else:
                item["thumbnail"] = thumb_name
            updated = True
            break
    if dur <= 0.0:
        try:
            dur = probe_video(clip_path).duration
        except Exception:
            dur = 2.0
    generate_thumbnail(clip_path, max(0.2, dur * 0.5), thumbs_dir / thumb_name)
    if updated:
        save_manifest(cfg.output_path, manifest)


@app.post("/api/clips/{filename}/blur-subtitles")
def blur_single_clip_subtitles(filename: str) -> dict[str, Any]:
    """Manually run dynamic AI word-tracking subtitle blur on one extracted clip (with lossless backup)."""
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Wait for the running extraction job to finish before blurring subtitles.",
            )

    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    safe = _safe_filename(filename)
    clip_path = _find_clip_file(cfg, safe)
    if not clip_path or not clip_path.exists():
        raise HTTPException(status_code=404, detail="Clip not found")

    originals_dir = cfg.output_path / ".director" / "originals"
    result = blur_existing_clip_file(
        clip_path,
        originals_dir,
        crf=cfg.crf,
        preset=cfg.preset,
        quick_precheck=False,
    )
    if result["blurred"]:
        _update_clip_thumb_and_manifest(cfg, safe, clip_path, subtitle_blurred=True)
    return {"filename": safe, **result}


@app.post("/api/clips/{filename}/restore-original")
def restore_single_clip_original(filename: str) -> dict[str, Any]:
    """Undo subtitle blur on a clip by restoring its untouched original backup."""
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Wait for the running extraction job to finish before restoring a clip.",
            )

    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    safe = _safe_filename(filename)
    clip_path = _find_clip_file(cfg, safe)
    if not clip_path or not clip_path.exists():
        raise HTTPException(status_code=404, detail="Clip not found")

    originals_dir = cfg.output_path / ".director" / "originals"
    restored = restore_original_clip_file(clip_path, originals_dir)
    if not restored:
        raise HTTPException(status_code=404, detail="No original backup found for this clip")

    _update_clip_thumb_and_manifest(cfg, safe, clip_path, subtitle_blurred=False, logo_blurred=False)
    return {"filename": safe, "restored": True}


@app.post("/api/clips/blur")
def blur_or_unblur_clips(req: ClipBlurRequest) -> dict[str, Any]:
    """Manually blur or unblur Logos or Subtitles independently on marked clips or the active tab."""
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Wait for the running extraction job to finish before modifying clip blurs.",
            )

    target = req.target.strip().lower()
    action = req.action.strip().lower()
    if target not in {"logos", "subtitles"}:
        raise HTTPException(status_code=400, detail="target must be 'logos' or 'subtitles'")
    if action not in {"blur", "unblur"}:
        raise HTTPException(status_code=400, detail="action must be 'blur' or 'unblur'")

    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    manifest_by_name = {item.get("filename", ""): item for item in manifest}
    originals_dir = cfg.output_path / ".director" / "originals"

    # Build target list: explicit marked filenames OR all clips in active category/tab
    targets: list[tuple[str, Path]] = []
    if req.filenames:
        seen: set[str] = set()
        for raw_name in req.filenames:
            safe = _safe_filename(raw_name)
            if safe in seen:
                continue
            seen.add(safe)
            clip_path = _find_clip_file(cfg, safe)
            if clip_path and clip_path.exists():
                targets.append((safe, clip_path))
    else:
        cat = req.category
        if cat == "all":
            cat = None
        for item in manifest:
            if cat and (item.get("category") or "solo") != cat:
                continue
            fname = item.get("filename", "")
            if not fname:
                continue
            clip_path = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
            if clip_path.exists():
                targets.append((fname, clip_path))

    scanned = 0
    updated = 0
    skipped_clean = 0
    already_in_state = 0
    quick_precheck = len(targets) > 1

    for fname, clip_path in targets:
        scanned += 1
        item = manifest_by_name.get(fname, {})
        cur_logos = bool(item.get("logo_blurred", False))
        cur_subs = bool(item.get("subtitle_blurred", False))

        want_logos = (action == "blur") if target == "logos" else cur_logos
        want_subs = (action == "blur") if target == "subtitles" else cur_subs

        if want_logos == cur_logos and want_subs == cur_subs:
            already_in_state += 1
            continue

        res = apply_clip_blur_state(
            clip_path,
            originals_dir,
            want_logos=want_logos,
            want_subtitles=want_subs,
            crf=cfg.crf,
            preset=cfg.preset,
            quick_sub_precheck=quick_precheck,
        )
        new_logos = bool(res["logo_blurred"])
        new_subs = bool(res["subtitle_blurred"])

        if res["changed"] or new_logos != cur_logos or new_subs != cur_subs:
            updated += 1
            _update_clip_thumb_and_manifest(
                cfg,
                fname,
                clip_path,
                logo_blurred=new_logos,
                subtitle_blurred=new_subs,
            )
            if fname in manifest_by_name:
                manifest_by_name[fname]["logo_blurred"] = new_logos
                manifest_by_name[fname]["subtitle_blurred"] = new_subs
        else:
            skipped_clean += 1

    return {
        "target": target,
        "action": action,
        "scanned": scanned,
        "updated": updated,
        "skipped_clean": skipped_clean,
        "already_in_state": already_in_state,
    }


@app.post("/api/clips/blur-subtitles")
def blur_clips_batch(req: Optional[BlurSubtitlesBatchRequest] = None) -> dict[str, Any]:
    """Scan clips in the selected tab and dynamically blur ONLY those containing real subtitles (keeps backups)."""
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Wait for the running extraction job to finish before blurring subtitles.",
            )

    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    cat = req.category if req else None
    if cat == "all":
        cat = None

    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    originals_dir = cfg.output_path / ".director" / "originals"
    scanned = 0
    blurred = 0
    skipped_clean = 0
    already_blurred = 0

    for item in manifest:
        if cat and (item.get("category") or "solo") != cat:
            continue
        fname = item.get("filename", "")
        if not fname:
            continue
        clip_path = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
        if not clip_path.exists():
            continue
        scanned += 1
        if (originals_dir / fname).exists() or item.get("subtitle_blurred"):
            already_blurred += 1
            continue

        res = blur_existing_clip_file(
            clip_path,
            originals_dir,
            crf=cfg.crf,
            preset=cfg.preset,
            quick_precheck=True,
        )
        if res["blurred"]:
            blurred += 1
            _update_clip_thumb_and_manifest(cfg, fname, clip_path, subtitle_blurred=True)
        else:
            skipped_clean += 1

    return {
        "scanned": scanned,
        "blurred": blurred,
        "skipped_clean": skipped_clean,
        "already_blurred": already_blurred,
    }


@app.post("/api/clips/curate")
def curate_clips_endpoint(req: Optional[CurateClipsRequest] = None) -> dict[str, Any]:
    """Curate already-extracted clips: keep top-N highest quality per visual setup, remove repeats."""
    with job.lock:
        if job.running:
            raise HTTPException(
                status_code=409,
                detail="Wait for the running extraction job to finish before curating.",
            )

    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    cat = req.category if req else None
    if cat == "all":
        cat = None
    max_n = req.max_clips_per_setup if (req and req.max_clips_per_setup is not None) else cfg.max_clips_per_setup
    max_src = (
        req.max_clips_per_source
        if (req and req.max_clips_per_source is not None)
        else cfg.max_clips_per_source
    )
    sim_th = (
        req.setup_similarity_threshold
        if (req and req.setup_similarity_threshold is not None)
        else cfg.setup_similarity_threshold
    )
    remove_stills = (
        req.remove_still_images
        if (req and req.remove_still_images is not None)
        else cfg.skip_still_images
    )

    cfg.max_clips_per_setup = max(1, int(max_n))
    cfg.max_clips_per_source = max(0, int(max_src))
    cfg.setup_similarity_threshold = float(sim_th)
    cfg.save()

    engine = _get_broll_engine(cfg)
    result = curate_project_clips(
        cfg,
        broll_engine=engine,
        category=cat,
        max_per_setup=cfg.max_clips_per_setup,
        max_per_source=cfg.max_clips_per_source,
        setup_similarity=cfg.setup_similarity_threshold,
        remove_still_images=remove_stills,
    )
    return result.to_dict()


@app.post("/api/clips/clear")
def clear_clips(category: Optional[str] = None) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    removed = 0
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)

    if category:
        kept = []
        for item in manifest:
            if item.get("category") == category:
                fpath = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
                if fpath.exists():
                    fpath.unlink()
                    removed += 1
                thumb = item.get("thumbnail")
                if thumb:
                    tp = cfg.output_path / ".director" / "thumbs" / thumb
                    if tp.exists():
                        tp.unlink()
                orig = cfg.output_path / ".director" / "originals" / item.get("filename", "")
                if orig.exists():
                    orig.unlink(missing_ok=True)
            else:
                kept.append(item)
        save_manifest(cfg.output_path, kept)
        return {"removed": removed}

    for p in cfg.output_path.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            p.unlink()
            removed += 1
    for p in cfg.broll_output_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            p.unlink()
            removed += 1
    thumbs_dir = cfg.output_path / ".director" / "thumbs"
    if thumbs_dir.exists():
        shutil.rmtree(thumbs_dir, ignore_errors=True)
        thumbs_dir.mkdir(parents=True, exist_ok=True)
    originals_dir = cfg.output_path / ".director" / "originals"
    if originals_dir.exists():
        shutil.rmtree(originals_dir, ignore_errors=True)
    save_manifest(cfg.output_path, [])
    return {"removed": removed}


@app.post("/api/open-folder")
def open_folder(req: OpenFolderRequest) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    rough_cut_dir = cfg.input_path / "rough_cut_clips"
    if req.folder == "rough_cut_clips":
        rough_cut_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "project": cfg.input_path,
        "raw_videos": cfg.input_path,
        "reference_faces": cfg.reference_path,
        "scripts": cfg.input_path / "scripts",
        "voiceovers": cfg.input_path / "voiceovers",
        "solo_clips": cfg.output_path,
        "broll_clips": cfg.broll_output_path,
        "rough_cut_clips": rough_cut_dir,
    }
    target = mapping.get(req.folder)
    if not target:
        raise HTTPException(status_code=400, detail="Unknown folder key")

    if os.name == "nt":
        subprocess.Popen(["explorer", str(target)])
    return {"opened": str(target)}


# --- Linear Voiceover Editor (/editor) ---


def _voiceover_dir(cfg: ExtractionConfig) -> Path:
    d = cfg.output_path / ".director" / "voiceover"
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.get("/api/editor/voiceovers")
def list_editor_voiceovers() -> dict[str, Any]:
    """List reusable voiceover files available to the active project."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    active = str(proj.get("voiceover_filename") or "")
    items = []
    for p in sorted(_voiceover_dir(cfg).iterdir(), key=lambda item: item.name.lower()):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        try:
            duration = round(probe_audio_duration(p), 3)
        except Exception:
            duration = 0.0
        items.append({"filename": p.name, "duration": duration, "selected": p.name == active})
    return {"items": items, "selected": active}


def _editor_assets_dir(cfg: ExtractionConfig) -> Path:
    d = cfg.output_path / ".director" / "editor_assets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _list_editor_assets(cfg: ExtractionConfig) -> list[dict[str, Any]]:
    """List uploaded images & audio/SFX files available in the Editor Media Bin."""
    adir = _editor_assets_dir(cfg)
    classified_imgs, _ = classify_editor_image_assets(adir, cfg=cfg, broll_engine=None)
    img_tags = {im["filename"]: im for im in classified_imgs}
    assets: list[dict[str, Any]] = []
    for p in sorted(adir.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        ver = int(p.stat().st_mtime_ns // 1_000_000)
        if ext in IMAGE_EXTENSIONS:
            tag = img_tags.get(p.name, {})
            assets.append(
                {
                    "filename": p.name,
                    "name": p.stem,
                    "kind": "image",
                    "duration_sec": 4.0,
                    "url": f"/api/editor/assets/{p.name}?v={ver}",
                    "thumb_url": f"/api/editor/assets/{p.name}?v={ver}",
                    "detected_topic": tag.get("detected_topic", ""),
                    "detected_label": tag.get("detected_label", ""),
                }
            )
        elif ext in AUDIO_EXTENSIONS:
            dur = 0.0
            try:
                dur = round(probe_audio_duration(p), 3)
            except Exception:
                dur = 3.0
            assets.append(
                {
                    "filename": p.name,
                    "name": p.stem,
                    "kind": "audio",
                    "duration_sec": max(0.2, dur),
                    "url": f"/api/editor/assets/{p.name}?v={ver}",
                    "thumb_url": "",
                }
            )
    # Also include uploaded voiceover(s) in the Audio/SFX bin so user can drag multiple voiceovers onto tracks!
    vdir = _voiceover_dir(cfg)
    seen_audio = {a["filename"].lower() for a in assets if a["kind"] == "audio"}
    for p in sorted(vdir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        if p.name.lower() in seen_audio:
            continue
        ver = int(p.stat().st_mtime_ns // 1_000_000)
        dur = 0.0
        try:
            dur = round(probe_audio_duration(p), 3)
        except Exception:
            dur = 5.0
        assets.append(
            {
                "filename": p.name,
                "name": p.stem,
                "kind": "audio",
                "source": "voiceover",
                "duration_sec": max(0.2, dur),
                "url": f"/api/editor/voiceover/{p.name}?v={ver}",
                "thumb_url": "",
            }
        )
    return assets


def _items_to_v1_clips(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert flat beat items into multi-track V1 clip objects (preserving in/out trim offsets)."""
    out: list[dict[str, Any]] = []
    for idx, it in enumerate(items, start=1):
        st = float(it.get("start_sec") or 0.0)
        en = float(it.get("end_sec") or (st + float(it.get("duration_sec") or 3.0)))
        dur = max(0.1, round(en - st, 3))
        src_dur = float(it.get("clip_duration_sec") or dur)
        if "in_sec" in it and "out_sec" in it:
            in_s = float(it["in_sec"])
            out_s = float(it["out_sec"])
        elif src_dur >= dur:
            in_s = round(max(0.0, (src_dur - dur) * 0.25), 3)
            out_s = round(min(src_dur, in_s + dur), 3)
        else:
            in_s = 0.0
            out_s = round(src_dur, 3)

        c = dict(it)
        c["id"] = str(it.get("id") or f"v1_{idx}_{int(st * 1000)}")
        c["index"] = idx
        c["media_kind"] = str(it.get("media_kind") or "video")
        c["start_sec"] = round(st, 3)
        c["end_sec"] = round(en, 3)
        c["duration_sec"] = dur
        c["in_sec"] = in_s
        c["out_sec"] = out_s
        out.append(c)
    return out


def _ensure_multitrack_tracks(
    proj: dict[str, Any],
    vo_name: str,
    vo_url: str,
    vo_dur: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ensure project has multi-track `video_tracks` (V1, V2+) and `audio_tracks` (A1, A2+)."""
    v_tracks = proj.get("video_tracks")
    if not isinstance(v_tracks, list) or not v_tracks:
        v1_clips = _items_to_v1_clips(proj.get("items", []))
        v_tracks = [
            {"id": "V1", "name": "V1 · Main Video", "muted": False, "clips": v1_clips},
            {"id": "V2", "name": "V2 · Overlay / Images", "muted": False, "clips": []},
        ]
    else:
        if len(v_tracks) < 2:
            v_tracks = list(v_tracks) + [
                {"id": "V2", "name": "V2 · Overlay / Images", "muted": False, "clips": []}
            ]

    a_tracks = proj.get("audio_tracks")
    if not isinstance(a_tracks, list) or not a_tracks:
        a1_clips: list[dict[str, Any]] = []
        if vo_name and vo_url and vo_dur > 0:
            a1_clips.append(
                {
                    "id": f"vo_{vo_name}",
                    "filename": vo_name,
                    "name": Path(vo_name).stem,
                    "media_kind": "audio",
                    "source": "voiceover",
                    "url": vo_url,
                    "start_sec": 0.0,
                    "end_sec": round(vo_dur, 3),
                    "duration_sec": round(vo_dur, 3),
                    "src_duration_sec": round(vo_dur, 3),
                    "in_sec": 0.0,
                    "out_sec": round(vo_dur, 3),
                    "volume": 1.0,
                }
            )
        a_tracks = [
            {"id": "A1", "name": "A1 · Voiceover", "muted": False, "volume": 1.0, "clips": a1_clips},
            {"id": "A2", "name": "A2 · SFX / Audio", "muted": False, "volume": 1.0, "clips": []},
        ]
    else:
        if len(a_tracks) < 2:
            a_tracks = list(a_tracks) + [
                {"id": "A2", "name": "A2 · SFX / Audio", "muted": False, "volume": 1.0, "clips": []}
            ]
        # If A1 has no clips yet and a voiceover exists, place it automatically on A1!
        if vo_name and vo_url and vo_dur > 0 and not a_tracks[0].get("clips"):
            a_tracks[0]["clips"] = [
                {
                    "id": f"vo_{vo_name}",
                    "filename": vo_name,
                    "name": Path(vo_name).stem,
                    "media_kind": "audio",
                    "source": "voiceover",
                    "url": vo_url,
                    "start_sec": 0.0,
                    "end_sec": round(vo_dur, 3),
                    "duration_sec": round(vo_dur, 3),
                    "src_duration_sec": round(vo_dur, 3),
                    "in_sec": 0.0,
                    "out_sec": round(vo_dur, 3),
                    "volume": 1.0,
                }
            ]
    return v_tracks, a_tracks


def _load_or_transcribe_words(
    cfg: ExtractionConfig,
    audio_path: Path,
    whisper_model: str = "base",
) -> tuple[list[WordTimestamp], str, float]:
    """Transcribe voiceover audio with local faster-whisper and cache exact word timestamps on disk."""
    cache_path = cfg.output_path / ".director" / "voiceover_words.json"
    st = audio_path.stat()
    sig = f"{audio_path.name}:{st.st_size}:{st.st_mtime_ns}:{whisper_model}"

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == sig and isinstance(cached.get("words"), list):
                words = [
                    WordTimestamp(
                        word=str(w["word"]),
                        start=float(w["start"]),
                        end=float(w["end"]),
                        probability=float(w.get("probability", 1.0)),
                    )
                    for w in cached["words"]
                ]
                return words, str(cached.get("transcript", "")), float(cached.get("duration", 0.0))
        except Exception:
            pass

    words, transcript, dur = transcribe_voiceover_words(audio_path, model_size=whisper_model)
    try:
        cache_path.write_text(
            json.dumps(
                {
                    "signature": sig,
                    "duration": dur,
                    "transcript": transcript,
                    "words": [
                        {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                        for w in words
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass
    return words, transcript, dur


def _recheck_timeline_cooldowns(items: list[dict[str, Any]], cooldown_sec: float) -> None:
    """Recompute cooldown flags cleanly after manual clip swaps."""
    last_src: dict[str, float] = {}
    for item in items:
        src = str(item.get("source_video") or item.get("clip_filename") or "")
        st = float(item.get("start_sec") or 0.0)
        if src in last_src and (st - last_src[src]) < cooldown_sec:
            gap = int(round(st - last_src[src]))
            item["cooldown_ok"] = False
            item["cooldown_note"] = f"Same source reused after {gap}s (< {int(cooldown_sec)}s)"
        else:
            item["cooldown_ok"] = True
            item["cooldown_note"] = ""
        last_src[src] = st


@app.get("/api/editor/state")
def get_editor_state() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    clips = load_available_clips_for_arranger(cfg)
    # Already sorted by retention_score (best-looking + highest hook energy first for viewer retention!)
    clips_sorted = clips

    vo_name = str(proj.get("voiceover_filename") or "")
    vo_path = _voiceover_dir(cfg) / vo_name if vo_name else None
    vo_exists = bool(vo_path and vo_path.is_file())
    vo_url = (
        f"/api/editor/voiceover/{vo_name}?v={int(vo_path.stat().st_mtime_ns // 1_000_000)}"
        if vo_exists and vo_path
        else ""
    )

    preview_path = cfg.input_path / "rough_cut_clips" / "rough_cut_preview.mp4"
    preview_url = (
        f"/api/editor/preview?v={int(preview_path.stat().st_mtime_ns // 1_000_000)}"
        if preview_path.is_file()
        else ""
    )
    wfp_name = str(proj.get("wfp_filename") or "")
    wfp_path = (cfg.input_path / "rough_cut_clips" / wfp_name) if wfp_name else None
    wfp_exists = bool(wfp_path and wfp_path.is_file())
    vo_dur = float(proj.get("voiceover_duration") or 0.0) if vo_exists else 0.0
    v_tracks, a_tracks = _ensure_multitrack_tracks(proj, vo_name if vo_exists else "", vo_url, vo_dur)

    return {
        "project_folder": str(cfg.input_path),
        "project_name": cfg.input_path.name,
        "script_text": proj.get("script_text", ""),
        "voiceover_filename": vo_name if vo_exists else "",
        "voiceover_duration": vo_dur,
        "voiceover_url": vo_url,
        "target_long_split_sec": float(proj.get("target_long_split_sec") or 4.2),
        "cooldown_sec": float(proj.get("cooldown_sec") or 180.0),
        "items": proj.get("items", []),
        "video_tracks": v_tracks,
        "audio_tracks": a_tracks,
        "assets": _list_editor_assets(cfg),
        "preview_url": preview_url,
        "wfp_filename": wfp_name if wfp_exists else "",
        "wfp_path": str(wfp_path) if (wfp_exists and wfp_path) else "",
        "last_export_dir": proj.get("last_export_dir", ""),
        "clips": clips_sorted,
    }


@app.post("/api/editor/voiceover/upload")
async def upload_editor_voiceover(file: UploadFile = File(...)) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    fname = _safe_filename(file.filename or "voiceover.mp3")
    if Path(fname).suffix.lower() not in AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio type: {fname}. Use MP3, WAV, M4A, AAC, OGG, or FLAC.",
        )

    vdir = _voiceover_dir(cfg)
    dest = vdir / fname
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)

    try:
        dur = round(probe_audio_duration(dest), 3)
    except Exception:
        dur = 0.0

    return _activate_editor_voiceover(cfg, fname, dur)


def _activate_editor_voiceover(cfg: ExtractionConfig, fname: str, dur: float) -> dict[str, Any]:
    """Set an existing project voiceover as the primary A1 source."""
    proj = load_timeline_project(cfg)
    proj["voiceover_filename"] = fname
    proj["voiceover_duration"] = dur
    dest = _voiceover_dir(cfg) / fname
    ver = int(dest.stat().st_mtime_ns // 1_000_000)
    vo_url = f"/api/editor/voiceover/{fname}?v={ver}"
    # Sync primary voiceover onto Audio Track 1 (A1) so it immediately plays unmuted on timeline!
    v_tracks, a_tracks = _ensure_multitrack_tracks(proj, fname, vo_url, dur)
    a_tracks[0]["clips"] = [
        {
            "id": f"vo_{fname}_{ver}",
            "filename": fname,
            "name": Path(fname).stem,
            "media_kind": "audio",
            "source": "voiceover",
            "url": vo_url,
            "start_sec": 0.0,
            "end_sec": round(dur, 3),
            "duration_sec": round(dur, 3),
            "src_duration_sec": round(dur, 3),
            "in_sec": 0.0,
            "out_sec": round(dur, 3),
            "volume": 1.0,
        }
    ]
    proj["video_tracks"] = v_tracks
    proj["audio_tracks"] = a_tracks
    save_timeline_project(cfg, proj)
    return {
        "filename": fname,
        "duration": dur,
        "url": vo_url,
        "audio_tracks": a_tracks,
        "assets": _list_editor_assets(cfg),
    }


@app.post("/api/editor/voiceover/select")
def select_editor_voiceover(req: SelectVoiceoverRequest) -> dict[str, Any]:
    """Select a voiceover that was uploaded to this project's editor before."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    fname = _safe_filename(req.filename)
    if Path(fname).suffix.lower() not in AUDIO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported voiceover audio type")
    path = _voiceover_dir(cfg) / fname
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Voiceover not found in this project")
    try:
        duration = round(probe_audio_duration(path), 3)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read voiceover duration: {exc}") from exc
    return _activate_editor_voiceover(cfg, fname, duration)


@app.get("/api/project/sync-inputs")
def sync_project_inputs() -> dict[str, Any]:
    """Watch project folders for new videos, references, voiceovers, and scripts.

    This is intentionally a lightweight local scan. Voiceovers and scripts placed
    in the visible project folders are imported into the Editor when they are
    stable on disk; source videos and reference photos remain in place.
    """
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    signatures = proj.get("folder_input_signatures")
    if not isinstance(signatures, dict):
        signatures = {}
    changes: dict[str, Any] = {"videos": False, "references": False, "voiceover": False, "script": False}
    imported: dict[str, list[str]] = {"voiceovers": [], "scripts": []}
    errors: list[str] = []
    imported_script_text: Optional[str] = None
    imported_script_name = ""
    metadata_changed = False

    def _signature(path: Path) -> str:
        stat = path.stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"

    def _stable(path: Path) -> bool:
        # Avoid reading/copying a file while Explorer or another app is still writing it.
        return (time.time_ns() - path.stat().st_mtime_ns) > 1_500_000_000

    project_root = cfg.input_path
    project_videos = [path for path, _kind in list_project_videos(cfg)]
    video_ids = [video_id_for_path(path) for path in project_videos]
    stable_video_ids: list[str] = []
    for path in project_videos:
        try:
            if time.time_ns() - path.stat().st_mtime_ns > 1_500_000_000:
                stable_video_ids.append(video_id_for_path(path))
        except OSError:
            continue
    ref_paths = sorted(
        p for p in cfg.reference_path.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    reference_signature = ";".join(f"{p.name}:{_signature(p)}" for p in ref_paths)
    snapshot = proj.get("folder_input_snapshot")
    if not isinstance(snapshot, dict):
        snapshot = {}
    if snapshot.get("video_ids") != video_ids:
        changes["videos"] = True
    if snapshot.get("references") != reference_signature:
        changes["references"] = True
    proj["folder_input_snapshot"] = {"video_ids": video_ids, "references": reference_signature}

    script_candidates: dict[str, Path] = {}
    for folder in (project_root, project_root / "scripts"):
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in {".docx", ".txt", ".md"}:
                    script_candidates[str(path.resolve()).lower()] = path

    voiceover_candidates: dict[str, Path] = {}
    for folder in (project_root, project_root / "voiceovers"):
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                    voiceover_candidates[str(path.resolve()).lower()] = path

    for source in sorted(script_candidates.values(), key=lambda p: (p.stat().st_mtime_ns, p.name.lower())):
        key = str(source.resolve()).lower()
        try:
            signature = _signature(source)
            if signatures.get(key) == signature or not _stable(source):
                continue
            text = extract_script_text(source.read_bytes(), source.name)
            signatures[key] = signature
            metadata_changed = True
            if not text:
                continue
            imported_script_text = text
            imported_script_name = source.name
            imported["scripts"].append(source.name)
            changes["script"] = True
        except Exception as exc:
            errors.append(f"Script {source.name}: {exc}")

    for source in sorted(voiceover_candidates.values(), key=lambda p: (p.stat().st_mtime_ns, p.name.lower())):
        key = str(source.resolve()).lower()
        try:
            signature = _signature(source)
            if signatures.get(key) == signature or not _stable(source):
                continue
            dest_name = _safe_filename(source.name)
            dest = _voiceover_dir(cfg) / dest_name
            if dest.exists():
                dest_stat = dest.stat()
                source_stat = source.stat()
                same_copy = (
                    dest_stat.st_size == source_stat.st_size
                    and dest_stat.st_mtime_ns == source_stat.st_mtime_ns
                )
                if not same_copy:
                    suffix = hashlib.sha1(f"{key}|{signature}".encode("utf-8")).hexdigest()[:8]
                    dest = dest.with_name(f"{dest.stem}_{suffix}{dest.suffix}")
            if not dest.exists():
                shutil.copy2(source, dest)
            duration = round(probe_audio_duration(dest), 3)
            _activate_editor_voiceover(cfg, dest.name, duration)
            signatures[key] = signature
            metadata_changed = True
            imported["voiceovers"].append(source.name)
            changes["voiceover"] = True
        except Exception as exc:
            errors.append(f"Voiceover {source.name}: {exc}")

    proj = load_timeline_project(cfg) if changes["voiceover"] else proj
    if imported_script_text is not None:
        proj["script_text"] = imported_script_text
        proj["script_source_filename"] = imported_script_name
    proj["folder_input_signatures"] = signatures
    proj["folder_input_snapshot"] = {"video_ids": video_ids, "references": reference_signature}
    if metadata_changed or any(changes.values()):
        save_timeline_project(cfg, proj)

    voiceover_name = str(proj.get("voiceover_filename") or "")
    voiceover_path = _voiceover_dir(cfg) / voiceover_name if voiceover_name else None
    script_text = str(proj.get("script_text") or "")
    return {
        "changes": changes,
        "imported": imported,
        "errors": errors,
        "video_ids": video_ids,
        "stable_video_ids": stable_video_ids,
        "reference_signature": reference_signature,
        "project_folder": str(project_root),
        "voiceover_filename": voiceover_name if voiceover_path and voiceover_path.is_file() else "",
        "voiceover_duration": float(proj.get("voiceover_duration") or 0.0),
        "script_text": script_text,
        "ready_for_alignment": bool(voiceover_path and voiceover_path.is_file() and script_text.strip()),
    }


@app.post("/api/editor/assets/upload")
async def upload_editor_assets(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload images (.jpg/.png/.webp) or extra audio/SFX (.mp3/.wav/.m4a) for multi-track editing."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    adir = _editor_assets_dir(cfg)
    saved: list[str] = []
    for uf in files:
        fname = _safe_filename(uf.filename or "asset.bin")
        ext = Path(fname).suffix.lower()
        if ext not in IMAGE_EXTENSIONS and ext not in AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {fname}. Use images (.jpg, .png, .webp) or audio (.mp3, .wav, .m4a).",
            )
        dest = adir / fname
        with dest.open("wb") as out:
            while chunk := await uf.read(1024 * 1024):
                out.write(chunk)
        saved.append(fname)
    return {"saved": saved, "assets": _list_editor_assets(cfg)}


@app.get("/api/editor/assets/{filename}")
def stream_editor_asset(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = _editor_assets_dir(cfg) / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Editor asset not found")
    return FileResponse(target)


@app.delete("/api/editor/assets/{filename}")
def delete_editor_asset(filename: str) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = _editor_assets_dir(cfg) / safe
    if target.is_file():
        target.unlink()
    return {"deleted": safe, "assets": _list_editor_assets(cfg)}


@app.post("/api/editor/timeline/save")
def save_editor_multitrack_timeline(req: SaveTimelineRequest) -> dict[str, Any]:
    """Persist full multi-track timeline edits (drag/drop, split cuts, image overlays, SFX, extra rows)."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    v_tracks = req.video_tracks or []
    a_tracks = req.audio_tracks or []
    if v_tracks:
        v1 = sorted(v_tracks[0].get("clips", []), key=lambda c: float(c.get("start_sec") or 0.0))
        for idx, c in enumerate(v1, start=1):
            c["index"] = idx
        v_tracks[0]["clips"] = v1
        _recheck_timeline_cooldowns(v1, float(proj.get("cooldown_sec") or 180.0))
        proj["items"] = v1
    proj["video_tracks"] = v_tracks
    proj["audio_tracks"] = a_tracks
    if req.script_text is not None:
        proj["script_text"] = req.script_text
    save_timeline_project(cfg, proj)
    return {"saved": True, "video_tracks": v_tracks, "audio_tracks": a_tracks, "items": proj.get("items", [])}


@app.get("/api/editor/voiceover/{filename}")
def stream_editor_voiceover(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = _voiceover_dir(cfg) / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Voiceover file not found")
    return FileResponse(target)


@app.post("/api/editor/script/upload")
async def upload_editor_script(file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload a Word (.docx) or text (.txt/.md) script and extract clean punctuated text."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    fname = _safe_filename(file.filename or "script.txt")
    ext = Path(fname).suffix.lower()
    if ext not in {".docx", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Unsupported script format. Upload a Word (.docx) or .txt file.")

    raw = await file.read()
    try:
        text = extract_script_text(raw, fname)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read script file: {exc}") from exc

    proj = load_timeline_project(cfg)
    proj["script_text"] = text
    save_timeline_project(cfg, proj)
    return {
        "filename": fname,
        "script_text": text,
        "word_count": len(text.split()),
    }


@app.post("/api/editor/script/save")
def save_editor_script(req: SaveScriptRequest) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    proj["script_text"] = req.script_text
    save_timeline_project(cfg, proj)
    return {"saved": True, "word_count": len(req.script_text.split())}


@app.post("/api/editor/arrange")
def arrange_editor_timeline(req: ArrangeTimelineRequest) -> dict[str, Any]:
    """Align script punctuation to voiceover timestamps & build quality-first 3-min cooldown timeline."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)

    clips = load_available_clips_for_arranger(cfg)
    if not clips:
        raise HTTPException(
            status_code=400,
            detail="No extracted clips found in this project. Extract clips on the Clipper page first.",
        )

    script_text = (req.script_text if req.script_text is not None else proj.get("script_text", "")).strip()
    vo_name = str(proj.get("voiceover_filename") or "")
    vo_path = _voiceover_dir(cfg) / vo_name if vo_name else None
    has_audio = bool(vo_path and vo_path.is_file())

    if not has_audio and not script_text:
        raise HTTPException(
            status_code=400,
            detail="Upload your voiceover audio (and/or paste your script) before auto-arranging.",
        )

    words: list[WordTimestamp] = []
    total_dur = float(proj.get("voiceover_duration") or 0.0)
    if has_audio and vo_path:
        words, auto_transcript, probed_dur = _load_or_transcribe_words(
            cfg, vo_path, whisper_model=req.whisper_model
        )
        if probed_dur > 0:
            total_dur = probed_dur
        if not script_text and auto_transcript:
            script_text = auto_transcript
    else:
        # Script-only timing estimate (~2.5 spoken words/sec) so user can even preview beat pacing before audio!
        wc = max(1, len(script_text.split()))
        total_dur = round(wc / 2.5, 2)

    tokens = align_script_to_words(script_text, words, total_dur)
    saved_target_split = float(
        proj.get("target_long_split_sec")
        if proj.get("target_long_split_sec") is not None
        else 4.2
    )
    saved_cooldown = float(
        proj.get("cooldown_sec") if proj.get("cooldown_sec") is not None else 180.0
    )
    target_split = max(
        2.2,
        min(8.0, float(req.target_long_split_sec if req.target_long_split_sec is not None else saved_target_split)),
    )
    cooldown = max(
        0.0,
        min(600.0, float(req.cooldown_sec if req.cooldown_sec is not None else saved_cooldown)),
    )
    beats = build_reading_momentum_beats(
        tokens,
        total_dur,
        target_long_split_sec=target_split,
        min_beat_sec=2.0,
        max_beat_sec=max(target_split + 0.9, 4.8),
    )

    broll_eng = _get_broll_engine(cfg) if req.use_clip_matching else None
    timeline_items, v2_image_overlays = arrange_beats_multitrack(
        beats,
        clips,
        cfg,
        cooldown_sec=cooldown,
        broll_engine=broll_eng,
        assets_dir=_editor_assets_dir(cfg),
    )
    items_dicts = [it.to_dict() for it in timeline_items]

    proj["script_text"] = script_text
    proj["voiceover_duration"] = round(total_dur, 3)
    proj["target_long_split_sec"] = target_split
    proj["cooldown_sec"] = cooldown
    proj["items"] = items_dicts

    vo_url = (
        f"/api/editor/voiceover/{vo_name}?v={int(vo_path.stat().st_mtime_ns // 1_000_000)}"
        if has_audio and vo_path
        else ""
    )
    v_tracks, a_tracks = _ensure_multitrack_tracks(proj, vo_name if has_audio else "", vo_url, total_dur)
    v_tracks[0]["clips"] = _items_to_v1_clips(items_dicts)
    # Keep generated CTA effects as independent, editable clips on A2.
    a2 = a_tracks[1]
    prior_a2_clips = list(a2.get("clips") or [])
    a2_clips = [clip for clip in prior_a2_clips if clip.get("source") != "auto_sfx"]
    cta_events = find_cta_effect_events(words) if req.auto_cta_sfx and has_audio else []
    effect_assets = ensure_cta_effects(_editor_assets_dir(cfg)) if cta_events else {}
    cta_sfx_placed = 0
    for event in cta_events:
        kind = str(event["kind"])
        filename, label, source_duration = effect_assets[kind]
        asset_path = _editor_assets_dir(cfg) / filename
        if not asset_path.is_file():
            continue
        duration = min(source_duration, max(0.0, total_dur - float(event["start_sec"])))
        if duration < 0.04:
            continue
        start_sec = float(event["start_sec"])
        stat = asset_path.stat()
        media_url = f"/api/editor/assets/{filename}?v={int(stat.st_mtime_ns // 1_000_000)}"
        a2_clips.append(
            {
                "id": f"auto_sfx_{kind}_{int(start_sec * 1000)}",
                "filename": filename,
                "name": label,
                "media_kind": "audio",
                "source": "auto_sfx",
                "url": media_url,
                "start_sec": round(start_sec, 3),
                "end_sec": round(start_sec + duration, 3),
                "duration_sec": round(duration, 3),
                "src_duration_sec": round(source_duration, 3),
                "in_sec": 0.0,
                "out_sec": round(duration, 3),
                "volume": 0.45 if kind != "bell" else 0.38,
                "trigger_text": kind,
            }
        )
        cta_sfx_placed += 1
    a2["clips"] = sorted(a2_clips, key=lambda clip: float(clip.get("start_sec") or 0.0))
    # Place auto-matched Mansion / Room / Specific Car images onto V2 (preserving any user manual overlays!)
    existing_v2_manual = [
        c for c in (v_tracks[1].get("clips") or []) if not c.get("auto_placed")
    ]
    v_tracks[1]["clips"] = sorted(
        existing_v2_manual + v2_image_overlays,
        key=lambda c: float(c.get("start_sec") or 0.0),
    )
    proj["video_tracks"] = v_tracks
    proj["audio_tracks"] = a_tracks
    save_timeline_project(cfg, proj)

    cooldown_warnings = sum(1 for it in items_dicts if not it.get("cooldown_ok", True))
    return {
        "beat_count": len(items_dicts),
        "image_overlays_placed": len(v2_image_overlays),
        "cta_sfx_placed": cta_sfx_placed,
        "total_duration": round(total_dur, 3),
        "used_voiceover": has_audio,
        "script_text": script_text,
        "cooldown_warnings": cooldown_warnings,
        "items": items_dicts,
        "video_tracks": v_tracks,
        "audio_tracks": a_tracks,
        "assets": _list_editor_assets(cfg),
    }


def _public_queue_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": item.get("task_id", ""),
        "folder": item.get("folder", ""),
        "name": item.get("name", "Project"),
        "status": item.get("status", "pending"),
        "message": item.get("message", "Waiting in queue"),
        "video_count": item.get("video_count", 0),
        "reference_count": item.get("reference_count", 0),
        "script_count": item.get("script_count", 0),
        "voiceover_count": item.get("voiceover_count", 0),
        "progress_percent": item.get("progress_percent", 0),
        "faces_verified": item.get("faces_verified", item.get("status") == "completed"),
        "requires_face_verification": bool((item.get("config") or {}).get("extract_solo", True)),
        "created_at": item.get("created_at", ""),
        "updated_at": item.get("updated_at", ""),
    }


def _ensure_current_completion_record() -> tuple[bool, bool]:
    """Record a completed current project that finished outside the queue."""
    cfg = ExtractionConfig.load()
    folder = cfg.input_path.resolve()
    folder_key = str(folder).lower()
    with project_queue.lock:
        if project_queue.running:
            return False, False
        existing = next((item for item in project_queue.items if str(item.get("folder", "")).lower() == folder_key), None)
        if existing:
            if existing.get("status") != "completed":
                return False, False
            if not existing.get("auto_promote_initialized"):
                existing["auto_promote_initialized"] = True
                existing["auto_promote_pending"] = True
                _save_project_queue_locked()
            return True, bool(existing.get("auto_promote_pending"))
    if job.snapshot().get("running"):
        return False, False

    video_count = len(list_project_videos(cfg))
    reference_count, script_count, voiceover_count = _project_asset_counts(cfg)
    has_alignment_inputs = script_count > 0 and voiceover_count > 0
    completed_message = ""
    if has_alignment_inputs:
        try:
            timeline = load_timeline_project(cfg)
            wfp_name = str(timeline.get("wfp_filename") or "")
            wfp_path = cfg.input_path / "rough_cut_clips" / wfp_name if wfp_name else None
            if timeline.get("items") and wfp_path and wfp_path.is_file():
                completed_message = "Clips extracted, voiceover aligned, and Filmora project saved."
        except Exception:
            return False, False
    else:
        job_state = job.snapshot()
        same_job = str(job_state.get("project_folder") or "").lower() == folder_key
        if job_state.get("stage") == "done" and same_job and video_count:
            completed_message = "Clip extraction finished; script and voiceover are optional."
    if not completed_message:
        return False, False

    now = time.time()
    entry = {
        "task_id": uuid.uuid4().hex,
        "folder": str(folder),
        "name": folder.name or str(folder),
        "status": "completed",
        "message": completed_message,
        "video_count": video_count,
        "reference_count": reference_count,
        "script_count": script_count,
        "voiceover_count": voiceover_count,
        "progress_percent": 100,
        "auto_promote_initialized": True,
        "auto_promote_pending": True,
        "created_at": now,
        "updated_at": now,
        "config": cfg.to_dict(),
    }
    with project_queue.lock:
        existing = next((item for item in project_queue.items if str(item.get("folder", "")).lower() == folder_key), None)
        if existing:
            return existing.get("status") == "completed", False
        project_queue.items.insert(0, entry)
        project_queue.logs.append({"ts": time.strftime("%H:%M:%S"), "level": "success", "text": f"{folder.name} was recognized as complete from its saved project files."})
        _save_project_queue_locked()
    return True, True


def _start_project_queue_if_ready(force: bool = False) -> bool:
    with project_queue.lock:
        if project_queue.running or project_queue.stop_requested or documentary_is_running():
            return False
        if not force and not any(item.get("status") == "completed" and item.get("auto_promote_pending") for item in project_queue.items):
            return False
        if any(item.get("status") in {"error", "needs_inputs", "needs_attention", "cancelled"} for item in project_queue.items):
            return False
        if not any(item.get("status") == "pending" for item in project_queue.items):
            return False
        for item in project_queue.items:
            if item.get("status") == "completed":
                item["auto_promote_pending"] = False
        project_queue.running = True
        worker = threading.Thread(target=_project_queue_worker, daemon=True, name="director-project-queue")
        project_queue.worker_thread = worker
        _save_project_queue_locked()
        worker.start()
        return True


def _queue_current_project_summary() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    with project_queue.lock:
        active_folder = project_queue.current_project_folder
        queue_running = project_queue.running
    folder = Path(active_folder) if queue_running and active_folder else cfg.input_path
    summary_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    if queue_running and active_folder:
        summary_cfg.set_project_folder(active_folder)
    ensure_project_folders(summary_cfg)
    try:
        video_count = len(list_project_videos(summary_cfg))
    except Exception:
        video_count = 0
    reference_count, script_count, voiceover_count = _project_asset_counts(summary_cfg)
    return {
        "folder": str(folder),
        "name": folder.name or str(folder),
        "video_count": video_count,
        "reference_count": reference_count,
        "script_count": script_count,
        "voiceover_count": voiceover_count,
        "running": queue_running,
    }


def _project_asset_counts(cfg: ExtractionConfig) -> tuple[int, int, int]:
    refs = sum(
        1 for path in cfg.reference_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ) if cfg.reference_path.is_dir() else 0
    script_exts = {".docx", ".txt", ".md"}
    script_paths = {
        path.resolve()
        for folder in (cfg.input_path, cfg.input_path / "scripts")
        if folder.is_dir()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in script_exts
    }
    voiceover_paths = {
        path.resolve()
        for folder in (cfg.input_path, cfg.input_path / "voiceovers")
        if folder.is_dir()
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    }
    scripts = len(script_paths)
    voiceovers = len(voiceover_paths)
    return refs, scripts, voiceovers


def _inspect_queue_project(folder: str) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    cleaned = folder.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Choose a project folder first.")
    target = cfg.resolve_path(cleaned).resolve()
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Project folder not found: {target}")
    project_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    project_cfg.set_project_folder(str(target))
    ensure_project_folders(project_cfg)
    refs, scripts, voiceovers = _project_asset_counts(project_cfg)
    return {
        "folder": str(target),
        "name": target.name,
        "video_count": len(list_project_videos(project_cfg)),
        "reference_count": refs,
        "script_count": scripts,
        "voiceover_count": voiceovers,
    }


def _queue_add_folder(folder: str) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    info = _inspect_queue_project(folder)
    target = Path(info["folder"])
    task_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    task_cfg.set_project_folder(str(target))
    task_cfg.selected_videos = []
    ensure_project_folders(task_cfg)
    videos = list_project_videos(task_cfg)
    if not videos:
        raise HTTPException(status_code=400, detail=f"No source videos found in {target}.")

    folder_key = str(target).lower()
    with project_queue.lock:
        duplicate = next(
            (
                item for item in project_queue.items
                if str(item.get("folder", "")).lower() == folder_key
                and item.get("status") in {"pending", "cutting", "alignment"}
            ),
            None,
        )
        if duplicate:
            raise HTTPException(status_code=409, detail=f"{target.name} is already queued.")
        now = time.time()
        entry = {
            "task_id": uuid.uuid4().hex,
            "folder": str(target),
            "name": target.name,
            "status": "pending",
            "message": "Waiting in queue",
            "video_count": len(videos),
            "reference_count": info["reference_count"],
            "script_count": info["script_count"],
            "voiceover_count": info["voiceover_count"],
            "progress_percent": 0,
            "created_at": now,
            "updated_at": now,
            "config": task_cfg.to_dict(),
        }
        project_queue.items.append(entry)
        project_queue.logs.append({
            "ts": time.strftime("%H:%M:%S"),
            "level": "info",
            "text": f"Added {target.name} to the project queue ({len(videos)} source video(s)).",
        })
        _save_project_queue_locked()
    return _public_queue_item(entry)


def _update_queue_item(task_id: str, **changes: Any) -> Optional[dict[str, Any]]:
    with project_queue.lock:
        item = next((entry for entry in project_queue.items if entry.get("task_id") == task_id), None)
        if item is None:
            return None
        item.update(changes)
        item["updated_at"] = time.time()
        _save_project_queue_locked()
        return _public_queue_item(item)


def _align_active_project() -> tuple[str, str]:
    """Import any new script/voiceover files, then arrange this project's timeline."""
    inputs = sync_project_inputs()
    if not inputs or not inputs.get("ready_for_alignment"):
        return "completed", "Clip extraction finished; no script and voiceover pair was found, so this project is ready for the next folder."
    try:
        result = arrange_editor_timeline(ArrangeTimelineRequest(auto_cta_sfx=True))
        with project_queue.lock:
            project_queue.current_stage = "saving"
            task_id = project_queue.current_task_id
        if task_id:
            _update_queue_item(task_id, status="saving", progress_percent=90, message="Timeline arranged; saving the Filmora project...")
        cfg, proj, kwargs = _prepare_wfp_export_args()
        saved = export_filmora_wfp_project(cfg, proj.get("items", []), **kwargs)
        proj["last_export_dir"] = saved["export_dir"]
        proj["wfp_filename"] = saved["wfp_filename"]
        save_timeline_project(cfg, proj)
        return "completed", f"Aligned {result.get('beat_count', 0)} beats and saved {saved['wfp_filename']}."
    except HTTPException as exc:
        return "needs_attention", str(exc.detail)


def _project_queue_worker() -> None:
    try:
        # If a manual extraction was already running when Start Queue was pressed,
        # let it finish and align that current folder before moving to queued work.
        current_job = job.snapshot()
        if current_job["running"]:
            active_thread = job.thread
            with project_queue.lock:
                project_queue.current_project_folder = current_job["project_folder"]
                project_queue.current_stage = "cutting"
            _queue_log("info", f"Waiting for current project {Path(current_job['project_folder']).name} to finish cutting.")
            if active_thread:
                active_thread.join()
            current_job = job.snapshot()
            if current_job["stage"] != "done":
                message = current_job.get("error") or current_job.get("message") or "Extraction did not finish."
                _queue_log("error", f"{Path(current_job['project_folder']).name}: {message}")
                _queue_log("warn", "Queue paused; later projects are waiting until the current extraction is resolved.")
                return
            if current_job["stage"] == "done":
                with project_queue.lock:
                    project_queue.current_project_folder = current_job["project_folder"]
                    project_queue.current_stage = "alignment"
                result, message = _align_active_project()
                _queue_log("success" if result == "completed" else "warn", f"{Path(current_job['project_folder']).name}: {message}")
                with project_queue.lock:
                    for entry in project_queue.items:
                        if str(entry.get("folder", "")).lower() == str(current_job["project_folder"]).lower() and entry.get("status") == "pending":
                            entry.update(status=result, progress_percent=100 if result == "completed" else entry.get("progress_percent", 0), message=f"Current project was already cut. {message}", updated_at=time.time())
                    _save_project_queue_locked()
                if result != "completed":
                    _queue_log("warn", "Queue paused because the current project still has unfinished work.")
                    return

        while True:
            with project_queue.lock:
                if project_queue.stop_requested:
                    break
                entry = next((item for item in project_queue.items if item.get("status") == "pending"), None)
                if entry is None:
                    break
                task_id = str(entry["task_id"])
                folder = str(entry["folder"])
                project_queue.current_task_id = task_id
                project_queue.current_project_folder = folder
                project_queue.current_stage = "verifying"
                entry.update(status="verifying", progress_percent=0, faces_verified=False, message="Verifying reference faces before cutting...", updated_at=time.time())
                cfg_data = dict(entry.get("config") or {})
                _save_project_queue_locked()

            try:
                refreshed = _inspect_queue_project(folder)
                _update_queue_item(
                    task_id,
                    video_count=refreshed["video_count"],
                    reference_count=refreshed["reference_count"],
                    script_count=refreshed["script_count"],
                    voiceover_count=refreshed["voiceover_count"],
                )
                task_cfg = ExtractionConfig.from_dict(cfg_data)
                task_cfg.set_project_folder(folder)
                task_cfg.selected_videos = []
                ensure_project_folders(task_cfg)
                verification = _verify_project_reference_faces(task_cfg)
                if not verification.get("verified"):
                    status = "needs_attention" if verification.get("results") else "needs_inputs"
                    message = verification.get("message", "Verify reference faces before cutting.")
                    _update_queue_item(task_id, status=status, faces_verified=False, verification_failed=True, message=message)
                    _queue_log("warn", f"{Path(folder).name}: {message}")
                    _queue_log("warn", "Queue paused until reference faces are verified.")
                    break
                _update_queue_item(task_id, status="cutting", faces_verified=True, progress_percent=0, message="Reference faces verified; loading project and extracting clips...")
                with project_queue.lock:
                    project_queue.current_stage = "cutting"
                task_cfg.save()
                start_job(StartJobRequest(config=task_cfg.to_dict()))
                active_thread = job.thread
                if active_thread:
                    active_thread.join()
                job_result = job.snapshot()
                if job_result.get("stage") != "done":
                    status = "cancelled" if job_result.get("stage") == "cancelled" else "error"
                    message = job_result.get("error") or job_result.get("message") or "Extraction did not finish."
                    _update_queue_item(task_id, status=status, message=message)
                    _queue_log("error" if status == "error" else "warn", f"{Path(folder).name}: {message}")
                    _queue_log("warn", "Queue paused; later projects are waiting until this project is resolved.")
                    break

                _update_queue_item(task_id, status="alignment", progress_percent=50, message="Clips extracted; arranging the timeline...")
                with project_queue.lock:
                    project_queue.current_stage = "alignment"
                status, message = _align_active_project()
                _update_queue_item(task_id, status=status, progress_percent=100 if status == "completed" else 50, message=message)
                _queue_log("success" if status == "completed" else "warn", f"{Path(folder).name}: {message}")
                if status != "completed":
                    _queue_log("warn", "Queue paused; later projects are waiting until this project is resolved.")
                    break
            except Exception as exc:
                _update_queue_item(task_id, status="error", message=str(exc))
                _queue_log("error", f"{Path(folder).name}: {exc}")
                _queue_log("warn", "Queue paused; later projects are waiting until this project is resolved.")
                break
    finally:
        with project_queue.lock:
            project_queue.running = False
            project_queue.stop_requested = False
            project_queue.current_task_id = None
            project_queue.current_project_folder = ""
            project_queue.current_stage = "idle"
            project_queue.worker_thread = None
            _save_project_queue_locked()


@app.get("/api/queue/state")
def get_project_queue_state() -> dict[str, Any]:
    _, newly_recorded = _ensure_current_completion_record()
    if newly_recorded:
        _start_project_queue_if_ready()
    with project_queue.lock:
        items = [_public_queue_item(item) for item in project_queue.items]
        running = project_queue.running
        stop_requested = project_queue.stop_requested
        active_id = project_queue.current_task_id
        stage = project_queue.current_stage
        logs = list(project_queue.logs)
    current = _queue_current_project_summary()
    return {
        "running": running,
        "stop_requested": stop_requested,
        "current_task_id": active_id,
        "stage": stage,
        "current_project": current,
        "items": items,
        "logs": logs,
        "job": job.snapshot(),
    }


@app.post("/api/queue/add")
def add_project_to_queue(req: QueueAddProjectRequest) -> dict[str, Any]:
    item = _queue_add_folder(req.folder)
    current_complete, _ = _ensure_current_completion_record()
    if current_complete:
        _start_project_queue_if_ready(force=True)
    return {"item": item, "state": get_project_queue_state()}


@app.get("/api/queue/items/{task_id}/thumbnail")
def completed_project_thumbnail(task_id: str) -> FileResponse:
    with project_queue.lock:
        item = next((entry for entry in project_queue.items if entry.get("task_id") == task_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _project_thumbnail_response(str(item.get("folder", "")))


def _project_thumbnail_response(folder: str) -> FileResponse:
    """Show an extracted clip when available, otherwise a source video preview."""
    cfg = ExtractionConfig.load()
    info = _inspect_queue_project(folder)
    project_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    project_cfg.set_project_folder(info["folder"])
    ensure_project_folders(project_cfg)
    candidates = sorted(
        path for path in project_cfg.output_path.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not candidates and project_cfg.broll_output_path.is_dir():
        candidates = sorted(
            path for path in project_cfg.broll_output_path.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
    is_source = not candidates
    if candidates:
        video = candidates[0]
        timestamp = 0.5
    else:
        source_videos = sorted((path for path, _kind in list_project_videos(project_cfg)), key=lambda path: path.name.lower())
        if not source_videos:
            raise HTTPException(status_code=404, detail="No source video thumbnail is available.")
        video = source_videos[0]
        timestamp = 1.5
    stat = video.stat()
    key = hashlib.sha1(f"{video.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")).hexdigest()[:16]
    thumb_path = project_cfg.output_path / ".director" / "source_thumbs" / f"project-{key}.jpg"
    if not thumb_path.is_file():
        with _thumb_semaphore:
            if not thumb_path.is_file():
                ok = generate_thumbnail(video, timestamp, thumb_path, width=480)
                if not ok:
                    ok = generate_thumbnail(video, 0.1, thumb_path, width=480)
                if not ok:
                    raise HTTPException(status_code=404, detail="Could not create a thumbnail for this project.")
    return FileResponse(thumb_path, media_type="image/jpeg")


@app.get("/api/project/thumbnail")
def project_thumbnail(folder: str = Query(..., min_length=1)) -> FileResponse:
    return _project_thumbnail_response(folder)


@app.post("/api/queue/inspect")
def inspect_project_for_queue(req: QueueAddProjectRequest) -> dict[str, Any]:
    return _inspect_queue_project(req.folder)


@app.post("/api/queue/browse-project")
def browse_project_for_queue() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    try:
        chosen = _pick_folder_dialog(str(cfg.input_path))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Folder dialog error: {exc}") from exc
    if not chosen:
        return {"cancelled": True}
    return {"cancelled": False, "project": _inspect_queue_project(chosen)}


@app.post("/api/queue/project-files")
async def upload_queue_project_files(
    folder: str = Form(...),
    kind: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    info = _inspect_queue_project(folder)
    cfg = ExtractionConfig.load()
    project_cfg = ExtractionConfig.from_dict(cfg.to_dict())
    project_cfg.set_project_folder(info["folder"])
    ensure_project_folders(project_cfg)
    target = Path(info["folder"])

    destinations = {
        "reference": (project_cfg.reference_path, IMAGE_EXTENSIONS),
        "script": (target / "scripts", {".docx", ".txt", ".md"}),
        "voiceover": (target / "voiceovers", AUDIO_EXTENSIONS),
    }
    if kind not in destinations:
        raise HTTPException(status_code=400, detail="File category must be reference, script, or voiceover.")
    with project_queue.lock:
        active_path = project_queue.current_project_folder
        active_stage = project_queue.current_stage
        if project_queue.running and str(Path(active_path).resolve()).lower() == str(target.resolve()).lower() and active_stage in {"cutting", "alignment", "saving"}:
            raise HTTPException(status_code=409, detail="This project is already being processed. Add files before it reaches the front of the queue.")
    active_job = job.snapshot()
    if active_job.get("running") and str(Path(active_job.get("project_folder") or "").resolve()).lower() == str(target.resolve()).lower():
        raise HTTPException(status_code=409, detail="This project is already being cut. Add files before extraction starts.")

    dest_dir, allowed_exts = destinations[kind]
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for upload in files:
        filename = _safe_filename(upload.filename or f"{kind}_asset")
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed_exts:
            allowed = ", ".join(sorted(allowed_exts))
            raise HTTPException(status_code=400, detail=f"Unsupported {kind} file: {filename}. Allowed: {allowed}.")
        destination = dest_dir / filename
        counter = 2
        while destination.exists():
            destination = dest_dir / f"{Path(filename).stem}_{counter}{suffix}"
            counter += 1
        with destination.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                out.write(chunk)
        saved.append(destination.name)
        if kind == "reference":
            _ref_check_cache.pop(str(destination.resolve()), None)
        await upload.close()

    updated_info = _inspect_queue_project(str(target))
    with project_queue.lock:
        for item in project_queue.items:
            if str(item.get("folder", "")).lower() == str(target).lower() and item.get("status") == "pending":
                item.update(
                    reference_count=updated_info["reference_count"],
                    script_count=updated_info["script_count"],
                    voiceover_count=updated_info["voiceover_count"],
                    updated_at=time.time(),
                )
        _save_project_queue_locked()
    return {"saved": saved, "project": updated_info}


@app.post("/api/queue/add-current")
def add_current_project_to_queue() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    return {"item": _queue_add_folder(str(cfg.input_path)), "state": get_project_queue_state()}


@app.post("/api/queue/browse-add")
def browse_and_add_project_to_queue() -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    try:
        chosen = _pick_folder_dialog(str(cfg.input_path))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Folder dialog error: {exc}") from exc
    if not chosen:
        return {"cancelled": True, "state": get_project_queue_state()}
    return {"cancelled": False, "item": _queue_add_folder(chosen), "state": get_project_queue_state()}


@app.delete("/api/queue/items/{task_id}")
def remove_project_from_queue(task_id: str) -> dict[str, Any]:
    with project_queue.lock:
        item = next((entry for entry in project_queue.items if entry.get("task_id") == task_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Queue item not found.")
        removable_statuses = {"pending", "error", "needs_inputs", "needs_attention", "cancelled"}
        if item.get("status") not in removable_statuses:
            raise HTTPException(status_code=409, detail="Only waiting or blocked projects can be removed.")
        project_queue.items.remove(item)
        _save_project_queue_locked()
    return get_project_queue_state()


@app.post("/api/queue/start")
def start_project_queue() -> dict[str, Any]:
    with project_queue.lock:
        if project_queue.running:
            pass
        else:
            blocked = next((item for item in project_queue.items if item.get("status") in {"error", "needs_inputs", "needs_attention", "cancelled"}), None)
            if blocked:
                raise HTTPException(status_code=409, detail=f"Resolve or remove {blocked.get('name', 'the blocked project')} before starting the next queued folder.")
            if not any(item.get("status") == "pending" for item in project_queue.items):
                raise HTTPException(status_code=400, detail="Add at least one project to the queue first.")
            project_queue.running = True
            project_queue.stop_requested = False
            worker = threading.Thread(target=_project_queue_worker, daemon=True, name="director-project-queue")
            project_queue.worker_thread = worker
            _save_project_queue_locked()
            worker.start()
    return get_project_queue_state()


@app.post("/api/queue/stop")
def stop_project_queue() -> dict[str, Any]:
    with project_queue.lock:
        project_queue.stop_requested = True
        _save_project_queue_locked()
    _queue_log("warn", "Queue will stop after the current project finishes.")
    return get_project_queue_state()


@app.post("/api/queue/clear-finished")
def clear_finished_queue_items() -> dict[str, Any]:
    with project_queue.lock:
        if project_queue.running:
            raise HTTPException(status_code=409, detail="Wait for the running queue to stop before clearing finished items.")
        project_queue.items = [item for item in project_queue.items if item.get("status") in {"pending", "cutting", "alignment"}]
        _save_project_queue_locked()
    return get_project_queue_state()


@app.post("/api/editor/swap")
def swap_editor_beat_clip(req: SwapBeatClipRequest) -> dict[str, Any]:
    """Manually swap the clip assigned to a specific beat on the linear timeline."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    items = proj.get("items", [])

    target_item = next((it for it in items if int(it.get("index", -1)) == req.index), None)
    if target_item is None:
        raise HTTPException(status_code=404, detail=f"Beat #{req.index} not found on timeline")

    safe = _safe_filename(req.clip_filename)
    clips = load_available_clips_for_arranger(cfg)
    chosen = next((c for c in clips if c["filename"] == safe), None)
    if chosen is None:
        raise HTTPException(status_code=404, detail=f"Clip not found: {safe}")

    cat = normalize_category(chosen.get("category", "solo"))
    target_item["clip_filename"] = chosen["filename"]
    target_item["clip_category"] = cat
    target_item["clip_category_label"] = str(chosen.get("category_label") or ("Solo Person" if cat == "solo" else cat))
    target_item["source_video"] = str(chosen.get("source_video") or chosen["filename"])
    target_item["clip_duration_sec"] = float(chosen.get("duration_sec") or 0.0)
    target_item["quality_score"] = float(chosen.get("quality_score") or 0.0)
    target_item["thumb_url"] = str(chosen.get("thumb_url") or "")
    target_item["video_url"] = str(chosen.get("video_url") or "")
    target_item["match_reason"] = "Manual swap"

    _recheck_timeline_cooldowns(items, float(proj.get("cooldown_sec") or 180.0))
    proj["items"] = items
    if isinstance(proj.get("video_tracks"), list) and proj["video_tracks"]:
        proj["video_tracks"][0]["clips"] = _items_to_v1_clips(items)
    save_timeline_project(cfg, proj)
    return {"swapped": req.index, "items": items, "video_tracks": proj.get("video_tracks", [])}


@app.post("/api/editor/delete-beat")
def delete_editor_beat(req: DeleteBeatRequest) -> dict[str, Any]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    items = [it for it in proj.get("items", []) if int(it.get("index", -1)) != req.index]
    for new_idx, it in enumerate(items, start=1):
        it["index"] = new_idx
    _recheck_timeline_cooldowns(items, float(proj.get("cooldown_sec") or 180.0))
    proj["items"] = items
    if isinstance(proj.get("video_tracks"), list) and proj["video_tracks"]:
        proj["video_tracks"][0]["clips"] = _items_to_v1_clips(items)
    save_timeline_project(cfg, proj)
    return {"items": items, "video_tracks": proj.get("video_tracks", [])}


@app.post("/api/editor/swap-beats")
def swap_editor_timeline_beats(req: SwapTimelineBeatsRequest) -> dict[str, Any]:
    """Swap the video assignments for two narration beats, preserving their timing and script."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    items = proj.get("items", [])
    first = next((it for it in items if int(it.get("index", -1)) == req.first_index), None)
    second = next((it for it in items if int(it.get("index", -1)) == req.second_index), None)
    if first is None or second is None:
        raise HTTPException(status_code=404, detail="Timeline beat not found")
    media_fields = (
        "clip_filename",
        "clip_category",
        "clip_category_label",
        "source_video",
        "clip_duration_sec",
        "quality_score",
        "thumb_url",
        "video_url",
        "match_reason",
    )
    for field in media_fields:
        first[field], second[field] = second.get(field), first.get(field)
    _recheck_timeline_cooldowns(items, float(proj.get("cooldown_sec") or 180.0))
    proj["items"] = items
    if isinstance(proj.get("video_tracks"), list) and proj["video_tracks"]:
        proj["video_tracks"][0]["clips"] = _items_to_v1_clips(items)
    save_timeline_project(cfg, proj)
    return {"items": items, "video_tracks": proj.get("video_tracks", [])}


@app.post("/api/editor/export-wfp")
def export_editor_wfp() -> dict[str, Any]:
    """Save a native Wondershare Filmora (.wfp) project with its video/audio timeline and media bin."""
    cfg, proj, kwargs = _prepare_wfp_export_args()
    res = export_filmora_wfp_project(cfg, proj.get("items", []), **kwargs)
    proj["last_export_dir"] = res["export_dir"]
    proj["wfp_filename"] = res["wfp_filename"]
    save_timeline_project(cfg, proj)
    return res


def _prepare_wfp_export_args() -> tuple[ExtractionConfig, dict[str, Any], dict[str, Any]]:
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    items = proj.get("items", [])
    v_tracks = proj.get("video_tracks") or []
    a_tracks = proj.get("audio_tracks") or []
    has_any_clips = bool(items) or any(t.get("clips") for t in v_tracks) or any(t.get("clips") for t in a_tracks)
    if not has_any_clips:
        raise HTTPException(status_code=400, detail="Timeline is empty. Auto-Arrange or drag clips onto the timeline first.")

    vo_name = str(proj.get("voiceover_filename") or "")
    vo_path = _voiceover_dir(cfg) / vo_name if vo_name else None
    if vo_path and not vo_path.is_file():
        vo_path = None
    kwargs = {
        "voiceover_path": vo_path,
        "video_tracks": v_tracks if v_tracks else None,
        "audio_tracks": a_tracks if a_tracks else None,
        "assets_dir": _editor_assets_dir(cfg),
        "voiceover_dir": _voiceover_dir(cfg),
    }
    return cfg, proj, kwargs


# Background .wfp save job (progress modal polls /api/editor/export-wfp/status)
_wfp_job_lock = threading.Lock()
_wfp_job: dict[str, Any] = {
    "running": False, "stage": "idle", "done": 0, "total": 0, "percent": 0.0,
    "message": "", "error": "", "result": None, "started_at": 0.0, "finished_at": 0.0,
}

# Stage weights so the progress bar moves smoothly across the whole export
_WFP_STAGE_RANGES = {
    "prepare": (0.0, 3.0),
    "media": (3.0, 85.0),
    "timeline": (85.0, 90.0),
    "package": (90.0, 99.0),
    "done": (100.0, 100.0),
}


def _wfp_progress(stage: str, done: int, total: int, msg: str) -> None:
    lo, hi = _WFP_STAGE_RANGES.get(stage, (0.0, 99.0))
    frac = (done / total) if total > 0 else 0.0
    pct = lo + (hi - lo) * max(0.0, min(1.0, frac))
    with _wfp_job_lock:
        _wfp_job["stage"] = stage
        _wfp_job["done"] = done
        _wfp_job["total"] = total
        _wfp_job["message"] = msg
        _wfp_job["percent"] = round(max(float(_wfp_job.get("percent") or 0.0), pct), 1)


@app.post("/api/editor/export-wfp/start")
def start_export_editor_wfp() -> dict[str, Any]:
    """Save the Filmora .wfp project in the background and report progress to the UI."""
    with _wfp_job_lock:
        if _wfp_job["running"]:
            return {"started": False, "job": dict(_wfp_job)}
    cfg, proj, kwargs = _prepare_wfp_export_args()
    with _wfp_job_lock:
        _wfp_job.update(
            running=True, stage="prepare", done=0, total=0, percent=0.0,
            message="Starting export...", error="", result=None,
            started_at=time.time(), finished_at=0.0,
        )

    def _worker() -> None:
        try:
            res = export_filmora_wfp_project(cfg, proj.get("items", []), progress_cb=_wfp_progress, **kwargs)
            proj["last_export_dir"] = res["export_dir"]
            proj["wfp_filename"] = res["wfp_filename"]
            save_timeline_project(cfg, proj)
            with _wfp_job_lock:
                _wfp_job.update(result=res, stage="done", percent=100.0, message=f"Saved {res['wfp_filename']}")
        except Exception as exc:  # noqa: BLE001
            with _wfp_job_lock:
                _wfp_job.update(error=str(exc), stage="error", message="Export failed")
        finally:
            with _wfp_job_lock:
                _wfp_job["running"] = False
                _wfp_job["finished_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True}


@app.get("/api/editor/export-wfp/status")
def export_editor_wfp_status() -> dict[str, Any]:
    with _wfp_job_lock:
        snap = dict(_wfp_job)
    end_t = snap["finished_at"] or time.time()
    snap["elapsed_sec"] = round(max(0.0, end_t - snap["started_at"]), 1) if snap["started_at"] else 0.0
    return snap


@app.get("/api/editor/wfp/{filename}")
def download_editor_wfp(filename: str) -> FileResponse:
    cfg = ExtractionConfig.load()
    safe = _safe_filename(filename)
    target = cfg.input_path / "rough_cut_clips" / safe
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Filmora .wfp project not found")
    return FileResponse(target, media_type="application/octet-stream", filename=safe)


@app.post("/api/editor/open-wfp")
def open_editor_wfp() -> dict[str, Any]:
    """Launch the exported .wfp project directly in Wondershare Filmora on Windows."""
    cfg = ExtractionConfig.load()
    proj = load_timeline_project(cfg)
    wfp_name = str(proj.get("wfp_filename") or "")
    target = (cfg.input_path / "rough_cut_clips" / wfp_name) if wfp_name else None
    if not target or not target.is_file():
        raise HTTPException(status_code=404, detail="Export the Filmora (.wfp) project first.")
    if os.name == "nt":
        os.startfile(str(target))
    return {"opened": str(target)}


@app.post("/api/editor/export")
def export_editor_for_filmora() -> dict[str, Any]:
    """Export numbered sequential clips + synced rough_cut_preview.mp4 (never deletes original clips)."""
    cfg = ExtractionConfig.load()
    ensure_project_folders(cfg)
    proj = load_timeline_project(cfg)
    items = proj.get("items", [])
    if not items:
        raise HTTPException(status_code=400, detail="Timeline is empty. Click Auto-Arrange first.")

    vo_name = str(proj.get("voiceover_filename") or "")
    vo_path = _voiceover_dir(cfg) / vo_name if vo_name else None
    if vo_path and not vo_path.is_file():
        vo_path = None

    res = export_filmora_timeline(cfg, items, voiceover_path=vo_path)
    proj["last_export_dir"] = res["export_dir"]
    proj["preview_filename"] = res["preview_filename"]
    save_timeline_project(cfg, proj)
    return res


@app.get("/api/editor/preview")
def stream_editor_preview() -> FileResponse:
    cfg = ExtractionConfig.load()
    preview_path = cfg.input_path / "rough_cut_clips" / "rough_cut_preview.mp4"
    if not preview_path.is_file():
        raise HTTPException(status_code=404, detail="Rough-cut preview has not been exported yet.")
    return FileResponse(preview_path, media_type="video/mp4")
