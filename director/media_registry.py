"""Zero-copy project media registry (Filmora-style: references videos in place without copying)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import ExtractionConfig, VIDEO_EXTENSIONS


def _registry_path(cfg: ExtractionConfig) -> Path:
    meta = cfg.output_path / ".director"
    meta.mkdir(parents=True, exist_ok=True)
    return meta / "media_links.json"


def video_id_for_path(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).lower().encode("utf-8")).hexdigest()[:12]


def load_media_registry(cfg: ExtractionConfig) -> dict[str, list[str]]:
    path = _registry_path(cfg)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "linked": [str(p) for p in data.get("linked", []) if p],
                    "excluded": [str(p) for p in data.get("excluded", []) if p],
                }
        except Exception:
            pass
    return {"linked": [], "excluded": []}


def save_media_registry(cfg: ExtractionConfig, registry: dict[str, list[str]]) -> None:
    path = _registry_path(cfg)
    path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def add_linked_videos(cfg: ExtractionConfig, file_paths: list[str]) -> list[Path]:
    """Reference external video files by their original disk path (zero copying)."""
    reg = load_media_registry(cfg)
    existing_norm = {str(Path(p).resolve()).lower() for p in reg["linked"]}
    excluded_norm = {str(Path(p).resolve()).lower() for p in reg["excluded"]}
    added: list[Path] = []

    for raw in file_paths:
        p = Path(raw)
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        resolved = p.resolve()
        norm = str(resolved).lower()
        # If previously excluded from this project, un-exclude it
        if norm in excluded_norm:
            reg["excluded"] = [e for e in reg["excluded"] if str(Path(e).resolve()).lower() != norm]
            excluded_norm.discard(norm)
        # Only store in linked list if not already directly inside cfg.input_path
        if resolved.parent != cfg.input_path.resolve() and norm not in existing_norm:
            reg["linked"].append(str(resolved))
            existing_norm.add(norm)
        added.append(resolved)

    save_media_registry(cfg, reg)
    return added


def remove_video_from_project(cfg: ExtractionConfig, target_path: Path) -> None:
    """Unlink a video from the project WITHOUT deleting the original file on disk."""
    reg = load_media_registry(cfg)
    norm = str(target_path.resolve()).lower()
    reg["linked"] = [p for p in reg["linked"] if str(Path(p).resolve()).lower() != norm]

    # If the file sits directly inside cfg.input_path, record it in excluded so Refresh won't force it back
    # unless the user re-imports it (or clicks Show All)
    if target_path.resolve().parent == cfg.input_path.resolve():
        excl_norm = {str(Path(p).resolve()).lower() for p in reg["excluded"]}
        if norm not in excl_norm:
            reg["excluded"].append(str(target_path.resolve()))

    save_media_registry(cfg, reg)


def list_project_videos(cfg: ExtractionConfig) -> list[tuple[Path, str]]:
    """Return all active (path, source_kind) videos for this project.

    source_kind is 'folder' (in-place inside project folder) or 'linked' (referenced from another folder).
    Zero files are copied.
    """
    reg = load_media_registry(cfg)
    excluded_norm = {str(Path(p).resolve()).lower() for p in reg["excluded"]}

    results: list[tuple[Path, str]] = []
    seen: set[str] = set()

    if cfg.input_path.exists():
        for p in sorted(cfg.input_path.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
                res = p.resolve()
                norm = str(res).lower()
                if norm not in excluded_norm and norm not in seen:
                    seen.add(norm)
                    results.append((res, "folder"))

    for raw in reg["linked"]:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            res = p.resolve()
            norm = str(res).lower()
            if norm not in excluded_norm and norm not in seen:
                seen.add(norm)
                results.append((res, "linked"))

    return results


def resolve_project_video(cfg: ExtractionConfig, id_or_name: str) -> Path | None:
    """Resolve a video by its 12-char video_id OR filename across folder + linked videos."""
    for p, _ in list_project_videos(cfg):
        if video_id_for_path(p) == id_or_name or p.name == id_or_name:
            return p
    return None
