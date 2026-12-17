"""Configuration schema, defaults, and persistence for Director."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "raw_videos"
DEFAULT_REF_DIR = PROJECT_ROOT / "reference_faces"
DEFAULT_OUT_DIR = PROJECT_ROOT / "solo_clips"
DEFAULT_BROLL_DIR = PROJECT_ROOT / "broll_clips"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class ExtractionConfig:
    """Tunable parameters for solo-subject scene detection and clip export."""

    # Per-person project folder (when set, videos live directly in this folder,
    # and reference_faces/, solo_clips/, broll_clips/ are created as subfolders inside it)
    project_folder: str = ""
    recent_folders: list[str] = field(default_factory=list)

    # Default folders (used when project_folder is empty)
    input_folder: str = "raw_videos"
    reference_folder: str = "reference_faces"
    output_folder: str = "solo_clips"
    broll_output_folder: str = "broll_clips"

    # Extraction modes
    extract_solo: bool = True  # Extract solo in-focus shots of target person -> solo_clips/
    extract_broll: bool = True  # Extract lifestyle B-roll scenes (private jets, cars, etc.) -> broll_clips/<topic>/

    # Scene detection
    scene_threshold: float = 27.0  # PySceneDetect ContentDetector threshold (lower = more sensitive cuts)
    scene_downscale: int = 2  # Downscale factor during scene scan for faster CPU processing (1=full, 2=half, 3=third)

    # Face recognition & subject-in-focus rules (works for podcasts, singing, sunglasses, walking & stage)
    similarity_threshold: float = 0.36  # Cosine similarity to target face (0.34-0.45 catches sunglasses & angles)
    min_face_area_ratio: float = 0.012  # Min face box area / frame area (1.2% catches medium singing/walking shots too)
    strict_solo: bool = True  # Reject 2-person podcast/interview shots where another person is prominent
    ignore_tiny_bg_face_ratio: float = 0.008  # Tiny background faces (crowd/DJ/passerby) below this or <25% of subject size are allowed
    allow_tiny_bg_faces: bool = True  # Allows background crowd/dancers while still rejecting 2-person interviews

    # Focus / sharpness & motion quality filters
    enable_sharpness_filter: bool = True
    min_sharpness: float = 28.0  # Minimum Laplacian variance on face crop (allows stage lighting, drops blur)
    skip_still_images: bool = True  # Skip frozen photos & Ken Burns slideshows (extract real motion video clips only)

    # Clip timing & long-shot chunking
    min_clip_duration: float = 3.0  # Keep extracted solo clips at least 3 seconds long
    max_clip_duration: float = 5.0  # Cap each exported solo cut at 5s
    samples_per_scene: int = 4  # Frames sampled per candidate window
    min_valid_sample_ratio: float = 0.65  # Fraction of sampled frames that must pass all rules
    long_shot_mode: str = "chunks"  # "chunks" (split long podcast monologues into multiple clips) or "best_single" (pick sharpest window)
    max_chunks_per_scene: int = 5  # Extract up to 5 punchy 3–5s cuts from one long solo shot
    trim_edge_margin: float = 0.15  # Trim 0.15s off cut boundaries to avoid flash frames from adjacent angles

    # Export settings (Filmora-ready)
    strip_audio: bool = True  # Remove original audio so clips drop cleanly over AI voiceover
    export_mode: str = "accurate"  # "accurate" (fast H.264 re-encode, frame-accurate for Filmora) or "copy" (instant stream copy)
    crf: int = 18  # H.264 visual quality when export_mode == "accurate" (lower = higher quality)
    preset: str = "superfast"  # Fast x264 preset with identical CRF 18 visual quality
    caption_blur_mode: str = "off"  # "off" (clean default — inspect first & use manual Blur Subs button) or "auto"
    caption_blur_height_pct: float = 18.0  # Legacy config field kept for backwards compatibility

    # Model settings
    face_model: str = "buffalo_l"
    det_size: int = 640

    # Lifestyle B-Roll AI (OpenCLIP) settings
    broll_topics: list[str] = field(default_factory=lambda: ["cars_and_jets", "concerts"])
    custom_broll_topics: list[str] = field(default_factory=list)
    broll_similarity_threshold: float = 0.23  # CLIP cosine similarity threshold (0.20 - 0.34; 0.23 catches driving cars & jet exteriors)
    broll_margin: float = 0.020  # Must beat talking-head/distractor prompts by at least this margin
    broll_min_duration: float = 3.0  # Keep extracted B-roll clips at least 3 seconds long
    broll_max_duration: float = 10.0  # Up to 10s so full action beats (car drives up + exits, jet + exits) stay in 1 clip
    broll_max_chunks_per_scene: int = 4
    merge_broll_sequences: bool = True  # Merge adjacent same-topic B-roll & immediate target-person reveal/exit up to broll_max_duration
    broll_model: str = "ViT-B-32"
    broll_pretrained: str = "openai"

    # Smart post-extraction visual-setup curation and scene labeling
    enable_smart_curation: bool = True  # Limit repeated similar setups & remove still-image slideshows
    enable_ai_clip_labels: bool = True  # Group clips by visible content after extraction
    max_clips_per_setup: int = 3  # Max best clips per repeated visual setup (e.g. podcast chair)
    max_clips_per_source: int = 0  # Lifestyle mode never limits distinct scenes by source video
    setup_similarity_threshold: float = 0.86  # CLIP cosine similarity to treat two clips as the same visual setup

    # Internal metadata
    selected_videos: list[str] = field(default_factory=list)  # Empty = process all videos in input_folder

    def resolve_path(self, folder_value: str) -> Path:
        p = Path(folder_value)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def active_project_path(self) -> Path | None:
        if self.project_folder and self.project_folder.strip():
            return self.resolve_path(self.project_folder.strip())
        return None

    @property
    def input_path(self) -> Path:
        proj = self.active_project_path
        return proj if proj is not None else self.resolve_path(self.input_folder)

    @property
    def reference_path(self) -> Path:
        proj = self.active_project_path
        return (proj / "reference_faces") if proj is not None else self.resolve_path(self.reference_folder)

    @property
    def output_path(self) -> Path:
        proj = self.active_project_path
        return (proj / "solo_clips") if proj is not None else self.resolve_path(self.output_folder)

    @property
    def broll_output_path(self) -> Path:
        proj = self.active_project_path
        return (proj / "broll_clips") if proj is not None else self.resolve_path(self.broll_output_folder)

    def set_project_folder(self, folder: str) -> None:
        resolved = str(self.resolve_path(folder.strip()).resolve())
        self.project_folder = resolved
        # Keep unique recent list (most recent first, max 12)
        updated = [resolved] + [f for f in self.recent_folders if f.lower() != resolved.lower()]
        self.recent_folders = updated[:12]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExtractionConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        cfg = cls(**filtered)
        # Migrate saved Lifestyle/queue settings away from the old per-source cap
        # and enforce the three-second minimum for both solo and B-roll clips.
        cfg.max_clips_per_source = 0
        cfg.min_clip_duration = max(3.0, float(cfg.min_clip_duration))
        cfg.max_clip_duration = max(3.0, float(cfg.max_clip_duration))
        cfg.broll_min_duration = max(3.0, float(cfg.broll_min_duration))
        cfg.broll_max_duration = max(3.0, float(cfg.broll_max_duration))
        return cfg

    def save(self, path: Path | None = None) -> None:
        target = path if path is not None else DEFAULT_CONFIG_PATH
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "ExtractionConfig":
        target = path if path is not None else DEFAULT_CONFIG_PATH
        if target.exists():
            try:
                raw = json.loads(target.read_text(encoding="utf-8"))
                return cls.from_dict(raw)
            except Exception:
                pass
        return cls()


def ensure_project_folders(cfg: ExtractionConfig | None = None) -> None:
    """Create the active project folders, including watched script and voiceover drop folders."""
    cfg = cfg or ExtractionConfig()
    cfg.input_path.mkdir(parents=True, exist_ok=True)
    cfg.reference_path.mkdir(parents=True, exist_ok=True)
    cfg.output_path.mkdir(parents=True, exist_ok=True)
    cfg.broll_output_path.mkdir(parents=True, exist_ok=True)
    (cfg.input_path / "scripts").mkdir(parents=True, exist_ok=True)
    (cfg.input_path / "voiceovers").mkdir(parents=True, exist_ok=True)
    (cfg.output_path / ".director" / "thumbs").mkdir(parents=True, exist_ok=True)
    (cfg.output_path / ".director" / "source_thumbs").mkdir(parents=True, exist_ok=True)
