"""Quality-first, 3-minute-cooldown Voiceover Timeline Arranger & Filmora Exporter.

Places extracted Solo + Lifestyle B-Roll clips onto punctuation-aligned narration beats:
1. Best / most visually appealing clips are chosen FIRST (strongest hook, highest sharpness & match).
2. Matches spoken script topics (cars, private jets, concerts, mansions, etc.) to matching B-roll via
   keyword intent + local CLIP similarity, defaulting to clean Solo Person shots for storytelling.
3. Enforces a 3-minute (180s) cooldown so clips from the same source video or same visual setup
   (e.g. same podcast chair) do not repeat close together.
4. Exports Filmora-ready numbered sequential clips (`001_00m00s_solo.mp4`, ...) trimmed to exact
   sentence/comma millisecond durations PLUS a synced `rough_cut_preview.mp4` with voiceover audio.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .broll_engine import BROLL_PRESETS, DISTRACTOR_PROMPTS, BrollEngine
from .config import ExtractionConfig, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from .extractor import load_manifest, resolve_record_file
from .video_utils import get_ffmpeg_path, probe_video
from .voiceover_engine import NarrationBeat

# Keyword banks mapping spoken script sentences to B-roll category keys
TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cars_and_jets": (
        "car", "cars", "supercar", "supercars", "ferrari", "lamborghini", "lambo",
        "porsche", "rolls royce", "rolls-royce", "bentley", "bugatti", "maybach",
        "dodge", "challenger", "charger", "chevelle", "impala", "camaro", "mustang",
        "muscle car", "lowrider", "convertible", "mclaren", "aston martin", "cadillac",
        "escalade", "range rover", "tesla", "cybertruck", "audi", "jeep", "trackhawk",
        "mercedes", "g-wagon", "g wagon", "gwagon", "bmw", "corvette", "hellcat",
        "garage", "driveway", "driving", "drove", "drive", "suv", "convoy", "wheels",
        "horsepower", "jet", "jets", "private jet", "gulfstream", "bombardier",
        "airplane", "plane", "aircraft", "runway", "tarmac", "hangar", "flight",
        "flying", "flew", "aviation", "pilot", "private plane", "charter",
    ),
    "concerts": (
        "concert", "concerts", "stage", "tour", "touring", "performing", "perform",
        "performance", "live show", "crowd", "festival", "arena", "stadium",
        "microphone", "rapping", "singing", "sang", "song", "songs", "album",
        "hit record", "music", "rapper", "artist", "headlining", "encore",
    ),
    "mansions": (
        "mansion", "mansions", "house", "houses", "home", "homes", "estate", "estates",
        "villa", "villas", "calabasas", "mountain house", "mountain home", "residence",
        "property", "real estate", "pool", "swimming pool", "infinity pool", "backyard",
        "penthouse", "compound", "living room", "acres", "square feet", "kitchen",
        "mansion tour", "crib", "pad", "beverly hills", "hollywood hills", "los angeles home",
    ),
    "bedrooms": (
        "bedroom", "bedrooms", "master bedroom", "master suite", "suite", "bed",
        "hotel room", "closet", "walk-in closet",
    ),
    "yachts": (
        "yacht", "yachts", "superyacht", "boat", "ocean", "marina", "sailing", "sea",
    ),
    "watches": (
        "watch", "watches", "rolex", "patek", "audemars", "richard mille",
        "chain", "chains", "jewelry", "diamond", "diamonds", "gold", "iced out",
    ),
}

# Primary high-signal words that receive extra weight during topic detection
_STRONG_TOPIC_WORDS: dict[str, set[str]] = {
    "mansions": {"mansion", "mansions", "estate", "villa", "penthouse", "compound", "calabasas", "house", "home", "real estate", "swimming pool"},
    "cars_and_jets": {"ferrari", "lamborghini", "lambo", "porsche", "rolls royce", "rolls-royce", "bentley", "bugatti", "maybach", "challenger", "charger", "chevelle", "impala", "corvette", "mustang", "camaro", "mclaren", "g-wagon", "g wagon", "private jet", "gulfstream", "supercar", "supercars", "muscle car"},
    "bedrooms": {"bedroom", "bedrooms", "master bedroom", "master suite"},
    "concerts": {"concert", "concerts", "stage", "rapping", "performing", "festival", "arena", "stadium"},
    "yachts": {"yacht", "yachts", "superyacht"},
    "watches": {"rolex", "patek", "audemars", "richard mille"},
}

# Specific car models, private jets & mansion rooms for exact entity recognition (filename + focused CLIP prompt)
# Tuple: (entity_key, display_label, parent_topic, aliases, clip_prompt_template)
SPECIFIC_ENTITIES: tuple[tuple[str, str, str, tuple[str, ...], str], ...] = (
    ("ferrari", "Ferrari", "cars_and_jets", ("ferrari", "488", "458", "sf90", "f8 tributo", "laferrari"), "a photo of a {color}Ferrari luxury sports car"),
    ("lamborghini", "Lamborghini", "cars_and_jets", ("lamborghini", "lambo", "aventador", "huracan", "urus"), "a photo of a {color}Lamborghini supercar"),
    ("porsche", "Porsche", "cars_and_jets", ("porsche", "911", "gt3", "taycan", "panamera", "cayenne"), "a photo of a {color}Porsche sports car"),
    ("dodge_challenger", "Dodge Challenger", "cars_and_jets", ("dodge challenger", "challenger", "hellcat", "srt demon"), "a photo of a {color}Dodge Challenger muscle car"),
    ("dodge_charger", "Dodge Charger", "cars_and_jets", ("dodge charger", "charger"), "a photo of a {color}Dodge Charger muscle car"),
    ("chevelle", "Chevy Chevelle", "cars_and_jets", ("chevy chevelle", "chevrolet chevelle", "chevelle"), "a photo of a {color}classic Chevrolet Chevelle muscle car"),
    ("impala", "Chevy Impala", "cars_and_jets", ("chevy impala", "chevrolet impala", "impala", "64 impala", "1964 impala", "lowrider"), "a photo of a {color}classic Chevrolet Impala lowrider car"),
    ("rolls_royce", "Rolls-Royce", "cars_and_jets", ("rolls royce", "rolls-royce", "phantom", "cullinan", "wraith", "ghost"), "a photo of a {color}Rolls Royce luxury car"),
    ("bentley", "Bentley", "cars_and_jets", ("bentley", "continental gt", "bentayga"), "a photo of a {color}Bentley luxury car"),
    ("bugatti", "Bugatti", "cars_and_jets", ("bugatti", "chiron", "veyron"), "a photo of a {color}Bugatti hypercar"),
    ("maybach", "Maybach", "cars_and_jets", ("maybach", "mercedes maybach"), "a photo of a {color}Mercedes Maybach luxury sedan"),
    ("g_wagon", "G-Wagon", "cars_and_jets", ("g-wagon", "g wagon", "gwagon", "g class", "g-class", "g63"), "a photo of a {color}Mercedes G-Wagon luxury SUV"),
    ("mercedes", "Mercedes-Benz", "cars_and_jets", ("mercedes-benz", "mercedes", "benz", "amg"), "a photo of a {color}Mercedes-Benz luxury car"),
    ("bmw", "BMW", "cars_and_jets", ("bmw", "bmw i8", "bmw m4", "bmw m5"), "a photo of a {color}BMW sports car"),
    ("corvette", "Corvette", "cars_and_jets", ("corvette", "chevy corvette", "stingray"), "a photo of a {color}Chevrolet Corvette sports car"),
    ("mustang", "Ford Mustang", "cars_and_jets", ("ford mustang", "mustang", "shelby"), "a photo of a {color}Ford Mustang muscle car"),
    ("camaro", "Chevy Camaro", "cars_and_jets", ("chevy camaro", "camaro"), "a photo of a {color}Chevrolet Camaro muscle car"),
    ("mclaren", "McLaren", "cars_and_jets", ("mclaren", "720s"), "a photo of a {color}McLaren supercar"),
    ("aston_martin", "Aston Martin", "cars_and_jets", ("aston martin", "db11", "vantage"), "a photo of a {color}Aston Martin sports car"),
    ("cadillac", "Cadillac", "cars_and_jets", ("cadillac escalade", "escalade", "cadillac"), "a photo of a {color}Cadillac Escalade luxury SUV"),
    ("range_rover", "Range Rover", "cars_and_jets", ("range rover", "land rover"), "a photo of a {color}Range Rover luxury SUV"),
    ("tesla", "Tesla", "cars_and_jets", ("tesla", "cybertruck", "model x", "model s"), "a photo of a {color}Tesla electric car"),
    ("audi", "Audi", "cars_and_jets", ("audi r8", "audi rs7", "audi"), "a photo of a {color}Audi sports car"),
    ("jeep", "Jeep", "cars_and_jets", ("jeep wrangler", "trackhawk", "jeep"), "a photo of a {color}Jeep SUV"),
    ("private_jet", "Private Jet", "cars_and_jets", ("private jet", "gulfstream", "bombardier", "private plane", "jet", "jets", "airplane", "aircraft", "runway", "tarmac", "hangar"), "exterior view of a white private jet airplane on an airport tarmac"),
    ("swimming_pool", "Mansion Pool", "mansions", ("swimming pool", "infinity pool", "pool", "backyard pool"), "a luxury mansion backyard swimming pool"),
    ("kitchen", "Mansion Kitchen", "mansions", ("chef kitchen", "modern kitchen", "kitchen"), "an opulent modern luxury mansion kitchen interior"),
    ("bedroom", "Master Bedroom", "bedrooms", ("master bedroom", "master suite", "bedroom", "bedrooms", "walk-in closet"), "a luxury mansion master bedroom interior with large bed"),
    ("home_studio", "Home Studio", "mansions", ("recording studio", "home studio", "music studio"), "a luxury home recording studio inside a mansion"),
    ("mansion_exterior", "Mansion", "mansions", ("calabasas", "mansion", "mansions", "estate", "villa", "penthouse", "compound", "house", "home", "real estate", "property"), "a massive luxury mansion house exterior with pool and modern architecture"),
)

_VEHICLE_COLORS: tuple[str, ...] = (
    "matte black", "yellow", "red", "black", "white", "blue", "green",
    "silver", "gold", "orange", "purple", "pink", "grey", "gray", "chrome",
)

# Map legacy category names cleanly
_LEGACY_CAT_MAP = {
    "cars": "cars_and_jets",
    "private_jets": "cars_and_jets",
}


@dataclass
class TimelineItem:
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    cut_boundary: str  # "period" | "comma" | "pause" | "paragraph" | "end"
    desired_topic: str  # "solo" or B-roll topic key
    clip_filename: str
    clip_category: str
    clip_category_label: str
    source_video: str
    clip_duration_sec: float
    quality_score: float
    thumb_url: str
    video_url: str
    match_reason: str
    cooldown_ok: bool = True
    cooldown_note: str = ""
    setup_cluster: int = -1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_category(cat: str) -> str:
    c = (cat or "solo").strip().lower()
    return _LEGACY_CAT_MAP.get(c, c)


def compute_clip_retention_score(clip: dict[str, Any]) -> float:
    """Rank clips by visual appeal & hook energy so best-looking clips appear first for retention."""
    q = float(clip.get("quality_score") or 50.0)
    sharp_norm = min(100.0, float(clip.get("avg_sharpness") or 60.0) / 1.4)
    cat = normalize_category(clip.get("category", "solo"))
    if cat == "concerts":
        # Live rapping / stage energy is the strongest viewer-retention opener
        cat_bonus = 14.0
    elif cat == "cars_and_jets":
        cat_bonus = 5.0
    elif cat in {"mansions", "yachts", "watches", "bedrooms"}:
        cat_bonus = 4.0
    elif cat == "solo" and float(clip.get("avg_face_pct") or 0.0) >= 5.0:
        cat_bonus = 3.5
    else:
        cat_bonus = 0.0
    sim_bonus = 3.0 * min(1.0, max(0.0, float(clip.get("avg_similarity") or 0.0)))
    return round(0.65 * q + 0.20 * sharp_norm + cat_bonus + sim_bonus, 2)


def _normalize_search_text(text: str) -> str:
    cleaned = re.sub(r"[_\-.]+", " ", (text or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return f" {cleaned} "


def _phrase_in_text(phrase: str, low_padded: str) -> bool:
    p = phrase.strip().lower()
    if not p:
        return False
    if " " in p or "-" in p:
        return p in low_padded or p.replace("-", " ") in low_padded
    return bool(re.search(rf"\b{re.escape(p)}\b", low_padded))


def detect_beat_topics(text: str, available_categories: set[str]) -> list[str]:
    """Identify B-roll visual topics explicitly mentioned in a spoken narration beat."""
    low = _normalize_search_text(text)
    matched: list[tuple[int, str]] = []

    for topic_key, keywords in TOPIC_KEYWORDS.items():
        if topic_key not in available_categories:
            continue
        strong = _STRONG_TOPIC_WORDS.get(topic_key, set())
        hits = 0
        for kw in keywords:
            if _phrase_in_text(kw, low):
                if kw in strong:
                    hits += 3
                elif " " in kw or "-" in kw:
                    hits += 2
                else:
                    hits += 1
        if hits > 0:
            matched.append((hits, topic_key))

    # Also match custom B-roll categories directly by their slug words
    for cat in available_categories:
        if cat in TOPIC_KEYWORDS or cat == "solo":
            continue
        phrase = cat.replace("_", " ").strip()
        if phrase and _phrase_in_text(phrase, low):
            matched.append((2, cat))

    matched.sort(key=lambda x: x[0], reverse=True)
    return [k for _, k in matched]


def extract_specific_entities(text: str) -> list[dict[str, Any]]:
    """Extract specific car models, private jets, or mansion rooms mentioned in text/filename."""
    low = _normalize_search_text(text)
    found: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    # Check if a color appears in the sentence (e.g. "yellow Dodge Challenger", "black Porsche")
    detected_color = ""
    for col in _VEHICLE_COLORS:
        if _phrase_in_text(col, low):
            detected_color = col + " "
            break

    for key, label, parent_topic, aliases, prompt_tpl in SPECIFIC_ENTITIES:
        if key in seen_keys:
            continue
        if any(_phrase_in_text(a, low) for a in aliases):
            color_str = detected_color if parent_topic == "cars_and_jets" and key != "private_jet" else ""
            is_specific_car = parent_topic == "cars_and_jets" and key != "private_jet"
            found.append(
                {
                    "key": key,
                    "label": label,
                    "topic": parent_topic,
                    "aliases": aliases,
                    "prompt": prompt_tpl.format(color=color_str).strip(),
                    "is_specific_car": is_specific_car,
                }
            )
            seen_keys.add(key)

    # Put specific car models first, then private jet, then mansion details
    found.sort(key=lambda e: (0 if e["is_specific_car"] else (1 if e["key"] != "mansion_exterior" else 2)))
    return found


def _text_matches_entity(haystack: str, entity: dict[str, Any]) -> bool:
    low = _normalize_search_text(haystack)
    return any(_phrase_in_text(a, low) for a in entity.get("aliases", ()))


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    """Read an image file reliably on Windows (handles Unicode paths & .webp/.png/.jpg)."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _encode_texts_safe(broll_engine: Optional[BrollEngine], texts: list[str]) -> Optional[np.ndarray]:
    if broll_engine is None or not texts:
        return None
    try:
        if hasattr(broll_engine, "encode_texts"):
            return broll_engine.encode_texts(texts)
        if getattr(broll_engine, "_model", None) is not None and hasattr(broll_engine, "_encode_texts"):
            return broll_engine._encode_texts(texts)
    except Exception:
        return None
    return None


def _image_tags_cache_path(cfg: Optional[ExtractionConfig]) -> Optional[Path]:
    if cfg is None:
        return None
    d = cfg.output_path / ".director"
    d.mkdir(parents=True, exist_ok=True)
    return d / "image_tags.json"


def _load_image_tags_cache(cfg: Optional[ExtractionConfig]) -> dict[str, Any]:
    p = _image_tags_cache_path(cfg)
    if p and p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {}


def _save_image_tags_cache(cfg: Optional[ExtractionConfig], cache: dict[str, Any]) -> None:
    p = _image_tags_cache_path(cfg)
    if p:
        try:
            p.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except Exception:
            pass


def classify_editor_image_assets(
    assets_dir: Optional[Path],
    *,
    cfg: Optional[ExtractionConfig] = None,
    broll_engine: Optional[BrollEngine] = None,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Load uploaded Editor Images and recognize their topic (mansions, cars, bedrooms, etc.) via filename + CLIP."""
    if not assets_dir or not assets_dir.exists():
        return [], {}

    all_topics = set(TOPIC_KEYWORDS.keys())
    cache = _load_image_tags_cache(cfg)
    cache_dirty = False

    images: list[dict[str, Any]] = []
    frames_to_encode: list[np.ndarray] = []
    frame_names: list[str] = []

    for p in sorted(assets_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        st = p.stat()
        ver = int(st.st_mtime_ns // 1_000_000)
        sig = f"{p.name}:{st.st_size}:{st.st_mtime_ns}"
        fn_topics = detect_beat_topics(p.stem, all_topics)
        fn_entities = extract_specific_entities(p.stem)

        detected_topic = fn_topics[0] if fn_topics else ""
        detected_label = ""
        if fn_entities:
            detected_label = fn_entities[0]["label"]
            if not detected_topic:
                detected_topic = fn_entities[0]["topic"]
        elif detected_topic and detected_topic in BROLL_PRESETS:
            detected_label = BROLL_PRESETS[detected_topic].label

        # Reuse cached CLIP tag if filename didn't already carry a topic
        cached_entry = cache.get(p.name)
        if not detected_topic and isinstance(cached_entry, dict) and cached_entry.get("sig") == sig:
            detected_topic = str(cached_entry.get("detected_topic") or "")
            detected_label = str(cached_entry.get("detected_label") or "")

        rec: dict[str, Any] = {
            "filename": p.name,
            "name": p.stem,
            "path": str(p),
            "url": f"/api/editor/assets/{p.name}?v={ver}",
            "thumb_url": f"/api/editor/assets/{p.name}?v={ver}",
            "sig": sig,
            "fn_topics": fn_topics,
            "fn_entities": [e["key"] for e in fn_entities],
            "detected_topic": detected_topic,
            "detected_label": detected_label,
            "clip_topic_scores": {},
        }
        images.append(rec)

        if broll_engine is not None:
            bgr = _imread_unicode(p)
            if bgr is not None:
                frames_to_encode.append(bgr)
                frame_names.append(p.name)

    img_emb_by_file: dict[str, np.ndarray] = {}
    if broll_engine is not None and frames_to_encode:
        try:
            vecs = broll_engine.encode_frames(frames_to_encode)
            for fname, vec in zip(frame_names, vecs):
                img_emb_by_file[fname] = vec
        except Exception:
            img_emb_by_file.clear()

    # Zero-shot CLIP visual classification for uploaded images (catches unnamed photos like download(2).jpg!)
    if broll_engine is not None and img_emb_by_file:
        preset_keys = ["mansions", "bedrooms", "cars_and_jets", "yachts", "watches", "concerts"]
        prompt_texts: list[str] = []
        prompt_slices: list[tuple[str, str, int, int]] = []
        for pk in preset_keys:
            preset = BROLL_PRESETS[pk]
            start_i = len(prompt_texts)
            prompt_texts.extend(preset.prompts)
            prompt_slices.append((pk, preset.label, start_i, len(prompt_texts)))

        dist_start = len(prompt_texts)
        prompt_texts.extend(DISTRACTOR_PROMPTS)
        prompt_texts.append("a close-up portrait photo of a single person face")
        dist_end = len(prompt_texts)

        all_pvecs = _encode_texts_safe(broll_engine, prompt_texts)
        if all_pvecs is not None and len(all_pvecs) == len(prompt_texts):
            dist_vecs = all_pvecs[dist_start:dist_end]
            for rec in images:
                vec = img_emb_by_file.get(rec["filename"])
                if vec is None:
                    continue
                dist_sim = float((vec @ dist_vecs.T).max()) if len(dist_vecs) > 0 else 0.0
                best_k = ""
                best_lbl = ""
                best_sim = -1.0
                topic_scores: dict[str, float] = {}
                for pk, lbl, s_i, e_i in prompt_slices:
                    pvecs = all_pvecs[s_i:e_i]
                    sim = float((vec @ pvecs.T).max())
                    topic_scores[pk] = round(sim, 4)
                    if sim > best_sim:
                        best_sim = sim
                        best_k = pk
                        best_lbl = lbl
                rec["clip_topic_scores"] = topic_scores
                rec["clip_distractor_score"] = round(dist_sim, 4)
                # Assign visual topic when image clearly depicts a mansion/car/room/etc.
                if best_k and best_sim >= 0.22 and (best_sim - dist_sim) >= 0.015:
                    if not rec["detected_topic"]:
                        rec["detected_topic"] = best_k
                        rec["detected_label"] = best_lbl
                    cache[rec["filename"]] = {
                        "sig": rec["sig"],
                        "detected_topic": rec["detected_topic"],
                        "detected_label": rec["detected_label"],
                        "clip_top_topic": best_k,
                        "clip_top_score": round(best_sim, 4),
                    }
                    cache_dirty = True

    if cache_dirty:
        _save_image_tags_cache(cfg, cache)

    return images, img_emb_by_file


def _cluster_clip_setups(
    clips: list[dict[str, Any]],
    cfg: ExtractionConfig,
    broll_engine: Optional[BrollEngine] = None,
    similarity_threshold: float = 0.86,
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """Assign each clip a visual-setup cluster ID (and cache thumbnail CLIP embeddings if available)."""
    cluster_by_file: dict[str, int] = {}
    emb_by_file: dict[str, np.ndarray] = {}
    thumbs_dir = cfg.output_path / ".director" / "thumbs"

    if broll_engine is not None:
        frames: list[np.ndarray] = []
        names: list[str] = []
        for c in clips:
            fname = c.get("filename", "")
            tname = c.get("thumbnail", "")
            tp = thumbs_dir / tname if tname else None
            if tp and tp.exists():
                img = _imread_unicode(tp)
                if img is not None:
                    frames.append(img)
                    names.append(fname)
        if frames:
            try:
                vecs = broll_engine.encode_frames(frames)
                for fname, vec in zip(names, vecs):
                    emb_by_file[fname] = vec
            except Exception:
                emb_by_file.clear()

    # Greedy cosine clustering on embeddings (same setup = same cluster ID -> enforces 3-min podcast gap!)
    centroids: list[np.ndarray] = []
    next_id = 0
    for c in clips:
        fname = c.get("filename", "")
        vec = emb_by_file.get(fname)
        if vec is not None:
            best_cid = -1
            best_sim = -1.0
            for cid, cen in enumerate(centroids):
                s = float(np.dot(vec, cen))
                if s > best_sim:
                    best_sim = s
                    best_cid = cid
            if best_cid >= 0 and best_sim >= similarity_threshold:
                cluster_by_file[fname] = best_cid
            else:
                cluster_by_file[fname] = next_id
                centroids.append(vec)
                next_id += 1
        else:
            # Deterministic fallback cluster per (source_video, category)
            key = f"{c.get('source_video', '')}::{normalize_category(c.get('category', 'solo'))}"
            cluster_by_file[fname] = abs(hash(key)) % 100000 + 10000

    return cluster_by_file, emb_by_file


def load_available_clips_for_arranger(cfg: ExtractionConfig) -> list[dict[str, Any]]:
    """Load all extracted Solo + B-Roll clips sorted best-looking / highest-retention first."""
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    known = {item.get("filename") for item in manifest}

    # Include any video files present in solo_clips/ or broll_clips/ not yet in manifest
    if cfg.output_path.exists():
        for p in sorted(cfg.output_path.iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.name not in known:
                dur = 0.0
                try:
                    dur = probe_video(p).duration
                except Exception:
                    pass
                manifest.append(
                    {
                        "clip_id": p.stem,
                        "filename": p.name,
                        "thumbnail": f"{p.stem}.jpg",
                        "source_video": p.stem,
                        "start_sec": 0.0,
                        "end_sec": dur,
                        "duration_sec": round(dur, 2),
                        "avg_similarity": 0.5,
                        "avg_face_pct": 5.0,
                        "avg_sharpness": 60.0,
                        "quality_score": 60.0,
                        "created_at": "",
                        "category": "solo",
                        "category_label": "Solo Person",
                        "output_root": "solo",
                        "relative_path": p.name,
                    }
                )
    if cfg.broll_output_path.exists():
        for p in sorted(cfg.broll_output_path.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.name not in known:
                rel = p.relative_to(cfg.broll_output_path).as_posix()
                cat = p.parent.name if p.parent != cfg.broll_output_path else "broll"
                dur = 0.0
                try:
                    dur = probe_video(p).duration
                except Exception:
                    pass
                manifest.append(
                    {
                        "clip_id": p.stem,
                        "filename": p.name,
                        "thumbnail": f"{p.stem}.jpg",
                        "source_video": p.stem,
                        "start_sec": 0.0,
                        "end_sec": dur,
                        "duration_sec": round(dur, 2),
                        "avg_similarity": 0.28,
                        "avg_face_pct": 0.0,
                        "avg_sharpness": 60.0,
                        "quality_score": 65.0,
                        "created_at": "",
                        "category": cat,
                        "category_label": cat.replace("_", " ").title(),
                        "output_root": "broll",
                        "relative_path": rel,
                    }
                )

    thumbs_dir = cfg.output_path / ".director" / "thumbs"
    enriched: list[dict[str, Any]] = []
    for item in manifest:
        fpath = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
        if not fpath.exists():
            continue
        c = dict(item)
        ver = int(fpath.stat().st_mtime_ns // 1_000_000)
        c["norm_category"] = normalize_category(c.get("category", "solo"))
        c["video_url"] = f"/api/clips/video/{c['filename']}?v={ver}"
        tname = c.get("thumbnail", "")
        tp = thumbs_dir / tname if tname else None
        if tp and tp.exists():
            tver = int(tp.stat().st_mtime_ns // 1_000_000)
            c["thumb_url"] = f"/api/clips/thumb/{tname}?v={tver}"
        else:
            c["thumb_url"] = ""
        # Ensure duration_sec is populated
        if float(c.get("duration_sec") or 0.0) <= 0.0:
            try:
                c["duration_sec"] = round(probe_video(fpath).duration, 2)
            except Exception:
                c["duration_sec"] = 4.0
        c["retention_score"] = compute_clip_retention_score(c)
        enriched.append(c)

    # Sort Media Bin cards from most visually appealing / high-energy first for retention!
    enriched.sort(
        key=lambda c: (
            float(c.get("retention_score") or 0.0),
            float(c.get("quality_score") or 0.0),
            float(c.get("avg_sharpness") or 0.0),
        ),
        reverse=True,
    )
    return enriched


def arrange_beats_multitrack(
    beats: list[NarrationBeat],
    clips: list[dict[str, Any]],
    cfg: ExtractionConfig,
    *,
    cooldown_sec: float = 180.0,
    broll_engine: Optional[BrollEngine] = None,
    assets_dir: Optional[Path] = None,
) -> tuple[list[TimelineItem], list[dict[str, Any]]]:
    """Assign V1 video clips + V2 matched image overlays (mansions, exact cars, etc.) to narration beats.

    Editorial rules enforced in priority order:
    1. Retention-first hook opening: high-energy rapping/concert shots + sharpest visuals lead the intro.
    2. Exact entity & topic matching: recognizes specific car models (Porsche, Ferrari, Dodge Challenger,
       Impala, Chevelle, etc.), private jets, and mansion/room images (via filename + local CLIP!).
    3. Uploaded Mansion / Room / Exact-Car Images are auto-placed onto V2 (overlay above V1) right on
       the sentences mentioning them.
    4. Strict 3-minute (cooldown_sec) gap before reusing the same source video OR same visual setup cluster.
    """
    if not beats or not clips:
        return [], []

    available_video_cats = {normalize_category(c.get("category", "solo")) for c in clips}
    cluster_by_file, emb_by_file = _cluster_clip_setups(clips, cfg, broll_engine=broll_engine)
    image_assets, img_emb_by_file = classify_editor_image_assets(
        assets_dir, cfg=cfg, broll_engine=broll_engine
    )
    available_image_topics = {
        img["detected_topic"] for img in image_assets if img.get("detected_topic")
    }
    # Always inspect ALL known topic banks + any custom video/image categories so mansions/cars are never ignored!
    detectable_topics = set(TOPIC_KEYWORDS.keys()) | available_video_cats | available_image_topics

    beat_topics_list: list[list[str]] = []
    beat_entities_list: list[list[dict[str, Any]]] = []
    for beat in beats:
        beat_topics_list.append(detect_beat_topics(beat.text, detectable_topics))
        beat_entities_list.append(extract_specific_entities(beat.text))

    # Single fast batch CLIP text encoding for beat texts, focused car/mansion entity prompts & car/jet anchors
    has_clip_embs = bool(broll_engine is not None and (emb_by_file or img_emb_by_file))
    beat_text_vecs: Optional[np.ndarray] = None
    entity_prompt_vecs: dict[str, np.ndarray] = {}
    car_anchor_vec: Optional[np.ndarray] = None
    jet_anchor_vec: Optional[np.ndarray] = None
    mansion_anchor_vec: Optional[np.ndarray] = None

    if has_clip_embs:
        unique_prompts: list[str] = []
        seen_p: set[str] = set()
        for ents in beat_entities_list:
            for e in ents:
                pr = e["prompt"]
                if pr not in seen_p:
                    seen_p.add(pr)
                    unique_prompts.append(pr)

        anchor_prompts = [
            "a luxury sports car or classic muscle car driving on the road",
            "exterior view of a white private jet airplane parked on an airport tarmac",
            "a massive luxury mansion house exterior with swimming pool",
        ]
        batch_texts = [b.text[:180] for b in beats] + unique_prompts + anchor_prompts
        encoded = _encode_texts_safe(broll_engine, batch_texts)
        if encoded is not None and len(encoded) == len(batch_texts):
            n_b = len(beats)
            n_u = len(unique_prompts)
            beat_text_vecs = encoded[:n_b]
            for pr, vec in zip(unique_prompts, encoded[n_b : n_b + n_u]):
                entity_prompt_vecs[pr] = vec
            car_anchor_vec = encoded[n_b + n_u]
            jet_anchor_vec = encoded[n_b + n_u + 1]
            mansion_anchor_vec = encoded[n_b + n_u + 2]

    # Compute absolute visual appeal score [0..1] (avoids min-max distortion when all clips are high quality!)
    visual_appeal: dict[str, float] = {}
    for c in clips:
        fname = c["filename"]
        q_abs = min(1.0, max(0.0, (float(c.get("quality_score") or 50.0) - 40.0) / 60.0))
        sharp_norm = min(1.0, float(c.get("avg_sharpness") or 60.0) / 160.0)
        visual_appeal[fname] = 0.75 * q_abs + 0.25 * sharp_norm

    used_clips: set[str] = set()
    last_source_used: dict[str, float] = {}  # source_video -> timeline start_sec
    last_setup_used: dict[int, float] = {}   # setup_cluster -> timeline start_sec
    last_clip_used: dict[str, float] = {}    # filename -> timeline start_sec
    prev_source = ""
    prev_setup = -999

    used_images: set[str] = set()
    last_image_used: dict[str, float] = {}

    timeline: list[TimelineItem] = []
    v2_overlays: list[dict[str, Any]] = []

    for b_idx, beat in enumerate(beats):
        all_beat_topics = beat_topics_list[b_idx]
        video_topics = [t for t in all_beat_topics if t in available_video_cats]
        desired_topic = all_beat_topics[0] if all_beat_topics else "solo"
        video_desired_topic = video_topics[0] if video_topics else "solo"

        entities = beat_entities_list[b_idx]
        specific_car_entities = [e for e in entities if e["is_specific_car"]]
        mentions_jet = any(e["key"] == "private_jet" for e in entities)
        mentions_car_not_jet = (
            bool(specific_car_entities)
            or ("cars_and_jets" in all_beat_topics and not mentions_jet)
        )
        primary_entity = entities[0] if entities else None
        primary_entity_vec = (
            entity_prompt_vecs.get(primary_entity["prompt"]) if primary_entity else None
        )
        text_vec = beat_text_vecs[b_idx] if (beat_text_vecs is not None and b_idx < len(beat_text_vecs)) else None

        # Opening hook beats (first ~20s / first 4 beats): prioritize rapping/stage energy + best visuals!
        is_hook = b_idx < 4 and beat.start_sec < 20.0
        appeal_weight = 0.55 if is_hook else 0.42
        sem_weight = 0.30 if (specific_car_entities or primary_entity_vec is not None) else 0.12

        def _clip_entity_score(c: dict[str, Any]) -> tuple[float, str]:
            """Measure how closely a video clip matches a specific car model / jet / entity."""
            fname = c["filename"]
            haystack = f"{fname} {c.get('source_video', '')}"
            best_bonus = 0.0
            matched_lbl = ""

            # 1) Exact filename / source-video match (e.g. "dodge_challenger" or "porsche" in filename)
            for ent in entities:
                if _text_matches_entity(haystack, ent):
                    if ent["is_specific_car"]:
                        if 0.48 > best_bonus:
                            best_bonus = 0.48
                            matched_lbl = ent["label"]
                    elif ent["key"] == "private_jet":
                        if 0.36 > best_bonus:
                            best_bonus = 0.36
                            matched_lbl = ent["label"]
                    else:
                        if 0.25 > best_bonus:
                            best_bonus = 0.25
                            matched_lbl = ent["label"]

            # 2) Car vs Jet disambiguation inside cars_and_jets (avoid showing a jet on a car line!)
            cat = normalize_category(c.get("category", "solo"))
            if cat == "cars_and_jets":
                low_h = _normalize_search_text(haystack)
                looks_jet_name = any(w in low_h for w in (" jet ", " gulfstream ", " airplane ", " plane ", " runway ", " tarmac "))
                looks_car_name = any(w in low_h for w in (" car ", " cars ", " lambo ", " ferrari ", " porsche ", " challenger ", " impala ", " chevelle ", " rolls ", " bentley ", " bugatti ", " mustang ", " camaro ", " corvette "))

                if mentions_car_not_jet and not mentions_jet:
                    if looks_jet_name and not looks_car_name:
                        best_bonus -= 0.26
                    elif fname in emb_by_file and car_anchor_vec is not None and jet_anchor_vec is not None:
                        c_sim = float(np.dot(car_anchor_vec, emb_by_file[fname]))
                        j_sim = float(np.dot(jet_anchor_vec, emb_by_file[fname]))
                        if j_sim > c_sim + 0.025:
                            best_bonus -= 0.24
                elif mentions_jet and not specific_car_entities:
                    if looks_car_name and not looks_jet_name:
                        best_bonus -= 0.24
                    elif fname in emb_by_file and car_anchor_vec is not None and jet_anchor_vec is not None:
                        c_sim = float(np.dot(car_anchor_vec, emb_by_file[fname]))
                        j_sim = float(np.dot(jet_anchor_vec, emb_by_file[fname]))
                        if c_sim > j_sim + 0.025:
                            best_bonus -= 0.24

            return best_bonus, matched_lbl

        def _score_candidate(c: dict[str, Any]) -> float:
            fname = c["filename"]
            cat = normalize_category(c.get("category", "solo"))
            clip_dur = float(c.get("duration_sec") or 4.0)

            # 1) Visual appeal (First rule: choose the best, most visually appealing first!)
            appeal = visual_appeal.get(fname, 0.5)

            # 2) Topic alignment + Hook rapping/stage energy boost for opening retention!
            if video_desired_topic != "solo":
                if cat == video_desired_topic:
                    topic_score = 1.0
                elif cat in video_topics:
                    topic_score = 0.80
                elif cat == "solo":
                    topic_score = 0.35
                else:
                    topic_score = 0.15
            elif is_hook:
                # Opening hook (first ~20s): high-energy rapping/stage clips & crisp person shots lead!
                if cat == "concerts":
                    topic_score = 1.18
                elif cat == "solo":
                    topic_score = 0.96
                else:
                    topic_score = 0.25
            else:
                # Storytelling / biography line -> strongly prefer clean Solo Person shots
                topic_score = 1.0 if cat == "solo" else 0.40

            # 3) Duration fit (prefer clips that naturally cover the beat length)
            if clip_dur >= beat.duration_sec:
                excess = clip_dur - beat.duration_sec
                dur_score = max(0.75, 1.0 - excess * 0.04)
            else:
                ratio = clip_dur / max(0.5, beat.duration_sec)
                dur_score = max(0.0, ratio * 0.70)

            # 4) CLIP semantic similarity (focused car/entity prompt when mentioned, else beat text!)
            sem_score = 0.0
            if fname in emb_by_file:
                clip_vec = emb_by_file[fname]
                if primary_entity_vec is not None and (
                    cat == video_desired_topic or cat == primary_entity["topic"]
                ):
                    raw_sim = float(np.dot(primary_entity_vec, clip_vec))
                    sem_score = min(1.0, max(0.0, (raw_sim - 0.18) / 0.16))
                elif text_vec is not None:
                    raw_sim = float(np.dot(text_vec, clip_vec))
                    sem_score = min(1.0, max(0.0, (raw_sim - 0.15) / 0.18))

            # 5) Specific car model / jet filename & disambiguation bonus
            entity_bonus, _ = _clip_entity_score(c)

            return (
                appeal_weight * appeal
                + 0.36 * topic_score
                + 0.14 * dur_score
                + sem_weight * sem_score
                + entity_bonus
            )

        def _passes_cooldown(c: dict[str, Any], req_gap: float) -> bool:
            src = str(c.get("source_video") or c["filename"])
            cid = cluster_by_file.get(c["filename"], -1)
            if src in last_source_used and (beat.start_sec - last_source_used[src]) < req_gap:
                return False
            if cid >= 0 and cid in last_setup_used and (beat.start_sec - last_setup_used[cid]) < req_gap:
                return False
            return True

        # Tiered selection: ALWAYS enforce strict 3-min cooldown + unused clips first!
        chosen: Optional[dict[str, Any]] = None
        cooldown_ok = True
        cooldown_note = ""

        # Tier 1: Unused clip passing full cooldown_sec (e.g. 180s = 3 minutes)
        tier1 = [c for c in clips if c["filename"] not in used_clips and _passes_cooldown(c, cooldown_sec)]
        if tier1:
            chosen = max(tier1, key=_score_candidate)
        else:
            # Tier 2: Unused clip avoiding immediate back-to-back source/setup (maximize time since same source)
            unused = [c for c in clips if c["filename"] not in used_clips]
            non_adj_unused = [
                c for c in unused
                if str(c.get("source_video") or c["filename"]) != prev_source
                and cluster_by_file.get(c["filename"], -1) != prev_setup
            ]
            pool2 = non_adj_unused or unused
            if pool2:
                def _tier2_key(c: dict[str, Any]) -> tuple[float, float]:
                    src = str(c.get("source_video") or c["filename"])
                    gap = beat.start_sec - last_source_used.get(src, -1e6)
                    return (min(gap, cooldown_sec) / max(1.0, cooldown_sec) * 0.6 + _score_candidate(c), gap)

                chosen = max(pool2, key=_tier2_key)
                src = str(chosen.get("source_video") or chosen["filename"])
                gap_s = beat.start_sec - last_source_used.get(src, -1e6)
                if gap_s < cooldown_sec:
                    cooldown_ok = False
                    cooldown_note = f"Same source reused after {int(round(gap_s))}s (< {int(cooldown_sec)}s pool limit)"
            else:
                # Tier 3: Clip pool exhausted -> pick least-recently-used clip avoiding back-to-back repeats
                non_adj_all = [
                    c for c in clips
                    if str(c.get("source_video") or c["filename"]) != prev_source
                ]
                pool3 = non_adj_all or clips
                chosen = max(
                    pool3,
                    key=lambda c: (
                        beat.start_sec - last_clip_used.get(c["filename"], -1e6),
                        _score_candidate(c),
                    ),
                )
                cooldown_ok = False
                cooldown_note = "Clip pool exhausted — reused least-recently-used clip"

        assert chosen is not None
        fname = chosen["filename"]
        src = str(chosen.get("source_video") or fname)
        cid = cluster_by_file.get(fname, -1)
        cat = normalize_category(chosen.get("category", "solo"))

        used_clips.add(fname)
        last_source_used[src] = beat.start_sec
        if cid >= 0:
            last_setup_used[cid] = beat.start_sec
        last_clip_used[fname] = beat.start_sec
        prev_source = src
        prev_setup = cid

        v1_entity_bonus, v1_matched_entity_lbl = _clip_entity_score(chosen)
        v1_entity_clip_sim = (
            float(np.dot(primary_entity_vec, emb_by_file[fname]))
            if (primary_entity_vec is not None and fname in emb_by_file)
            else 0.0
        )

        if v1_matched_entity_lbl and cat == video_desired_topic:
            reason = f"Matched {v1_matched_entity_lbl} · Q {round(float(chosen.get('quality_score') or 0))}"
        elif video_desired_topic != "solo" and cat == video_desired_topic:
            if specific_car_entities and v1_entity_clip_sim >= 0.24:
                reason = f"Matched {specific_car_entities[0]['label']} (AI visual) · Q {round(float(chosen.get('quality_score') or 0))}"
            else:
                reason = f"Matched topic ({chosen.get('category_label', cat)}) · Q {round(float(chosen.get('quality_score') or 0))}"
        elif is_hook and cat == "concerts":
            reason = f"Hook rapping/stage energy · Q {round(float(chosen.get('quality_score') or 0))}"
        elif is_hook:
            reason = f"Hook best visual · Q {round(float(chosen.get('quality_score') or 0))}"
        else:
            reason = f"Best available · Q {round(float(chosen.get('quality_score') or 0))}"

        # --- V2 Overlay Matching for Uploaded Images (Mansions, Rooms, Specific Cars, etc.) ---
        v1_matched_topic = desired_topic != "solo" and cat == desired_topic
        v1_matched_specific = bool(v1_matched_entity_lbl) or (
            v1_matched_topic and bool(specific_car_entities) and v1_entity_clip_sim >= 0.27
        )

        visual_overlay_topics = {"mansions", "bedrooms", "yachts", "watches", "cars_and_jets"}
        should_check_images = bool(
            image_assets
            and (
                desired_topic in visual_overlay_topics
                or any(t in visual_overlay_topics for t in all_beat_topics)
                or bool(entities)
            )
        )

        if should_check_images:
            best_img: Optional[dict[str, Any]] = None
            best_img_score = 0.0
            best_img_specific = False
            best_img_label = ""
            best_img_clip_sim = 0.0

            # Mansion/bedroom cross-affinity (bedroom photo works on mansion beat if no exterior left, and vice versa)
            target_img_topics = set(all_beat_topics)
            if "bedrooms" in target_img_topics:
                target_img_topics.add("mansions")

            for img in image_assets:
                iname = img["filename"]
                # Respect image cooldown so the same photo doesn't pop up back-to-back
                last_t = last_image_used.get(iname, -1e6)
                if (beat.start_sec - last_t) < min(cooldown_sec, 45.0):
                    continue

                score = 0.0
                matched_specific_img = False
                lbl = img.get("detected_label") or ""
                img_clip_sim = 0.0

                # 1) Exact entity match in image filename (e.g. "dodge_challenger.jpg", "calabasas_mansion.png")
                for ent in entities:
                    if _text_matches_entity(img["name"], ent):
                        if ent["is_specific_car"]:
                            score += 0.72
                            matched_specific_img = True
                            lbl = ent["label"]
                        elif ent["topic"] in {"mansions", "bedrooms"}:
                            score += 0.62
                            matched_specific_img = True
                            lbl = ent["label"]
                        else:
                            score += 0.55
                            matched_specific_img = True
                            lbl = ent["label"]
                        break

                # 2) Topic match via filename or zero-shot CLIP classification
                img_topic = img.get("detected_topic") or ""
                if img_topic and img_topic in target_img_topics:
                    score += 0.42 if img_topic == desired_topic else 0.30
                    if not lbl:
                        lbl = (
                            BROLL_PRESETS[img_topic].label
                            if img_topic in BROLL_PRESETS
                            else img_topic.replace("_", " ").title()
                        )

                # 3) Focused CLIP entity / mansion / car visual similarity for generically named photos!
                img_vec = img_emb_by_file.get(iname)
                if img_vec is not None:
                    dist_sim = float(img.get("clip_distractor_score") or 0.0)
                    if primary_entity_vec is not None:
                        sim = float(np.dot(primary_entity_vec, img_vec))
                        img_clip_sim = sim
                        if sim >= 0.24 and (sim - dist_sim) >= 0.015:
                            score += 0.55 * min(1.0, max(0.0, (sim - 0.20) / 0.14))
                            if primary_entity and primary_entity["is_specific_car"] and sim >= 0.26:
                                matched_specific_img = True
                                lbl = primary_entity["label"]
                            elif not lbl and primary_entity:
                                lbl = primary_entity["label"]
                    elif "mansions" in target_img_topics and mansion_anchor_vec is not None:
                        sim = float(np.dot(mansion_anchor_vec, img_vec))
                        img_clip_sim = sim
                        if sim >= 0.22 and (sim - dist_sim) >= 0.015:
                            score += 0.48 * min(1.0, max(0.0, (sim - 0.19) / 0.14))
                            if not lbl:
                                lbl = "Mansion"

                # Must have a real match before adding diversity bonus
                if score < 0.35:
                    continue

                # Strongly prefer unused images so multiple mansion/car photos rotate cleanly!
                if iname not in used_images:
                    score += 0.18

                if score > best_img_score:
                    best_img_score = score
                    best_img = img
                    best_img_specific = matched_specific_img
                    best_img_label = lbl or "Image"
                    best_img_clip_sim = img_clip_sim

            # Place image overlay on V2 if:
            # - V1 did NOT already match this beat's visual topic (e.g. Mansion beat with no mansion video clips), OR
            # - Beat named a specific car/mansion entity AND the uploaded image matches that exact entity better than V1!
            should_place_v2 = False
            if best_img is not None:
                if not v1_matched_topic:
                    should_place_v2 = True
                elif best_img_specific and not v1_matched_specific:
                    should_place_v2 = True
                elif (
                    specific_car_entities
                    and best_img_clip_sim >= 0.27
                    and best_img_clip_sim > v1_entity_clip_sim + 0.03
                    and not v1_matched_entity_lbl
                ):
                    should_place_v2 = True

            if should_place_v2 and best_img is not None:
                used_images.add(best_img["filename"])
                last_image_used[best_img["filename"]] = beat.start_sec
                v2_overlays.append(
                    {
                        "id": f"v2_auto_{beat.index}_{int(beat.start_sec * 1000)}",
                        "index": beat.index,
                        "clip_filename": best_img["filename"],
                        "filename": best_img["filename"],
                        "media_kind": "image",
                        "clip_category": "image",
                        "clip_category_label": f"{best_img_label} Image",
                        "source_video": best_img["name"],
                        "video_url": best_img["url"],
                        "thumb_url": best_img["url"],
                        "start_sec": round(beat.start_sec, 3),
                        "end_sec": round(beat.end_sec, 3),
                        "duration_sec": round(beat.duration_sec, 3),
                        "clip_duration_sec": round(beat.duration_sec, 3),
                        "in_sec": 0.0,
                        "out_sec": round(beat.duration_sec, 3),
                        "text": beat.text,
                        "desired_topic": desired_topic,
                        "match_reason": f"Auto-matched {best_img_label} image",
                        "auto_placed": True,
                    }
                )
                reason = f"{reason} + V2 {best_img_label} Image"

        timeline.append(
            TimelineItem(
                index=beat.index,
                start_sec=beat.start_sec,
                end_sec=beat.end_sec,
                duration_sec=beat.duration_sec,
                text=beat.text,
                cut_boundary=beat.cut_boundary,
                desired_topic=desired_topic,
                clip_filename=fname,
                clip_category=cat,
                clip_category_label=str(chosen.get("category_label") or ("Solo Person" if cat == "solo" else cat)),
                source_video=src,
                clip_duration_sec=float(chosen.get("duration_sec") or 0.0),
                quality_score=float(chosen.get("quality_score") or 0.0),
                thumb_url=str(chosen.get("thumb_url") or ""),
                video_url=str(chosen.get("video_url") or ""),
                match_reason=reason,
                cooldown_ok=cooldown_ok,
                cooldown_note=cooldown_note,
                setup_cluster=cid,
            )
        )

    return timeline, v2_overlays


def arrange_beats_to_clips(
    beats: list[NarrationBeat],
    clips: list[dict[str, Any]],
    cfg: ExtractionConfig,
    *,
    cooldown_sec: float = 180.0,
    broll_engine: Optional[BrollEngine] = None,
) -> list[TimelineItem]:
    """Assign the best visually appealing clip to each narration beat respecting topic & 3-min cooldown."""
    v1_items, _ = arrange_beats_multitrack(
        beats,
        clips,
        cfg,
        cooldown_sec=cooldown_sec,
        broll_engine=broll_engine,
        assets_dir=None,
    )
    return v1_items


def _timeline_store_path(cfg: ExtractionConfig) -> Path:
    meta_dir = cfg.output_path / ".director"
    meta_dir.mkdir(parents=True, exist_ok=True)
    return meta_dir / "timeline.json"


def save_timeline_project(cfg: ExtractionConfig, data: dict[str, Any]) -> None:
    path = _timeline_store_path(cfg)
    payload = dict(data)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_timeline_project(cfg: ExtractionConfig) -> dict[str, Any]:
    path = _timeline_store_path(cfg)
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {
        "script_text": "",
        "voiceover_filename": "",
        "voiceover_duration": 0.0,
        "target_long_split_sec": 4.2,
        "cooldown_sec": 180.0,
        "items": [],
        "last_export_dir": "",
        "preview_filename": "",
    }


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}m{s % 60:02d}s"


def export_filmora_timeline(
    cfg: ExtractionConfig,
    items: list[dict[str, Any]],
    *,
    voiceover_path: Optional[Path] = None,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict[str, Any]:
    """Export Filmora-ready numbered sequential clips + synced rough_cut_preview.mp4.

    All clips land inside `<project_folder>/rough_cut_clips/`:
    - `001_00m00s_solo.mp4`, `002_00m04s_cars_and_jets.mp4`, ... (exact millisecond beat durations!)
    - `voiceover.<ext>` (copy of the voiceover right beside the clips for 1-drag Filmora import)
    - `rough_cut_preview.mp4` (stitched preview with voiceover audio synced underneath)
    """
    if not items:
        raise ValueError("Timeline has no clips to export. Run Auto-Arrange first.")

    ffmpeg = get_ffmpeg_path()
    export_dir = cfg.input_path / "rough_cut_clips"
    export_dir.mkdir(parents=True, exist_ok=True)

    # Clean previous exported numbered clips so Filmora folder stays spotless
    for old in export_dir.iterdir():
        if old.is_file() and (old.suffix.lower() == ".mp4" or old.name == "concat_list.txt"):
            old.unlink(missing_ok=True)

    exported_files: list[Path] = []
    total = len(items)

    for idx, item in enumerate(items, start=1):
        fname = str(item.get("clip_filename") or "")
        target_dur = max(0.3, float(item.get("duration_sec") or 3.0))
        cat = normalize_category(str(item.get("clip_category") or "solo"))
        start_t = float(item.get("start_sec") or 0.0)

        # Resolve source clip file from solo_clips/ or broll_clips/
        clip_path = cfg.output_path / fname
        if not clip_path.exists() and cfg.broll_output_path.exists():
            matches = list(cfg.broll_output_path.rglob(fname))
            if matches:
                clip_path = matches[0]
        if not clip_path.exists():
            raise FileNotFoundError(f"Clip missing on disk: {fname}")

        src_dur = float(item.get("clip_duration_sec") or 0.0)
        if src_dur <= 0.0:
            try:
                src_dur = probe_video(clip_path).duration
            except Exception:
                src_dur = target_dur

        out_name = f"{idx:03d}_{_fmt_mmss(start_t)}_{cat}.mp4"
        out_path = export_dir / out_name

        # Scale & center-crop cleanly to consistent 16:9 HD for seamless Filmora Track 1 & concat
        vf_parts = [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
            f"fps={fps}",
        ]

        cmd = [ffmpeg, "-y", "-loglevel", "error"]
        if src_dur >= target_dur:
            # Take clean centered span of the clip
            trim_start = max(0.0, (src_dur - target_dur) * 0.25)
            cmd.extend(["-ss", f"{trim_start:.3f}", "-i", str(clip_path), "-t", f"{target_dur:.3f}"])
        else:
            # Smoothly fit slightly shorter clip via gentle slow-mo (capped at 0.72x; loops smoothly if way shorter)
            speed_factor = target_dur / max(0.25, src_dur)
            if speed_factor <= 1.40:
                vf_parts.insert(0, f"setpts={speed_factor:.5f}*PTS")
                cmd.extend(["-i", str(clip_path), "-t", f"{target_dur:.3f}"])
            else:
                cmd.extend(["-stream_loop", "-1", "-i", str(clip_path), "-t", f"{target_dur:.3f}"])

        cmd.extend(
            [
                "-vf",
                ",".join(vf_parts),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                cfg.preset,
                "-crf",
                str(cfg.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )
        subprocess.run(cmd, check=True)
        exported_files.append(out_path)
        if progress_cb:
            progress_cb(idx, total, out_name)

    # Copy voiceover audio right alongside the Filmora numbered clips for easy 1-folder import
    copied_vo_name = ""
    if voiceover_path and voiceover_path.exists():
        copied_vo_name = f"000_VOICEOVER{voiceover_path.suffix.lower()}"
        shutil.copy2(voiceover_path, export_dir / copied_vo_name)

    # Stitch full synced rough_cut_preview.mp4 (fast stream-copy video concat + voiceover audio)
    concat_file = export_dir / "concat_list.txt"
    concat_lines = [f"file '{p.name}'" for p in exported_files]
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    preview_path = export_dir / "rough_cut_preview.mp4"
    stitch_cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
    ]
    if voiceover_path and voiceover_path.exists():
        stitch_cmd.extend(
            [
                "-i",
                str(voiceover_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(preview_path),
            ]
        )
    else:
        stitch_cmd.extend(["-c:v", "copy", "-an", "-movflags", "+faststart", str(preview_path)])

    subprocess.run(stitch_cmd, check=True)
    concat_file.unlink(missing_ok=True)

    return {
        "export_dir": str(export_dir),
        "clip_count": len(exported_files),
        "clips": [p.name for p in exported_files],
        "voiceover_copy": copied_vo_name,
        "preview_filename": preview_path.name,
        "preview_url": f"/api/editor/preview?v={int(preview_path.stat().st_mtime_ns // 1_000_000)}",
    }
