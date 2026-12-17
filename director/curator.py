"""Visual scene-setup clustering & quality curation for extracted clips.

Groups clips that share the same visual setup (e.g. repeated cuts to the same
sit-down podcast chair/background) using local CLIP embeddings, keeping only the
top-N highest-quality clips per repeated setup while preserving all distinct scenes
in multi-scene lifestyle videos.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .broll_engine import BrollEngine
from .config import ExtractionConfig
from .extractor import load_manifest, resolve_record_file, save_manifest
from .face_engine import imread_unicode
from .video_utils import is_still_image_clip


@dataclass
class CurationResult:
    total_before: int
    kept: int
    removed: int
    setups_found: int
    per_category: dict[str, dict[str, int]]
    still_images_removed: int = 0

    def to_dict(self) -> dict:
        return {
            "total_before": self.total_before,
            "kept": self.kept,
            "removed": self.removed,
            "setups_found": self.setups_found,
            "still_images_removed": self.still_images_removed,
            "per_category": self.per_category,
        }


def _load_clip_representative_frame(item: dict, cfg: ExtractionConfig) -> Optional[np.ndarray]:
    """Load the clip's cached thumbnail (fast) or fall back to its middle video frame."""
    thumb = item.get("thumbnail", "")
    if thumb:
        tp = cfg.output_path / ".director" / "thumbs" / thumb
        if tp.exists():
            img = imread_unicode(tp)
            if img is not None:
                return img

    vid_path = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
    if not vid_path.exists():
        return None
    cap = cv2.VideoCapture(str(vid_path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ret, frame = cap.read()
        return frame if ret and frame is not None else None
    finally:
        cap.release()


def _apply_content_labels(
    items: list[dict],
    positions: list[int],
    image_embeddings: np.ndarray,
    engine: BrollEngine,
) -> int:
    labels = engine.classify_content_embeddings(image_embeddings)
    labeled = 0
    for pos, result in zip(positions, labels):
        if result is None:
            continue
        item = items[pos]
        item["category"] = str(result["key"])
        item["category_label"] = str(result["label"])
        item["ai_category"] = str(result["key"])
        item["ai_category_confidence"] = round(float(result["score"]), 4)
        labeled += 1
    return labeled


def label_project_clips(
    cfg: ExtractionConfig,
    broll_engine: Optional[BrollEngine] = None,
) -> dict[str, object]:
    """Add confident visual group labels to existing clip metadata without moving files."""
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    if not manifest:
        return {"total": 0, "labeled": 0, "groups": {}}

    engine = broll_engine or BrollEngine(
        model_name=cfg.broll_model, pretrained=cfg.broll_pretrained
    )
    labeled = 0
    for start in range(0, len(manifest), 32):
        batch_frames: list[np.ndarray] = []
        batch_positions: list[int] = []
        for idx in range(start, min(start + 32, len(manifest))):
            frame = _load_clip_representative_frame(manifest[idx], cfg)
            if frame is not None:
                batch_frames.append(frame)
                batch_positions.append(idx)
        if not batch_frames:
            continue
        vectors = engine.encode_frames(batch_frames)
        labeled += _apply_content_labels(manifest, batch_positions, vectors, engine)

    save_manifest(cfg.output_path, manifest)
    groups: dict[str, int] = defaultdict(int)
    for item in manifest:
        if item.get("ai_category"):
            groups[str(item["category_label"])] += 1
    return {"total": len(manifest), "labeled": labeled, "groups": dict(groups)}


def _cap_best_per_source_video(
    kept_pairs: list[tuple[int, dict, Optional[np.ndarray]]],
    max_per_source: int,
) -> set[int]:
    """From each source video (podcast, walking vlog, tour, etc.), keep at most `max_per_source`
    highest-quality & most visually diverse clips so no single video floods your library."""
    if max_per_source <= 0:
        return {idx for idx, _, _ in kept_pairs}

    by_source: dict[str, list[tuple[int, dict, Optional[np.ndarray]]]] = defaultdict(list)
    no_source_ids: set[int] = set()
    for pair in kept_pairs:
        src = str(pair[1].get("source_video") or "").strip()
        if not src or src == "unknown":
            no_source_ids.add(pair[0])
        else:
            by_source[src].append(pair)

    surviving: set[int] = set(no_source_ids)

    for _src, group in by_source.items():
        if len(group) <= max_per_source:
            for idx, _, _ in group:
                surviving.add(idx)
            continue

        # Sort highest visual quality first
        ordered = sorted(
            group,
            key=lambda p: (
                float(p[1].get("quality_score", 0.0)),
                float(p[1].get("avg_sharpness", 0.0)),
                float(p[1].get("avg_similarity", 0.0)),
            ),
            reverse=True,
        )
        max_q = max((float(p[1].get("quality_score", 50.0)) for p in ordered), default=100.0)
        min_q = min((float(p[1].get("quality_score", 50.0)) for p in ordered), default=0.0)
        q_span = max(1.0, max_q - min_q)

        # Pick #1 = absolute best clip from this source video
        chosen: list[tuple[int, dict, Optional[np.ndarray]]] = [ordered[0]]
        remaining = ordered[1:]

        # Pick #2..#max_per_source balancing highest quality + visual/temporal diversity
        while len(chosen) < max_per_source and remaining:
            best_pos = 0
            best_score = -1e9
            for pos, cand in enumerate(remaining):
                q_norm = (float(cand[1].get("quality_score", 50.0)) - min_q) / q_span
                vec = cand[2]
                if vec is not None:
                    sims = [float(np.dot(vec, ch[2])) for ch in chosen if ch[2] is not None]
                    max_sim = max(sims) if sims else 0.0
                    vis_diversity = max(0.0, 1.0 - max_sim)
                else:
                    vis_diversity = 0.5

                # Also reward clips spaced apart in time within the source video (e.g. different walking moments)
                c_t = float(cand[1].get("start_sec", 0.0))
                min_dt = min(abs(c_t - float(ch[1].get("start_sec", 0.0))) for ch in chosen)
                time_diversity = min(1.0, min_dt / 30.0)

                score = 0.62 * q_norm + 0.26 * vis_diversity + 0.12 * time_diversity
                if score > best_score:
                    best_score = score
                    best_pos = pos
            chosen.append(remaining.pop(best_pos))

        for idx, _, _ in chosen:
            surviving.add(idx)

    return surviving


def select_best_per_visual_setup(
    items: list[dict],
    embeddings: list[Optional[np.ndarray]],
    *,
    max_per_setup: int = 3,
    setup_similarity: float = 0.86,
    exact_duplicate_similarity: float = 0.996,
    max_per_source: int = 0,
) -> tuple[list[dict], list[dict], int]:
    """Cluster clips in one category by visual setup and keep top-N highest quality per setup & per source video.

    - Repeated cuts of the exact same setup (e.g. sit-down podcast chair) cluster together
      and keep at most `max_per_setup` highest-quality clips.
    - When `max_per_source > 0`, source videos get an additional cap. Lifestyle mode leaves this
      unlimited so distinct scenes from a long source video are preserved.
    - Exact duplicate frames (>= 0.996 cosine sim) or overlapping timestamps from the same video are skipped.

    Returns (kept_items, removed_items, num_clusters).
    """
    if not items:
        return [], [], 0

    cap_n = max(1, int(max_per_setup))
    # Sort candidates by quality_score descending (tie-break: similarity, sharpness)
    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (
            float(pair[1].get("quality_score", 0.0)),
            float(pair[1].get("avg_similarity", 0.0)),
            float(pair[1].get("avg_sharpness", 0.0)),
        ),
        reverse=True,
    )

    # Each cluster: {"centroid": np.ndarray, "vecs": list[np.ndarray], "items": list[dict]}
    clusters: list[dict] = []
    kept_indices: set[int] = set()

    def _overlaps_same_source(a: dict, b: dict) -> bool:
        if not a.get("source_video") or a.get("source_video") != b.get("source_video"):
            return False
        a_s, a_e = float(a.get("start_sec", 0.0)), float(a.get("end_sec", 0.0))
        b_s, b_e = float(b.get("start_sec", 0.0)), float(b.get("end_sec", 0.0))
        if a_e <= a_s or b_e <= b_s:
            return False
        return min(a_e, b_e) - max(a_s, b_s) > 0.5

    for orig_idx, item in indexed:
        vec = embeddings[orig_idx]
        if vec is None:
            kept_indices.add(orig_idx)
            continue

        best_cluster = None
        best_sim = -1.0
        for cl in clusters:
            sim = float(np.dot(cl["centroid"], vec))
            if sim > best_sim:
                best_sim = sim
                best_cluster = cl

        if best_cluster is not None and best_sim >= setup_similarity:
            if len(best_cluster["items"]) >= cap_n:
                continue

            # Skip overlapping timestamps from the same source video
            if any(_overlaps_same_source(item, existing) for existing in best_cluster["items"]):
                continue
            # Skip cross-video exact recycled duplicates (same viral clip re-used in another video)
            src = item.get("source_video") or ""
            is_cross_video_dup = any(
                src
                and existing.get("source_video")
                and existing.get("source_video") != src
                and float(np.dot(vec, existing_vec)) >= exact_duplicate_similarity
                for existing, existing_vec in zip(best_cluster["items"], best_cluster["vecs"])
            )
            if is_cross_video_dup:
                continue

            best_cluster["items"].append(item)
            best_cluster["vecs"].append(vec)
            mean_v = np.mean(best_cluster["vecs"], axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 0:
                best_cluster["centroid"] = (mean_v / norm).astype(np.float32)
            kept_indices.add(orig_idx)
        else:
            clusters.append({"centroid": vec, "vecs": [vec], "items": [item]})
            kept_indices.add(orig_idx)

    # Second pass: cap best-N per source video (catches walking/touring/multi-angle spam from 1 video!)
    if max_per_source > 0:
        kept_pairs = [(idx, items[idx], embeddings[idx]) for idx in kept_indices]
        kept_indices = _cap_best_per_source_video(kept_pairs, max_per_source)

    kept = [item for idx, item in enumerate(items) if idx in kept_indices]
    removed = [item for idx, item in enumerate(items) if idx not in kept_indices]
    return kept, removed, len(clusters)


def curate_project_clips(
    cfg: ExtractionConfig,
    broll_engine: Optional[BrollEngine] = None,
    *,
    category: Optional[str] = None,
    max_per_setup: Optional[int] = None,
    setup_similarity: Optional[float] = None,
    max_per_source: Optional[int] = None,
    remove_still_images: Optional[bool] = None,
) -> CurationResult:
    """Curate extracted clips on disk: remove still-image slideshows & keep best clips per source/setup."""
    manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
    if not manifest:
        return CurationResult(0, 0, 0, 0, {}, 0)

    cap_n = max_per_setup if max_per_setup is not None else cfg.max_clips_per_setup
    sim_th = setup_similarity if setup_similarity is not None else cfg.setup_similarity_threshold
    src_cap = max_per_source if max_per_source is not None else cfg.max_clips_per_source
    prune_stills = remove_still_images if remove_still_images is not None else cfg.skip_still_images

    engine = broll_engine or BrollEngine(
        model_name=cfg.broll_model, pretrained=cfg.broll_pretrained
    )

    # Split into target items to curate vs untouched items (if category filter is given)
    target_items = [
        item for item in manifest if (category is None or item.get("category", "solo") == category)
    ]
    untouched_items = [
        item for item in manifest if (category is not None and item.get("category", "solo") != category)
    ]
    if not target_items:
        return CurationResult(0, 0, 0, 0, {}, 0)

    # Step 1: Remove any still-image / Ken Burns slideshow clips on disk before ranking real motion clips
    motion_items: list[dict] = []
    still_removed: list[dict] = []
    if prune_stills:
        for item in target_items:
            fpath = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
            if fpath.exists() and is_still_image_clip(fpath):
                still_removed.append(item)
            else:
                motion_items.append(item)
    else:
        motion_items = list(target_items)

    # Group by category so Solo Person clips never compete against Cars & Private Jets or Concerts
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for item in motion_items:
        by_cat[item.get("category", "solo")].append(item)

    all_kept: list[dict] = []
    all_removed: list[dict] = list(still_removed)
    total_setups = 0
    per_cat: dict[str, dict[str, int]] = {}

    for cat, cat_items in by_cat.items():
        frames: list[np.ndarray] = []
        frame_positions: list[int] = []
        for idx, item in enumerate(cat_items):
            frame = _load_clip_representative_frame(item, cfg)
            if frame is not None:
                frames.append(frame)
                frame_positions.append(idx)

        embeddings: list[Optional[np.ndarray]] = [None] * len(cat_items)
        if frames:
            # Batch-encode frames in chunks of 32 for low peak RAM on CPU
            vecs_list = []
            for start in range(0, len(frames), 32):
                vecs_list.append(engine.encode_frames(frames[start : start + 32]))
            all_vecs = np.vstack(vecs_list)
            for pos, vec in zip(frame_positions, all_vecs):
                embeddings[pos] = vec
            if cfg.enable_ai_clip_labels:
                _apply_content_labels(cat_items, frame_positions, all_vecs, engine)

        kept, removed, setups = select_best_per_visual_setup(
            cat_items,
            embeddings,
            max_per_setup=cap_n,
            setup_similarity=sim_th,
            max_per_source=src_cap,
        )
        all_kept.extend(kept)
        all_removed.extend(removed)
        total_setups += setups
        per_cat[cat] = {
            "before": len(cat_items),
            "kept": len(kept),
            "removed": len(removed),
            "setups": setups,
        }

    # Delete pruned clip files, thumbnails, and any blur backups from disk
    for item in all_removed:
        fpath = resolve_record_file(item, cfg.output_path, cfg.broll_output_path)
        if fpath.exists():
            try:
                fpath.unlink()
            except Exception:
                pass
        thumb = item.get("thumbnail")
        if thumb:
            tp = cfg.output_path / ".director" / "thumbs" / thumb
            if tp.exists():
                try:
                    tp.unlink()
                except Exception:
                    pass
        orig = cfg.output_path / ".director" / "originals" / str(item.get("filename") or "")
        if orig.exists():
            try:
                orig.unlink()
            except Exception:
                pass

    # Rebuild manifest preserving original ordering
    kept_ids = {item.get("filename") for item in all_kept} | {
        item.get("filename") for item in untouched_items
    }
    updated_manifest = [item for item in manifest if item.get("filename") in kept_ids]
    save_manifest(cfg.output_path, updated_manifest)

    return CurationResult(
        total_before=len(target_items),
        kept=len(all_kept),
        removed=len(all_removed),
        setups_found=total_setups,
        per_category=per_cat,
        still_images_removed=len(still_removed),
    )
