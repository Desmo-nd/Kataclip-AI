"""Isolated documentary workflow: subject-only cuts plus readable evidence matches."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .broll_engine import BrollEngine
from .config import ExtractionConfig, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, ensure_project_folders
from .extractor import ProgressEvent, SoloExtractor, load_manifest, resolve_record_file, save_manifest
from .face_engine import FaceEngine
from .media_registry import list_project_videos
from .subtitle_blur import _get_ocr
from .voiceover_engine import (
    align_script_to_words,
    extract_script_text,
    probe_audio_duration,
    transcribe_voiceover_words,
)

DOC_EXTENSIONS = {".txt", ".md", ".docx", ".pdf"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma"}
_STOP_WORDS = {
    "about", "after", "also", "been", "from", "have", "into", "just", "more", "that",
    "their", "there", "these", "they", "this", "those", "very", "what", "when", "where",
    "which", "while", "with", "would", "your", "were", "will", "them", "then", "than",
    "because", "before", "being", "could", "should", "through", "during", "under", "over",
}
_DOC_CUES = {
    "receipt", "invoice", "total", "paid", "payment", "amount", "balance", "account", "date",
    "statement", "transaction", "court", "filed", "report", "record", "contract", "agreement",
    "check", "cheque", "dollar", "usd", "evidence", "exhibit", "case", "charge", "credit",
}


def documentary_root(folder: Path) -> Path:
    return folder / "documentary"


def documentary_directories(folder: Path) -> dict[str, Path]:
    root = documentary_root(folder)
    return {
        "root": root,
        "subject_references": root / "subject_references",
        "narrator_references": root / "narrator_references",
        "evidence_sources": root / "evidence_sources",
        "scripts": root / "scripts",
        "voiceovers": root / "voiceovers",
        "subject_clips": root / "subject_clips",
        "evidence_frames": root / "evidence_frames",
        "project": root / "documentary_timeline.json",
    }


def ensure_documentary_directories(folder: Path) -> dict[str, Path]:
    paths = documentary_directories(folder)
    for key, path in paths.items():
        if key != "project":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def _tokens(text: str) -> set[str]:
    found = set()
    for token in re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?|[a-z][a-z0-9'-]*", text.lower()):
        normalized = token.replace(",", "").strip("$%'.-")
        if (normalized.isdigit() and len(normalized) >= 2) or (len(normalized) >= 3 and normalized not in _STOP_WORDS):
            found.add(normalized)
    return found


def _read_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".docx"}:
        return extract_script_text(path.read_bytes(), path.name)
    if suffix == ".pdf":
        try:
            import fitz

            doc = fitz.open(path)
            return "\n".join(page.get_text("text") for page in doc)
        except Exception:
            return ""
    return ""


def _ocr_image(image: Any) -> tuple[str, float]:
    result, _ = _get_ocr()(image)
    if not result:
        return "", 0.0
    rows = []
    confidences = []
    for item in result:
        if item and len(item) >= 3:
            text = str(item[1] or "").strip()
            try:
                confidence = float(item[2] or 0)
            except (TypeError, ValueError):
                confidence = 0.0
            if text:
                rows.append(text)
                confidences.append(confidence)
    return " ".join(rows), sum(confidences) / len(confidences) if confidences else 0.0


def _document_candidate(text: str) -> bool:
    words = _tokens(text)
    return len(words) >= 5 and (bool(words & _DOC_CUES) or len(text) >= 90)


def _evidence_from_assets(paths: dict[str, Path], progress: Callable[[str], None]) -> list[dict[str, Any]]:
    from .face_engine import imread_unicode

    results: list[dict[str, Any]] = []
    for source in sorted(paths["evidence_sources"].iterdir(), key=lambda p: p.name.lower()):
        if not source.is_file():
            continue
        text = _read_document_text(source)
        confidence = 1.0 if text else 0.0
        kind = "document"
        if source.suffix.lower() in IMAGE_EXTENSIONS:
            image = imread_unicode(source)
            if image is not None:
                kind = "image"
                try:
                    text, confidence = _ocr_image(image)
                except Exception as exc:
                    progress(f"Could not OCR {source.name}: {exc}")
        elif source.suffix.lower() == ".pdf" and not text:
            try:
                import fitz

                pdf = fitz.open(source)
                page_results = []
                for page in pdf:
                    pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
                    page_text, page_conf = _ocr_image(bgr)
                    if page_text:
                        page_results.append(page_text)
                        confidence += page_conf
                text = "\n".join(page_results)
                confidence = confidence / len(page_results) if page_results else 0.0
            except Exception as exc:
                progress(f"Could not read PDF {source.name}: {exc}")
        if text.strip():
            results.append({
                "id": f"asset-{source.name}", "source": source.name, "kind": kind,
                "filename": source.name if kind == "image" else "",
                "text": text[:5000], "ocr_confidence": round(confidence, 3),
                "review_required": confidence < 0.72,
            })
        progress(f"Read evidence file: {source.name}")
    return results


def _evidence_from_videos(
    folder: Path,
    paths: dict[str, Path],
    progress: Callable[[str], None],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    try:
        ocr = _get_ocr()
    except Exception as exc:
        progress(f"Document OCR is unavailable: {exc}")
        return results
    base_cfg = ExtractionConfig.load()
    source_cfg = ExtractionConfig.from_dict(base_cfg.to_dict())
    source_cfg.project_folder = ""
    source_cfg.input_folder = str(folder)
    videos = list_project_videos(source_cfg)
    total = max(1, len(videos))
    for video_index, (video, _kind) in enumerate(videos, start=1):
        capture = cv2.VideoCapture(str(video))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps <= 0 or frame_count <= 0:
                continue
            duration = frame_count / fps
            interval = max(2.5, duration / 100.0)
            timestamp = 0.0
            while timestamp < duration:
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                ok, frame = capture.read()
                if ok and frame is not None:
                    try:
                        raw, _ = ocr(frame)
                        parts = [str(row[1]).strip() for row in (raw or []) if len(row) >= 3 and str(row[1]).strip()]
                        confidence_values = [float(row[2] or 0) for row in (raw or []) if len(row) >= 3 and str(row[1]).strip()]
                        text = " ".join(parts)
                        if _document_candidate(text):
                            filename = f"{video_index:02d}_{video.stem[:48]}_{int(timestamp * 1000):09d}.jpg"
                            output = paths["evidence_frames"] / filename
                            cv2.imwrite(str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                            results.append({
                                "id": f"frame-{video_index}-{int(timestamp * 1000)}",
                                "source": video.name, "kind": "video_frame", "time_sec": round(timestamp, 3),
                                "filename": filename, "text": text[:5000], "ocr_confidence": round(sum(confidence_values) / len(confidence_values), 3) if confidence_values else 0.0,
                                "review_required": True,
                            })
                    except Exception:
                        pass
                timestamp += interval
            progress(f"Scanned document frames in {video.name} ({video_index}/{total})")
        finally:
            capture.release()
    return results


def _script_segments(script_text: str, voiceover: Path | None) -> tuple[list[dict[str, Any]], float]:
    words = []
    duration = 0.0
    if voiceover and voiceover.is_file():
        words, _transcript, duration = transcribe_voiceover_words(voiceover)
        duration = float(duration or probe_audio_duration(voiceover) or 0.0)
    aligned = align_script_to_words(script_text, words, duration)
    segments: list[dict[str, Any]] = []
    current: list[Any] = []
    for token in aligned:
        current.append(token)
        if token.ends_sentence:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    if not segments and script_text.strip():
        for index, sentence in enumerate(re.split(r"(?<=[.!?])\s+", script_text.strip())):
            if sentence:
                start = duration * index / max(1, len(script_text.split()))
                segments.append([])
    output: list[dict[str, Any]] = []
    for index, group in enumerate(segments):
        if group:
            text = " ".join(token.text for token in group)
            start, end = float(group[0].start), float(group[-1].end)
        else:
            continue
        output.append({"index": index, "text": text, "start_sec": round(start, 3), "end_sec": round(end, 3)})
    return output, duration


def _match_evidence_to_script(evidence: list[dict[str, Any]], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for item in evidence:
        evidence_terms = _tokens(item.get("text", ""))
        best = None
        best_score = 0.0
        for segment in segments:
            script_terms = _tokens(segment.get("text", ""))
            shared = evidence_terms & script_terms
            score = len(shared) / max(1, min(len(evidence_terms), len(script_terms)))
            if shared and score > best_score:
                best, best_score = segment, score
        matched = bool(best and (best_score >= 0.20 or len(_tokens(item.get("text", "")) & _tokens(best.get("text", ""))) >= 2))
        output.append({
            **item,
            "match": ({
                "script_segment": best["text"], "start_sec": best["start_sec"],
                "end_sec": best["end_sec"], "confidence": round(min(1.0, best_score), 3),
            } if matched and best else None),
            "review_required": True if item.get("kind") == "video_frame" else bool(item.get("review_required") or not matched or best_score < 0.4),
        })
    return output


def run_documentary_pipeline(
    folder: Path,
    *,
    progress: Callable[[str, float], None],
) -> dict[str, Any]:
    """Run subject extraction in isolated folders, OCR evidence, and map evidence to script time."""
    paths = ensure_documentary_directories(folder)
    subject_refs = [p for p in paths["subject_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not subject_refs:
        raise ValueError("Add at least one subject reference photo before starting Documentary Mode.")

    cfg = ExtractionConfig.load()
    cfg.project_folder = ""
    cfg.input_folder = str(folder)
    cfg.reference_folder = str(paths["subject_references"])
    cfg.output_folder = str(paths["subject_clips"])
    cfg.broll_output_folder = str(paths["root"] / "context_clips")
    cfg.extract_solo = True
    cfg.extract_broll = False
    cfg.strict_solo = True
    cfg.enable_smart_curation = True
    cfg.enable_ai_clip_labels = False
    cfg.max_clips_per_source = 3
    cfg.max_clips_per_setup = 3
    cfg.selected_videos = []
    ensure_project_folders(cfg)

    progress("Extracting subject footage", 4)

    def extractor_progress(event: ProgressEvent) -> None:
        progress(event.message, min(68.0, 4.0 + max(0.0, float(event.percent or 0)) * 0.62))

    engine = BrollEngine(model_name=cfg.broll_model, pretrained=cfg.broll_pretrained)
    extractor = SoloExtractor(cfg, broll_engine=engine, progress_cb=extractor_progress)
    clip_records = extractor.run()
    narrator_refs = [p for p in paths["narrator_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    narrator_filter_note = ""
    if narrator_refs:
        progress("Filtering narrator appearances from subject clips", 70)
        subject_embeddings = extractor.engine._reference_embeddings
        narrator_engine = FaceEngine(model_name=cfg.face_model, det_size=cfg.det_size)
        narrator_engine.load_reference_images(narrator_refs)
        same_person = any(
            float((subject * narrator).sum()) >= 0.78
            for subject in subject_embeddings
            for narrator in narrator_engine._reference_embeddings
        )
        if same_person:
            narrator_filter_note = "Subject and narrator references appear to be the same person; face-based narrator removal was skipped."
        else:
            manifest = load_manifest(cfg.output_path, cfg.broll_output_path)
            kept_manifest = []
            for record in manifest:
                clip_path = resolve_record_file(record, cfg.output_path, cfg.broll_output_path)
                capture = cv2.VideoCapture(str(clip_path))
                narrator_seen = False
                try:
                    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    for frame_no in sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)}):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            continue
                        for face in narrator_engine.detect_faces(frame):
                            if face.area_ratio >= 0.008 and narrator_engine.match_similarity(face.embedding) >= 0.42:
                                narrator_seen = True
                                break
                        if narrator_seen:
                            break
                finally:
                    capture.release()
                if narrator_seen:
                    try:
                        clip_path.unlink(missing_ok=True)
                        thumb_name = str(record.get("thumbnail") or "")
                        if thumb_name:
                            (cfg.output_path / ".director" / "thumbs" / thumb_name).unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    kept_manifest.append(record)
            save_manifest(cfg.output_path, kept_manifest)
            clip_records = [record for record in clip_records if record.filename in {item.get("filename") for item in kept_manifest}]
    progress("Reading supplied evidence documents", 72)
    evidence = _evidence_from_assets(paths, lambda message: progress(message, 75))
    progress("Scanning source footage for visible documents", 78)
    evidence.extend(_evidence_from_videos(folder, paths, lambda message: progress(message, 82)))

    scripts = sorted(
        (p for p in paths["scripts"].iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".md", ".docx"}),
        key=lambda p: (p.stat().st_mtime_ns, p.name.lower()), reverse=True,
    )
    voiceovers = sorted(
        (p for p in paths["voiceovers"].iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS),
        key=lambda p: (p.stat().st_mtime_ns, p.name.lower()), reverse=True,
    )
    script_text = extract_script_text(scripts[0].read_bytes(), scripts[0].name) if scripts else ""
    segments: list[dict[str, Any]] = []
    duration = 0.0
    if script_text and voiceovers:
        progress("Aligning script to voiceover and matching evidence", 86)
        segments, duration = _script_segments(script_text, voiceovers[0])
        evidence = _match_evidence_to_script(evidence, segments)
    else:
        progress("Extraction and evidence scan complete; script or voiceover missing, so timing is pending", 92)

    subject_clips = sorted(
        str(path.relative_to(paths["root"]))
        for path in paths["subject_clips"].rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    timeline = {
        "mode": "documentary",
        "project_folder": str(folder.resolve()),
        "generated_at": time.time(),
        "subject_clips": subject_clips,
        "script_filename": scripts[0].name if scripts else "",
        "voiceover_filename": voiceovers[0].name if voiceovers else "",
        "voiceover_duration_sec": round(duration, 3),
        "script_segments": segments,
        "evidence": evidence,
        "evidence_match_count": sum(1 for item in evidence if item.get("match")),
        "needs_review_count": sum(1 for item in evidence if item.get("review_required")),
        "narrator_reference_count": sum(1 for p in paths["narrator_references"].iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        "notes": [note for note in ["Evidence placements are suggestions and should be reviewed before export.", narrator_filter_note] if note],
    }
    paths["project"].write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    progress("Documentary project ready for evidence review", 100)
    return {"timeline": timeline, "subject_clip_count": len(subject_clips), "evidence_count": len(evidence), "extractor_clip_count": len(clip_records)}
