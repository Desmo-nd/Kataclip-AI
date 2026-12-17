"""Dynamic AI word-tracking subtitle blur using RapidOCR (PaddleOCR ONNX).

Detects exact word/line bounding boxes per caption change so:
- Clips WITHOUT subtitles are left 100% untouched (zero false positives).
- Long sentences get a tight blur fitted to that exact sentence width/height.
- Short words shrink the blur immediately to just those words.
- Pauses with no subtitle on screen receive ZERO blur.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .video_utils import get_ffmpeg_path, probe_video

_ocr_lock = threading.Lock()
_ocr_instance = None

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _get_ocr():
    global _ocr_instance
    with _ocr_lock:
        if _ocr_instance is None:
            from rapidocr_onnxruntime import RapidOCR

            # Disable orientation cls (subtitles are horizontal) and cap max side at 640px
            # (RapidOCR's default det_limit_type='min' upscales wide subtitle strips 4.5x on CPU!)
            _ocr_instance = RapidOCR(
                use_angle_cls=False,
                det_limit_type="max",
                det_limit_side_len=640,
                intra_op_num_threads=4,
            )
        return _ocr_instance


def detect_subtitle_boxes(
    frame: np.ndarray,
    *,
    zone_bottom_ratio: float = 0.45,
    min_confidence: float = 0.62,
    full_frame: bool = False,
) -> list[tuple[int, int, int, int]]:
    """Run local ONNX OCR on a frame and return tight (x1, y1, x2, y2) pixel boxes around subtitle lines.

    By default scans the lower 40% of the frame (where YouTube/podcast/Shorts captions appear)
    while ignoring upper-frame signs, posters, or channel watermarks.
    """
    h, w = frame.shape[:2]
    if h < 64 or w < 64:
        return []

    if full_frame:
        roi_y1 = 0
        roi = frame
    else:
        roi_y1 = int(h * (1.0 - min(0.60, max(0.20, zone_bottom_ratio))))
        roi = frame[roi_y1:h, 0:w]

    if roi.size == 0:
        return []

    # Resize oversized ROI to max 640px wide to match det_limit_side_len (fast CPU OCR, crisp subtitle text)
    rh, rw = roi.shape[:2]
    scale = 1.0
    ocr_input = roi
    if rw > 640:
        scale = 640.0 / float(rw)
        ocr_input = cv2.resize(roi, (640, max(32, int(round(rh * scale)))), interpolation=cv2.INTER_AREA)

    ocr = _get_ocr()
    result, _ = ocr(ocr_input)
    if not result:
        return []

    inv_scale = 1.0 / scale
    boxes: list[tuple[int, int, int, int]] = []

    for item in result:
        if not item or len(item) < 3:
            continue
        poly, text, conf = item[0], str(item[1] or ""), float(item[2] or 0.0)
        if conf < min_confidence:
            continue
        # Must contain real readable characters (rejects single-symbol noise / logos)
        alnum = _ALNUM_RE.findall(text)
        if len(alnum) < 2:
            continue

        xs = [float(pt[0]) * inv_scale for pt in poly]
        ys = [float(pt[1]) * inv_scale + roi_y1 for pt in poly]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        bw = x2 - x1
        bh = y2 - y1
        if bw < 8 or bh < 6:
            continue

        # Ignore tiny corner watermarks sitting far in the bottom-left/bottom-right corners
        cx_norm = ((x1 + x2) * 0.5) / float(w)
        if bw < w * 0.12 and (cx_norm < 0.14 or cx_norm > 0.86):
            continue

        # Tight, clean padding around the exact detected word/sentence height & width
        pad_x = max(10, int(round(bh * 0.30)))
        pad_y = max(7, int(round(bh * 0.28)))
        bx1 = max(0, int(round(x1)) - pad_x)
        by1 = max(0, int(round(y1)) - pad_y)
        bx2 = min(w, int(round(x2)) + pad_x)
        by2 = min(h, int(round(y2)) + pad_y)
        if bx2 - bx1 >= 10 and by2 - by1 >= 8:
            boxes.append((bx1, by1, bx2, by2))

    return boxes


def has_subtitles_in_frames(
    frames: list[np.ndarray],
    *,
    zone_bottom_ratio: float = 0.45,
    min_confidence: float = 0.65,
) -> bool:
    """Fast check on sampled window frames: returns True only if real OCR subtitle text is detected."""
    if not frames:
        return False
    for frame in frames:
        if detect_subtitle_boxes(
            frame,
            zone_bottom_ratio=zone_bottom_ratio,
            min_confidence=min_confidence,
        ):
            return True
    return False


def blur_boxes_on_frame(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """Apply smooth feathered Gaussian blur strictly over each detected subtitle box."""
    if not boxes:
        return frame

    out = frame.copy()
    h, w = out.shape[:2]

    for x1, y1, x2, y2 in boxes:
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 6:
            continue

        patch = out[y1:y2, x1:x2]
        # Strong kernel scaled to text height so letters are completely unreadable
        k = max(21, int(bh * 0.85) | 1)
        k = min(k, 71)
        blurred = cv2.GaussianBlur(patch, (k, k), 0)

        # Soft feathered border ONLY on the outer padding edge so 100% of letters are fully blurred
        feather = max(2, min(5, bh // 8, bw // 10))
        if bw > feather * 2 + 4 and bh > feather * 2 + 4:
            mask = np.zeros((bh, bw), dtype=np.float32)
            mask[feather : bh - feather, feather : bw - feather] = 1.0
            fk = (feather * 2) | 1
            mask = cv2.GaussianBlur(mask, (fk, fk), 0)
            alpha = mask[:, :, np.newaxis]
            blended = (blurred.astype(np.float32) * alpha + patch.astype(np.float32) * (1.0 - alpha))
            out[y1:y2, x1:x2] = blended.astype(np.uint8)
        else:
            out[y1:y2, x1:x2] = blurred

    return out


def export_clip_with_dynamic_subtitle_blur(
    input_path: Path,
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    *,
    strip_audio: bool = True,
    crf: int = 18,
    preset: str = "superfast",
    zone_bottom_ratio: float = 0.45,
    min_confidence: float = 0.62,
    check_hz: float = 1.5,
    max_hz: float = 4.0,
) -> dict[str, int]:
    """Export a clip while dynamically tracking & blurring every subtitle sentence/word box.

    Uses change-triggered + periodic (~5 Hz) ONNX OCR so:
    - When a sentence changes length (long -> short -> pause), the blur box snaps immediately
      to the exact new word/line dimensions (or turns off completely during pauses).
    - Keeps 100% original resolution, FPS, and CRF 18 visual quality outside the exact word boxes.
    """
    ffmpeg = get_ffmpeg_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for dynamic subtitle blur: {input_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {input_path}")

        start_frame = max(0, int(round(max(0.0, start_sec) * fps)))
        num_frames = max(1, int(round(duration_sec * fps)))
        check_interval = max(1, int(round(fps / max(0.5, check_hz))))
        min_ocr_gap = max(1, int(round(fps / max(1.0, max_hz))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Build FFmpeg pipe encoder (preserves original WxH, FPS, CRF 18; optionally muxes original audio)
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if not strip_audio:
            cmd.extend(
                [
                    "-ss",
                    f"{max(0.0, start_sec):.3f}",
                    "-t",
                    f"{duration_sec:.3f}",
                    "-i",
                    str(input_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                ]
            )
        else:
            cmd.append("-an")

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        roi_y1 = int(height * (1.0 - min(0.60, max(0.20, zone_bottom_ratio))))
        last_roi_small: Optional[np.ndarray] = None
        current_boxes: list[tuple[int, int, int, int]] = []
        last_ocr_idx = -min_ocr_gap
        ocr_runs = 0
        blurred_frames = 0
        written_frames = 0

        try:
            for idx in range(num_frames):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                # Fast 0.1ms change detection in the lower subtitle zone to snap immediately on new words
                roi_small = cv2.resize(
                    cv2.cvtColor(frame[roi_y1:height, :], cv2.COLOR_BGR2GRAY),
                    (160, 40),
                    interpolation=cv2.INTER_AREA,
                )
                zone_changed = False
                if last_roi_small is None:
                    zone_changed = True
                else:
                    diff = float(np.mean(cv2.absdiff(roi_small, last_roi_small)))
                    if diff >= 3.0:
                        zone_changed = True

                since_last = idx - last_ocr_idx
                if idx == 0 or (zone_changed and since_last >= min_ocr_gap) or (since_last >= check_interval):
                    current_boxes = detect_subtitle_boxes(
                        frame,
                        zone_bottom_ratio=zone_bottom_ratio,
                        min_confidence=min_confidence,
                    )
                    last_roi_small = roi_small
                    last_ocr_idx = idx
                    ocr_runs += 1

                if current_boxes:
                    out_frame = blur_boxes_on_frame(frame, current_boxes)
                    blurred_frames += 1
                else:
                    out_frame = frame

                proc.stdin.write(out_frame.tobytes())
                written_frames += 1
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                err_txt = stderr.decode("utf-8", errors="replace") if stderr else "FFmpeg pipe error"
                raise RuntimeError(f"Dynamic subtitle blur export failed: {err_txt}")

        return {
            "written_frames": written_frames,
            "blurred_frames": blurred_frames,
            "ocr_runs": ocr_runs,
        }
    finally:
        cap.release()


def _sample_clip_frames(clip_path: Path, n_samples: int = 5) -> list[np.ndarray]:
    """Decode n_samples evenly spaced frames across an existing exported clip."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            return []
        idxs = sorted({int(round(f)) for f in np.linspace(0, max(0, total - 1), max(2, n_samples))})
        frames: list[np.ndarray] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
        return frames
    finally:
        cap.release()


def blur_existing_clip_file(
    clip_path: Path,
    backup_dir: Path,
    *,
    crf: int = 18,
    preset: str = "superfast",
    quick_precheck: bool = False,
) -> dict[str, object]:
    """Dynamically blur subtitles on an already-exported clip while saving a lossless original backup.

    - If no subtitles are detected, leaves the clip 100% untouched (no quality loss, no backup needed).
    - Always reads from the untouched original backup if one already exists (never double-blurs).
    """
    if not clip_path.exists():
        raise FileNotFoundError(f"Clip not found: {clip_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / clip_path.name
    source_path = backup_path if backup_path.exists() else clip_path

    if quick_precheck:
        sampled = _sample_clip_frames(source_path, n_samples=5)
        if not has_subtitles_in_frames(sampled):
            return {"blurred": False, "can_restore": backup_path.exists(), "blurred_frames": 0, "written_frames": 0}

    info = probe_video(source_path)
    duration = info.duration if info.duration > 0 else 10.0

    tmp_out = clip_path.with_name(f".{clip_path.stem}.subblur_tmp.mp4")
    try:
        stats = export_clip_with_dynamic_subtitle_blur(
            source_path,
            0.0,
            duration,
            tmp_out,
            strip_audio=False,
            crf=crf,
            preset=preset,
        )
        if stats["blurred_frames"] <= 0:
            if tmp_out.exists():
                tmp_out.unlink()
            return {
                "blurred": False,
                "can_restore": backup_path.exists(),
                "blurred_frames": 0,
                "written_frames": stats["written_frames"],
            }

        if not backup_path.exists():
            shutil.copy2(clip_path, backup_path)
        shutil.move(str(tmp_out), str(clip_path))
        return {
            "blurred": True,
            "can_restore": True,
            "blurred_frames": stats["blurred_frames"],
            "written_frames": stats["written_frames"],
            "ocr_runs": stats["ocr_runs"],
        }
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except Exception:
                pass


def restore_original_clip_file(clip_path: Path, backup_dir: Path) -> bool:
    """Restore the untouched original clip from backup (Undo Blur). Returns True if restored."""
    backup_path = backup_dir / clip_path.name
    if not backup_path.exists():
        return False
    shutil.copy2(backup_path, clip_path)
    backup_path.unlink(missing_ok=True)
    return True
