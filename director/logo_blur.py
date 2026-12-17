"""Spot-on exact-shape corner logo / watermark detection and unified blur compositor.

Detects burned-in TV/YouTube channel logos & watermarks in the 4 corners using:
1. Temporal-median OCR (RapidOCR) for text channel bugs (TMZ, VLADTV, COMPLEX, AD, GQ, etc.),
   producing exact tight polygons around the logo text + touching emblem pixels.
2. Temporal persistent-edge + static-contour extraction for non-text graphic emblems/icons
   (circles, badges, play icons, semi-transparent marks) ONLY when the surrounding corner
   has real video motion (prevents false positives on locked-tripod podcast backgrounds).

Always blurs strictly the exact filled contour/polygon shape (not an oversized rectangle),
and supports independent reversible Logo Blur + Subtitle Blur rendered in one clean pass
from the untouched original backup in `.director/originals/`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .subtitle_blur import (
    _get_ocr,
    blur_boxes_on_frame,
    detect_subtitle_boxes,
    has_subtitles_in_frames,
)
from .video_utils import get_ffmpeg_path, probe_video

_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def _sample_frames_uniform(video_path: Path, n_samples: int = 10) -> list[np.ndarray]:
    """Sample n_samples evenly spaced frames across a clip."""
    cap = cv2.VideoCapture(str(video_path))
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


def _corner_rois(w: int, h: int, corner_w_ratio: float = 0.28, corner_h_ratio: float = 0.24) -> list[tuple[str, int, int, int, int]]:
    """Return (name, x1, y1, x2, y2) for the 4 corner regions."""
    cw = max(48, int(round(w * corner_w_ratio)))
    ch = max(40, int(round(h * corner_h_ratio)))
    return [
        ("tl", 0, 0, cw, ch),
        ("tr", w - cw, 0, w, ch),
        ("bl", 0, h - ch, cw, h),
        ("br", w - cw, h - ch, w, h),
    ]


def _touches_interior_edge(
    corner_name: str,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    roi_w: int,
    roi_h: int,
    margin: int = 3,
) -> bool:
    """Return True if a component bleeds across the inner boundary into the main frame (background object, not a logo)."""
    if corner_name == "tl":
        return (bx + bw >= roi_w - margin) or (by + bh >= roi_h - margin)
    if corner_name == "tr":
        return (bx <= margin) or (by + bh >= roi_h - margin)
    if corner_name == "bl":
        return (bx + bw >= roi_w - margin) or (by <= margin)
    if corner_name == "br":
        return (bx <= margin) or (by <= margin)
    return False


def detect_logo_mask_from_frames(
    frames: list[np.ndarray],
    *,
    corner_w_ratio: float = 0.28,
    corner_h_ratio: float = 0.24,
    ocr_min_confidence: float = 0.58,
) -> Optional[np.ndarray]:
    """Detect stationary corner logos across sampled clip frames and return an exact-shape uint8 mask (0 or 255).

    Returns None when no genuine corner logo/watermark is found (zero false positives on clean clips).
    """
    if len(frames) < 2:
        return None

    h, w = frames[0].shape[:2]
    if h < 96 or w < 128:
        return None

    full_mask = np.zeros((h, w), dtype=np.uint8)
    found_any = False
    ocr = _get_ocr()

    # Work at <= 960px width for fast, sharp temporal median & gradient analysis
    scale = 1.0
    if w > 960:
        scale = 960.0 / float(w)
    sw = max(128, int(round(w * scale)))
    sh = max(96, int(round(h * scale)))
    inv_scale = 1.0 / scale

    resized = [
        cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else f
        for f in frames
    ]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in resized]
    frame_area = float(sw * sh)

    for cname, cx1, cy1, cx2, cy2 in _corner_rois(sw, sh, corner_w_ratio, corner_h_ratio):
        roi_w = cx2 - cx1
        roi_h = cy2 - cy1
        if roi_w < 32 or roi_h < 24:
            continue

        # 1) Temporal statistics in this corner across all sampled frames
        bgr_stack = np.stack([f[cy1:cy2, cx1:cx2] for f in resized], axis=0)  # [N, rh, rw, 3]
        gray_stack = np.stack([g[cy1:cy2, cx1:cx2] for g in grays], axis=0)   # [N, rh, rw]

        median_bgr = np.median(bgr_stack, axis=0).astype(np.uint8)
        t_std = np.std(gray_stack, axis=0)  # Per-pixel temporal variation

        # Compute Sobel gradient magnitude per frame & take the 25th-percentile persistent edge map
        grads = []
        for g in gray_stack:
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            grads.append(cv2.magnitude(gx, gy))
        grad_stack = np.stack(grads, axis=0)
        persistent_grad = np.percentile(grad_stack, 25, axis=0)

        # Static persistent edge mask (pixels that keep crisp edges in >=75% of frames & barely change)
        static_edge_mask = ((persistent_grad >= 26.0) & (t_std <= 14.0)).astype(np.uint8) * 255

        roi_mask_small = np.zeros((roi_h, roi_w), dtype=np.uint8)

        # --- Detector A: Corner Channel Text / Bug OCR on Temporal Median ---
        # Temporal median erases moving objects & keeps static text logos crisp!
        ocr_res, _ = ocr(median_bgr)
        if ocr_res:
            for item in ocr_res:
                if not item or len(item) < 3:
                    continue
                poly, text, conf = item[0], str(item[1] or ""), float(item[2] or 0.0)
                if conf < ocr_min_confidence:
                    continue
                if len(_ALNUM_RE.findall(text)) < 2:
                    continue

                pts = np.array([[float(p[0]), float(p[1])] for p in poly], dtype=np.float32)
                px1, py1 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
                px2, py2 = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
                pw, ph = px2 - px1, py2 - py1
                if pw < 8 or ph < 6:
                    continue
                if _touches_interior_edge(cname, px1, py1, pw, ph, roi_w, roi_h, margin=1):
                    continue

                # Confirm this text is actually stationary across the clip (not a passing sign/subtitle!)
                patch_std = t_std[max(0, py1) : min(roi_h, py2), max(0, px1) : min(roi_w, px2)]
                patch_pgrad = persistent_grad[max(0, py1) : min(roi_h, py2), max(0, px1) : min(roi_w, px2)]
                if patch_std.size == 0:
                    continue
                if float(np.median(patch_std)) > 16.0 or float(np.percentile(patch_pgrad, 85)) < 20.0:
                    continue

                # Exact rotated polygon shape of the detected logo text
                poly_int = np.round(pts).astype(np.int32)
                cv2.fillPoly(roi_mask_small, [poly_int], 255)
                found_any = True

        # --- Detector B: Exact-Shape Graphic Emblem / Watermark Contour ---
        # Only runs when the corner background has real video motion (avoids locked-tripod studio walls/lamps!)
        bg_motion_p80 = float(np.percentile(t_std, 80))
        if bg_motion_p80 >= 6.0 and int(np.count_nonzero(static_edge_mask)) >= 20:
            # Close small interior gaps in logos/icons while preserving exact outer silhouette (circle stays circle!)
            k_close = max(3, min(7, int(round(min(roi_w, roi_h) * 0.045)) | 1))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
            closed = cv2.morphologyEx(static_edge_mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if bw < sw * 0.025 or bh < sh * 0.025:
                    continue
                if bw > sw * 0.22 or bh > sh * 0.18:
                    continue
                if _touches_interior_edge(cname, bx, by, bw, bh, roi_w, roi_h, margin=3):
                    continue

                # Build exact filled contour shape mask
                cand = np.zeros((roi_h, roi_w), dtype=np.uint8)
                cv2.drawContours(cand, [cnt], -1, 255, thickness=cv2.FILLED)
                area = int(np.count_nonzero(cand))
                if area < frame_area * 0.0007 or area > frame_area * 0.032:
                    continue

                # Verify genuine persistent edge presence & low temporal std inside this contour
                edge_hits = int(np.count_nonzero((static_edge_mask > 0) & (cand > 0)))
                if edge_hits / max(1, area) < 0.08:
                    continue
                cand_std = float(np.median(t_std[cand > 0]))
                if cand_std > 12.0:
                    continue

                # Verify the immediate ring AROUND the logo actually has video motion (proves it's an overlay!)
                ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                ring = cv2.subtract(cv2.dilate(cand, ring_k), cand)
                ring_vals = t_std[ring > 0]
                if ring_vals.size < 20 or float(np.percentile(ring_vals, 70)) < 5.5:
                    continue

                roi_mask_small = cv2.bitwise_or(roi_mask_small, cand)
                found_any = True

        if int(np.count_nonzero(roi_mask_small)) > 0:
            # Map exact shape mask back to full video resolution with tight shape-preserving padding
            fx1 = int(round(cx1 * inv_scale))
            fy1 = int(round(cy1 * inv_scale))
            fx2 = min(w, int(round(cx2 * inv_scale)))
            fy2 = min(h, int(round(cy2 * inv_scale)))
            if fx2 > fx1 and fy2 > fy1:
                up = cv2.resize(roi_mask_small, (fx2 - fx1, fy2 - fy1), interpolation=cv2.INTER_LINEAR)
                _, up_bin = cv2.threshold(up, 96, 255, cv2.THRESH_BINARY)
                # Tight elliptical dilation (preserves exact circle/emblem/text contour + covers anti-aliased edge)
                pad_px = max(3, min(8, int(round(min(w, h) * 0.008))))
                dk = (pad_px * 2 + 1) | 1
                ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
                up_padded = cv2.dilate(up_bin, ell)
                full_mask[fy1:fy2, fx1:fx2] = cv2.bitwise_or(full_mask[fy1:fy2, fx1:fx2], up_padded)

    if not found_any or int(np.count_nonzero(full_mask)) == 0:
        return None
    return full_mask


def detect_logo_mask_for_clip(video_path: Path, *, n_samples: int = 10) -> Optional[np.ndarray]:
    """Scan a video clip and return an exact-shape uint8 logo mask (or None if no corner logo exists)."""
    frames = _sample_frames_uniform(video_path, n_samples=n_samples)
    if len(frames) < 2:
        return None
    return detect_logo_mask_from_frames(frames)


def prepare_feathered_alpha(mask: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray, int]:
    """Precompute tight bounding box, soft-edge float32 alpha mask [bh, bw, 1], and blur kernel size."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0 or xs.size == 0:
        return (0, 0, 0, 0), np.empty((0, 0, 1), dtype=np.float32), 21

    h, w = mask.shape[:2]
    pad = 8
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y2 = min(h, int(ys.max()) + pad + 1)

    sub = (mask[y1:y2, x1:x2] > 0).astype(np.float32)
    # Feather slightly outward so 100% of the logo silhouette stays opaque (alpha=1.0) with smooth transition
    soft = cv2.GaussianBlur(sub, (7, 7), 0)
    alpha = np.clip(np.maximum(sub, soft), 0.0, 1.0)[:, :, np.newaxis]

    span = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()))
    k = max(21, min(71, int(span * 0.65) | 1))
    return (x1, y1, x2, y2), alpha, k


def blur_shape_mask_on_frame(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    alpha: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """Apply smooth Gaussian blur strictly inside the exact logo shape mask (leaves surrounding pixels sharp)."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1 or alpha.size == 0:
        return frame
    out = frame.copy()
    patch = out[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(patch, (kernel_size, kernel_size), 0)
    blended = blurred.astype(np.float32) * alpha + patch.astype(np.float32) * (1.0 - alpha)
    out[y1:y2, x1:x2] = blended.astype(np.uint8)
    return out


def _export_clip_with_blurs(
    source_path: Path,
    output_path: Path,
    *,
    logo_mask: Optional[np.ndarray],
    blur_subtitles: bool,
    crf: int = 18,
    preset: str = "superfast",
    zone_bottom_ratio: float = 0.45,
    min_confidence: float = 0.62,
    check_hz: float = 1.5,
    max_hz: float = 4.0,
) -> dict[str, int]:
    """Render a clip in ONE clean CRF 18 pass applying exact-shape logo blur and/or dynamic subtitle blur."""
    ffmpeg = get_ffmpeg_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Precompute per-component shape masks so distant corners don't waste blur work on middle of frame
    logo_components: list[tuple[tuple[int, int, int, int], np.ndarray, int]] = []
    if logo_mask is not None and int(np.count_nonzero(logo_mask)) > 0:
        num_labels, labels = cv2.connectedComponents(logo_mask)
        for lbl in range(1, num_labels):
            comp_mask = (labels == lbl).astype(np.uint8) * 255
            if int(np.count_nonzero(comp_mask)) < 16:
                continue
            logo_components.append(prepare_feathered_alpha(comp_mask))

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip for blur rendering: {source_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {source_path}")

        check_interval = max(1, int(round(fps / max(0.5, check_hz))))
        min_ocr_gap = max(1, int(round(fps / max(1.0, max_hz))))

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
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:a",
            "copy",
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
            "-shortest",
            str(output_path),
        ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        roi_y1 = int(height * (1.0 - min(0.60, max(0.20, zone_bottom_ratio))))
        last_roi_small: Optional[np.ndarray] = None
        current_sub_boxes: list[tuple[int, int, int, int]] = []
        last_ocr_idx = -min_ocr_gap
        subtitle_blurred_frames = 0
        written_frames = 0

        try:
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                out_frame = frame
                if logo_components:
                    for bbox, alpha, k in logo_components:
                        out_frame = blur_shape_mask_on_frame(out_frame, bbox, alpha, k)

                if blur_subtitles:
                    roi_small = cv2.resize(
                        cv2.cvtColor(frame[roi_y1:height, :], cv2.COLOR_BGR2GRAY),
                        (160, 40),
                        interpolation=cv2.INTER_AREA,
                    )
                    zone_changed = last_roi_small is None or float(
                        np.mean(cv2.absdiff(roi_small, last_roi_small))
                    ) >= 3.0
                    since_last = idx - last_ocr_idx
                    if idx == 0 or (zone_changed and since_last >= min_ocr_gap) or (since_last >= check_interval):
                        current_sub_boxes = detect_subtitle_boxes(
                            frame,
                            zone_bottom_ratio=zone_bottom_ratio,
                            min_confidence=min_confidence,
                        )
                        last_roi_small = roi_small
                        last_ocr_idx = idx

                    if current_sub_boxes:
                        out_frame = blur_boxes_on_frame(out_frame, current_sub_boxes)
                        subtitle_blurred_frames += 1

                proc.stdin.write(out_frame.tobytes())
                written_frames += 1
                idx += 1
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                err_txt = stderr.decode("utf-8", errors="replace") if stderr else "FFmpeg pipe error"
                raise RuntimeError(f"Blur render failed: {err_txt}")

        return {
            "written_frames": written_frames,
            "subtitle_blurred_frames": subtitle_blurred_frames,
            "logo_regions": len(logo_components),
        }
    finally:
        cap.release()


def apply_clip_blur_state(
    clip_path: Path,
    backup_dir: Path,
    *,
    want_logos: bool,
    want_subtitles: bool,
    crf: int = 18,
    preset: str = "superfast",
    quick_sub_precheck: bool = False,
) -> dict[str, object]:
    """Re-render a clip cleanly from its untouched original backup with the exact desired blur combination.

    - Supports toggling Logo Blur and Subtitle Blur independently in any order with ZERO quality compounding.
    - When both are False, restores the exact byte-for-byte untouched original clip!
    - When a requested blur target isn't detected in the clip, leaves it False without adding unwanted blur.
    """
    if not clip_path.exists():
        raise FileNotFoundError(f"Clip not found: {clip_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / clip_path.name
    source_path = backup_path if backup_path.exists() else clip_path

    # Case 1: Both OFF -> restore exact original untouched bytes
    if not want_logos and not want_subtitles:
        restored = False
        if backup_path.exists():
            shutil.copy2(backup_path, clip_path)
            backup_path.unlink(missing_ok=True)
            restored = True
        return {
            "changed": restored,
            "logo_blurred": False,
            "subtitle_blurred": False,
            "can_restore": False,
            "logo_regions": 0,
            "subtitle_blurred_frames": 0,
        }

    # Detect logo mask if requested
    logo_mask: Optional[np.ndarray] = None
    if want_logos:
        logo_mask = detect_logo_mask_for_clip(source_path, n_samples=10)
    actual_logos = logo_mask is not None and int(np.count_nonzero(logo_mask)) > 0

    # Optional fast pre-check for subtitles in batch mode
    run_subs = want_subtitles
    if run_subs and quick_sub_precheck:
        sampled = _sample_frames_uniform(source_path, n_samples=5)
        if not has_subtitles_in_frames(sampled):
            run_subs = False

    if not actual_logos and not run_subs:
        # Neither requested target was actually found -> if we had a backup from previously active blur, restore!
        if backup_path.exists():
            shutil.copy2(backup_path, clip_path)
            backup_path.unlink(missing_ok=True)
            return {
                "changed": True,
                "logo_blurred": False,
                "subtitle_blurred": False,
                "can_restore": False,
                "logo_regions": 0,
                "subtitle_blurred_frames": 0,
            }
        return {
            "changed": False,
            "logo_blurred": False,
            "subtitle_blurred": False,
            "can_restore": False,
            "logo_regions": 0,
            "subtitle_blurred_frames": 0,
        }

    tmp_out = clip_path.with_name(f".{clip_path.stem}.blur_tmp.mp4")
    try:
        stats = _export_clip_with_blurs(
            source_path,
            tmp_out,
            logo_mask=logo_mask if actual_logos else None,
            blur_subtitles=run_subs,
            crf=crf,
            preset=preset,
        )
        actual_subs = run_subs and stats["subtitle_blurred_frames"] > 0

        if not actual_logos and not actual_subs:
            tmp_out.unlink(missing_ok=True)
            if backup_path.exists():
                shutil.copy2(backup_path, clip_path)
                backup_path.unlink(missing_ok=True)
                return {
                    "changed": True,
                    "logo_blurred": False,
                    "subtitle_blurred": False,
                    "can_restore": False,
                    "logo_regions": 0,
                    "subtitle_blurred_frames": 0,
                }
            return {
                "changed": False,
                "logo_blurred": False,
                "subtitle_blurred": False,
                "can_restore": False,
                "logo_regions": 0,
                "subtitle_blurred_frames": 0,
            }

        if not backup_path.exists():
            shutil.copy2(clip_path, backup_path)
        shutil.move(str(tmp_out), str(clip_path))
        return {
            "changed": True,
            "logo_blurred": actual_logos,
            "subtitle_blurred": actual_subs,
            "can_restore": True,
            "logo_regions": stats["logo_regions"],
            "subtitle_blurred_frames": stats["subtitle_blurred_frames"],
        }
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except Exception:
                pass
