"""FFmpeg / FFprobe helpers for inspecting, cutting, and thumbnailing video clips."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@lru_cache(maxsize=4)
def _find_binary(name: str) -> Optional[str]:
    """Locate ffmpeg or ffprobe on PATH or in standard winget install folders."""
    found = shutil.which(name)
    if found:
        return found

    # Fallback: winget installs Gyan.FFmpeg into %LOCALAPPDATA%\Microsoft\WinGet\Links or Packages
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
        if winget_link.exists():
            return str(winget_link)

        packages_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if packages_dir.exists():
            for match in packages_dir.glob(f"Gyan.FFmpeg*/**/bin/{name}.exe"):
                return str(match)

    return None


def get_ffmpeg_path() -> str:
    path = _find_binary("ffmpeg")
    if not path:
        raise RuntimeError(
            "FFmpeg was not found on your system. Install it with: winget install Gyan.FFmpeg"
        )
    return path


def get_ffprobe_path() -> str:
    path = _find_binary("ffprobe")
    if not path:
        raise RuntimeError(
            "FFprobe was not found on your system. Install FFmpeg with: winget install Gyan.FFmpeg"
        )
    return path


@dataclass
class VideoInfo:
    path: str
    filename: str
    duration: float
    width: int
    height: int
    fps: float
    size_bytes: int
    codec: str = ""

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "filename": self.filename,
            "duration": round(self.duration, 2),
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 2),
            "size_bytes": self.size_bytes,
            "size_mb": round(self.size_bytes / (1024 * 1024), 2),
            "codec": self.codec,
        }


def probe_video(video_path: Path) -> VideoInfo:
    """Return video duration, resolution, fps, and codec via ffprobe."""
    ffprobe = get_ffprobe_path()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    vstream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
        {},
    )
    fmt = data.get("format", {})

    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    codec = str(vstream.get("codec_name") or "")

    fps_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1"
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    except Exception:
        fps = 0.0

    size_bytes = video_path.stat().st_size if video_path.exists() else 0
    return VideoInfo(
        path=str(video_path),
        filename=video_path.name,
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        size_bytes=size_bytes,
        codec=codec,
    )


def detect_caption_box(
    frames: list[np.ndarray],
    bottom_ratio: float = 0.22,
) -> Optional[tuple[float, float, float, float]]:
    """Detect real burned-in white/yellow subtitles in the lower center band and return a tight (x, y, w, h) box.

    Uses strict subtitle criteria (bright white or yellow glyph pixels + dark outline/shadow halo
    + >= 8 uniform-height letters on a centered horizontal baseline) so textured clothing, car
    grilles, grass, and concert lights do NOT trigger false-positive blur.
    """
    if not frames:
        return None

    ratio = min(0.32, max(0.10, float(bottom_ratio)))
    detected_boxes: list[tuple[float, float, float, float]] = []

    for frame in frames:
        h, w = frame.shape[:2]
        if h < 80 or w < 120:
            continue

        roi_y1 = int(h * (1.0 - ratio))
        roi_y2 = int(h * 0.98)
        roi_x1 = int(w * 0.10)
        roi_x2 = int(w * 0.90)
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        if roi.size == 0:
            continue

        target_w = 480
        scale = target_w / max(1, roi.shape[1])
        target_h = max(24, int(round(roi.shape[0] * scale)))
        roi_small = cv2.resize(roi, (target_w, target_h), interpolation=cv2.INTER_AREA)

        hsv = cv2.cvtColor(roi_small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)

        # Subtitle ink mask: crisp bright white (V>=215, S<=55) OR bright yellow (H 15..38, S>=110, V>=200)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        white_mask = (v_ch >= 215) & (s_ch <= 55)
        yellow_mask = (h_ch >= 15) & (h_ch <= 38) & (s_ch >= 110) & (v_ch >= 200)
        ink_mask = ((white_mask | yellow_mask).astype(np.uint8)) * 255

        # Require dark outline/background halo adjacent to bright text (subtitles are readable against dark border/box)
        dilated = cv2.dilate(ink_mask, np.ones((5, 5), np.uint8))
        halo_mask = cv2.subtract(dilated, ink_mask)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
        # (x1, y1, x2, y2, cy, ch)
        candidates: list[tuple[int, int, int, int, float, int]] = []

        for lbl in range(1, num_labels):
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if ch < 8 or ch > int(target_h * 0.48):
                continue
            if cw < 2 or cw > int(target_h * 0.60):
                continue
            if area < 12 or area > cw * ch * 0.92:
                continue
            aspect = cw / max(1, ch)
            if not (0.12 <= aspect <= 2.2):
                continue

            lx = int(stats[lbl, cv2.CC_STAT_LEFT])
            ly = int(stats[lbl, cv2.CC_STAT_TOP])
            pad_x1 = max(0, lx - 2)
            pad_y1 = max(0, ly - 2)
            pad_x2 = min(target_w, lx + cw + 2)
            pad_y2 = min(target_h, ly + ch + 2)
            local_halo = halo_mask[pad_y1:pad_y2, pad_x1:pad_x2] > 0
            if int(local_halo.sum()) < 6:
                continue
            halo_brightness = float(gray[pad_y1:pad_y2, pad_x1:pad_x2][local_halo].mean())
            # Must have strong contrast against immediate dark outline / shadow / dark box
            if halo_brightness > 135.0:
                continue

            candidates.append((lx, ly, lx + cw, ly + ch, float(centroids[lbl][1]), ch))

        if len(candidates) < 8:
            continue

        # Find strongest horizontal text line with uniform letter heights & centered placement
        best_line: list[tuple[int, int, int, int, float, int]] = []
        for _, _, _, _, cy, ch in candidates:
            inline = [
                c
                for c in candidates
                if abs(c[4] - cy) <= max(6.0, ch * 0.45) and 0.55 * ch <= c[5] <= 1.65 * ch
            ]
            if len(inline) > len(best_line):
                best_line = inline

        if len(best_line) < 8:
            continue

        heights = np.array([c[5] for c in best_line], dtype=np.float32)
        if float(heights.std() / max(1.0, float(heights.mean()))) > 0.35:
            continue

        line_x1 = min(c[0] for c in best_line)
        line_x2 = max(c[2] for c in best_line)
        line_span = line_x2 - line_x1
        if line_span < 55.0:
            continue

        # Subtitle lines are centered horizontally (reject off-center corner logos/glare)
        line_center_norm = ((line_x1 + line_x2) * 0.5) / float(target_w)
        if not (0.25 <= line_center_norm <= 0.75):
            continue

        # Include a second uniform caption line directly above/below if present
        line_cy = float(np.mean([c[4] for c in best_line]))
        mean_h = float(heights.mean())
        text_boxes = [
            c
            for c in candidates
            if abs(c[4] - line_cy) <= max(24.0, mean_h * 1.9) and 0.55 * mean_h <= c[5] <= 1.65 * mean_h
        ]

        bx1 = min(c[0] for c in text_boxes)
        by1 = min(c[1] for c in text_boxes)
        bx2 = max(c[2] for c in text_boxes)
        by2 = max(c[3] for c in text_boxes)

        inv_scale = 1.0 / scale
        abs_x1 = roi_x1 + bx1 * inv_scale
        abs_x2 = roi_x1 + bx2 * inv_scale
        abs_y1 = roi_y1 + by1 * inv_scale
        abs_y2 = roi_y1 + by2 * inv_scale

        pad_x = w * 0.025
        pad_y = h * 0.018
        nx1 = max(0.0, (abs_x1 - pad_x) / w)
        nx2 = min(1.0, (abs_x2 + pad_x) / w)
        ny1 = max(0.0, (abs_y1 - pad_y) / h)
        ny2 = min(1.0, (abs_y2 + pad_y) / h)
        detected_boxes.append((nx1, ny1, nx2, ny2))

    # Require at least 65% of sampled frames to confirm captions
    needed = max(1, int(np.ceil(len(frames) * 0.65)))
    if len(detected_boxes) < needed:
        return None

    ux1 = min(b[0] for b in detected_boxes)
    uy1 = min(b[1] for b in detected_boxes)
    ux2 = max(b[2] for b in detected_boxes)
    uy2 = max(b[3] for b in detected_boxes)

    bw = max(0.16, min(0.84, ux2 - ux1))
    bh = max(0.06, min(0.25, uy2 - uy1))
    ux1 = min(ux1, 1.0 - bw)
    uy1 = min(uy1, 1.0 - bh)
    return (round(ux1, 4), round(uy1, 4), round(bw, 4), round(bh, 4))


def detect_burned_in_captions(
    frames: list[np.ndarray],
    bottom_ratio: float = 0.24,
) -> bool:
    """Return True if burned-in captions are detected in the sampled frames."""
    return detect_caption_box(frames, bottom_ratio=bottom_ratio) is not None


def is_still_image_window(frames: list[np.ndarray]) -> bool:
    """Return True if sampled frames are a frozen still photo or Ken Burns pan/zoom slideshow.

    Inspects the center content area (ignoring bottom captions, corner watermarks, and blurred
    vertical-photo pillarboxes) so slideshows with animated text or crossfades are caught while
    real motion video (talking-head podcasts, singing, walking, driving) is ALWAYS preserved.
    """
    if len(frames) < 2:
        return False

    grays: list[np.ndarray] = []
    for f in frames:
        h, w = f.shape[:2]
        # Crop center content zone [12%:78%, 15%:85%] to ignore bottom subtitles & blurred side bars
        if h >= 100 and w >= 140:
            roi = f[int(h * 0.12) : int(h * 0.78), int(w * 0.15) : int(w * 0.85)]
        else:
            roi = f
        small = cv2.resize(roi, (192, 108), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays.append(cv2.GaussianBlur(g, (3, 3), 0))

    still_pairs = 0
    total_pairs = len(grays) - 1

    for i in range(total_pairs):
        g1, g2 = grays[i], grays[i + 1]
        raw_diff = cv2.absdiff(g1, g2)
        p95_raw = float(np.percentile(raw_diff, 95))

        # Case 1: Frozen still frame (even subtle podcast talking moves mouth/head > 8..25 on p95)
        if p95_raw < 4.5:
            still_pairs += 1
            continue

        # Case 2: Ken Burns slideshow (rigid 2D pan/zoom/tilt on a static photo)
        pts1 = cv2.goodFeaturesToTrack(g1, maxCorners=80, qualityLevel=0.05, minDistance=8)
        if pts1 is None or len(pts1) < 8:
            if p95_raw < 6.5:
                still_pairs += 1
            continue

        pts2, status, _ = cv2.calcOpticalFlowPyrLK(g1, g2, pts1, None, winSize=(15, 15), maxLevel=2)
        if pts2 is None or status is None:
            continue

        good1 = pts1[status.ravel() == 1]
        good2 = pts2[status.ravel() == 1]
        if len(good1) < 6:
            continue

        mat, inliers = cv2.estimateAffinePartial2D(
            good1, good2, method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if mat is None or inliers is None:
            continue

        inlier_ratio = float(inliers.sum()) / max(1, len(good1))
        if inlier_ratio < 0.68:
            # Significant non-rigid 3D/subject motion (real video!)
            continue

        warped = cv2.warpAffine(g1, mat, (192, 108), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid_mask = cv2.warpAffine(
            np.full((108, 192), 255, dtype=np.uint8),
            mat,
            (192, 108),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        # Erode mask to ignore newly revealed border pixels from pan/zoom
        valid_mask = cv2.erode(valid_mask, np.ones((15, 15), np.uint8))
        valid_pixels = valid_mask > 0
        if int(valid_pixels.sum()) < 500:
            continue

        aligned_diff = cv2.absdiff(warped, g2)[valid_pixels]
        p95_aligned = float(np.percentile(aligned_diff, 95))
        med_aligned = float(np.median(aligned_diff))
        if p95_aligned < 8.5 and med_aligned < 2.5:
            still_pairs += 1

    # Flag as still-image slideshow when at least 60% of sampled frame pairs are static/Ken Burns
    # (catches photo slideshows even if frame 0 or the final frame had a crossfade transition!)
    needed = max(1, int(np.ceil(total_pairs * 0.6)))
    return still_pairs >= needed


def is_still_image_clip(clip_path: Path, n_samples: int = 5) -> bool:
    """Inspect an already-exported video clip on disk and return True if it is a still-image slideshow."""
    if not clip_path.exists():
        return False
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return False
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 4:
            return False
        idxs = sorted(
            {int(round(f)) for f in np.linspace(max(0, int(total * 0.12)), max(1, int(total * 0.88)), max(3, n_samples))}
        )
        frames: list[np.ndarray] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
        if len(frames) < 2:
            return False
        return is_still_image_window(frames)
    finally:
        cap.release()


def cut_clip(
    input_path: Path,
    start_sec: float,
    duration_sec: float,
    output_path: Path,
    *,
    strip_audio: bool = True,
    export_mode: str = "accurate",
    crf: int = 18,
    preset: str = "veryfast",
    blur_caption_ratio: float = 0.0,
    blur_caption_box: Optional[tuple[float, float, float, float]] = None,
) -> None:
    """Cut a clip with FFmpeg in frame-accurate Filmora mode or stream-copy mode.

    When `blur_caption_box = (x, y, w, h)` (normalized) or `blur_caption_ratio > 0` is given,
    applies a smooth Gaussian blur strictly over the centered/detected subtitle box while
    keeping the rest of the frame untouched and razor-sharp.
    """
    ffmpeg = get_ffmpeg_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_blur = (blur_caption_box is not None) or (blur_caption_ratio > 0.0)

    if export_mode == "copy" and not apply_blur:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration_sec:.3f}",
            "-c:v",
            "copy",
        ]
        if strip_audio:
            cmd.append("-an")
        else:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-movflags", "+faststart", str(output_path)])
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration_sec:.3f}",
        ]
        if apply_blur:
            if blur_caption_box is not None:
                bx, by, bw, bh = blur_caption_box
            else:
                r = min(0.30, max(0.08, float(blur_caption_ratio)))
                # Tight centered subtitle region (64% centered width) instead of entire bottom edge
                bw = 0.64
                bx = 0.18
                bh = r
                by = max(0.0, 0.97 - r)
            # Even pixel dimensions for yuv420p H.264 compatibility (crop uses iw/ih; overlay uses W/H)
            vf = (
                f"split[bg][fg];"
                f"[fg]crop=trunc(iw*{bw:.4f}/2)*2:trunc(ih*{bh:.4f}/2)*2"
                f":trunc(iw*{bx:.4f}/2)*2:trunc(ih*{by:.4f}/2)*2,gblur=sigma=18[b];"
                f"[bg][b]overlay=trunc(W*{bx:.4f}/2)*2:trunc(H*{by:.4f}/2)*2"
            )
            cmd.extend(["-vf", vf])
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
            ]
        )
        if strip_audio:
            cmd.append("-an")
        else:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        cmd.extend(["-movflags", "+faststart", str(output_path)])

    subprocess.run(cmd, check=True, capture_output=True, text=True)


def generate_thumbnail(
    video_path: Path,
    timestamp_sec: float,
    output_image: Path,
    width: int = 480,
) -> bool:
    """Save a JPEG preview thumbnail from a video at timestamp_sec."""
    ffmpeg = get_ffmpeg_path()
    output_image.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        "3",
        str(output_image),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and output_image.exists()
