"""Native Wondershare Filmora 15.1 (.wfp) multi-track project file generator.

Exports a Filmora `.wfp` archive using the Filmora 15.1.2 project schema observed
in a native project created by the installed Filmora version (`vbl 8.1.1.1`):
- Supports multiple Video Tracks (`V1` Main + `V2`, `V3`, ... Overlay video & image tracks).
- Supports Images (`.jpg`, `.png`, `.webp`) using Filmora's exact `media_type=16, streamType=5` schema.
- Supports multiple Audio Tracks (`A1` Voiceover + `A2`, `A3`, ... SFX / Music / extra Voiceovers).
- Preserves exact split cuts (`in_sec`/`out_sec`) and trims made in Director's linear editor.
- Imports ALL extracted clips (`solo_clips/` + `broll_clips/`), images, and SFX/voiceovers
  directly into Filmora's Project Media Bin with real PNG thumbnails — NEVER deleting any clip!
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import subprocess
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .arranger import load_available_clips_for_arranger
from .config import ExtractionConfig, IMAGE_EXTENSIONS
from .extractor import resolve_record_file
from .video_utils import get_ffprobe_path

TICKS_PER_SEC = 10_000_000  # Filmora uses 100-nanosecond ticks (10,000,000 per second)
IMAGE_OFFSET_SEC = 3600.0
IMAGE_OFFSET_TICKS = int(IMAGE_OFFSET_SEC * TICKS_PER_SEC)
# Filmora 15.1.2 native projects supplied as references use a 25 fps timeline.
# Keep generated still-image metadata and timeline settings aligned with that
# native project profile; source video frame rates remain individually probed.
DEFAULT_FPS = 25
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma"}

# Hide flashing console windows for ffprobe on Windows (also slightly faster process startup)
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# Progress callback signature: (stage, done, total, message)
ProgressCallback = Callable[[str, int, int, str], None]

_PROBE_CACHE_VERSION = 1


def _probe_cache_path(cfg: ExtractionConfig) -> Path:
    d = cfg.output_path / ".director"
    d.mkdir(parents=True, exist_ok=True)
    return d / "wfp_probe_cache.json"


def _thumbnail_cache_path(cfg: ExtractionConfig, signature: str) -> Path:
    cache_dir = cfg.output_path / ".director" / "wfp_thumbnail_cache_v1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    return cache_dir / f"{key}.png"


def _load_probe_cache(cfg: ExtractionConfig) -> dict[str, Any]:
    p = _probe_cache_path(cfg)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("version") == _PROBE_CACHE_VERSION:
                entries = raw.get("entries")
                if isinstance(entries, dict):
                    return entries
        except Exception:
            pass
    return {}


def _save_probe_cache(cfg: ExtractionConfig, entries: dict[str, Any]) -> None:
    try:
        _probe_cache_path(cfg).write_text(
            json.dumps({"version": _PROBE_CACHE_VERSION, "entries": entries}),
            encoding="utf-8",
        )
    except Exception:
        pass


def _media_signature(p: Path) -> str:
    st = p.stat()
    return f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def _braced_guid() -> str:
    raw = str(uuid.uuid4())
    parts = raw.split("-")
    return "{" + f"{parts[0].upper()}-{parts[1].upper()}-{parts[2].lower()}-{parts[3].upper()}-{parts[4].upper()}" + "}"


def _plain_uuid() -> str:
    return str(uuid.uuid4())


def _b64_str(text: str, pad_to: int = 0) -> tuple[str, int]:
    b = text.encode("utf-8")
    if pad_to > 0:
        if len(b) < pad_to:
            b = b + b"\x00" * (pad_to - len(b))
        else:
            b = b[:pad_to]
    return base64.b64encode(b).decode("ascii"), len(b)


def _b64_u32(val: int) -> tuple[str, int]:
    b = struct.pack("<I", val)
    return base64.b64encode(b).decode("ascii"), 4


def _b64_bytes(b: bytes) -> tuple[str, int]:
    return base64.b64encode(b).decode("ascii"), len(b)


def _ud_entry(key: int, data_b64: str, size: int) -> dict[str, Any]:
    return {"data": data_b64, "key": key, "size": size}


def _to_filmora_path(p: Path) -> str:
    return str(p.resolve()).replace("\\", "/")


def _file_md5(p: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.md5()
    try:
        with p.open("rb") as f:
            h.update(f.read(max_bytes))
    except Exception:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()


def _probe_media_streams(path: Path) -> dict[str, Any]:
    """Probe exact video, audio, or image metadata for Filmora media.json & resources."""
    ext = path.suffix.lower()
    mtime = int(path.stat().st_mtime) if path.exists() else int(time.time())

    if ext in IMAGE_EXTENSIONS:
        img = cv2.imread(str(path))
        h, w = (img.shape[:2] if img is not None else (DEFAULT_HEIGHT, DEFAULT_WIDTH))
        return {
            "is_image": True,
            "duration": 5.0,
            "ticks": 50_000_000,
            "bitrate": 0,
            "has_video": True,
            "has_audio": False,
            "width": int(w),
            "height": int(h),
            "fps_num": DEFAULT_FPS,
            "fps_den": 1,
            "fps": float(DEFAULT_FPS),
            "total_frames": 0,
            "v_bitrate": 0,
            "v_stream_id": 0,
            "a_sample_rate": 44100,
            "a_channels": 2,
            "a_bitrate": 0,
            "a_stream_id": 0,
            "a_codec": "",
            "mtime": mtime,
        }

    ffprobe = get_ffprobe_path()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=_SUBPROCESS_FLAGS)
    data = json.loads(res.stdout)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = float(fmt.get("duration") or 0.0)
    if duration <= 0 and vstream:
        duration = float(vstream.get("duration") or 0.0)
    if duration <= 0 and astream:
        duration = float(astream.get("duration") or 0.0)

    bitrate = int(fmt.get("bit_rate") or 0)

    fps_num, fps_den = DEFAULT_FPS, 1
    width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT
    v_bitrate = bitrate
    v_stream_id = 0
    if vstream:
        width = int(vstream.get("width") or DEFAULT_WIDTH)
        height = int(vstream.get("height") or DEFAULT_HEIGHT)
        v_bitrate = int(vstream.get("bit_rate") or bitrate or 2_000_000)
        v_stream_id = int(vstream.get("index") or 0)
        fps_str = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "30/1"
        try:
            n_s, d_s = fps_str.split("/")
            n_i, d_i = int(n_s), int(d_s)
            if n_i > 0 and d_i > 0:
                fps_num, fps_den = n_i, d_i
        except Exception:
            pass

    a_sample_rate = 44100
    a_channels = 2
    a_bitrate = 192000
    a_stream_id = 1 if vstream else 0
    a_codec = ""
    if astream:
        a_sample_rate = int(astream.get("sample_rate") or 44100)
        a_channels = int(astream.get("channels") or 2)
        a_bitrate = int(astream.get("bit_rate") or bitrate or 192000)
        a_stream_id = int(astream.get("index") or (1 if vstream else 0))
        a_codec = str(astream.get("codec_name") or "").lower()

    fps_val = fps_num / max(1, fps_den)
    total_frames = max(1, int(round(duration * fps_val))) if vstream else 0

    return {
        "is_image": False,
        "duration": max(0.05, duration),
        "ticks": max(1, int(round(max(0.05, duration) * TICKS_PER_SEC))),
        "bitrate": bitrate or v_bitrate or a_bitrate or 2_000_000,
        "has_video": vstream is not None,
        "has_audio": astream is not None,
        "width": width,
        "height": height,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": fps_val,
        "total_frames": total_frames,
        "v_bitrate": v_bitrate,
        "v_stream_id": v_stream_id,
        "a_sample_rate": a_sample_rate,
        "a_channels": a_channels,
        "a_bitrate": a_bitrate,
        "a_stream_id": a_stream_id,
        "a_codec": a_codec,
        "mtime": mtime,
    }


def _make_thumbnail_png_bytes(
    path: Path,
    cached_jpg: Optional[Path] = None,
    is_audio: bool = False,
    is_image: bool = False,
) -> bytes:
    """Return a clean PNG thumbnail matching Filmora's thumbnail.png inside each Media folder."""
    if is_audio:
        img = np.full((180, 320, 3), (26, 29, 32), dtype=np.uint8)
        for x in range(28, 292, 8):
            bar_h = int(18 + 46 * abs(np.sin(x * 0.09)) * abs(np.cos(x * 0.03)))
            cv2.rectangle(img, (x, 90 - bar_h), (x + 4, 90 + bar_h), (194, 214, 32), -1)
        ok, buf = cv2.imencode(".png", img)
        return buf.tobytes() if ok else b""

    img = None
    if is_image and path.exists():
        img = cv2.imread(str(path))
    if img is None and cached_jpg and cached_jpg.exists():
        img = cv2.imread(str(cached_jpg))
    if img is None and path.exists() and not is_image:
        cap = cv2.VideoCapture(str(path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 4:
                cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
            ok, fr = cap.read()
            if ok and fr is not None:
                img = fr
        finally:
            cap.release()
    if img is None:
        img = np.full((180, 320, 3), (24, 28, 32), dtype=np.uint8)
    else:
        h, w = img.shape[:2]
        if w > 320:
            nh = max(32, int(round(h * (320.0 / w))))
            img = cv2.resize(img, (320, nh), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def _build_audio_fourcc_and_desc(ext: str, codec: str) -> tuple[int, int, str]:
    ext_l = ext.lower()
    if ext_l == ".wav" or "pcm" in codec:
        return 1179011410, 1, "PCM"
    if ext_l == ".mp3" or "mp3" in codec:
        return 3371117, 859918413, "mp3 MPEG layer-2, layer-3"
    return 1836020585, 541278529, "Advanced Audio Codec"


def _build_container_fourcc(ext: str) -> int:
    """Return the container FOURCC used by Filmora 15 in media records."""
    return 540299341 if ext.lower() == ".mp4" else 1836020585


def _build_media_json(path: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Build `ProjectFolder/Medias/{GUID}/media.json` matching Filmora 15 schema."""
    fpath = _to_filmora_path(path)
    ticks = meta["ticks"]

    if meta.get("is_image"):
        return {
            "version": "1.1.7",
            "file_name": fpath,
            "sourceInfo": {
                "basicInfo": {
                    "streamType": 5,
                    "fourCC": 1195724874,
                    "mediaLength": 0,
                    "programCount": 0,
                    "videoStreamCount": 1,
                    "audioStreamCount": 0,
                    "subPicStreamCount": 0,
                    "bitRate": 0,
                    "createDate": 0,
                },
                "vidStreamInfos": [
                    {
                        "vidStreamId": 0,
                        "fourCC": 0,
                        "streamLength": 0,
                        "bitRate": 0,
                        "startTimestamp": 0,
                        "timestampOffset": 0,
                        "videoScanType": 0,
                        "width": meta["width"],
                        "height": meta["height"],
                        "frameRate": {"den": 1, "num": DEFAULT_FPS},
                        "maxFrameRate": {"den": 1, "num": DEFAULT_FPS},
                        "totalFrames": 0,
                        "xRatio": meta["width"],
                        "yRatio": meta["height"],
                        "rotation": 0,
                        "flipType": 0,
                        "gpsLatitude": 0.0,
                        "gpsLongitude": 0.0,
                        "cameraMaker": "None",
                        "cameraModel": "None",
                        "exposureTime": 0.0,
                        "premultiAlphaTypePhoto": -1,
                        "transferCharacteristics": 0,
                        "maxGopSize": -1,
                        "lastframeRate": {"den": 1, "num": DEFAULT_FPS},
                        "alphaChannel": 0,
                        "isDolbyVision": 0,
                        "colorSpaceSource": 0,
                    }
                ],
                "recordInfos": {},
            },
        }

    if not meta["has_video"] and meta["has_audio"]:
        c_fcc, s_fcc, desc = _build_audio_fourcc_and_desc(path.suffix, meta["a_codec"])
        return {
            "version": "1.1.7",
            "file_name": fpath,
            "sourceInfo": {
                "basicInfo": {
                    "streamType": 3,
                    "fourCC": c_fcc,
                    "mediaLength": ticks,
                    "programCount": 1,
                    "videoStreamCount": 0,
                    "audioStreamCount": 1,
                    "subPicStreamCount": 0,
                    "bitRate": meta["a_bitrate"],
                    "createDate": -1,
                },
                "audStreamInfos": [
                    {
                        "audStreamId": meta["a_stream_id"],
                        "fourCC": s_fcc,
                        "streamLength": ticks,
                        "sampleRate": meta["a_sample_rate"],
                        "channels": meta["a_channels"],
                        "layout": 0,
                        "duration": round(meta["duration"], 3),
                        "bytesPerSecond": max(1000, meta["a_bitrate"] // 8),
                        "bitRate": meta["a_bitrate"],
                        "bitDepth": 16,
                        "description": desc,
                    }
                ],
                "recordInfos": {},
            },
        }

    vid_info = {
        "vidStreamId": meta["v_stream_id"],
        "fourCC": 875967048,
        "streamLength": ticks,
        "bitRate": meta["v_bitrate"],
        "startTimestamp": 0,
        "timestampOffset": 0,
        "videoScanType": 2,
        "width": meta["width"],
        "height": meta["height"],
        "frameRate": {"den": meta["fps_den"], "num": meta["fps_num"]},
        "maxFrameRate": {"den": 1000, "num": int(round(meta["fps"] * 1000))},
        "totalFrames": meta["total_frames"],
        # Filmora stores the source dimensions in these fields (for example
        # 1920/1080), rather than a normalized 16:9 ratio.
        "xRatio": meta["width"],
        "yRatio": meta["height"],
        "rotation": 0,
        "flipType": 0,
        "gpsLatitude": 0.0,
        "gpsLongitude": 0.0,
        "cameraMaker": "None",
        "cameraModel": "None",
        "exposureTime": 0.0,
        "premultiAlphaTypePhoto": -1,
        "transferCharacteristics": 0,
        "maxGopSize": 150,
        "lastframeRate": {"den": meta["fps_den"], "num": meta["fps_num"]},
        "alphaChannel": 0,
        "isDolbyVision": 0,
        "colorSpaceSource": 0,
    }
    source_info: dict[str, Any] = {
        "basicInfo": {
            "streamType": 2,
            "fourCC": _build_container_fourcc(path.suffix),
            "mediaLength": ticks,
            "programCount": 1,
            "videoStreamCount": 1,
            "audioStreamCount": 1 if meta["has_audio"] else 0,
            "subPicStreamCount": 0,
            "bitRate": meta["bitrate"],
            "createDate": -1,
        },
        "vidStreamInfos": [vid_info],
        "recordInfos": {},
    }
    if meta["has_audio"]:
        _, s_fcc, desc = _build_audio_fourcc_and_desc(path.suffix, meta["a_codec"])
        source_info["audStreamInfos"] = [
            {
                "audStreamId": meta["a_stream_id"],
                "fourCC": s_fcc,
                "streamLength": ticks,
                "sampleRate": meta["a_sample_rate"],
                "channels": meta["a_channels"],
                "layout": 0,
                "duration": round(meta["duration"], 3),
                "bytesPerSecond": max(1000, meta["a_bitrate"] // 8),
                "bitRate": meta["a_bitrate"],
                "bitDepth": 16,
                "description": desc,
            }
        ]
    return {"version": "1.1.7", "file_name": fpath, "sourceInfo": source_info}


def _build_wesproj_resource(path: Path, meta: dict[str, Any], source_uuid: str) -> dict[str, Any]:
    file_url = "file:/" + _to_filmora_path(path)
    ticks = meta["ticks"]

    if meta.get("is_image"):
        return {
            "AIGCMeta": {"data": "", "size": 0},
            "audioStreamCount": 0,
            "bitRate": 0,
            "createDate": 0,
            "filename": file_url,
            "fourCC": 1195724874,
            "mediaLength": 0,
            "modifyDate": 0,
            "programCount": 0,
            "sourceUuid": source_uuid,
            "streamType": 5,
            "subPicStreamCount": 0,
            "vidStreamInfo": [
                {
                    "alphaChannel": 0,
                    "bitRate": 0,
                    "bitsDepth": 24,
                    "cameraMaker": "None",
                    "cameraModel": "None",
                    "colorChromesubsampling": 0,
                    "colorPrimary": 0,
                    "colorRange": 0,
                    "colorSpace": 0,
                    "colorSpaceSource": 0,
                    "exposureTime": 0.0,
                    "flipType": 0,
                    "fourCC": 0,
                    "frameRate": {"den": 1, "num": DEFAULT_FPS},
                    "gpsLatitude": 0.0,
                    "gpsLongitude": 0.0,
                    "height": meta["height"],
                    "isDolbyVision": 0,
                    "matrixCoefficients": 0,
                    "maxFrameRate": {"den": 1, "num": DEFAULT_FPS},
                    "maxGopSize": -1,
                    "rotation": 0,
                    "startTimestamp": 0,
                    "streamLength": 0,
                    "timestampOffset": 0,
                    "totalFrames": 0,
                    "transferCharacteristics": 0,
                    "vidStreamId": 0,
                    "ViewsCount": 0,
                    "videoScanType": 0,
                    "width": meta["width"],
                    "xRatio": meta["width"],
                    "yRatio": meta["height"],
                }
            ],
            "videoStreamCount": 1,
        }

    if not meta["has_video"] and meta["has_audio"]:
        c_fcc, s_fcc, desc = _build_audio_fourcc_and_desc(path.suffix, meta["a_codec"])
        return {
            "AIGCMeta": {"data": "", "size": 0},
            "audStreamInfo": [
                {
                    "audStreamId": meta["a_stream_id"],
                    "bitDepth": 16,
                    "bitRate": meta["a_bitrate"],
                    "bytesPerSecond": max(1000, meta["a_bitrate"] // 8),
                    "channels": meta["a_channels"],
                    "description": desc,
                    "duration": round(meta["duration"], 3),
                    "fourCC": s_fcc,
                    "layout": 0,
                    "sampleRate": meta["a_sample_rate"],
                    "streamLength": ticks,
                    "audLang": "",
                }
            ],
            "audioStreamCount": 1,
            "bitRate": meta["a_bitrate"],
            "createDate": -1,
            "filename": file_url,
            "fourCC": c_fcc,
            "mediaLength": ticks,
            "modifyDate": meta["mtime"],
            "programCount": 1,
            "sourceUuid": source_uuid,
            "streamType": 3,
            "subPicStreamCount": 0,
            "videoStreamCount": 0,
        }

    res: dict[str, Any] = {
        "AIGCMeta": {"data": "", "size": 0},
        "audioStreamCount": 1 if meta["has_audio"] else 0,
        "bitRate": meta["bitrate"],
        "createDate": -1,
        "filename": file_url,
        "fourCC": _build_container_fourcc(path.suffix),
        "mediaLength": ticks,
        "modifyDate": meta["mtime"],
        "programCount": 1,
        "sourceUuid": source_uuid,
        "streamType": 2,
        "subPicStreamCount": 0,
        "vidStreamInfo": [
            {
                "alphaChannel": 0,
                "bitRate": meta["v_bitrate"],
                "bitsDepth": 24,
                "cameraMaker": "",
                "cameraModel": "",
                "colorChromesubsampling": 0,
                "colorPrimary": 0,
                "colorRange": 0,
                "colorSpace": 0,
                "colorSpaceSource": 0,
                "exposureTime": 0.0,
                "flipType": 0,
                "fourCC": 875967048,
                "frameRate": {"den": meta["fps_den"], "num": meta["fps_num"]},
                "gpsLatitude": 0.0,
                "gpsLongitude": 0.0,
                "height": meta["height"],
                "isDolbyVision": 0,
                "matrixCoefficients": 0,
                "maxFrameRate": {"den": 1000, "num": int(round(meta["fps"] * 1000))},
                "maxGopSize": 150,
                "rotation": 0,
                "startTimestamp": 0,
                "streamLength": ticks,
                "timestampOffset": 0,
                "totalFrames": meta["total_frames"],
                "transferCharacteristics": 0,
                "vidStreamId": meta["v_stream_id"],
                "ViewsCount": 1,
                "videoScanType": 2,
                "width": meta["width"],
                # Filmora writes source dimensions here, not a normalized ratio.
                "xRatio": meta["width"],
                "yRatio": meta["height"],
            }
        ],
        "videoStreamCount": 1,
    }
    if meta["has_audio"]:
        _, s_fcc, desc = _build_audio_fourcc_and_desc(path.suffix, meta["a_codec"])
        res["audStreamInfo"] = [
            {
                "audStreamId": meta["a_stream_id"],
                "bitDepth": 16,
                "bitRate": meta["a_bitrate"],
                "bytesPerSecond": max(1000, meta["a_bitrate"] // 8),
                "channels": meta["a_channels"],
                "description": desc,
                "duration": round(meta["duration"], 3),
                "fourCC": s_fcc,
                "layout": 0,
                "sampleRate": meta["a_sample_rate"],
                "streamLength": ticks,
                "audLang": "",
            }
        ]
    return res


def _build_speed_param(total_time: float, rate: float = 1.0) -> str:
    payload = (
        f'{{"Version": 2,"ParameterType": 0,"keyframeSets": ['
        f'{{"_time": 0.0,"Interpolation": 6,"_value": {rate:.6f}}},'
        f'{{"_time": {total_time:.8f},"Interpolation": 6,"_value": {rate:.6f}}}],'
        f'"_totalTime": {total_time:.8f}}}'
    )
    md5 = hashlib.md5(payload.encode("utf-8")).hexdigest()
    return (
        f'{{"Version": 2,"ParameterType": 0,"keyframeSets": ['
        f'{{"_time": 0.0,"Interpolation": 6,"_value": {rate:.6f}}},'
        f'{{"_time": {total_time:.8f},"Interpolation": 6,"_value": {rate:.6f}}}],'
        f'"MD5": "{md5}","_totalTime": {total_time:.8f}}}'
    )


def _build_video_clip_node(
    *,
    path: Path,
    meta: dict[str, Any],
    media_id: str,
    source_uuid: str,
    tl_begin_sec: float,
    tl_end_sec: float,
    explicit_in_sec: Optional[float] = None,
    explicit_out_sec: Optional[float] = None,
) -> tuple[dict[str, Any], str]:
    """Build a Filmora 15 Video or Image Track clip node + its clip_guid for extra.json."""
    fpath = _to_filmora_path(path)
    file_url = "file:/" + fpath
    clip_guid = _braced_guid()
    stem = path.stem

    beat_dur = max(0.15, tl_end_sec - tl_begin_sec)
    is_image = bool(meta.get("is_image"))

    if is_image:
        in_sec = IMAGE_OFFSET_SEC
        out_sec = IMAGE_OFFSET_SEC + beat_dur
        in_ticks = IMAGE_OFFSET_TICKS
        out_ticks = IMAGE_OFFSET_TICKS + max(1000, int(round(beat_dur * TICKS_PER_SEC)))
        speed_total = 86400.0
        rate = 1.0
        ud_key1 = 4
        ud_key103 = 3
    else:
        src_dur = meta["duration"]
        if explicit_in_sec is not None and explicit_out_sec is not None and explicit_out_sec > explicit_in_sec:
            in_sec = max(0.0, min(src_dur - 0.05, explicit_in_sec))
            out_sec = max(in_sec + 0.05, min(src_dur, explicit_out_sec))
            span = out_sec - in_sec
            rate = 1.0 if abs(span - beat_dur) < 0.08 else max(0.45, min(2.0, span / beat_dur))
        elif src_dur >= beat_dur:
            in_sec = max(0.0, (src_dur - beat_dur) * 0.25)
            out_sec = min(src_dur, in_sec + beat_dur)
            rate = 1.0
        else:
            in_sec = 0.0
            out_sec = src_dur
            rate = max(0.45, src_dur / beat_dur)
        in_ticks = int(round(in_sec * TICKS_PER_SEC))
        out_ticks = max(in_ticks + 1000, int(round(out_sec * TICKS_PER_SEC)))
        speed_total = src_dur
        ud_key1 = 1
        ud_key103 = 2

    tl_begin_ticks = int(round(tl_begin_sec * TICKS_PER_SEC))
    tl_end_ticks = max(tl_begin_ticks + 1000, int(round(tl_end_sec * TICKS_PER_SEC)))

    crop_guid_b64, crop_guid_sz = _b64_str(_braced_guid(), pad_to=64)
    tf_guid_b64, tf_guid_sz = _b64_str(_braced_guid(), pad_to=64)
    one_b64, one_sz = _b64_bytes(b"\x01")
    ver_b64, ver_sz = _b64_str("1.0")
    k36878_b64, k36878_sz = _b64_bytes(b"1\x00")

    stylizer_1 = json.dumps(
        {
            "effectList": [
                {
                    "enable": False,
                    "id": "video/effect/ai_image_stylizer",
                    "paramList": [
                        {"fxParam": {"paramType": 6, "unValue": fpath, "valid": True}, "name": "OriginPath"}
                    ],
                    "userData": [],
                }
            ]
        },
        separators=(",", ":"),
    )
    stylizer_2 = json.dumps(
        {
            "effectList": [
                {
                    "enable": False,
                    "id": "video/effect/ai_image_video_stylizer",
                    "paramList": [
                        {"fxParam": {"paramType": 6, "unValue": fpath, "valid": True}, "name": "OriginPath"}
                    ],
                    "userData": [],
                }
            ]
        },
        separators=(",", ":"),
    )

    clip_node = {
        "backgroundFillBluredness": 20,
        "effectChainList": [
            {
                "effectList": [
                    {
                        "display": "crop-pan-zoom",
                        "id": "video/effect/crop-pan-zoom",
                        "thisUId": _plain_uuid(),
                        "type": 3,
                        "userData": [
                            _ud_entry(3, crop_guid_b64, crop_guid_sz),
                            _ud_entry(7, one_b64, one_sz),
                        ],
                    },
                    {
                        "display": "transform",
                        "id": "video/effect/transform",
                        "paramList": [
                            {"fxParam": {"paramType": 5, "unValue": 1186339}, "name": "dwValue"}
                        ],
                        "thisUId": _plain_uuid(),
                        "type": 3,
                        "userData": [
                            _ud_entry(15005, ver_b64, ver_sz),
                            _ud_entry(3, tf_guid_b64, tf_guid_sz),
                            _ud_entry(7, one_b64, one_sz),
                            _ud_entry(36878, k36878_b64, k36878_sz),
                        ],
                    },
                ],
                "name": "Basic",
            },
            {"effectList": [], "name": "Effect"},
            {"effectList": [], "name": "_wes_hold_effectchain_"},
        ],
        "filename": file_url,
        "image_denoise": {"cache_mode": 0, "sigma": 20.0, "status": 0, "version": 1.0},
        "inPoint": in_ticks,
        "outPoint": out_ticks,
        "picSequence": False,
        "pipBuf": '{"Algorithm":"Bilinear","BlendMode":0,"BlenderName":"video/blender/simple-pip","Enable":true,"Opacity":100.0}',
        "pipBufSize": 110,
        "sourceUuid": source_uuid,
        "speed": {
            "offset": round(in_sec, 6),
            "offsetEnd": round(out_sec, 6),
            "reverse": False,
            "speedParam": _build_speed_param(speed_total, rate=rate),
        },
        "stabilization": {"cache_mode": 0, "smooth": 5.0, "status": 0, "version": 1.0},
        "stabilizeAnalysisData": None,
        "streamId": meta["v_stream_id"],
        "thisUId": _plain_uuid(),
        "tlBegin": tl_begin_ticks,
        "tlEnd": tl_end_ticks,
        "type": 1,
        "userData": [
            _ud_entry(102, *_b64_u32(0)),
            _ud_entry(103, *_b64_u32(ud_key103)),
            _ud_entry(1, *_b64_u32(ud_key1)),
            _ud_entry(73, *_b64_str(stylizer_1)),
            _ud_entry(50, *_b64_str(stem)),
            _ud_entry(2, *_b64_u32(0)),
            _ud_entry(10, *_b64_str(media_id)),
            _ud_entry(74, *_b64_str(stylizer_2)),
            _ud_entry(3, *_b64_str(clip_guid, pad_to=64)),
            _ud_entry(6, *_b64_u32(0)),
        ],
    }
    return clip_node, clip_guid


def _build_audio_clip_node(
    *,
    path: Path,
    meta: dict[str, Any],
    media_id: str,
    source_uuid: str,
    tl_begin_sec: float = 0.0,
    tl_end_sec: Optional[float] = None,
    explicit_in_sec: float = 0.0,
    explicit_out_sec: Optional[float] = None,
    main_track: bool = False,
) -> tuple[dict[str, Any], str]:
    file_url = "file:/" + _to_filmora_path(path)
    clip_guid = _braced_guid()
    stem = path.stem
    src_dur = meta["duration"]

    in_sec = max(0.0, min(src_dur - 0.05, explicit_in_sec))
    out_sec = min(src_dur, explicit_out_sec if (explicit_out_sec is not None and explicit_out_sec > in_sec) else src_dur)
    span_dur = max(0.1, out_sec - in_sec)
    end_sec = tl_end_sec if (tl_end_sec is not None and tl_end_sec > tl_begin_sec) else (tl_begin_sec + span_dur)

    in_ticks = int(round(in_sec * TICKS_PER_SEC))
    out_ticks = max(in_ticks + 1000, int(round(out_sec * TICKS_PER_SEC)))
    tl_begin_ticks = int(round(max(0.0, tl_begin_sec) * TICKS_PER_SEC))
    tl_end_ticks = max(tl_begin_ticks + 1000, int(round(end_sec * TICKS_PER_SEC)))

    one_b64, one_sz = _b64_bytes(b"\x01")
    empty_kf = '{"Version": 2,"ParameterType": 0,"keyframeSets": [],"MD5":"d41d8cd98f00b204e9800998ecf8427e"}'

    def _aud_fx(display: str, fx_id: str, enabled: Optional[bool] = None) -> dict[str, Any]:
        g_b64, g_sz = _b64_str(_braced_guid(), pad_to=64)
        obj: dict[str, Any] = {
            "display": display,
            "id": fx_id,
            "thisUId": _plain_uuid(),
            "type": 3,
            "userData": [_ud_entry(3, g_b64, g_sz), _ud_entry(7, one_b64, one_sz)],
        }
        if enabled is not None:
            obj["enable"] = enabled
        return obj

    follow_effects = []
    if main_track:
        follow_effects.append(_aud_fx("clip_volume", "audio/effect/clip_volume"))
    follow_effects.extend(
        [
            _aud_fx("change_channel", "audio/effect/change_channel"),
            _aud_fx("volume", "audio/effect/volume"),
            _aud_fx("ducking", "audio/effect/ducking", enabled=False),
            _aud_fx("fade", "audio/effect/fade"),
        ]
    )
    if main_track:
        follow_effects.append(_aud_fx("equalizer", "audio/effect/equalizer"))

    clip_node = {
        "audioDuckingframe": {"parameter": empty_kf},
        "denoiseV3Strength": 50.0,
        "effectChainList": [
            {"effectList": [], "name": "Basic"},
            {"effectList": follow_effects, "name": "BasicFollow"},
            {"effectList": [], "name": "Effect"},
            {"effectList": [], "name": "_wes_hold_effectchain_"},
        ],
        "filename": file_url,
        "inPoint": in_ticks,
        "outPoint": out_ticks,
        "sourceUuid": source_uuid,
        "speed": {
            "offset": round(in_sec, 6),
            "offsetEnd": round(out_sec, 6),
            "reverse": False,
            "speedParam": _build_speed_param(src_dur, rate=1.0),
        },
        "streamId": meta["a_stream_id"],
        "thisUId": _plain_uuid(),
        "tlBegin": tl_begin_ticks,
        "tlEnd": tl_end_ticks,
        "type": 2,
        "userData": [
            _ud_entry(6, *_b64_u32(0)),
            _ud_entry(102, *_b64_u32(0)),
            _ud_entry(103, *_b64_u32(4)),
            _ud_entry(50, *_b64_str(stem)),
            _ud_entry(2, *_b64_u32(0)),
            _ud_entry(10, *_b64_str(media_id)),
            _ud_entry(3, *_b64_str(clip_guid, pad_to=64)),
            _ud_entry(1, *_b64_u32(2)),
        ],
        "volumeKeyframe": {"parameter": empty_kf},
    }
    return clip_node, clip_guid


def _serialize_medias_info_json(
    media_ids_in_folder: list[str],
    timeline_media_id: str,
    media_items: dict[str, Any],
) -> str:
    folder_entries = ",".join(f'"media_item":{json.dumps(mid)}' for mid in media_ids_in_folder)
    media_items_json = json.dumps(media_items, ensure_ascii=False, separators=(",", ":"))
    return (
        '{"media_structure":{"visible":"true","SerializeDataOnlyProjectUsered":"false","Folder":{'
        '"visible":"true","SerializeDataOnlyProjectUsered":"false",'
        f"{folder_entries}"
        '},"media_item":'
        f"{json.dumps(timeline_media_id)}"
        '},"media_items":'
        f"{media_items_json}"
        "}"
    )


def _validate_wfp_archive(path: Path) -> None:
    """Reject incomplete/corrupt packages before presenting them as Filmora projects.

    This checks the archive and cross-file references that we can verify locally.
    It does not claim to replace opening the file in the matching Filmora build.
    """
    required = {
        "ProjectFolder/project_info.json",
        "ProjectFolder/Medias/medias_info.json",
        "ProjectFolder/Anon/AppData/Windows/functionExtraData.json",
    }
    with zipfile.ZipFile(path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member:
            raise ValueError(f"Filmora project archive has a corrupt member: {bad_member}")
        names = set(zf.namelist())
        missing = required - names
        if missing:
            raise ValueError(f"Filmora project archive is missing required entries: {', '.join(sorted(missing))}")

        project_info = json.loads(zf.read("ProjectFolder/project_info.json"))
        media_index = json.loads(zf.read("ProjectFolder/Medias/medias_info.json"))
        timeline_media_id = project_info.get("timeline_mediaId")
        if not timeline_media_id:
            raise ValueError("Filmora project metadata has no timeline media ID")
        timeline_path = f"ProjectFolder/Medias/{timeline_media_id}/timeline.wesproj"
        if timeline_path not in names:
            raise ValueError("Filmora project archive is missing its timeline")
        timeline = json.loads(zf.read(timeline_path))
        if not isinstance(timeline.get("serializationVersion"), str):
            raise ValueError("Filmora timeline serializationVersion must be stored as a string")
        timelines = timeline.get("timelineInfos") or []
        if len(timelines) != 1:
            raise ValueError("Filmora project must contain exactly one timeline")

        media_items = media_index.get("media_items") or {}
        resources = timeline.get("resources") or []
        resource_ids = {r.get("sourceUuid") for r in resources if r.get("sourceUuid")}
        clip_count = 0
        for track in timelines[0].get("trackInfos") or []:
            for clip in track.get("clipList") or []:
                clip_count += 1
                if clip.get("sourceUuid") not in resource_ids:
                    raise ValueError("Filmora timeline clip references a missing media resource")
                media_id_entry = next(
                    (entry for entry in clip.get("userData") or [] if entry.get("key") == 10),
                    None,
                )
                if media_id_entry:
                    try:
                        media_id = base64.b64decode(media_id_entry["data"]).decode("utf-8").rstrip("\x00")
                    except (KeyError, ValueError, UnicodeDecodeError) as exc:
                        raise ValueError("Filmora timeline clip has invalid media-bin metadata") from exc
                    if media_id not in media_items:
                        raise ValueError("Filmora timeline clip references a missing media-bin item")
        if clip_count == 0:
            raise ValueError("Filmora project timeline contains no clips")

        for media_id in media_items:
            if media_id == timeline_media_id:
                continue
            media_json = f"ProjectFolder/Medias/{media_id}/media.json"
            if media_json not in names:
                raise ValueError(f"Filmora media item has no media metadata: {media_id}")


def export_filmora_wfp_project(
    cfg: ExtractionConfig,
    timeline_items: list[dict[str, Any]],
    *,
    voiceover_path: Optional[Path] = None,
    project_name: Optional[str] = None,
    video_tracks: Optional[list[dict[str, Any]]] = None,
    audio_tracks: Optional[list[dict[str, Any]]] = None,
    assets_dir: Optional[Path] = None,
    voiceover_dir: Optional[Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Generate a native Filmora 15 `.wfp` multi-track project with all timeline media."""

    def _report(stage: str, done: int, total: int, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(stage, done, total, msg)
            except Exception:
                pass

    _report("prepare", 0, 1, "Collecting timeline clips & media...")
    eff_v_tracks = video_tracks if (video_tracks and any(t.get("clips") for t in video_tracks)) else [
        {"id": "V1", "name": "V1", "clips": timeline_items}
    ]
    eff_a_tracks = audio_tracks if (audio_tracks and any(t.get("clips") for t in audio_tracks)) else []

    if not any(t.get("clips") for t in eff_v_tracks) and not any(t.get("clips") for t in eff_a_tracks):
        raise ValueError("Timeline is empty. Auto-Arrange or drag clips onto the timeline first.")

    now_ts = int(time.time())
    raw_name = (project_name or f"{cfg.input_path.name}_RoughCut").strip()
    safe_proj_name = re.sub(r'[<>:"/\\|?*]+', "_", raw_name).strip(" ._") or "Director_RoughCut"

    export_dir = cfg.input_path / "rough_cut_clips"
    export_dir.mkdir(parents=True, exist_ok=True)
    wfp_path = export_dir / f"{safe_proj_name}.wfp"

    project_guid = _braced_guid()
    timeline_media_id = _braced_guid()
    timeline_uuid = _braced_guid()
    timeline_user_guid = _braced_guid()
    thumbs_dir = cfg.output_path / ".director" / "thumbs"

    # 1. Gather EVERY extracted clip (used + unused), uploaded image, and uploaded SFX/voiceover!
    all_library_clips = load_available_clips_for_arranger(cfg)
    path_by_filename: dict[str, Path] = {}
    thumb_by_filename: dict[str, Optional[Path]] = {}
    library_clip_names: set[str] = set()

    for c in all_library_clips:
        fname = str(c.get("filename") or "")
        fpath = resolve_record_file(c, cfg.output_path, cfg.broll_output_path)
        if fname and fpath.exists():
            path_by_filename[fname] = fpath.resolve()
            thumb_by_filename[fname] = (thumbs_dir / str(c.get("thumbnail") or "")) if c.get("thumbnail") else None
            library_clip_names.add(fname)

    # Also gather all uploaded editor images & SFX/audio assets
    asset_paths: dict[str, Path] = {}
    if assets_dir and assets_dir.exists():
        for p in sorted(assets_dir.iterdir()):
            if p.is_file() and (p.suffix.lower() in IMAGE_EXTENSIONS or p.suffix.lower() in AUDIO_EXTS):
                asset_paths[p.name] = p.resolve()
    if voiceover_dir and voiceover_dir.exists():
        for p in sorted(voiceover_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                asset_paths.setdefault(p.name, p.resolve())

    def _resolve_any_media_path(fname: str) -> Optional[Path]:
        if fname in path_by_filename:
            return path_by_filename[fname]
        if fname in asset_paths:
            return asset_paths[fname]
        cand = cfg.output_path / fname
        if cand.is_file():
            return cand.resolve()
        if cfg.broll_output_path.exists():
            matches = list(cfg.broll_output_path.rglob(fname))
            if matches:
                return matches[0].resolve()
        if assets_dir and (assets_dir / fname).is_file():
            return (assets_dir / fname).resolve()
        if voiceover_dir and (voiceover_dir / fname).is_file():
            return (voiceover_dir / fname).resolve()
        return None

    # 2. Register ALL clips, images, voiceovers & SFX into Filmora's Project Media Bin
    media_ids_in_folder: list[str] = []
    media_items: dict[str, Any] = {}
    media_entries_for_zip: list[tuple[str, bytes]] = []

    media_id_by_path: dict[str, str] = {}
    meta_by_path: dict[str, dict[str, Any]] = {}
    source_uuid_by_path: dict[str, str] = {}
    cover_png_bytes: bytes = b""

    def _register_media(fpath: Path, cached_jpg: Optional[Path] = None) -> tuple[str, dict[str, Any], str]:
        nonlocal cover_png_bytes
        pkey = str(fpath.resolve())
        if pkey in media_id_by_path:
            return media_id_by_path[pkey], meta_by_path[pkey], source_uuid_by_path[pkey]

        prep = prepared.get(pkey) or _prepare_media(fpath, cached_jpg)
        meta = prep["meta"]
        mid = _braced_guid()
        suid = _plain_uuid()
        media_id_by_path[pkey] = mid
        meta_by_path[pkey] = meta
        source_uuid_by_path[pkey] = suid
        media_ids_in_folder.append(mid)

        is_img = bool(meta.get("is_image"))
        is_aud_only = (not meta["has_video"]) and meta["has_audio"]
        if is_img:
            mtype, sidx = 16, -1
        elif is_aud_only:
            mtype, sidx = 4, 0
        else:
            mtype = 8 if meta["has_audio"] else 2
            sidx = 0 if meta["has_audio"] else -1

        media_items[mid] = {
            "download_url": _to_filmora_path(fpath),
            "id": mid,
            "media_type": mtype,
            "media_length": meta["ticks"],
            "name": fpath.stem,
            "mediaCreationInfo": '{"creationType":0}',
            "import_time": now_ts,
            "src_md5": prep["md5"],
            "stream_idx": sidx,
            "mark_info_list": [{"mark_in": -1, "mark_out": -1}],
            "scence_info": [],
        }
        media_entries_for_zip.append((f"ProjectFolder/Medias/{mid}/media.json", prep["media_json"]))
        png_bytes = prep["png"]
        if png_bytes:
            media_entries_for_zip.append((f"ProjectFolder/Medias/{mid}/thumbnail.png", png_bytes))
            if not cover_png_bytes and not is_aud_only:
                cover_png_bytes = png_bytes
        return mid, meta, suid

    # --- FAST PATH: probe + hash + thumbnail every media file IN PARALLEL (with on-disk probe cache) ---
    probe_cache = _load_probe_cache(cfg)
    cache_dirty = False

    def _prepare_media(fpath: Path, cached_jpg: Optional[Path] = None) -> dict[str, Any]:
        sig = ""
        cached = None
        try:
            sig = _media_signature(fpath)
            cached = probe_cache.get(sig)
        except Exception:
            cached = None
        if isinstance(cached, dict) and isinstance(cached.get("meta"), dict) and cached.get("md5"):
            meta = cached["meta"]
            md5 = str(cached["md5"])
            from_cache = True
        else:
            meta = _probe_media_streams(fpath)
            md5 = _file_md5(fpath)
            from_cache = False
        is_img = bool(meta.get("is_image"))
        is_aud_only = (not meta["has_video"]) and meta["has_audio"]
        media_json = json.dumps(
            _build_media_json(fpath, meta), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        png_cache = _thumbnail_cache_path(cfg, sig) if sig else None
        png = b""
        if png_cache and png_cache.is_file():
            try:
                png = png_cache.read_bytes()
            except OSError:
                png = b""
        if not png:
            png = _make_thumbnail_png_bytes(fpath, cached_jpg=cached_jpg, is_audio=is_aud_only, is_image=is_img)
            if png_cache and png:
                try:
                    png_cache.write_bytes(png)
                except OSError:
                    pass
        return {"sig": sig, "meta": meta, "md5": md5, "media_json": media_json, "png": png, "from_cache": from_cache}

    vo_resolved: Optional[Path] = voiceover_path.resolve() if (voiceover_path and voiceover_path.is_file()) else None
    ordered_jobs: list[tuple[Path, Optional[Path]]] = []
    seen_job_keys: set[str] = set()

    def _queue(fp: Path, cj: Optional[Path] = None) -> None:
        k = str(fp.resolve())
        if k not in seen_job_keys:
            seen_job_keys.add(k)
            ordered_jobs.append((fp, cj))

    if vo_resolved is not None:
        _queue(vo_resolved)
    for fname, fpath in path_by_filename.items():
        _queue(fpath, thumb_by_filename.get(fname))
    for _aname, apath in asset_paths.items():
        _queue(apath)

    prepared: dict[str, dict[str, Any]] = {}
    total_jobs = len(ordered_jobs)
    _report("media", 0, total_jobs, f"Analyzing {total_jobs} media files...")
    workers = max(2, min(8, (os.cpu_count() or 4)))
    done_count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_prepare_media, fp, cj): fp for fp, cj in ordered_jobs}
        for fut in as_completed(futures):
            fp = futures[fut]
            prep = fut.result()
            prepared[str(fp.resolve())] = prep
            if not prep["from_cache"] and prep["sig"]:
                probe_cache[prep["sig"]] = {"meta": prep["meta"], "md5": prep["md5"]}
                cache_dirty = True
            done_count += 1
            _report("media", done_count, total_jobs, f"Imported {fp.name}")
    if cache_dirty:
        _save_probe_cache(cfg, probe_cache)

    # Register in deterministic order (voiceover -> clips -> assets) so Filmora's Media Bin stays tidy
    if vo_resolved is not None:
        _register_media(vo_resolved)

    for fname, fpath in path_by_filename.items():
        _register_media(fpath, cached_jpg=thumb_by_filename.get(fname))
    for _aname, apath in asset_paths.items():
        _register_media(apath)
    _report("timeline", 0, 1, "Building multi-track timeline...")

    # 3. Build multi-track Video & Audio `trackInfos` + `resources` + `extra.json`
    wesproj_resources: list[dict[str, Any]] = []
    added_resource_keys: set[str] = set()
    media_clips_map_info: dict[str, Any] = {}
    beat_detect_info: dict[str, Any] = {}
    timeline_end_sec = 0.0
    used_clip_names: set[str] = set()
    total_video_clips_placed = 0
    total_audio_clips_placed = 0

    def _ensure_resource(fpath: Path, meta: dict[str, Any], suid: str) -> None:
        pkey = str(fpath.resolve())
        if pkey not in added_resource_keys:
            wesproj_resources.append(_build_wesproj_resource(fpath, meta, suid))
            added_resource_keys.add(pkey)

    # Audio tracks (A1 Voiceover, A2 SFX, A3...)
    built_audio_tracks: list[list[dict[str, Any]]] = []
    if eff_a_tracks:
        for a_idx, atr in enumerate(eff_a_tracks):
            nodes: list[dict[str, Any]] = []
            sorted_ac = sorted(atr.get("clips", []), key=lambda c: float(c.get("start_sec") or 0.0))
            for ac in sorted_ac:
                fname = str(ac.get("filename") or ac.get("clip_filename") or "")
                apath = _resolve_any_media_path(fname)
                if apath is None:
                    continue
                mid, meta, suid = _register_media(apath)
                _ensure_resource(apath, meta, suid)
                st = max(0.0, float(ac.get("start_sec") or 0.0))
                en = float(ac.get("end_sec") or (st + float(ac.get("duration_sec") or meta["duration"])))
                in_s = float(ac.get("in_sec") or 0.0)
                out_s = float(ac.get("out_sec") or meta["duration"])
                anode, cguid = _build_audio_clip_node(
                    path=apath,
                    meta=meta,
                    media_id=mid,
                    source_uuid=suid,
                    tl_begin_sec=st,
                    tl_end_sec=en,
                    explicit_in_sec=in_s,
                    explicit_out_sec=out_s,
                    main_track=(a_idx == 0),
                )
                nodes.append(anode)
                media_clips_map_info[cguid] = {"mediaId": mid, "subClips": {}}
                timeline_end_sec = max(timeline_end_sec, en)
                total_audio_clips_placed += 1
            built_audio_tracks.append(nodes)
    elif vo_resolved is not None:
        mid, meta, suid = _register_media(vo_resolved)
        _ensure_resource(vo_resolved, meta, suid)
        anode, cguid = _build_audio_clip_node(
            path=vo_resolved,
            meta=meta,
            media_id=mid,
            source_uuid=suid,
            main_track=True,
        )
        built_audio_tracks.append([anode])
        media_clips_map_info[cguid] = {"mediaId": mid, "subClips": {}}
        timeline_end_sec = max(timeline_end_sec, meta["duration"])
        total_audio_clips_placed += 1

    # Video tracks (V1 Main, V2 Overlay/Images, V3...)
    built_video_tracks: list[list[dict[str, Any]]] = []
    for vtr in eff_v_tracks:
        nodes: list[dict[str, Any]] = []
        sorted_vc = sorted(vtr.get("clips", []), key=lambda c: float(c.get("start_sec") or 0.0))
        for vc in sorted_vc:
            fname = str(vc.get("clip_filename") or vc.get("filename") or "")
            vpath = _resolve_any_media_path(fname)
            if vpath is None:
                continue
            mid, meta, suid = _register_media(vpath, cached_jpg=thumb_by_filename.get(fname))
            _ensure_resource(vpath, meta, suid)
            st = max(0.0, float(vc.get("start_sec") or 0.0))
            en = max(st + 0.15, float(vc.get("end_sec") or (st + float(vc.get("duration_sec") or 3.0))))
            exp_in = float(vc["in_sec"]) if "in_sec" in vc and vc["in_sec"] is not None else None
            exp_out = float(vc["out_sec"]) if "out_sec" in vc and vc["out_sec"] is not None else None
            vnode, cguid = _build_video_clip_node(
                path=vpath,
                meta=meta,
                media_id=mid,
                source_uuid=suid,
                tl_begin_sec=st,
                tl_end_sec=en,
                explicit_in_sec=exp_in,
                explicit_out_sec=exp_out,
            )
            nodes.append(vnode)
            media_clips_map_info[cguid] = {"mediaId": mid, "subClips": {}}
            beat_detect_info[cguid] = {"algorithmType": 0, "level": 0}
            timeline_end_sec = max(timeline_end_sec, en)
            used_clip_names.add(fname)
            total_video_clips_placed += 1
        built_video_tracks.append(nodes)

    total_ticks = max(1, int(round(timeline_end_sec * TICKS_PER_SEC)))

    media_items[timeline_media_id] = {
        "name": safe_proj_name,
        "download_url": "",
        "id": timeline_media_id,
        "timeline_uuid": timeline_uuid,
        "media_type": 1048576,
        "create_time": now_ts,
        "duration": total_ticks,
        "enable_modify_mediaId": 0,
        "mark_info_list": [{"mark_in": -1, "mark_out": -1}],
    }

    # Filmora 15 has a bus track followed by tagged audio/video tracks.
    audio_bus_uuid = _plain_uuid()
    audio_bus_infos = [{"balance": 0.5, "busUid": audio_bus_uuid, "gain": 0.0}]
    track_infos: list[dict[str, Any]] = [
        {"busUuids": [audio_bus_uuid], "clipList": [], "trackType": 2, "uuid": _plain_uuid()}
    ]
    # Filmora's first content audio lane has no trackTag and stores its height
    # under userData key 12000. Further audio lanes pair with video lanes.
    paired_audio_tracks = built_audio_tracks[1:] if built_audio_tracks else []
    if built_audio_tracks:
        track_infos.append(
            {
                "busUuids": [audio_bus_uuid],
                "clipList": built_audio_tracks[0],
                "trackType": 2,
                "userData": [_ud_entry(12000, *_b64_u32(45))],
                "uuid": _plain_uuid(),
            }
        )

    if not built_video_tracks:
        built_video_tracks.append([])
    pair_count = max(1, len(built_video_tracks), len(paired_audio_tracks))
    tag_counter = 1
    for v_idx in range(pair_count):
        a_nodes = paired_audio_tracks[v_idx] if v_idx < len(paired_audio_tracks) else []
        v_nodes = built_video_tracks[v_idx] if v_idx < len(built_video_tracks) else []
        audio_lane_number = v_idx + 2 if v_idx < len(paired_audio_tracks) else v_idx + 1
        track_infos.append(
            {
                "busUuids": [audio_bus_uuid],
                "clipList": a_nodes,
                "trackTag": tag_counter,
                "trackType": 2,
                "userData": [_ud_entry(20, *_b64_u32(audio_lane_number + 1))],
                "uuid": _plain_uuid(),
            }
        )
        tag_counter += 1
        track_infos.append(
            {
                "clipList": v_nodes,
                "trackTag": tag_counter,
                "trackType": 1,
                "userData": [
                    _ud_entry(21, *_b64_u32(1)),
                    _ud_entry(12000, *_b64_u32(70)),
                ],
                "uuid": _plain_uuid(),
            }
        )
        tag_counter += 1

    wesproj = {
        "currentTimelineId": 0,
        "productName": "Filmora",
        "projectName": "TLB",
        "projectVersion": "6, 8, 101, 2",
        "resources": wesproj_resources,
        "serialNumber": 1,
        # Filmora's reader expects this as a JSON string, not an integer.
        "serializationVersion": "27",
        "timelineInfos": [
            {
                "aspectRatioX": 16,
                "aspectRatioY": 9,
                "channels": 2,
                "format": "f32",
                "hdrMode_force_16bit": 0,
                "frameRate": {"den": 1, "num": DEFAULT_FPS},
                "hdrMode": 0,
                "resolutionHeight": DEFAULT_HEIGHT,
                "resolutionWidth": DEFAULT_WIDTH,
                "sampleRate": 44100,
                "timelineId": 0,
                "trackInfos": track_infos,
                "type": 0,
                "audioBusInfos": audio_bus_infos,
                "userData": [
                    _ud_entry(11000, *_b64_str(timeline_uuid, pad_to=64)),
                    _ud_entry(50, *_b64_str(safe_proj_name + "\x00")),
                    _ud_entry(3, *_b64_str(timeline_user_guid, pad_to=64)),
                    _ud_entry(11003, *_b64_u32(0)),
                    _ud_entry(
                        30306,
                        *_b64_str(
                            json.dumps(
                                [{"index": 0, "isActive": True, "pageIndex": 1, "timelineId": timeline_uuid}],
                                separators=(",", ":"),
                            )
                        ),
                    ),
                ],
            }
        ],
    }

    extra_json = {
        "fontNameInfo": [],
        "usedBizFont": [],
        "usedTemplateResInfo": {},
        "mediaClipsMapInfo": media_clips_map_info,
        "allMarkersInfo": {"beatDetectInfo": beat_detect_info},
        "pendingMarkersInfo": {},
        "highlightInfo": {},
        "TextSentence": {"TextSentence": []},
    }

    project_info = {
        "vbl_modify_version": "8.1.1.1",
        "vbl_create_version": "8.1.1.1",
        "project_os_name": "Windows",
        "project_os_version": "",
        "project_file_name": safe_proj_name,
        "project_file_suffix": ".wfp",
        "project_editor_name": "Filmora",
        "project_editor_create_version": "15.1.2.17051",
        "project_editor_modify_version": "15.1.2.17051",
        "project_date_create": now_ts,
        "project_date_modify": now_ts,
        "project_timeline_duration": total_ticks,
        "project_current_position": 0,
        "project_timeline_framerate": [DEFAULT_FPS, 1],
        "project_timeline_resolution": [DEFAULT_WIDTH, DEFAULT_HEIGHT],
        "project_timeline_ratio": [16, 9],
        "project_color_space": 0,
        "project_sample_rate": 44100,
        "project_audio_bitdepth": 1,
        "project_player_quality": 0,
        "project_player_zoom_level": 0,
        "project_player_safe_zone": False,
        "project_archive": False,
        "project_storage": True,
        "project_backup": False,
        "project_cover": False,
        "project_custom_cover": False,
        "project_type": 0,
        "project_template_name": "",
        "timeline_mediaId": timeline_media_id,
        "project_guid": project_guid,
        "proj_zip_save_path": _to_filmora_path(wfp_path),
        "proj_cover_proj_path": "",
        "nSizeRatioType": 0,
        "project_used_pack_list": [],
        "user_data": [{"key": 1, "data": "1"}, {"key": 2, "data": ""}],
    }

    medias_info_str = _serialize_medias_info_json(media_ids_in_folder, timeline_media_id, media_items)

    zip_total = len(media_entries_for_zip) + 5 + (2 if cover_png_bytes else 0)
    _report("package", 0, zip_total, "Packaging .wfp project...")
    tmp_wfp = wfp_path.with_suffix(".wfp.tmp")
    # Project JSON compresses quickly at level 1; thumbnails are already PNG-compressed and stored raw below.
    with zipfile.ZipFile(tmp_wfp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("ProjectFolder/project_info.json", json.dumps(project_info, indent=4, ensure_ascii=False).encode("utf-8"))
        zip_done = 1
        _report("package", zip_done, zip_total, "Packaging project settings...")
        zf.writestr("ProjectFolder/Medias/medias_info.json", medias_info_str.encode("utf-8"))
        zip_done += 1
        _report("package", zip_done, zip_total, "Packaging media index...")
        zf.writestr("ProjectFolder/Anon/AppData/Windows/functionExtraData.json", b'{"9":"2"}')
        zip_done += 1
        _report("package", zip_done, zip_total, "Writing Filmora project metadata...")
        for z_idx, (rel_name, payload) in enumerate(media_entries_for_zip, start=1):
            # PNG thumbnails are already compressed -> store them raw (much faster, same size)
            ctype = zipfile.ZIP_STORED if rel_name.endswith(".png") else zipfile.ZIP_DEFLATED
            zf.writestr(rel_name, payload, compress_type=ctype)
            zip_done += 1
            _report("package", zip_done, zip_total, f"Packaging media {z_idx}/{len(media_entries_for_zip)}...")
        zf.writestr(
            f"ProjectFolder/Medias/{timeline_media_id}/timeline.wesproj",
            json.dumps(wesproj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        )
        zip_done += 1
        _report("package", zip_done, zip_total, "Writing timeline data...")
        zf.writestr(
            f"ProjectFolder/Medias/{timeline_media_id}/extra.json",
            json.dumps(extra_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        )
        zip_done += 1
        _report("package", zip_done, zip_total, "Writing project metadata...")
        if cover_png_bytes:
            zf.writestr(f"ProjectFolder/Medias/{timeline_media_id}/thumbnail.png", cover_png_bytes, compress_type=zipfile.ZIP_STORED)
            zip_done += 1
            _report("package", zip_done, zip_total, "Adding project thumbnail...")
            zf.writestr("ProjectFolder/Anon/Cover/thumb.fsthumb", cover_png_bytes, compress_type=zipfile.ZIP_STORED)
            zip_done += 1
            _report("package", zip_done, zip_total, "Finishing project cover...")

    _report("validate", 0, 1, "Checking Filmora project structure...")
    _validate_wfp_archive(tmp_wfp)

    if wfp_path.exists():
        wfp_path.unlink()
    tmp_wfp.rename(wfp_path)
    _report("done", zip_total, zip_total, f"Saved {wfp_path.name}")

    used_from_lib = len(used_clip_names & library_clip_names)
    total_lib = len(library_clip_names)
    unused_kept = max(0, total_lib - used_from_lib)

    return {
        "wfp_path": str(wfp_path),
        "wfp_filename": wfp_path.name,
        "export_dir": str(export_dir),
        "timeline_beats": total_video_clips_placed,
        "audio_clips_placed": total_audio_clips_placed,
        "video_tracks_count": len(built_video_tracks),
        "audio_tracks_count": len(built_audio_tracks),
        "library_clips_imported": total_lib,
        "unused_clips_imported": unused_kept,
        "voiceover_included": total_audio_clips_placed > 0,
        "download_url": f"/api/editor/wfp/{wfp_path.name}?v={int(wfp_path.stat().st_mtime_ns // 1_000_000)}",
    }
