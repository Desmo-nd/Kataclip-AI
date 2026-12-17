"""Automated tests for Director Linear Voiceover Editor (/editor), reading momentum, 3-min cooldown & Filmora export."""

from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from director.arranger import arrange_beats_to_clips, export_filmora_timeline
from director.config import ExtractionConfig, ensure_project_folders
from director.extractor import save_manifest
from director.server import app
from director.video_utils import get_ffmpeg_path, probe_video
from director.voiceover_engine import (
    NarrationBeat,
    WordTimestamp,
    align_script_to_words,
    build_reading_momentum_beats,
    extract_script_text,
)


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    """Build a valid minimal Microsoft Word (.docx) file in memory."""
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>"
        for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


def _make_dummy_clip(path: Path, color: str = "0x1e3a8a", duration: float = 4.0) -> None:
    ffmpeg = get_ffmpeg_path()
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=15:d={duration}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )


def _make_dummy_voiceover_wav(path: Path, duration: float = 8.0) -> None:
    ffmpeg = get_ffmpeg_path()
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
            "-c:a", "pcm_s16le",
            str(path),
        ],
        check=True,
    )


def test_docx_script_extraction_preserves_paragraphs_and_punctuation():
    raw = _make_docx_bytes(
        [
            "Wiz Khalifa built an empire from Pittsburgh.",
            "Inside his garage, he keeps classic muscle cars and flies on private jets.",
        ]
    )
    text = extract_script_text(raw, "wiz_script.docx")
    assert "Wiz Khalifa built an empire from Pittsburgh." in text
    assert "\n\n" in text
    assert "private jets." in text


def test_reading_momentum_cuts_strictly_on_periods_and_4_2s_commas():
    # Sentence 1 (~3.2s, ends with period)
    # Sentence 2 (~8.4s, has a comma right at ~4.2s -> must split at comma, NEVER mid-phrase!)
    script = (
        "Wiz Khalifa started from humble beginnings. "
        "As his music career exploded across the world, he began collecting rare custom cars and private jets."
    )
    # Build synthetic evenly spaced word timestamps matching spoken cadence (0.4s per word + pauses)
    raw_words = script.split()
    words: list[WordTimestamp] = []
    t = 0.2
    for w in raw_words:
        dur = 0.42
        words.append(WordTimestamp(word=w, start=t, end=t + dur))
        if w.endswith("."):
            t += dur + 0.45
        elif w.endswith(","):
            t += dur + 0.30
        else:
            t += dur + 0.05
    total_dur = t + 0.3

    tokens = align_script_to_words(script, words, total_dur)
    beats = build_reading_momentum_beats(
        tokens, total_dur, target_long_split_sec=4.2, min_beat_sec=2.0, max_beat_sec=5.1
    )

    # Should produce 3 clean beats:
    # 1) "Wiz Khalifa started from humble beginnings." (period cut)
    # 2) "As his music career exploded across the world," (comma cut near ~4.2s)
    # 3) "he began collecting rare custom cars and private jets." (end)
    assert len(beats) == 3
    assert beats[0].text.endswith("beginnings.")
    assert beats[0].cut_boundary == "period"
    assert beats[1].text.endswith("world,")
    assert beats[1].cut_boundary == "comma"
    assert beats[2].text.endswith("jets.")

    # Verify gapless Filmora timeline continuity
    assert beats[0].start_sec == 0.0
    assert pytest.approx(beats[0].end_sec, 0.001) == beats[1].start_sec
    assert pytest.approx(beats[1].end_sec, 0.001) == beats[2].start_sec
    assert pytest.approx(beats[-1].end_sec, 0.01) == total_dur


def test_quality_first_topic_matching_and_3_minute_same_source_cooldown(tmp_path: Path):
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(tmp_path / "Wiz"))
    ensure_project_folders(cfg)

    # Create mock clip pool:
    # - podcast_A has TWO ultra-high quality clips (Q 98 and Q 95) -> should win Beat #1 (0s),
    #   then be BLOCKED for 180s (3 minutes) even though Q 95 beats other solo clips,
    #   and become eligible again at t=190s!
    # - jet_clip & concert_clip match car/jet and concert beats!
    clips = [
        {
            "filename": "solo_podA_best.mp4", "category": "solo", "category_label": "Solo Person",
            "source_video": "podcast_A.mp4", "duration_sec": 4.5, "quality_score": 98.0, "avg_sharpness": 140.0,
        },
        {
            "filename": "solo_podA_second.mp4", "category": "solo", "category_label": "Solo Person",
            "source_video": "podcast_A.mp4", "duration_sec": 4.5, "quality_score": 95.0, "avg_sharpness": 135.0,
        },
        {
            "filename": "solo_vidB.mp4", "category": "solo", "category_label": "Solo Person",
            "source_video": "interview_B.mp4", "duration_sec": 4.5, "quality_score": 82.0, "avg_sharpness": 110.0,
        },
        {
            "filename": "solo_vidC.mp4", "category": "solo", "category_label": "Solo Person",
            "source_video": "vlog_C.mp4", "duration_sec": 4.5, "quality_score": 76.0, "avg_sharpness": 100.0,
        },
        {
            "filename": "jet_clip.mp4", "category": "cars_and_jets", "category_label": "Cars & Private Jets",
            "source_video": "lifestyle_D.mp4", "duration_sec": 5.0, "quality_score": 88.0, "avg_sharpness": 120.0,
        },
        {
            "filename": "stage_clip.mp4", "category": "concerts", "category_label": "Concerts & Stage",
            "source_video": "tour_E.mp4", "duration_sec": 5.0, "quality_score": 85.0, "avg_sharpness": 115.0,
        },
    ]

    beats = [
        NarrationBeat(1, 0.0, 4.0, 4.0, "Wiz Khalifa built a massive hip hop empire.", "period"),
        NarrationBeat(2, 4.0, 8.2, 4.2, "He flies everywhere on a luxury private jet and drives custom cars.", "period"),
        NarrationBeat(3, 60.0, 64.0, 4.0, "His mindset stayed focused on his goals every single day.", "period"),
        NarrationBeat(4, 120.0, 124.2, 4.2, "Performing live on a concert stage in front of thousands of fans.", "period"),
        NarrationBeat(5, 190.0, 194.0, 4.0, "Looking back on his journey, he stays grateful.", "end"),
    ]

    timeline = arrange_beats_to_clips(beats, clips, cfg, cooldown_sec=180.0, broll_engine=None)
    assert len(timeline) == 5

    # Beat 1 (hook): highest visual appeal clip first -> solo_podA_best (Q 98)
    assert timeline[0].clip_filename == "solo_podA_best.mp4"
    # Beat 2 (private jet + cars): matches Cars & Private Jets clip
    assert timeline[1].clip_filename == "jet_clip.mp4"
    # Beat 3 (60s, < 180s cooldown!): MUST NOT use podcast_A even though solo_podA_second has Q 95!
    assert timeline[2].source_video != "podcast_A.mp4"
    assert timeline[2].clip_filename == "solo_vidB.mp4"
    assert timeline[2].cooldown_ok is True
    # Beat 4 (concert stage): matches Concerts & Stage clip
    assert timeline[3].clip_filename == "stage_clip.mp4"
    # Beat 5 (190s >= 180s cooldown!): podcast_A is now eligible again and wins with Q 95!
    assert timeline[4].clip_filename == "solo_podA_second.mp4"
    assert timeline[4].cooldown_ok is True


def test_editor_page_api_swap_and_filmora_export_end_to_end(tmp_path: Path):
    proj = tmp_path / "WizEditor"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    # Create 2 real clips + 1 real WAV voiceover
    c1 = cfg.output_path / "solo_001_best.mp4"
    c2 = cfg.broll_output_path / "cars_and_jets" / "cars_002_lambo.mp4"
    c2.parent.mkdir(parents=True, exist_ok=True)
    _make_dummy_clip(c1, color="0x1e3a8a", duration=4.5)
    _make_dummy_clip(c2, color="0x14532d", duration=4.5)

    save_manifest(
        cfg.output_path,
        [
            {
                "clip_id": "solo_001_best", "filename": "solo_001_best.mp4", "thumbnail": "",
                "source_video": "pod1.mp4", "start_sec": 0.0, "end_sec": 4.5, "duration_sec": 4.5,
                "avg_similarity": 0.72, "avg_face_pct": 9.0, "avg_sharpness": 120.0, "quality_score": 92.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_001_best.mp4",
            },
            {
                "clip_id": "cars_002_lambo", "filename": "cars_002_lambo.mp4", "thumbnail": "",
                "source_video": "cars1.mp4", "start_sec": 0.0, "end_sec": 4.5, "duration_sec": 4.5,
                "avg_similarity": 0.30, "avg_face_pct": 0.0, "avg_sharpness": 110.0, "quality_score": 88.0,
                "created_at": "", "category": "cars_and_jets", "category_label": "Cars & Private Jets",
                "output_root": "broll", "relative_path": "cars_and_jets/cars_002_lambo.mp4",
            },
        ],
    )

    vo_src = tmp_path / "vo.wav"
    _make_dummy_voiceover_wav(vo_src, duration=7.0)
    docx_bytes = _make_docx_bytes(
        [
            "Wiz Khalifa rose to fame quickly.",
            "Now he owns luxury cars and flies on private jets.",
        ]
    )

    fake_words = [
        WordTimestamp("Wiz", 0.1, 0.4), WordTimestamp("Khalifa", 0.45, 0.9),
        WordTimestamp("rose", 0.95, 1.3), WordTimestamp("to", 1.35, 1.6),
        WordTimestamp("fame", 1.65, 2.2), WordTimestamp("quickly.", 2.25, 3.1),
        WordTimestamp("Now", 3.6, 3.9), WordTimestamp("he", 3.95, 4.2),
        WordTimestamp("owns", 4.25, 4.6), WordTimestamp("luxury", 4.65, 5.1),
        WordTimestamp("cars", 5.15, 5.5), WordTimestamp("and", 5.55, 5.75),
        WordTimestamp("flies", 5.8, 6.1), WordTimestamp("on", 6.15, 6.3),
        WordTimestamp("private", 6.35, 6.65), WordTimestamp("jets.", 6.7, 6.95),
    ]

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file), patch(
        "director.server._load_or_transcribe_words", return_value=(fake_words, "", 7.0)
    ):
        client = TestClient(app)

        # 1) /editor page loads cleanly
        assert client.get("/editor").status_code == 200
        assert "Director Editor" in client.get("/editor").text

        # 2) Upload voiceover WAV + Word .docx script
        r_vo = client.post(
            "/api/editor/voiceover/upload",
            files={"file": ("narration.wav", vo_src.read_bytes(), "audio/wav")},
        )
        assert r_vo.status_code == 200
        assert r_vo.json()["duration"] >= 6.5

        r_doc = client.post(
            "/api/editor/script/upload",
            files={"file": ("script.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_doc.status_code == 200
        script_txt = r_doc.json()["script_text"]
        assert "private jets." in script_txt

        # 3) Auto-Arrange timeline
        r_arr = client.post(
            "/api/editor/arrange",
            json={
                "script_text": script_txt,
                "target_long_split_sec": 4.2,
                "cooldown_sec": 180.0,
                "use_clip_matching": False,
            },
        )
        assert r_arr.status_code == 200
        items = r_arr.json()["items"]
        assert len(items) == 2
        assert items[0]["clip_filename"] == "solo_001_best.mp4"
        assert items[1]["clip_filename"] == "cars_002_lambo.mp4"

        # 4) Manual clip swap works & persists
        r_swap = client.post("/api/editor/swap", json={"index": 1, "clip_filename": "cars_002_lambo.mp4"})
        assert r_swap.status_code == 200
        assert r_swap.json()["items"][0]["clip_filename"] == "cars_002_lambo.mp4"
        # Swap back so export has both clips
        client.post("/api/editor/swap", json={"index": 1, "clip_filename": "solo_001_best.mp4"})

        # 5) Export for Filmora -> numbered sequential clips + voiceover copy + synced rough_cut_preview.mp4
        r_exp = client.post("/api/editor/export")
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert exp["clip_count"] == 2
        export_dir = Path(exp["export_dir"])
        assert (export_dir / exp["clips"][0]).exists()
        assert (export_dir / exp["clips"][1]).exists()
        assert (export_dir / "000_VOICEOVER.wav").exists()
        preview_mp4 = export_dir / "rough_cut_preview.mp4"
        assert preview_mp4.exists()
        pinfo = probe_video(preview_mp4)
        assert pinfo.width == 1920 and pinfo.height == 1080
        assert pinfo.duration >= 6.5

        # 6) Stream preview endpoint works
        assert client.get("/api/editor/preview").status_code == 200


def test_native_filmora_wfp_export_imports_all_used_and_unused_clips(tmp_path: Path):
    import base64
    import json
    import re

    proj = tmp_path / "WizFilmora"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    # Create 4 extracted clips: 2 will be placed on timeline, 2 UNUSED extras must NOT be deleted
    # and MUST still be imported into Filmora's Media Bin for human-touch swapping!
    used_solo = cfg.output_path / "solo_001_best.mp4"
    used_car = cfg.broll_output_path / "cars_and_jets" / "cars_002_lambo.mp4"
    unused_solo = cfg.output_path / "solo_003_alt_angle.mp4"
    unused_concert = cfg.broll_output_path / "concerts" / "concerts_004_stage.mp4"
    used_car.parent.mkdir(parents=True, exist_ok=True)
    unused_concert.parent.mkdir(parents=True, exist_ok=True)

    _make_dummy_clip(used_solo, color="0x1e3a8a", duration=4.5)
    _make_dummy_clip(used_car, color="0x14532d", duration=4.5)
    _make_dummy_clip(unused_solo, color="0x7c2d12", duration=4.0)
    _make_dummy_clip(unused_concert, color="0x581c87", duration=4.0)

    save_manifest(
        cfg.output_path,
        [
            {
                "clip_id": "solo_001_best", "filename": "solo_001_best.mp4", "thumbnail": "",
                "source_video": "pod1.mp4", "start_sec": 0.0, "end_sec": 4.5, "duration_sec": 4.5,
                "avg_similarity": 0.8, "avg_face_pct": 9.0, "avg_sharpness": 130.0, "quality_score": 95.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_001_best.mp4",
            },
            {
                "clip_id": "cars_002_lambo", "filename": "cars_002_lambo.mp4", "thumbnail": "",
                "source_video": "cars1.mp4", "start_sec": 0.0, "end_sec": 4.5, "duration_sec": 4.5,
                "avg_similarity": 0.31, "avg_face_pct": 0.0, "avg_sharpness": 120.0, "quality_score": 90.0,
                "created_at": "", "category": "cars_and_jets", "category_label": "Cars & Private Jets",
                "output_root": "broll", "relative_path": "cars_and_jets/cars_002_lambo.mp4",
            },
            {
                "clip_id": "solo_003_alt_angle", "filename": "solo_003_alt_angle.mp4", "thumbnail": "",
                "source_video": "vlog2.mp4", "start_sec": 0.0, "end_sec": 4.0, "duration_sec": 4.0,
                "avg_similarity": 0.65, "avg_face_pct": 7.0, "avg_sharpness": 90.0, "quality_score": 70.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_003_alt_angle.mp4",
            },
            {
                "clip_id": "concerts_004_stage", "filename": "concerts_004_stage.mp4", "thumbnail": "",
                "source_video": "tour3.mp4", "start_sec": 0.0, "end_sec": 4.0, "duration_sec": 4.0,
                "avg_similarity": 0.29, "avg_face_pct": 0.0, "avg_sharpness": 95.0, "quality_score": 72.0,
                "created_at": "", "category": "concerts", "category_label": "Concerts & Stage",
                "output_root": "broll", "relative_path": "concerts/concerts_004_stage.mp4",
            },
        ],
    )

    vo_src = tmp_path / "wiz_vo.wav"
    _make_dummy_voiceover_wav(vo_src, duration=7.0)
    fake_words = [
        WordTimestamp("Wiz", 0.1, 0.5), WordTimestamp("rose", 0.6, 1.2),
        WordTimestamp("fast.", 1.3, 3.0),
        WordTimestamp("He", 3.6, 4.0), WordTimestamp("drives", 4.1, 5.0),
        WordTimestamp("supercars.", 5.1, 6.9),
    ]

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file), patch(
        "director.server._load_or_transcribe_words", return_value=(fake_words, "", 7.0)
    ):
        client = TestClient(app)

        assert client.post(
            "/api/editor/voiceover/upload",
            files={"file": ("wiz_vo.wav", vo_src.read_bytes(), "audio/wav")},
        ).status_code == 200

        r_arr = client.post(
            "/api/editor/arrange",
            json={
                "script_text": "Wiz rose fast. He drives supercars.",
                "target_long_split_sec": 4.2,
                "cooldown_sec": 180.0,
                "use_clip_matching": False,
            },
        )
        assert r_arr.status_code == 200
        assert len(r_arr.json()["items"]) == 2

        # Export native Filmora .wfp project
        r_wfp = client.post("/api/editor/export-wfp")
        assert r_wfp.status_code == 200
        res = r_wfp.json()
        assert res["wfp_filename"].endswith(".wfp")
        assert res["timeline_beats"] == 2
        assert res["library_clips_imported"] == 4
        assert res["unused_clips_imported"] == 2
        assert res["voiceover_included"] is True

        # Download route serves .wfp cleanly
        assert client.get(res["download_url"]).status_code == 200

        # Confirm ALL 4 original clips (including BOTH unused clips!) are STILL untouched on disk!
        for p in (used_solo, used_car, unused_solo, unused_concert):
            assert p.exists()

        # Inspect generated .wfp ZIP internals against Filmora 14 schema
        wfp_path = Path(res["wfp_path"])
        assert wfp_path.exists()
        with zipfile.ZipFile(wfp_path, "r") as zf:
            names = set(zf.namelist())
            assert "ProjectFolder/project_info.json" in names
            assert "ProjectFolder/Medias/medias_info.json" in names

            pi = json.loads(zf.read("ProjectFolder/project_info.json").decode("utf-8"))
            assert pi["project_editor_name"] == "Filmora"
            assert pi["project_file_suffix"] == ".wfp"
            tl_mid = pi["timeline_mediaId"]

            # Verify medias_info.json preserves Filmora's repeated "media_item" keys inside Folder for ALL 5 assets
            raw_mi = zf.read("ProjectFolder/Medias/medias_info.json").decode("utf-8")
            folder_match = re.search(r'"Folder":\{(.*?)\},"media_item":', raw_mi)
            assert folder_match is not None
            folder_ids = re.findall(r'"media_item":"(\{[^"]+\})"', folder_match.group(1))
            assert len(folder_ids) == 5  # 1 voiceover + 2 timeline clips + 2 unused extra clips!

            mi = json.loads(raw_mi)
            imported_names = {v.get("name") for v in mi["media_items"].values()}
            assert "solo_001_best" in imported_names
            assert "cars_002_lambo" in imported_names
            assert "solo_003_alt_angle" in imported_names  # unused clip imported into Filmora Media Bin!
            assert "concerts_004_stage" in imported_names  # unused clip imported into Filmora Media Bin!
            assert "wiz_vo" in imported_names

            # Every media item in Folder has its own media.json + thumbnail.png
            for mid in folder_ids:
                assert f"ProjectFolder/Medias/{mid}/media.json" in names
                assert f"ProjectFolder/Medias/{mid}/thumbnail.png" in names

            # Verify timeline.wesproj tracks & clips + extra.json mapping
            tl = json.loads(zf.read(f"ProjectFolder/Medias/{tl_mid}/timeline.wesproj").decode("utf-8"))
            ex = json.loads(zf.read(f"ProjectFolder/Medias/{tl_mid}/extra.json").decode("utf-8"))
            tracks = tl["timelineInfos"][0]["trackInfos"]
            video_tracks = [t for t in tracks if t.get("trackType") == 1 and t.get("clipList")]
            audio_tracks = [t for t in tracks if t.get("trackType") == 2 and t.get("clipList")]
            assert len(video_tracks) == 1
            assert len(audio_tracks) == 1
            v_clips = video_tracks[0]["clipList"]
            a_clips = audio_tracks[0]["clipList"]
            assert len(v_clips) == 2
            assert len(a_clips) == 1
            assert v_clips[0]["tlBegin"] == 0
            assert v_clips[0]["tlEnd"] == v_clips[1]["tlBegin"]
            assert a_clips[0]["tlBegin"] == 0
            assert a_clips[0]["tlEnd"] >= 65_000_000

            # Every timeline clip's key=3 GUID is mapped in extra.json mediaClipsMapInfo
            for cnode in v_clips + a_clips:
                u3 = next(u for u in cnode["userData"] if u["key"] == 3)
                cguid = base64.b64decode(u3["data"]).rstrip(b"\x00").decode("utf-8")
                assert cguid in ex["mediaClipsMapInfo"]
                assert ex["mediaClipsMapInfo"][cguid]["mediaId"] in mi["media_items"]


def test_multitrack_v2_image_overlay_a2_sfx_and_split_cut_wfp_export(tmp_path: Path):
    import json
    import cv2
    import numpy as np

    proj = tmp_path / "MultiTrackFilmora"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    clip1 = cfg.output_path / "solo_main.mp4"
    _make_dummy_clip(clip1, color="0x1e3a8a", duration=6.0)
    save_manifest(
        cfg.output_path,
        [
            {
                "clip_id": "solo_main", "filename": "solo_main.mp4", "thumbnail": "",
                "source_video": "pod.mp4", "start_sec": 0.0, "end_sec": 6.0, "duration_sec": 6.0,
                "avg_similarity": 0.8, "avg_face_pct": 9.0, "avg_sharpness": 120.0, "quality_score": 92.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_main.mp4",
            }
        ],
    )

    vo_wav = tmp_path / "voiceover.wav"
    sfx_wav = tmp_path / "whoosh_sfx.wav"
    _make_dummy_voiceover_wav(vo_wav, duration=6.0)
    _make_dummy_voiceover_wav(sfx_wav, duration=1.2)
    img_arr = np.full((360, 640, 3), (40, 200, 180), dtype=np.uint8)
    ok_img, img_buf = cv2.imencode(".png", img_arr)
    assert ok_img

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file):
        client = TestClient(app)

        # 1) Upload main Voiceover (lands on A1) + overlay Image + SFX audio
        r_vo = client.post(
            "/api/editor/voiceover/upload",
            files={"file": ("voiceover.wav", vo_wav.read_bytes(), "audio/wav")},
        )
        assert r_vo.status_code == 200

        r_assets = client.post(
            "/api/editor/assets/upload",
            files=[
                ("files", ("networth_card.png", img_buf.tobytes(), "image/png")),
                ("files", ("whoosh_sfx.wav", sfx_wav.read_bytes(), "audio/wav")),
            ],
        )
        assert r_assets.status_code == 200
        assert set(r_assets.json()["saved"]) == {"networth_card.png", "whoosh_sfx.wav"}
        assert client.get("/api/editor/assets/networth_card.png").status_code == 200
        assert client.get("/api/editor/assets/whoosh_sfx.wav").status_code == 200

        # 2) Save multi-track timeline: V1 split into 2 cuts, V2 image overlay above V1, A1 voiceover + A2 SFX!
        r_save = client.post(
            "/api/editor/timeline/save",
            json={
                "video_tracks": [
                    {
                        "id": "V1", "name": "V1 · Main Video", "muted": False,
                        "clips": [
                            {
                                "id": "v1_left", "clip_filename": "solo_main.mp4", "media_kind": "video",
                                "start_sec": 0.0, "end_sec": 2.5, "duration_sec": 2.5, "in_sec": 0.0, "out_sec": 2.5,
                            },
                            {
                                "id": "v1_right", "clip_filename": "solo_main.mp4", "media_kind": "video",
                                "start_sec": 2.5, "end_sec": 6.0, "duration_sec": 3.5, "in_sec": 2.5, "out_sec": 6.0,
                            },
                        ],
                    },
                    {
                        "id": "V2", "name": "V2 · Overlay / Images", "muted": False,
                        "clips": [
                            {
                                "id": "v2_img1", "clip_filename": "networth_card.png", "media_kind": "image",
                                "start_sec": 1.0, "end_sec": 4.0, "duration_sec": 3.0, "in_sec": 0.0, "out_sec": 3.0,
                            }
                        ],
                    },
                ],
                "audio_tracks": [
                    {
                        "id": "A1", "name": "A1 · Voiceover", "muted": False, "volume": 1.0,
                        "clips": [
                            {
                                "id": "a1_vo", "filename": "voiceover.wav", "media_kind": "audio",
                                "start_sec": 0.0, "end_sec": 6.0, "duration_sec": 6.0, "in_sec": 0.0, "out_sec": 6.0,
                            }
                        ],
                    },
                    {
                        "id": "A2", "name": "A2 · SFX / Audio", "muted": False, "volume": 1.0,
                        "clips": [
                            {
                                "id": "a2_sfx", "filename": "whoosh_sfx.wav", "media_kind": "audio",
                                "start_sec": 2.4, "end_sec": 3.6, "duration_sec": 1.2, "in_sec": 0.0, "out_sec": 1.2,
                            }
                        ],
                    },
                ],
            },
        )
        assert r_save.status_code == 200

        # 3) Export multi-track Filmora .wfp & verify V1 (2 split clips) + V2 (1 image overlay) + A1 + A2!
        r_wfp = client.post("/api/editor/export-wfp")
        assert r_wfp.status_code == 200
        body = r_wfp.json()
        assert body["video_tracks_count"] == 2
        assert body["audio_tracks_count"] == 2
        assert body["timeline_beats"] == 3  # 2 V1 split video clips + 1 V2 image overlay!
        assert body["audio_clips_placed"] == 2  # A1 voiceover + A2 SFX!

        with zipfile.ZipFile(body["wfp_path"], "r") as zf:
            pi = json.loads(zf.read("ProjectFolder/project_info.json").decode("utf-8"))
            tl_mid = pi["timeline_mediaId"]
            mi = json.loads(zf.read("ProjectFolder/Medias/medias_info.json").decode("utf-8"))
            tl = json.loads(zf.read(f"ProjectFolder/Medias/{tl_mid}/timeline.wesproj").decode("utf-8"))

            # Image imported with Filmora's exact media_type=16
            img_item = next(v for v in mi["media_items"].values() if v.get("name") == "networth_card")
            assert img_item["media_type"] == 16

            tracks = tl["timelineInfos"][0]["trackInfos"]
            v_tracks = [t for t in tracks if t.get("trackType") == 1 and t.get("clipList")]
            a_tracks = [t for t in tracks if t.get("trackType") == 2 and t.get("clipList")]
            assert len(v_tracks) == 2  # V1 + V2 overlay track!
            assert len(v_tracks[0]["clipList"]) == 2  # Split cut preserved!
            assert v_tracks[0]["clipList"][0]["outPoint"] == 25_000_000
            assert v_tracks[0]["clipList"][1]["inPoint"] == 25_000_000
            assert len(v_tracks[1]["clipList"]) == 1  # V2 image overlay!
            assert v_tracks[1]["clipList"][0]["inPoint"] == 36_000_000_000  # Filmora image offset
            assert len(a_tracks) == 2  # A1 voiceover + A2 SFX!
            assert a_tracks[1]["clipList"][0]["tlBegin"] == 24_000_000  # SFX at 2.4s!


def test_mansion_images_specific_car_matching_rapping_hook_and_bin_sorting(tmp_path: Path):
    import cv2
    import numpy as np

    from director.arranger import arrange_beats_multitrack, load_available_clips_for_arranger

    proj = tmp_path / "WizRetention"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    # Create real clips: sit-down podcast, live rapping/concert clip, Ferrari clip, Dodge Challenger clip, Private Jet clip
    clip_specs = [
        ("solo_podcast.mp4", "solo", "Solo Person", "podcast_sitdown.mp4", 87.0, 118.0, "solo"),
        ("concerts_rapping.mp4", "concerts", "Concerts & Stage", "live_tour_rap.mp4", 86.0, 126.0, "broll"),
        ("cars_ferrari.mp4", "cars_and_jets", "Cars & Private Jets", "ferrari_showcase.mp4", 93.0, 130.0, "broll"),
        ("cars_dodge_challenger.mp4", "cars_and_jets", "Cars & Private Jets", "dodge_challenger_drive.mp4", 84.0, 120.0, "broll"),
        ("jets_gulfstream.mp4", "cars_and_jets", "Cars & Private Jets", "private_jet_tarmac.mp4", 95.0, 135.0, "broll"),
    ]
    manifest = []
    for fname, cat, label, src, q, sharp, root in clip_specs:
        if root == "solo":
            p = cfg.output_path / fname
            rel = fname
        else:
            p = cfg.broll_output_path / cat / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            rel = f"{cat}/{fname}"
        _make_dummy_clip(p, color="0x1e3a8a", duration=4.5)
        manifest.append(
            {
                "clip_id": Path(fname).stem,
                "filename": fname,
                "thumbnail": "",
                "source_video": src,
                "start_sec": 0.0,
                "end_sec": 4.5,
                "duration_sec": 4.5,
                "avg_similarity": 0.7 if cat == "solo" else 0.30,
                "avg_face_pct": 8.0 if cat == "solo" else 0.0,
                "avg_sharpness": sharp,
                "quality_score": q,
                "created_at": "",
                "category": cat,
                "category_label": label,
                "output_root": root,
                "relative_path": rel,
            }
        )
    save_manifest(cfg.output_path, manifest)

    # Create uploaded images in editor_assets/:
    # 1) Filename-named mansion image (calabasas_mansion.png)
    # 2) Generically-named mansion image (IMG_9021.png) recognized ONLY by CLIP visual embedding!
    # 3) Specific car image (porsche_911.png) for a Porsche beat where no Porsche video clip exists!
    assets_dir = cfg.output_path / ".director" / "editor_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Give each image a distinct BGR color so FakeClipEngine returns deterministic visual embeddings
    cv2.imwrite(str(assets_dir / "calabasas_mansion.png"), np.full((120, 160, 3), (20, 180, 20), dtype=np.uint8))
    cv2.imwrite(str(assets_dir / "IMG_9021.png"), np.full((120, 160, 3), (20, 200, 20), dtype=np.uint8))
    cv2.imwrite(str(assets_dir / "porsche_911.png"), np.full((120, 160, 3), (200, 30, 30), dtype=np.uint8))

    class FakeClipEngine:
        """Deterministic 4-dim CLIP stub: dim0=mansion, dim1=porsche/car, dim2=jet, dim3=distractor."""

        def encode_frames(self, frames: list[np.ndarray]) -> np.ndarray:
            out = []
            for f in frames:
                b, g, r = float(f[0, 0, 0]), float(f[0, 0, 1]), float(f[0, 0, 2])
                if g > 150:  # Green -> Mansion visual embedding
                    v = np.array([0.96, 0.05, 0.02, 0.02], dtype=np.float32)
                elif b > 150:  # Blue -> Porsche/car visual embedding
                    v = np.array([0.05, 0.96, 0.02, 0.02], dtype=np.float32)
                else:
                    v = np.array([0.05, 0.05, 0.05, 0.96], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
            return np.stack(out, axis=0)

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            out = []
            for t in texts:
                tl = t.lower()
                if any(w in tl for w in ("mansion", "villa", "estate", "house", "calabasas", "pool")):
                    v = np.array([0.95, 0.05, 0.02, 0.02], dtype=np.float32)
                elif any(w in tl for w in ("porsche", "car", "challenger", "ferrari")):
                    v = np.array([0.05, 0.95, 0.02, 0.02], dtype=np.float32)
                elif any(w in tl for w in ("jet", "airplane", "tarmac")):
                    v = np.array([0.02, 0.05, 0.95, 0.02], dtype=np.float32)
                else:
                    v = np.array([0.02, 0.02, 0.02, 0.95], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
            return np.stack(out, axis=0)

    # 1) Media Bin cards are sorted best-looking / highest retention score FIRST (rapping concert leads!)
    sorted_clips = load_available_clips_for_arranger(cfg)
    assert sorted_clips[0]["filename"] == "concerts_rapping.mp4"
    assert sorted_clips[0]["retention_score"] > sorted_clips[-1]["retention_score"]

    # 2) Run multi-track Auto-Arrange across 5 beats:
    #    Beat 1 (0s, hook opener): should pick high-energy rapping concert clip over sit-down podcast!
    #    Beat 2 (4s, mansion): no mansion video clip -> V2 auto-places calabasas_mansion.png!
    #    Beat 3 (8.5s, specific car: Dodge Challenger): V1 picks cars_dodge_challenger.mp4 over higher-Q Ferrari & Jet!
    #    Beat 4 (13s, second mansion sentence): V2 auto-places unnamed IMG_9021.png (recognized by CLIP)!
    #    Beat 5 (17.5s, specific car: Porsche 911): no Porsche video clip -> V2 auto-places porsche_911.png!
    beats = [
        NarrationBeat(1, 0.0, 4.0, 4.0, "Wiz Khalifa rose from Pittsburgh to become a global icon.", "period"),
        NarrationBeat(2, 4.0, 8.5, 4.5, "He bought a massive seven million dollar mansion in Calabasas.", "period"),
        NarrationBeat(3, 8.5, 13.0, 4.5, "In his driveway sits his custom yellow Dodge Challenger muscle car.", "period"),
        NarrationBeat(4, 13.0, 17.5, 4.5, "Behind the estate is a giant luxury swimming pool and mountain view.", "period"),
        NarrationBeat(5, 17.5, 22.0, 4.5, "He also cruises Beverly Hills in a sleek black Porsche 911.", "end"),
    ]

    v1_items, v2_overlays = arrange_beats_multitrack(
        beats,
        sorted_clips,
        cfg,
        cooldown_sec=180.0,
        broll_engine=FakeClipEngine(),  # type: ignore[arg-type]
        assets_dir=assets_dir,
    )

    assert len(v1_items) == 5
    # Hook opener -> high-energy rapping/concert clip wins over sit-down podcast!
    assert v1_items[0].clip_filename == "concerts_rapping.mp4"
    # Specific car match -> Dodge Challenger wins over higher-Q Ferrari & Private Jet!
    assert v1_items[2].clip_filename == "cars_dodge_challenger.mp4"
    assert "Dodge Challenger" in v1_items[2].match_reason

    # V2 overlays: Beat 2 (calabasas_mansion.png), Beat 4 (unnamed IMG_9021.png via CLIP!), Beat 5 (porsche_911.png)!
    v2_by_beat = {ov["index"]: ov for ov in v2_overlays}
    assert 2 in v2_by_beat
    assert v2_by_beat[2]["clip_filename"] == "calabasas_mansion.png"
    assert v2_by_beat[2]["media_kind"] == "image"
    assert 4 in v2_by_beat
    assert v2_by_beat[4]["clip_filename"] == "IMG_9021.png"  # Generically named photo recognized via CLIP!
    assert 5 in v2_by_beat
    assert v2_by_beat[5]["clip_filename"] == "porsche_911.png"  # Exact mentioned car image placed on V2!
