"""End-to-end automated tests for Director config, video cutting, solo filtering, and web API."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from director.broll_engine import BROLL_PRESETS, BrollEngine, BrollMatch, DISTRACTOR_PROMPTS, build_topic_specs
from director.config import ExtractionConfig, ensure_project_folders
from director.curator import curate_project_clips, select_best_per_visual_setup
from director.extractor import (
    BrollWindowEvaluation,
    SoloExtractor,
    check_frame_passes,
    load_manifest,
    merge_broll_action_sequences,
    save_manifest,
    split_scene_into_windows,
)
from director.face_engine import DetectedFace, FaceEngine, compute_face_sharpness
from director.logo_blur import detect_logo_mask_from_frames
from director.server import app
from director.subtitle_blur import (
    detect_subtitle_boxes,
    export_clip_with_dynamic_subtitle_blur,
    has_subtitles_in_frames,
)
from director.video_utils import (
    cut_clip,
    detect_burned_in_captions,
    detect_caption_box,
    generate_thumbnail,
    get_ffmpeg_path,
    is_still_image_window,
    probe_video,
)


def _make_test_video(path: Path, duration_sec: float = 6.0, fps: int = 15) -> None:
    """Create a synthetic two-scene MP4 video with FFmpeg (scene 1: blue, scene 2: green)."""
    ffmpeg = get_ffmpeg_path()
    half = duration_sec / 2.0
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x1e3a8a:s=320x180:r={fps}:d={half}",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x14532d:s=320x180:r={fps}:d={half}",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


class FakeFaceEngine(FaceEngine):
    """Deterministic fake face engine for testing extraction rules without real portraits."""

    def __init__(self, target_vec: np.ndarray, other_vec: np.ndarray) -> None:
        super().__init__()
        self.target_vec = target_vec / np.linalg.norm(target_vec)
        self.other_vec = other_vec / np.linalg.norm(other_vec)
        self._reference_embeddings = [self.target_vec]
        self._reference_mean = self.target_vec
        self._loaded = False

    def load_model(self) -> None:
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_reference_folder(self, reference_dir: Path):
        from director.face_engine import ReferencePhotoResult

        return [
            ReferencePhotoResult(
                filename="target.jpg",
                path=str(reference_dir / "target.jpg"),
                has_face=True,
                face_count=1,
                det_score=0.99,
            )
        ]

    def detect_faces(self, frame: np.ndarray) -> list[DetectedFace]:
        # Blue-dominant scene -> solo target face (passes)
        # Green-dominant scene -> 2 faces (two-shot podcast, must be rejected!)
        mean_bgr = frame.mean(axis=(0, 1))
        if mean_bgr[0] > mean_bgr[1]:
            return [
                DetectedFace(
                    bbox=(80.0, 20.0, 220.0, 160.0),
                    area_ratio=0.12,
                    embedding=self.target_vec,
                    det_score=0.98,
                    sharpness=120.0,
                )
            ]
        return [
            DetectedFace(
                bbox=(20.0, 20.0, 120.0, 120.0),
                area_ratio=0.08,
                embedding=self.target_vec,
                det_score=0.95,
                sharpness=110.0,
            ),
            DetectedFace(
                bbox=(180.0, 20.0, 280.0, 120.0),
                area_ratio=0.08,
                embedding=self.other_vec,
                det_score=0.94,
                sharpness=110.0,
            ),
        ]


def test_split_scene_into_windows():
    # Short clip rejected
    assert split_scene_into_windows(0.0, 1.5, min_duration=2.0, max_duration=10.0, trim_edge_margin=0.15) == []

    # Normal scene trims edges
    win = split_scene_into_windows(10.0, 16.0, min_duration=2.0, max_duration=10.0, trim_edge_margin=0.2)
    assert len(win) == 1
    assert pytest.approx(win[0][0], 0.01) == 10.2
    assert pytest.approx(win[0][1], 0.01) == 15.8

    # Long 25s scene splits cleanly into chunks <= 10s
    chunks = split_scene_into_windows(0.0, 25.0, min_duration=2.0, max_duration=10.0, trim_edge_margin=0.15)
    assert len(chunks) == 3
    for s, e in chunks:
        assert 2.0 <= (e - s) <= 10.01


def test_strict_solo_and_sharpness_rules():
    target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    eng = FakeFaceEngine(target, other)
    cfg = ExtractionConfig(
        similarity_threshold=0.45,
        min_face_area_ratio=0.02,
        strict_solo=True,
        enable_sharpness_filter=True,
        min_sharpness=45.0,
    )

    good_face = DetectedFace((0, 0, 100, 100), 0.08, target, 0.99, 90.0)
    second_face = DetectedFace((120, 0, 220, 100), 0.08, other, 0.99, 90.0)
    blurry_face = DetectedFace((0, 0, 100, 100), 0.08, target, 0.99, 12.0)
    tiny_face = DetectedFace((0, 0, 20, 20), 0.005, target, 0.99, 90.0)

    assert check_frame_passes([good_face], eng, cfg)[0] is True
    assert check_frame_passes([good_face, second_face], eng, cfg)[0] is False
    assert check_frame_passes([blurry_face], eng, cfg)[0] is False
    assert check_frame_passes([tiny_face], eng, cfg)[0] is False
    assert check_frame_passes([second_face], eng, cfg)[0] is False


def test_sharpness_distinguishes_sharp_vs_blurry():
    # High-frequency checkerboard vs flat blur
    sharp_img = np.zeros((200, 200, 3), dtype=np.uint8)
    sharp_img[::4, :, :] = 255
    sharp_img[:, ::4, :] = 255
    blurry_img = cv2.GaussianBlur(sharp_img, (21, 21), 8)

    s_sharp = compute_face_sharpness(sharp_img, (20, 20, 180, 180))
    s_blur = compute_face_sharpness(blurry_img, (20, 20, 180, 180))
    assert s_sharp > s_blur * 5


def test_end_to_end_extraction_and_ffmpeg_cut(tmp_path: Path):
    raw_dir = tmp_path / "raw_videos"
    ref_dir = tmp_path / "reference_faces"
    out_dir = tmp_path / "solo_clips"
    raw_dir.mkdir()
    ref_dir.mkdir()
    out_dir.mkdir()

    vid_path = raw_dir / "podcast_sample.mp4"
    _make_test_video(vid_path, duration_sec=8.0, fps=15)

    info = probe_video(vid_path)
    assert info.width == 320
    assert info.height == 180
    assert info.duration >= 7.5

    # Dummy reference file (FakeFaceEngine handles reference loading)
    (ref_dir / "target.jpg").write_bytes(b"fake")

    cfg = ExtractionConfig(
        input_folder=str(raw_dir),
        reference_folder=str(ref_dir),
        output_folder=str(out_dir),
        broll_output_folder=str(tmp_path / "broll_clips"),
        extract_solo=True,
        extract_broll=False,
        enable_smart_curation=False,
        skip_still_images=False,
        min_clip_duration=2.0,
        max_clip_duration=10.0,
        strict_solo=True,
        strip_audio=True,
        export_mode="accurate",
    )

    target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    engine = FakeFaceEngine(target, other)

    events = []
    extractor = SoloExtractor(cfg, engine=engine, progress_cb=events.append)
    records = extractor.run()

    # Scene 1 (blue, 0-4s) has solo target -> extracted!
    # Scene 2 (green, 4-8s) has 2 faces -> rejected!
    assert len(records) == 1
    clip_file = out_dir / records[0].filename
    thumb_file = out_dir / ".director" / "thumbs" / records[0].thumbnail
    assert clip_file.exists()
    assert thumb_file.exists()

    cut_info = probe_video(clip_file)
    assert 2.5 <= cut_info.duration <= 4.2

    manifest = load_manifest(out_dir)
    assert len(manifest) == 1
    assert manifest[0]["source_video"] == "podcast_sample.mp4"
    assert any(ev.stage == "done" for ev in events)


def test_dashboard_api_endpoints(tmp_path: Path):
    cfg = ExtractionConfig(
        input_folder=str(tmp_path / "raw_videos"),
        reference_folder=str(tmp_path / "reference_faces"),
        output_folder=str(tmp_path / "solo_clips"),
    )
    ensure_project_folders(cfg)
    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)

    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ):
        client = TestClient(app)

        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Director" in r_root.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        data = r_status.json()
        assert data["ffmpeg_available"] is True
        assert data["counts"]["raw_videos"] == 0

        r_cfg = client.get("/api/config")
        assert r_cfg.status_code == 200
        assert "similarity_threshold" in r_cfg.json()

        # Upload a small PNG reference image
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        r_up = client.post(
            "/api/references/upload",
            files={"files": ("subject.png", buf.tobytes(), "image/png")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["saved"] == ["subject.png"]

        r_refs = client.get("/api/references")
        assert len(r_refs.json()["items"]) == 1

        r_del = client.delete("/api/references/subject.png")
        assert r_del.status_code == 200
        assert len(client.get("/api/references").json()["items"]) == 0

        r_presets = client.get("/api/broll/presets")
        assert r_presets.status_code == 200
        keys = [p["key"] for p in r_presets.json()["presets"]]
        assert "cars_and_jets" in keys
        assert "concerts" in keys


class FakeBrollEngine(BrollEngine):
    """Deterministic fake CLIP engine: green scenes -> Private Jets, blue scenes -> no match."""

    def load_model(self) -> None:
        self._model = object()

    def configure_topics(self, preset_keys, custom_topics):
        return [(k, lbl) for k, lbl, _ in build_topic_specs(preset_keys, custom_topics)]

    def encode_frames(self, bgr_frames):
        # Map dominant BGR color to distinct unit vectors so different scenes form distinct clusters
        vecs = []
        for frame in bgr_frames:
            mean = frame.mean(axis=(0, 1)).astype(np.float32) + 1e-4
            vecs.append(mean / np.linalg.norm(mean))
        return np.stack(vecs, axis=0) if vecs else np.empty((0, 3), dtype=np.float32)

    def classify_frames(self, bgr_frames, *, similarity_threshold=0.25, margin_threshold=0.025):
        out = []
        for frame in bgr_frames:
            mean_bgr = frame.mean(axis=(0, 1))
            if mean_bgr[1] > mean_bgr[0]:
                out.append(
                    BrollMatch(
                        topic_key="private_jets",
                        topic_label="Private Jets",
                        similarity=0.31,
                        distractor_similarity=0.18,
                        margin=0.13,
                        sharpness=95.0,
                    )
                )
            else:
                out.append(None)
        return out


def test_single_pass_solo_and_broll_extraction(tmp_path: Path):
    raw_dir = tmp_path / "raw_videos"
    ref_dir = tmp_path / "reference_faces"
    solo_dir = tmp_path / "solo_clips"
    broll_dir = tmp_path / "broll_clips"
    raw_dir.mkdir()
    ref_dir.mkdir()
    solo_dir.mkdir()
    broll_dir.mkdir()

    vid_path = raw_dir / "lifestyle_tour.mp4"
    _make_test_video(vid_path, duration_sec=8.0, fps=15)
    (ref_dir / "target.jpg").write_bytes(b"fake")

    cfg = ExtractionConfig(
        input_folder=str(raw_dir),
        reference_folder=str(ref_dir),
        output_folder=str(solo_dir),
        broll_output_folder=str(broll_dir),
        extract_solo=True,
        extract_broll=True,
        skip_still_images=False,
        broll_topics=["private_jets", "cars"],
        custom_broll_topics=["helicopter"],
        min_clip_duration=2.0,
        broll_min_duration=2.0,
    )

    target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    records = SoloExtractor(
        cfg,
        engine=FakeFaceEngine(target, other),
        broll_engine=FakeBrollEngine(),
    ).run()

    # Scene 1 (blue) -> Solo Person clip in solo_clips/
    # Scene 2 (green) -> Private Jets clip in broll_clips/private_jets/
    solo_recs = [r for r in records if r.output_root == "solo"]
    broll_recs = [r for r in records if r.output_root == "broll"]
    assert len(solo_recs) == 1
    assert len(broll_recs) == 1
    assert broll_recs[0].category == "private_jets"
    assert (solo_dir / solo_recs[0].filename).exists()
    assert (broll_dir / "private_jets" / broll_recs[0].filename).exists()

    manifest = load_manifest(solo_dir, broll_dir)
    assert len(manifest) == 2

    # Verify API streams and clears B-roll clips cleanly
    with patch("director.server.ExtractionConfig.load", return_value=cfg):
        client = TestClient(app)
        clips = client.get("/api/clips").json()["items"]
        assert len(clips) == 2
        broll_clip = next(c for c in clips if c["category"] == "private_jets")
        r_vid = client.get(broll_clip["video_url"])
        assert r_vid.status_code == 200

        r_clr = client.post("/api/clips/clear?category=private_jets")
        assert r_clr.status_code == 200
        assert r_clr.json()["removed"] == 1
        assert len(client.get("/api/clips").json()["items"]) == 1


def test_per_person_project_folder_workflow(tmp_path: Path):
    person_dir = tmp_path / "Wiz_Khalifa"
    person_dir.mkdir()
    vid1 = person_dir / "podcast_1.mp4"
    _make_test_video(vid1, duration_sec=6.0, fps=15)

    cfg = ExtractionConfig()
    cfg.set_project_folder(str(person_dir))
    ensure_project_folders(cfg)

    # All outputs & references live inside subfolders of the person's video folder
    assert cfg.input_path == person_dir.resolve()
    assert cfg.reference_path == (person_dir / "reference_faces").resolve()
    assert cfg.output_path == (person_dir / "solo_clips").resolve()
    assert cfg.broll_output_path == (person_dir / "broll_clips").resolve()
    assert cfg.reference_path.is_dir()
    assert cfg.output_path.is_dir()
    assert cfg.broll_output_path.is_dir()

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)

    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ):
        client = TestClient(app)

        # Initial video list sees podcast_1.mp4 + generates cached thumbnail & serves preview
        vids = client.get("/api/videos").json()["items"]
        assert [v["filename"] for v in vids] == ["podcast_1.mp4"]
        assert client.get("/api/videos/preview/podcast_1.mp4").status_code == 200
        assert client.get("/api/videos/thumb/podcast_1.mp4").status_code == 200

        # Simulate user downloading a new video directly into the person's folder, then clicking Refresh
        vid2 = person_dir / "cars_tour_2.mp4"
        _make_test_video(vid2, duration_sec=4.0, fps=15)
        refreshed = client.get("/api/videos?refresh=1").json()["items"]
        assert sorted(v["filename"] for v in refreshed) == ["cars_tour_2.mp4", "podcast_1.mp4"]

        # Switching project folder while a job is running must be blocked (409)
        from director import server as srv

        with srv.job.lock:
            srv.job.running = True
        try:
            r_blocked = client.post("/api/project/select", json={"folder": str(person_dir)})
            assert r_blocked.status_code == 409
        finally:
            with srv.job.lock:
                srv.job.running = False


def test_zero_copy_linked_videos_and_safe_unlink(tmp_path: Path):
    project_dir = tmp_path / "Wiz_Project"
    downloads_dir = tmp_path / "External_Downloads"
    project_dir.mkdir()
    downloads_dir.mkdir()

    ext_vid = downloads_dir / "external_jet_video.mp4"
    _make_test_video(ext_vid, duration_sec=6.0, fps=15)

    cfg = ExtractionConfig()
    cfg.set_project_folder(str(project_dir))
    ensure_project_folders(cfg)
    cfg.extract_solo = False
    cfg.extract_broll = True
    cfg.skip_still_images = False
    cfg.broll_topics = ["private_jets"]
    cfg.broll_min_duration = 2.0

    with patch("director.server.ExtractionConfig.load", return_value=cfg):
        client = TestClient(app)

        # Link external video from Downloads without copying it into project_dir
        r_link = client.post("/api/videos/link", json={"paths": [str(ext_vid)]})
        assert r_link.status_code == 200
        assert not (project_dir / ext_vid.name).exists()  # ZERO copy verified!

        vids = client.get("/api/videos").json()["items"]
        assert len(vids) == 1
        assert vids[0]["source_kind"] == "linked"
        vid_id = vids[0]["video_id"]
        assert client.get(f"/api/videos/preview/{vid_id}").status_code == 200
        assert client.get(f"/api/videos/thumb/{vid_id}").status_code == 200

        # Extractor reads directly from external path and saves output in project_dir/broll_clips/
        records = SoloExtractor(cfg, broll_engine=FakeBrollEngine()).run()
        assert len(records) == 1
        assert (project_dir / "broll_clips" / "private_jets" / records[0].filename).exists()
        assert not (project_dir / ext_vid.name).exists()  # Still zero copies of raw video!

        # Removing from Project Media unlinks it WITHOUT deleting the original file on disk
        r_del = client.delete(f"/api/videos/{vid_id}")
        assert r_del.status_code == 200
        assert r_del.json()["kept_on_disk"] is True
        assert ext_vid.exists()  # Original file untouched!
        assert client.get("/api/videos").json()["items"] == []


def test_visual_setup_clustering_caps_podcast_keeps_distinct_scenes():
    # 8 clips from same sit-down podcast setup (cluster A, slight pose variations, quality 50..85)
    # 3 clips from distinct outdoor setup (cluster B)
    # 2 clips from distinct car garage setup (cluster C)
    rng = np.random.default_rng(42)
    base_podcast = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    base_outdoor = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    base_garage = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    def jitter(base, idx):
        noise = np.array([0.0, 0.06 * (idx + 1), -0.05 * ((idx % 3) + 1), 0.07 * ((idx % 4) + 1)], dtype=np.float32)
        v = base + noise
        return (v / np.linalg.norm(v)).astype(np.float32)

    items = []
    embs = []
    # 8 sit-down podcast clips with qualities 50, 55, 60, 65, 70, 75, 80, 85
    for i in range(8):
        items.append({"filename": f"podcast_{i}.mp4", "quality_score": 50.0 + i * 5.0})
        embs.append(jitter(base_podcast, i))
    # 3 distinct outdoor clips
    for i in range(3):
        items.append({"filename": f"outdoor_{i}.mp4", "quality_score": 60.0 + i * 5.0})
        embs.append(jitter(base_outdoor, i))
    # 2 distinct garage clips
    for i in range(2):
        items.append({"filename": f"garage_{i}.mp4", "quality_score": 70.0 + i * 5.0})
        embs.append(jitter(base_garage, i))

    kept, removed, setups = select_best_per_visual_setup(
        items, embs, max_per_setup=4, setup_similarity=0.86
    )

    assert setups == 3
    kept_names = {x["filename"] for x in kept}
    # Top 4 highest-quality sit-down podcast clips kept (podcast_4..7), lower 4 removed!
    assert {f"podcast_{i}.mp4" for i in range(4, 8)}.issubset(kept_names)
    assert all(f"podcast_{i}.mp4" not in kept_names for i in range(0, 4))
    # ALL clips from the other two distinct scenes kept!
    assert {f"outdoor_{i}.mp4" for i in range(3)}.issubset(kept_names)
    assert {f"garage_{i}.mp4" for i in range(2)}.issubset(kept_names)
    assert len(kept) == 9
    assert len(removed) == 4


def test_curate_api_endpoint_prunes_disk_files(tmp_path: Path):
    proj = tmp_path / "Wiz"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)
    thumbs = cfg.output_path / ".director" / "thumbs"

    manifest = []
    # 6 nearly identical blue podcast clips + 2 distinct green clips
    for i in range(6):
        fname = f"solo_pod_{i}.mp4"
        tname = f"solo_pod_{i}.jpg"
        (cfg.output_path / fname).write_bytes(b"mp4")
        img = np.full((64, 64, 3), [220, 20 + i * 5, 10 + i * 4], dtype=np.uint8)
        cv2.imwrite(str(thumbs / tname), img)
        manifest.append(
            {
                "clip_id": f"solo_pod_{i}",
                "filename": fname,
                "thumbnail": tname,
                "source_video": "pod.mp4",
                "start_sec": float(i * 10),
                "end_sec": float(i * 10 + 4),
                "duration_sec": 4.0,
                "avg_similarity": 0.6,
                "avg_face_pct": 8.0,
                "avg_sharpness": 100.0,
                "quality_score": 50.0 + i * 8.0,
                "created_at": "",
                "category": "solo",
                "category_label": "Solo Person",
                "output_root": "solo",
                "relative_path": fname,
            }
        )
    for i in range(2):
        fname = f"solo_out_{i}.mp4"
        tname = f"solo_out_{i}.jpg"
        (cfg.output_path / fname).write_bytes(b"mp4")
        img = np.full((64, 64, 3), [20 + i * 5, 220, 15 + i * 5], dtype=np.uint8)
        cv2.imwrite(str(thumbs / tname), img)
        manifest.append(
            {
                "clip_id": f"solo_out_{i}",
                "filename": fname,
                "thumbnail": tname,
                "source_video": "pod.mp4",
                "start_sec": float(100 + i * 10),
                "end_sec": float(104 + i * 10),
                "duration_sec": 4.0,
                "avg_similarity": 0.6,
                "avg_face_pct": 8.0,
                "avg_sharpness": 100.0,
                "quality_score": 70.0 + i * 5.0,
                "created_at": "",
                "category": "solo",
                "category_label": "Solo Person",
                "output_root": "solo",
                "relative_path": fname,
            }
        )
    save_manifest(cfg.output_path, manifest)

    # Use FakeBrollEngine with slightly distinct vectors per image
    class VariedFakeBroll(FakeBrollEngine):
        def encode_frames(self, bgr_frames):
            out = []
            for idx, f in enumerate(bgr_frames):
                m = f.mean(axis=(0, 1)).astype(np.float32)
                v = np.array([m[0], m[1], m[2], float((idx % 5) * 18.0)], dtype=np.float32)
                out.append(v / np.linalg.norm(v))
            return np.stack(out, axis=0)

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file), patch(
        "director.server._get_broll_engine", return_value=VariedFakeBroll()
    ):
        client = TestClient(app)
        r = client.post(
            "/api/clips/curate",
            json={
                "category": "solo",
                "max_clips_per_setup": 4,
                "max_clips_per_source": 0,
                "setup_similarity_threshold": 0.86,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["setups_found"] == 2
        assert body["kept"] == 6  # top 4 podcast + both outdoor clips
        assert body["removed"] == 2
        assert len(load_manifest(cfg.output_path, cfg.broll_output_path)) == 6


def test_merge_broll_action_sequences_car_and_jet_exit():
    # 1) Car driving (0.0-4.5s) + car stopping (4.6-8.8s) -> merged into ONE 8.8s clip
    # 2) Private jet landing (20.0-24.8s) + subject stepping out solo (25.0-29.2s) -> merged into ONE 9.2s clip
    # 3) Private jet clip (40.0-46.0s) + long 8s solo monologue (46.2-54.2s) -> capped cleanly at 10.0s (40.0-50.0s)
    brolls = [
        BrollWindowEvaluation(0.0, 4.5, True, "cars", "Luxury Cars", 4, 4, 0.30, 0.10, 90.0, 80.0),
        BrollWindowEvaluation(4.6, 8.8, True, "cars", "Luxury Cars", 4, 4, 0.32, 0.12, 95.0, 85.0),
        BrollWindowEvaluation(20.0, 24.8, True, "private_jets", "Private Jets", 4, 4, 0.33, 0.11, 88.0, 84.0),
        BrollWindowEvaluation(40.0, 46.0, True, "private_jets", "Private Jets", 4, 4, 0.31, 0.09, 85.0, 81.0),
    ]
    solos = [
        (25.0, 29.2),
        (46.2, 54.2),
    ]

    merged = merge_broll_action_sequences(brolls, solos, max_duration=10.0, max_gap=1.2)
    assert len(merged) == 3

    # Car driving + stopping merged cleanly
    assert pytest.approx(merged[0].start_sec, 0.01) == 0.0
    assert pytest.approx(merged[0].end_sec, 0.01) == 8.8

    # Private jet + subject stepping out merged cleanly into 9.2s
    assert pytest.approx(merged[1].start_sec, 0.01) == 20.0
    assert pytest.approx(merged[1].end_sec, 0.01) == 29.2

    # Long jet + solo capped strictly at 10.0s max
    assert pytest.approx(merged[2].start_sec, 0.01) == 40.0
    assert pytest.approx(merged[2].end_sec, 0.01) == 50.0


def test_caption_detection_and_ffmpeg_blur(tmp_path: Path):
    # 1) Clean frame & busy textured background (shirts/grass/lights) -> NO false-positive blur!
    clean = np.full((360, 640, 3), 45, dtype=np.uint8)
    assert detect_burned_in_captions([clean, clean]) is False

    noisy_bg = np.random.default_rng(12).integers(30, 210, size=(360, 640, 3), dtype=np.uint8)
    assert detect_burned_in_captions([noisy_bg, noisy_bg]) is False

    # 2) Frame with burned-in YouTube-style white captions with dark outline in bottom band
    captioned = clean.copy()
    cv2.putText(
        captioned,
        "INSIDE HIS 100 MILLION DOLLAR EMPIRE",
        (60, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        captioned,
        "INSIDE HIS 100 MILLION DOLLAR EMPIRE",
        (60, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    assert detect_burned_in_captions([captioned, captioned]) is True

    # 3) FFmpeg bottom-caption Gaussian blur produces valid video with blurred bottom & sharp top
    src_vid = tmp_path / "captioned_src.mp4"
    out_vid = tmp_path / "blurred_out.mp4"
    # Build a 2s video with sharp checkerboard pattern across entire frame
    ffmpeg = get_ffmpeg_path()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=15:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src_vid),
        ],
        check=True,
    )
    cut_clip(src_vid, 0.0, 1.5, out_vid, blur_caption_ratio=0.20)
    assert out_vid.exists()
    info = probe_video(out_vid)
    assert info.width == 640 and info.height == 360

    # Compare sharpness of top half vs blurred bottom 20%
    cap = cv2.VideoCapture(str(out_vid))
    ret, frame = cap.read()
    cap.release()
    assert ret and frame is not None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    top_var = float(cv2.Laplacian(gray[20:160, :], cv2.CV_64F).var())
    bot_var = float(cv2.Laplacian(gray[300:355, :], cv2.CV_64F).var())
    assert top_var > bot_var * 3.0


def test_concerts_preset_registered_and_stage_not_distractor():
    assert "concerts" in BROLL_PRESETS
    assert all("stage" not in d.lower() for d in DISTRACTOR_PROMPTS)


def test_tight_subtitle_box_blur_preserves_edges(tmp_path: Path):
    # Centered short subtitle in bottom area
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    cv2.putText(frame, "HE OWNS A JET", (210, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, "HE OWNS A JET", (210, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    box = detect_caption_box([frame, frame])
    assert box is not None
    bx, by, bw, bh = box
    # Tight centered box — does NOT cover full width or top of frame
    assert bx > 0.15
    assert bw < 0.65
    assert by > 0.72

    # Verify FFmpeg blurs ONLY the centered subtitle box while leaving bottom-left corner crisp
    src_vid = tmp_path / "checker.mp4"
    out_vid = tmp_path / "tight_blur.mp4"
    ffmpeg = get_ffmpeg_path()
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=15:duration=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_vid),
        ],
        check=True,
    )
    cut_clip(src_vid, 0.0, 1.0, out_vid, blur_caption_box=(0.30, 0.82, 0.40, 0.14))
    cap = cv2.VideoCapture(str(out_vid))
    ret, out_frame = cap.read()
    cap.release()
    assert ret and out_frame is not None
    gray = cv2.cvtColor(out_frame, cv2.COLOR_BGR2GRAY)
    center_sub_var = float(cv2.Laplacian(gray[300:340, 210:430], cv2.CV_64F).var())
    left_corner_var = float(cv2.Laplacian(gray[300:340, 20:160], cv2.CV_64F).var())
    assert left_corner_var > center_sub_var * 3.0


def test_still_image_and_ken_burns_rejected_while_motion_kept():
    rng = np.random.default_rng(7)
    base = rng.integers(20, 220, size=(360, 640, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.0)
    # Draw crisp features for Ken Burns tracking
    for x in range(60, 580, 70):
        for y in range(60, 300, 60):
            cv2.circle(base, (x, y), 10, (255, 255, 255), -1)

    # 1) Frozen still photo -> True (rejected)
    assert is_still_image_window([base, base.copy(), base.copy()]) is True

    # 2) Ken Burns slow zoom-in on static photo -> True (rejected)
    kb_frames = []
    for k in range(3):
        z = 1.0 + 0.03 * k
        M = cv2.getRotationMatrix2D((320, 180), 0.0, z)
        kb_frames.append(cv2.warpAffine(base, M, (640, 360)))
    assert is_still_image_window(kb_frames) is True

    # 3) Real video motion (moving subject across background) -> False (kept!)
    vid_frames = []
    for k in range(3):
        f = base.copy()
        cv2.rectangle(f, (120 + k * 55, 80), (260 + k * 55, 280), (15, 230, 200), -1)
        vid_frames.append(f)
    assert is_still_image_window(vid_frames) is False


def test_main_subject_allows_tiny_bg_face_rejects_two_shot():
    target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    eng = FakeFaceEngine(target, other)
    cfg = ExtractionConfig(strict_solo=True, allow_tiny_bg_faces=True, similarity_threshold=0.36)

    subject = DetectedFace((100, 50, 260, 210), 0.08, target, 0.98, 90.0)
    tiny_crowd_face = DetectedFace((10, 10, 35, 35), 0.005, other, 0.85, 60.0)
    cohost_face = DetectedFace((350, 60, 490, 200), 0.06, other, 0.96, 85.0)

    # Singing/stage shot with tiny distant crowd face -> PASSED!
    assert check_frame_passes([subject, tiny_crowd_face], eng, cfg)[0] is True
    # 2-person podcast interview with prominent co-host -> REJECTED!
    assert check_frame_passes([subject, cohost_face], eng, cfg)[0] is False


def test_dynamic_ocr_subtitle_detection_zero_false_positives_and_exact_fit():
    # 1) Clean solid frame & busy high-contrast texture (no text) -> ZERO false positives!
    clean = np.full((360, 640, 3), 45, dtype=np.uint8)
    noisy = np.random.default_rng(19).integers(25, 225, size=(360, 640, 3), dtype=np.uint8)
    assert detect_subtitle_boxes(clean) == []
    assert detect_subtitle_boxes(noisy) == []
    assert has_subtitles_in_frames([clean, noisy]) is False

    # 2) Long centered sentence vs short 1-word caption -> box width shrinks tightly to match words!
    long_frame = clean.copy()
    cv2.putText(long_frame, "INSIDE HIS 100 MILLION DOLLAR EMPIRE", (55, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(long_frame, "INSIDE HIS 100 MILLION DOLLAR EMPIRE", (55, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    long_boxes = detect_subtitle_boxes(long_frame)
    assert len(long_boxes) >= 1
    long_x1 = min(b[0] for b in long_boxes)
    long_x2 = max(b[2] for b in long_boxes)
    long_w = long_x2 - long_x1
    assert long_w > 340

    short_frame = clean.copy()
    cv2.putText(short_frame, "WAIT", (290, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(short_frame, "WAIT", (290, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    short_boxes = detect_subtitle_boxes(short_frame)
    assert len(short_boxes) >= 1
    short_x1 = min(b[0] for b in short_boxes)
    short_x2 = max(b[2] for b in short_boxes)
    short_w = short_x2 - short_x1
    assert short_w < long_w * 0.45
    assert has_subtitles_in_frames([clean, short_frame]) is True


def test_dynamic_ocr_tracks_long_short_and_pause_in_exported_video(tmp_path: Path):
    # Build a real 4.5s (15fps, 640x360) video with crisp grid texture everywhere:
    # 0.0-1.5s: long sentence | 1.5-3.0s: short word "WAIT" | 3.0-4.5s: NO subtitle
    src_vid = tmp_path / "dynamic_subs_src.mp4"
    out_vid = tmp_path / "dynamic_subs_out.mp4"
    fps = 15
    w, h = 640, 360

    bg = np.full((h, w, 3), 50, dtype=np.uint8)
    # Crisp vertical & horizontal stripes so Laplacian variance cleanly measures sharpness everywhere
    bg[::6, :, :] = 120
    bg[:, ::6, :] = 120

    def draw_sub(frame: np.ndarray, text: str, x: int, y: int) -> np.ndarray:
        f = frame.copy()
        cv2.putText(f, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(f, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return f

    f_long = draw_sub(bg, "INSIDE HIS 100 MILLION DOLLAR EMPIRE", 45, 325)
    f_short = draw_sub(bg, "WAIT", 290, 325)
    f_none = bg.copy()

    ffmpeg = get_ffmpeg_path()
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(src_vid),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for idx in range(int(4.5 * fps)):
        if idx < int(1.5 * fps):
            proc.stdin.write(f_long.tobytes())
        elif idx < int(3.0 * fps):
            proc.stdin.write(f_short.tobytes())
        else:
            proc.stdin.write(f_none.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    stats = export_clip_with_dynamic_subtitle_blur(src_vid, 0.0, 4.5, out_vid, strip_audio=True)
    assert out_vid.exists()
    assert stats["written_frames"] >= 60
    assert stats["blurred_frames"] > 0

    cap = cv2.VideoCapture(str(out_vid))
    def read_at(sec: float) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
        ret, fr = cap.read()
        assert ret and fr is not None
        return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)

    g_long = read_at(0.75)
    g_short = read_at(2.25)
    g_pause = read_at(3.75)
    cap.release()

    def sharp(gray: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> float:
        return float(cv2.Laplacian(gray[y1:y2, x1:x2], cv2.CV_64F).var())

    # 1) During long sentence (0.75s): BOTH left (x=80..180) and center (x=290..350) subtitle areas are blurred, top stays sharp
    top_s = sharp(g_long, 30, 120, 100, 540)
    left_during_long = sharp(g_long, 305, 332, 80, 180)
    center_during_long = sharp(g_long, 305, 332, 290, 350)
    assert top_s > left_during_long * 4.0
    assert top_s > center_during_long * 4.0

    # 2) During short word "WAIT" (2.25s): center stays blurred, left margin SHRINKS back to sharp!
    left_during_short = sharp(g_short, 305, 332, 80, 180)
    center_during_short = sharp(g_short, 305, 332, 290, 350)
    assert left_during_short > center_during_short * 4.0
    assert left_during_short > left_during_long * 4.0

    # 3) During pause with NO subtitle (3.75s): center returns completely sharp (ZERO blur)!
    center_during_pause = sharp(g_pause, 305, 332, 290, 350)
    assert center_during_pause > center_during_short * 4.0


def test_manual_blur_subtitles_and_undo_restore_api(tmp_path: Path):
    proj = tmp_path / "ManualBlurTest"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    fps, w, h = 15, 640, 360
    bg = np.full((h, w, 3), 50, dtype=np.uint8)
    bg[::6, :, :] = 120
    bg[:, ::6, :] = 120
    sub_frame = bg.copy()
    cv2.putText(sub_frame, "BIG LUXURY CAR", (200, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(sub_frame, "BIG LUXURY CAR", (200, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    ffmpeg = get_ffmpeg_path()

    def write_clip(path: Path, frame: np.ndarray) -> None:
        proc = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for _ in range(fps):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

    clean_clip = cfg.output_path / "solo_clean.mp4"
    sub_clip = cfg.output_path / "solo_subtitled.mp4"
    write_clip(clean_clip, bg)
    write_clip(sub_clip, sub_frame)
    orig_sub_bytes = sub_clip.read_bytes()
    orig_clean_bytes = clean_clip.read_bytes()

    save_manifest(
        cfg.output_path,
        [
            {
                "clip_id": "solo_clean", "filename": "solo_clean.mp4", "thumbnail": "solo_clean.jpg",
                "source_video": "v.mp4", "start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0,
                "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 90.0, "quality_score": 80.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_clean.mp4",
            },
            {
                "clip_id": "solo_subtitled", "filename": "solo_subtitled.mp4", "thumbnail": "solo_subtitled.jpg",
                "source_video": "v.mp4", "start_sec": 2.0, "end_sec": 3.0, "duration_sec": 1.0,
                "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 90.0, "quality_score": 80.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_subtitled.mp4",
            },
        ],
    )

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file):
        client = TestClient(app)

        # 1) Batch Blur Subtitles skips clean clip untouched and blurs ONLY subtitled clip
        r_batch = client.post("/api/clips/blur-subtitles", json={"category": "solo"})
        assert r_batch.status_code == 200
        body = r_batch.json()
        assert body["scanned"] == 2
        assert body["blurred"] == 1
        assert body["skipped_clean"] == 1
        assert clean_clip.read_bytes() == orig_clean_bytes  # 100% untouched!
        assert sub_clip.read_bytes() != orig_sub_bytes

        # 2) Listing clips reports can_restore=True for blurred clip, False for clean clip
        items = {c["filename"]: c for c in client.get("/api/clips").json()["items"]}
        assert items["solo_subtitled.mp4"]["can_restore"] is True
        assert items["solo_clean.mp4"]["can_restore"] is False

        # 3) Clicking Undo Blur restores exact original untouched bytes!
        r_undo = client.post("/api/clips/solo_subtitled.mp4/restore-original")
        assert r_undo.status_code == 200
        assert r_undo.json()["restored"] is True
        assert sub_clip.read_bytes() == orig_sub_bytes

        # 4) Manual single-clip Blur Subs on clean clip leaves it untouched (blurred=False)
        r_single_clean = client.post("/api/clips/solo_clean.mp4/blur-subtitles")
        assert r_single_clean.status_code == 200
        assert r_single_clean.json()["blurred"] is False
        assert clean_clip.read_bytes() == orig_clean_bytes


def test_exact_shape_logo_detection_and_independent_blur_unblur_api(tmp_path: Path):
    # 1) Moving textured video with a CIRCULAR graphic logo in top-right (center=(565, 45), r=24)
    #    Verify the detected mask matches the circular shape & size (NOT a giant corner rectangle!),
    #    AND that a clean moving video without any logo returns None (zero false positives).
    h, w = 360, 640
    rng = np.random.default_rng(77)
    base_tex = rng.integers(30, 210, size=(h, w + 120, 3), dtype=np.uint8)

    clean_frames = []
    circle_logo_frames = []
    text_logo_frames = []

    for i in range(10):
        # Panning textured background so real video motion surrounds the corners
        shift = i * 10
        bg = base_tex[:, shift : shift + w, :].copy()
        clean_frames.append(bg)

        # Circular graphic emblem logo in top-right corner
        cf = bg.copy()
        cv2.circle(cf, (565, 45), 24, (20, 40, 220), -1)
        cv2.circle(cf, (565, 45), 24, (255, 255, 255), 3)
        cv2.circle(cf, (565, 45), 11, (255, 255, 255), 2)
        circle_logo_frames.append(cf)

        # Text channel bug logo ("VLADTV") in top-left corner + burned-in subtitle at bottom
        tf = bg.copy()
        cv2.rectangle(tf, (18, 16), (138, 48), (15, 15, 15), -1)
        cv2.putText(tf, "VLADTV", (24, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(tf, "INSIDE THE GARAGE", (180, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(tf, "INSIDE THE GARAGE", (180, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        text_logo_frames.append(tf)

    # Zero false positives on clean panning video
    assert detect_logo_mask_from_frames(clean_frames) is None

    # Exact circular shape detection: center of circle covered, outside top-right bounding corner NOT covered!
    cmask = detect_logo_mask_from_frames(circle_logo_frames)
    assert cmask is not None
    assert cmask[45, 565] > 0  # center of circular logo is masked
    assert cmask[180, 320] == 0  # center of video frame is untouched
    assert cmask[45, 50] == 0  # opposite top-left corner is untouched
    # Check bounding box is tight around the circle (~48-64px, not huge)
    ys, xs = np.nonzero(cmask)
    assert (xs.max() - xs.min()) < 85
    assert (ys.max() - ys.min()) < 85
    # Verify circularity: pixel area of circle mask < 0.88 * bbox area (NOT a solid square!)
    bbox_area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    mask_fill = float(np.count_nonzero(cmask)) / max(1.0, bbox_area)
    assert mask_fill < 0.88

    # 2) End-to-end API test for /api/clips/blur on marked clips:
    #    Blur Logos -> Blur Subs -> Unblur Logos (keeps Subs!) -> Unblur Subs (restores exact original bytes!)
    proj = tmp_path / "LogoSubApiTest"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)

    ffmpeg = get_ffmpeg_path()

    def write_frames_mp4(path: Path, frs: list[np.ndarray]) -> None:
        proc = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", "10", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for f in frs:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

    clip_both = cfg.output_path / "solo_logo_and_sub.mp4"
    clip_clean = cfg.output_path / "solo_no_logo.mp4"
    write_frames_mp4(clip_both, text_logo_frames)
    write_frames_mp4(clip_clean, clean_frames)
    orig_both_bytes = clip_both.read_bytes()
    orig_clean_bytes = clip_clean.read_bytes()

    save_manifest(
        cfg.output_path,
        [
            {
                "clip_id": "solo_logo_and_sub", "filename": "solo_logo_and_sub.mp4",
                "thumbnail": "solo_logo_and_sub.jpg", "source_video": "v.mp4",
                "start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0,
                "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 90.0, "quality_score": 80.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_logo_and_sub.mp4",
            },
            {
                "clip_id": "solo_no_logo", "filename": "solo_no_logo.mp4",
                "thumbnail": "solo_no_logo.jpg", "source_video": "v.mp4",
                "start_sec": 2.0, "end_sec": 3.0, "duration_sec": 1.0,
                "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 90.0, "quality_score": 80.0,
                "created_at": "", "category": "solo", "category_label": "Solo Person",
                "output_root": "solo", "relative_path": "solo_no_logo.mp4",
            },
        ],
    )

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file):
        client = TestClient(app)

        # A) Mark BOTH clips and run Blur Logos -> blurs ONLY clip_both, leaves clip_clean untouched!
        r1 = client.post(
            "/api/clips/blur",
            json={"target": "logos", "action": "blur", "filenames": ["solo_logo_and_sub.mp4", "solo_no_logo.mp4"]},
        )
        assert r1.status_code == 200
        assert r1.json()["updated"] == 1
        assert r1.json()["skipped_clean"] == 1
        assert clip_clean.read_bytes() == orig_clean_bytes

        items = {c["filename"]: c for c in client.get("/api/clips").json()["items"]}
        assert items["solo_logo_and_sub.mp4"]["logo_blurred"] is True
        assert items["solo_logo_and_sub.mp4"]["subtitle_blurred"] is False

        # B) Now Blur Subs on ONLY the marked clip -> BOTH logo_blurred and subtitle_blurred are True!
        r2 = client.post(
            "/api/clips/blur",
            json={"target": "subtitles", "action": "blur", "filenames": ["solo_logo_and_sub.mp4"]},
        )
        assert r2.status_code == 200
        assert r2.json()["updated"] == 1
        items = {c["filename"]: c for c in client.get("/api/clips").json()["items"]}
        assert items["solo_logo_and_sub.mp4"]["logo_blurred"] is True
        assert items["solo_logo_and_sub.mp4"]["subtitle_blurred"] is True

        # C) Unblur Logos ONLY -> logo_blurred becomes False while subtitle_blurred STAYS True!
        r3 = client.post(
            "/api/clips/blur",
            json={"target": "logos", "action": "unblur", "filenames": ["solo_logo_and_sub.mp4"]},
        )
        assert r3.status_code == 200
        assert r3.json()["updated"] == 1
        items = {c["filename"]: c for c in client.get("/api/clips").json()["items"]}
        assert items["solo_logo_and_sub.mp4"]["logo_blurred"] is False
        assert items["solo_logo_and_sub.mp4"]["subtitle_blurred"] is True

        # D) Unblur Subs -> both off -> restores EXACT original untouched bytes!
        r4 = client.post(
            "/api/clips/blur",
            json={"target": "subtitles", "action": "unblur", "filenames": ["solo_logo_and_sub.mp4"]},
        )
        assert r4.status_code == 200
        assert r4.json()["updated"] == 1
        assert clip_both.read_bytes() == orig_both_bytes
        items = {c["filename"]: c for c in client.get("/api/clips").json()["items"]}
        assert items["solo_logo_and_sub.mp4"]["logo_blurred"] is False
        assert items["solo_logo_and_sub.mp4"]["subtitle_blurred"] is False
        assert items["solo_logo_and_sub.mp4"]["can_restore"] is False


def test_still_image_catches_captioned_and_crossfaded_photos_but_keeps_talking_head():
    rng = np.random.default_rng(101)
    photo = rng.integers(30, 210, size=(360, 640, 3), dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0.8)

    # 1) Frozen photo with animated subtitles flashing at the bottom & side motion -> STILL REJECTED (True)
    captioned_photo = []
    for k, txt in enumerate(["NET WORTH 70 MILLION", "HE BOUGHT A MANSION", "AND 10 CARS", "EVERY YEAR"]):
        f = photo.copy()
        # Animated side bar shimmer + flashing bottom caption
        f[:, :60] = np.clip(f[:, :60].astype(np.int32) + k * 25, 0, 255).astype(np.uint8)
        cv2.putText(f, txt, (120, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        captioned_photo.append(f)
    assert is_still_image_window(captioned_photo) is True

    # 2) Photo slideshow with a crossfade transition on frame 0 -> STILL REJECTED (True)
    dark = np.zeros_like(photo)
    crossfaded = [cv2.addWeighted(dark, 0.5, photo, 0.5, 0), photo.copy(), photo.copy(), photo.copy()]
    assert is_still_image_window(crossfaded) is True

    # 3) Locked-tripod talking-head podcast (studio wall static, ONLY person's head/mouth/hand moves) -> KEPT (False!)
    wall = np.full((360, 640, 3), 42, dtype=np.uint8)
    talking = []
    for k in range(4):
        f = wall.copy()
        # Person's face & shoulders in center; head shifts slightly + mouth opens/closes
        cx = 320 + (k % 2) * 14
        cv2.circle(f, (cx, 155), 55, (150, 175, 215), -1)
        cv2.ellipse(f, (cx, 180), (18, 5 + (k % 2) * 12), 0, 0, 360, (35, 30, 90), -1)
        talking.append(f)
    assert is_still_image_window(talking) is False


def test_best_3_per_source_video_for_walking_footage_and_retroactive_still_removal(tmp_path: Path):
    proj = tmp_path / "WalkingBest3"
    proj.mkdir()
    cfg = ExtractionConfig()
    cfg.set_project_folder(str(proj))
    ensure_project_folders(cfg)
    thumbs = cfg.output_path / ".director" / "thumbs"
    ffmpeg = get_ffmpeg_path()

    def write_video_mp4(path: Path, frames_list: list[np.ndarray]) -> None:
        h, w = frames_list[0].shape[:2]
        proc = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", "10", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        for f in frames_list:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0

    # Real motion frames vs frozen photo slideshow frames
    base = np.full((180, 320, 3), 50, dtype=np.uint8)
    motion_frs = []
    for k in range(12):
        fr = base.copy()
        cv2.rectangle(fr, (40 + k * 14, 30), (110 + k * 14, 145), (30, 210, 190), -1)
        motion_frs.append(fr)
    still_frs = [np.full((180, 320, 3), 90, dtype=np.uint8) for _ in range(12)]
    for fr in still_frs:
        cv2.circle(fr, (160, 90), 40, (220, 180, 140), -1)

    manifest = []
    # 5 real walking clips from walking_tour.mp4 (all different visual backgrounds!) + 1 still-image clip
    for i in range(5):
        fname = f"walk_{i}.mp4"
        tname = f"walk_{i}.jpg"
        write_video_mp4(cfg.output_path / fname, motion_frs)
        cv2.imwrite(str(thumbs / tname), np.full((64, 64, 3), [30 * (i + 1), 220 - 30 * i, 50 + 25 * i], dtype=np.uint8))
        manifest.append(
            {
                "clip_id": f"walk_{i}", "filename": fname, "thumbnail": tname,
                "source_video": "walking_tour.mp4", "start_sec": float(i * 40), "end_sec": float(i * 40 + 4),
                "duration_sec": 4.0, "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 100.0,
                "quality_score": 60.0 + i * 8.0, "created_at": "", "category": "solo",
                "category_label": "Solo Person", "output_root": "solo", "relative_path": fname,
            }
        )

    # 1 frozen still-image clip from walking_tour.mp4 with high quality_score (MUST be removed as still image!)
    write_video_mp4(cfg.output_path / "walk_still_photo.mp4", still_frs)
    cv2.imwrite(str(thumbs / "walk_still_photo.jpg"), np.full((64, 64, 3), [200, 200, 50], dtype=np.uint8))
    manifest.append(
        {
            "clip_id": "walk_still_photo", "filename": "walk_still_photo.mp4", "thumbnail": "walk_still_photo.jpg",
            "source_video": "walking_tour.mp4", "start_sec": 300.0, "end_sec": 304.0,
            "duration_sec": 4.0, "avg_similarity": 0.9, "avg_face_pct": 10.0, "avg_sharpness": 150.0,
            "quality_score": 99.0, "created_at": "", "category": "solo",
            "category_label": "Solo Person", "output_root": "solo", "relative_path": "walk_still_photo.mp4",
        }
    )

    # 2 real motion clips from a DIFFERENT source video (other_vlog.mp4 -> both MUST be kept!)
    for i in range(2):
        fname = f"other_{i}.mp4"
        tname = f"other_{i}.jpg"
        write_video_mp4(cfg.output_path / fname, motion_frs)
        cv2.imwrite(str(thumbs / tname), np.full((64, 64, 3), [20, 40 + 80 * i, 220], dtype=np.uint8))
        manifest.append(
            {
                "clip_id": f"other_{i}", "filename": fname, "thumbnail": tname,
                "source_video": "other_vlog.mp4", "start_sec": float(i * 30), "end_sec": float(i * 30 + 4),
                "duration_sec": 4.0, "avg_similarity": 0.7, "avg_face_pct": 8.0, "avg_sharpness": 100.0,
                "quality_score": 75.0 + i * 5.0, "created_at": "", "category": "solo",
                "category_label": "Solo Person", "output_root": "solo", "relative_path": fname,
            }
        )
    save_manifest(cfg.output_path, manifest)

    # Give every walking clip an orthogonal embedding (simulates walking through totally different backgrounds)
    class DistinctFakeBroll(FakeBrollEngine):
        def encode_frames(self, bgr_frames):
            n = len(bgr_frames)
            eye = np.eye(max(n, 8), dtype=np.float32)
            return eye[:n]

    cfg_file = tmp_path / "config.json"
    cfg.save(cfg_file)
    with patch("director.server.ExtractionConfig.load", return_value=cfg), patch(
        "director.config.DEFAULT_CONFIG_PATH", cfg_file
    ), patch("director.server.DEFAULT_CONFIG_PATH", cfg_file), patch(
        "director.server._get_broll_engine", return_value=DistinctFakeBroll()
    ):
        client = TestClient(app)
        r = client.post(
            "/api/clips/curate",
            json={
                "category": "solo",
                "max_clips_per_setup": 3,
                "max_clips_per_source": 3,
                "remove_still_images": True,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["still_images_removed"] == 1
        assert not (cfg.output_path / "walk_still_photo.mp4").exists()

        surviving = load_manifest(cfg.output_path, cfg.broll_output_path)
        walk_kept = [x for x in surviving if x["source_video"] == "walking_tour.mp4"]
        other_kept = [x for x in surviving if x["source_video"] == "other_vlog.mp4"]
        assert len(walk_kept) == 3  # Capped cleanly to Best 3 from walking_tour.mp4!
        assert len(other_kept) == 2  # Both clips from other_vlog.mp4 preserved!
        assert any(x["filename"] == "walk_4.mp4" for x in walk_kept)  # Highest quality walking clip always kept!







