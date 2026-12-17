"""Local AI face detection, reference bank loading, and sharpness scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
import warnings

import cv2
import numpy as np

from .config import IMAGE_EXTENSIONS

warnings.filterwarnings(
    "ignore",
    message=r".*estimate.*deprecated.*",
    category=FutureWarning,
    module=r"insightface\.utils\.face_align",
)


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    area_ratio: float
    embedding: np.ndarray
    det_score: float
    sharpness: float


@dataclass
class ReferencePhotoResult:
    filename: str
    path: str
    has_face: bool
    face_count: int
    det_score: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "path": self.path,
            "has_face": self.has_face,
            "face_count": self.face_count,
            "det_score": round(self.det_score, 3),
            "error": self.error,
        }


def imread_unicode(image_path: Path) -> Optional[np.ndarray]:
    """Read an image safely on Windows even if the path has non-ASCII characters."""
    try:
        data = np.fromfile(str(image_path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_face_sharpness(frame: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    """Estimate focus sharpness on the cropped face region using Laplacian variance.

    We resize the crop to a normalized width (160px) before computing the Laplacian so
    the threshold stays consistent across 720p, 1080p, and 4K footage.
    """
    h, w = frame.shape[:2]
    x1 = max(0, int(bbox[0]))
    y1 = max(0, int(bbox[1]))
    x2 = min(w, int(bbox[2]))
    y2 = min(h, int(bbox[3]))

    if x2 - x1 < 16 or y2 - y1 < 16:
        return 0.0

    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    target_w = 160
    scale = target_w / max(1, gray.shape[1])
    target_h = max(16, int(gray.shape[0] * scale))
    norm = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(norm, cv2.CV_64F).var())


class FaceEngine:
    """Wrapper around InsightFace (SCRFD + ArcFace ONNX) with multi-photo target matching."""

    def __init__(self, model_name: str = "buffalo_l", det_size: int = 640) -> None:
        self.model_name = model_name
        self.det_size = det_size
        self._app = None
        self._reference_embeddings: list[np.ndarray] = []
        self._reference_mean: Optional[np.ndarray] = None

    def load_model(self) -> None:
        if self._app is not None:
            return
        from insightface.app import FaceAnalysis

        # Prefer DirectML if installed on Windows GPU, otherwise CPUExecutionProvider
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        providers.append("CPUExecutionProvider")

        # Only load detection + recognition (skips unused 3D/2D landmarks & gender/age -> ~2x faster on CPU!)
        app = FaceAnalysis(
            name=self.model_name,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        app.prepare(ctx_id=0, det_size=(self.det_size, self.det_size), det_thresh=0.40)
        self._app = app

    @property
    def is_loaded(self) -> bool:
        return self._app is not None

    def detect_faces(self, frame: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in a BGR frame and compute area ratio + sharpness.

        Downscales oversized 1440p/4K frames to max 1280px wide before InsightFace
        (still 2x larger than det_size=640 so detection/embedding accuracy is unchanged,
        while decoding & preprocessing is significantly faster on CPU).
        """
        if self._app is None:
            self.load_model()

        h, w = frame.shape[:2]
        frame_area = max(1.0, float(h * w))

        scale = 1.0
        det_frame = frame
        if w > 1280:
            scale = 1280.0 / float(w)
            new_h = max(64, int(round(h * scale)))
            det_frame = cv2.resize(frame, (1280, new_h), interpolation=cv2.INTER_AREA)

        raw_faces = self._app.get(det_frame)

        inv_scale = 1.0 / scale
        results: list[DetectedFace] = []
        for f in raw_faces:
            x1, y1, x2, y2 = [float(v) * inv_scale for v in f.bbox]
            area = max(0.0, (x2 - x1) * (y2 - y1))
            area_ratio = area / frame_area
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                raw_emb = getattr(f, "embedding", None)
                if raw_emb is None:
                    continue
                norm = float(np.linalg.norm(raw_emb))
                emb = raw_emb / norm if norm > 0 else raw_emb
            # Sharpness computed on scaled frame (compute_face_sharpness normalizes to 160px anyway)
            sx1, sy1, sx2, sy2 = [float(v) for v in f.bbox]
            sharp = compute_face_sharpness(det_frame, (sx1, sy1, sx2, sy2))
            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    area_ratio=area_ratio,
                    embedding=np.asarray(emb, dtype=np.float32),
                    det_score=float(getattr(f, "det_score", 0.0)),
                    sharpness=sharp,
                )
            )
        return results

    def load_reference_folder(self, reference_dir: Path) -> list[ReferencePhotoResult]:
        """Load 1 or more reference photos of the target person from reference_dir."""
        if not reference_dir.exists():
            raise FileNotFoundError(f"Reference folder not found: {reference_dir}")

        image_files = sorted(
            p
            for p in reference_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_files:
            raise FileNotFoundError(
                f"No reference photos found in '{reference_dir}'. "
                "Add 1–5 clear photos of your subject (front + 3/4 angles work best)."
            )

        return self.load_reference_images(image_files)

    def load_reference_images(self, image_paths: Iterable[Path]) -> list[ReferencePhotoResult]:
        """Extract normalized face embeddings from a list of reference photos."""
        self.load_model()
        embeddings: list[np.ndarray] = []
        results: list[ReferencePhotoResult] = []

        for img_path in image_paths:
            img = imread_unicode(img_path)
            if img is None:
                results.append(
                    ReferencePhotoResult(
                        filename=img_path.name,
                        path=str(img_path),
                        has_face=False,
                        face_count=0,
                        error="Could not read image file",
                    )
                )
                continue

            faces = self.detect_faces(img)
            if not faces:
                results.append(
                    ReferencePhotoResult(
                        filename=img_path.name,
                        path=str(img_path),
                        has_face=False,
                        face_count=0,
                        error="No face detected — use a clearer photo",
                    )
                )
                continue

            # Pick the largest face in the reference photo
            largest = max(faces, key=lambda f: f.area_ratio)
            embeddings.append(largest.embedding)
            results.append(
                ReferencePhotoResult(
                    filename=img_path.name,
                    path=str(img_path),
                    has_face=True,
                    face_count=len(faces),
                    det_score=largest.det_score,
                )
            )

        if not embeddings:
            raise ValueError(
                "No usable face was detected in any reference photo. "
                "Please add at least one clear, well-lit photo of the subject."
            )

        self._reference_embeddings = embeddings
        mean_vec = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(mean_vec))
        self._reference_mean = mean_vec / norm if norm > 0 else mean_vec
        return results

    def inspect_single_reference(self, image_path: Path) -> ReferencePhotoResult:
        """Check whether a single uploaded reference image contains a detectable face."""
        img = imread_unicode(image_path)
        if img is None:
            return ReferencePhotoResult(
                filename=image_path.name,
                path=str(image_path),
                has_face=False,
                face_count=0,
                error="Could not read image file",
            )
        faces = self.detect_faces(img)
        if not faces:
            return ReferencePhotoResult(
                filename=image_path.name,
                path=str(image_path),
                has_face=False,
                face_count=0,
                error="No face detected",
            )
        largest = max(faces, key=lambda f: f.area_ratio)
        return ReferencePhotoResult(
            filename=image_path.name,
            path=str(image_path),
            has_face=True,
            face_count=len(faces),
            det_score=largest.det_score,
        )

    def match_similarity(self, embedding: np.ndarray) -> float:
        """Compute best cosine similarity against all reference embeddings + mean centroid.

        Using the max across individual reference angles (front, 3/4 left, 3/4 right)
        dramatically improves recall on podcast & interview footage without sacrificing precision.
        """
        if not self._reference_embeddings:
            raise RuntimeError("No reference embeddings loaded.")

        scores = [float(np.dot(ref, embedding)) for ref in self._reference_embeddings]
        if self._reference_mean is not None:
            scores.append(float(np.dot(self._reference_mean, embedding)))
        return max(scores)
