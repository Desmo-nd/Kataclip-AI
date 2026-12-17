"""Local CLIP vision-language engine for extracting lifestyle B-roll (private jets, cars, etc.)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BrollPreset:
    key: str
    label: str
    prompts: tuple[str, ...]


BROLL_PRESETS: dict[str, BrollPreset] = {
    "cars_and_jets": BrollPreset(
        key="cars_and_jets",
        label="Cars & Private Jets",
        prompts=(
            "exterior front view of a white private jet airplane parked on an airport tarmac or runway",
            "a sleek luxury private business jet aircraft nose wings and fuselage outside a hangar",
            "a private jet airplane taking off landing or flying in the sky",
            "the luxury leather seat cabin interior of a private jet airplane",
            "boarding or exiting a private jet aircraft on airstairs",
            "a car driving down a city street road or highway in motion",
            "a luxury sports car supercar or classic muscle car driving on the road",
            "exterior view of an expensive parked luxury car or custom muscle car in a driveway or garage",
            "an exotic Ferrari Lamborghini Rolls Royce Bentley Porsche or Dodge car",
            "a luxury black SUV or car convoy driving and pulling up",
            "the luxury interior dashboard and steering wheel of an expensive car",
        ),
    ),
    "mansions": BrollPreset(
        key="mansions",
        label="Mansions & Villas",
        prompts=(
            "a massive luxury mansion house exterior with swimming pool",
            "an opulent modern luxury living room or villa interior",
            "a luxury estate driveway and modern mansion architecture",
        ),
    ),
    "bedrooms": BrollPreset(
        key="bedrooms",
        label="Luxury Bedrooms",
        prompts=(
            "a luxury master bedroom interior with large bed and modern lighting",
            "an opulent penthouse or five star hotel suite bedroom",
        ),
    ),
    "yachts": BrollPreset(
        key="yachts",
        label="Yachts & Boats",
        prompts=(
            "a luxury superyacht sailing on the ocean",
            "the deck and lounge area of a luxury yacht on water",
        ),
    ),
    "watches": BrollPreset(
        key="watches",
        label="Watches & Jewelry",
        prompts=(
            "a close-up of a luxury diamond wristwatch like Rolex or Patek Philippe",
            "expensive gold jewelry chains and luxury watches",
        ),
    ),
    "concerts": BrollPreset(
        key="concerts",
        label="Concerts & Stage",
        prompts=(
            "a musician or rapper performing live on a concert stage with stage lights",
            "a live music concert performance holding a microphone on stage in front of a crowd",
            "a singer or artist performing at a packed music festival or arena concert",
            "a hip hop artist performing on stage with concert spotlights and smoke",
        ),
    ),
}

# Negative / distractor prompts prevent talking-head podcast shots & title cards from triggering B-roll
DISTRACTOR_PROMPTS: tuple[str, ...] = (
    "a person sitting and talking on a podcast microphone in a studio",
    "a close-up of a human face speaking in an interview",
    "two people talking in a podcast studio or living room interview",
    "a dark blank transition screen or text slide with graphics",
    "people sitting at a business conference table or office meeting",
)

# Descriptive groups used for clip-library labels. These labels run after extraction,
# so they organize footage without changing which shots pass the extractor.
CLIP_LABEL_PROMPTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "cars": ("Cars", (
        "a video frame showing a car, luxury car, sports car, SUV, or classic car",
        "a car driving on a road or parked at a home or event",
    )),
    "mansions": ("Mansions", (
        "a large luxury mansion or estate exterior, often with a pool or driveway",
        "an opulent villa or luxury home interior",
    )),
    "podcasts": ("Podcasts", (
        "a seated person speaking into a microphone in a podcast studio",
        "a podcast interview with a guest seated at a desk wearing headphones",
    )),
    "walking": ("Walking", (
        "a person walking outdoors, on a street, or through a public place",
        "a person walking through a home or toward a car",
    )),
    "bedrooms": ("Bedrooms", (
        "a bedroom interior with a bed and bedroom furniture",
        "a luxury master bedroom or hotel suite with a large bed",
    )),
    "private_jets": ("Private Jets", (
        "a private business jet airplane on a runway or outside a hangar",
        "the interior cabin of a private jet or a person boarding a private jet",
    )),
    "yachts": ("Yachts", (
        "a yacht or luxury boat sailing on the water",
        "the deck or interior lounge of a luxury yacht",
    )),
    "concerts": ("Concerts", (
        "a musician or rapper performing on a concert stage in front of a crowd",
        "a live music performance with stage lights and a microphone",
    )),
}


def topic_slug(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return slug[:32] or "topic"


# Legacy preset aliases so older configs / CLI flags keep working seamlessly
_LEGACY_PRESET_ALIASES: dict[str, str] = {
    "private_jets": "cars_and_jets",
    "cars": "cars_and_jets",
}


def build_topic_specs(
    preset_keys: list[str], custom_topics: list[str]
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Return list of (slug, display_label, prompt_tuple) for active B-roll topics."""
    specs: list[tuple[str, str, tuple[str, ...]]] = []
    seen: set[str] = set()

    for raw_key in preset_keys:
        key = _LEGACY_PRESET_ALIASES.get(raw_key, raw_key)
        if key in BROLL_PRESETS and key not in seen:
            p = BROLL_PRESETS[key]
            specs.append((p.key, p.label, p.prompts))
            seen.add(p.key)

    for raw in custom_topics:
        cleaned = raw.strip()
        if not cleaned:
            continue
        slug = topic_slug(cleaned)
        if slug in seen:
            continue
        prompts = (
            f"a clear video frame showing {cleaned}",
            f"a photo of {cleaned}",
            f"luxury {cleaned}",
        )
        specs.append((slug, cleaned.title(), prompts))
        seen.add(slug)

    return specs


def compute_frame_sharpness(frame: np.ndarray) -> float:
    """Global frame sharpness (Laplacian variance on 320px-wide grayscale) to skip blurred transitions."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    target_w = 320
    scale = target_w / max(1, w)
    target_h = max(32, int(h * scale))
    small = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


@dataclass
class BrollMatch:
    topic_key: str
    topic_label: str
    similarity: float
    distractor_similarity: float
    margin: float
    sharpness: float


class BrollEngine:
    """Zero-shot OpenCLIP scene classifier running locally on CPU."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai") -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._active_topics: list[tuple[str, str, np.ndarray]] = []  # (key, label, [P, D] normed text vecs)
        self._distractor_vecs: Optional[np.ndarray] = None  # [M, D] normed text vecs
        self._topic_signature: Optional[tuple] = None
        self._clip_label_vecs: Optional[list[tuple[str, str, np.ndarray]]] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        if self._model is not None:
            return
        import open_clip
        import torch

        # Prefer instant offline load from local cache (avoids HF Hub network checks & token warnings);
        # automatically falls back to online download only if the model isn't cached yet.
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device="cpu",
                force_quick_gelu=(self.pretrained == "openai"),
            )
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device="cpu",
                force_quick_gelu=(self.pretrained == "openai"),
            )
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

        # Pre-encode distractor prompts once
        self._distractor_vecs = self._encode_texts(list(DISTRACTOR_PROMPTS))
        _ = torch  # keep reference clear

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        tokens = self._tokenizer(texts)
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Public helper to L2-normalized CLIP text embeddings (auto-loads model if needed)."""
        if not texts:
            return np.empty((0, 512), dtype=np.float32)
        self.load_model()
        return self._encode_texts(texts)

    def configure_topics(self, preset_keys: list[str], custom_topics: list[str]) -> list[tuple[str, str]]:
        """Encode text prompts for all selected presets + custom topics."""
        self.load_model()
        sig = (tuple(preset_keys), tuple(t.strip().lower() for t in custom_topics if t.strip()))
        if sig == self._topic_signature and self._active_topics:
            return [(k, lbl) for k, lbl, _ in self._active_topics]

        specs = build_topic_specs(preset_keys, custom_topics)
        encoded: list[tuple[str, str, np.ndarray]] = []
        for key, label, prompts in specs:
            vecs = self._encode_texts(list(prompts))
            encoded.append((key, label, vecs))

        self._active_topics = encoded
        self._topic_signature = sig
        return [(k, lbl) for k, lbl, _ in encoded]

    def encode_frames(self, bgr_frames: list[np.ndarray]) -> np.ndarray:
        """Batch-encode BGR OpenCV frames into L2-normalized CLIP image embeddings.

        Pre-downscales large 1080p/4K frames to max 448px wide via fast OpenCV INTER_AREA
        before PIL/CLIP (which resizes to 224x224), giving identical embeddings at ~6x lower
        preprocessing cost.
        """
        if not bgr_frames:
            return np.empty((0, 512), dtype=np.float32)
        self.load_model()
        import torch

        tensors = []
        for frame in bgr_frames:
            h, w = frame.shape[:2]
            if w > 448:
                scale = 448.0 / float(w)
                nh = max(64, int(round(h * scale)))
                small = cv2.resize(frame, (448, nh), interpolation=cv2.INTER_AREA)
            else:
                small = frame
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensors.append(self._preprocess(pil_img))
        batch = torch.stack(tensors, dim=0)
        with torch.no_grad():
            feats = self._model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def classify_content_embeddings(
        self,
        image_embeddings: np.ndarray,
        *,
        similarity_threshold: float = 0.20,
        margin_threshold: float = 0.012,
    ) -> list[Optional[dict[str, float | str]]]:
        """Return confident semantic clip groups from already-encoded image embeddings."""
        if image_embeddings.size == 0:
            return []
        self.load_model()
        if self._clip_label_vecs is None:
            encoded: list[tuple[str, str, np.ndarray]] = []
            for key, (label, prompts) in CLIP_LABEL_PROMPTS.items():
                prompt_vecs = self._encode_texts(list(prompts))
                center = prompt_vecs.mean(axis=0)
                norm = float(np.linalg.norm(center))
                if norm > 0:
                    center = center / norm
                encoded.append((key, label, center.astype(np.float32)))
            self._clip_label_vecs = encoded

        scores = np.column_stack([
            image_embeddings @ text_vec
            for _, _, text_vec in self._clip_label_vecs
        ])
        labels: list[Optional[dict[str, float | str]]] = []
        for row in scores:
            order = np.argsort(row)
            best_idx = int(order[-1])
            best_score = float(row[best_idx])
            second_score = float(row[int(order[-2])]) if len(order) > 1 else 0.0
            margin = best_score - second_score
            if best_score < similarity_threshold or margin < margin_threshold:
                labels.append(None)
                continue
            key, label, _ = self._clip_label_vecs[best_idx]
            labels.append({"key": key, "label": label, "score": best_score, "margin": margin})
        return labels

    def quick_check_frame(
        self,
        bgr_frame: np.ndarray,
        *,
        similarity_threshold: float = 0.25,
        margin_threshold: float = 0.025,
    ) -> tuple[bool, Optional[BrollMatch]]:
        """Fast 1-frame pre-check for a window before encoding the remaining frames.

        Returns (plausible, match_if_passed). If `plausible` is False (clearly below threshold),
        the caller can safely skip encoding the rest of the window's frames.
        """
        if not self._active_topics:
            return False, None

        img_vec = self.encode_frames([bgr_frame])[0]
        dist_sim = (
            float((img_vec @ self._distractor_vecs.T).max())
            if self._distractor_vecs is not None and len(self._distractor_vecs) > 0
            else 0.0
        )

        best_key = ""
        best_label = ""
        best_sim = -1.0
        for key, label, text_vecs in self._active_topics:
            s = float((img_vec @ text_vecs.T).max())
            if s > best_sim:
                best_sim = s
                best_key = key
                best_label = label

        margin = best_sim - dist_sim
        if best_sim >= similarity_threshold and margin >= margin_threshold:
            return True, BrollMatch(
                topic_key=best_key,
                topic_label=best_label,
                similarity=best_sim,
                distractor_similarity=dist_sim,
                margin=margin,
                sharpness=compute_frame_sharpness(bgr_frame),
            )

        # Still plausible if close to threshold (so multi-frame confirmation can decide)
        plausible = (best_sim >= similarity_threshold - 0.04) and (margin >= margin_threshold - 0.03)
        return plausible, None

    def classify_frames(
        self,
        bgr_frames: list[np.ndarray],
        *,
        similarity_threshold: float = 0.25,
        margin_threshold: float = 0.025,
    ) -> list[Optional[BrollMatch]]:
        """Classify a batch of BGR frames against active B-roll topics + distractors."""
        if not bgr_frames or not self._active_topics:
            return [None for _ in bgr_frames]

        img_vecs = self.encode_frames(bgr_frames)
        distractor_scores = (
            (img_vecs @ self._distractor_vecs.T).max(axis=1)
            if self._distractor_vecs is not None and len(self._distractor_vecs) > 0
            else np.zeros(len(bgr_frames), dtype=np.float32)
        )

        # Score every topic against every frame (max similarity across topic's prompt bank)
        topic_scores: list[tuple[str, str, np.ndarray]] = []
        for key, label, text_vecs in self._active_topics:
            sims = (img_vecs @ text_vecs.T).max(axis=1)
            topic_scores.append((key, label, sims))

        results: list[Optional[BrollMatch]] = []
        for idx, frame in enumerate(bgr_frames):
            best_key = ""
            best_label = ""
            best_sim = -1.0
            for key, label, sims in topic_scores:
                s = float(sims[idx])
                if s > best_sim:
                    best_sim = s
                    best_key = key
                    best_label = label

            dist_sim = float(distractor_scores[idx])
            margin = best_sim - dist_sim
            if best_sim >= similarity_threshold and margin >= margin_threshold:
                results.append(
                    BrollMatch(
                        topic_key=best_key,
                        topic_label=best_label,
                        similarity=best_sim,
                        distractor_similarity=dist_sim,
                        margin=margin,
                        sharpness=compute_frame_sharpness(frame),
                    )
                )
            else:
                results.append(None)
        return results
