"""Small local CTA sound effects and voiceover phrase matching."""

from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path
from typing import Iterable

from .voiceover_engine import WordTimestamp


CTA_EFFECTS = {
    "like": ("director_sfx_like_click.wav", "Like Button Click", 0.12),
    "subscribe": ("director_sfx_subscribe_pop.wav", "Subscribe Pop", 0.22),
    "bell": ("director_sfx_notification_bell.wav", "Notification Bell", 0.75),
}


def ensure_cta_effects(assets_dir: Path) -> dict[str, tuple[str, str, float]]:
    """Create replaceable default WAVs if the project has no matching assets yet."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    for kind, (filename, _label, duration) in CTA_EFFECTS.items():
        path = assets_dir / filename
        if not path.is_file():
            _write_effect(path, kind, duration)
    return CTA_EFFECTS


def _write_effect(path: Path, kind: str, duration: float) -> None:
    rate = 44_100
    count = int(rate * duration)
    rng = random.Random(kind)
    frames = bytearray()
    for index in range(count):
        t = index / rate
        if kind == "like":
            env = math.exp(-t * 105.0)
            value = 0.32 * (rng.random() * 2.0 - 1.0) * env
            value += 0.48 * math.sin(2 * math.pi * (1450 - 4200 * t) * t) * math.exp(-t * 75.0)
        elif kind == "subscribe":
            env = math.exp(-t * 23.0)
            value = 0.44 * math.sin(2 * math.pi * (620 - 900 * t) * t) * env
            value += 0.24 * math.sin(2 * math.pi * 1050 * t) * math.exp(-t * 38.0)
            value += 0.12 * (rng.random() * 2.0 - 1.0) * math.exp(-t * 90.0)
        else:
            env = math.exp(-t * 5.2)
            value = 0.48 * math.sin(2 * math.pi * 880 * t) * env
            value += 0.22 * math.sin(2 * math.pi * 1760 * t) * math.exp(-t * 6.5)
            value += 0.10 * math.sin(2 * math.pi * 2640 * t) * math.exp(-t * 8.0)
        sample = max(-0.92, min(0.92, value))
        frames.extend(struct.pack("<h", int(sample * 32767)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)


def find_cta_effect_events(words: Iterable[WordTimestamp]) -> list[dict[str, float | str]]:
    """Find clear spoken like/subscribe/bell calls and return their word onset times."""
    items = list(words)
    norms = [w.norm for w in items]
    events: list[dict[str, float | str]] = []

    def add(kind: str, index: int) -> None:
        word = items[index]
        if word.probability < 0.25:
            return
        # Avoid stacking the same effect on repeated or adjacent matches.
        if any(e["kind"] == kind and abs(float(e["start_sec"]) - word.start) < 1.0 for e in events):
            return
        events.append({"kind": kind, "start_sec": max(0.0, word.start)})

    for i, token in enumerate(norms):
        before = norms[max(0, i - 4):i]
        after = norms[i + 1:i + 3]

        if token == "like" and (
            (after and after[0] == "button")
            or any(word in before for word in {"click", "tap", "hit", "smash"})
            or (before and before[-1] in {"a", "the"} and any(w in before for w in {"leave", "drop"}))
        ):
            add("like", i)

        if token in {"subscribe", "subscribed"}:
            add("subscribe", i)

        if token in {"bell", "bells"} and any(
            word in before for word in {"ring", "click", "tap", "hit", "notification", "notifications"}
        ):
            add("bell", i)
        elif token in {"notification", "notifications"} and any(
            word in before for word in {"turn", "enable", "click", "tap", "hit"}
        ):
            add("bell", i)

    return sorted(events, key=lambda event: float(event["start_sec"]))
