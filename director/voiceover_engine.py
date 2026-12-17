"""Voiceover alignment & reading-momentum beat splitter for Director Editor.

Supports:
- Reading scripts from pasted text, .txt, or Word (.docx) files.
- Local CPU word-level speech alignment using faster-whisper (int8).
- Aligning real script punctuation (., !, ?, ,, ;, paragraph breaks) onto spoken audio timestamps.
- Splitting narration into editorial beats strictly on full stops, commas, or natural breath pauses
  (splitting long sentences cleanly near ~4.2s — never mid-phrase).
"""

from __future__ import annotations

import difflib
import io
import json
import os
import re
import subprocess
import threading
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .video_utils import get_ffprobe_path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

_whisper_lock = threading.Lock()
_whisper_models: dict[str, object] = {}

_NORM_RE = re.compile(r"[^a-z0-9']+")
_SENTENCE_END_CHARS = (".", "!", "?")
_CLAUSE_BREAK_CHARS = (",", ";", ":", "—", "–")


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float = 1.0

    @property
    def norm(self) -> str:
        return normalize_word(self.word)


@dataclass
class AlignedToken:
    text: str
    norm: str
    start: float
    end: float
    ends_sentence: bool = False
    ends_clause: bool = False
    ends_paragraph: bool = False
    pause_after: float = 0.0


@dataclass
class NarrationBeat:
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    cut_boundary: str  # "period" | "comma" | "pause" | "paragraph" | "end"

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_word(word: str) -> str:
    return _NORM_RE.sub("", word.lower().strip()).strip("'")


def extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract clean paragraph-preserved plain text from a Microsoft Word (.docx) file."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid .docx file: missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts: list[str] = []
            for child in elem.iter():
                ctag = child.tag.rsplit("}", 1)[-1]
                if ctag == "t" and child.text:
                    parts.append(child.text)
                elif ctag == "tab":
                    parts.append(" ")
                elif ctag == "br":
                    parts.append("\n")
            line = "".join(parts).strip()
            if line:
                paragraphs.append(line)

    return "\n\n".join(paragraphs)


def extract_script_text(data: bytes, filename: str) -> str:
    """Extract script text from .docx, .txt, or .md bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".docx":
        return extract_text_from_docx_bytes(data)
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc).strip()
        except Exception:
            continue
    return data.decode("utf-8", errors="replace").strip()


def probe_audio_duration(audio_path: Path) -> float:
    """Return audio duration in seconds via ffprobe."""
    ffprobe = get_ffprobe_path()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    fmt_dur = float(data.get("format", {}).get("duration") or 0.0)
    if fmt_dur > 0:
        return fmt_dur
    for s in data.get("streams", []):
        d = float(s.get("duration") or 0.0)
        if d > 0:
            return d
    return 0.0


def _get_whisper_model(model_size: str = "base"):
    with _whisper_lock:
        if model_size not in _whisper_models:
            from faster_whisper import WhisperModel

            _whisper_models[model_size] = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
            )
        return _whisper_models[model_size]


def transcribe_voiceover_words(
    audio_path: Path,
    *,
    model_size: str = "base",
) -> tuple[list[WordTimestamp], str, float]:
    """Transcribe voiceover audio locally on CPU with exact word-level timestamps."""
    total_dur = probe_audio_duration(audio_path)
    model = _get_whisper_model(model_size)
    segments, info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 220},
    )

    words: list[WordTimestamp] = []
    full_parts: list[str] = []
    for seg in segments:
        if seg.text:
            full_parts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                words.append(
                    WordTimestamp(
                        word=txt,
                        start=max(0.0, float(w.start)),
                        end=max(float(w.start) + 0.02, float(w.end)),
                        probability=float(getattr(w, "probability", 1.0) or 1.0),
                    )
                )

    if total_dur <= 0.0:
        total_dur = float(getattr(info, "duration", 0.0) or 0.0)
    if total_dur <= 0.0 and words:
        total_dur = words[-1].end

    transcript_text = " ".join(full_parts).strip()
    return words, transcript_text, total_dur


def _tokenize_script(script_text: str) -> list[tuple[str, str, bool, bool, bool]]:
    """Split script into (raw_token, norm, ends_sentence, ends_clause, ends_paragraph)."""
    cleaned = script_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    out: list[tuple[str, str, bool, bool, bool]] = []

    for p_idx, para in enumerate(paragraphs):
        raw_tokens = para.split()
        for t_idx, raw in enumerate(raw_tokens):
            stripped_quotes = raw.rstrip("\"'”’)]}")
            ends_sent = stripped_quotes.endswith(_SENTENCE_END_CHARS) or stripped_quotes.endswith("...")
            # Avoid splitting on common abbreviations like Mr., Dr., St., vs.
            lower_base = stripped_quotes.lower()
            if lower_base in {"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "etc."}:
                ends_sent = False
            ends_clause = (not ends_sent) and stripped_quotes.endswith(_CLAUSE_BREAK_CHARS)
            ends_para = (t_idx == len(raw_tokens) - 1) and (p_idx < len(paragraphs) - 1)
            if ends_para:
                ends_sent = True
            norm = normalize_word(raw)
            if not norm and out:
                # Attach standalone punctuation (e.g. "—") onto previous token
                prev_raw, prev_norm, prev_s, prev_c, prev_p = out[-1]
                out[-1] = (
                    f"{prev_raw} {raw}",
                    prev_norm,
                    prev_s or ends_sent,
                    prev_c or ends_clause or (raw in _CLAUSE_BREAK_CHARS),
                    prev_p or ends_para,
                )
                continue
            out.append((raw, norm, ends_sent, ends_clause, ends_para))

    return out


def align_script_to_words(
    script_text: str,
    words: list[WordTimestamp],
    total_duration: float,
) -> list[AlignedToken]:
    """Align user's punctuated script text to Whisper word-level audio timestamps."""
    script_tokens = _tokenize_script(script_text)

    # If user didn't paste a script, build tokens directly from Whisper's punctuated words
    if not script_tokens:
        if not words:
            return []
        fallback_text = " ".join(w.word for w in words)
        script_tokens = _tokenize_script(fallback_text)

    if not script_tokens:
        return []

    n_script = len(script_tokens)
    if not words:
        # Proportional duration estimate when no word timestamps are available
        dur = max(1.0, total_duration)
        step = dur / n_script
        return [
            AlignedToken(
                text=raw,
                norm=norm,
                start=round(i * step, 3),
                end=round((i + 1) * step, 3),
                ends_sentence=es,
                ends_clause=ec,
                ends_paragraph=ep,
                pause_after=0.0,
            )
            for i, (raw, norm, es, ec, ep) in enumerate(script_tokens)
        ]

    script_norms = [t[1] for t in script_tokens]
    whisper_norms = [w.norm for w in words]

    matcher = difflib.SequenceMatcher(None, script_norms, whisper_norms, autojunk=False)
    anchors: dict[int, tuple[float, float]] = {}

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                w = words[j1 + offset]
                anchors[i1 + offset] = (w.start, w.end)
        elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            # Spread the matched audio span evenly across the replaced phrase (e.g. brand names / numbers)
            span_start = words[j1].start
            span_end = words[j2 - 1].end
            count = i2 - i1
            step = max(0.02, (span_end - span_start) / count)
            for offset in range(count):
                s = span_start + offset * step
                e = min(span_end, s + step) if offset < count - 1 else span_end
                anchors[i1 + offset] = (s, max(s + 0.02, e))

    # Fill any remaining unanchored script words by interpolating between surrounding anchors
    aligned_times: list[tuple[float, float]] = [(0.0, 0.0)] * n_script
    sorted_anchor_idxs = sorted(anchors.keys())

    if not sorted_anchor_idxs:
        audio_start = words[0].start
        audio_end = max(words[-1].end, total_duration)
        step = max(0.02, (audio_end - audio_start) / n_script)
        for i in range(n_script):
            aligned_times[i] = (audio_start + i * step, audio_start + (i + 1) * step)
    else:
        for i, span in anchors.items():
            aligned_times[i] = span

        # Leading unanchored tokens before first anchor
        first_a = sorted_anchor_idxs[0]
        if first_a > 0:
            lead_end = anchors[first_a][0]
            lead_start = min(words[0].start, max(0.0, lead_end - first_a * 0.25))
            step = max(0.02, (lead_end - lead_start) / first_a)
            for k in range(first_a):
                aligned_times[k] = (lead_start + k * step, lead_start + (k + 1) * step)

        # Interior gaps between consecutive anchors
        for a_pos in range(len(sorted_anchor_idxs) - 1):
            left_i = sorted_anchor_idxs[a_pos]
            right_i = sorted_anchor_idxs[a_pos + 1]
            gap_n = right_i - left_i - 1
            if gap_n <= 0:
                continue
            g_start = anchors[left_i][1]
            g_end = max(g_start + 0.02 * gap_n, anchors[right_i][0])
            step = (g_end - g_start) / gap_n
            for k in range(gap_n):
                idx = left_i + 1 + k
                aligned_times[idx] = (g_start + k * step, g_start + (k + 1) * step)

        # Trailing unanchored tokens after last anchor
        last_a = sorted_anchor_idxs[-1]
        tail_n = n_script - 1 - last_a
        if tail_n > 0:
            t_start = anchors[last_a][1]
            t_end = max(total_duration, words[-1].end, t_start + tail_n * 0.25)
            step = (t_end - t_start) / tail_n
            for k in range(tail_n):
                idx = last_a + 1 + k
                aligned_times[idx] = (t_start + k * step, t_start + (k + 1) * step)

    tokens: list[AlignedToken] = []
    for i, (raw, norm, es, ec, ep) in enumerate(script_tokens):
        s, e = aligned_times[i]
        pause = 0.0
        if i + 1 < n_script:
            pause = max(0.0, aligned_times[i + 1][0] - e)
        tokens.append(
            AlignedToken(
                text=raw,
                norm=norm,
                start=s,
                end=e,
                ends_sentence=es,
                ends_clause=ec,
                ends_paragraph=ep,
                pause_after=pause,
            )
        )
    return tokens


def _split_long_token_span(
    span: list[AlignedToken],
    *,
    target_sec: float = 4.2,
    min_sec: float = 2.0,
    max_sec: float = 5.2,
) -> list[tuple[list[AlignedToken], str]]:
    """Split a long sentence cleanly at commas or natural spoken breath pauses near ~4.2s."""
    if not span:
        return []
    span_dur = max(0.0, span[-1].end - span[0].start)
    end_reason = (
        "paragraph"
        if span[-1].ends_paragraph
        else ("period" if span[-1].ends_sentence else ("comma" if span[-1].ends_clause else "end"))
    )
    if span_dur <= max_sec or len(span) <= 3:
        return [(span, end_reason)]

    # Candidate interior split indices (prefer commas/clauses first, then natural breath pauses >= 0.18s)
    start_t = span[0].start
    end_t = span[-1].end

    best_idx = -1
    best_score = float("inf")
    best_reason = "comma"

    for i in range(1, len(span) - 1):
        left_dur = span[i].end - start_t
        right_dur = end_t - span[i + 1].start
        if left_dur < min_sec or right_dur < max(1.4, min_sec * 0.75):
            continue

        tok = span[i]
        is_comma = tok.ends_clause
        is_pause = tok.pause_after >= 0.18

        if is_comma:
            # Strong preference for real comma/clause punctuation close to target_sec (~4.2s)
            score = abs(left_dur - target_sec)
            reason = "comma"
        elif is_pause:
            # Secondary preference for natural vocal breath pause
            score = abs(left_dur - target_sec) + 0.55 - min(0.45, tok.pause_after)
            reason = "pause"
        else:
            continue

        if score < best_score:
            best_score = score
            best_idx = i
            best_reason = reason

    # Fallback ONLY if an unbroken 8s+ run-on sentence has zero commas AND zero pauses:
    # pick the largest micro-gap nearest target_sec (~4.2s)
    if best_idx < 0 and span_dur > max_sec + 1.2:
        for i in range(1, len(span) - 1):
            left_dur = span[i].end - start_t
            right_dur = end_t - span[i + 1].start
            if left_dur < min_sec or right_dur < 1.5:
                continue
            score = abs(left_dur - target_sec) - min(0.3, span[i].pause_after * 2.0)
            if score < best_score:
                best_score = score
                best_idx = i
                best_reason = "pause"

    if best_idx < 0:
        return [(span, end_reason)]

    left_part = span[: best_idx + 1]
    right_part = span[best_idx + 1 :]
    return [(left_part, best_reason)] + _split_long_token_span(
        right_part,
        target_sec=target_sec,
        min_sec=min_sec,
        max_sec=max_sec,
    )


def build_reading_momentum_beats(
    tokens: list[AlignedToken],
    total_duration: float,
    *,
    target_long_split_sec: float = 4.2,
    min_beat_sec: float = 2.0,
    max_beat_sec: Optional[float] = None,
) -> list[NarrationBeat]:
    """Group aligned script tokens into gapless editorial beats following sentence/comma reading momentum."""
    if not tokens:
        return []

    eff_max = max_beat_sec if max_beat_sec is not None else max(target_long_split_sec + 1.0, 5.0)
    eff_dur = max(total_duration, tokens[-1].end)

    # 1. Group strictly into natural sentences at full stops & paragraph breaks
    sentences: list[list[AlignedToken]] = []
    cur: list[AlignedToken] = []
    for tok in tokens:
        cur.append(tok)
        if tok.ends_sentence or tok.ends_paragraph:
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)

    # 2. Split long sentences (> eff_max) cleanly on commas / breath pauses around ~target_long_split_sec
    raw_beats: list[tuple[list[AlignedToken], str]] = []
    for sent in sentences:
        raw_beats.extend(
            _split_long_token_span(
                sent,
                target_sec=target_long_split_sec,
                min_sec=min_beat_sec,
                max_sec=eff_max,
            )
        )

    # 3. Merge tiny consecutive beats (< min_beat_sec) across full stops so cuts never feel choppy
    merged: list[tuple[list[AlignedToken], str]] = []
    for span, reason in raw_beats:
        if not merged:
            merged.append((span, reason))
            continue
        prev_span, prev_reason = merged[-1]
        prev_dur = prev_span[-1].end - prev_span[0].start
        cur_dur = span[-1].end - span[0].start
        combined_dur = span[-1].end - prev_span[0].start

        # Do NOT merge across paragraph breaks (major topic change!)
        if prev_reason != "paragraph" and (prev_dur < min_beat_sec or cur_dur < min_beat_sec * 0.8) and combined_dur <= eff_max + 0.6:
            merged[-1] = (prev_span + span, reason)
        else:
            merged.append((span, reason))

    # 4. Snap boundaries seamlessly into a gapless timeline [0.0 .. eff_dur]
    #    Each cut sits cleanly at the silence midpoint after the sentence/comma!
    beats: list[NarrationBeat] = []
    n_beats = len(merged)
    for idx, (span, reason) in enumerate(merged):
        if idx == 0:
            b_start = 0.0
        else:
            b_start = beats[-1].end_sec

        if idx == n_beats - 1:
            b_end = eff_dur
            final_reason = "end"
        else:
            next_span = merged[idx + 1][0]
            gap_mid = (span[-1].end + next_span[0].start) * 0.5
            # Keep boundary strictly after current word end & before next word start
            b_end = max(b_start + 0.3, min(eff_dur, gap_mid))
            final_reason = reason

        text = " ".join(t.text for t in span).strip()
        beats.append(
            NarrationBeat(
                index=idx + 1,
                start_sec=round(b_start, 3),
                end_sec=round(b_end, 3),
                duration_sec=round(max(0.1, b_end - b_start), 3),
                text=text,
                cut_boundary=final_reason,
            )
        )

    return beats
