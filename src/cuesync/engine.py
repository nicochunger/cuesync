#!/usr/bin/env python3
"""CueSync: adaptive subtitle synchronization using sampled Whisper anchors.

The tool transcribes a handful of short audio windows with word timestamps,
locally aligns the recognized words against the complete subtitle word stream,
and estimates subtitle-to-audio timing anchors.  It deliberately refuses to
write a candidate when the anchors imply unresolved edit discontinuities.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from .models import (
    AudioStream,
    Anchor,
    Cue,
    CueObservation,
    Discontinuity,
    LocalMatch,
    PiecewiseModel,
    PiecewiseSegment,
    SpeechInterval,
    SubtitleWord,
    SubtitleDocument,
    TimingModel,
    TranscriptWord,
)
from .subtitles import parse_subtitle, render_subtitle
from .transcription import load_transcriber


TIMING_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s+-->\s+"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})(.*)$"
)
WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
SOUND_PAREN_RE = re.compile(
    r"\([^)]*(?:laugh|music|sigh|grunt|gasp|scream|bark|applause|"
    r"door|phone|ring|groan|sniff|cry|clears? throat)[^)]*\)",
    re.IGNORECASE,
)
NON_DIALOGUE_LABEL_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:signs?|songs?|lyrics?|karaoke|typeset(?:ting)?|"
    r"on.?screen|titles?|credits?|opening|ending|op|ed)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
LANGUAGE_ALIASES = {
    "eng": "en", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr",
    "spa": "es", "ita": "it", "por": "pt", "nld": "nl", "dut": "nl",
    "rus": "ru", "jpn": "ja", "kor": "ko", "zho": "zh", "chi": "zh",
    "ara": "ar", "hin": "hi", "pol": "pl", "tur": "tr", "swe": "sv",
    "nor": "no", "dan": "da", "fin": "fi", "ces": "cs", "cze": "cs",
    "hun": "hu", "ron": "ro", "rum": "ro", "ukr": "uk", "heb": "he",
}
REPORT_SCHEMA_VERSION = 2


def parse_time(parts: Sequence[str]) -> float:
    hours, minutes, seconds, millis = map(int, parts)
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def format_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt(path: Path) -> list[Cue]:
    document = parse_subtitle(path)
    if document.format != "srt":
        raise ValueError("Expected an SRT subtitle")
    return document.cues


def clean_caption_text(lines: Sequence[str]) -> str:
    text = " ".join(lines)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*]", " ", text)
    text = SOUND_PAREN_RE.sub(" ", text)
    return text.replace("\\N", " ").replace("\\n", " ").replace("*", " ")


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = text.replace("’", "'").replace("‘", "'")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return WORD_RE.findall(text)


def cue_alignment_exclusion_reason(cue: Cue) -> str | None:
    """Conservatively identify cues that are unlikely to represent speech."""
    style = cue.metadata.get("style", "")
    effect = cue.metadata.get("effect", "")
    settings = cue.metadata.get("settings", "")
    if NON_DIALOGUE_LABEL_RE.search(style):
        return f"non-dialogue style: {style}"
    if NON_DIALOGUE_LABEL_RE.search(effect):
        return f"non-dialogue effect: {effect}"
    if NON_DIALOGUE_LABEL_RE.search(settings):
        return f"non-dialogue WebVTT setting: {settings}"
    raw_text = " ".join(cue.lines).strip()
    class_labels = " ".join(re.findall(r"<c\.([^>]+)>", raw_text, re.IGNORECASE))
    if NON_DIALOGUE_LABEL_RE.search(class_labels):
        return f"non-dialogue WebVTT class: {class_labels}"
    if any(symbol in raw_text for symbol in ("♪", "♫", "♬", "♩")):
        return "music-note lyric cue"
    if (
        len(raw_text) >= 2
        and raw_text[0] in "(["
        and raw_text[-1] in ")]"
        and not normalize_tokens(clean_caption_text(cue.lines))
    ):
        return "sound-description-only cue"
    if not normalize_tokens(clean_caption_text(cue.lines)):
        return "no alignable spoken words"
    return None


def dialogue_cue_indices(cues: Sequence[Cue]) -> list[int]:
    return [
        index
        for index, cue in enumerate(cues)
        if cue_alignment_exclusion_reason(cue) is None
    ]


def subtitle_word_stream(cues: Sequence[Cue]) -> list[SubtitleWord]:
    words: list[SubtitleWord] = []
    for cue_index, cue in enumerate(cues):
        if cue_alignment_exclusion_reason(cue) is not None:
            continue
        tokens = normalize_tokens(clean_caption_text(cue.lines))
        count = len(tokens)
        for position, token in enumerate(tokens):
            fraction = position / max(1, count)
            words.append(
                SubtitleWord(
                    token=token,
                    cue_index=cue_index,
                    position=position,
                    cue_word_count=count,
                    nominal_time=cue.start + fraction * (cue.end - cue.start),
                )
            )
    if not words:
        raise ValueError("Subtitle contains no alignable words")
    return words


@lru_cache(maxsize=32_768)
def edit_distance_at_most_one(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 5 or abs(len(left) - len(right)) > 1:
        return False
    if left[0] != right[0]:
        return False
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        row_min = i
        for j, char_right in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_left != char_right),
                )
            )
            row_min = min(row_min, current[-1])
        if row_min > 1:
            return False
        previous = current
    return previous[-1] <= 1


def token_score(query: str, reference: str) -> float:
    if query == reference:
        return 3.0
    if edit_distance_at_most_one(query, reference):
        return 1.25
    return -2.5


def _local_align_once(
    query: Sequence[str], reference: Sequence[str], reference_offset: int = 0
) -> LocalMatch:
    if not query or not reference:
        return LocalMatch(0, 0, [], 0, 0, 0, 0, 0, 0)

    rows = len(query)
    columns = len(reference)
    directions = [bytearray(columns + 1) for _ in range(rows + 1)]
    previous = [0.0] * (columns + 1)
    best_score = 0.0
    best_i = best_j = 0
    gap_penalty = 1.5

    for i, query_word in enumerate(query, 1):
        current = [0.0] * (columns + 1)
        direction_row = directions[i]
        for j, reference_word in enumerate(reference, 1):
            diagonal = previous[j - 1] + token_score(query_word, reference_word)
            up = previous[j] - gap_penalty
            left = current[j - 1] - gap_penalty
            score = max(0.0, diagonal, up, left)
            current[j] = score
            if score == 0.0:
                direction_row[j] = 0
            elif score == diagonal:
                direction_row[j] = 1
            elif score == up:
                direction_row[j] = 2
            else:
                direction_row[j] = 3
            if score > best_score:
                best_score = score
                best_i, best_j = i, j
        previous = current

    pairs: list[tuple[int, int]] = []
    exact = fuzzy = 0
    i, j = best_i, best_j
    while i > 0 and j > 0:
        direction = directions[i][j]
        if direction == 0:
            break
        if direction == 1:
            score = token_score(query[i - 1], reference[j - 1])
            if score > 0:
                pairs.append((i - 1, reference_offset + j - 1))
                if query[i - 1] == reference[j - 1]:
                    exact += 1
                else:
                    fuzzy += 1
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    longest_run = current_run = 0
    previous_pair: tuple[int, int] | None = None
    for query_index, reference_index in pairs:
        is_exact = query[query_index] == reference[reference_index - reference_offset]
        consecutive = (
            previous_pair is not None
            and query_index == previous_pair[0] + 1
            and reference_index == previous_pair[1] + 1
        )
        current_run = current_run + 1 if is_exact and consecutive else int(is_exact)
        longest_run = max(longest_run, current_run)
        previous_pair = (query_index, reference_index)

    return LocalMatch(
        score=best_score,
        second_score=0.0,
        pairs=pairs,
        exact_matches=exact,
        fuzzy_matches=fuzzy,
        longest_exact_run=longest_run,
        query_coverage=(exact + fuzzy) / len(query),
        reference_start=pairs[0][1] if pairs else 0,
        reference_end=pairs[-1][1] if pairs else 0,
    )


def local_align(query: Sequence[str], reference: Sequence[str]) -> LocalMatch:
    best = _local_align_once(query, reference)
    if not best.pairs:
        return best
    exclusion = max(30, len(query))
    left_end = max(0, best.reference_start - exclusion)
    right_start = min(len(reference), best.reference_end + exclusion + 1)
    alternative_scores = [0.0]
    if left_end:
        alternative_scores.append(_local_align_once(query, reference[:left_end]).score)
    if right_start < len(reference):
        alternative_scores.append(
            _local_align_once(query, reference[right_start:], right_start).score
        )
    best.second_score = max(alternative_scores)
    return best


def median_absolute_deviation(values: Sequence[float]) -> float:
    if not values:
        return math.inf
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def make_anchor(
    sample_start: float,
    sample_end: float,
    transcript_words: Sequence[TranscriptWord],
    subtitle_words: Sequence[SubtitleWord],
    cues: Sequence[Cue],
    match: LocalMatch,
    transcript_text: str,
    lead_seconds: float,
    min_exact_matches: int,
    min_coverage: float,
    max_offset_mad: float,
) -> Anchor:
    reason: str | None = None
    if match.exact_matches < min_exact_matches:
        reason = f"only {match.exact_matches} exact word matches"
    elif match.query_coverage < min_coverage:
        reason = f"word coverage {match.query_coverage:.1%} below {min_coverage:.1%}"
    elif match.longest_exact_run < 3:
        reason = "no exact run of at least 3 consecutive words"
    elif match.uniqueness < 1.05:
        reason = f"ambiguous text location (uniqueness {match.uniqueness:.2f})"

    cue_first_word_times: dict[int, float] = {}
    matched_cue_indices: set[int] = set()
    for query_index, reference_index in match.pairs:
        subtitle_word = subtitle_words[reference_index]
        matched_cue_indices.add(subtitle_word.cue_index)
        if subtitle_word.position == 0:
            audio_time = transcript_words[query_index].start
            if sample_start + 1.0 <= audio_time <= sample_end - 1.0:
                cue_first_word_times[subtitle_word.cue_index] = audio_time

    cue_offsets = [
        audio_time - lead_seconds - cues[cue_index].start
        for cue_index, audio_time in cue_first_word_times.items()
    ]
    cue_observations = [
        CueObservation(
            cue_index=cue_index,
            cue_number=cues[cue_index].number,
            subtitle_start=cues[cue_index].start,
            audio_start=audio_time,
            offset=audio_time - lead_seconds - cues[cue_index].start,
        )
        for cue_index, audio_time in sorted(cue_first_word_times.items())
    ]
    if len(cue_offsets) < 4 and reason is None:
        reason = f"only {len(cue_offsets)} matched cue starts"

    offset = statistics.median(cue_offsets) if cue_offsets else math.nan
    offset_mad = median_absolute_deviation(cue_offsets)
    if offset_mad > max_offset_mad and reason is None:
        reason = f"cue offsets disagree (MAD {offset_mad:.3f}s)"

    ordered_cues = sorted(matched_cue_indices)
    subtitle_time = (
        statistics.median(cues[index].start for index in cue_first_word_times)
        if cue_first_word_times
        else math.nan
    )
    return Anchor(
        sample_start=sample_start,
        sample_end=sample_end,
        subtitle_time=subtitle_time,
        offset=offset,
        offset_mad=offset_mad,
        matched_cues=len(cue_first_word_times),
        exact_matches=match.exact_matches,
        fuzzy_matches=match.fuzzy_matches,
        query_coverage=match.query_coverage,
        longest_exact_run=match.longest_exact_run,
        uniqueness=match.uniqueness,
        first_cue=cues[ordered_cues[0]].number if ordered_cues else "?",
        last_cue=cues[ordered_cues[-1]].number if ordered_cues else "?",
        transcript=transcript_text.strip(),
        accepted=reason is None,
        rejection_reason=reason,
        cue_observations=cue_observations,
    )


def fit_timing_model(
    anchors: Sequence[Anchor],
    residual_limit: float = 0.45,
    max_scale_deviation: float = 0.05,
) -> TimingModel:
    accepted = sorted((anchor for anchor in anchors if anchor.accepted), key=lambda a: a.sample_start)
    if len(accepted) < 3:
        return TimingModel("insufficient", False, 0, 0, 1, math.inf, math.inf, "fewer than 3 trustworthy anchors")

    subtitle_positions = [anchor.subtitle_time for anchor in accepted]
    if any(
        subtitle_positions[index] <= subtitle_positions[index - 1]
        for index in range(1, len(subtitle_positions))
    ):
        return TimingModel(
            "ambiguous",
            False,
            0,
            0,
            1,
            math.inf,
            math.inf,
            "sample matches are not monotonic in subtitle order",
        )

    offsets = [anchor.offset for anchor in accepted]
    constant = statistics.median(offsets)
    constant_residuals = [abs(offset - constant) for offset in offsets]
    if max(constant_residuals) <= residual_limit:
        return TimingModel(
            "constant",
            True,
            constant,
            0.0,
            1.0,
            max(constant_residuals),
            statistics.median(constant_residuals),
            "all sampled offsets agree",
        )

    x_mean = statistics.fmean(subtitle_positions)
    y_mean = statistics.fmean(offsets)
    denominator = sum((x - x_mean) ** 2 for x in subtitle_positions)
    slope = (
        sum((x - x_mean) * (y - y_mean) for x, y in zip(subtitle_positions, offsets))
        / denominator
        if denominator
        else 0.0
    )
    intercept = y_mean - slope * x_mean
    affine_residuals = [
        abs(offset - (intercept + slope * position))
        for position, offset in zip(subtitle_positions, offsets)
    ]
    scale = 1.0 + slope
    if max(affine_residuals) <= residual_limit and abs(slope) <= max_scale_deviation:
        return TimingModel(
            "affine",
            True,
            intercept,
            slope,
            scale,
            max(affine_residuals),
            statistics.median(affine_residuals),
            "sampled offsets follow a smooth frame-rate drift",
        )

    return TimingModel(
        "discontinuous",
        False,
        intercept,
        slope,
        scale,
        max(affine_residuals),
        statistics.median(affine_residuals),
        "offsets imply one or more edit boundaries; refusing to guess their locations",
    )


def find_discontinuities(
    anchors: Sequence[Anchor],
    window: float,
    duration: float,
    threshold: float = 1.0,
) -> list[Discontinuity]:
    """Locate adjacent trustworthy anchors whose offsets cannot share a model.

    The recommended probe bisects the audio interval. Repeating this after adding
    the probe brackets an edit boundary without transcribing the intervening audio.
    """
    accepted = sorted(
        (anchor for anchor in anchors if anchor.accepted), key=lambda anchor: anchor.sample_start
    )
    discontinuities: list[Discontinuity] = []
    for left, right in zip(accepted, accepted[1:]):
        jump = right.offset - left.offset
        if abs(jump) < threshold:
            continue
        left_center = (left.sample_start + left.sample_end) / 2
        right_center = (right.sample_start + right.sample_end) / 2
        recommended_start = (left_center + right_center) / 2 - window / 2
        recommended_start = max(0.0, min(recommended_start, duration - window))
        discontinuities.append(
            Discontinuity(
                left_sample_center=left_center,
                right_sample_center=right_center,
                left_offset=left.offset,
                right_offset=right.offset,
                offset_jump=jump,
                left_last_cue=left.last_cue,
                right_first_cue=right.first_cue,
                recommended_sample_start=recommended_start,
            )
        )
    return discontinuities


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return math.inf
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def aggregate_cue_offsets(anchors: Sequence[Anchor]) -> list[tuple[int, float]]:
    """Combine duplicate cue observations while excluding weak text matches."""
    by_cue: dict[int, list[float]] = {}
    for anchor in anchors:
        if not anchor_text_match_is_usable(anchor):
            continue
        for observation in anchor.cue_observations:
            by_cue.setdefault(observation.cue_index, []).append(observation.offset)
    return sorted(
        (cue_index, statistics.median(offsets))
        for cue_index, offsets in by_cue.items()
    )


def aggregate_cue_observations(
    anchors: Sequence[Anchor],
) -> list[tuple[int, float, float]]:
    """Return cue index, subtitle time, and robust offset for usable matches."""
    by_cue: dict[int, list[CueObservation]] = {}
    for anchor in anchors:
        if not anchor_text_match_is_usable(anchor):
            continue
        for observation in anchor.cue_observations:
            by_cue.setdefault(observation.cue_index, []).append(observation)
    return sorted(
        (
            cue_index,
            statistics.median(item.subtitle_start for item in observations),
            statistics.median(item.offset for item in observations),
        )
        for cue_index, observations in by_cue.items()
    )


def anchor_text_match_is_usable(anchor: Anchor) -> bool:
    """Whether an anchor contains enough unambiguous text/cue evidence."""
    return (
        anchor.exact_matches >= 10
        and anchor.longest_exact_run >= 3
        and anchor.uniqueness >= 1.05
        and anchor.query_coverage >= 0.30
        and len(anchor.cue_observations) >= 4
    )


def _robust_affine_fit(
    points: Sequence[tuple[float, float]], max_abs_slope: float = 0.05
) -> tuple[float, float, list[float], float]:
    """Theil-Sen-like robust line fit: offset = intercept + slope * time."""
    if not points:
        return 0.0, 0.0, [], math.inf
    slopes = [
        (right_offset - left_offset) / (right_time - left_time)
        for left_index, (left_time, left_offset) in enumerate(points)
        for right_time, right_offset in points[left_index + 1 :]
        if right_time - left_time >= 10.0
    ]
    slope = statistics.median(slopes) if slopes else 0.0
    if abs(slope) > max_abs_slope:
        slope = 0.0
    intercept = statistics.median(
        offset - slope * time for time, offset in points
    )
    residuals = [
        abs(offset - (intercept + slope * time)) for time, offset in points
    ]
    # Capping prevents one bad Whisper timestamp from manufacturing a change point.
    cost = sum(min(residual, 1.5) for residual in residuals)
    return intercept, slope, residuals, cost


def _segment_fit(
    points: Sequence[tuple[int, float, float]],
) -> tuple[float, float, list[float], float]:
    return _robust_affine_fit([(time, offset) for _, time, offset in points])


def fit_piecewise_model(
    anchors: Sequence[Anchor],
    cue_count: int,
    *,
    min_observations: int = 8,
    min_offset_jump: float = 0.35,
    min_split_gain: float = 2.0,
    max_segments: int = 8,
    median_residual_limit: float = 0.45,
    p90_residual_limit: float = 1.20,
    max_boundary_gap_cues: int = 12,
) -> PiecewiseModel:
    """Fit robust constant-offset regions using recursive change-point detection."""
    points = aggregate_cue_observations(anchors)
    if len(points) < min_observations:
        return PiecewiseModel(
            "insufficient", False, [], math.inf, "too few trustworthy cue observations"
        )

    ranges: list[tuple[int, int]] = [(0, len(points))]
    while len(ranges) < max_segments:
        best: tuple[float, int, int] | None = None
        for range_index, (start, end) in enumerate(ranges):
            if end - start < 2 * min_observations:
                continue
            _, _, parent_residuals, parent_cost = _segment_fit(points[start:end])
            if (
                statistics.median(parent_residuals) <= median_residual_limit
                and _percentile(parent_residuals, 0.9) <= p90_residual_limit
            ):
                continue
            for split in range(start + min_observations, end - min_observations + 1):
                left_intercept, left_slope, _, left_cost = _segment_fit(
                    points[start:split]
                )
                right_intercept, right_slope, _, right_cost = _segment_fit(
                    points[split:end]
                )
                boundary_time = (points[split - 1][1] + points[split][1]) / 2
                boundary_jump = abs(
                    (right_intercept + right_slope * boundary_time)
                    - (left_intercept + left_slope * boundary_time)
                )
                region_span = points[end - 1][1] - points[start][1]
                slope_separation = abs(right_slope - left_slope) * region_span
                if max(boundary_jump, slope_separation) < min_offset_jump:
                    continue
                gain = parent_cost - left_cost - right_cost
                if gain >= min_split_gain and (best is None or gain > best[0]):
                    best = (gain, range_index, split)
        if best is None:
            break
        _, range_index, split = best
        start, end = ranges[range_index]
        ranges[range_index : range_index + 1] = [(start, split), (split, end)]

    segments: list[PiecewiseSegment] = []
    boundary_gaps: list[int] = []
    for range_position, (start, end) in enumerate(ranges):
        region = points[start:end]
        intercept, slope, residuals, _ = _segment_fit(region)
        if range_position == 0:
            start_cue = 0
        else:
            previous_last = points[start - 1][0]
            first = points[start][0]
            start_cue = (previous_last + first) // 2 + 1
            boundary_gaps.append(first - previous_last - 1)
        if range_position == len(ranges) - 1:
            end_cue = cue_count - 1
        else:
            last = points[end - 1][0]
            next_first = points[end][0]
            end_cue = (last + next_first) // 2
        segments.append(
            PiecewiseSegment(
                start_cue_index=start_cue,
                end_cue_index=end_cue,
                offset=intercept,
                observations=len(region),
                median_residual=statistics.median(residuals),
                p90_residual=_percentile(residuals, 0.9),
                slope=slope,
                scale=1.0 + slope,
            )
        )

    largest_boundary_gap = max(boundary_gaps, default=0)
    bad_residuals = [
        segment
        for segment in segments
        if segment.median_residual > median_residual_limit
        or segment.p90_residual > p90_residual_limit
    ]
    if bad_residuals:
        return PiecewiseModel(
            "unresolved",
            False,
            segments,
            largest_boundary_gap,
            "one or more regions still have inconsistent cue offsets",
        )
    if largest_boundary_gap > max_boundary_gap_cues:
        return PiecewiseModel(
            "unresolved",
            False,
            segments,
            largest_boundary_gap,
            "a timing boundary is not bracketed closely enough",
        )
    return PiecewiseModel(
        "constant" if len(segments) == 1 else "piecewise",
        True,
        segments,
        largest_boundary_gap,
        "cue observations support the fitted timing regions",
    )


def render_piecewise_srt(cues: Sequence[Cue], model: PiecewiseModel) -> str:
    if not model.safe:
        raise ValueError("Cannot render an unsafe piecewise model")
    blocks: list[str] = []
    previous_end = -1.0
    segment_index = 0
    for cue_index, cue in enumerate(cues):
        while cue_index > model.segments[segment_index].end_cue_index:
            segment_index += 1
        segment = model.segments[segment_index]
        start = cue.start * segment.scale + segment.offset
        end = cue.end * segment.scale + segment.offset
        if start < 0 or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
        # A small overlap is normal in authored subtitles; a large one at a new
        # region boundary indicates that the inferred cut cannot be applied safely.
        if previous_end >= 0 and start < previous_end - 2.0:
            raise ValueError(f"Piecewise shift creates a large overlap at cue {cue.number}")
        previous_end = end
        blocks.append(
            "\n".join(
                [
                    cue.number,
                    f"{format_time(start)} --> {format_time(end)}{cue.suffix}",
                    *cue.lines,
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def validate_candidate_text(
    original: Sequence[Cue] | SubtitleDocument,
    candidate_path: Path,
    media_duration: float,
) -> list[Cue]:
    original_document = (
        original
        if isinstance(original, SubtitleDocument)
        else SubtitleDocument(
            "srt", list(original), [], [],
            ["\0".join([cue.number, cue.suffix, *cue.lines]) for cue in original],
            "\n".join("\0".join([cue.number, cue.suffix, *cue.lines]) for cue in original),
        )
    )
    candidate_document = parse_subtitle(candidate_path)
    candidate_cues = candidate_document.cues
    if candidate_document.format != original_document.format:
        raise ValueError("candidate subtitle format changed")
    if len(candidate_cues) != len(original_document.cues):
        raise ValueError("candidate cue count changed")
    if (
        candidate_document.signatures != original_document.signatures
        or candidate_document.document_signature != original_document.document_signature
    ):
        raise ValueError("candidate changed subtitle text or cue identifiers")
    for index, cue in enumerate(candidate_cues):
        if cue.start < 0 or cue.end <= cue.start or cue.end > media_duration + 0.5:
            raise ValueError(f"candidate cue {cue.number} is outside media bounds")
        if index and cue.start < candidate_cues[index - 1].start:
            raise ValueError(f"candidate timing is non-monotonic at cue {cue.number}")
    return candidate_cues


def install_in_place(
    subtitle: Path,
    original: Sequence[Cue] | SubtitleDocument,
    candidate_text: str,
    media_duration: float,
) -> None:
    """Atomically replace a subtitle, with a system-temp backup and rollback."""
    original_mode = subtitle.stat().st_mode & 0o777
    with tempfile.TemporaryDirectory(prefix="cuesync-install-") as directory:
        backup = Path(directory) / subtitle.name
        shutil.copy2(subtitle, backup)
        staging = subtitle.with_name(f".{subtitle.name}.cuesync.tmp")
        try:
            staging.write_text(candidate_text, encoding="utf-8")
            os.chmod(staging, original_mode)
            validate_candidate_text(original, staging, media_duration)
            os.replace(staging, subtitle)
            validate_candidate_text(original, subtitle, media_duration)
        except Exception:
            staging.unlink(missing_ok=True)
            shutil.copy2(backup, subtitle)
            raise


def render_srt(cues: Sequence[Cue], model: TimingModel) -> str:
    if not model.safe:
        raise ValueError("Cannot render an unsafe timing model")
    blocks: list[str] = []
    previous_start = -1.0
    for cue in cues:
        start = cue.start * model.scale + model.intercept
        end = cue.end * model.scale + model.intercept
        if start < previous_start or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
        previous_start = start
        blocks.append(
            "\n".join(
                [
                    cue.number,
                    f"{format_time(start)} --> {format_time(end)}{cue.suffix}",
                    *cue.lines,
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


def render_document(document: SubtitleDocument, model: TimingModel) -> str:
    if not model.safe:
        raise ValueError("Cannot render an unsafe timing model")
    times = [
        (cue.start * model.scale + model.intercept, cue.end * model.scale + model.intercept)
        for cue in document.cues
    ]
    for cue, (start, end) in zip(document.cues, times):
        if start < 0 or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
    return render_subtitle(document, times)


def render_piecewise_document(
    document: SubtitleDocument, model: PiecewiseModel
) -> str:
    if not model.safe:
        raise ValueError("Cannot render an unsafe piecewise model")
    times: list[tuple[float, float]] = []
    previous_end = -1.0
    segment_index = 0
    for cue_index, cue in enumerate(document.cues):
        while cue_index > model.segments[segment_index].end_cue_index:
            segment_index += 1
        segment = model.segments[segment_index]
        start = cue.start * segment.scale + segment.offset
        end = cue.end * segment.scale + segment.offset
        if start < 0 or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
        if previous_end >= 0 and start < previous_end - 2.0:
            raise ValueError(f"Piecewise shift creates a large overlap at cue {cue.number}")
        previous_end = end
        times.append((start, end))
    return render_subtitle(document, times)


def audio_streams(path: Path) -> tuple[float, list[AudioStream]]:
    """Return media duration and every selectable audio stream."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=index,codec_type,channels,channel_layout:"
        "stream_tags=language,title:stream_disposition=default",
        "-of",
        "json",
        str(path),
    ]
    data = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    duration = float(data["format"]["duration"])
    streams: list[AudioStream] = []
    for raw in data.get("streams", []):
        if raw.get("codec_type") != "audio":
            continue
        tags = raw.get("tags", {})
        streams.append(
            AudioStream(
                ordinal=len(streams),
                index=int(raw["index"]),
                language=tags.get("language") or None,
                title=tags.get("title") or None,
                channels=int(raw["channels"]) if raw.get("channels") else None,
                channel_layout=raw.get("channel_layout", ""),
                is_default=bool(raw.get("disposition", {}).get("default", 0)),
            )
        )
    if not streams:
        raise ValueError("media has no audio streams")
    return duration, streams


def choose_audio_stream(
    streams: Sequence[AudioStream],
    ordinal: int | None = None,
    language: str | None = None,
) -> AudioStream:
    """Select an explicitly requested stream, then language/default preference."""
    if ordinal is not None:
        if ordinal < 0 or ordinal >= len(streams):
            raise ValueError(
                f"audio stream {ordinal} is unavailable; media has {len(streams)} audio stream(s)"
            )
        return streams[ordinal]
    candidates = list(streams)
    if language:
        requested = LANGUAGE_ALIASES.get(language.lower(), language.lower())
        candidates = [
            stream
            for stream in streams
            if stream.language
            and LANGUAGE_ALIASES.get(
                stream.language.lower(), stream.language.lower()
            ) == requested
        ]
        if not candidates:
            available = ", ".join(
                stream.language or "und" for stream in streams
            )
            raise ValueError(
                f"no audio stream with language {language!r}; available: {available}"
            )
    return next(
        (stream for stream in candidates if stream.is_default), candidates[0]
    )


def probe_media(
    path: Path,
    audio_stream: int | None = None,
    audio_language: str | None = None,
) -> tuple[float, AudioStream]:
    duration, streams = audio_streams(path)
    return duration, choose_audio_stream(streams, audio_stream, audio_language)


def default_sample_starts(duration: float, window: float, count: int) -> list[float]:
    if duration <= window + 4:
        return [0.0]
    first_start = 0.0
    last_start = duration - window
    if count <= 1 or last_start <= first_start:
        return [max(0.0, (duration - window) / 2)]
    step = (last_start - first_start) / (count - 1)
    return [first_start + index * step for index in range(count)]


def extract_audio_window(
    media: Path, output: Path, start: float, window: float, stream: AudioStream
) -> None:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(media),
        "-t",
        f"{window:.3f}",
        "-map",
        f"0:a:{stream.ordinal}",
    ]
    has_center = any(
        marker in stream.channel_layout
        for marker in ("3.0", "4.0", "5.1", "6.1", "7.1")
    )
    if has_center:
        command.extend(["-af", "pan=mono|c0=FC"])
    else:
        command.extend(["-ac", "1"])
    command.extend(["-ar", "16000", "-c:a", "pcm_s16le", "-y", str(output)])
    subprocess.run(command, check=True)


def detect_speech_intervals(
    media: Path,
    stream: AudioStream,
    threshold: float = 0.5,
    duration: float | None = None,
    sample_rate: int = 16000,
    chunk_seconds: float = 1800.0,
) -> list[SpeechInterval]:
    """Map speech with bounded-memory chunks using faster-whisper's Silero VAD."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if duration is None:
        duration, _ = audio_streams(media)
    has_center = any(
        marker in stream.channel_layout
        for marker in ("3.0", "4.0", "5.1", "6.1", "7.1")
    )
    intervals: list[SpeechInterval] = []
    offset = 0.0
    while offset < duration:
        length = min(chunk_seconds, duration - offset)
        command = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", f"{offset:.3f}", "-i", str(media), "-t", f"{length:.3f}",
            "-map", f"0:a:{stream.ordinal}",
        ]
        if has_center:
            command.extend(["-af", "pan=mono|c0=FC"])
        else:
            command.extend(["-ac", "1"])
        command.extend(
            ["-ar", str(sample_rate), "-c:a", "pcm_f32le", "-f", "f32le", "-"]
        )
        result = subprocess.run(command, check=True, capture_output=True)
        audio = np.frombuffer(result.stdout, dtype=np.float32)
        if not len(audio):
            raise ValueError(f"selected audio stream decoded no samples at {offset:.1f}s")
        chunks = get_speech_timestamps(
            audio,
            VadOptions(
                threshold=threshold,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500,
                speech_pad_ms=200,
            ),
            sampling_rate=sample_rate,
        )
        intervals.extend(
            SpeechInterval(
                offset + chunk["start"] / sample_rate,
                offset + chunk["end"] / sample_rate,
            )
            for chunk in chunks
        )
        offset += length
    return intervals


def speech_seconds_in_window(
    intervals: Sequence[SpeechInterval], start: float, end: float
) -> float:
    return sum(
        max(0.0, min(end, interval.end) - max(start, interval.start))
        for interval in intervals
        if interval.end > start and interval.start < end
    )


def adjust_probe_to_speech(
    target_start: float,
    intervals: Sequence[SpeechInterval],
    duration: float,
    window: float,
    search_radius: float | None = None,
) -> float:
    """Move a target window locally toward speech without changing its region."""
    limit = max(0.0, duration - window)
    target = max(0.0, min(target_start, limit))
    radius = search_radius if search_radius is not None else window
    lower = max(0.0, target - radius)
    upper = min(limit, target + radius)
    candidates = {target, lower, upper}
    for interval in intervals:
        if interval.end < lower or interval.start > upper + window:
            continue
        candidates.add(max(lower, min(interval.start - window * 0.15, upper)))
        midpoint_start = (interval.start + interval.end - window) / 2
        candidates.add(max(lower, min(midpoint_start, upper)))
    scored = [
        (
            speech_seconds_in_window(intervals, start, start + window),
            -abs(start - target) / max(window, 0.001),
            -start,
            start,
        )
        for start in candidates
    ]
    return round(max(scored)[-1], 3) if scored else round(target, 3)


def adjust_probes_to_speech(
    starts: Sequence[float],
    intervals: Sequence[SpeechInterval],
    duration: float,
    window: float,
    search_radius: float | None = None,
    preserve_media_edges: bool = False,
) -> list[float]:
    limit = max(0.0, duration - window)
    return sorted(
        {
            (
                round(max(0.0, min(start, limit)), 3)
                if preserve_media_edges
                and (abs(start) < 0.001 or abs(start - limit) < 0.001)
                else adjust_probe_to_speech(
                    start,
                    intervals,
                    duration,
                    window,
                    search_radius=search_radius,
                )
            )
            for start in starts
        }
    )


def whisper_words(result: dict, absolute_start: float) -> list[TranscriptWord]:
    words: list[TranscriptWord] = []
    for segment in result.get("segments", []):
        for raw_word in segment.get("words", []):
            tokens = normalize_tokens(raw_word.get("word", ""))
            if not tokens:
                continue
            start = absolute_start + float(raw_word["start"])
            end = absolute_start + float(raw_word["end"])
            width = max(0.001, (end - start) / len(tokens))
            for index, token in enumerate(tokens):
                words.append(
                    TranscriptWord(
                        token=token,
                        start=start + index * width,
                        end=start + (index + 1) * width,
                        probability=(
                            float(raw_word["probability"])
                            if raw_word.get("probability") is not None
                            else None
                        ),
                    )
                )
    return words


def print_anchor(anchor: Anchor) -> None:
    status = "accepted" if anchor.accepted else f"REJECTED: {anchor.rejection_reason}"
    offset = f"{anchor.offset:+.3f}s" if math.isfinite(anchor.offset) else "n/a"
    print(
        f"  sample {anchor.sample_start:7.2f}-{anchor.sample_end:7.2f}s -> "
        f"cues {anchor.first_cue}-{anchor.last_cue}, offset {offset}, "
        f"exact {anchor.exact_matches}, coverage {anchor.query_coverage:.0%}, "
        f"MAD {anchor.offset_mad:.3f}s, unique {anchor.uniqueness:.2f}: {status}",
        flush=True,
    )


def report_payload(
    media: Path,
    subtitle: Path,
    duration: float,
    audio_stream: AudioStream,
    model_name: str,
    device: str,
    language: str | None,
    compute_type: str,
    window: float,
    lead_seconds: float,
    anchors: Sequence[Anchor],
    timing_model: TimingModel,
    piecewise_model: PiecewiseModel,
    discontinuity_threshold: float,
    sampling_dense: bool,
    cue_count: int,
    eligible_cue_indices: Sequence[int],
    exclusion_counts: dict[str, int],
    vad_summary: dict[str, object],
) -> dict:
    discontinuities = find_discontinuities(
        anchors, window, duration, discontinuity_threshold
    )
    start_edge_covered, end_edge_covered = edge_cues_are_covered(
        anchors, cue_count, eligible_cue_indices=eligible_cue_indices
    )
    covered_indices = _covered_cue_indices(anchors)
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "media": str(media),
        "subtitle": str(subtitle),
        "subtitle_sha256": hashlib.sha256(subtitle.read_bytes()).hexdigest(),
        "duration": duration,
        "audio_stream": asdict(audio_stream),
        "whisper_model": model_name,
        "transcription_backend": "faster-whisper",
        "device": device,
        "language": language or "auto",
        "compute_type": compute_type,
        "sample_window_seconds": window,
        "subtitle_lead_seconds": lead_seconds,
        "anchors": [asdict(anchor) for anchor in anchors],
        "timing_model": asdict(timing_model),
        "piecewise_model": asdict(piecewise_model),
        "sampling_dense_enough": sampling_dense,
        "dialogue_filter": {
            "total_cues": cue_count,
            "alignment_eligible_cues": len(eligible_cue_indices),
            "excluded_cues": cue_count - len(eligible_cue_indices),
            "exclusion_reasons": exclusion_counts,
        },
        "voice_activity": vad_summary,
        "semantic_edge_coverage": {
            "start": start_edge_covered,
            "end": end_edge_covered,
            "first_observed_cue_index": covered_indices[0] if covered_indices else None,
            "last_observed_cue_index": covered_indices[-1] if covered_indices else None,
        },
        "discontinuities": [asdict(item) for item in discontinuities],
    }


def render_review_html(payload: dict, candidate_kind: str | None) -> str:
    """Render a portable, human-readable diagnostic review from a report."""
    def escaped(value: object) -> str:
        return html.escape(str(value))

    anchors = payload["anchors"]
    accepted = sum(bool(anchor["accepted"]) for anchor in anchors)
    timing = payload["timing_model"]
    piecewise = payload["piecewise_model"]
    coverage = payload["semantic_edge_coverage"]
    dialogue_filter = payload.get("dialogue_filter", {})
    voice_activity = payload.get("voice_activity", {})
    status = "Accepted" if candidate_kind else "Rejected"
    stream = payload["audio_stream"]
    stream_label = (
        f"audio stream {stream['ordinal']} (index {stream['index']}, "
        f"{stream['language'] or 'und'})"
    )
    anchor_rows = "\n".join(
        "<tr>"
        f"<td>{anchor['sample_start']:.2f}–{anchor['sample_end']:.2f}</td>"
        f"<td>{escaped(anchor['first_cue'])}–{escaped(anchor['last_cue'])}</td>"
        f"<td>{anchor['offset']:+.3f}s</td>"
        f"<td>{anchor['exact_matches']}</td>"
        f"<td>{anchor['query_coverage']:.0%}</td>"
        f"<td>{'accepted' if anchor['accepted'] else escaped(anchor['rejection_reason'] or 'rejected')}</td>"
        f"<td>{escaped(anchor['transcript'])}</td>"
        "</tr>"
        for anchor in anchors
    ) or "<tr><td colspan='7'>No probes recorded.</td></tr>"
    segment_rows = "\n".join(
        "<tr>"
        f"<td>{segment['start_cue_index'] + 1}–{segment['end_cue_index'] + 1}</td>"
        f"<td>{segment['offset']:+.3f}s</td>"
        f"<td>{segment['scale']:.7f}</td>"
        f"<td>{segment['observations']}</td>"
        f"<td>{segment['p90_residual']:.3f}s</td>"
        "</tr>"
        for segment in piecewise["segments"]
    ) or "<tr><td colspan='5'>No segments fitted.</td></tr>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CueSync review</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;margin:2rem;max-width:1200px;color:#17202a}}
h1{{margin-bottom:.15rem}} .accepted{{color:#167d36}} .rejected{{color:#b42318}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}} th,td{{border:1px solid #d0d7de;padding:.45rem;text-align:left;vertical-align:top}}
th{{background:#f6f8fa}} td:last-child{{max-width:36rem;white-space:pre-wrap}} code{{background:#f6f8fa;padding:.15rem .3rem}}
</style></head><body>
<h1>CueSync review</h1>
<p class="{'accepted' if candidate_kind else 'rejected'}"><strong>{status}</strong>{f' — {escaped(candidate_kind)} correction written' if candidate_kind else ' — no subtitle was written'}</p>
<p><code>{escaped(payload['media'])}</code><br><code>{escaped(payload['subtitle'])}</code><br>{escaped(stream_label)}</p>
<h2>Confidence</h2>
<ul><li>{accepted}/{len(anchors)} probes accepted</li><li>Dialogue cues used for alignment: {dialogue_filter.get('alignment_eligible_cues', 'unknown')}; excluded: {dialogue_filter.get('excluded_cues', 'unknown')}</li><li>Voice activity: {escaped(voice_activity.get('status', 'not recorded'))}; {voice_activity.get('interval_count', 0)} speech interval(s)</li><li>Temporal coverage: {'yes' if payload['sampling_dense_enough'] else 'no'}</li><li>First dialogue cues: {'yes' if coverage['start'] else 'no'}; last dialogue cues: {'yes' if coverage['end'] else 'no'}</li><li>Global model: {escaped(timing['kind'])}, safe={timing['safe']}, max residual {timing['max_residual']:.3f}s</li><li>Piecewise model: safe={piecewise['safe']}, {len(piecewise['segments'])} segment(s), boundary gap {piecewise['max_boundary_gap_cues']} cue(s)</li></ul>
<h2>Piecewise corrections</h2><table><thead><tr><th>Cues</th><th>Offset</th><th>Scale</th><th>Observations</th><th>P90 residual</th></tr></thead><tbody>{segment_rows}</tbody></table>
<h2>Probes</h2><table><thead><tr><th>Audio window</th><th>Matched cues</th><th>Offset</th><th>Exact words</th><th>Coverage</th><th>Status</th><th>Transcript</th></tr></thead><tbody>{anchor_rows}</tbody></table>
</body></html>"""


def parse_sample_starts(values: Iterable[str]) -> list[float]:
    starts: list[float] = []
    for value in values:
        starts.extend(float(part) for part in value.split(",") if part.strip())
    return starts


def reusable_anchors(report: Path, media: Path, subtitle: Path) -> tuple[list[Anchor], float]:
    payload = json.loads(report.read_text(encoding="utf-8"))
    if payload.get("media") != str(media) or payload.get("subtitle") != str(subtitle):
        raise ValueError("Reused report belongs to different media or subtitle files")
    recorded_hash = payload.get("subtitle_sha256")
    if not recorded_hash:
        raise ValueError("Reused report predates source hashing and is unsafe to reuse")
    current_hash = hashlib.sha256(subtitle.read_bytes()).hexdigest()
    if recorded_hash != current_hash:
        raise ValueError("Subtitle changed since the reused report was created")
    if payload.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            "Reused report uses an incompatible alignment schema; run without --reuse-report"
        )
    anchors: list[Anchor] = []
    for raw_anchor in payload.get("anchors", []):
        raw_anchor = dict(raw_anchor)
        raw_anchor["cue_observations"] = [
            CueObservation(**observation)
            for observation in raw_anchor.get("cue_observations", [])
        ]
        anchors.append(Anchor(**raw_anchor))
    return anchors, float(payload.get("sample_window_seconds", 45.0))


def _covered_cue_indices(anchors: Sequence[Anchor]) -> list[int]:
    return sorted(
        {
            observation.cue_index
            for anchor in anchors
            if anchor.accepted and anchor_text_match_is_usable(anchor)
            for observation in anchor.cue_observations
        }
    )


def edge_cues_are_covered(
    anchors: Sequence[Anchor],
    cue_count: int,
    tolerance: int = 5,
    eligible_cue_indices: Sequence[int] | None = None,
) -> tuple[bool, bool]:
    """Report whether matches reach both edges of the spoken-dialogue cues."""
    indices = _covered_cue_indices(anchors)
    eligible = (
        list(eligible_cue_indices)
        if eligible_cue_indices is not None
        else list(range(cue_count))
    )
    if not indices or not eligible:
        return False, False
    start_target = eligible[min(tolerance, len(eligible) - 1)]
    end_target = eligible[max(0, len(eligible) - 1 - tolerance)]
    return indices[0] <= start_target, indices[-1] >= end_target


def sampling_is_dense_enough(
    anchors: Sequence[Anchor],
    duration: float,
    max_gap: float,
    cue_count: int | None = None,
    edge_cue_tolerance: int = 5,
    eligible_cue_indices: Sequence[int] | None = None,
) -> bool:
    trustworthy = [anchor for anchor in anchors if anchor.accepted]
    if not trustworthy:
        return False
    centers = sorted(
        (anchor.sample_start + anchor.sample_end) / 2 for anchor in trustworthy
    )
    gaps = [centers[0], duration - centers[-1]]
    gaps.extend(right - left for left, right in zip(centers, centers[1:]))
    if max(gaps) > max_gap:
        return False
    if cue_count is not None:
        return all(
            edge_cues_are_covered(
                anchors,
                cue_count,
                tolerance=edge_cue_tolerance,
                eligible_cue_indices=eligible_cue_indices,
            )
        )
    return True


def propose_auto_probes(
    anchors: Sequence[Anchor],
    duration: float,
    window: float,
    max_gap: float,
    *,
    offset_jump: float = 0.35,
    cue_count: int | None = None,
    edge_cue_tolerance: int = 5,
    eligible_cue_indices: Sequence[int] | None = None,
) -> list[float]:
    """Prioritize suspected timing cuts, then fill the largest audio gaps."""
    if not anchors:
        return default_sample_starts(duration, window, 5)
    existing_starts = [anchor.sample_start for anchor in anchors]
    candidates: list[tuple[float, float]] = []

    trustworthy = sorted(
        (anchor for anchor in anchors if anchor.accepted),
        key=lambda anchor: anchor.sample_start,
    )

    # A time-near-edge sample is not edge coverage when it contains no usable
    # subtitle match. Walk inward until the first/last SRT cues are observed.
    if cue_count is not None:
        start_covered, end_covered = edge_cues_are_covered(
            anchors,
            cue_count,
            tolerance=edge_cue_tolerance,
            eligible_cue_indices=eligible_cue_indices,
        )
        inward_step = max(1.0, window * 0.8)

        def next_inward_start(from_end: bool) -> float | None:
            limit = max(0.0, duration - window)
            step_number = 0
            while step_number * inward_step <= limit + 0.001:
                raw = limit - step_number * inward_step if from_end else step_number * inward_step
                start = round(max(0.0, min(raw, limit)), 3)
                if not any(
                    abs(start - existing) < window * 0.35
                    for existing in existing_starts
                ):
                    return start
                step_number += 1
            return None

        if not start_covered:
            start = next_inward_start(False)
            if start is not None:
                candidates.append((402.0, start))
        if not end_covered:
            start = next_inward_start(True)
            if start is not None:
                candidates.append((401.0, start))
    trend_intercept, trend_slope, _, _ = _robust_affine_fit(
        [(anchor.subtitle_time, anchor.offset) for anchor in trustworthy]
    )

    def detrended(anchor: Anchor) -> float:
        return anchor.offset - (
            trend_intercept + trend_slope * anchor.subtitle_time
        )

    for left, right in zip(trustworthy, trustworthy[1:]):
        left_center = (left.sample_start + left.sample_end) / 2
        right_center = (right.sample_start + right.sample_end) / 2
        jump = abs(detrended(right) - detrended(left))
        if jump >= offset_jump and right_center - left_center > window * 0.75:
            start = (left_center + right_center) / 2 - window / 2
            candidates.append((100.0 + jump, start))

    centers = sorted(
        (anchor.sample_start + anchor.sample_end) / 2 for anchor in trustworthy
    )
    if centers:
        if centers[0] > max_gap:
            candidates.append((200.0 + centers[0] / max_gap, max(0.0, centers[0] / 2 - window / 2)))
        for left, right in zip(centers, centers[1:]):
            gap = right - left
            if gap > max_gap:
                candidates.append((200.0 + gap / max_gap, (left + right) / 2 - window / 2))
        if duration - centers[-1] > max_gap:
            start = (centers[-1] + duration) / 2 - window / 2
            candidates.append((200.0 + (duration - centers[-1]) / max_gap, start))

    # If coverage is already dense but the model remains unresolved, keep
    # bisecting the most different neighboring anchors.
    if not candidates and len(trustworthy) >= 2:
        pairs = sorted(
            zip(trustworthy, trustworthy[1:]),
            key=lambda pair: abs(detrended(pair[1]) - detrended(pair[0])),
            reverse=True,
        )
        for left, right in pairs:
            left_center = (left.sample_start + left.sample_end) / 2
            right_center = (right.sample_start + right.sample_end) / 2
            if right_center - left_center > window * 0.75:
                candidates.append(
                    (
                        abs(detrended(right) - detrended(left)),
                        (left_center + right_center) / 2 - window / 2,
                    )
                )

    selected: list[float] = []
    for _, raw_start in sorted(candidates, reverse=True):
        start = round(max(0.0, min(raw_start, duration - window)), 3)
        if any(abs(start - existing) < window * 0.35 for existing in existing_starts):
            continue
        if any(abs(start - existing) < window * 0.35 for existing in selected):
            continue
        selected.append(start)
    return selected


def sync_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("subtitle", type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--output", type=Path, help="write a candidate only when the model is safe"
    )
    destination.add_argument(
        "--in-place",
        action="store_true",
        help="transactionally replace the input subtitle after all safety checks",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="optionally save a JSON diagnostics report",
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="optionally save a self-contained HTML diagnostic review",
    )
    parser.add_argument(
        "--audio-stream",
        type=int,
        help="zero-based audio stream ordinal to transcribe",
    )
    parser.add_argument(
        "--audio-language",
        help="require an audio stream tagged with this language code",
    )
    parser.add_argument("--model", default="base.en")
    parser.add_argument(
        "--device",
        default="cpu",
        help="faster-whisper device, such as cpu or cuda (default: cpu)",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="spoken/subtitle language code, or 'auto' to detect it (default: en)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="faster-whisper compute type (default: int8)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="optional model cache directory (uses the standard cache by default)",
    )
    parser.add_argument("--window", type=float, default=45.0)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="disable voice-activity-aware probe placement",
    )
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.5,
        help="Silero speech probability threshold (default: 0.5)",
    )
    parser.add_argument("--sample-at", action="append", default=[], help="explicit window start seconds; comma-separated or repeated")
    parser.add_argument(
        "--reuse-report",
        type=Path,
        help="reuse its transcript anchors and process only new/refinement samples",
    )
    parser.add_argument("--lead-ms", type=float, default=100.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-exact-matches", type=int, default=10)
    parser.add_argument("--min-coverage", type=float, default=0.30)
    parser.add_argument("--max-offset-mad", type=float, default=0.75)
    parser.add_argument("--residual-limit", type=float, default=0.45)
    parser.add_argument(
        "--max-auto-probes",
        type=int,
        default=14,
        help="maximum targeted samples added automatically after the initial pass",
    )
    parser.add_argument(
        "--max-sample-gap",
        type=float,
        default=160.0,
        help="largest allowed distance between sampled window centers",
    )
    parser.add_argument(
        "--discontinuity-threshold",
        type=float,
        default=1.0,
        help="offset jump that triggers a boundary-refinement recommendation",
    )
    args = parser.parse_args(argv)

    if not args.media.is_file():
        parser.error(f"media file does not exist: {args.media}")
    if not args.subtitle.is_file():
        parser.error(f"subtitle file does not exist: {args.subtitle}")
    if not 0.0 < args.vad_threshold < 1.0:
        parser.error("--vad-threshold must be between 0 and 1")
    language = None if args.language.lower() == "auto" else args.language

    media_path = args.media.resolve()
    subtitle_path = args.subtitle.resolve()
    if args.output:
        output_path = args.output.resolve()
        if output_path == subtitle_path:
            parser.error("--output cannot be the input subtitle; use --in-place")
        if output_path == media_path:
            parser.error("--output cannot overwrite the input media")
    if args.report:
        report_path = args.report.resolve()
        protected_paths = {media_path, subtitle_path}
        if args.output:
            protected_paths.add(args.output.resolve())
        if report_path in protected_paths:
            parser.error("--report must be different from all input and output files")
    if args.review:
        review_path = args.review.resolve()
        protected_paths = {media_path, subtitle_path}
        if args.output:
            protected_paths.add(args.output.resolve())
        if args.report:
            protected_paths.add(args.report.resolve())
        if review_path in protected_paths:
            parser.error("--review must be different from all input, output, and report files")

    document = parse_subtitle(args.subtitle)
    cues = document.cues
    eligible_cues = dialogue_cue_indices(cues)
    exclusion_counts: dict[str, int] = {}
    for cue in cues:
        reason = cue_alignment_exclusion_reason(cue)
        if reason:
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
    print(
        f"Dialogue filter: {len(eligible_cues)}/{len(cues)} cues eligible for alignment; "
        f"{len(cues) - len(eligible_cues)} excluded.",
        flush=True,
    )
    subtitle_words = subtitle_word_stream(cues)
    subtitle_tokens = [word.token for word in subtitle_words]
    duration, selected_audio = probe_media(
        args.media, args.audio_stream, args.audio_language
    )
    print(
        f"Audio: stream {selected_audio.ordinal} (index {selected_audio.index}, "
        f"language={selected_audio.language or 'und'}, "
        f"title={selected_audio.title or 'untitled'}).",
        flush=True,
    )
    anchors: list[Anchor] = []
    reused_window = args.window
    if args.reuse_report:
        anchors, reused_window = reusable_anchors(
            args.reuse_report, args.media, args.subtitle
        )

    starts = parse_sample_starts(args.sample_at)
    if not starts and anchors:
        cached_timing_model = fit_timing_model(
            anchors, residual_limit=args.residual_limit
        )
        cached_piecewise_model = fit_piecewise_model(anchors, len(cues))
        cached_dense = sampling_is_dense_enough(
            anchors,
            duration,
            args.max_sample_gap,
            len(cues),
            eligible_cue_indices=eligible_cues,
        )
        if not cached_dense or not (
            cached_timing_model.safe or cached_piecewise_model.safe
        ):
            starts = propose_auto_probes(
                anchors,
                duration,
                args.window,
                args.max_sample_gap,
                cue_count=len(cues),
                eligible_cue_indices=eligible_cues,
            )[:2]
    if not starts and not anchors:
        starts = default_sample_starts(duration, args.window, args.samples)
    starts = sorted(set(round(max(0.0, min(start, duration - args.window)), 3) for start in starts))
    speech_intervals: list[SpeechInterval] = []
    vad_summary: dict[str, object] = {
        "enabled": not args.no_vad,
        "status": "disabled" if args.no_vad else "not needed",
        "interval_count": 0,
        "speech_seconds": 0.0,
        "analysis_seconds": 0.0,
    }
    if starts and not args.no_vad:
        vad_started = time.monotonic()
        try:
            speech_intervals = detect_speech_intervals(
                args.media,
                selected_audio,
                args.vad_threshold,
                duration=duration,
            )
            vad_elapsed = time.monotonic() - vad_started
            speech_seconds = sum(
                interval.end - interval.start for interval in speech_intervals
            )
            vad_summary.update(
                status="active" if speech_intervals else "no speech detected",
                interval_count=len(speech_intervals),
                speech_seconds=round(speech_seconds, 3),
                analysis_seconds=round(vad_elapsed, 3),
                threshold=args.vad_threshold,
            )
            if speech_intervals:
                adjusted_starts = adjust_probes_to_speech(
                    starts,
                    speech_intervals,
                    duration,
                    args.window,
                    preserve_media_edges=True,
                )
                moved = sum(
                    1 for before, after in zip(starts, adjusted_starts)
                    if abs(before - after) >= 0.001
                )
                starts = adjusted_starts
                print(
                    f"Voice activity: {len(speech_intervals)} speech intervals "
                    f"({speech_seconds:.1f}s), analyzed in {vad_elapsed:.2f}s; "
                    f"adjusted {moved} initial probe(s).",
                    flush=True,
                )
            else:
                print("Voice activity found no speech; using original probes.", flush=True)
        except Exception as error:
            vad_summary.update(
                status="fallback",
                error=str(error),
                analysis_seconds=round(time.monotonic() - vad_started, 3),
            )
            print(
                f"Voice activity unavailable ({error}); using original probes.",
                flush=True,
            )
    existing_starts = {round(anchor.sample_start, 3) for anchor in anchors}
    starts = [start for start in starts if start not in existing_starts]

    transcriber = None
    if starts:
        print(
            f"Loading {args.model} via faster-whisper on {args.device} "
            f"({args.compute_type})...",
            flush=True,
        )
        transcriber = load_transcriber(
            args.model,
            args.model_dir,
            args.threads,
            args.compute_type,
            args.device,
            language,
        )
    elif anchors:
        print("No new probes needed; using all reusable anchors.", flush=True)

    initial_new_samples = len(starts)
    automatic_probes = 0
    pending_starts = starts
    with tempfile.TemporaryDirectory(prefix="cuesync-") as temp_dir:
        temp_path = Path(temp_dir)
        processed_new = 0
        while pending_starts:
            round_starts = pending_starts
            pending_starts = []
            for start in round_starts:
                processed_new += 1
                end = min(duration, start + args.window)
                audio_path = temp_path / f"sample-{processed_new:02d}.wav"
                print(
                    f"[probe {processed_new}] extracting and transcribing "
                    f"{start:.2f}-{end:.2f}s...",
                    flush=True,
                )
                extract_audio_window(
                    args.media, audio_path, start, end - start, selected_audio
                )
                result = transcriber.transcribe(audio_path)
                transcribed_words = whisper_words(result, start)
                match = local_align(
                    [word.token for word in transcribed_words], subtitle_tokens
                )
                anchor = make_anchor(
                    start,
                    end,
                    transcribed_words,
                    subtitle_words,
                    cues,
                    match,
                    result.get("text", ""),
                    args.lead_ms / 1000,
                    args.min_exact_matches,
                    args.min_coverage,
                    args.max_offset_mad,
                )
                anchors.append(anchor)
                print_anchor(anchor)

            anchors.sort(key=lambda anchor: anchor.sample_start)
            timing_model = fit_timing_model(
                anchors, residual_limit=args.residual_limit
            )
            piecewise_model = fit_piecewise_model(anchors, len(cues))
            dense = sampling_is_dense_enough(
                anchors,
                duration,
                args.max_sample_gap,
                len(cues),
                eligible_cue_indices=eligible_cues,
            )
            if dense and (timing_model.safe or piecewise_model.safe):
                break
            remaining = args.max_auto_probes - automatic_probes
            if remaining <= 0:
                break
            proposals = propose_auto_probes(
                anchors,
                duration,
                args.window,
                args.max_sample_gap,
                cue_count=len(cues),
                eligible_cue_indices=eligible_cues,
            )
            start_covered, end_covered = edge_cues_are_covered(
                anchors, len(cues), eligible_cue_indices=eligible_cues
            )
            if speech_intervals and start_covered and end_covered:
                proposals = adjust_probes_to_speech(
                    proposals,
                    speech_intervals,
                    duration,
                    args.window,
                    search_radius=args.window * 0.25,
                    preserve_media_edges=True,
                )
                proposals = [
                    start
                    for start in proposals
                    if not any(
                        abs(start - existing) < args.window * 0.35
                        for existing in [anchor.sample_start for anchor in anchors]
                    )
                ]
            pending_starts = proposals[: min(2, remaining)]
            automatic_probes += len(pending_starts)
            if pending_starts:
                print(
                    "Automatically refining at: "
                    + ", ".join(f"{start:.2f}s" for start in pending_starts),
                    flush=True,
                )

    anchors.sort(key=lambda anchor: anchor.sample_start)

    timing_model = fit_timing_model(anchors, residual_limit=args.residual_limit)
    piecewise_model = fit_piecewise_model(anchors, len(cues))
    dense = sampling_is_dense_enough(
        anchors,
        duration,
        args.max_sample_gap,
        len(cues),
        eligible_cue_indices=eligible_cues,
    )

    candidate_text: str | None = None
    candidate_kind: str | None = None
    if dense:
        try:
            if piecewise_model.safe and len(piecewise_model.segments) > 1:
                candidate_text = render_piecewise_document(document, piecewise_model)
                candidate_kind = "piecewise"
            elif timing_model.safe:
                candidate_text = render_document(document, timing_model)
                candidate_kind = timing_model.kind
            elif piecewise_model.safe:
                candidate_text = render_piecewise_document(document, piecewise_model)
                candidate_kind = piecewise_model.kind
        except ValueError as error:
            piecewise_model.safe = False
            piecewise_model.reason = f"render validation failed: {error}"
    payload = report_payload(
        args.media,
        args.subtitle,
        duration,
        selected_audio,
        args.model,
        args.device,
        language,
        args.compute_type,
        args.window,
        args.lead_ms / 1000,
        anchors,
        timing_model,
        piecewise_model,
        args.discontinuity_threshold,
        dense,
        len(cues),
        eligible_cues,
        exclusion_counts,
        vad_summary,
    )
    if args.report:
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.review:
        args.review.write_text(
            render_review_html(payload, candidate_kind), encoding="utf-8"
        )
    print(
        f"Timing model: {timing_model.kind}; safe={timing_model.safe}; "
        f"scale={timing_model.scale:.9f}; intercept={timing_model.intercept:+.3f}s; "
        f"max residual={timing_model.max_residual:.3f}s. {timing_model.reason}",
        flush=True,
    )
    if args.report:
        print(f"Report: {args.report}", flush=True)
    if args.review:
        print(f"Review: {args.review}", flush=True)
    start_edge_covered, end_edge_covered = edge_cues_are_covered(
        anchors, len(cues), eligible_cue_indices=eligible_cues
    )
    temporal_coverage = sampling_is_dense_enough(
        anchors, duration, args.max_sample_gap
    )
    print(
        "Coverage gate: "
        f"temporal={'yes' if temporal_coverage else 'no'}, "
        f"first cues={'yes' if start_edge_covered else 'no'}, "
        f"last cues={'yes' if end_edge_covered else 'no'}.",
        flush=True,
    )
    print(
        f"Piecewise model: {piecewise_model.kind}; safe={piecewise_model.safe}; "
        f"segments={len(piecewise_model.segments)}; "
        f"boundary gap={piecewise_model.max_boundary_gap_cues} cues. "
        f"{piecewise_model.reason}",
        flush=True,
    )
    for segment in piecewise_model.segments:
        first_time = cues[segment.start_cue_index].start
        last_time = cues[segment.end_cue_index].start
        first_shift = segment.offset + segment.slope * first_time
        last_shift = segment.offset + segment.slope * last_time
        print(
            f"  cues {segment.start_cue_index + 1}-{segment.end_cue_index + 1}: "
            f"shift {first_shift:+.3f}->{last_shift:+.3f}s, "
            f"scale {segment.scale:.7f} ({segment.observations} observations, "
            f"p90 residual {segment.p90_residual:.3f}s)",
            flush=True,
        )

    if candidate_text is None:
        discontinuities = find_discontinuities(
            anchors, args.window, duration, args.discontinuity_threshold
        )
        for item in discontinuities:
            print(
                f"  discontinuity {item.offset_jump:+.3f}s between cues "
                f"{item.left_last_cue} and {item.right_first_cue}; next probe "
                f"starts at {item.recommended_sample_start:.2f}s",
                flush=True,
            )

    if args.output:
        if candidate_text is not None:
            args.output.write_text(candidate_text, encoding="utf-8")
            print(f"Candidate ({candidate_kind}): {args.output}", flush=True)
        else:
            print("No candidate written: confidence gate rejected the timing model.", flush=True)
            return 2
    elif args.in_place:
        if candidate_text is not None:
            install_in_place(args.subtitle, document, candidate_text, duration)
            print(f"Installed and post-validated: {args.subtitle}", flush=True)
        else:
            print("Subtitle unchanged: confidence gate rejected the timing model.", flush=True)
            return 2
    return 0


MEDIA_EXTENSIONS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm", ".ts", ".mpg", ".mpeg"}
SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa"}
SUBTITLE_TAGS = {"default", "forced", "sdh", "cc", "hi"}
LANGUAGE_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2})?$", re.IGNORECASE)


def subtitle_media_stem(path: Path) -> str:
    """Map ``Film.en.forced.srt`` to the likely media stem ``Film``."""
    stem = path.stem
    while "." in stem:
        base, tag = stem.rsplit(".", 1)
        if tag.casefold() in SUBTITLE_TAGS or LANGUAGE_TAG_RE.fullmatch(tag):
            stem = base
        else:
            break
    return stem.casefold()


def find_batch_pairs(
    directory: Path, recursive: bool = False
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, str]]]:
    """Pair SRTs with one media file in the same directory, never by order."""
    files = directory.rglob("*") if recursive else directory.glob("*")
    media_by_key: dict[tuple[Path, str], list[Path]] = {}
    subtitles: list[Path] = []
    for path in files:
        if not path.is_file():
            continue
        suffix = path.suffix.casefold()
        if suffix in MEDIA_EXTENSIONS:
            media_by_key.setdefault((path.parent, path.stem.casefold()), []).append(path)
        elif suffix in SUBTITLE_EXTENSIONS:
            subtitles.append(path)
    pairs: list[tuple[Path, Path]] = []
    skipped: list[tuple[Path, str]] = []
    for subtitle in sorted(subtitles):
        candidates = media_by_key.get(
            (subtitle.parent, subtitle_media_stem(subtitle)), []
        )
        if len(candidates) == 1:
            pairs.append((candidates[0], subtitle))
        elif not candidates:
            skipped.append((subtitle, "no same-directory media file with a matching basename"))
        else:
            names = ", ".join(path.name for path in sorted(candidates))
            skipped.append((subtitle, f"ambiguous media files: {names}"))
    return pairs, skipped


def batch_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cuesync batch",
        description="Synchronize unambiguously paired SRT files in a directory.",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="transactionally replace each source subtitle after validation",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="list pairs without changing files")
    parser.add_argument("--audio-stream", type=int)
    parser.add_argument("--audio-language")
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--language", default="en")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--review-dir", type=Path)
    args = parser.parse_args(argv)
    if not args.directory.is_dir():
        parser.error(f"directory does not exist: {args.directory}")
    if not args.in_place and not args.dry_run:
        parser.error("batch runs require --in-place, or use --dry-run")

    pairs, skipped = find_batch_pairs(args.directory, args.recursive)
    for media, subtitle in pairs:
        print(f"PAIR  {media}  <->  {subtitle}")
    for subtitle, reason in skipped:
        print(f"SKIP  {subtitle}: {reason}", file=sys.stderr)
    if args.dry_run:
        print(f"Dry run: {len(pairs)} pair(s), {len(skipped)} skipped.")
        return 2 if skipped else 0
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
    if args.review_dir:
        args.review_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for index, (media, subtitle) in enumerate(pairs, 1):
        print(f"\n[{index}/{len(pairs)}] {subtitle.name}", flush=True)
        forwarded = [
            str(media), str(subtitle), "--in-place",
            "--model", args.model,
            "--device", args.device,
            "--language", args.language,
            "--compute-type", args.compute_type,
            "--threads", str(args.threads),
        ]
        if args.audio_stream is not None:
            forwarded.extend(["--audio-stream", str(args.audio_stream)])
        if args.audio_language:
            forwarded.extend(["--audio-language", args.audio_language])
        if args.model_dir:
            forwarded.extend(["--model-dir", str(args.model_dir)])
        if args.no_vad:
            forwarded.append("--no-vad")
        forwarded.extend(["--vad-threshold", str(args.vad_threshold)])
        if args.report_dir:
            forwarded.extend(["--report", str(args.report_dir / f"{subtitle.name}.cuesync.json")])
        if args.review_dir:
            forwarded.extend(["--review", str(args.review_dir / f"{subtitle.name}.cuesync.html")])
        try:
            if sync_main(forwarded) != 0:
                failures += 1
        except Exception as error:
            failures += 1
            print(f"FAILED {subtitle}: {error}", file=sys.stderr)
    print(
        f"Batch complete: {len(pairs) - failures}/{len(pairs)} synchronized; "
        f"{failures} failed; {len(skipped)} skipped."
    )
    return 2 if failures or skipped else 0


def preflight(
    media: Path,
    subtitle: Path | None = None,
    audio_stream: int | None = None,
    audio_language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
) -> tuple[bool, list[str]]:
    """Run read-only dependency, media, subtitle, and inference checks."""
    messages: list[str] = []
    ok = True
    for command in ("ffprobe", "ffmpeg"):
        if shutil.which(command):
            messages.append(f"OK   {command} is available")
        else:
            ok = False
            messages.append(f"FAIL {command} is not on PATH")
    if not media.is_file():
        return False, [*messages, f"FAIL media file does not exist: {media}"]
    if shutil.which("ffprobe"):
        try:
            duration, streams = audio_streams(media)
            selected = choose_audio_stream(streams, audio_stream, audio_language)
            messages.append(f"OK   media duration: {duration:.3f}s")
            for stream in streams:
                marker = " selected" if stream == selected else ""
                messages.append(
                    f"INFO audio {stream.ordinal}: index={stream.index}, "
                    f"language={stream.language or 'und'}, channels={stream.channels or '?'}, "
                    f"layout={stream.channel_layout or 'unknown'}, "
                    f"title={stream.title or 'untitled'}{marker}"
                )
        except (ValueError, subprocess.SubprocessError, json.JSONDecodeError) as error:
            ok = False
            messages.append(f"FAIL cannot inspect media audio: {error}")
    if subtitle:
        if not subtitle.is_file():
            ok = False
            messages.append(f"FAIL subtitle file does not exist: {subtitle}")
        else:
            try:
                document = parse_subtitle(subtitle)
                words = subtitle_word_stream(document.cues)
                eligible = dialogue_cue_indices(document.cues)
                excluded = len(document.cues) - len(eligible)
                messages.append(
                    f"OK   {document.format.upper()} subtitle: {len(document.cues)} cues, "
                    f"{len(eligible)} dialogue cues, {excluded} excluded cues, "
                    f"{len(words)} alignable words"
                )
            except (UnicodeDecodeError, ValueError) as error:
                ok = False
                messages.append(f"FAIL cannot parse subtitle: {error}")
    if device not in {"cpu", "cuda"}:
        ok = False
        messages.append(f"FAIL unsupported device {device!r}; use cpu or cuda")
    else:
        try:
            import ctranslate2

            supported = set(ctranslate2.get_supported_compute_types(device))
            if compute_type not in supported:
                ok = False
                messages.append(
                    f"FAIL compute type {compute_type!r} is not supported on {device}; "
                    f"available: {', '.join(sorted(supported))}"
                )
            elif device == "cuda" and ctranslate2.get_cuda_device_count() < 1:
                ok = False
                messages.append("FAIL device cuda was requested but no CUDA device is available")
            else:
                messages.append(f"OK   {device} supports compute type {compute_type}")
        except ImportError:
            ok = False
            messages.append("FAIL CTranslate2 is not installed; install CueSync dependencies")
        except Exception as error:
            ok = False
            messages.append(f"FAIL cannot verify {device} inference support: {error}")
    return ok, messages


def inspect_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cuesync inspect",
        description="Read-only media and subtitle compatibility checks.",
    )
    parser.add_argument("media", type=Path)
    parser.add_argument("subtitle", type=Path, nargs="?")
    parser.add_argument("--audio-stream", type=int)
    parser.add_argument("--audio-language")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    args = parser.parse_args(argv)
    ok, messages = preflight(
        args.media,
        args.subtitle,
        args.audio_stream,
        args.audio_language,
        args.device,
        args.compute_type,
    )
    print("CueSync preflight: " + ("PASS" if ok else "FAIL"))
    for message in messages:
        print(message)
    return 0 if ok else 2


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "batch":
        return batch_main(argv[1:])
    if argv and argv[0] == "inspect":
        return inspect_main(argv[1:])
    return sync_main(argv)
