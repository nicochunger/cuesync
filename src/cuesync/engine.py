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
import tempfile
import unicodedata
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from .models import (
    Anchor,
    Cue,
    CueObservation,
    Discontinuity,
    LocalMatch,
    PiecewiseModel,
    PiecewiseSegment,
    SubtitleWord,
    TimingModel,
    TranscriptWord,
)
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
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n+", text.strip())
    cues: list[Cue] = []
    for block_position, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if len(lines) < 3:
            raise ValueError(f"Malformed SRT block {block_position}: fewer than 3 lines")
        match = TIMING_RE.match(lines[1])
        if not match:
            raise ValueError(f"Malformed timing in SRT block {block_position}: {lines[1]!r}")
        cues.append(
            Cue(
                number=lines[0],
                start=parse_time(match.groups()[0:4]),
                end=parse_time(match.groups()[4:8]),
                suffix=match.group(9),
                lines=lines[2:],
            )
        )
    if not cues:
        raise ValueError("Subtitle contains no cues")
    return cues


def clean_caption_text(lines: Sequence[str]) -> str:
    text = " ".join(lines)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\[[^\]]*]", " ", text)
    text = SOUND_PAREN_RE.sub(" ", text)
    return text.replace("*", " ")


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = text.replace("’", "'").replace("‘", "'")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return WORD_RE.findall(text)


def subtitle_word_stream(cues: Sequence[Cue]) -> list[SubtitleWord]:
    words: list[SubtitleWord] = []
    for cue_index, cue in enumerate(cues):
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
    original_cues: Sequence[Cue], candidate_path: Path, media_duration: float
) -> list[Cue]:
    candidate_cues = parse_srt(candidate_path)
    if len(candidate_cues) != len(original_cues):
        raise ValueError("candidate cue count changed")
    original_content = [
        (cue.number, cue.suffix, cue.lines) for cue in original_cues
    ]
    candidate_content = [
        (cue.number, cue.suffix, cue.lines) for cue in candidate_cues
    ]
    if candidate_content != original_content:
        raise ValueError("candidate changed subtitle text or cue identifiers")
    for index, cue in enumerate(candidate_cues):
        if cue.start < 0 or cue.end <= cue.start or cue.end > media_duration + 0.5:
            raise ValueError(f"candidate cue {cue.number} is outside media bounds")
        if index and cue.start < candidate_cues[index - 1].start:
            raise ValueError(f"candidate timing is non-monotonic at cue {cue.number}")
    return candidate_cues


def install_in_place(
    subtitle: Path,
    original_cues: Sequence[Cue],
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
            validate_candidate_text(original_cues, staging, media_duration)
            os.replace(staging, subtitle)
            validate_candidate_text(original_cues, subtitle, media_duration)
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


def probe_media(path: Path) -> tuple[float, str]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channel_layout:format=duration",
        "-of",
        "json",
        str(path),
    ]
    data = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    duration = float(data["format"]["duration"])
    streams = data.get("streams", [])
    layout = streams[0].get("channel_layout", "") if streams else ""
    return duration, layout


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
    media: Path, output: Path, start: float, window: float, channel_layout: str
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
        "0:a:0",
    ]
    has_center = any(marker in channel_layout for marker in ("3.0", "4.0", "5.1", "6.1", "7.1"))
    if has_center:
        command.extend(["-af", "pan=mono|c0=FC"])
    else:
        command.extend(["-ac", "1"])
    command.extend(["-ar", "16000", "-c:a", "pcm_s16le", "-y", str(output)])
    subprocess.run(command, check=True)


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
) -> dict:
    discontinuities = find_discontinuities(
        anchors, window, duration, discontinuity_threshold
    )
    start_edge_covered, end_edge_covered = edge_cues_are_covered(
        anchors, cue_count
    )
    covered_indices = _covered_cue_indices(anchors)
    return {
        "media": str(media),
        "subtitle": str(subtitle),
        "subtitle_sha256": hashlib.sha256(subtitle.read_bytes()).hexdigest(),
        "duration": duration,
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
        "semantic_edge_coverage": {
            "start": start_edge_covered,
            "end": end_edge_covered,
            "first_observed_cue_index": covered_indices[0] if covered_indices else None,
            "last_observed_cue_index": covered_indices[-1] if covered_indices else None,
        },
        "discontinuities": [asdict(item) for item in discontinuities],
    }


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
    anchors: Sequence[Anchor], cue_count: int, tolerance: int = 5
) -> tuple[bool, bool]:
    """Report whether trustworthy matches reach both semantic SRT edges."""
    indices = _covered_cue_indices(anchors)
    if not indices or cue_count <= 0:
        return False, False
    return indices[0] <= tolerance, indices[-1] >= cue_count - 1 - tolerance


def sampling_is_dense_enough(
    anchors: Sequence[Anchor],
    duration: float,
    max_gap: float,
    cue_count: int | None = None,
    edge_cue_tolerance: int = 5,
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
                anchors, cue_count, tolerance=edge_cue_tolerance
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
            anchors, cue_count, tolerance=edge_cue_tolerance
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


def main() -> int:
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
    args = parser.parse_args()

    if not args.media.is_file():
        parser.error(f"media file does not exist: {args.media}")
    if not args.subtitle.is_file():
        parser.error(f"subtitle file does not exist: {args.subtitle}")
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

    cues = parse_srt(args.subtitle)
    subtitle_words = subtitle_word_stream(cues)
    subtitle_tokens = [word.token for word in subtitle_words]
    duration, channel_layout = probe_media(args.media)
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
            anchors, duration, args.max_sample_gap, len(cues)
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
            )[:2]
    if not starts and not anchors:
        starts = default_sample_starts(duration, args.window, args.samples)
    starts = sorted(set(round(max(0.0, min(start, duration - args.window)), 3) for start in starts))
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
                extract_audio_window(args.media, audio_path, start, end - start, channel_layout)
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
                anchors, duration, args.max_sample_gap, len(cues)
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
            )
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
        anchors, duration, args.max_sample_gap, len(cues)
    )

    candidate_text: str | None = None
    candidate_kind: str | None = None
    if dense:
        try:
            if piecewise_model.safe and len(piecewise_model.segments) > 1:
                candidate_text = render_piecewise_srt(cues, piecewise_model)
                candidate_kind = "piecewise"
            elif timing_model.safe:
                candidate_text = render_srt(cues, timing_model)
                candidate_kind = timing_model.kind
            elif piecewise_model.safe:
                candidate_text = render_piecewise_srt(cues, piecewise_model)
                candidate_kind = piecewise_model.kind
        except ValueError as error:
            piecewise_model.safe = False
            piecewise_model.reason = f"render validation failed: {error}"
    payload = report_payload(
        args.media,
        args.subtitle,
        duration,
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
    )
    if args.report:
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Timing model: {timing_model.kind}; safe={timing_model.safe}; "
        f"scale={timing_model.scale:.9f}; intercept={timing_model.intercept:+.3f}s; "
        f"max residual={timing_model.max_residual:.3f}s. {timing_model.reason}",
        flush=True,
    )
    if args.report:
        print(f"Report: {args.report}", flush=True)
    start_edge_covered, end_edge_covered = edge_cues_are_covered(
        anchors, len(cues)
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
            install_in_place(args.subtitle, cues, candidate_text, duration)
            print(f"Installed and post-validated: {args.subtitle}", flush=True)
        else:
            print("Subtitle unchanged: confidence gate rejected the timing model.", flush=True)
            return 2
    return 0
