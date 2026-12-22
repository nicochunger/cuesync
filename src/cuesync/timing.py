"""Timing-model estimation, discontinuity detection, and subtitle writing."""

from __future__ import annotations

import bisect
import hashlib
import math
import os
import shutil
import statistics
import tempfile
import time
from pathlib import Path
from typing import Sequence

from .alignment import anchor_text_match_is_usable, format_time
from .media import default_sample_starts
from .models import (
    Anchor, Cue, CueObservation, Discontinuity, PiecewiseModel,
    PiecewiseSegment, SubtitleDocument, TimingModel,
)
from .subtitles import parse_subtitle, render_subtitle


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


def _robust_affine_fit(
    points: Sequence[tuple[float, float]], max_abs_slope: float = 0.05
) -> tuple[float, float, list[float], float]:
    """Theil-Sen-like robust line fit: offset = intercept + slope * time."""
    if not points:
        return 0.0, 0.0, [], math.inf
    n = len(points)
    if n > 64:
        # Subsample evenly so long segments stay bounded instead of O(n^2).
        step = max(1, n // 48)
        sample_points = points[::step]
        if sample_points[-1] != points[-1]:
            sample_points = [*sample_points, points[-1]]
    else:
        sample_points = points
    slopes = [
        (right_offset - left_offset) / (right_time - left_time)
        for left_index, (left_time, left_offset) in enumerate(sample_points)
        for right_time, right_offset in sample_points[left_index + 1 :]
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
            split_start = start + min_observations
            split_end = end - min_observations + 1
            split_span = split_end - split_start

            def evaluate_split(split: int) -> tuple[float, int, int] | None:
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
                    return None
                gain = parent_cost - left_cost - right_cost
                if gain >= min_split_gain:
                    return (gain, range_index, split)
                return None

            if split_span > 24:
                step = 4
                coarse_best: tuple[float, int, int] | None = None
                for split in range(split_start, split_end, step):
                    candidate = evaluate_split(split)
                    if candidate is not None and (
                        coarse_best is None or candidate[0] > coarse_best[0]
                    ):
                        coarse_best = candidate
                if coarse_best is not None:
                    center = coarse_best[2]
                    if best is None or coarse_best[0] > best[0]:
                        best = coarse_best
                    for split in range(
                        max(split_start, center - step + 1),
                        min(split_end, center + step),
                    ):
                        if (split - split_start) % step == 0:
                            continue
                        candidate = evaluate_split(split)
                        if candidate is not None and (
                            best is None or candidate[0] > best[0]
                        ):
                            best = candidate
            else:
                for split in range(split_start, split_end):
                    candidate = evaluate_split(split)
                    if candidate is not None and (best is None or candidate[0] > best[0]):
                        best = candidate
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
            staged_digest = hashlib.sha256(staging.read_bytes()).digest()
            os.replace(staging, subtitle)
            if hashlib.sha256(subtitle.read_bytes()).digest() != staged_digest:
                raise ValueError("installed subtitle does not match validated staging file")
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


def render_document(
    document: SubtitleDocument, model: TimingModel,
    inherited: dict[int, CueObservation] | None = None,
) -> str:
    if not model.safe:
        raise ValueError("Cannot render an unsafe timing model")
    times = [
        (cue.start + inherited[index].offset, cue.end + inherited[index].offset)
        if inherited and index in inherited else
        (cue.start * model.scale + model.intercept, cue.end * model.scale + model.intercept)
        for index, cue in enumerate(document.cues)
    ]
    for cue, (start, end) in zip(document.cues, times):
        if start < 0 or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
    return render_subtitle(document, times)


def render_piecewise_document(
    document: SubtitleDocument, model: PiecewiseModel,
    inherited: dict[int, CueObservation] | None = None,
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
        if inherited and cue_index in inherited:
            offset = inherited[cue_index].offset
            start, end = cue.start + offset, cue.end + offset
        if start < 0 or end <= start:
            raise ValueError(f"Invalid transformed timing for cue {cue.number}")
        if previous_end >= 0 and start < previous_end - 2.0:
            raise ValueError(f"Piecewise shift creates a large overlap at cue {cue.number}")
        previous_end = end
        times.append((start, end))
    return render_subtitle(document, times)


def _covered_cue_indices(anchors: Sequence[Anchor]) -> list[int]:
    return sorted(
        {
            observation.cue_index
            for anchor in anchors
            if anchor.accepted and anchor_text_match_is_usable(anchor)
            for observation in anchor.cue_observations
        }
    )


def inherited_cue_corrections(
    anchors: Sequence[Anchor], cues: Sequence[Cue],
) -> dict[int, CueObservation]:
    """Use nearest reliable dialogue timing inside failed transcription windows.

    Rejected probes identify attempted sections, but supply no timing evidence.
    Directly matched cues keep the fitted model. Unmatched cues inside a failed
    window inherit a constant offset from their nearest accepted observation.
    """
    observations = [
        observation for anchor in anchors
        if anchor.accepted and anchor_text_match_is_usable(anchor)
        for observation in anchor.cue_observations
        if abs(observation.offset - anchor.offset) <= max(0.75, 3 * anchor.offset_mad)
    ]
    if not observations or not cues:
        return {}
    grouped: dict[int, list[CueObservation]] = {}
    for item in observations:
        grouped.setdefault(item.cue_index, []).append(item)
    references = []
    for index in sorted(grouped):
        cue = cues[index]
        offset = statistics.median(item.offset for item in grouped[index])
        references.append(CueObservation(index, cue.number, cue.start, cue.start + offset, offset))
    references.sort(key=lambda item: (item.subtitle_start, item.cue_index))
    ref_times = [item.subtitle_start for item in references]
    observed = set(grouped)
    failed = [anchor for anchor in anchors if not anchor.accepted]
    inherited = {}
    for index, cue in enumerate(cues):
        if index in observed:
            continue
        pos = bisect.bisect_left(ref_times, cue.start)
        candidates: list[CueObservation] = []
        if pos > 0:
            candidates.append(references[pos - 1])
        if pos < len(references):
            candidates.append(references[pos])
        nearest = min(
            candidates,
            key=lambda item: (abs(item.subtitle_start - cue.start), item.cue_index),
        )
        audio_time = cue.start + nearest.offset
        if any(anchor.sample_start <= audio_time <= anchor.sample_end for anchor in failed):
            inherited[index] = nearest
    return inherited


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

    def add_gap_probes(left: float, right: float) -> None:
        """Bisect remaining subwindows when a gap's midpoint already failed."""
        score = 200.0 + (right - left) / max_gap
        midpoint = (left + right) / 2 - window / 2
        if not any(abs(midpoint - start) < window * 0.35 for start in existing_starts):
            candidates.append((score, midpoint))
            return
        tried_centers = sorted({
            (anchor.sample_start + anchor.sample_end) / 2 for anchor in anchors
            if left < (anchor.sample_start + anchor.sample_end) / 2 < right
        })
        boundaries = [left, *tried_centers, right]
        for lower, upper in zip(boundaries, boundaries[1:]):
            if upper - lower > window * 0.7:
                candidates.append((score + (upper - lower) / (right - left),
                                   (lower + upper) / 2 - window / 2))

    if centers:
        if centers[0] > max_gap:
            add_gap_probes(0.0, centers[0])
        for left, right in zip(centers, centers[1:]):
            gap = right - left
            if gap > max_gap:
                add_gap_probes(left, right)
        if duration - centers[-1] > max_gap:
            add_gap_probes(centers[-1], duration)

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
