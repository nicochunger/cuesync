"""Command-line workflows for single files, batches, and preflight checks."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from .errors import CueSyncError
from .alignment import (
    build_trigram_index, clean_caption_text, cue_alignment_exclusion_reason,
    dialogue_cue_indices, local_align, make_anchor, normalize_tokens,
    subtitle_word_stream, whisper_words,
)
from .media import (
    adjust_probes_to_speech, audio_streams, choose_audio_stream,
    default_sample_starts, detect_speech_intervals_in_ranges,
    extract_audio_pcm, probe_media, slice_cached_audio,
)
from .models import Anchor, CueObservation, SpeechInterval, SubtitleWord
from .reporting import (
    parse_sample_starts, print_anchor, report_payload, render_review_html,
    reusable_anchors,
)
from .subtitles import parse_subtitle
from .timing import (
    edge_cues_are_covered, find_discontinuities, fit_piecewise_model,
    fit_timing_model, install_in_place, propose_auto_probes, render_document,
    render_piecewise_document, sampling_is_dense_enough, inherited_cue_corrections,
)
from .transcription import Transcriber, load_transcriber


MEDIA_EXTENSIONS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm", ".ts", ".mpg", ".mpeg"}
SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa"}
SUBTITLE_TAGS = {"default", "forced", "sdh", "cc", "hi"}
LANGUAGE_TAG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2})?$", re.IGNORECASE)


def sync_main(
    argv: Sequence[str] | None = None,
    *,
    transcriber: Transcriber | None = None,
) -> int:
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
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="faster-whisper beam size for initial probe pass (default: 1, retries rejected probes with 5)",
    )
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
    eligible_cues: list[int] = []
    exclusion_counts: dict[str, int] = {}
    subtitle_words: list[SubtitleWord] = []
    for cue_index, cue in enumerate(cues):
        reason = cue_alignment_exclusion_reason(cue)
        if reason is not None:
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
            continue
        eligible_cues.append(cue_index)
        tokens = normalize_tokens(clean_caption_text(cue.lines))
        count = len(tokens)
        for position, token in enumerate(tokens):
            fraction = position / max(1, count)
            subtitle_words.append(
                SubtitleWord(
                    token=token,
                    cue_index=cue_index,
                    position=position,
                    cue_word_count=count,
                    nominal_time=cue.start + fraction * (cue.end - cue.start),
                )
            )
    if not subtitle_words:
        raise ValueError("Subtitle contains no alignable words")
    print(
        f"Dialogue filter: {len(eligible_cues)}/{len(cues)} cues eligible for alignment; "
        f"{len(cues) - len(eligible_cues)} excluded.",
        flush=True,
    )
    subtitle_tokens = [word.token for word in subtitle_words]
    reference_index = build_trigram_index(subtitle_tokens)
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

    def coverage_with_inheritance() -> tuple[bool, dict[int, CueObservation]]:
        start, end = edge_cues_are_covered(
            anchors, len(cues), eligible_cue_indices=eligible_cues
        )
        inherited = inherited_cue_corrections(anchors, cues)
        start = start or bool(eligible_cues) and all(index in inherited for index in eligible_cues[:6])
        end = end or bool(eligible_cues) and all(index in inherited for index in eligible_cues[-6:])
        temporal = sampling_is_dense_enough(anchors, duration, args.max_sample_gap)
        return temporal and start and end, inherited

    starts = parse_sample_starts(args.sample_at)
    if not starts and anchors:
        cached_timing_model = fit_timing_model(
            anchors, residual_limit=args.residual_limit
        )
        cached_piecewise_model = fit_piecewise_model(anchors, len(cues))
        cached_dense, _ = coverage_with_inheritance()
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
    cached_vad_audio: list[tuple[float, float, object]] = []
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
            limit = max(0.0, duration - args.window)
            vad_ranges = [
                (start - args.window, start + 2 * args.window)
                for start in starts
                if not (abs(start) < 0.001 or abs(start - limit) < 0.001)
            ]
            if vad_ranges:
                speech_intervals, cached_vad_audio = detect_speech_intervals_in_ranges(
                    args.media,
                    selected_audio,
                    vad_ranges,
                    args.vad_threshold,
                    duration=duration,
                )
            else:
                speech_intervals = []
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

    if starts and transcriber is None:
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
            beam_size=args.beam_size,
        )
    elif not starts and anchors:
        print("No new probes needed; using all reusable anchors.", flush=True)

    initial_new_samples = len(starts)
    automatic_probes = 0
    pending_starts = starts
    def load_probe_audio(start: float, end: float):
        cached = slice_cached_audio(cached_vad_audio, start, end)
        if cached is not None:
            return cached
        return extract_audio_pcm(args.media, start, end - start, selected_audio)

    with ThreadPoolExecutor(max_workers=2) as extractor:
        processed_new = 0
        while pending_starts:
            round_starts = pending_starts
            pending_starts = []
            round_windows = [
                (start, min(duration, start + args.window)) for start in round_starts
            ]
            round_futures = [
                extractor.submit(load_probe_audio, start, end)
                for start, end in round_windows
            ]
            round_audios = [future.result() for future in round_futures]
            for start, end in round_windows:
                processed_new += 1
                print(
                    f"[probe {processed_new}] extracting and transcribing "
                    f"{start:.2f}-{end:.2f}s...",
                    flush=True,
                )
            transcribe_batch = getattr(transcriber, "transcribe_batch", None)
            if transcribe_batch is not None and len(round_audios) > 1:
                round_results = transcribe_batch(round_audios)
            else:
                round_results = [transcriber.transcribe(audio) for audio in round_audios]
            retry_candidates: list[tuple[int, float, float, object, Anchor]] = []
            round_anchors: list[Anchor] = []
            for idx, ((start, end), audio, result) in enumerate(
                zip(round_windows, round_audios, round_results)
            ):
                transcribed_words = whisper_words(result, start)
                match = local_align(
                    [word.token for word in transcribed_words],
                    subtitle_tokens,
                    reference_index=reference_index,
                    min_exact_matches=args.min_exact_matches,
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
                round_anchors.append(anchor)
                if not anchor.accepted and args.beam_size < 5:
                    retry_candidates.append((idx, start, end, audio, anchor))
            if retry_candidates:
                retry_audios = [item[3] for item in retry_candidates]
                if transcribe_batch is not None and len(retry_audios) > 1:
                    retry_results = transcribe_batch(retry_audios, beam_size=5)
                else:
                    retry_results = [
                        transcriber.transcribe(audio, beam_size=5)
                        for audio in retry_audios
                    ]
                for (idx, start, end, _, anchor), retry_result in zip(
                    retry_candidates, retry_results
                ):
                    retry_words = whisper_words(retry_result, start)
                    retry_match = local_align(
                        [word.token for word in retry_words],
                        subtitle_tokens,
                        reference_index=reference_index,
                        min_exact_matches=args.min_exact_matches,
                    )
                    retry_anchor = make_anchor(
                        start,
                        end,
                        retry_words,
                        subtitle_words,
                        cues,
                        retry_match,
                        retry_result.get("text", ""),
                        args.lead_ms / 1000,
                        args.min_exact_matches,
                        args.min_coverage,
                        args.max_offset_mad,
                    )
                    if retry_anchor.accepted or retry_anchor.exact_matches > anchor.exact_matches:
                        round_anchors[idx] = retry_anchor
            for anchor in round_anchors:
                anchors.append(anchor)
                print_anchor(anchor)

            anchors.sort(key=lambda anchor: anchor.sample_start)
            timing_model = fit_timing_model(
                anchors, residual_limit=args.residual_limit
            )
            piecewise_model = fit_piecewise_model(anchors, len(cues))
            dense, inherited = coverage_with_inheritance()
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
            if not args.no_vad and proposals and start_covered and end_covered:
                batch_targets = proposals[: min(6, remaining)]
                radius = args.window * 0.25
                limit = max(0.0, duration - args.window)
                uncovered_ranges = [
                    (start - radius, start + args.window + radius)
                    for start in batch_targets
                    if not (abs(start) < 0.001 or abs(start - limit) < 0.001)
                    and slice_cached_audio(
                        cached_vad_audio,
                        max(0.0, start - radius),
                        min(duration, start + args.window + radius),
                    )
                    is None
                ]
                if uncovered_ranges:
                    try:
                        extra_intervals, extra_audio = detect_speech_intervals_in_ranges(
                            args.media,
                            selected_audio,
                            uncovered_ranges,
                            args.vad_threshold,
                            duration=duration,
                        )
                        speech_intervals.extend(extra_intervals)
                        cached_vad_audio.extend(extra_audio)
                    except Exception:
                        pass
                if speech_intervals:
                    proposals = adjust_probes_to_speech(
                        proposals,
                        speech_intervals,
                        duration,
                        args.window,
                        search_radius=radius,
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
            pending_starts = proposals[: min(6, remaining)]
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
    dense, inherited = coverage_with_inheritance()

    candidate_text: str | None = None
    candidate_kind: str | None = None
    if dense:
        try:
            if piecewise_model.safe and len(piecewise_model.segments) > 1:
                candidate_text = render_piecewise_document(document, piecewise_model, inherited)
                candidate_kind = "piecewise"
            elif timing_model.safe:
                candidate_text = render_document(document, timing_model, inherited)
                candidate_kind = timing_model.kind
            elif piecewise_model.safe:
                candidate_text = render_piecewise_document(document, piecewise_model, inherited)
                candidate_kind = piecewise_model.kind
        except ValueError as error:
            piecewise_model.safe = False
            piecewise_model.reason = f"render validation failed: {error}"
    if args.report or args.review:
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
            inherited,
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
    if inherited:
        print(
            f"Transcription fallback: {len(inherited)} unmatched cues inherit "
            "offsets from their nearest reliable dialogue cues.",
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
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="faster-whisper beam size for initial probe pass (default: 1, retries rejected probes with 5)",
    )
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
    shared_transcriber = None
    if pairs:
        batch_language = None if args.language.lower() == "auto" else args.language
        print(
            f"Loading {args.model} via faster-whisper on {args.device} "
            f"({args.compute_type})...",
            flush=True,
        )
        shared_transcriber = load_transcriber(
            args.model,
            args.model_dir,
            args.threads,
            args.compute_type,
            args.device,
            batch_language,
            beam_size=args.beam_size,
        )
    for index, (media, subtitle) in enumerate(pairs, 1):
        print(f"\n[{index}/{len(pairs)}] {subtitle.name}", flush=True)
        forwarded = [
            str(media), str(subtitle), "--in-place",
            "--model", args.model,
            "--device", args.device,
            "--language", args.language,
            "--compute-type", args.compute_type,
            "--threads", str(args.threads),
            "--beam-size", str(args.beam_size),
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
            if sync_main(forwarded, transcriber=shared_transcriber) != 0:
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
        except (
            CueSyncError,
            ValueError,
            subprocess.SubprocessError,
            json.JSONDecodeError,
        ) as error:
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
    try:
        argv = sys.argv[1:]
        if argv and argv[0] == "batch":
            return batch_main(argv[1:])
        if argv and argv[0] == "inspect":
            return inspect_main(argv[1:])
        return sync_main(argv)
    except KeyboardInterrupt:
        print("CueSync interrupted.", file=sys.stderr)
        return 130
    except CueSyncError as error:
        print(f"CueSync error: {error}", file=sys.stderr)
        return error.exit_code
    except ImportError as error:
        print(f"CueSync error: missing Python dependency: {error}", file=sys.stderr)
        return 3
    except (OSError, UnicodeError, ValueError) as error:
        print(f"CueSync error: {error}", file=sys.stderr)
        return 2
