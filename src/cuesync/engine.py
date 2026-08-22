"""Backward-compatible public facade for CueSync.

Implementation lives in focused alignment, media, timing, reporting, and CLI
modules. Imports from ``cuesync.engine`` remain supported.
"""

from .alignment import (
    cue_alignment_exclusion_reason,
    dialogue_cue_indices,
    local_align,
    normalize_tokens,
    parse_srt,
    subtitle_word_stream,
)
from .cli import find_batch_pairs, main, preflight
from .media import (
    adjust_probe_to_speech,
    adjust_probes_to_speech,
    choose_audio_stream,
    default_sample_starts,
    detect_speech_intervals,
    speech_seconds_in_window,
)
from .reporting import render_review_html, reusable_anchors
from .timing import (
    edge_cues_are_covered,
    find_discontinuities,
    fit_piecewise_model,
    fit_timing_model,
    install_in_place,
    propose_auto_probes,
    render_document,
    render_piecewise_srt,
    render_srt,
    sampling_is_dense_enough,
    validate_candidate_text,
)

__all__ = [
    "adjust_probe_to_speech",
    "adjust_probes_to_speech",
    "choose_audio_stream",
    "cue_alignment_exclusion_reason",
    "default_sample_starts",
    "detect_speech_intervals",
    "dialogue_cue_indices",
    "edge_cues_are_covered",
    "find_batch_pairs",
    "find_discontinuities",
    "fit_piecewise_model",
    "fit_timing_model",
    "install_in_place",
    "local_align",
    "main",
    "normalize_tokens",
    "parse_srt",
    "preflight",
    "propose_auto_probes",
    "render_piecewise_srt",
    "render_document",
    "render_review_html",
    "render_srt",
    "reusable_anchors",
    "sampling_is_dense_enough",
    "speech_seconds_in_window",
    "subtitle_word_stream",
    "validate_candidate_text",
]
