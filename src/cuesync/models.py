"""Domain models shared by the synchronization engine and its callers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Cue:
    number: str
    start: float
    end: float
    suffix: str
    lines: list[str]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioStream:
    """An audio stream addressable by its zero-based audio-stream ordinal."""

    ordinal: int
    index: int
    language: str | None
    title: str | None
    channels: int | None
    channel_layout: str
    is_default: bool


@dataclass(frozen=True)
class SpeechInterval:
    start: float
    end: float


@dataclass
class SubtitleDocument:
    """A subtitle format plus the data needed to preserve its non-timing text."""

    format: str
    cues: list[Cue]
    template_lines: list[str]
    cue_records: list[object]
    signatures: list[str]
    document_signature: str = ""


@dataclass
class SubtitleWord:
    token: str
    cue_index: int
    position: int
    cue_word_count: int
    nominal_time: float


@dataclass
class TranscriptWord:
    token: str
    start: float
    end: float
    probability: float | None = None


@dataclass
class CueObservation:
    cue_index: int
    cue_number: str
    subtitle_start: float
    audio_start: float
    offset: float


@dataclass
class LocalMatch:
    score: float
    second_score: float
    pairs: list[tuple[int, int]]
    exact_matches: int
    fuzzy_matches: int
    longest_exact_run: int
    query_coverage: float
    reference_start: int
    reference_end: int

    @property
    def uniqueness(self) -> float:
        return self.score / max(1.0, self.second_score)


@dataclass
class Anchor:
    sample_start: float
    sample_end: float
    subtitle_time: float
    offset: float
    offset_mad: float
    matched_cues: int
    exact_matches: int
    fuzzy_matches: int
    query_coverage: float
    longest_exact_run: int
    uniqueness: float
    first_cue: str
    last_cue: str
    transcript: str
    accepted: bool
    rejection_reason: str | None = None
    cue_observations: list[CueObservation] = field(default_factory=list)


@dataclass
class TimingModel:
    kind: str
    safe: bool
    intercept: float
    slope: float
    scale: float
    max_residual: float
    median_residual: float
    reason: str


@dataclass
class Discontinuity:
    left_sample_center: float
    right_sample_center: float
    left_offset: float
    right_offset: float
    offset_jump: float
    left_last_cue: str
    right_first_cue: str
    recommended_sample_start: float


@dataclass
class PiecewiseSegment:
    start_cue_index: int
    end_cue_index: int
    offset: float
    observations: int
    median_residual: float
    p90_residual: float
    slope: float = 0.0
    scale: float = 1.0


@dataclass
class PiecewiseModel:
    kind: str
    safe: bool
    segments: list[PiecewiseSegment]
    max_boundary_gap_cues: int
    reason: str
