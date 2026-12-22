"""ASR backend adapters that return CueSync's canonical Whisper-like result."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Protocol, Sequence

from .errors import DependencyError, ModelError


class Transcriber(Protocol):
    compute_type: str

    def transcribe(self, audio: Path | object, *, beam_size: int | None = None) -> dict: ...


def canonicalize_faster_segments(segments: Iterable[object]) -> dict:
    """Convert faster-whisper objects to the result shape used by CueSync."""
    canonical_segments: list[dict] = []
    transcript_parts: list[str] = []
    for segment in segments:
        text = str(segment.text)
        transcript_parts.append(text.strip())
        canonical_segments.append(
            {
                "text": text,
                "start": float(segment.start),
                "end": float(segment.end),
                "words": [
                    {
                        "word": word.word,
                        "start": float(word.start),
                        "end": float(word.end),
                        "probability": (
                            float(word.probability)
                            if word.probability is not None
                            else None
                        ),
                    }
                    for word in (segment.words or [])
                ],
            }
        )
    return {"text": " ".join(transcript_parts).strip(), "segments": canonical_segments}


class FasterWhisperTranscriber:
    def __init__(
        self,
        model_name: str,
        model_dir: Path | None,
        threads: int,
        compute_type: str,
        device: str,
        language: str | None,
        beam_size: int = 1,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise DependencyError(
                "faster-whisper is not installed; install CueSync with its dependencies"
            ) from error

        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self._batched = None
        model_options = {
            "device": device,
            "compute_type": compute_type,
            "cpu_threads": threads,
            "num_workers": 1,
        }
        if model_dir is not None:
            model_options["download_root"] = str(model_dir)
        try:
            self.model = WhisperModel(model_name, **model_options)
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelError(
                f"could not load speech model {model_name!r}: {error}"
            ) from error

    def transcribe(self, audio: Path | object, *, beam_size: int | None = None) -> dict:
        try:
            source = str(audio) if isinstance(audio, Path) else audio
            segments, _ = self.model.transcribe(
                source,
                language=self.language,
                task="transcribe",
                word_timestamps=True,
                temperature=0,
                beam_size=self.beam_size if beam_size is None else beam_size,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            return canonicalize_faster_segments(segments)
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelError(f"speech transcription failed: {error}") from error

    def transcribe_batch(
        self,
        audios: Sequence[object],
        *,
        beam_size: int | None = None,
        batch_size: int = 8,
        sample_rate: int = 16000,
        max_clip_seconds: float = 29.5,
    ) -> list[dict]:
        """Transcribe multiple float32 mono PCM arrays in one batched pass."""
        if not audios:
            return []
        if len(audios) == 1 and len(audios[0]) <= int(max_clip_seconds * sample_rate):
            return [self.transcribe(audios[0], beam_size=beam_size)]
        try:
            import bisect
            import numpy as np
            from faster_whisper import BatchedInferencePipeline
        except ImportError as error:
            raise DependencyError(
                "faster-whisper batched pipeline dependencies are unavailable"
            ) from error

        if self._batched is None:
            self._batched = BatchedInferencePipeline(model=self.model)

        max_clip_samples = max(1, int(max_clip_seconds * sample_rate))
        pieces: list[object] = []
        clips: list[dict[str, float]] = []
        clip_starts: list[float] = []
        clip_meta: list[tuple[int, float]] = []  # (probe_idx, local_offset_seconds)
        concat_offset = 0.0
        for probe_idx, audio in enumerate(audios):
            total = len(audio)
            if total == 0:
                continue
            pos = 0
            while pos < total:
                end = min(total, pos + max_clip_samples)
                chunk = audio[pos:end]
                duration = len(chunk) / sample_rate
                pieces.append(chunk)
                clips.append({"start": concat_offset, "end": concat_offset + duration})
                clip_starts.append(concat_offset)
                clip_meta.append((probe_idx, pos / sample_rate))
                concat_offset += duration
                pos = end

        if not pieces:
            return [{"text": "", "segments": []} for _ in audios]

        concat_audio = np.concatenate(pieces)
        try:
            segments, _ = self._batched.transcribe(
                concat_audio,
                language=self.language,
                task="transcribe",
                word_timestamps=True,
                temperature=0,
                beam_size=self.beam_size if beam_size is None else beam_size,
                batch_size=min(batch_size, len(clips)),
                clip_timestamps=clips,
                vad_filter=False,
            )
            grouped: list[list[dict]] = [[] for _ in audios]
            text_parts: list[list[str]] = [[] for _ in audios]
            for segment in segments:
                seg_start = float(segment.start)
                seg_end = float(segment.end)
                seg_mid = 0.5 * (seg_start + seg_end)
                clip_idx = max(0, bisect.bisect_right(clip_starts, seg_mid) - 1)
                probe_idx, local_offset = clip_meta[clip_idx]
                shift = local_offset - clip_starts[clip_idx]
                clip_duration = clips[clip_idx]["end"] - clips[clip_idx]["start"]
                text = str(segment.text)
                text_parts[probe_idx].append(text.strip())
                grouped[probe_idx].append(
                    {
                        "text": text,
                        "start": max(local_offset, min(local_offset + clip_duration, seg_start + shift)),
                        "end": max(local_offset, min(local_offset + clip_duration, seg_end + shift)),
                        "words": [
                            {
                                "word": word.word,
                                "start": max(local_offset, min(local_offset + clip_duration, float(word.start) + shift)),
                                "end": max(local_offset, min(local_offset + clip_duration, float(word.end) + shift)),
                                "probability": (
                                    float(word.probability)
                                    if word.probability is not None
                                    else None
                                ),
                            }
                            for word in (segment.words or [])
                        ],
                    }
                )
            return [
                {"text": " ".join(text_parts[i]).strip(), "segments": grouped[i]}
                for i in range(len(audios))
            ]
        except (OSError, RuntimeError, ValueError) as error:
            raise ModelError(f"batched speech transcription failed: {error}") from error


def load_transcriber(
    model_name: str,
    model_dir: Path | None,
    threads: int,
    compute_type: str,
    device: str = "cpu",
    language: str | None = "en",
    beam_size: int = 1,
) -> Transcriber:
    return FasterWhisperTranscriber(
        model_name, model_dir, threads, compute_type, device, language, beam_size
    )
