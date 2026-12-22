"""ASR backend adapters that return CueSync's canonical Whisper-like result."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Protocol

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
