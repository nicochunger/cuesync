"""ASR backend adapters that return CueSync's canonical Whisper-like result."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Protocol


class Transcriber(Protocol):
    backend: str
    compute_type: str

    def transcribe(self, audio: Path) -> dict: ...


class OpenAIWhisperTranscriber:
    backend = "openai-whisper"
    compute_type = "float32"

    def __init__(self, model_name: str, model_dir: Path, threads: int) -> None:
        import torch
        import whisper

        torch.set_num_threads(threads)
        torch.backends.nnpack.set_flags(False)
        self.model = whisper.load_model(
            model_name,
            device="cpu",
            download_root=str(model_dir),
        )

    def transcribe(self, audio: Path) -> dict:
        return self.model.transcribe(
            str(audio),
            language="en",
            task="transcribe",
            word_timestamps=True,
            fp16=False,
            verbose=False,
            temperature=0,
            beam_size=5,
            condition_on_previous_text=False,
        )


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
    backend = "faster-whisper"

    def __init__(
        self,
        model_name: str,
        model_dir: Path,
        threads: int,
        compute_type: str,
    ) -> None:
        from faster_whisper import WhisperModel

        self.compute_type = compute_type
        self.model = WhisperModel(
            model_name,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=threads,
            num_workers=1,
            download_root=str(model_dir),
        )

    def transcribe(self, audio: Path) -> dict:
        segments, _ = self.model.transcribe(
            str(audio),
            language="en",
            task="transcribe",
            word_timestamps=True,
            temperature=0,
            beam_size=5,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return canonicalize_faster_segments(segments)


def load_transcriber(
    backend: str,
    model_name: str,
    model_dir: Path,
    threads: int,
    compute_type: str,
) -> Transcriber:
    if backend == "openai-whisper":
        return OpenAIWhisperTranscriber(model_name, model_dir, threads)
    if backend == "faster-whisper":
        return FasterWhisperTranscriber(
            model_name, model_dir, threads, compute_type
        )
    raise ValueError(f"Unsupported transcription backend: {backend}")
