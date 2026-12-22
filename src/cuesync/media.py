"""Media inspection, audio extraction, and voice-activity sampling."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Sequence

from .errors import DependencyError, MediaError
from .models import AudioStream, SpeechInterval


LANGUAGE_ALIASES = {
    "eng": "en", "deu": "de", "ger": "de", "fra": "fr", "fre": "fr",
    "spa": "es", "ita": "it", "por": "pt", "nld": "nl", "dut": "nl",
    "rus": "ru", "jpn": "ja", "kor": "ko", "zho": "zh", "chi": "zh",
    "ara": "ar", "hin": "hi", "pol": "pl", "tur": "tr", "swe": "sv",
    "nor": "no", "dan": "da", "fin": "fi", "ces": "cs", "cze": "cs",
    "hun": "hu", "ron": "ro", "rum": "ro", "ukr": "uk", "heb": "he",
}


def _run_media_command(
    command: Sequence[str], *, text: bool = False
) -> subprocess.CompletedProcess:
    """Run FFmpeg tooling and turn shell failures into actionable errors."""
    executable = command[0]
    try:
        return subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=text,
        )
    except FileNotFoundError as error:
        raise DependencyError(
            f"{executable} was not found; install FFmpeg and ensure it is on PATH"
        ) from error
    except subprocess.CalledProcessError as error:
        stderr = error.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        detail = (stderr or "").strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        raise MediaError(f"{executable} failed{suffix}") from error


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
    result = _run_media_command(command, text=True)
    try:
        data = json.loads(result.stdout)
        duration = float(data["format"]["duration"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise MediaError("ffprobe returned incomplete or invalid media metadata") from error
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


def _audio_extract_command(
    media: Path, start: float, window: float, stream: AudioStream
) -> list[str]:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(media),
        "-t",
        f"{window:.3f}",
        "-vn",
        "-sn",
        "-dn",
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
    return command


def extract_audio_window(
    media: Path, output: Path, start: float, window: float, stream: AudioStream
) -> None:
    command = _audio_extract_command(media, start, window, stream)
    command.extend(["-ar", "16000", "-c:a", "pcm_s16le", "-y", str(output)])
    _run_media_command(command)


def extract_audio_pcm(
    media: Path,
    start: float,
    window: float,
    stream: AudioStream,
    sample_rate: int = 16000,
):
    """Decode an audio window directly to a mono float32 NumPy array."""
    try:
        import numpy as np
    except ImportError as error:
        raise DependencyError(
            "numpy is unavailable; reinstall CueSync dependencies"
        ) from error
    command = _audio_extract_command(media, start, window, stream)
    command.extend(
        ["-ar", str(sample_rate), "-c:a", "pcm_f32le", "-f", "f32le", "-"]
    )
    result = _run_media_command(command)
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if not len(audio):
        raise ValueError(f"selected audio stream decoded no samples at {start:.1f}s")
    return audio


def _merge_ranges(
    ranges: Sequence[tuple[float, float]], duration: float
) -> list[tuple[float, float]]:
    clamped = sorted(
        (max(0.0, start), min(duration, end))
        for start, end in ranges
        if min(duration, end) > max(0.0, start)
    )
    if not clamped:
        return []
    merged = [clamped[0]]
    for start, end in clamped[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if end > prev_end:
                merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def detect_speech_intervals_in_ranges(
    media: Path,
    stream: AudioStream,
    ranges: Sequence[tuple[float, float]],
    threshold: float = 0.5,
    duration: float | None = None,
    sample_rate: int = 16000,
) -> tuple[list[SpeechInterval], list[tuple[float, float, object]]]:
    """Run Silero VAD only on the requested time ranges and return cached PCM."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    try:
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as error:
        raise DependencyError(
            "voice activity detection dependencies are unavailable; reinstall CueSync"
        ) from error

    if duration is None:
        duration, _ = audio_streams(media)
    merged = _merge_ranges(ranges, duration)
    vad_options = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=250,
        min_silence_duration_ms=500,
        speech_pad_ms=200,
    )
    intervals: list[SpeechInterval] = []
    cached_buffers: list[tuple[float, float, object]] = []
    for start, end in merged:
        length = end - start
        audio = extract_audio_pcm(media, start, length, stream, sample_rate=sample_rate)
        chunks = get_speech_timestamps(
            audio,
            vad_options,
            sampling_rate=sample_rate,
        )
        intervals.extend(
            SpeechInterval(
                start + chunk["start"] / sample_rate,
                start + chunk["end"] / sample_rate,
            )
            for chunk in chunks
        )
        cached_buffers.append((start, start + len(audio) / sample_rate, audio))
    return intervals, cached_buffers


def slice_cached_audio(
    cached_buffers: Sequence[tuple[float, float, object]],
    start: float,
    end: float,
    sample_rate: int = 16000,
):
    """Return a float32 view if [start, end] is fully covered by a cached buffer."""
    for buf_start, buf_end, audio in cached_buffers:
        if buf_start <= start and end <= buf_end + 0.05:
            first = max(0, int(round((start - buf_start) * sample_rate)))
            last = min(len(audio), int(round((end - buf_start) * sample_rate)))
            if last > first:
                return audio[first:last]
    return None


def detect_speech_intervals(
    media: Path,
    stream: AudioStream,
    threshold: float = 0.5,
    duration: float | None = None,
    sample_rate: int = 16000,
    chunk_seconds: float = 1800.0,
) -> list[SpeechInterval]:
    """Map speech with bounded-memory chunks using faster-whisper's Silero VAD."""
    if duration is None:
        duration, _ = audio_streams(media)
    ranges: list[tuple[float, float]] = []
    offset = 0.0
    while offset < duration:
        length = min(chunk_seconds, duration - offset)
        ranges.append((offset, offset + length))
        offset += length
    intervals, _ = detect_speech_intervals_in_ranges(
        media,
        stream,
        ranges,
        threshold=threshold,
        duration=duration,
        sample_rate=sample_rate,
    )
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
