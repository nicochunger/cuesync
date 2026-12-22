"""End-to-end fixture using real FFmpeg processes and deterministic ASR words."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from cuesync.cli import sync_main
from cuesync.subtitles import parse_subtitle


FFMPEG_AVAILABLE = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class FixtureTranscriber:
    """Return known words while verifying each real extracted WAV fixture."""

    compute_type = "int8"

    def __init__(self, probe_words: list[list[tuple[str, float]]]) -> None:
        self.probe_words = probe_words
        self.calls = 0

    def transcribe(self, audio: Path | object, *, beam_size: int | None = None) -> dict:
        if isinstance(audio, Path):
            with wave.open(str(audio), "rb") as extracted:
                if extracted.getnchannels() != 1:
                    raise AssertionError("CueSync did not extract mono audio")
                if extracted.getframerate() != 16_000:
                    raise AssertionError("CueSync did not extract 16 kHz audio")
                if extracted.getnframes() < 16_000:
                    raise AssertionError("CueSync extracted an unexpectedly short probe")
        else:
            if getattr(audio, "ndim", 0) != 1:
                raise AssertionError("CueSync did not extract mono PCM audio")
            if len(audio) < 16_000:
                raise AssertionError("CueSync extracted an unexpectedly short probe")

        words = self.probe_words[self.calls]
        self.calls += 1
        return {
            "text": " ".join(token for token, _ in words),
            "segments": [
                {
                    "text": " ".join(token for token, _ in words),
                    "start": words[0][1],
                    "end": words[-1][1] + 0.08,
                    "words": [
                        {
                            "word": token,
                            "start": start,
                            "end": start + 0.06,
                            "probability": 1.0,
                        }
                        for token, start in words
                    ],
                }
            ],
        }


@unittest.skipUnless(FFMPEG_AVAILABLE, "FFmpeg and ffprobe are required")
class FfmpegEndToEndTests(unittest.TestCase):
    def test_real_extraction_produces_synchronized_subtitle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = root / "fixture.mkv"
            subtitle = root / "fixture.en.srt"
            output = root / "fixture.synced.en.srt"

            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=13",
                    "-metadata:s:a:0",
                    "language=eng",
                    "-c:a",
                    "pcm_s16le",
                    "-y",
                    str(media),
                ],
                check=True,
                capture_output=True,
            )

            cue_starts = [
                window_start + relative
                for window_start in (0.0, 4.0, 8.0)
                for relative in (0.7, 1.2, 1.7, 2.2)
            ]
            cue_tokens = [
                (f"word{index:02d}a", f"word{index:02d}b", f"word{index:02d}c")
                for index in range(len(cue_starts))
            ]
            blocks = []
            for index, (start, tokens) in enumerate(
                zip(cue_starts, cue_tokens), start=1
            ):
                end = start + 0.3
                start_timestamp = f"00:00:{start:06.3f}".replace(".", ",")
                end_timestamp = f"00:00:{end:06.3f}".replace(".", ",")
                blocks.append(
                    f"{index}\n{start_timestamp} --> {end_timestamp}\n"
                    + " ".join(tokens)
                )
            subtitle.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

            probe_words: list[list[tuple[str, float]]] = []
            relative_starts = (0.7, 1.2, 1.7, 2.2)
            for probe_index in range(3):
                words: list[tuple[str, float]] = []
                for local_index in range(4):
                    cue_index = probe_index * 4 + local_index
                    relative_audio_start = relative_starts[local_index] + 0.5
                    words.extend(
                        (token, relative_audio_start + token_index * 0.08)
                        for token_index, token in enumerate(cue_tokens[cue_index])
                    )
                probe_words.append(words)
            transcriber = FixtureTranscriber(probe_words)

            with patch("cuesync.cli.load_transcriber", return_value=transcriber):
                status = sync_main(
                    [
                        str(media),
                        str(subtitle),
                        "--output",
                        str(output),
                        "--no-vad",
                        "--window",
                        "4",
                        "--sample-at",
                        "0,4,8",
                        "--max-auto-probes",
                        "0",
                        "--lead-ms",
                        "0",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertEqual(transcriber.calls, 3)
            synced = parse_subtitle(output)
            self.assertEqual(len(synced.cues), len(cue_starts))
            for cue, original_start in zip(synced.cues, cue_starts):
                self.assertAlmostEqual(cue.start, original_start + 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
