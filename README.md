# CueSync

CueSync synchronizes existing SRT, WebVTT, ASS, and SSA subtitles to their
matching video or audio.
It samples short sections of the media, transcribes them locally with
faster-whisper, aligns the recognized words to the subtitle text, and adjusts
the cue timestamps.

It can correct a constant offset, gradual timing drift, or separate sections
that need different corrections. CueSync validates every result and refuses to
write it when the evidence is not strong enough. It only retimes existing cues;
it does not add subtitles for dialogue missing from the input SRT.

## Requirements

- Python 3.10 or newer
- FFmpeg and ffprobe available on `PATH`
- Enough free space to download a faster-whisper model on first use

The default configuration uses the English `base.en` model on the CPU with
INT8 inference. Audio and transcription stay on the local machine. Model files
use the standard faster-whisper cache unless `--model-dir` is supplied.

## Installation

Install directly from GitHub:

```bash
python -m pip install "cuesync @ git+https://github.com/nicochunger/cuesync.git"
```

For development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/nicochunger/cuesync.git
cd cuesync
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux and macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Then install CueSync:

```bash
python -m pip install -e .
```

## Usage

Pass the matching media and SRT paths, then choose exactly one destination
mode.

Write a new synchronized subtitle file while leaving the source unchanged:

```bash
cuesync "/path/to/video.mkv" "/path/to/subtitles.srt" \
  --output "/path/to/subtitles.synced.srt"
```

Replace the source subtitle after transactional validation:

```bash
cuesync "/path/to/video.mkv" "/path/to/subtitles.srt" --in-place
```

CueSync preserves the subtitle's original format. For ASS/SSA it keeps script
metadata, styles, dialogue fields, and override tags; for WebVTT it keeps
headers, notes, cue identifiers, and settings. Only cue timing fields change.

### Dialogue-aware alignment

CueSync separates likely spoken dialogue from non-spoken subtitle events before
matching text to the transcription. It conservatively excludes ASS/SSA styles
or effects labeled as signs, songs, lyrics, karaoke, typesetting, titles,
credits, opening, or ending material; equivalent WebVTT classes/settings;
music-note lyrics; and sound-description-only cues.

Excluded cues are never deleted. They remain unchanged in content and receive
the same constant, affine, or piecewise timing correction as their surrounding
region. Only their text is excluded from Whisper matching and semantic edge
coverage. Terminal output, JSON reports, HTML reviews, and `cuesync inspect`
show how many cues were used or excluded and, in JSON reports, why.

### Voice-activity-aware sampling

Before transcription, CueSync uses faster-whisper's bundled Silero VAD to map
likely speech in the selected audio track. Middle probes are moved locally
toward dialogue-rich windows, reducing samples wasted on silence, music, or
long transitions. Literal media-edge probes remain pinned, and adaptive probes
are adjusted only after the first and last dialogue cues have been covered, so
VAD cannot weaken edge validation or boundary refinement.

VAD is enabled by default and adds a short full-audio analysis pass without
transcribing the episode. If it fails, CueSync reports the reason and falls
back to its original deterministic probe positions. It can be disabled or
tuned when needed:

```bash
cuesync video.mkv subtitles.srt --in-place --no-vad
cuesync video.mkv subtitles.srt --in-place --vad-threshold 0.6
```

VAD status, detected speech duration, interval count, and analysis runtime are
included in JSON and HTML reports.

### Check compatibility first

Use the read-only preflight command before a long run, particularly when a
file has multiple audio tracks or came from an unfamiliar source:

```bash
cuesync inspect video.mkv subtitles.ass --audio-language en
```

It verifies that FFmpeg and ffprobe are available, reads the media duration and
audio streams, confirms the selected track, parses the subtitle and counts its
dialogue cues, excluded cues, and alignable words, and checks whether the chosen
device and compute type are supported. It makes no changes to either file.

### Choose the dialogue track

CueSync automatically prefers the media's default audio stream. For a
multi-audio release, select the zero-based audio-stream ordinal explicitly:

```bash
cuesync video.mkv subtitles.srt --in-place --audio-stream 1
```

Or select the default stream tagged with a language. CueSync stops with a
clear error if that language is absent instead of silently using another track:

```bash
cuesync video.mkv subtitles.srt --in-place --audio-language en
```

The selected stream, its FFmpeg index, language tag, and title are printed and
included in reports.

### Review a result

`--review` writes a self-contained HTML page that can be opened locally. It
shows accepted and rejected probes, recognized text, matched cue ranges,
offsets, confidence gates, and any piecewise corrections. It is written even
when CueSync safely rejects a candidate.

```bash
cuesync video.mkv subtitles.srt --output subtitles.synced.srt \
  --review cuesync-review.html
```

### Synchronize a folder

Batch mode pairs each supported subtitle with exactly one same-directory media file by
basename. It recognizes common trailing tags such as `.en`, `.forced`, and
`.sdh`. Ambiguous or unmatched subtitles are skipped and reported; CueSync
never pairs by directory ordering.

Preview the pairs first:

```bash
cuesync batch /path/to/season --dry-run
```

Then run the safe, sequential in-place workflow. Optional reports and reviews
are kept outside the media directory:

```bash
cuesync batch /path/to/season --in-place \
  --audio-language en \
  --report-dir /path/to/cuesync-reports \
  --review-dir /path/to/cuesync-reviews
```

Use `--recursive` to include subdirectories. Batch processing is intentionally
sequential so multiple transcription jobs do not compete for CPU or memory.

On Windows, the same command can use Windows paths:

```powershell
cuesync "D:\Videos\video.mkv" "D:\Videos\subtitles.srt" `
  --output "D:\Videos\subtitles.synced.srt"
```

The first run downloads the selected speech-recognition model. To control
where models are stored, pass a normal directory on your system:

```bash
cuesync video.mkv subtitles.srt --output subtitles.synced.srt \
  --model-dir "/path/to/model-cache"
```

An optional JSON report records the sampled anchors and fitted timing model:

```bash
cuesync video.mkv subtitles.srt --output subtitles.synced.srt \
  --report cuesync-report.json
```

The report can resume a compatible run without retranscribing its saved
samples:

```bash
cuesync video.mkv subtitles.srt --output subtitles.synced.srt \
  --reuse-report cuesync-report.json --report updated-report.json
```

Useful runtime options include:

- `--model MODEL`: faster-whisper model name or local model path; defaults to
  `base.en`.
- `--language CODE`: spoken and subtitle language; defaults to `en`. Use
  `auto` for language detection and select a multilingual model such as
  `--model base`.
- `--device cpu|cuda`: inference device; defaults to `cpu`.
- `--compute-type TYPE`: faster-whisper compute type; defaults to `int8`.
- `--threads N`: CPU inference threads; defaults to `2`.
- `--audio-stream N`: explicit zero-based audio stream ordinal.
- `--audio-language CODE`: require a matching audio language tag.
- `--model-dir DIRECTORY`: optional model download/cache directory.
- `--report FILE`: optional JSON diagnostics report.
- `--review FILE`: optional self-contained HTML diagnostic review.
- `--no-vad`: disable voice-activity-aware probe placement.
- `--vad-threshold VALUE`: set the Silero speech threshold; defaults to `0.5`.

Supported input and output formats are `.srt`, `.vtt`, `.ass`, and `.ssa`.
All retain their original extension and non-timing content.

Run `cuesync --help` for all tuning and sampling options.

## How it works

CueSync initially extracts five 45-second audio windows with FFmpeg. It obtains
word timestamps from faster-whisper, normalizes the transcript and subtitle
words, and uses local sequence alignment with bounded fuzzy matching to locate
each transcript in the full subtitle text.

The timing observations are fitted as a constant shift, an affine correction
for gradual drift, or piecewise affine corrections. Adaptive probes fill gaps
and narrow suspected timing boundaries automatically. The output is accepted
only when coverage reaches the meaningful beginning and end of the subtitle,
the fitted residuals remain within tolerance, boundaries are sufficiently
bracketed, and the result remains monotonic and within the media duration.

If a sampled section cannot be transcribed or aligned reliably (for example,
singing with sparse dialogue), unmatched cues in that failed probe window use
the constant offset of the nearest successfully matched dialogue cue. This
applies to opening, middle, and ending sections. Rejected matches supply no
timing evidence; unsampled sections do not enable this fallback. Reports and
reviews list inherited cues and their reference cues separately from direct
matches. Model safety, temporal coverage, and install validation still apply.

If opening or ending dialogue is absent from the SRT, CueSync walks its probes
inward until it finds the first or last available cues. The missing dialogue
remains unsubtitled, while the available cues can still be aligned correctly.

With `--in-place`, CueSync writes and validates a staging file beside the input,
keeps a rollback copy in the operating system's temporary directory, atomically
replaces the source, validates it again, and removes the temporary files after
success.

## Development

The package uses a `src` layout:

- `src/cuesync/alignment.py` normalizes dialogue and aligns transcript words.
- `src/cuesync/media.py` handles FFprobe, FFmpeg extraction, and speech maps.
- `src/cuesync/timing.py` fits timing models and safely writes subtitles.
- `src/cuesync/reporting.py` produces JSON and HTML diagnostics.
- `src/cuesync/cli.py` implements single-file, batch, and inspect workflows.
- `src/cuesync/engine.py` is a small compatibility facade for older imports.
- `src/cuesync/transcription.py` contains the faster-whisper adapter.
- `src/cuesync/models.py` contains shared domain dataclasses.
- `tests/test_pipeline.py` contains the regression suite.

Run the tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

Run the FFmpeg integration fixture separately:

```bash
python -m unittest discover -s integration_tests -v
```

GitHub Actions runs the same suite on Linux, macOS, and Windows for every push
and pull request. A separate Linux integration job generates a tiny synthetic
media fixture and exercises real FFprobe inspection and FFmpeg extraction
through the final synchronized subtitle output; its ASR words are deterministic
so the test requires no model download.

The CLI reports expected input, dependency, media, and model failures without a
Python traceback. Exit status 2 means invalid input, 3 a missing dependency, 4
an FFmpeg/FFprobe failure, 5 a model failure, and 130 an interrupted run.

CueSync is distributed under the MIT License.
