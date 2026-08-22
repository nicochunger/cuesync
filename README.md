# CueSync

`cuesync` checks subtitle timing against real dialogue without
transcribing an entire episode.

The default backend is OpenAI Whisper. The optional faster-whisper backend
uses the same model family through CTranslate2 and defaults to INT8 on CPU:

```bash
cuesync ... --backend faster-whisper --compute-type int8
```

See [BENCHMARKS.md](BENCHMARKS.md) for the first full-episode CPU comparison.

It extracts five 45-second audio windows by default, transcribes them locally
with Whisper word timestamps, normalizes the transcript and subtitle words,
and uses Smith-Waterman local sequence alignment to find each transcript inside
the full subtitle text. Minor one-character recognition errors use bounded
Levenshtein matching.

For every strong text match, cue-start times produce robust cue-level timing
observations. The tool automatically adds targeted midpoint probes until the
episode is sampled densely enough and suspected timing boundaries are closely
bracketed. It can produce:

- constant shift, when every sampled offset agrees;
- affine shift, for a small smooth frame-rate drift;
- piecewise affine corrections, when cue ranges require different offsets or
  drift rates.

When offsets jump, robust change-point detection finds the cue boundaries. A
piecewise correction is accepted only when every region has enough observations,
residuals stay within tolerance, each boundary is bracketed within 12 cues, and
the transformed SRT remains monotonic and inside the media duration.

Probe selection fills required episode-wide coverage before zooming into timing
boundaries. It subtracts a provisional affine trend before looking for jumps,
so normal frame-rate drift is not mistaken for dozens of discontinuities. The
segmenter also stops splitting as soon as one affine region already meets the
accuracy limits.

Coverage is based on trustworthy subtitle matches, not merely on extracting an
audio window at a particular time. Initial probes include the literal beginning
and end of the episode. If an edge window contains dialogue that is absent from
the SRT (or otherwise cannot be matched), the tool automatically walks inward
from that edge until it observes the first or last few subtitle cues. Rejected
and no-text windows do not fill coverage gaps. If the automatic-probe budget is
exhausted without trustworthy evidence at both subtitle edges, no candidate is
installed.

The synchronizer only retimes existing cues; it does not invent subtitles for
dialogue missing from the source SRT. Missing opening dialogue therefore remains
unsubtitled while the first real cue is aligned to its matching spoken line.

`--reuse-report` can resume an interrupted or previously unresolved run without
retranscribing saved probes. Normal use does not require manually selecting
sample positions. Reports include a source-SRT hash and are rejected if the
subtitle changed, preventing cached offsets from being applied twice.

## Installation

The command needs Python 3.10+, FFmpeg/ffprobe, PyTorch, and OpenAI Whisper. For
the Jellyfin workspace, install this checkout into the existing Whisper virtual
environment without downloading replacement dependencies:

```bash
/root/projects/jellyfin/venv/bin/pip install \
  --no-deps --no-build-isolation -e \
  /root/projects/jellyfin/cuesync
```

## Usage

Example:

```bash
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 15 \
  /root/projects/jellyfin/venv/bin/cuesync \
  '/path/to/episode.mkv' '/path/to/episode.en.srt' \
  --model-dir /root/projects/jellyfin/stable-ts-models \
  --report /tmp/episode.cuesync.json \
  --output /tmp/episode.cuesync.en.srt
```

An output SRT is created only after the confidence gate accepts a global or
piecewise model. With `--output`, reports and candidates can stay in `/tmp` and
the live Jellyfin subtitle is not changed.

For a complete automated synchronization, use `--in-place` instead of
`--output`. The script validates the candidate, backs up the original under
`/tmp`, atomically replaces the live SRT, validates it again, rolls back on any
failure, and removes its temporary backup after success.

## Project layout

- `src/cuesync/engine.py` contains the alignment, timing-model,
  adaptive-probing, validation, and command orchestration logic.
- `src/cuesync/models.py` contains the shared domain dataclasses.
- `src/cuesync/__main__.py` supports `python -m cuesync`.
- `tests/test_pipeline.py` contains the regression suite.

Run the tests from this repository with:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
