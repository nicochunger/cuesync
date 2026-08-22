# CueSync benchmarks

## OpenAI Whisper versus faster-whisper

Benchmark date: 2026-08-22

Media: *Modern Family* S02E11, 21:38.378, with 636 source subtitle cues.
The live subtitle was never used as an output target and its SHA-256 remained
unchanged after both runs.

Hardware:

- 4 AMD-compatible AVX2 virtual CPU cores
- 3.8 GiB RAM
- no CUDA GPU

Common settings:

- Whisper `base.en`
- CPU, two inference threads
- beam size 5 and word timestamps
- five initial 45-second samples
- up to 14 automatically selected refinement samples
- candidate output under `/tmp`, never `--in-place`

| Backend | Precision | Wall time | Probes | Accepted | Mean exact matches | Mean word coverage |
|---|---:|---:|---:|---:|---:|---:|
| OpenAI Whisper | FP32 | 1296.95s | 19 | 17 | 91.26 | 82.71% |
| faster-whisper 1.2.1 | INT8 | 149.25s | 19 | 17 | 98.42 | 83.34% |

The faster-whisper run was 8.69 times faster, reducing wall time by 88.49%.
The runs shared 16 probe locations. Across the 14 shared probes accepted by
both backends, the median absolute anchor-offset difference was 20 ms and the
maximum was 149 ms. There were no acceptance-status disagreements.

After probe 13, the adaptive paths diverged because faster-whisper recovered
more usable text in that window. It spent its final three unique probes around
the first suspected edit boundary; OpenAI Whisper spent its corresponding
three probes in a later region. Neither run wrote a candidate because the
automatic probe budget ended without trustworthy coverage of the last SRT
edge. This was a confidence-gate result, not a transcription failure.

Conclusion: faster-whisper `base.en` INT8 is a strong candidate for the default
CPU backend. It remains selectable rather than default until it has been
validated on additional episodes and timing-boundary patterns.
