"""Machine-readable reports and human-readable synchronization reviews."""

from __future__ import annotations

import hashlib
import html
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

from .models import Anchor, AudioStream, CueObservation, PiecewiseModel, TimingModel
from .timing import (
    _covered_cue_indices,
    edge_cues_are_covered,
    find_discontinuities,
)


REPORT_SCHEMA_VERSION = 2


def print_anchor(anchor: Anchor) -> None:
    status = "accepted" if anchor.accepted else f"REJECTED: {anchor.rejection_reason}"
    offset = f"{anchor.offset:+.3f}s" if math.isfinite(anchor.offset) else "n/a"
    print(
        f"  sample {anchor.sample_start:7.2f}-{anchor.sample_end:7.2f}s -> "
        f"cues {anchor.first_cue}-{anchor.last_cue}, offset {offset}, "
        f"exact {anchor.exact_matches}, coverage {anchor.query_coverage:.0%}, "
        f"MAD {anchor.offset_mad:.3f}s, unique {anchor.uniqueness:.2f}: {status}",
        flush=True,
    )


def report_payload(
    media: Path,
    subtitle: Path,
    duration: float,
    audio_stream: AudioStream,
    model_name: str,
    device: str,
    language: str | None,
    compute_type: str,
    window: float,
    lead_seconds: float,
    anchors: Sequence[Anchor],
    timing_model: TimingModel,
    piecewise_model: PiecewiseModel,
    discontinuity_threshold: float,
    sampling_dense: bool,
    cue_count: int,
    eligible_cue_indices: Sequence[int],
    exclusion_counts: dict[str, int],
    vad_summary: dict[str, object],
    inherited: dict[int, CueObservation] | None = None,
) -> dict:
    discontinuities = find_discontinuities(
        anchors, window, duration, discontinuity_threshold
    )
    start_edge_covered, end_edge_covered = edge_cues_are_covered(
        anchors, cue_count, eligible_cue_indices=eligible_cue_indices
    )
    covered_indices = _covered_cue_indices(anchors)
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "media": str(media),
        "subtitle": str(subtitle),
        "subtitle_sha256": hashlib.sha256(subtitle.read_bytes()).hexdigest(),
        "duration": duration,
        "audio_stream": asdict(audio_stream),
        "whisper_model": model_name,
        "transcription_backend": "faster-whisper",
        "device": device,
        "language": language or "auto",
        "compute_type": compute_type,
        "sample_window_seconds": window,
        "subtitle_lead_seconds": lead_seconds,
        "anchors": [asdict(anchor) for anchor in anchors],
        "timing_model": asdict(timing_model),
        "piecewise_model": asdict(piecewise_model),
        "sampling_dense_enough": sampling_dense,
        "inherited_cue_corrections": [
            {"cue_index": index, "source_cue": reference.cue_number, "offset": reference.offset}
            for index, reference in sorted((inherited or {}).items())
        ],
        "dialogue_filter": {
            "total_cues": cue_count,
            "alignment_eligible_cues": len(eligible_cue_indices),
            "excluded_cues": cue_count - len(eligible_cue_indices),
            "exclusion_reasons": exclusion_counts,
        },
        "voice_activity": vad_summary,
        "semantic_edge_coverage": {
            "start": start_edge_covered,
            "end": end_edge_covered,
            "first_observed_cue_index": covered_indices[0] if covered_indices else None,
            "last_observed_cue_index": covered_indices[-1] if covered_indices else None,
        },
        "discontinuities": [asdict(item) for item in discontinuities],
    }


def render_review_html(payload: dict, candidate_kind: str | None) -> str:
    """Render a portable, human-readable diagnostic review from a report."""
    def escaped(value: object) -> str:
        return html.escape(str(value))

    anchors = payload["anchors"]
    accepted = sum(bool(anchor["accepted"]) for anchor in anchors)
    timing = payload["timing_model"]
    piecewise = payload["piecewise_model"]
    coverage = payload["semantic_edge_coverage"]
    dialogue_filter = payload.get("dialogue_filter", {})
    voice_activity = payload.get("voice_activity", {})
    status = "Accepted" if candidate_kind else "Rejected"
    inherited = payload.get("inherited_cue_corrections", [])
    inherited_note = (
        f"<h2>Inherited timing</h2><p>{len(inherited)} unmatched cues in failed probe "
        "windows inherit their nearest reliable dialogue offset.</p><ul>"
        + "".join(f"<li>Cue {item['cue_index'] + 1}: {item['offset']:+.3f}s "
                  f"from cue {escaped(item['source_cue'])}</li>" for item in inherited)
        + "</ul>" if inherited else ""
    )
    stream = payload["audio_stream"]
    stream_label = (
        f"audio stream {stream['ordinal']} (index {stream['index']}, "
        f"{stream['language'] or 'und'})"
    )
    anchor_rows = "\n".join(
        "<tr>"
        f"<td>{anchor['sample_start']:.2f}–{anchor['sample_end']:.2f}</td>"
        f"<td>{escaped(anchor['first_cue'])}–{escaped(anchor['last_cue'])}</td>"
        f"<td>{anchor['offset']:+.3f}s</td>"
        f"<td>{anchor['exact_matches']}</td>"
        f"<td>{anchor['query_coverage']:.0%}</td>"
        f"<td>{'accepted' if anchor['accepted'] else escaped(anchor['rejection_reason'] or 'rejected')}</td>"
        f"<td>{escaped(anchor['transcript'])}</td>"
        "</tr>"
        for anchor in anchors
    ) or "<tr><td colspan='7'>No probes recorded.</td></tr>"
    segment_rows = "\n".join(
        "<tr>"
        f"<td>{segment['start_cue_index'] + 1}–{segment['end_cue_index'] + 1}</td>"
        f"<td>{segment['offset']:+.3f}s</td>"
        f"<td>{segment['scale']:.7f}</td>"
        f"<td>{segment['observations']}</td>"
        f"<td>{segment['p90_residual']:.3f}s</td>"
        "</tr>"
        for segment in piecewise["segments"]
    ) or "<tr><td colspan='5'>No segments fitted.</td></tr>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CueSync review</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;margin:2rem;max-width:1200px;color:#17202a}}
h1{{margin-bottom:.15rem}} .accepted{{color:#167d36}} .rejected{{color:#b42318}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}} th,td{{border:1px solid #d0d7de;padding:.45rem;text-align:left;vertical-align:top}}
th{{background:#f6f8fa}} td:last-child{{max-width:36rem;white-space:pre-wrap}} code{{background:#f6f8fa;padding:.15rem .3rem}}
</style></head><body>
<h1>CueSync review</h1>
<p class="{'accepted' if candidate_kind else 'rejected'}"><strong>{status}</strong>{f' — {escaped(candidate_kind)} correction written' if candidate_kind else ' — no subtitle was written'}</p>
<p><code>{escaped(payload['media'])}</code><br><code>{escaped(payload['subtitle'])}</code><br>{escaped(stream_label)}</p>
<h2>Confidence</h2>
<ul><li>{accepted}/{len(anchors)} probes accepted</li><li>Dialogue cues used for alignment: {dialogue_filter.get('alignment_eligible_cues', 'unknown')}; excluded: {dialogue_filter.get('excluded_cues', 'unknown')}</li><li>Voice activity: {escaped(voice_activity.get('status', 'not recorded'))}; {voice_activity.get('interval_count', 0)} speech interval(s)</li><li>Temporal coverage: {'yes' if payload['sampling_dense_enough'] else 'no'}</li><li>First dialogue cues: {'yes' if coverage['start'] else 'no'}; last dialogue cues: {'yes' if coverage['end'] else 'no'}</li><li>Global model: {escaped(timing['kind'])}, safe={timing['safe']}, max residual {timing['max_residual']:.3f}s</li><li>Piecewise model: safe={piecewise['safe']}, {len(piecewise['segments'])} segment(s), boundary gap {piecewise['max_boundary_gap_cues']} cue(s)</li></ul>
<h2>Piecewise corrections</h2><table><thead><tr><th>Cues</th><th>Offset</th><th>Scale</th><th>Observations</th><th>P90 residual</th></tr></thead><tbody>{segment_rows}</tbody></table>
{inherited_note}
<h2>Probes</h2><table><thead><tr><th>Audio window</th><th>Matched cues</th><th>Offset</th><th>Exact words</th><th>Coverage</th><th>Status</th><th>Transcript</th></tr></thead><tbody>{anchor_rows}</tbody></table>
</body></html>"""


def parse_sample_starts(values: Iterable[str]) -> list[float]:
    starts: list[float] = []
    for value in values:
        starts.extend(float(part) for part in value.split(",") if part.strip())
    return starts


def reusable_anchors(report: Path, media: Path, subtitle: Path) -> tuple[list[Anchor], float]:
    payload = json.loads(report.read_text(encoding="utf-8"))
    if payload.get("media") != str(media) or payload.get("subtitle") != str(subtitle):
        raise ValueError("Reused report belongs to different media or subtitle files")
    recorded_hash = payload.get("subtitle_sha256")
    if not recorded_hash:
        raise ValueError("Reused report predates source hashing and is unsafe to reuse")
    current_hash = hashlib.sha256(subtitle.read_bytes()).hexdigest()
    if recorded_hash != current_hash:
        raise ValueError("Subtitle changed since the reused report was created")
    if payload.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            "Reused report uses an incompatible alignment schema; run without --reuse-report"
        )
    anchors: list[Anchor] = []
    for raw_anchor in payload.get("anchors", []):
        raw_anchor = dict(raw_anchor)
        raw_anchor["cue_observations"] = [
            CueObservation(**observation)
            for observation in raw_anchor.get("cue_observations", [])
        ]
        anchors.append(Anchor(**raw_anchor))
    return anchors, float(payload.get("sample_window_seconds", 45.0))
