"""Format-preserving SRT, WebVTT, and ASS/SSA subtitle adapters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from .models import Cue, SubtitleDocument

SRT_TIMING_RE = re.compile(
    r"^(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s+-->\s+"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})(.*)$"
)
VTT_TIMING_RE = re.compile(
    r"^(?:(\d{2,}):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+"
    r"(?:(\d{2,}):)?(\d{2}):(\d{2})\.(\d{3})(.*)$"
)
ASS_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")


def _seconds(parts: Sequence[str | None]) -> float:
    hours, minutes, seconds, fraction = parts
    return (
        int(hours or 0) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(fraction) / (1000 if len(fraction) == 3 else 100)
    )


def _srt_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _vtt_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, centiseconds = divmod(centiseconds, 360_000)
    minutes, centiseconds = divmod(centiseconds, 6_000)
    secs, centiseconds = divmod(centiseconds, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def parse_srt_document(path: Path) -> SubtitleDocument:
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n+", text.strip())
    cues: list[Cue] = []
    signatures: list[str] = []
    for position, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if len(lines) < 3:
            raise ValueError(f"Malformed SRT block {position}: fewer than 3 lines")
        match = SRT_TIMING_RE.match(lines[1])
        if not match:
            raise ValueError(f"Malformed SRT timing in block {position}: {lines[1]!r}")
        cue = Cue(
            number=lines[0],
            start=_seconds(match.groups()[0:4]),
            end=_seconds(match.groups()[4:8]),
            suffix=match.group(9),
            lines=lines[2:],
        )
        cues.append(cue)
        signatures.append("\0".join([cue.number, cue.suffix, *cue.lines]))
    if not cues:
        raise ValueError("Subtitle contains no cues")
    return SubtitleDocument("srt", cues, [], [], signatures, "\n".join(signatures))


def parse_vtt_document(path: Path) -> SubtitleDocument:
    lines = _read_lines(path)
    if not lines or lines[0].strip() != "WEBVTT":
        raise ValueError("WebVTT must start with WEBVTT")
    cues: list[Cue] = []
    records: list[int] = []
    signatures: list[str] = []
    index = 0
    while index < len(lines):
        match = VTT_TIMING_RE.match(lines[index])
        if not match:
            index += 1
            continue
        start = _seconds(match.groups()[0:4])
        end = _seconds(match.groups()[4:8])
        suffix = match.group(9)
        cue_start = index
        identifier = lines[index - 1] if index and lines[index - 1].strip() else ""
        index += 1
        text_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index])
            index += 1
        number = identifier or str(len(cues) + 1)
        cues.append(
            Cue(
                number,
                start,
                end,
                suffix,
                text_lines,
                {"identifier": identifier, "settings": suffix.strip()},
            )
        )
        records.append(cue_start)
        signatures.append("\0".join([identifier, suffix, *text_lines]))
    if not cues:
        raise ValueError("WebVTT contains no cues")
    signature_lines = list(lines)
    for line_index in records:
        signature_lines[line_index] = "<TIMING>"
    return SubtitleDocument(
        "vtt", cues, lines, records, signatures, "\n".join(signature_lines)
    )


def parse_ass_document(path: Path) -> SubtitleDocument:
    lines = _read_lines(path)
    cues: list[Cue] = []
    records: list[tuple[int, str, list[str], int, int]] = []
    signatures: list[str] = []
    in_events = False
    fields: list[str] | None = None
    for line_index, line in enumerate(lines):
        section = line.strip().casefold()
        if section.startswith("[") and section.endswith("]"):
            in_events = section == "[events]"
            continue
        if not in_events:
            continue
        if line.casefold().startswith("format:"):
            fields = [part.strip().casefold() for part in line.split(":", 1)[1].split(",")]
            continue
        if not line.casefold().startswith("dialogue:"):
            continue
        if fields is None:
            raise ValueError("ASS Events section has Dialogue lines but no Format line")
        try:
            start_index = fields.index("start")
            end_index = fields.index("end")
            text_index = fields.index("text")
        except ValueError as error:
            raise ValueError("ASS Events Format must contain Start, End, and Text") from error
        prefix, raw_value = line.split(":", 1)
        leading = raw_value[: len(raw_value) - len(raw_value.lstrip())]
        raw_fields = raw_value.lstrip().split(",", len(fields) - 1)
        if len(raw_fields) != len(fields):
            raise ValueError(f"Malformed ASS Dialogue line {line_index + 1}")
        start_match = ASS_TIME_RE.match(raw_fields[start_index].strip())
        end_match = ASS_TIME_RE.match(raw_fields[end_index].strip())
        if not start_match or not end_match:
            raise ValueError(f"Malformed ASS timing on Dialogue line {line_index + 1}")
        cue = Cue(
            number=str(len(cues) + 1),
            start=_seconds(start_match.groups()),
            end=_seconds(end_match.groups()),
            suffix="",
            lines=[raw_fields[text_index]],
            metadata={
                field_name: raw_fields[field_index]
                for field_index, field_name in enumerate(fields)
                if field_name not in {"start", "end", "text"}
            },
        )
        cues.append(cue)
        records.append((line_index, prefix + ":" + leading, raw_fields, start_index, end_index))
        signature_fields = list(raw_fields)
        signature_fields[start_index] = "<TIMING>"
        signature_fields[end_index] = "<TIMING>"
        signatures.append("\0".join(signature_fields))
    if not cues:
        raise ValueError("ASS/SSA contains no Dialogue cues")
    signature_lines = list(lines)
    for line_index, prefix, raw_fields, start_index, end_index in records:
        normalized = list(raw_fields)
        normalized[start_index] = "<TIMING>"
        normalized[end_index] = "<TIMING>"
        signature_lines[line_index] = prefix + ",".join(normalized)
    return SubtitleDocument(
        "ass", cues, lines, records, signatures, "\n".join(signature_lines)
    )


def parse_subtitle(path: Path) -> SubtitleDocument:
    suffixes = [suffix.casefold() for suffix in path.suffixes]
    suffix = next(
        (item for item in reversed(suffixes) if item in {".srt", ".ass", ".ssa", ".vtt"}),
        path.suffix.casefold(),
    )
    if suffix == ".srt":
        return parse_srt_document(path)
    if suffix in {".ass", ".ssa"}:
        return parse_ass_document(path)
    if suffix == ".vtt":
        return parse_vtt_document(path)
    raise ValueError("Unsupported subtitle format; use .srt, .ass, .ssa, or .vtt")


def render_subtitle(document: SubtitleDocument, times: Sequence[tuple[float, float]]) -> str:
    if len(times) != len(document.cues):
        raise ValueError("render timing count does not match subtitle cues")
    if document.format == "srt":
        return "\n\n".join(
            "\n".join([
                cue.number,
                f"{_srt_time(start)} --> {_srt_time(end)}{cue.suffix}",
                *cue.lines,
            ])
            for cue, (start, end) in zip(document.cues, times)
        ) + "\n"
    lines = list(document.template_lines)
    if document.format == "vtt":
        for cue, line_index, (start, end) in zip(document.cues, document.cue_records, times):
            lines[line_index] = f"{_vtt_time(start)} --> {_vtt_time(end)}{cue.suffix}"
    elif document.format == "ass":
        for record, (start, end) in zip(document.cue_records, times):
            line_index, prefix, fields, start_index, end_index = record
            rendered = list(fields)
            rendered[start_index] = _ass_time(start)
            rendered[end_index] = _ass_time(end)
            lines[line_index] = prefix + ",".join(rendered)
    else:
        raise ValueError(f"Unsupported subtitle format {document.format}")
    return "\n".join(lines) + "\n"
