"""Text normalization and local transcript-to-subtitle alignment."""

from __future__ import annotations

import html
import math
import re
import statistics
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from .models import Anchor, Cue, CueObservation, LocalMatch, SubtitleWord, TranscriptWord
from .subtitles import parse_subtitle


WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
SOUND_PAREN_RE = re.compile(
    r"\\([^)]*(?:laugh|music|sigh|grunt|gasp|scream|bark|applause|"
    r"door|phone|ring|groan|sniff|cry|clears? throat)[^)]*\\)",
    re.IGNORECASE,
)
NON_DIALOGUE_LABEL_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:signs?|songs?|lyrics?|karaoke|typeset(?:ting)?|"
    r"on.?screen|titles?|credits?|opening|ending|op|ed)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def parse_time(parts: Sequence[str]) -> float:
    hours, minutes, seconds, millis = map(int, parts)
    return hours * 3600 + minutes * 60 + seconds + millis / 1000


def format_time(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt(path: Path) -> list[Cue]:
    document = parse_subtitle(path)
    if document.format != "srt":
        raise ValueError("Expected an SRT subtitle")
    return document.cues


def clean_caption_text(lines: Sequence[str]) -> str:
    text = " ".join(lines)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*]", " ", text)
    text = SOUND_PAREN_RE.sub(" ", text)
    return text.replace("\\N", " ").replace("\\n", " ").replace("*", " ")


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = text.replace("’", "'").replace("‘", "'")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return WORD_RE.findall(text)


def cue_alignment_exclusion_reason(cue: Cue) -> str | None:
    """Conservatively identify cues that are unlikely to represent speech."""
    style = cue.metadata.get("style", "")
    effect = cue.metadata.get("effect", "")
    settings = cue.metadata.get("settings", "")
    if NON_DIALOGUE_LABEL_RE.search(style):
        return f"non-dialogue style: {style}"
    if NON_DIALOGUE_LABEL_RE.search(effect):
        return f"non-dialogue effect: {effect}"
    if NON_DIALOGUE_LABEL_RE.search(settings):
        return f"non-dialogue WebVTT setting: {settings}"
    raw_text = " ".join(cue.lines).strip()
    class_labels = " ".join(re.findall(r"<c\.([^>]+)>", raw_text, re.IGNORECASE))
    if NON_DIALOGUE_LABEL_RE.search(class_labels):
        return f"non-dialogue WebVTT class: {class_labels}"
    if any(symbol in raw_text for symbol in ("♪", "♫", "♬", "♩")):
        return "music-note lyric cue"
    if (
        len(raw_text) >= 2
        and raw_text[0] in "(["
        and raw_text[-1] in ")]"
        and not normalize_tokens(clean_caption_text(cue.lines))
    ):
        return "sound-description-only cue"
    if not normalize_tokens(clean_caption_text(cue.lines)):
        return "no alignable spoken words"
    return None


def dialogue_cue_indices(cues: Sequence[Cue]) -> list[int]:
    return [
        index
        for index, cue in enumerate(cues)
        if cue_alignment_exclusion_reason(cue) is None
    ]


def subtitle_word_stream(cues: Sequence[Cue]) -> list[SubtitleWord]:
    words: list[SubtitleWord] = []
    for cue_index, cue in enumerate(cues):
        if cue_alignment_exclusion_reason(cue) is not None:
            continue
        tokens = normalize_tokens(clean_caption_text(cue.lines))
        count = len(tokens)
        for position, token in enumerate(tokens):
            fraction = position / max(1, count)
            words.append(
                SubtitleWord(
                    token=token,
                    cue_index=cue_index,
                    position=position,
                    cue_word_count=count,
                    nominal_time=cue.start + fraction * (cue.end - cue.start),
                )
            )
    if not words:
        raise ValueError("Subtitle contains no alignable words")
    return words


@lru_cache(maxsize=32_768)
def edit_distance_at_most_one(left: str, right: str) -> bool:
    if left == right:
        return True
    if min(len(left), len(right)) < 5 or abs(len(left) - len(right)) > 1:
        return False
    if left[0] != right[0]:
        return False
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        row_min = i
        for j, char_right in enumerate(right, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_left != char_right),
                )
            )
            row_min = min(row_min, current[-1])
        if row_min > 1:
            return False
        previous = current
    return previous[-1] <= 1


def token_score(query: str, reference: str) -> float:
    if query == reference:
        return 3.0
    if edit_distance_at_most_one(query, reference):
        return 1.25
    return -2.5


def _local_align_once(
    query: Sequence[str], reference: Sequence[str], reference_offset: int = 0
) -> LocalMatch:
    if not query or not reference:
        return LocalMatch(0, 0, [], 0, 0, 0, 0, 0, 0)

    rows = len(query)
    columns = len(reference)
    directions = [bytearray(columns + 1) for _ in range(rows + 1)]
    previous = [0.0] * (columns + 1)
    best_score = 0.0
    best_i = best_j = 0
    gap_penalty = 1.5

    for i, query_word in enumerate(query, 1):
        current = [0.0] * (columns + 1)
        direction_row = directions[i]
        for j, reference_word in enumerate(reference, 1):
            diagonal = previous[j - 1] + token_score(query_word, reference_word)
            up = previous[j] - gap_penalty
            left = current[j - 1] - gap_penalty
            score = max(0.0, diagonal, up, left)
            current[j] = score
            if score == 0.0:
                direction_row[j] = 0
            elif score == diagonal:
                direction_row[j] = 1
            elif score == up:
                direction_row[j] = 2
            else:
                direction_row[j] = 3
            if score > best_score:
                best_score = score
                best_i, best_j = i, j
        previous = current

    pairs: list[tuple[int, int]] = []
    exact = fuzzy = 0
    i, j = best_i, best_j
    while i > 0 and j > 0:
        direction = directions[i][j]
        if direction == 0:
            break
        if direction == 1:
            score = token_score(query[i - 1], reference[j - 1])
            if score > 0:
                pairs.append((i - 1, reference_offset + j - 1))
                if query[i - 1] == reference[j - 1]:
                    exact += 1
                else:
                    fuzzy += 1
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    longest_run = current_run = 0
    previous_pair: tuple[int, int] | None = None
    for query_index, reference_index in pairs:
        is_exact = query[query_index] == reference[reference_index - reference_offset]
        consecutive = (
            previous_pair is not None
            and query_index == previous_pair[0] + 1
            and reference_index == previous_pair[1] + 1
        )
        current_run = current_run + 1 if is_exact and consecutive else int(is_exact)
        longest_run = max(longest_run, current_run)
        previous_pair = (query_index, reference_index)

    return LocalMatch(
        score=best_score,
        second_score=0.0,
        pairs=pairs,
        exact_matches=exact,
        fuzzy_matches=fuzzy,
        longest_exact_run=longest_run,
        query_coverage=(exact + fuzzy) / len(query),
        reference_start=pairs[0][1] if pairs else 0,
        reference_end=pairs[-1][1] if pairs else 0,
    )


def local_align(query: Sequence[str], reference: Sequence[str]) -> LocalMatch:
    best = _local_align_once(query, reference)
    if not best.pairs:
        return best
    exclusion = max(30, len(query))
    left_end = max(0, best.reference_start - exclusion)
    right_start = min(len(reference), best.reference_end + exclusion + 1)
    alternative_scores = [0.0]
    if left_end:
        alternative_scores.append(_local_align_once(query, reference[:left_end]).score)
    if right_start < len(reference):
        alternative_scores.append(
            _local_align_once(query, reference[right_start:], right_start).score
        )
    best.second_score = max(alternative_scores)
    return best


def median_absolute_deviation(values: Sequence[float]) -> float:
    if not values:
        return math.inf
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def make_anchor(
    sample_start: float,
    sample_end: float,
    transcript_words: Sequence[TranscriptWord],
    subtitle_words: Sequence[SubtitleWord],
    cues: Sequence[Cue],
    match: LocalMatch,
    transcript_text: str,
    lead_seconds: float,
    min_exact_matches: int,
    min_coverage: float,
    max_offset_mad: float,
) -> Anchor:
    reason: str | None = None
    if match.exact_matches < min_exact_matches:
        reason = f"only {match.exact_matches} exact word matches"
    elif match.query_coverage < min_coverage:
        reason = f"word coverage {match.query_coverage:.1%} below {min_coverage:.1%}"
    elif match.longest_exact_run < 3:
        reason = "no exact run of at least 3 consecutive words"
    elif match.uniqueness < 1.05:
        reason = f"ambiguous text location (uniqueness {match.uniqueness:.2f})"

    cue_first_word_times: dict[int, float] = {}
    matched_cue_indices: set[int] = set()
    for query_index, reference_index in match.pairs:
        subtitle_word = subtitle_words[reference_index]
        matched_cue_indices.add(subtitle_word.cue_index)
        if subtitle_word.position == 0:
            audio_time = transcript_words[query_index].start
            if sample_start + 1.0 <= audio_time <= sample_end - 1.0:
                cue_first_word_times[subtitle_word.cue_index] = audio_time

    cue_offsets = [
        audio_time - lead_seconds - cues[cue_index].start
        for cue_index, audio_time in cue_first_word_times.items()
    ]
    cue_observations = [
        CueObservation(
            cue_index=cue_index,
            cue_number=cues[cue_index].number,
            subtitle_start=cues[cue_index].start,
            audio_start=audio_time,
            offset=audio_time - lead_seconds - cues[cue_index].start,
        )
        for cue_index, audio_time in sorted(cue_first_word_times.items())
    ]
    if len(cue_offsets) < 4 and reason is None:
        reason = f"only {len(cue_offsets)} matched cue starts"

    offset = statistics.median(cue_offsets) if cue_offsets else math.nan
    offset_mad = median_absolute_deviation(cue_offsets)
    if offset_mad > max_offset_mad and reason is None:
        reason = f"cue offsets disagree (MAD {offset_mad:.3f}s)"

    ordered_cues = sorted(matched_cue_indices)
    subtitle_time = (
        statistics.median(cues[index].start for index in cue_first_word_times)
        if cue_first_word_times
        else math.nan
    )
    return Anchor(
        sample_start=sample_start,
        sample_end=sample_end,
        subtitle_time=subtitle_time,
        offset=offset,
        offset_mad=offset_mad,
        matched_cues=len(cue_first_word_times),
        exact_matches=match.exact_matches,
        fuzzy_matches=match.fuzzy_matches,
        query_coverage=match.query_coverage,
        longest_exact_run=match.longest_exact_run,
        uniqueness=match.uniqueness,
        first_cue=cues[ordered_cues[0]].number if ordered_cues else "?",
        last_cue=cues[ordered_cues[-1]].number if ordered_cues else "?",
        transcript=transcript_text.strip(),
        accepted=reason is None,
        rejection_reason=reason,
        cue_observations=cue_observations,
    )


def anchor_text_match_is_usable(anchor: Anchor) -> bool:
    """Whether an anchor contains enough unambiguous text/cue evidence."""
    return (
        anchor.exact_matches >= 10
        and anchor.longest_exact_run >= 3
        and anchor.uniqueness >= 1.05
        and anchor.query_coverage >= 0.30
        and len(anchor.cue_observations) >= 4
    )


def whisper_words(result: dict, absolute_start: float) -> list[TranscriptWord]:
    words: list[TranscriptWord] = []
    for segment in result.get("segments", []):
        for raw_word in segment.get("words", []):
            tokens = normalize_tokens(raw_word.get("word", ""))
            if not tokens:
                continue
            start = absolute_start + float(raw_word["start"])
            end = absolute_start + float(raw_word["end"])
            width = max(0.001, (end - start) / len(tokens))
            for index, token in enumerate(tokens):
                words.append(
                    TranscriptWord(
                        token=token,
                        start=start + index * width,
                        end=start + (index + 1) * width,
                        probability=(
                            float(raw_word["probability"])
                            if raw_word.get("probability") is not None
                            else None
                        ),
                    )
                )
    return words

