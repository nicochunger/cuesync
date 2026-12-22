import tempfile
import unittest
import json
import hashlib
import io
import sys
from contextlib import redirect_stderr
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from cuesync import (
    AudioStream,
    Anchor,
    CueObservation,
    cue_alignment_exclusion_reason,
    dialogue_cue_indices,
    edge_cues_are_covered,
    LocalMatch,
    PiecewiseModel,
    PiecewiseSegment,
    SpeechInterval,
    TranscriptWord,
    fit_piecewise_model,
    fit_timing_model,
    default_sample_starts,
    adjust_probe_to_speech,
    adjust_probes_to_speech,
    find_discontinuities,
    local_align,
    normalize_tokens,
    install_in_place,
    parse_srt,
    preflight,
    propose_auto_probes,
    render_piecewise_srt,
    render_srt,
    reusable_anchors,
    sampling_is_dense_enough,
)
from cuesync.engine import (
    choose_audio_stream,
    find_batch_pairs,
    render_review_html,
    render_document,
    subtitle_word_stream,
    speech_seconds_in_window,
    validate_candidate_text,
)
from cuesync.subtitles import parse_subtitle, render_subtitle
from cuesync.transcription import FasterWhisperTranscriber, canonicalize_faster_segments
from cuesync.cli import main
from cuesync.timing import inherited_cue_corrections, render_piecewise_document
from cuesync.models import Cue
from cuesync.errors import DependencyError


def anchor(position: float, offset: float, accepted: bool = True) -> Anchor:
    return Anchor(
        sample_start=position,
        sample_end=position + 45,
        subtitle_time=position,
        offset=offset,
        offset_mad=0.1,
        matched_cues=8,
        exact_matches=30,
        fuzzy_matches=1,
        query_coverage=0.7,
        longest_exact_run=8,
        uniqueness=2.0,
        first_cue="1",
        last_cue="8",
        transcript="test",
        accepted=accepted,
    )


def observed_anchor(
    position: float, offset: float, first_cue: int, count: int = 10
) -> Anchor:
    result = anchor(position, offset)
    result.first_cue = str(first_cue + 1)
    result.last_cue = str(first_cue + count)
    result.cue_observations = [
        CueObservation(
            cue_index=first_cue + index,
            cue_number=str(first_cue + index + 1),
            subtitle_start=position + index * 2,
            audio_start=position + index * 2 + offset,
            offset=offset + (0.04 if index % 2 else -0.04),
        )
        for index in range(count)
    ]
    return result


class InheritedTimingTests(unittest.TestCase):
    def setUp(self):
        self.cues = [Cue(str(index + 1), index * 2 + 1, index * 2 + 2,
                         "", [f"Dialogue {index}"]) for index in range(20)]
        self.good = observed_anchor(1, 0.5, 0)
        self.bad = anchor(20, 3.0, False)
        self.bad.matched_cues = 2

    def test_sparse_tail_inherits_last_accepted_cue_not_rejected_offset(self):
        inherited = inherited_cue_corrections([self.good, self.bad], self.cues)
        self.assertEqual(inherited[19].cue_index, 9)
        self.assertAlmostEqual(inherited[19].offset, 0.54)
        self.assertNotIn(9, inherited)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.srt"
            candidate = Path(directory) / "candidate.srt"
            source.write_text(render_srt(self.cues, fit_timing_model([
                anchor(0, 0), anchor(100, 0), anchor(200, 0)
            ])), encoding="utf-8")
            document = parse_subtitle(source)
            model = PiecewiseModel("piecewise", True, [
                PiecewiseSegment(0, 19, 0.5, 10, 0, 0, 0.001, 1.001)
            ], 0, "test")
            candidate.write_text(render_piecewise_document(document, model, inherited), encoding="utf-8")
            validate_candidate_text(document, candidate, 60)
            corrected = parse_subtitle(candidate).cues
            self.assertAlmostEqual(corrected[-1].start - self.cues[-1].start, 0.54)
            self.assertEqual([c.lines for c in corrected], [c.lines for c in self.cues])

    def test_unsampled_cues_do_not_inherit(self):
        self.assertEqual(inherited_cue_corrections([self.good], self.cues), {})
        self.bad.sample_start = 100
        self.bad.sample_end = 145
        self.assertEqual(inherited_cue_corrections([self.good, self.bad], self.cues), {})

    def test_low_coverage_singing_probe_can_inherit(self):
        self.bad.matched_cues = 8
        self.bad.query_coverage = 0.14
        self.assertIn(19, inherited_cue_corrections([self.good, self.bad], self.cues))

    def test_middle_gap_uses_nearest_reference_on_each_side(self):
        later = observed_anchor(31, 1.5, 15, 5)
        inherited = inherited_cue_corrections([self.good, self.bad, later], self.cues)
        self.assertEqual(inherited[10].cue_index, 9)
        self.assertEqual(inherited[14].cue_index, 15)
        self.assertAlmostEqual(inherited[14].offset, 1.46)

    def test_opening_gap_can_inherit(self):
        self.good = observed_anchor(21, 0.5, 10)
        self.bad.sample_start = 0
        self.assertEqual(inherited_cue_corrections([self.good, self.bad], self.cues)[0].cue_index, 10)

    def test_no_trustworthy_dialogue_cannot_inherit(self):
        self.good.accepted = False
        self.assertEqual(inherited_cue_corrections([self.good, self.bad], self.cues), {})

    def test_outlier_in_accepted_probe_is_not_an_inheritance_reference(self):
        self.good.cue_observations[-1].offset = -4.3
        inherited = inherited_cue_corrections([self.good, self.bad], self.cues)
        self.assertEqual(inherited[19].cue_index, 8)
        self.assertAlmostEqual(inherited[19].offset, 0.46)


class TokenTests(unittest.TestCase):
    def test_normalizes_punctuation_and_accents(self):
        self.assertEqual(
            normalize_tokens("It’s déjà-vu, Manny!"),
            ["it's", "deja", "vu", "manny"],
        )

    def test_canonicalizes_faster_whisper_words(self):
        segments = [
            SimpleNamespace(
                text=" Hello there.",
                start=0.25,
                end=1.5,
                words=[
                    SimpleNamespace(
                        word=" Hello", start=0.25, end=0.7, probability=0.9
                    ),
                    SimpleNamespace(
                        word=" there.", start=0.7, end=1.5, probability=0.8
                    ),
                ],
            )
        ]
        result = canonicalize_faster_segments(segments)
        self.assertEqual(result["text"], "Hello there.")
        self.assertEqual(result["segments"][0]["words"][1]["word"], " there.")
        self.assertAlmostEqual(
            result["segments"][0]["words"][0]["probability"], 0.9
        )

    def test_transcriber_uses_standard_cache_when_model_dir_is_omitted(self):
        calls = []

        class FakeWhisperModel:
            def __init__(self, model_name, **options):
                calls.append((model_name, options))

        fake_module = SimpleNamespace(WhisperModel=FakeWhisperModel)
        with patch.dict(sys.modules, {"faster_whisper": fake_module}):
            transcriber = FasterWhisperTranscriber(
                "base.en", None, 2, "int8", "cpu", "en"
            )

        self.assertEqual(transcriber.language, "en")
        self.assertEqual(calls[0][0], "base.en")
        self.assertEqual(calls[0][1]["device"], "cpu")
        self.assertNotIn("download_root", calls[0][1])


class AudioSelectionTests(unittest.TestCase):
    def setUp(self):
        self.streams = [
            AudioStream(0, 1, "de", "German", 6, "5.1", False),
            AudioStream(1, 2, "eng", "English", 2, "stereo", True),
        ]

    def test_prefers_default_stream_when_not_constrained(self):
        self.assertEqual(choose_audio_stream(self.streams).ordinal, 1)

    def test_selects_requested_language(self):
        self.assertEqual(
            choose_audio_stream(self.streams, language="de").ordinal, 0
        )

    def test_matches_two_and_three_letter_language_tags(self):
        self.assertEqual(
            choose_audio_stream(self.streams, language="en").ordinal, 1
        )

    def test_explicit_stream_overrides_language(self):
        self.assertEqual(
            choose_audio_stream(self.streams, ordinal=0, language="en").ordinal,
            0,
        )

    def test_rejects_missing_language(self):
        with self.assertRaisesRegex(ValueError, "available: de, eng"):
            choose_audio_stream(self.streams, language="fr")


class BatchTests(unittest.TestCase):
    def test_pairs_language_tagged_srt_and_skips_ambiguous_media(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Film.mkv").write_bytes(b"")
            (root / "Film.en.forced.srt").write_text("", encoding="utf-8")
            (root / "Other.mkv").write_bytes(b"")
            (root / "Other.mp4").write_bytes(b"")
            (root / "Other.en.srt").write_text("", encoding="utf-8")
            (root / "Missing.en.srt").write_text("", encoding="utf-8")
            pairs, skipped = find_batch_pairs(root)
        self.assertEqual(
            [(media.name, subtitle.name) for media, subtitle in pairs],
            [("Film.mkv", "Film.en.forced.srt")],
        )
        self.assertEqual(len(skipped), 2)
        self.assertTrue(any("ambiguous" in reason for _, reason in skipped))

    def test_review_html_includes_probe_status_and_transcript_escaped(self):
        payload = {
            "media": "video.mkv", "subtitle": "input.srt",
            "audio_stream": {"ordinal": 0, "index": 1, "language": "en"},
            "anchors": [{"sample_start": 0.0, "sample_end": 45.0, "first_cue": "1", "last_cue": "3", "offset": 0.2, "exact_matches": 12, "query_coverage": 0.8, "accepted": True, "rejection_reason": None, "transcript": "<unsafe>"}],
            "timing_model": {"kind": "constant", "safe": True, "max_residual": 0.1},
            "piecewise_model": {"safe": True, "max_boundary_gap_cues": 0, "segments": [{"start_cue_index": 0, "end_cue_index": 3, "offset": 0.2, "scale": 1.0, "observations": 10, "p90_residual": 0.1}]},
            "sampling_dense_enough": True,
            "semantic_edge_coverage": {"start": True, "end": True},
        }
        review = render_review_html(payload, "constant")
        self.assertIn("Accepted", review)
        self.assertIn("&lt;unsafe&gt;", review)


class SubtitleFormatTests(unittest.TestCase):
    def _render_and_validate(self, name: str, content: str, expected: str):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / name
            candidate = Path(directory) / f"synced-{name}"
            source.write_text(content, encoding="utf-8")
            document = parse_subtitle(source)
            candidate.write_text(
                render_subtitle(document, [(cue.start - 0.5, cue.end - 0.5) for cue in document.cues]),
                encoding="utf-8",
            )
            validate_candidate_text(document, candidate, media_duration=30)
            rendered = candidate.read_text(encoding="utf-8")
        self.assertIn(expected, rendered)

    def test_vtt_preserves_headers_identifiers_settings_and_text(self):
        self._render_and_validate(
            "input.vtt",
            "WEBVTT\n\nNOTE preserved\n\nchapter-1\n00:00:10.000 --> 00:00:11.000 align:start\n<i>Hello</i>\n",
            "chapter-1\n00:00:09.500 --> 00:00:10.500 align:start\n<i>Hello</i>",
        )

    def test_validation_rejects_changed_vtt_header(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.vtt"
            candidate = Path(directory) / "candidate.vtt"
            source.write_text(
                "WEBVTT\n\nNOTE original\n\n00:00:01.000 --> 00:00:02.000\nHello\n",
                encoding="utf-8",
            )
            document = parse_subtitle(source)
            candidate.write_text(
                "WEBVTT\n\nNOTE changed\n\n00:00:00.500 --> 00:00:01.500\nHello\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "changed subtitle text"):
                validate_candidate_text(document, candidate, media_duration=30)

    def test_ass_preserves_style_fields_and_override_tags(self):
        self._render_and_validate(
            "input.ass",
            "[Script Info]\nTitle: Test\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:10.00,0:00:11.00,Main,Alex,0,0,0,,{\\i1}Hello, world!{\\i0}\n",
            "Dialogue: 0,0:00:09.50,0:00:10.50,Main,Alex,0,0,0,,{\\i1}Hello, world!{\\i0}",
        )

    def test_ssa_extension_uses_ass_events_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.ssa"
            path.write_text(
                "[Events]\nFormat: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: Marked=0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hi\n",
                encoding="utf-8",
            )
            self.assertEqual(parse_subtitle(path).format, "ass")

    def test_ass_sign_style_is_preserved_but_excluded_from_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.ass"
            path.write_text(
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                "Dialogue: 0,0:00:01.00,0:00:02.00,Signs,,0,0,0,,SHOP OPEN\n"
                "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,Hello there\n",
                encoding="utf-8",
            )
            document = parse_subtitle(path)
        self.assertEqual(dialogue_cue_indices(document.cues), [1])
        self.assertIn("non-dialogue style", cue_alignment_exclusion_reason(document.cues[0]))
        self.assertEqual([word.token for word in subtitle_word_stream(document.cues)], ["hello", "there"])
        model = fit_timing_model([anchor(100, 1.0), anchor(300, 1.0), anchor(500, 1.0)])
        rendered = render_document(document, model)
        self.assertIn("0:00:02.00,0:00:03.00,Signs", rendered)
        self.assertIn("0:00:04.00,0:00:05.00,Default", rendered)

    def test_music_note_lyrics_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.srt"
            path.write_text(
                "1\n00:00:01,000 --> 00:00:02,000\n♪ Singing tonight ♪\n\n"
                "2\n00:00:03,000 --> 00:00:04,000\nSpoken dialogue\n",
                encoding="utf-8",
            )
            document = parse_subtitle(path)
        self.assertEqual(dialogue_cue_indices(document.cues), [1])


class PreflightTests(unittest.TestCase):
    def test_missing_media_is_reported_without_touching_files(self):
        ok, messages = preflight(Path("does-not-exist.mkv"))
        self.assertFalse(ok)
        self.assertTrue(any("does not exist" in message for message in messages))


class AlignmentTests(unittest.TestCase):
    def test_local_alignment_finds_episode_excerpt(self):
        reference = "before unrelated words mom i want to strangle that crazy old thing just ignore it after".split()
        query = "noise mom i want to strangle the crazy old thing just ignore it noise".split()
        result = local_align(query, reference)
        matched_reference = [reference[reference_index] for _, reference_index in result.pairs]
        self.assertGreaterEqual(result.exact_matches, 9)
        self.assertGreaterEqual(result.longest_exact_run, 4)
        self.assertIn("mom", matched_reference)
        self.assertIn("ignore", matched_reference)


class TimingModelTests(unittest.TestCase):
    def test_constant_offsets(self):
        model = fit_timing_model(
            [anchor(100, -0.80), anchor(500, -0.75), anchor(900, -0.78)]
        )
        self.assertTrue(model.safe)
        self.assertEqual(model.kind, "constant")
        self.assertAlmostEqual(model.intercept, -0.78, places=2)

    def test_smooth_drift(self):
        samples = [
            anchor(position, -1.0 + 0.001 * position)
            for position in (100, 400, 700, 1000)
        ]
        model = fit_timing_model(samples)
        self.assertTrue(model.safe)
        self.assertEqual(model.kind, "affine")
        self.assertAlmostEqual(model.scale, 1.001, places=6)

    def test_large_but_consistent_drift(self):
        samples = [
            anchor(position, 30.0 + 0.03 * position)
            for position in (100, 400, 700, 1000)
        ]
        model = fit_timing_model(samples)
        self.assertTrue(model.safe)
        self.assertEqual(model.kind, "affine")
        self.assertAlmostEqual(model.scale, 1.03, places=6)

    def test_discontinuous_offsets_are_rejected(self):
        samples = [
            anchor(100, -0.5),
            anchor(400, -0.5),
            anchor(700, 12.0),
            anchor(1000, 12.0),
        ]
        model = fit_timing_model(samples)
        self.assertFalse(model.safe)
        self.assertEqual(model.kind, "discontinuous")

    def test_nonmonotonic_matches_are_rejected(self):
        samples = [anchor(100, -0.5), anchor(400, -0.5), anchor(700, -0.5)]
        samples[1].subtitle_time = 50
        model = fit_timing_model(samples)
        self.assertFalse(model.safe)
        self.assertEqual(model.kind, "ambiguous")

    def test_discontinuities_recommend_midpoint_probes(self):
        samples = [
            anchor(100, 0.1),
            anchor(400, 0.2),
            anchor(700, -45.0),
            anchor(1000, 26.0),
        ]
        transitions = find_discontinuities(samples, window=45, duration=1300)
        self.assertEqual(len(transitions), 2)
        self.assertAlmostEqual(transitions[0].offset_jump, -45.2)
        self.assertAlmostEqual(transitions[0].recommended_sample_start, 550.0)
        self.assertAlmostEqual(transitions[1].recommended_sample_start, 850.0)


class PiecewiseModelTests(unittest.TestCase):
    def test_simplifies_regions_when_one_affine_fit_is_accurate(self):
        samples = [
            observed_anchor(100, -0.1, 0),
            observed_anchor(200, -0.1, 10),
            observed_anchor(300, -1.0, 20),
            observed_anchor(400, -1.0, 30),
            observed_anchor(500, 0.6, 40),
            observed_anchor(600, 0.6, 50),
        ]
        model = fit_piecewise_model(samples, cue_count=60)
        self.assertTrue(model.safe)
        self.assertEqual(model.kind, "piecewise")
        self.assertEqual(len(model.segments), 2)
        self.assertLess(model.segments[0].p90_residual, 0.4)
        self.assertAlmostEqual(model.segments[1].offset, 0.6, delta=0.05)

    def test_single_bad_timestamp_does_not_create_segment(self):
        samples = [observed_anchor(100, 0.2, 0, 20), observed_anchor(300, 0.2, 20, 20)]
        samples[0].cue_observations[7].offset = 7.0
        model = fit_piecewise_model(samples, cue_count=40)
        self.assertTrue(model.safe)
        self.assertEqual(len(model.segments), 1)

    def test_many_bad_timestamps_still_fail_residual_gate(self):
        samples = [observed_anchor(100, 0.2, 0, 20), observed_anchor(300, 0.2, 20, 20)]
        for sample in samples:
            for index, observation in enumerate(sample.cue_observations):
                if index % 2:
                    observation.offset += 2.0
        model = fit_piecewise_model(samples, cue_count=40)
        self.assertFalse(model.safe)

    def test_sparse_affine_evidence_still_requires_dense_sampling(self):
        samples = [observed_anchor(100, 0.0, 0), observed_anchor(500, 2.0, 40)]
        model = fit_piecewise_model(samples, cue_count=60)
        self.assertTrue(model.safe)
        self.assertFalse(sampling_is_dense_enough(samples, duration=700, max_gap=160))

    def test_piecewise_model_fits_large_smooth_drift(self):
        samples = [
            observed_anchor(100, 0.0, 0, 15),
            observed_anchor(300, 0.0, 15, 15),
        ]
        for sample in samples:
            for observation in sample.cue_observations:
                observation.offset = 5.0 + 0.02 * observation.subtitle_start
        model = fit_piecewise_model(samples, cue_count=30)
        self.assertTrue(model.safe)
        self.assertEqual(len(model.segments), 1)
        self.assertAlmostEqual(model.segments[0].slope, 0.02, places=4)

    def test_acceptable_affine_region_is_not_oversegmented(self):
        samples = [
            observed_anchor(100, 0.0, 0, 15),
            observed_anchor(300, 0.0, 15, 15),
        ]
        for sample in samples:
            for observation in sample.cue_observations:
                observation.offset = 4.0 + 0.025 * observation.subtitle_start
                if observation.cue_index % 7 == 0:
                    observation.offset += 0.8
        model = fit_piecewise_model(samples, cue_count=30)
        self.assertTrue(model.safe)
        self.assertEqual(len(model.segments), 1)

    def test_piecewise_renderer_shifts_each_region(self):
        content = (
            "1\n00:00:10,000 --> 00:00:11,000\nOne.\n\n"
            "2\n00:00:20,000 --> 00:00:21,000\nTwo.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.srt"
            path.write_text(content, encoding="utf-8")
            cues = parse_srt(path)
        model = PiecewiseModel(
            "piecewise",
            True,
            [
                PiecewiseSegment(0, 0, -1.0, 10, 0.1, 0.2),
                PiecewiseSegment(1, 1, 2.0, 10, 0.1, 0.2),
            ],
            0,
            "test",
        )
        rendered = render_piecewise_srt(cues, model)
        self.assertIn("00:00:09,000 --> 00:00:10,000", rendered)
        self.assertIn("00:00:22,000 --> 00:00:23,000", rendered)


class SamplingTests(unittest.TestCase):
    def test_vad_moves_probe_to_nearby_speech_rich_window(self):
        intervals = [SpeechInterval(80.0, 90.0), SpeechInterval(92.0, 98.0)]
        adjusted = adjust_probe_to_speech(
            60.0, intervals, duration=200.0, window=20.0
        )
        self.assertGreater(adjusted, 60.0)
        self.assertGreater(
            speech_seconds_in_window(intervals, adjusted, adjusted + 20.0),
            speech_seconds_in_window(intervals, 60.0, 80.0),
        )

    def test_vad_keeps_probe_when_no_speech_map_is_available(self):
        self.assertEqual(
            adjust_probes_to_speech([0.0, 50.0], [], duration=100.0, window=20.0),
            [0.0, 50.0],
        )

    def test_vad_can_pin_literal_media_edges(self):
        intervals = [SpeechInterval(40.0, 90.0)]
        self.assertEqual(
            adjust_probes_to_speech(
                [0.0, 80.0],
                intervals,
                duration=100.0,
                window=20.0,
                preserve_media_edges=True,
            ),
            [0.0, 80.0],
        )

    def test_default_samples_cover_episode_edges(self):
        starts = default_sample_starts(duration=1300, window=45, count=5)
        self.assertEqual(starts[0], 0.0)
        self.assertEqual(starts[-1], 1255.0)

    def test_fills_required_coverage_before_refining_jump(self):
        samples = [anchor(100, 0.0), anchor(400, 2.0), anchor(700, 2.0)]
        probes = propose_auto_probes(samples, duration=1000, window=45, max_gap=160)
        self.assertIn(250.0, probes)
        self.assertIn(550.0, probes)

    def test_density_includes_episode_edges(self):
        samples = [anchor(50, 0.0), anchor(180, 0.0), anchor(310, 0.0)]
        self.assertTrue(sampling_is_dense_enough(samples, duration=430, max_gap=160))
        self.assertFalse(sampling_is_dense_enough(samples, duration=600, max_gap=160))

    def test_rejected_middle_probe_does_not_fill_a_coverage_gap(self):
        samples = [anchor(0, 0.0), anchor(130, 0.0, False), anchor(260, 0.0)]
        self.assertFalse(
            sampling_is_dense_enough(samples, duration=430, max_gap=160)
        )

    def test_failed_gap_midpoint_automatically_probes_both_sides(self):
        samples = [anchor(0, 0.0), anchor(130, 0.0, False), anchor(260, 0.0)]
        probes = propose_auto_probes(samples, duration=305, window=45, max_gap=160)
        self.assertIn(65.0, probes)
        self.assertIn(195.0, probes)
        self.assertNotIn(130.0, probes)

    def test_semantic_edges_require_first_and_last_subtitle_cues(self):
        samples = [
            observed_anchor(0, 0.0, 0),
            observed_anchor(130, 0.0, 10),
            observed_anchor(260, 0.0, 30),
            observed_anchor(385, 0.0, 50),
        ]
        self.assertTrue(
            sampling_is_dense_enough(
                samples, duration=430, max_gap=160, cue_count=60
            )
        )
        samples[0].cue_observations = samples[0].cue_observations[6:]
        self.assertFalse(
            sampling_is_dense_enough(
                samples, duration=430, max_gap=160, cue_count=60
            )
        )

    def test_semantic_edges_ignore_non_dialogue_cues(self):
        samples = [
            observed_anchor(0, 0.0, 5, 10),
            observed_anchor(200, 0.0, 45, 10),
        ]
        eligible = list(range(5, 55))
        self.assertEqual(
            edge_cues_are_covered(
                samples,
                cue_count=60,
                tolerance=0,
                eligible_cue_indices=eligible,
            ),
            (True, True),
        )

    def test_missing_opening_match_walks_forward(self):
        samples = [
            anchor(0, 0.0, False),
            anchor(36, 0.0, False),
            observed_anchor(313.75, 0.0, 20),
            observed_anchor(627.5, 0.0, 30),
            observed_anchor(941.25, 0.0, 40),
            observed_anchor(1255, 0.0, 50),
        ]
        probes = propose_auto_probes(
            samples,
            duration=1300,
            window=45,
            max_gap=400,
            cue_count=60,
        )
        self.assertEqual(probes[0], 72.0)

    def test_missing_ending_match_walks_backward(self):
        missing_ending = anchor(1255, 0.0, False)
        samples = [
            observed_anchor(0, 0.0, 0),
            observed_anchor(313.75, 0.0, 10),
            observed_anchor(627.5, 0.0, 20),
            observed_anchor(941.25, 0.0, 30),
            missing_ending,
        ]
        probes = propose_auto_probes(
            samples,
            duration=1300,
            window=45,
            max_gap=400,
            cue_count=60,
        )
        self.assertEqual(probes[0], 1219.0)

    def test_reuse_rejects_changed_subtitle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            media = root / "episode.mkv"
            subtitle = root / "episode.en.srt"
            report = root / "report.json"
            media.write_bytes(b"media")
            subtitle.write_text("original", encoding="utf-8")
            report.write_text(
                json.dumps(
                    {
                        "media": str(media),
                        "subtitle": str(subtitle),
                        "subtitle_sha256": hashlib.sha256(b"original").hexdigest(),
                        "sample_window_seconds": 45,
                        "anchors": [],
                    }
                ),
                encoding="utf-8",
            )
            subtitle.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Subtitle changed"):
                reusable_anchors(report, media, subtitle)


class SrtTests(unittest.TestCase):
    def test_render_preserves_text(self):
        content = (
            "1\n00:00:01,000 --> 00:00:02,000\n<i>Hello.</i>\n\n"
            "2\n00:00:03,000 --> 00:00:04,000\nWorld.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.srt"
            path.write_text(content, encoding="utf-8")
            cues = parse_srt(path)
        model = fit_timing_model(
            [anchor(100, -0.5), anchor(500, -0.5), anchor(900, -0.5)]
        )
        rendered = render_srt(cues, model)
        self.assertIn("00:00:00,500 --> 00:00:01,500", rendered)
        self.assertIn("<i>Hello.</i>", rendered)
        self.assertIn("World.", rendered)

    def test_transactional_in_place_install(self):
        content = (
            "1\n00:00:10,000 --> 00:00:11,000\nOne.\n\n"
            "2\n00:00:20,000 --> 00:00:21,000\nTwo.\n"
        )
        shifted = (
            "1\n00:00:09,500 --> 00:00:10,500\nOne.\n\n"
            "2\n00:00:19,500 --> 00:00:20,500\nTwo.\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.en.srt"
            path.write_text(content, encoding="utf-8")
            original = parse_srt(path)
            install_in_place(path, original, shifted, media_duration=30)
            self.assertEqual(path.read_text(encoding="utf-8"), shifted)
            self.assertFalse(
                path.with_name(".episode.en.srt.cuesync.tmp").exists()
            )


class CliErrorTests(unittest.TestCase):
    def test_expected_failure_has_stable_exit_code_without_traceback(self):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["cuesync", "media.mkv", "sub.srt"]),
            patch("cuesync.cli.sync_main", side_effect=DependencyError("ffmpeg missing")),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 3)
        self.assertEqual(stderr.getvalue(), "CueSync error: ffmpeg missing\n")

    def test_keyboard_interrupt_returns_shell_standard_status(self):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["cuesync"]),
            patch("cuesync.cli.sync_main", side_effect=KeyboardInterrupt),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 130)
        self.assertEqual(stderr.getvalue(), "CueSync interrupted.\n")


if __name__ == "__main__":
    unittest.main()
