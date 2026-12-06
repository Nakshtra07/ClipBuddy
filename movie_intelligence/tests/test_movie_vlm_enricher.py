"""
Tests for Queued NVIDIA VLM Movie Enricher & De-Hardcoded MacroScene Analyzer
File: movie_intelligence/tests/test_movie_vlm_enricher.py
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from movie_intelligence.dialogue_engine import UtteranceTurn, WordTimestamp
from movie_intelligence.macro_scene_analyzer import (
    MacroScene,
    MacroSceneEnvironmentAnalyzer,
    NarrativeCandidateWindow,
)
from movie_intelligence.movie_vlm_enricher import (
    DEFAULT_MOVIE_VLM_MODEL,
    _parse_env_file_for_key,
    choose_best_nonblack_frame_index,
    enrich_candidates_queued,
    infer_movie_title_from_path,
)


@dataclass
class _StubShot:
    shot_index: int
    start_ms: int
    end_ms: int
    mean_motion: float = 3.2
    color_hist: np.ndarray = None  # type: ignore

    def __post_init__(self):
        if self.color_hist is None:
            self.color_hist = np.ones(8, dtype=np.float32) / np.sqrt(8.0)


def test_macro_scene_has_no_avengers_2012_hardcode_and_scores_varied():
    # Specifically test the 7550s-7750s band that previously triggered Avengers-2012 "Close it" / "shawarma"
    shots = [
        _StubShot(shot_index=0, start_ms=7550_000, end_ms=7600_000, mean_motion=2.2),
        _StubShot(shot_index=1, start_ms=7600_000, end_ms=7660_000, mean_motion=4.0),
        _StubShot(shot_index=2, start_ms=7660_000, end_ms=7710_000, mean_motion=1.8),
        _StubShot(shot_index=3, start_ms=8000_000, end_ms=8045_000, mean_motion=12.5),
    ]
    utterances = [
        UtteranceTurn(
            utterance_id=0,
            start_ms=7555_000,
            end_ms=7560_000,
            speaker_id="SPK_1",
            text="You have the power to destroy the stone.",
            words=[WordTimestamp("You", 7555_000, 7555_400, 0.99)],
            is_provocative=True,
        ),
        UtteranceTurn(
            utterance_id=1,
            start_ms=7701_000,
            end_ms=7706_000,
            speaker_id="SPK_2",
            text="You could never hurt me. I just feel you.",
            words=[WordTimestamp("feel", 7704_000, 7706_000, 0.99)],
            is_provocative=False,
        ),
    ]

    macros = [
        MacroScene(
            scene_id=1,
            start_shot_idx=0,
            end_shot_idx=2,
            start_s=7550.0,
            end_s=7710.0,
            duration_s=160.0,
            dialogue_count=2,
            first_utterance=utterances[0].text,
            last_utterance=utterances[1].text,
            mean_motion=2.67,
            peak_motion=4.0,
            environment_change_confidence=0.92,
            is_action_setpiece=False,
        ),
        MacroScene(
            scene_id=2,
            start_shot_idx=3,
            end_shot_idx=3,
            start_s=8000.0,
            end_s=8045.0,
            duration_s=45.0,
            dialogue_count=0,
            first_utterance=None,
            last_utterance=None,
            mean_motion=12.5,
            peak_motion=12.5,
            environment_change_confidence=0.92,
            is_action_setpiece=True,
        ),
    ]

    candidates = MacroSceneEnvironmentAnalyzer.derive_candidates_from_macro_scenes(
        macro_scenes=macros,
        shots=shots,
        utterances=utterances,
        telemetry=None,
    )
    assert len(candidates) == 2
    joined = " ".join(f"{c.title} {c.rationale} {c.hook_text}" for c in candidates)
    assert "Close it" not in joined
    assert "shawarma" not in joined.lower()
    assert "Battle of New York" not in joined
    assert all(c.virality_score < 98.0 for c in candidates), "Scores must not saturate at hardcoded 98.0"


def test_infer_movie_title_from_path():
    assert (
        infer_movie_title_from_path("D:/Movies/Avengers.Infinity.War.2018.1080p.BluRay.x264-[YTS.AM].mp4")
        == "Avengers Infinity War (2018)"
    )
    assert infer_movie_title_from_path("/tmp/Inception_2010_REMASTERED_4K.mkv") == "Inception (2010)"


def test_parse_env_file_strips_quotes_and_skips_placeholder(tmp_path):
    p = tmp_path / "agent.env"
    p.write_text('NVIDIA_API_KEY=\'<YOUR_API_KEY>\'\n', encoding="utf-8")
    assert _parse_env_file_for_key(p, "NVIDIA_API_KEY") is None

    p.write_text('export NVIDIA_API_KEY="nvapi-test-token-value-12345"\n', encoding="utf-8")
    assert _parse_env_file_for_key(p, "NVIDIA_API_KEY") == "nvapi-test-token-value-12345"


def test_choose_best_nonblack_frame_skips_black_frame(tmp_path):
    dark = tmp_path / "f0.jpg"
    bright = tmp_path / "f1.jpg"
    Image.new("RGB", (64, 36), color=(2, 2, 2)).save(dark, format="JPEG")
    img_b = Image.new("RGB", (64, 36), color=(90, 120, 150))
    for x in range(10, 50, 4):
        img_b.putpixel((x, 18), (240, 220, 180))
    img_b.save(bright, format="JPEG")

    # Even if VLM requested dark frame 0, helper must pick bright frame 1
    assert choose_best_nonblack_frame_index([dark, bright], preferred_idx=0) == 1


def test_queued_vlm_enrichment_processes_all_48_in_waves_of_12(tmp_path):
    # Create dummy JPEG frame files
    def _fake_extract(movie_path, cand_start_s, cand_end_s, thumb_dir, **kwargs):
        thumb_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for idx in range(5):
            fp = thumb_dir / f"s_{int(cand_start_s)}_{idx}.jpg"
            if not fp.exists():
                Image.new("RGB", (64, 36), color=(80 + idx * 10, 90, 120)).save(fp, format="JPEG")
            paths.append(fp)
        return paths, paths[1]

    cands = [
        NarrativeCandidateWindow(
            macro_scene_id=i + 1,
            start_shot_idx=i * 3,
            end_shot_idx=i * 3 + 2,
            start_s=float(i * 60 + 10),
            end_s=float(i * 60 + 55),
            duration_s=45.0,
            hook_text=f'"Hook {i}"',
            hook_start_s=float(i * 60 + 10),
            payoff_text=f'"Payoff {i}"',
            payoff_end_s=float(i * 60 + 55),
            category="Visceral Action",
            title=f"Raw {i}",
            rationale="Raw",
            closure_score=85.0,
            virality_score=78.0 - (i * 0.1),
        )
        for i in range(48)
    ]

    in_flight = 0
    max_in_flight = 0
    seen_calls = 0
    lock = threading.Lock()

    class _FakeResp:
        def __init__(self, status_code, body, headers=None):
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self.text = json.dumps(body)

        def json(self):
            return self._body

    class _FakeRequests:
        def post(self, url, headers=None, json=None, timeout=None):
            nonlocal in_flight, max_in_flight, seen_calls
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                call_num = seen_calls
                seen_calls += 1

            time.sleep(0.01)
            try:
                user_txt = json["messages"][1]["content"][0]["text"]
                # Verify single candidate isolation & model choice
                assert json["model"] == DEFAULT_MOVIE_VLM_MODEL
                assert user_txt.count("CLIP WINDOW:") == 1

                # Simulate one rate limit 429 + one payload trim 413 cleanly
                if call_num == 3:
                    return _FakeResp(429, {"error": "rate_limit"}, headers={"Retry-After": "0.01"})
                if call_num == 7 and len(json["messages"][1]["content"]) > 4:
                    return _FakeResp(413, {"error": "payload too large"})

                is_junk = "2830.0s ->" in user_txt  # last candidate #48 simulated as credits
                vlm_json = {
                    "title": f"Character Showdown #{call_num}",
                    "description": f"Heroes clash cleanly in sequence #{call_num} with clear narrative stakes.",
                    "hook": "Watch out!",
                    "category": "Dramatic Confrontation",
                    "characters": ["Iron Man", "Doctor Strange"],
                    "hero_frame_index": 2,
                    "visual_hook_score": 88,
                    "narrative_clarity_score": 84,
                    "stakes_score": 86,
                    "payoff_score": 82,
                    "is_logos_or_credits": is_junk,
                }
                return _FakeResp(
                    200,
                    {"choices": [{"message": {"content": json.dumps(vlm_json) if False else __import__("json").dumps(vlm_json)}}]},
                )
            finally:
                with lock:
                    in_flight -= 1

    progress_events = []

    def _on_prog(pct, stage, txt):
        progress_events.append((pct, stage, txt))

    movie_file = tmp_path / "Avengers.Infinity.War.2018.1080p.mp4"
    movie_file.write_bytes(b"fake")

    with patch("movie_intelligence.movie_vlm_enricher.extract_candidate_keyframes", side_effect=_fake_extract):
        out = enrich_candidates_queued(
            candidates=cands,
            utterances=[],
            movie_path=movie_file,
            meta={"active_y1": 0, "active_y2": 1080, "height": 1080},
            work_dir=tmp_path / ".cache",
            batch_size=12,
            max_workers=2,
            inter_batch_cooldown_sec=0.01,
            api_key="nvapi-unit-test-fake-token",
            progress_callback=_on_prog,
            requests_lib=_FakeRequests(),
        )

    assert len(out) == 48, "All 48 candidates must be preserved"
    assert max_in_flight <= 2, f"Concurrency exceeded bounded worker cap: {max_in_flight}"
    assert all(c.thumbnail_path is not None for c in out)
    assert any("Wave 4/4" in txt for _, stg, txt in progress_events if stg == "vlm_queue")
    # Candidate #48 flagged as credits must be ranked last with heavily reduced virality
    assert out[-1].virality_score <= 18.0
    assert out[0].characters == ["Iron Man", "Doctor Strange"]
    assert out[0].vlm_model == DEFAULT_MOVIE_VLM_MODEL

    # Verify force_refresh=True bypasses existing disk cache and re-queries all items
    seen_calls = 0
    with patch("movie_intelligence.movie_vlm_enricher.extract_candidate_keyframes", side_effect=_fake_extract):
        out_refreshed = enrich_candidates_queued(
            candidates=out[:12],
            utterances=[],
            movie_path=movie_file,
            meta={"active_y1": 0, "active_y2": 1080, "height": 1080},
            work_dir=tmp_path / ".cache",
            batch_size=12,
            max_workers=2,
            inter_batch_cooldown_sec=0.0,
            api_key="nvapi-unit-test-fake-token",
            requests_lib=_FakeRequests(),
            force_refresh=True,
        )
    assert len(out_refreshed) == 12
    assert seen_calls >= 12, f"Expected force_refresh=True to re-run VLM on all 12 items, saw {seen_calls}"


def test_silent_action_held_intact_without_dialogue_chopping():
    # Simulate a 75s high-motion zero-dialogue combat sequence across 6 camera cuts (each 12.5s)
    # Previously, dialogue_gap >= 12s chopped this every 24s into discarded fragments.
    shots = [
        _StubShot(
            shot_index=i,
            start_ms=i * 12_500,
            end_ms=(i + 1) * 12_500,
            mean_motion=8.2,
            color_hist=np.array([0.4, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1], dtype=np.float32),
        )
        for i in range(6)
    ]
    macros = MacroSceneEnvironmentAnalyzer.segment_movie_into_macro_scenes(
        shots=shots,
        utterances=[],  # ZERO dialogue / subtitles
        min_scene_dur_s=24.0,
        max_turn_gap_s=7.5,
    )
    assert len(macros) == 1, f"Continuous silent fight must stay unified, got {len(macros)} segments"
    assert macros[0].duration_s >= 70.0
    assert macros[0].is_action_setpiece is True

    cands = MacroSceneEnvironmentAnalyzer.derive_candidates_from_macro_scenes(
        macro_scenes=macros,
        shots=shots,
        utterances=[],
    )
    assert len(cands) == 1
    assert cands[0].category == "Visceral Action"
    assert cands[0].virality_score >= 70.0, f"Pure action scored too low: {cands[0].virality_score}"


def test_merge_kinetic_action_candidates_recovers_missing_silent_fights():
    from movie_intelligence.movie_scene_engine import CandidateSceneWindow

    existing = [
        NarrativeCandidateWindow(
            macro_scene_id=1,
            start_shot_idx=0,
            end_shot_idx=3,
            start_s=10.0,
            end_s=70.0,
            duration_s=60.0,
            hook_text='"Hold on!"',
            hook_start_s=10.0,
            payoff_text='"Done."',
            payoff_end_s=70.0,
            category="Conversational",
            title="Existing dialogue",
            rationale="Dialogue scene",
            closure_score=88.0,
            virality_score=80.0,
        )
    ]
    kinetic = [
        # Overlaps existing [10..70] -> must NOT duplicate
        CandidateSceneWindow(0, 0, 3, 12_000, 68_000, 12_000, 68_000, 80.0, 75.0, 82.0, 78.0, 79.0),
        # Uncovered pure-action sequence [300..365] -> MUST be recovered!
        CandidateSceneWindow(1, 4, 8, 300_000, 365_000, 300_000, 365_000, 85.0, 84.0, 86.0, 82.0, 84.5),
    ]
    shots = [
        _StubShot(shot_index=i, start_ms=i * 15_000, end_ms=(i + 1) * 15_000, mean_motion=7.5)
        for i in range(9)
    ]

    merged = MacroSceneEnvironmentAnalyzer.merge_kinetic_action_candidates(
        macro_candidates=existing,
        kinetic_windows=kinetic,
        shots=shots,
        utterances=[],
        telemetry=None,
        max_narrative_s=1000.0,
    )
    assert len(merged) == 2
    recovered = [c for c in merged if c.start_s >= 299.0]
    assert len(recovered) == 1
    assert recovered[0].category == "Visceral Action"
    assert "PURE VISUAL ACTION SEQUENCE" in recovered[0].hook_text


def test_vlm_filler_downweighted_below_essential_threshold(tmp_path):
    from movie_intelligence.movie_vlm_enricher import _apply_vlm_to_candidate

    fp = tmp_path / "f0.jpg"
    Image.new("RGB", (64, 36), color=(100, 100, 100)).save(fp, format="JPEG")
    cand = NarrativeCandidateWindow(
        macro_scene_id=1, start_shot_idx=0, end_shot_idx=2, start_s=100.0, end_s=140.0,
        duration_s=40.0, hook_text="Test", hook_start_s=100.0, payoff_text="End",
        payoff_end_s=140.0, category="Conversational", title="Walk", rationale="Desc",
        closure_score=80.0, virality_score=76.0,
    )
    _apply_vlm_to_candidate(
        cand,
        {
            "title": "Slow Walking Transition Hallway",
            "description": "Characters walk down a corridor with no hook or conflict.",
            "hook": "Walking scene",
            "category": "Conversational",
            "characters": [],
            "hero_frame_index": 0,
            "visual_hook_score": 45,
            "narrative_clarity_score": 50,
            "stakes_score": 40,
            "payoff_score": 45,
            "is_logos_or_credits": False,
            "is_filler_or_transition": True,
        },
        [fp],
        DEFAULT_MOVIE_VLM_MODEL,
    )
    assert cand.virality_score < 58.0, f"Filler scene should score below 58.0, got {cand.virality_score}"
