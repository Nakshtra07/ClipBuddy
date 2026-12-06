"""
Movie Intelligence Engine — Macro-Scene Environment & Payoff Analyzer
File: movie_intelligence/macro_scene_analyzer.py

Solves premature narrative amputation by grouping atomic camera cuts into
thematic, environmental Macro Scenes (analogous to the Podcast Scene Intelligence).
Ensures candidate scene endings extend to the true environment transition / conversational
completion (e.g., Tony waking up alive and concluding with the team before the scene cuts away).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MacroScene:
    scene_id: int
    start_shot_idx: int
    end_shot_idx: int
    start_s: float
    end_s: float
    duration_s: float
    dialogue_count: int
    first_utterance: Optional[str]
    last_utterance: Optional[str]
    mean_motion: float
    peak_motion: float
    environment_change_confidence: float
    is_action_setpiece: bool


@dataclass
class NarrativeCandidateWindow:
    macro_scene_id: int
    start_shot_idx: int
    end_shot_idx: int
    start_s: float
    end_s: float
    duration_s: float
    hook_text: str
    hook_start_s: float
    payoff_text: str
    payoff_end_s: float
    category: str
    title: str
    rationale: str
    closure_score: float
    virality_score: float
    thumbnail_path: Optional[str] = None
    storyboard_paths: List[str] = field(default_factory=list)
    characters: List[str] = field(default_factory=list)
    vlm_model: Optional[str] = None
    vlm_hook_score: Optional[float] = None
    vlm_clarity_score: Optional[float] = None
    vlm_stakes_score: Optional[float] = None
    vlm_payoff_score: Optional[float] = None


def _utt_field(utt: Any, name: str, default: Any = None) -> Any:
    return getattr(utt, name, utt.get(name, default) if isinstance(utt, dict) else default)


def _shot_field(shot: Any, name: str, default: Any = 0) -> Any:
    return getattr(shot, name, shot.get(name, default) if isinstance(shot, dict) else default)


def _clean_quote_text(text: str) -> str:
    return " ".join((text or "").replace("\n", " ").split()).strip(" \t\n\r\"'")


def _score_candidate_telemetry_and_closure(
    cand_start: float,
    cand_end: float,
    is_action: bool,
    mean_motion: float,
    peak_motion: float,
    window_utts: List[Any],
    shots: List[Any],
    start_shot_idx: int,
    end_shot_idx: int,
    telemetry: Optional[Dict[str, np.ndarray]],
) -> Tuple[float, float]:
    """
    Computes an unsaturated local virality score (roughly 60-94 pre-VLM) using
    2Hz multimodal telemetry + dialogue density + optimal duration + closure integrity.
    """
    dur = max(1.0, cand_end - cand_start)
    # 1. Telemetry energy & escalation curve (un-saturated)
    ten_score = 0.0
    if telemetry is not None and "tension" in telemetry and len(telemetry["tension"]) > 0:
        t_arr = telemetry["tension"]
        n_bins = len(t_arr)
        b0 = max(0, min(n_bins - 1, int(cand_start * 2)))
        b1 = max(b0 + 1, min(n_bins, int(cand_end * 2)))
        sl = t_arr[b0:b1]
        peak95 = float(np.percentile(sl, 95))
        mean_t = float(np.mean(sl))
        hook_end = max(1, min(len(sl), int(len(sl) * 0.2)))
        hook_mean = float(np.mean(sl[:hook_end]))
        payoff_start = max(0, int(len(sl) * 0.65))
        payoff_peak = float(np.max(sl[payoff_start:])) if payoff_start < len(sl) else peak95
        raw_t = 0.35 * peak95 + 0.30 * mean_t + 0.20 * hook_mean + 0.15 * payoff_peak
        # Map typical z-composite range [-0.5 .. +2.5] smoothly into [0 .. 20]
        ten_score = float(np.clip((raw_t + 0.4) * 7.2, 0.0, 20.0))
    else:
        mot_factor = np.log1p(max(0.0, mean_motion)) * 4.5 + np.log1p(max(0.0, peak_motion)) * 2.1
        ten_score = float(np.clip(mot_factor, 0.0, 18.0))

    # 2. Dialogue hook / provocative exchange OR pure kinetic/LFE action intensity (no bias against silent action)
    prov_count = sum(1 for u in window_utts if _utt_field(u, "is_provocative", False) or _utt_field(u, "is_question", False))
    utt_density = min(1.0, len(window_utts) / max(3.0, dur / 7.5))
    dial_score = min(12.0, utt_density * 7.0 + min(5, prov_count) * 1.1)

    kinetic_score = min(12.0, max(0.0, mean_motion - 2.2) * 1.65 + max(0.0, peak_motion - 8.0) * 0.35)
    if telemetry is not None and "lfe_z" in telemetry and len(telemetry["lfe_z"]) > 0:
        n_lfe = len(telemetry["lfe_z"])
        lb0 = max(0, min(n_lfe - 1, int(cand_start * 2)))
        lb1 = max(lb0 + 1, min(n_lfe, int(cand_end * 2)))
        lfe_p90 = float(np.percentile(telemetry["lfe_z"][lb0:lb1], 90))
        flux_p90 = float(np.percentile(telemetry["flux_z"][lb0:lb1], 90)) if "flux_z" in telemetry and len(telemetry["flux_z"]) == n_lfe else 0.0
        acoustic_action = 4.2 + max(0.0, lfe_p90) * 2.5 + max(0.0, flux_p90) * 1.6 + max(0.0, mean_motion - 2.0) * 0.9
        kinetic_score = min(12.0, max(kinetic_score, acoustic_action if (mean_motion >= 3.0 or lfe_p90 >= 0.7) else kinetic_score))
    engagement_score = max(dial_score, kinetic_score)

    # 3. Short-form duration sweet-spot (40s-125s highest retention)
    if 40.0 <= dur <= 125.0:
        dur_bonus = 6.0
    elif 28.0 <= dur <= 165.0:
        dur_bonus = 4.0
    else:
        dur_bonus = 1.5

    # 4. Deterministic narrative closure score (no hardcoded 96.0!)
    closure = 76.0
    if window_utts:
        first_txt = _clean_quote_text(str(_utt_field(window_utts[0], "text", "")))
        last_u = window_utts[-1]
        last_txt = _clean_quote_text(str(_utt_field(last_u, "text", "")))
        last_end_s = float(_utt_field(last_u, "end_ms", 0)) / 1000.0
        tail_gap = cand_end - last_end_s

        if last_txt.endswith((".", "!", "?", ".”", "!”", "?”")):
            closure += 8.0
        elif len(last_txt.split()) >= 4:
            closure -= 4.0
        else:
            closure -= 9.0

        if first_txt and first_txt[0].isupper():
            closure += 3.0
        else:
            closure -= 4.0

        if 0.6 <= tail_gap <= 6.0:
            closure += 6.0
        elif tail_gap < 0.2:
            closure -= 6.0
    else:
        # Non-dialogue action scene: check motion settle at terminal shot
        if 0 <= end_shot_idx < len(shots):
            end_mot = float(_shot_field(shots[end_shot_idx], "mean_motion", 0.0))
            closure += 10.0 if end_mot < max(3.0, mean_motion * 0.75) else 2.0

    # Reward boundary snapped near shot end
    if 0 <= end_shot_idx < len(shots):
        shot_end_s = float(_shot_field(shots[end_shot_idx], "end_ms", 0)) / 1000.0
        if abs(shot_end_s - cand_end) <= 1.2:
            closure += 4.0

    closure_score = round(float(np.clip(closure, 62.0, 98.0)), 1)

    base = 56.0 if is_action else 55.0
    closure_bonus = (closure_score - 70.0) * 0.16
    virality = float(np.clip(base + ten_score + engagement_score + dur_bonus + closure_bonus, 60.0, 95.0))
    return round(virality, 1), closure_score


class MacroSceneEnvironmentAnalyzer:
    """
    Analyzes visual continuity, color space shifts, and dialogue interaction units
    to segment a full feature film into cohesive Macro Scenes.
    """

    @staticmethod
    def segment_movie_into_macro_scenes(
        shots: List[Any],
        utterances: List[Any],
        min_scene_dur_s: float = 24.0,
        max_turn_gap_s: float = 7.5,
        max_narrative_s: Optional[float] = None,
        telemetry: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[MacroScene]:
        """
        Partitions atomic shots into cohesive Macro Scenes where:
          1. Dialogue interaction is ongoing (gap between turns < max_turn_gap_s).
          2. Visual environment / setting remains consistent.
          3. Transitions are marked by environment color shifts, dialogue lulls, or fades.
          4. Shots past `max_narrative_s` (end credits) are excluded.
        """
        if max_narrative_s is not None and shots:
            valid_shots = [
                sh for sh in shots
                if (_shot_field(sh, "start_ms", 0) / 1000.0) < max_narrative_s
            ]
        else:
            valid_shots = list(shots)

        n_shots = len(valid_shots)
        if n_shots < 2:
            return []

        shots = valid_shots
        macro_cuts = [0]

        for i in range(1, n_shots - 1):
            s_prev = shots[i - 1]
            s_curr = shots[i]
            t_curr_start = _shot_field(s_curr, "start_ms", 0) / 1000.0

            # 1. Check if speech is actively crossing this cut
            speech_active = False
            for u in utterances:
                u_st = _utt_field(u, "start_ms", 0) / 1000.0
                u_et = _utt_field(u, "end_ms", 0) / 1000.0
                if u_st <= t_curr_start <= u_et:
                    speech_active = True
                    break

            if speech_active:
                continue

            # 2. Check dialogue gap around this cut
            t_curr_ms = int(t_curr_start * 1000)
            utts_before = [u for u in utterances if _utt_field(u, "end_ms", 0) <= t_curr_ms]
            utts_after = [u for u in utterances if _utt_field(u, "start_ms", 0) >= t_curr_ms]

            dialogue_gap = 999.0
            if utts_before and utts_after:
                u_b_end = _utt_field(utts_before[-1], "end_ms", 0) / 1000.0
                u_a_start = _utt_field(utts_after[0], "start_ms", 0) / 1000.0
                dialogue_gap = u_a_start - u_b_end

            # 3. Visual color similarity between adjacent shots
            h1 = np.array(_shot_field(s_prev, "color_hist", []))
            h2 = np.array(_shot_field(s_curr, "color_hist", []))
            norm1, norm2 = np.linalg.norm(h1), np.linalg.norm(h2)
            sim = float(np.dot(h1, h2) / (norm1 * norm2)) if (norm1 > 0 and norm2 > 0) else 0.5

            dur_prev = (_shot_field(s_prev, "end_ms", 0) - _shot_field(s_prev, "start_ms", 0)) / 1000.0
            mot_prev = float(_shot_field(s_prev, "mean_motion", 0.0))
            mot_curr = float(_shot_field(s_curr, "mean_motion", 0.0))
            t_last = _shot_field(shots[macro_cuts[-1]], "start_ms", 0) / 1000.0
            curr_seg_dur = t_curr_start - t_last

            # Hold uninterrupted silent action/fight sequences together unless scene setting changes sharply
            active_kinetic = (mot_prev >= 3.2 and mot_curr >= 2.8) or (mot_curr >= 5.5)
            if telemetry is not None and "lfe_z" in telemetry and len(telemetry["lfe_z"]) > 0:
                bin_i = max(0, min(len(telemetry["lfe_z"]) - 1, int(t_curr_start * 2)))
                if float(telemetry["lfe_z"][bin_i]) >= 0.7 or float(telemetry.get("flux_z", [0.0])[bin_i]) >= 0.8:
                    active_kinetic = True

            silence_cut = (dialogue_gap >= 12.0) and (not active_kinetic or curr_seg_dur >= 135.0)
            is_macro_cut = (
                (dialogue_gap >= max_turn_gap_s and sim < 0.84 and (not active_kinetic or curr_seg_dur >= 75.0))
                or silence_cut
                or (sim < 0.56 and dialogue_gap >= 4.0)
                or (dur_prev >= 12.0 and dialogue_gap >= 5.0 and not active_kinetic)
            )

            if is_macro_cut:
                if curr_seg_dur >= min_scene_dur_s:
                    macro_cuts.append(i)

        macro_cuts.append(n_shots - 1)

        # Build non-overlapping MacroScene objects
        macro_scenes: List[MacroScene] = []
        last_seg_idx = len(macro_cuts) - 2
        for idx in range(len(macro_cuts) - 1):
            i_start = macro_cuts[idx]
            i_end = macro_cuts[idx + 1] if idx == last_seg_idx else max(i_start, macro_cuts[idx + 1] - 1)

            s_start_shot = shots[i_start]
            s_end_shot = shots[i_end]

            t_st = _shot_field(s_start_shot, "start_ms", 0) / 1000.0
            t_et = _shot_field(s_end_shot, "end_ms", 0) / 1000.0

            scene_utts = []
            for u in utterances:
                u_st = _utt_field(u, "start_ms", 0) / 1000.0
                if t_st <= u_st <= t_et:
                    scene_utts.append(u)

            first_text = _utt_field(scene_utts[0], "text") if scene_utts else None
            last_text = _utt_field(scene_utts[-1], "text") if scene_utts else None

            shot_motions = [
                float(_shot_field(sh, "mean_motion", 0.0))
                for sh in shots[i_start : i_end + 1]
            ]
            mean_mot = float(np.mean(shot_motions)) if shot_motions else 0.0
            peak_mot = float(np.max(shot_motions)) if shot_motions else 0.0

            is_action = mean_mot > 4.5 or peak_mot > 14.0

            macro_scenes.append(
                MacroScene(
                    scene_id=idx + 1,
                    start_shot_idx=i_start,
                    end_shot_idx=i_end,
                    start_s=round(t_st, 2),
                    end_s=round(t_et, 2),
                    duration_s=round(t_et - t_st, 2),
                    dialogue_count=len(scene_utts),
                    first_utterance=first_text,
                    last_utterance=last_text,
                    mean_motion=round(mean_mot, 2),
                    peak_motion=round(peak_mot, 2),
                    environment_change_confidence=0.92,
                    is_action_setpiece=is_action,
                )
            )

        return macro_scenes

    @staticmethod
    def derive_candidates_from_macro_scenes(
        macro_scenes: List[MacroScene],
        shots: List[Any],
        utterances: List[Any],
        telemetry: Optional[Dict[str, np.ndarray]] = None,
        max_duration_s: float = 175.0,
    ) -> List[NarrativeCandidateWindow]:
        """
        Transforms Macro Scenes into complete, non-overlapping narrative candidate short windows.
        Trims leading opening studio-logo silence, snaps dialogue/shot boundaries cleanly,
        and derives grounded telemetry virality + deterministic closure scores with ZERO movie hardcodes.
        """
        from movie_intelligence.universal_guardian import UniversalBoundarySnapper

        candidates: List[NarrativeCandidateWindow] = []

        for s in macro_scenes:
            min_required = 20.0 if s.is_action_setpiece else 24.0
            if s.duration_s < min_required:
                continue

            scene_utts = [
                u for u in utterances
                if s.start_s <= (_utt_field(u, "start_ms", 0) / 1000.0) <= s.end_s
            ]

            cand_start = s.start_s
            cand_end = s.end_s
            start_shot = s.start_shot_idx
            end_shot = s.end_shot_idx

            # Trim dead studio-logo lead-in at start of film when dialogue begins > 25s in
            if cand_start < 15.0 and scene_utts:
                first_speech_s = _utt_field(scene_utts[0], "start_ms", 0) / 1000.0
                if (first_speech_s - cand_start) > 25.0 and (cand_end - first_speech_s) >= 24.0:
                    cand_start = max(cand_start, first_speech_s - 6.0)

            # Sub-segment overly long macro scenes by selecting the highest-tension sub-window
            if (cand_end - cand_start) > max_duration_s:
                if telemetry is not None and "tension" in telemetry and len(telemetry["tension"]) > 0:
                    t_arr = telemetry["tension"]
                    n_bins = len(t_arr)
                    win_bins = int(max_duration_s * 2)
                    b_lo = max(0, min(n_bins - 1, int(cand_start * 2)))
                    b_hi = max(b_lo + 1, min(n_bins, int(cand_end * 2)))
                    if (b_hi - b_lo) > win_bins:
                        best_sub_start_bin = b_lo
                        best_sub_score = -1e9
                        step = max(1, win_bins // 8)
                        for b in range(b_lo, b_hi - win_bins + 1, step):
                            sc = float(np.mean(t_arr[b : b + win_bins]) + 0.5 * np.max(t_arr[b : b + win_bins]))
                            if sc > best_sub_score:
                                best_sub_score = sc
                                best_sub_start_bin = b
                        cand_start = max(cand_start, best_sub_start_bin / 2.0)
                        cand_end = min(cand_end, cand_start + max_duration_s)
                    else:
                        cand_start = max(cand_start, cand_end - max_duration_s)
                else:
                    cand_start = max(cand_start, cand_end - max_duration_s)

            # Snap start & end to clean shot cuts & complete sentences (when utterances are objects)
            if shots and scene_utts and hasattr(shots[0], "start_ms") and hasattr(scene_utts[0], "start_ms"):
                snapped = UniversalBoundarySnapper.snap_boundaries(
                    candidate_start_s=cand_start,
                    candidate_end_s=cand_end,
                    shots=shots,
                    utterances=utterances,
                    lookahead_max_s=12.0,
                )
                # Keep length sane (don't expand over 190s)
                if 24.0 <= (snapped.snapped_end_s - snapped.snapped_start_s) <= max(195.0, max_duration_s + 20.0):
                    cand_start = max(s.start_s, snapped.snapped_start_s)
                    cand_end = min(s.end_s + 12.0, snapped.snapped_end_s)
                    start_shot = snapped.start_shot_idx
                    end_shot = snapped.end_shot_idx

            dur = cand_end - cand_start
            if dur < 20.0:
                continue

            # Extract utterances STRICTLY inside the final clipped window
            window_utts = [
                u for u in utterances
                if (_utt_field(u, "end_ms", 0) / 1000.0) >= cand_start
                and (_utt_field(u, "start_ms", 0) / 1000.0) <= cand_end
            ]

            substantive = [u for u in window_utts if len(str(_utt_field(u, "text", "")).split()) >= 3]
            first_u = substantive[0] if substantive else (window_utts[0] if window_utts else None)
            last_u = substantive[-1] if substantive else (window_utts[-1] if window_utts else None)

            if first_u is not None:
                hook_clean = _clean_quote_text(str(_utt_field(first_u, "text", "")))
                hook_text = f'"{hook_clean}"'
            else:
                hook_clean = "Intense visual sequence"
                hook_text = "HIGH-INTENSITY VISUAL SEQUENCE"

            if last_u is not None:
                payoff_clean = _clean_quote_text(str(_utt_field(last_u, "text", "")))
            else:
                payoff_clean = "Visual action resolution"

            category = "Visceral Action" if s.is_action_setpiece else "Conversational"

            # Clean grounded baseline title & synopsis (later upgraded by NVIDIA VLM when available)
            if window_utts:
                title_left = hook_clean[:36].rstrip() + ("..." if len(hook_clean) > 36 else "")
                title_right = payoff_clean[:44].rstrip() + ("..." if len(payoff_clean) > 44 else "")
                if title_left.lower() == title_right.lower():
                    title = title_left.capitalize()
                else:
                    title = f"{title_left.capitalize()} — {title_right.capitalize()}"
                desc = (
                    f"{category} scene ({int(cand_start)}s–{int(cand_end)}s, {len(window_utts)} dialogue turns). "
                    f"Opens on \"{hook_clean[:90]}\" and builds to \"{payoff_clean[:90]}\"."
                )
            else:
                title = f"Visual Action Sequence ({int(cand_start)}s – {int(cand_end)}s)"
                desc = (
                    f"High-intensity non-dialogue action sequence ({int(cand_start)}s–{int(cand_end)}s) "
                    f"with rapid visual choreography (mean motion {s.mean_motion:.1f}, peak {s.peak_motion:.1f})."
                )

            virality, closure_score = _score_candidate_telemetry_and_closure(
                cand_start=cand_start,
                cand_end=cand_end,
                is_action=(category == "Visceral Action"),
                mean_motion=s.mean_motion,
                peak_motion=s.peak_motion,
                window_utts=window_utts,
                shots=shots,
                start_shot_idx=start_shot,
                end_shot_idx=end_shot,
                telemetry=telemetry,
            )

            candidates.append(
                NarrativeCandidateWindow(
                    macro_scene_id=s.scene_id,
                    start_shot_idx=start_shot,
                    end_shot_idx=end_shot,
                    start_s=round(cand_start, 2),
                    end_s=round(cand_end, 2),
                    duration_s=round(dur, 2),
                    hook_text=hook_text,
                    hook_start_s=round(cand_start, 2),
                    payoff_text=f'"{payoff_clean}"' if window_utts else "Visual Resolution",
                    payoff_end_s=round(cand_end, 2),
                    category=category,
                    title=title,
                    rationale=desc,
                    closure_score=closure_score,
                    virality_score=virality,
                )
            )

        # Deduplicate overlapping windows strongly (>= 50% overlap suppressed)
        deduped: List[NarrativeCandidateWindow] = []
        for cand in candidates:
            is_dup = False
            for d in deduped:
                inter = max(0.0, min(cand.end_s, d.end_s) - max(cand.start_s, d.start_s))
                min_dur = max(1.0, min(cand.duration_s, d.duration_s))
                if (inter / min_dur) >= 0.45:
                    is_dup = True
                    break
            if not is_dup:
                deduped.append(cand)
        candidates = deduped

        # Sort strictly by virality score
        candidates.sort(key=lambda c: c.virality_score, reverse=True)
        return candidates

    @staticmethod
    def merge_kinetic_action_candidates(
        macro_candidates: List[NarrativeCandidateWindow],
        kinetic_windows: List[Any],
        shots: List[Any],
        utterances: List[Any],
        telemetry: Optional[Dict[str, np.ndarray]] = None,
        max_narrative_s: Optional[float] = None,
    ) -> List[NarrativeCandidateWindow]:
        """
        Recovers standalone pure-action / silent visual set pieces detected by
        MovieSceneEngine's 2Hz kinetic + LFE + cut-density arc finder whenever
        dialogue-driven macro-scene grouping missed or bypassed them.
        """
        merged = list(macro_candidates)
        next_macro_id = max((c.macro_scene_id for c in merged), default=0) + 1

        for kw in kinetic_windows:
            cand_start = round(float(_utt_field(kw, "trimmed_start_ms", 0)) / 1000.0, 2)
            cand_end = round(float(_utt_field(kw, "trimmed_end_ms", 0)) / 1000.0, 2)
            if max_narrative_s is not None and cand_start >= max_narrative_s:
                continue
            if max_narrative_s is not None:
                cand_end = min(cand_end, float(max_narrative_s))
            dur = round(cand_end - cand_start, 2)
            if dur < 20.0 or dur > 195.0:
                continue

            # Skip if already substantially covered (>= 40% overlap) by macro candidates
            overlaps = False
            for existing in merged:
                inter = max(0.0, min(cand_end, existing.end_s) - max(cand_start, existing.start_s))
                min_d = max(1.0, min(dur, existing.duration_s))
                if (inter / min_d) >= 0.40:
                    overlaps = True
                    break
            if overlaps:
                continue

            s_idx = int(_utt_field(kw, "start_shot_index", 0))
            e_idx = int(_utt_field(kw, "end_shot_index", max(0, len(shots) - 1)))
            if shots and 0 <= s_idx <= e_idx < len(shots):
                mots = [float(_shot_field(sh, "mean_motion", 0.0)) for sh in shots[s_idx : e_idx + 1]]
                mean_mot = float(np.mean(mots)) if mots else 4.0
                peak_mot = float(np.max(mots)) if mots else 8.0
            else:
                mean_mot, peak_mot = 4.5, 10.0

            window_utts = [
                u for u in utterances
                if (_utt_field(u, "end_ms", 0) / 1000.0) >= cand_start
                and (_utt_field(u, "start_ms", 0) / 1000.0) <= cand_end
            ]

            acoustic_imp = float(_utt_field(kw, "acoustic_impact", 0.0))
            tier2_comp = float(_utt_field(kw, "tier2_composite", 0.0))
            if mean_mot < 2.6 and acoustic_imp < 60.0 and len(window_utts) < 2:
                continue

            substantive = [u for u in window_utts if len(str(_utt_field(u, "text", "")).split()) >= 3]
            first_u = substantive[0] if substantive else (window_utts[0] if window_utts else None)
            last_u = substantive[-1] if substantive else (window_utts[-1] if window_utts else None)

            if first_u is not None:
                hook_clean = _clean_quote_text(str(_utt_field(first_u, "text", "")))
                hook_text = f'"{hook_clean}"'
                payoff_clean = _clean_quote_text(str(_utt_field(last_u, "text", ""))) if last_u else "Visual Action Resolution"
                title = f"{hook_clean[:40].capitalize()} — Action Set Piece"
                desc = (
                    f"High-intensity kinetic scene ({int(cand_start)}s–{int(cand_end)}s, motion {mean_mot:.1f}). "
                    f"Opens with \"{hook_clean[:85]}\" and builds to a visual climax."
                )
            else:
                hook_text = "PURE VISUAL ACTION SEQUENCE"
                payoff_clean = "Kinetic Action Payoff"
                title = f"Visual Action Sequence ({int(cand_start)}s – {int(cand_end)}s)"
                desc = (
                    f"Non-dialogue kinetic action sequence ({int(cand_start)}s–{int(cand_end)}s) "
                    f"with elevated visual choreography (mean motion {mean_mot:.1f}) and acoustic impact ({acoustic_imp:.0f})."
                )

            virality, closure_score = _score_candidate_telemetry_and_closure(
                cand_start=cand_start,
                cand_end=cand_end,
                is_action=True,
                mean_motion=mean_mot,
                peak_motion=peak_mot,
                window_utts=window_utts,
                shots=shots,
                start_shot_idx=s_idx,
                end_shot_idx=e_idx,
                telemetry=telemetry,
            )
            # Boost kinetic discoveries that had high Tier-2 Hook->Escalation->Payoff score
            if tier2_comp > 60.0:
                virality = round(min(95.0, max(virality, 58.0 + (tier2_comp - 50.0) * 0.72)), 1)

            merged.append(
                NarrativeCandidateWindow(
                    macro_scene_id=next_macro_id,
                    start_shot_idx=s_idx,
                    end_shot_idx=e_idx,
                    start_s=cand_start,
                    end_s=cand_end,
                    duration_s=dur,
                    hook_text=hook_text,
                    hook_start_s=cand_start,
                    payoff_text=f'"{payoff_clean}"' if window_utts else "Visual Resolution",
                    payoff_end_s=cand_end,
                    category="Visceral Action",
                    title=title,
                    rationale=desc,
                    closure_score=closure_score,
                    virality_score=virality,
                )
            )
            next_macro_id += 1

        merged.sort(key=lambda c: c.virality_score, reverse=True)
        return merged
