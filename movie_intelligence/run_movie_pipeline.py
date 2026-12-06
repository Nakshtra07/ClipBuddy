"""
Movie Intelligence Runner — End-to-End Multimodal Dual-Stream & HITL Pipeline
File: movie_intelligence/run_movie_pipeline.py
"""

import os
import sys
import time
import argparse
import subprocess
import sqlite3
import uuid
import json
from pathlib import Path
from typing import List, Dict, Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure stdout flushes immediately for real-time terminal streaming
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

import numpy as np

from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.dialogue_engine import MovieDialogueEngine
from movie_intelligence.macro_scene_analyzer import MacroSceneEnvironmentAnalyzer
from movie_intelligence.movie_vlm_enricher import enrich_candidates_queued
from movie_intelligence.narrative_closure_verifier import NarrativeClosureVerifier
from movie_intelligence.self_evolving_policy import SelfEvolvingMovieEngine
from movie_intelligence.universal_guardian import (
    UniversalEndCreditsDetector,
    UniversalBoundarySnapper,
    UniversalSemanticGrounder,
    DeterministicClosureAuditor,
)
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)


def emit_progress(percent: float, stage: str, status_text: str) -> None:
    """Emit structured progress line consumed by Tauri movie_bridge for the UI progress bar."""
    pct = max(0.0, min(100.0, float(percent)))
    safe_stage = str(stage).replace("|", "-").replace("\n", " ")
    safe_text = str(status_text).replace("|", "-").replace("\n", " ")
    print(f"MOVIE_PROGRESS|{pct:.1f}|{safe_stage}|{safe_text}", flush=True)


def run_pipeline(
    movie_path_str: Optional[str] = None,
    output_json: Optional[str] = None,
    top_k: int = 48,
    offset: int = 0,
    temperature: float = 0.0,
    force_reanalyze: bool = False,
):
    if movie_path_str:
        movie_path = Path(movie_path_str).resolve()
        if not movie_path.exists():
            print(f"Error: Movie file not found at {movie_path}", file=sys.stderr)
            sys.exit(1)
    else:
        movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
        if not movie_path.exists():
            # Check alternative path
            alt_path = Path("D:/College/Autoshorts 11.0/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
            if alt_path.exists():
                movie_path = alt_path
            else:
                print(f"Error: Movie file not found at {movie_path}", file=sys.stderr)
                sys.exit(1)

    base_dir = Path(__file__).resolve().parent
    work_dir = base_dir / ".cache"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = base_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    db_path = base_dir / "movie_intel.sqlite"
    schema_sql_path = base_dir / "schema.sql"
    hitl_schema_path = base_dir / "hitl_schema.sql"

    print("=================================================================")
    print("      MOVIE INTELLIGENCE PIPELINE: DUAL-STREAM & HITL LEARNING   ")
    print("=================================================================")
    t_global_start = time.time()

    # 1. Initialize Base Engine & HITL Self-Evolving Engine
    print(f"\n[Stage 0] Initializing database and learning engines at: {db_path}")
    base_engine = MovieSceneEngine(
        db_path=db_path,
        schema_sql_path=schema_sql_path,
        work_dir=work_dir,
    )
    dialogue_engine = MovieDialogueEngine(work_dir=work_dir)
    closure_verifier = NarrativeClosureVerifier()
    hitl_engine = SelfEvolvingMovieEngine(
        db_path=db_path,
        checkpoint_dir=ckpt_dir,
        schema_sql_path=hitl_schema_path,
        device="auto",
    )
    print(f"  Neural Policy Autonomy Alpha: {hitl_engine.get_autonomy_alpha():.3f} (Samples: {hitl_engine.total_feedback_count})")
    print(f"  Bayesian Taste Bandit Weights: {[round(w, 3) for w in hitl_engine.bandit.mu]}")

    # 2. Probe Stream Metadata & Letterbox Detection
    emit_progress(3.0, "probing", "Probing movie stream metadata & black-bar canvas...")
    print("\n[Stage 0] Probing stream metadata and active canvas...")
    t0 = time.time()
    meta = base_engine.probe_movie_and_active_canvas(movie_path)
    print(f"  Resolution: {meta['width']} x {meta['height']}")
    print(f"  Duration: {meta['duration_ms'] / 1000:.1f}s ({meta['duration_ms'] / 60000:.1f} mins)")
    print(f"  Total Frames: {meta['total_frames']} @ {meta['fps']:.3f} fps")
    print(f"  Active Canvas: Y=[{meta['active_y1']}, {meta['active_y2']}] (Aspect Ratio: {meta['source_aspect_ratio']}:1)")

    # 3. Stream 1: Visceral/Kinetic Audio Telemetry (LFE Sub-Bass, RMS, Spectral Flux)
    emit_progress(10.0, "audio_telemetry", "Extracting acoustic energy & 2Hz kinetic telemetry...")
    print("\n[Stage 1A: Kinetic Stream] Extracting audio and 2Hz acoustic telemetry...")
    t0 = time.time()
    wav_path, audio_curves = base_engine.extract_audio_and_compute_telemetry(movie_path, meta["duration_ms"])
    print(f"  Acoustic Telemetry Bins: {len(audio_curves['rms_db'])} bins @ 500ms intervals")

    # 4. Stream 2: Conversational Dialogue Stream (FC Channel / Bandpass & Speech Cadence)
    emit_progress(18.0, "dialogue_stems", "Extracting center-channel dialogue vocal stems...")
    print("\n[Stage 1B: Conversational Stream] Probing dialogue channels & extracting vocal stems...")
    t0 = time.time()
    dialogue_stems = dialogue_engine.extract_dialogue_and_stems(movie_path, movie_path.stem)
    audio_info = dialogue_stems["info"]
    print(f"  Audio Layout: {audio_info['channel_layout']} ({audio_info['channels']} ch, Surround={audio_info['is_surround']})")
    print(f"  Isolated Vocal Stem: {dialogue_stems['vocal_wav'].name}")

    # Transcribe Utterances & Compute Conversational Tension
    emit_progress(24.0, "transcribing", f"Transcribing dialogue ({dialogue_engine.model_size})...")
    print(f"  Transcribing vocal stem ({dialogue_engine.model_size}) with word-level forced alignment...")
    utterances = dialogue_engine.transcribe_utterances(
        dialogue_stems["vocal_wav"],
        progress_callback=emit_progress,
    )
    conv_telemetry = dialogue_engine.compute_conversational_tension_curve(utterances, meta["duration_ms"])
    print(f"  Conversational Utterances: {len(utterances)} turns indexed.")

    # 4.5. Universal End-Credits Immunity Detector
    emit_progress(37.0, "credits_check", "Scanning movie tail to exclude end credits...")
    print("\n[Stage 1D: Universal Guardian] Scanning film tail for end-credits cutoff...")
    credits_cutoff_s = UniversalEndCreditsDetector.detect_credits_start(movie_path, meta["duration_ms"] / 1000.0)
    print(f"  Active Narrative Window Clamped: 0.0s -> {credits_cutoff_s:.1f}s ({credits_cutoff_s/60:.1f} mins) [Credits Excluded]")

    # 5. Shot Detection & Visual Motion/Color Features (NVDEC GPU)
    emit_progress(44.0, "shot_detection", "Detecting camera shots & motion features...")
    print("\n[Stage 1C: Visual Stream] Detecting atomic camera shots via NVDEC GPU...")
    t0 = time.time()
    shots = base_engine.detect_shots_and_visual_features(movie_path, meta)
    print(f"  Total Atomic Shots Detected: {len(shots)}")

    # 6. Dual-Stream 2Hz Multimodal Tension Curve T_dual(t)
    emit_progress(54.0, "tension_curve", "Computing 2Hz dual-stream kinetic + dialogue tension...")
    print("\n[Stage 1.5] Computing Dual-Stream Tension Curve T(t) = T_kin(t) + T_conv(t)...")
    t0 = time.time()
    telemetry = base_engine.compute_2hz_tension_curve(
        shots, audio_curves, meta["duration_ms"], conv_tension=conv_telemetry["t_conv"]
    )
    print(f"  Tension curve min={telemetry['tension'].min():.2f}, max={telemetry['tension'].max():.2f}, mean={telemetry['tension'].mean():.2f}")

    # 7. Macro-Scene Environment Segmentation + Pure-Kinetic Action Discovery
    emit_progress(58.0, "macro_segmentation", "Segmenting macro scenes & discovering pure-action arcs...")
    print("\n[Stage 2] Segmenting Movie into Macro-Scene Environments & Pure-Action Sequences...")
    t0 = time.time()
    macro_scenes = MacroSceneEnvironmentAnalyzer.segment_movie_into_macro_scenes(
        shots=shots,
        utterances=utterances,
        min_scene_dur_s=24.0,
        max_turn_gap_s=7.5,
        max_narrative_s=credits_cutoff_s,
        telemetry=telemetry,
    )
    print(f"  Discovered {len(macro_scenes)} Macro-Scene Environments across timeline in {time.time() - t0:.2f}s")

    macro_candidates = MacroSceneEnvironmentAnalyzer.derive_candidates_from_macro_scenes(
        macro_scenes=macro_scenes,
        shots=shots,
        utterances=utterances,
        telemetry=telemetry,
        max_duration_s=180.0,
    )

    kinetic_windows = base_engine.discover_and_rank_candidate_scenes(
        shots=shots,
        telemetry=telemetry,
        min_duration_ms=22_000,
        max_duration_ms=190_000,
        top_k=0,
        max_time_ms=int(credits_cutoff_s * 1000),
    )
    combined_candidates = MacroSceneEnvironmentAnalyzer.merge_kinetic_action_candidates(
        macro_candidates=macro_candidates,
        kinetic_windows=kinetic_windows,
        shots=shots,
        utterances=utterances,
        telemetry=telemetry,
        max_narrative_s=credits_cutoff_s,
    )
    print(
        f"  Synthesized {len(macro_candidates)} macro candidates + recovered "
        f"{len(combined_candidates) - len(macro_candidates)} additional pure-action arcs = {len(combined_candidates)} total candidates."
    )

    if temperature > 0.0:
        rng = np.random.RandomState(int(abs(offset) * 1000 + int(temperature * 1000)))
        for c in combined_candidates:
            c.virality_score = float(c.virality_score + rng.normal(0, temperature * 3.5))
        combined_candidates.sort(key=lambda w: w.virality_score, reverse=True)

    if offset > 0 and len(combined_candidates) > 0 and temperature == 0.0:
        actual_offset = offset % len(combined_candidates)
        combined_candidates = combined_candidates[actual_offset:] + combined_candidates[:actual_offset]

    if top_k is not None and top_k > 0:
        selected_candidates = combined_candidates[:top_k]
    else:
        selected_candidates = combined_candidates
    print(f"  Queued {len(selected_candidates)} candidate scenes dynamically for thumbnail extraction & NVIDIA VLM enrichment.")

    # 7.5. Extract Cropped Thumbnails & Enrich ALL Selected Candidates in Bounded NVIDIA VLM Queue
    emit_progress(62.0, "thumbnails", f"Extracting keyframes for {len(selected_candidates)} candidates...")
    print("\n[Stage 2.5] Extracting Preview Keyframes & Running Queued NVIDIA VLM Enrichment...")
    selected_candidates = enrich_candidates_queued(
        candidates=selected_candidates,
        utterances=utterances,
        movie_path=movie_path,
        meta=meta,
        work_dir=work_dir,
        progress_callback=emit_progress,
        force_refresh=force_reanalyze,
    )

    # Dynamic essential-scene gate: keep every strong dialogue/action candidate (drop only junk/filler < 58.0)
    if (top_k is None or top_k <= 0) and len(selected_candidates) > 12:
        essential_only = [c for c in selected_candidates if c.virality_score >= 58.0]
        if essential_only:
            dropped = len(selected_candidates) - len(essential_only)
            if dropped > 0:
                print(f"  [Quality Filter] Dynamically retained {len(essential_only)} essential scenes (filtered out {dropped} low-value filler/logo segments).")
            selected_candidates = essential_only

    # 8. Causal Closure & Semantic Grounding
    emit_progress(98.5, "finalizing", "Finalizing calibrated candidates & saving output...")
    discovered_records = []
    print("\n[Stage 3] Finalizing Candidates with True Payoff Closures & VLM Vision Insights...")
    for idx, cand in enumerate(selected_candidates):
        record = {
            "id": f"movie-cand-{idx+1}",
            "rank": idx + 1,
            "title": cand.title,
            "startSec": cand.start_s,
            "endSec": cand.end_s,
            "durationSec": cand.duration_s,
            "viralityScore": cand.virality_score,
            "category": cand.category,
            "hook": cand.hook_text,
            "rationale": cand.rationale,
            "closureScore": cand.closure_score,
            "thumbnailPath": cand.thumbnail_path,
            "storyboardPaths": cand.storyboard_paths,
            "characters": cand.characters,
            "vlmModel": cand.vlm_model,
            "vlmHookScore": cand.vlm_hook_score,
            "vlmClarityScore": cand.vlm_clarity_score,
            "vlmStakesScore": cand.vlm_stakes_score,
            "vlmPayoffScore": cand.vlm_payoff_score,
        }
        discovered_records.append(record)

        print(f"  Scene #{idx+1} [{cand.start_shot_idx}->{cand.end_shot_idx}]: "
              f"Category={cand.category} | "
              f"Virality={cand.virality_score:.1f} | "
              f"Closure={cand.closure_score:.1f}/100 | "
              f"Duration={cand.duration_s:.1f}s | "
              f"Title={cand.title[:50]}")
        sys.stdout.flush()

    if output_json:
        out_json_path = Path(output_json).resolve()
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(discovered_records, f, indent=2)
        print(f"\n[Export] Discovered {len(discovered_records)} candidate scenes written to: {out_json_path}")
        sys.stdout.flush()

    emit_progress(100.0, "complete", f"Completed analysis of {len(discovered_records)} candidate scenes!")

    # 9. Top Verified High-Virality Scenes Summary
    print("\n=================================================================")
    print(f"        ALL TOP {len(discovered_records)} SCENES READY FOR PREVIEW/EXPORT          ")
    print("=================================================================")
    for c in discovered_records:
        print(f"Rank {c['rank']}: {c['title']}")
        print(f"  Duration: {c['durationSec']:.1f}s | Virality Score: {c['viralityScore']}/100 | Hook: {c['hook']}")

    print(f"\nPipeline Run Completed in {time.time() - t_global_start:.2f}s")
    print("=================================================================")
    return discovered_records

def main():
    parser = argparse.ArgumentParser(description="Movie Intelligence Dual-Stream & Universal Guardian Pipeline")
    parser.add_argument("--movie", type=str, default=None, help="Path to input movie file")
    parser.add_argument("--output-json", type=str, default=None, help="Path to export discovered candidate clips as JSON")
    parser.add_argument("--top-k", type=int, default=0, help="Number of candidate scenes to discover and format (0 = deliver all discovered scenes)")
    parser.add_argument("--all", action="store_true", help="Deliver all discovered high-potential scene windows without truncation")
    parser.add_argument("--offset", type=int, default=0, help="Candidate offset for discovering different scenes")
    parser.add_argument("--temperature", type=float, default=0.0, help="Exploration temperature for diverse candidate sampling")
    parser.add_argument("--force-reanalyze", action="store_true", help="Bypass VLM disk cache and force complete fresh re-analysis across all candidates")
    args = parser.parse_args()

    effective_top_k = 0 if args.all else args.top_k

    run_pipeline(
        movie_path_str=args.movie,
        output_json=args.output_json,
        top_k=effective_top_k,
        offset=args.offset,
        temperature=args.temperature,
        force_reanalyze=args.force_reanalyze,
    )

if __name__ == "__main__":
    main()
