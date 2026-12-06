"""
Movie Intelligence Engine — Queued NVIDIA VLM Enricher & Thumbnail Extractor
File: movie_intelligence/movie_vlm_enricher.py

Guarantees:
1. Extracts active-canvas cropped JPEG keyframes per candidate (fast input-seek ffmpeg).
2. Enriches ALL discovered candidates (e.g. 48) through a chunked queue
   (waves of 12 candidates at a time, bounded worker pool inside each wave,
   inter-wave cooldown + HTTP 429 Retry-After backoff) so NVIDIA NIM never overflows.
3. Each request isolates 1 candidate with <= 5 bounded 640px JPEGs + clean movie title
   hint + bounded dialogue excerpt (automatic 3-frame retry if payload is ever rejected).
4. Saves cache incrementally after every wave and degrades gracefully if offline/unkeyed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from PIL import Image
except Exception:
    Image = None  # type: ignore

NVIDIA_INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MOVIE_VLM_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
FALLBACK_MOVIE_VLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

DEFAULT_QUEUE_BATCH_SIZE = 12
DEFAULT_MAX_WORKERS = 2
DEFAULT_INTER_BATCH_COOLDOWN_SEC = 1.8
DEFAULT_REQUEST_TIMEOUT_SEC = (15, 75)
DEFAULT_MAX_RETRIES = 4
RETRYABLE_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
PAYLOAD_OVERFLOW_STATUS = frozenset({400, 413, 422})

ALLOWED_CATEGORIES = {
    "Visceral Action",
    "Conversational",
    "Dramatic Confrontation",
    "Emotional Climax",
    "Suspense",
}


def _strip_quotes(val: str) -> str:
    return val.strip().strip("\"'").strip()


def _parse_env_file_for_key(path: Path, target_key: str = "NVIDIA_API_KEY") -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == target_key:
                cleaned = _strip_quotes(v)
                if cleaned and cleaned not in {"<YOUR_API_KEY>", "your_nvidia_key_here", "YOUR_API_KEY"}:
                    return cleaned
    except Exception:
        return None
    return None


def resolve_nvidia_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """
    Safely resolves NVIDIA_API_KEY without ever logging or exposing credentials.
    Lookup priority:
      1. explicit_key argument
      2. Process environment variable NVIDIA_API_KEY
      3. ~/.config/nvidia/agent.env (NVIDIA agent secret file convention)
      4. <repo_root>/autoshorts/.env
    """
    if explicit_key:
        c = _strip_quotes(explicit_key)
        if c and c != "<YOUR_API_KEY>":
            return c

    env_val = _strip_quotes(os.environ.get("NVIDIA_API_KEY", ""))
    if env_val and env_val != "<YOUR_API_KEY>":
        return env_val

    home_agent_env = Path.home() / ".config" / "nvidia" / "agent.env"
    k = _parse_env_file_for_key(home_agent_env, "NVIDIA_API_KEY")
    if k:
        return k

    repo_root = Path(__file__).resolve().parent.parent
    for candidate_env in (
        repo_root / "autoshorts" / ".env",
        repo_root / ".env",
    ):
        k = _parse_env_file_for_key(candidate_env, "NVIDIA_API_KEY")
        if k:
            return k

    return None


def resolve_vlm_model(explicit_model: Optional[str] = None) -> str:
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    env_override = os.environ.get("AUTOSHORTS_MOVIE_VLM_MODEL", "").strip()
    if env_override:
        return env_override
    return DEFAULT_MOVIE_VLM_MODEL


def infer_movie_title_from_path(video_path: Path | str) -> str:
    """
    Turns 'Avengers.Infinity.War.2018.1080p.BluRay.x264-[YTS.AM].mp4'
    into 'Avengers Infinity War (2018)' so the VLM grounds character names cleanly.
    """
    stem = Path(video_path).stem
    # Strip bracketed release groups like [YTS.AM], (1080p)
    cleaned = re.sub(r"\[[^\]]*\]", " ", stem)
    # Match a 4-digit release year 1920..2039
    year_match = re.search(r"(?:^|[.\s_\-\(])((?:19|20)\d{2})(?:$|[.\s_\-\)])", cleaned)
    year = year_match.group(1) if year_match else None
    if year_match:
        cleaned = cleaned[: year_match.start()]
    else:
        # Fallback: strip common quality/codec tags if no year found
        cleaned = re.split(
            r"(?i)(?:^|[.\s_\-])(2160p|1080p|720p|480p|4k|bluray|bdrip|webrip|web-dl|x264|x265|hevc|aac|dts|yify|yts)\b",
            cleaned,
            maxsplit=1,
        )[0]
    cleaned = re.sub(r"[._]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_")
    if not cleaned:
        cleaned = stem
    return f"{cleaned} ({year})" if year else cleaned


def _movie_signature(movie_path: Path) -> str:
    try:
        st = movie_path.stat()
        raw = f"{movie_path.name}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        raw = str(movie_path)
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _frame_quality_metrics(img_path: Path) -> Tuple[float, float]:
    """Returns (mean_luma, edge_variance) so completely dark transition frames are avoided."""
    if Image is None or not img_path.exists():
        return (128.0, 20.0)
    try:
        with Image.open(img_path) as im:
            gray = im.convert("L")
            arr = np.asarray(gray, dtype=np.float32)
            if arr.size == 0:
                return (0.0, 0.0)
            mean_luma = float(np.mean(arr))
            # Simple horizontal gradient proxy for sharpness/detail
            dx = np.abs(np.diff(arr, axis=1))
            sharpness = float(np.mean(dx)) if dx.size > 0 else 0.0
            return (mean_luma, sharpness)
    except Exception:
        return (128.0, 20.0)


def choose_best_nonblack_frame_index(frame_paths: List[Path], preferred_idx: Optional[int] = None) -> int:
    if not frame_paths:
        return 0
    scores: List[Tuple[int, float, float]] = []
    for idx, p in enumerate(frame_paths):
        luma, sharp = _frame_quality_metrics(p)
        # Penalize very dark (< 22 luma) or blown-out (> 240) fade frames
        vis_score = sharp
        if luma < 22.0 or luma > 242.0:
            vis_score *= 0.1
        elif 40.0 <= luma <= 200.0:
            vis_score *= 1.15
        scores.append((idx, luma, vis_score))

    if preferred_idx is not None and 0 <= preferred_idx < len(frame_paths):
        _, pref_luma, _ = scores[preferred_idx]
        if pref_luma >= 22.0:
            return preferred_idx

    best = max(scores, key=lambda t: (t[1] >= 22.0, t[2]))
    return best[0]


def sample_scene_timestamps(start_s: float, end_s: float, num_frames: int = 5) -> List[float]:
    dur = max(0.5, end_s - start_s)
    if num_frames <= 1 or dur <= 2.0:
        return [round(start_s + dur * 0.4, 2)]
    pad = min(2.0, dur * 0.08)
    lo = start_s + pad
    hi = max(lo + 0.2, end_s - pad)
    return [round(float(t), 2) for t in np.linspace(lo, hi, num_frames)]


def extract_candidate_keyframes(
    movie_path: Path,
    cand_start_s: float,
    cand_end_s: float,
    thumb_dir: Path,
    active_y1: int = 0,
    active_y2: Optional[int] = None,
    frame_height: Optional[int] = None,
    num_frames: int = 5,
    max_edge: int = 640,
) -> Tuple[List[Path], Path]:
    """
    Extracts up to `num_frames` active-canvas-cropped JPEG keyframes using fast
    ffmpeg input seeking (`-ss` before `-i`), caches them to `thumb_dir`,
    and returns `(all_frame_paths, best_default_thumb_path)`.
    """
    thumb_dir.mkdir(parents=True, exist_ok=True)
    key_prefix = f"scene_{int(round(cand_start_s * 100))}_{int(round(cand_end_s * 100))}"
    timestamps = sample_scene_timestamps(cand_start_s, cand_end_s, num_frames=num_frames)

    vf_parts: List[str] = []
    if frame_height and active_y2 and (active_y1 > 0 or active_y2 < frame_height):
        crop_h = max(16, (active_y2 - active_y1) - ((active_y2 - active_y1) % 2))
        vf_parts.append(f"crop=iw:{crop_h}:0:{active_y1}")
    vf_parts.append(f"scale='if(gt(iw,ih),{max_edge},-2)':'if(gt(iw,ih),-2,{max_edge})'")
    vf = ",".join(vf_parts)

    extracted: List[Path] = []
    for idx, t in enumerate(timestamps):
        out_jpg = thumb_dir / f"{key_prefix}_f{idx}.jpg"
        if out_jpg.exists() and out_jpg.stat().st_size > 1024:
            extracted.append(out_jpg)
            continue

        cmd = [
            "ffmpeg", "-v", "error", "-y",
            "-ss", f"{t:.2f}",
            "-i", str(movie_path),
            "-frames:v", "1",
            "-vf", vf,
            "-q:v", "4",
            str(out_jpg),
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
        if out_jpg.exists() and out_jpg.stat().st_size > 512:
            extracted.append(out_jpg)

    best_idx = choose_best_nonblack_frame_index(extracted)
    hero_path = extracted[best_idx] if extracted else (thumb_dir / f"{key_prefix}_f0.jpg")
    return extracted, hero_path


def _parse_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError("VLM response did not contain a JSON object")

    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(text[start:], start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                parsed = json.loads(text[start : i + 1])
                if isinstance(parsed, dict):
                    return parsed
                break
    raise ValueError("Failed to parse balanced JSON object from VLM output")


def _extract_choice_content(resp_json: Dict[str, Any]) -> str:
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("NVIDIA NIM response had no choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    if isinstance(content, str) and content.strip():
        return content
    # Reasoning models may occasionally emit final text in reasoning_content if truncated
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and "{" in reasoning and "}" in reasoning:
        return reasoning
    raise ValueError("NVIDIA NIM response had empty assistant content")


def _build_scene_prompt(
    movie_title_hint: str,
    cand: Any,
    dialogue_excerpt: str,
    num_frames: int,
) -> Tuple[str, str]:
    system_prompt = (
        "You are an expert Film Analyst and Viral Short-Form Video Producer.\n"
        "You inspect ordered keyframes sampled from ONE movie scene plus dialogue lines.\n"
        "Respond strictly with ONE valid JSON object (no markdown fences, no commentary)."
    )

    dialogue_block = dialogue_excerpt.strip() if dialogue_excerpt.strip() else "(No clear spoken dialogue detected — purely visual/action scene)"
    user_prompt = (
        f"MOVIE: {movie_title_hint}\n"
        f"CLIP WINDOW: {cand.start_s:.1f}s -> {cand.end_s:.1f}s (duration {cand.duration_s:.1f}s)\n"
        f"LOCAL MOTION CATEGORY HINT: {cand.category} | LOCAL CLOSURE: {cand.closure_score:.0f}%\n"
        f"SAMPLED KEYFRAMES PROVIDED: {num_frames} chronological frames from start to end of this clip.\n\n"
        f"TRANSCRIPT EXCERPT (may contain minor ASR errors — use visuals + movie context to verify character names and intent):\n"
        f"\"{dialogue_block[:1200]}\"\n\n"
        "TASKS:\n"
        "1. Identify characters visible or active in the scene.\n"
        "2. Note: Pure physical action, combat choreography, transformations, or suspense sequences with little or NO dialogue can still be ESSENTIAL high-hook scenes — evaluate them on visual storytelling and action stakes.\n"
        "3. Write a specific, vivid `title` (5-11 words) describing WHAT happens and WHO is involved.\n"
        "4. Write a concise `description` (2-3 clear sentences) summarizing the visual action, conflict, and dramatic payoff. Never output generic templates or raw arrow quotes.\n"
        "5. Pick the strongest opening quote or concise visual hook for `hook` (<= 110 chars).\n"
        "6. Classify `category` as one of: \"Visceral Action\", \"Dramatic Confrontation\", \"Emotional Climax\", \"Suspense\", or \"Conversational\".\n"
        "7. Choose `hero_frame_index` (0-based integer from 0 to "
        f"{max(0, num_frames - 1)}) pointing to the clearest, non-black, most iconic keyframe for the preview card.\n"
        "8. Score 0-100 on: `visual_hook_score`, `narrative_clarity_score` (standalone readability), `stakes_score` (emotional/action intensity), `payoff_score` (ending punch).\n"
        "9. Set `is_logos_or_credits` to true ONLY for opening studio logos, title crawls, or end credits. Set `is_filler_or_transition` to true ONLY if the entire clip is slow mundane walking, empty landscape transition, or lacks any clear hook or payoff.\n\n"
        "JSON SCHEMA:\n"
        "{\n"
        '  "title": "...",\n'
        '  "description": "...",\n'
        '  "hook": "...",\n'
        '  "category": "Visceral Action",\n'
        '  "characters": ["Character 1", "Character 2"],\n'
        '  "hero_frame_index": 0,\n'
        '  "visual_hook_score": 85,\n'
        '  "narrative_clarity_score": 82,\n'
        '  "stakes_score": 88,\n'
        '  "payoff_score": 86,\n'
        '  "is_logos_or_credits": false,\n'
        '  "is_filler_or_transition": false\n'
        "}"
    )
    return system_prompt, user_prompt


def call_nvidia_vlm_for_scene(
    frame_paths: List[Path],
    cand: Any,
    movie_title_hint: str,
    dialogue_excerpt: str,
    model: str,
    api_key: str,
    requests_lib: Any = None,
) -> Dict[str, Any]:
    """
    Calls NVIDIA NIM Chat Completions with bounded keyframes for a single candidate scene.
    Handles retries, Rate-Limit Retry-After backoff, and automatic 3-frame shrink on payload overflow.
    """
    if requests_lib is None:
        import requests as requests_lib

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    frames_subset = list(frame_paths[:5])
    active_model = model
    last_err = "unknown error"

    for attempt in range(1, DEFAULT_MAX_RETRIES + 1):
        sys_prompt, usr_prompt = _build_scene_prompt(
            movie_title_hint=movie_title_hint,
            cand=cand,
            dialogue_excerpt=dialogue_excerpt,
            num_frames=len(frames_subset),
        )
        content_parts: List[Dict[str, Any]] = [{"type": "text", "text": usr_prompt}]
        for fp in frames_subset:
            try:
                raw_b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{raw_b64}"},
                })
            except OSError:
                continue

        payload: Dict[str, Any] = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content_parts},
            ],
            "max_tokens": 900,
            "temperature": 0.15,
            "top_p": 0.9,
            "stream": False,
        }
        if "nemotron" in active_model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            resp = requests_lib.post(
                NVIDIA_INVOKE_URL,
                headers=headers,
                json=payload,
                timeout=DEFAULT_REQUEST_TIMEOUT_SEC,
            )
        except Exception as exc:
            last_err = f"network error: {type(exc).__name__}"
            if attempt < DEFAULT_MAX_RETRIES:
                time.sleep(min(12.0, 2.0 * (2 ** (attempt - 1))))
                continue
            raise RuntimeError(last_err) from exc

        status = int(resp.status_code)
        if status == 200:
            body = resp.json()
            text = _extract_choice_content(body)
            parsed = _parse_json_object(text)
            parsed["_model_used"] = active_model
            return parsed

        if status in PAYLOAD_OVERFLOW_STATUS and len(frames_subset) > 2:
            # Automatically trim keyframes down cleanly instead of failing on context/payload limits
            mid = len(frames_subset) // 2
            frames_subset = [frames_subset[0], frames_subset[mid], frames_subset[-1]]
            last_err = f"HTTP {status} payload trimmed to {len(frames_subset)} keyframes"
            continue

        if status in RETRYABLE_HTTP_STATUS:
            retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
            sleep_s = min(20.0, 2.5 * (2 ** (attempt - 1)))
            if retry_after:
                try:
                    sleep_s = max(sleep_s, min(30.0, float(retry_after)))
                except ValueError:
                    pass
            last_err = f"HTTP {status} from NVIDIA NIM"
            if attempt < DEFAULT_MAX_RETRIES:
                time.sleep(sleep_s)
                continue
            raise RuntimeError(last_err)

        if status in (404, 410) and active_model != FALLBACK_MOVIE_VLM_MODEL:
            active_model = FALLBACK_MOVIE_VLM_MODEL
            last_err = f"HTTP {status} switching to fallback VLM {active_model}"
            continue

        body_preview = (getattr(resp, "text", "") or "")[:180].replace("Bearer ", "[REDACTED] ")
        raise RuntimeError(f"NVIDIA NIM HTTP {status}: {body_preview}")

    raise RuntimeError(f"VLM enrichment failed after {DEFAULT_MAX_RETRIES} attempts: {last_err}")


def _clamp_score(val: Any, default: float = 75.0) -> float:
    try:
        return round(float(max(0.0, min(100.0, float(val)))), 1)
    except (TypeError, ValueError):
        return default


def _build_scene_dialogue_excerpt(cand: Any, utterances: List[Any]) -> str:
    lines: List[str] = []
    for u in utterances:
        u_st = getattr(u, "start_ms", u.get("start_ms", 0) if isinstance(u, dict) else 0) / 1000.0
        u_et = getattr(u, "end_ms", u.get("end_ms", 0) if isinstance(u, dict) else 0) / 1000.0
        if u_et >= cand.start_s and u_st <= cand.end_s:
            txt = str(getattr(u, "text", u.get("text", "") if isinstance(u, dict) else "")).strip()
            if txt:
                lines.append(txt)
    return " ".join(lines)


def _apply_vlm_to_candidate(
    cand: Any,
    vlm_data: Dict[str, Any],
    frame_paths: List[Path],
    model_used: str,
) -> None:
    title = str(vlm_data.get("title") or "").strip()
    if title and len(title) >= 4:
        cand.title = title[:120]

    desc = str(vlm_data.get("description") or "").strip()
    if desc and len(desc) >= 15:
        cand.rationale = desc[:650]

    hook = str(vlm_data.get("hook") or "").strip()
    if hook and len(hook) >= 3:
        cand.hook_text = hook[:160]

    cat = str(vlm_data.get("category") or "").strip()
    if cat in ALLOWED_CATEGORIES:
        cand.category = cat

    chars = vlm_data.get("characters")
    if isinstance(chars, list):
        cleaned_chars = [str(c).strip()[:40] for c in chars if str(c).strip()]
        cand.characters = cleaned_chars[:6]

    hero_req = vlm_data.get("hero_frame_index")
    try:
        pref_idx = int(hero_req) if hero_req is not None else None
    except (TypeError, ValueError):
        pref_idx = None
    best_idx = choose_best_nonblack_frame_index(frame_paths, preferred_idx=pref_idx)
    if frame_paths and 0 <= best_idx < len(frame_paths):
        cand.thumbnail_path = str(frame_paths[best_idx])

    v_hook = _clamp_score(vlm_data.get("visual_hook_score"), cand.virality_score)
    v_clarity = _clamp_score(vlm_data.get("narrative_clarity_score"), cand.virality_score)
    v_stakes = _clamp_score(vlm_data.get("stakes_score"), cand.virality_score)
    v_payoff = _clamp_score(vlm_data.get("payoff_score"), cand.virality_score)

    cand.vlm_model = str(vlm_data.get("_model_used") or model_used)
    cand.vlm_hook_score = v_hook
    cand.vlm_clarity_score = v_clarity
    cand.vlm_stakes_score = v_stakes
    cand.vlm_payoff_score = v_payoff

    is_junk = bool(vlm_data.get("is_logos_or_credits", False))
    is_filler = bool(vlm_data.get("is_filler_or_transition", False))
    if is_junk:
        cand.virality_score = round(min(cand.virality_score * 0.25, 18.0), 1)
    elif is_filler:
        vlm_composite = 0.30 * v_hook + 0.25 * v_clarity + 0.25 * v_stakes + 0.20 * v_payoff
        blended = 0.42 * float(cand.virality_score) + 0.58 * float(vlm_composite)
        cand.virality_score = round(min(blended * 0.65, 52.0), 1)
    else:
        vlm_composite = 0.30 * v_hook + 0.25 * v_clarity + 0.25 * v_stakes + 0.20 * v_payoff
        blended = 0.42 * float(cand.virality_score) + 0.58 * float(vlm_composite)
        cand.virality_score = round(float(max(50.0, min(99.0, blended))), 1)


def enrich_candidates_queued(
    candidates: List[Any],
    utterances: List[Any],
    movie_path: Path,
    meta: Dict[str, Any],
    work_dir: Path,
    batch_size: Optional[int] = None,
    max_workers: Optional[int] = None,
    inter_batch_cooldown_sec: float = DEFAULT_INTER_BATCH_COOLDOWN_SEC,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str, str], None]] = None,
    requests_lib: Any = None,
    force_refresh: bool = False,
) -> List[Any]:
    """
    1. Extracts active-canvas cropped preview thumbnails + 5-frame storyboards for ALL candidates.
    2. Runs NVIDIA VLM enrichment across ALL candidates in ordered queue waves
       (`batch_size` = 12 by default, bounded `max_workers` = 2 inside each wave),
       persisting disk cache after every item/wave so nothing ever overflows.
    3. Re-ranks candidates cleanly using calibrated multimodal scores.
    """
    if not candidates:
        return candidates

    eff_batch = batch_size or int(os.environ.get("AUTOSHORTS_MOVIE_VLM_BATCH_SIZE", DEFAULT_QUEUE_BATCH_SIZE))
    eff_batch = max(1, min(24, eff_batch))
    eff_workers = max_workers or int(os.environ.get("AUTOSHORTS_MOVIE_VLM_WORKERS", DEFAULT_MAX_WORKERS))
    eff_workers = max(1, min(4, eff_workers))

    movie_sig = _movie_signature(movie_path)
    movie_title_hint = infer_movie_title_from_path(movie_path)
    thumb_dir = work_dir / "thumbs" / movie_sig
    active_y1 = int(meta.get("active_y1", 0) or 0)
    active_y2 = meta.get("active_y2")
    frame_h = meta.get("height")

    total = len(candidates)

    # Phase 1: Fast local JPEG thumbnail & storyboard extraction for ALL candidates
    frame_map: Dict[int, List[Path]] = {}
    for idx, cand in enumerate(candidates):
        if progress_callback:
            pct = 62.0 + (8.0 * (idx / max(1, total)))
            progress_callback(
                pct,
                "thumbnails",
                f"Extracting cropped keyframes ({idx + 1}/{total})...",
            )
        frames, hero = extract_candidate_keyframes(
            movie_path=movie_path,
            cand_start_s=cand.start_s,
            cand_end_s=cand.end_s,
            thumb_dir=thumb_dir,
            active_y1=active_y1,
            active_y2=active_y2,
            frame_height=frame_h,
            num_frames=5,
            max_edge=640,
        )
        frame_map[idx] = frames
        cand.storyboard_paths = [str(p) for p in frames]
        cand.thumbnail_path = str(hero) if frames else None

    # Resolve NVIDIA key & model cleanly
    resolved_key = resolve_nvidia_api_key(api_key)
    resolved_model = resolve_vlm_model(model)

    if not resolved_key:
        print("[Movie VLM] NVIDIA_API_KEY not found; skipping Vision AI enrichment and using local thumbnails + grounded dialogue summaries.")
        return candidates

    cache_dir = work_dir / "vlm_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", resolved_model)
    cache_file = cache_dir / f"{movie_sig}_{model_slug}.json"

    cache_data: Dict[str, Dict[str, Any]] = {}
    if not force_refresh and cache_file.exists():
        try:
            cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}
    elif force_refresh:
        print(f"[Movie VLM] Force refresh enabled: re-running NVIDIA VLM queue across all {total} candidate(s)...")

    def _cand_cache_key(cand: Any) -> str:
        return f"{round(cand.start_s, 1)}_{round(cand.end_s, 1)}_{resolved_model}"

    # Apply already-cached entries first
    uncached_indices: List[int] = []
    for idx, cand in enumerate(candidates):
        ck = _cand_cache_key(cand)
        if ck in cache_data and isinstance(cache_data[ck], dict):
            _apply_vlm_to_candidate(cand, cache_data[ck], frame_map.get(idx, []), resolved_model)
        else:
            uncached_indices.append(idx)

    cached_count = total - len(uncached_indices)
    if cached_count > 0:
        print(f"[Movie VLM] Loaded {cached_count}/{total} cached VLM analyses from disk ({model_slug}).")

    if uncached_indices:
        waves = [uncached_indices[i : i + eff_batch] for i in range(0, len(uncached_indices), eff_batch)]
        total_waves = len(waves)
        done_count = cached_count
        cache_lock = threading.Lock()

        print(
            f"[Movie VLM] Enriching {len(uncached_indices)} candidates in {total_waves} queued wave(s) "
            f"(batch_size={eff_batch}, concurrency={eff_workers}, model={resolved_model})"
        )

        def _process_one(idx: int) -> Tuple[int, Optional[Dict[str, Any]], Optional[str]]:
            cand = candidates[idx]
            frames = frame_map.get(idx, [])
            if not frames:
                return idx, None, "no extracted keyframes"
            excerpt = _build_scene_dialogue_excerpt(cand, utterances)
            try:
                res = call_nvidia_vlm_for_scene(
                    frame_paths=frames,
                    cand=cand,
                    movie_title_hint=movie_title_hint,
                    dialogue_excerpt=excerpt,
                    model=resolved_model,
                    api_key=resolved_key,
                    requests_lib=requests_lib,
                )
                return idx, res, None
            except Exception as exc:
                return idx, None, str(exc)

        for wave_num, wave_indices in enumerate(waves, start=1):
            print(f"[Movie VLM] Queue Wave {wave_num}/{total_waves}: processing {len(wave_indices)} candidate(s)...")
            if progress_callback:
                pct = 70.0 + (28.0 * (done_count / max(1, total)))
                progress_callback(
                    pct,
                    "vlm_queue",
                    f"NVIDIA VLM Wave {wave_num}/{total_waves}: Analyzing scenes ({done_count}/{total})...",
                )

            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                future_map = {pool.submit(_process_one, idx): idx for idx in wave_indices}
                for fut in as_completed(future_map):
                    idx, result, err = fut.result()
                    cand = candidates[idx]
                    done_count += 1
                    if result is not None:
                        _apply_vlm_to_candidate(cand, result, frame_map.get(idx, []), resolved_model)
                        with cache_lock:
                            cache_data[_cand_cache_key(cand)] = result
                        print(f"  [VLM #{idx + 1}/{total}] -> '{cand.title}' (virality={cand.virality_score:.1f})")
                    else:
                        print(f"  [VLM #{idx + 1}/{total}] Fallback to local summary ({err})")

                    if progress_callback:
                        pct = 70.0 + (28.0 * (done_count / max(1, total)))
                        progress_callback(
                            pct,
                            "vlm_queue",
                            f"NVIDIA VLM Wave {wave_num}/{total_waves}: Enriched {done_count}/{total} scenes",
                        )

            # Incremental disk persistence after every completed wave
            try:
                tmp_cache = cache_file.with_suffix(".tmp")
                tmp_cache.write_text(json.dumps(cache_data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_cache.replace(cache_file)
            except Exception:
                pass

            if wave_num < total_waves and inter_batch_cooldown_sec > 0:
                time.sleep(inter_batch_cooldown_sec)

    # Re-sort calibrated scores cleanly and re-number ranks 1..N while keeping ALL candidates
    candidates.sort(key=lambda c: c.virality_score, reverse=True)
    return candidates
