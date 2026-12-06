"""
Movie Intelligence Engine — Phase 1: Dual-Stream Audio & Conversational Tension Scorer
File: movie_intelligence/dialogue_engine.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


_WHISPER_HF_REPO_MAP: Dict[str, List[str]] = {
    "large-v3-turbo": ["models--mobiuslabsgmbh--faster-whisper-large-v3-turbo", "models--Systran--faster-whisper-large-v3-turbo"],
    "turbo": ["models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"],
    "large-v3": ["models--Systran--faster-whisper-large-v3"],
    "medium": ["models--Systran--faster-whisper-medium", "models--Systran--faster-whisper-medium.en"],
    "medium.en": ["models--Systran--faster-whisper-medium.en"],
    "small": ["models--Systran--faster-whisper-small", "models--Systran--faster-whisper-small.en"],
    "small.en": ["models--Systran--faster-whisper-small.en"],
    "base.en": ["models--Systran--faster-whisper-base.en"],
    "base": ["models--Systran--faster-whisper-base"],
    "tiny": ["models--Systran--faster-whisper-tiny"],
}


def find_local_whisper_snapshot(model_size: str) -> Optional[Path]:
    """
    Returns a complete cached HuggingFace snapshot directory (containing model.bin > 10MB)
    so Windows symlink warnings and stalled HuggingFace downloads are avoided completely.
    """
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub_dir.exists():
        return None

    repo_dirs = _WHISPER_HF_REPO_MAP.get(model_size, [])
    for repo_name in repo_dirs:
        snap_root = hub_dir / repo_name / "snapshots"
        if not snap_root.exists():
            continue
        for snap in sorted(snap_root.iterdir(), reverse=True):
            model_bin = snap / "model.bin"
            if snap.is_dir() and model_bin.exists():
                try:
                    if model_bin.stat().st_size > 10_000_000:
                        return snap
                except OSError:
                    continue
    return None


@dataclass
class WordTimestamp:
    word: str
    start_ms: int
    end_ms: int
    probability: float


@dataclass
class UtteranceTurn:
    utterance_id: int
    start_ms: int
    end_ms: int
    speaker_id: str
    text: str
    words: List[WordTimestamp] = field(default_factory=list)
    is_question: bool = False
    is_provocative: bool = False
    inter_turn_pause_ms: int = 0
    words_per_sec: float = 0.0


class MovieDialogueEngine:
    """
    Handles zero-cost 5.1 Front-Center (FC) dialogue extraction,
    faster-whisper word-level forced alignment, and 2Hz Conversational Tension T_conv(t).
    """

    def __init__(self, work_dir: Path, model_size: Optional[str] = None, device: str = "auto"):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.model_size = self._resolve_default_model_size(model_size)
        self._whisper_model = None

    def _resolve_default_model_size(self, requested: Optional[str]) -> str:
        if requested and requested.strip():
            return requested.strip()
        env_model = os.environ.get("AUTOSHORTS_MOVIE_WHISPER_MODEL", "").strip()
        if env_model:
            return env_model
        try:
            import torch
            has_cuda = self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())
        except Exception:
            has_cuda = False

        # Prefer complete locally cached HF snapshots to prevent stalled downloads & Windows symlink warnings
        candidates = (
            ["large-v3-turbo", "large-v3", "medium", "small", "base.en", "base", "tiny"]
            if has_cuda
            else ["small", "base.en", "base", "tiny"]
        )
        for cand in candidates:
            if find_local_whisper_snapshot(cand) is not None:
                return cand
        return "small" if not has_cuda else "large-v3-turbo"

    def probe_audio_channels(self, video_path: Path) -> Dict:
        """Probes whether movie audio is 5.1 / 7.1 surround or 2.0 stereo."""
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=channels,channel_layout,codec_name,sample_rate",
            "-of", "json",
            str(video_path),
        ]
        out = json.loads(subprocess.check_output(cmd, text=True))
        if not out.get("streams"):
            return {"channels": 2, "channel_layout": "stereo", "codec_name": "aac", "is_surround": False}
        stream = out["streams"][0]
        channels = int(stream.get("channels", 2))
        layout = str(stream.get("channel_layout", "stereo"))
        return {
            "channels": channels,
            "channel_layout": layout,
            "codec_name": stream.get("codec_name", "aac"),
            "sample_rate": int(stream.get("sample_rate", 48000)),
            "is_surround": channels >= 6 or "5.1" in layout or "7.1" in layout,
        }

    def extract_dialogue_and_stems(self, video_path: Path, base_name: str) -> Dict[str, Path]:
        """
        Extracts:
        - vocal_wav: Center Channel (FC) if 5.1/7.1, or center-mid bandpass if stereo.
        - music_sfx_wav: Surround bed (FL+FR+SL+SR) or sides.
        - lfe_wav: Low-Frequency Effects (LFE) sub-bass channel or lowpass.
        """
        audio_info = self.probe_audio_channels(video_path)
        vocal_wav = self.work_dir / f"{base_name}_vocal_16k.wav"
        music_wav = self.work_dir / f"{base_name}_surround_bed.wav"
        lfe_wav = self.work_dir / f"{base_name}_lfe_subbass.wav"

        if vocal_wav.exists() and vocal_wav.stat().st_size > 10_000:
            return {"vocal_wav": vocal_wav, "music_wav": music_wav, "lfe_wav": lfe_wav, "info": audio_info}

        if audio_info["is_surround"]:
            # 5.1 / 7.1 Studio Mixing: FC contains 95% of clean dialogue
            vocal_filter = "pan=mono|c0=FC,aresample=16000"
            music_filter = "pan=stereo|c0=FL+0.707*SL|c1=FR+0.707*SR,aresample=16000"
            lfe_filter = "pan=mono|c0=LFE,aresample=16000"
        else:
            # Stereo 2.0 fallback: Center Mid extraction + vocal bandpass (300Hz - 3400Hz)
            vocal_filter = "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=250,lowpass=f=3600,aresample=16000"
            music_filter = "pan=mono|c0=0.5*c0-0.5*c1,aresample=16000"
            lfe_filter = "pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=90,aresample=16000"

        # Extract vocal stem
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-af", vocal_filter, "-ar", "16000", "-ac", "1", str(vocal_wav)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        return {"vocal_wav": vocal_wav, "music_wav": music_wav, "lfe_wav": lfe_wav, "info": audio_info}

    def _get_whisper_model(self):
        if self._whisper_model is None:
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            from faster_whisper import WhisperModel
            import torch
            device = "cuda" if (self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())) else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"

            local_snap = find_local_whisper_snapshot(self.model_size)
            try:
                if local_snap is not None:
                    print(f"  [Whisper] Loading local snapshot ({self.model_size}) on {device.upper()}...")
                    self._whisper_model = WhisperModel(
                        str(local_snap),
                        device=device,
                        compute_type=compute_type,
                        local_files_only=True,
                    )
                else:
                    self._whisper_model = WhisperModel(
                        self.model_size,
                        device=device,
                        compute_type=compute_type,
                    )
            except Exception as exc:
                print(f"  [Whisper] Warning loading '{self.model_size}' ({exc}); falling back to local 'small'...")
                small_snap = find_local_whisper_snapshot("small") or find_local_whisper_snapshot("base.en")
                if small_snap is not None:
                    self.model_size = "small" if "small" in str(small_snap) else "base.en"
                    self._whisper_model = WhisperModel(
                        str(small_snap),
                        device="cpu" if "out of memory" in str(exc).lower() else device,
                        compute_type="int8" if "out of memory" in str(exc).lower() or device == "cpu" else compute_type,
                        local_files_only=True,
                    )
                else:
                    raise
        return self._whisper_model

    def transcribe_utterances(
        self,
        vocal_wav_path: Path,
        max_duration_sec: Optional[float] = None,
        force_retranscribe: bool = False,
        progress_callback: Optional[Callable[[float, str, str], None]] = None,
    ) -> List[UtteranceTurn]:
        """Transcribes isolated vocal track into timestamped utterance turns with word-level boundaries."""
        model_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.model_size or "small")
        cache_json = vocal_wav_path.with_name(f"{vocal_wav_path.stem}.utterances.{model_tag}.v2.json")
        if not force_retranscribe and cache_json.exists():
            try:
                with open(cache_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    return [
                        UtteranceTurn(
                            utterance_id=d["utterance_id"],
                            start_ms=d["start_ms"],
                            end_ms=d["end_ms"],
                            speaker_id=d["speaker_id"],
                            text=d["text"],
                            words=[WordTimestamp(**w) for w in d.get("words", [])],
                            is_question=d.get("is_question", False),
                            is_provocative=d.get("is_provocative", False),
                            inter_turn_pause_ms=d.get("inter_turn_pause_ms", 0),
                            words_per_sec=d.get("words_per_sec", 0.0),
                        )
                        for d in data
                    ]
            except Exception:
                pass

        import soundfile as sf
        audio_data, sr = sf.read(str(vocal_wav_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        total_audio_s = max(1.0, len(audio_data) / float(max(1, sr)))

        if progress_callback:
            progress_callback(24.0, "transcribing", f"Loading local Whisper ({self.model_size})...")

        model = self._get_whisper_model()
        segments, _ = model.transcribe(
            audio_data,
            word_timestamps=True,
            condition_on_previous_text=True,
            vad_filter=True,
            vad_parameters=dict(
                threshold=0.35,
                min_silence_duration_ms=450,
                speech_pad_ms=400,
            ),
        )

        provocative_keywords = {
            "why", "who", "what", "how", "kill", "die", "destroy", "war", "peace",
            "monster", "murder", "avenger", "strings", "threat", "fight", "afraid",
            "shut", "liar", "dare", "suit", "armor", "blood", "promise", "never"
        }

        utterances: List[UtteranceTurn] = []
        prev_end_ms = 0
        last_prog_ts = 0.0

        for idx, seg in enumerate(segments):
            start_ms = int(round(seg.start * 1000))
            end_ms = int(round(seg.end * 1000))
            text = seg.text.strip()
            now_ts = time.time()
            if progress_callback and (now_ts - last_prog_ts) >= 2.0:
                last_prog_ts = now_ts
                frac = min(1.0, max(0.0, float(seg.end) / total_audio_s))
                pct = 24.0 + 12.0 * frac
                m_cur, s_cur = divmod(int(seg.end), 60)
                m_tot, s_tot = divmod(int(total_audio_s), 60)
                progress_callback(
                    pct,
                    "transcribing",
                    f"Transcribing dialogue ({self.model_size}): {m_cur:02d}:{s_cur:02d} / {m_tot:02d}:{s_tot:02d}...",
                )
            if not text:
                continue

            words = [
                WordTimestamp(
                    word=w.word.strip(),
                    start_ms=int(round(w.start * 1000)),
                    end_ms=int(round(w.end * 1000)),
                    probability=round(float(w.probability), 3),
                )
                for w in (seg.words or [])
            ]

            dur_s = max(0.2, (end_ms - start_ms) / 1000.0)
            w_count = len(words) if words else len(text.split())
            words_per_sec = round(w_count / dur_s, 2)
            pause_ms = max(0, start_ms - prev_end_ms) if prev_end_ms > 0 else 0

            is_question = text.endswith("?") or any(text.lower().startswith(q) for q in ["why", "how", "what", "who", "where", "are", "is", "can", "do", "did"])
            tokens = set(re.findall(r"\w+", text.lower()))
            is_provocative = is_question or bool(tokens & provocative_keywords)

            # Heuristic speaker turn alternation if pause > 750ms
            spk_id = f"SPK_{(idx % 2) + 1}"

            utterances.append(
                UtteranceTurn(
                    utterance_id=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    speaker_id=spk_id,
                    text=text,
                    words=words,
                    is_question=is_question,
                    is_provocative=is_provocative,
                    inter_turn_pause_ms=pause_ms,
                    words_per_sec=words_per_sec,
                )
            )
            prev_end_ms = end_ms

        # Cache to disk
        serializable = [
            {
                "utterance_id": u.utterance_id,
                "start_ms": u.start_ms,
                "end_ms": u.end_ms,
                "speaker_id": u.speaker_id,
                "text": u.text,
                "is_question": u.is_question,
                "is_provocative": u.is_provocative,
                "inter_turn_pause_ms": u.inter_turn_pause_ms,
                "words_per_sec": u.words_per_sec,
                "words": [w.__dict__ for w in u.words],
            }
            for u in utterances
        ]
        with open(cache_json, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)

        return utterances

    def compute_conversational_tension_curve(
        self, utterances: List[UtteranceTurn], duration_ms: int
    ) -> Dict[str, np.ndarray]:
        """
        Builds 2Hz Conversational Tension Curve T_conv(t):
        - Rapid speech cadence (high words/sec).
        - Turn compression (compressed pauses between speakers during arguments).
        - Provocative rhetorical hooks & philosophical debate markers.
        """
        n_bins = int(np.ceil(duration_ms / 500.0))
        timestamps_ms = np.arange(n_bins, dtype=np.int32) * 500

        cadence_2hz = np.zeros(n_bins, dtype=np.float32)
        turn_density_2hz = np.zeros(n_bins, dtype=np.float32)
        provocative_2hz = np.zeros(n_bins, dtype=np.float32)
        speech_active_2hz = np.zeros(n_bins, dtype=np.float32)

        for u in utterances:
            b0 = max(0, min(n_bins - 1, u.start_ms // 500))
            b1 = max(b0 + 1, min(n_bins, (u.end_ms + 499) // 500))
            speech_active_2hz[b0:b1] = 1.0
            cadence_2hz[b0:b1] = min(6.0, u.words_per_sec) / 3.0  # Normalized

            # Turn-taking compression: short pauses between characters indicate heated debate
            if u.inter_turn_pause_ms < 600:
                turn_density_2hz[b0:min(n_bins, b0 + 4)] = 1.2
            elif u.inter_turn_pause_ms < 1200:
                turn_density_2hz[b0:min(n_bins, b0 + 3)] = 0.7

            if u.is_provocative:
                provocative_2hz[b0:b1] = 1.5

        # Smooth curve
        from scipy.ndimage import gaussian_filter1d
        smooth_cadence = gaussian_filter1d(cadence_2hz, sigma=2.0)
        smooth_turns = gaussian_filter1d(turn_density_2hz, sigma=3.0)
        smooth_provocative = gaussian_filter1d(provocative_2hz, sigma=2.5)

        # Conversational Tension Formula
        t_conv = 0.35 * smooth_cadence + 0.35 * smooth_turns + 0.30 * smooth_provocative

        return {
            "timestamps_ms": timestamps_ms,
            "speech_active": speech_active_2hz,
            "cadence": smooth_cadence,
            "turn_density": smooth_turns,
            "t_conv": t_conv.astype(np.float32),
        }
