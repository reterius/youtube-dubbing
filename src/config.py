"""Hardware limits, paths, and environment bootstrap."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# ---------------------------------------------------------------------------
# Hardware / model limits (4 core / 8 GB RAM VPS)
# ---------------------------------------------------------------------------
CPU_THREADS = 4
COQUI_TOS_AGREED = "1"
MAX_SEGMENT_DURATION_SEC = 10.0
MERGE_GAP_THRESHOLD_SEC = 0.45
MAX_ATEMPO_SPEED = 1.25
TARGET_WORDS_PER_SEC = 2.4
REFERENCE_SKIP_INTRO_SEC = 10.0
REFERENCE_MIN_SEC = 16.0
REFERENCE_MAX_SEC = 22.0
REFERENCE_SAMPLE_RATE = 22050
AUDIO_SAMPLE_RATE = 44100
LAST_SEGMENT_TAIL_PAD_SEC = 1.5
WORD_BUDGET_OVERFLOW_RATIO = 1.20
OVERLAP_GUARD_SEC = 0.04
MAX_FIT_RETRIES = 5
MIN_FIT_WORDS = 2

NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"
NLLB_SRC_LANG = "tur_Latn"
NLLB_TGT_LANG = "eng_Latn"
XTTS_MODEL_ID = "tts_models/multilingual/multi-dataset/xtts_v2"

# TTS backend: "xtts" (default), "elevenlabs", or "openvoice"
TTS_BACKEND = os.environ.get("TTS_BACKEND", "xtts").strip().lower()
OPENVOICE_SPEAKER = os.environ.get("OPENVOICE_SPEAKER", "EN-US")
OPENVOICE_VENV_PYTHON = os.environ.get(
    "OPENVOICE_PYTHON",
    str(Path(__file__).resolve().parent.parent / ".venv-openvoice" / "bin" / "python"),
)
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
ELEVENLABS_MODEL_ID = os.environ.get(
    "ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"
).strip()

# Last-resort English rewrite LLM (local). Set REWRITE_LLM=0 to disable.
REWRITE_LLM = os.environ.get("REWRITE_LLM", "1").strip().lower()
REWRITE_MODEL_ID = os.environ.get(
    "REWRITE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"
).strip()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT / "workspace"
OPENVOICE_CKPT_DIR = Path(
    os.environ.get(
        "OPENVOICE_CKPT_DIR",
        str(PROJECT_ROOT / "models" / "openvoice" / "checkpoints_v2"),
    )
)
REWRITE_MODEL_DIR = Path(
    os.environ.get(
        "REWRITE_MODEL_DIR",
        str(PROJECT_ROOT / "models" / "qwen2.5-1.5b-instruct"),
    )
)


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (no extra dependency). Does not override existing env."""
    env_path = path or (PROJECT_ROOT / ".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            # allow bare API key line
            if "ELEVENLABS_API_KEY" not in os.environ and len(line) > 20:
                os.environ["ELEVENLABS_API_KEY"] = line.strip().strip('"').strip("'")
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def refresh_runtime_config() -> None:
    """Re-read TTS / ElevenLabs settings after load_dotenv or CLI overrides."""
    global TTS_BACKEND, ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID, ELEVENLABS_MODEL_ID
    TTS_BACKEND = os.environ.get("TTS_BACKEND", "xtts").strip().lower()
    ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "").strip()
    ELEVENLABS_MODEL_ID = os.environ.get(
        "ELEVENLABS_MODEL_ID", "eleven_multilingual_v2"
    ).strip()


def bootstrap_env() -> None:
    """Pin CPU thread counts and Coqui TOS flag before torch/TTS import."""
    load_dotenv()
    refresh_runtime_config()
    os.environ.setdefault("OMP_NUM_THREADS", str(CPU_THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(CPU_THREADS))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(CPU_THREADS))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(CPU_THREADS))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("COQUI_TOS_AGREED", COQUI_TOS_AGREED)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def apply_torch_threads() -> None:
    """Call after torch is importable."""
    import torch

    torch.set_num_threads(CPU_THREADS)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def ensure_ffmpeg() -> str:
    """Return ffmpeg binary path or raise RuntimeError."""
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg bulunamadı. Kurulum: apt install ffmpeg  (veya eşdeğeri)"
        )
    try:
        subprocess.run(
            [path, "-version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"ffmpeg çalıştırılamadı: {exc}") from exc
    return path


def ensure_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError("ffprobe bulunamadı (ffmpeg paketinin parçası).")
    return path


def video_workspace(video_id: str) -> Path:
    path = WORKSPACE_ROOT / video_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "chunks").mkdir(exist_ok=True)
    return path


def workspace_paths(video_id: str) -> dict[str, Path]:
    base = video_workspace(video_id)
    chunks = base / "chunks"
    return {
        "base": base,
        "raw_audio": base / "raw_audio.wav",
        "raw_transcript": base / "raw_transcript.json",
        "merged_segments": base / "merged_segments.json",
        "reference_voice": base / "reference_voice.wav",
        "translated_segments": base / "translated_segments.json",
        "chunks": chunks,
        "output_wav": base / "output_en.wav",
        "output_mp3": base / "output_en.mp3",
    }
