"""Shared settings. Most values can be overridden with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

W, H, FPS = 1080, 1920, 30

# BOT_STUB=1 swaps every AI model for a fast stand-in, for testing without downloads.
STUB = os.environ.get("BOT_STUB") == "1"

FORMATS = ["facts", "pov", "whatif", "loop"]

# Script writer: a small open model run locally with llama.cpp (free, no account).
# Set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL to use any OpenAI-compatible API instead.
LLM_REPO = os.environ.get("LLM_REPO", "Qwen/Qwen2.5-3B-Instruct-GGUF")
LLM_FILE = os.environ.get("LLM_FILE", "qwen2.5-3b-instruct-q4_k_m.gguf")

# Image model: fast few-step model that runs on a normal CPU.
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "SimianLuo/LCM_Dreamshaper_v7")
IMAGE_STEPS = int(os.environ.get("IMAGE_STEPS", "6"))
IMAGE_W, IMAGE_H = 512, 896

# Kokoro voices (American English).
VOICES = {
    "facts": ["am_michael", "af_heart"],
    "pov": ["af_heart", "af_bella"],
    "whatif": ["am_fenrir", "am_michael"],
}

MOODS = {
    "facts": ["uplifting", "mysterious"],
    "pov": ["dreamy", "mysterious"],
    "whatif": ["epic", "mysterious"],
    "loop": ["dreamy", "uplifting", "mysterious"],
}

HISTORY_FILE = ROOT / "history.json"


def font_path() -> str:
    for p in [
        ROOT / "assets/fonts/Anton-Regular.ttf",
        Path("/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]:
        if Path(p).exists():
            return str(p)
    raise FileNotFoundError("No bold font found; run the font download step")
