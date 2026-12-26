import os
import re
import sys
import hmac
import json
import time
import wave
import uuid
import shutil
import base64
import socket
import hashlib
import secrets
import asyncio
import threading
import subprocess
from typing import Optional, List, Dict, Any

import psutil
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Header, UploadFile, File, Form, Query
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

try:
    import edge_tts
    HAS_EDGE = True
except Exception:
    HAS_EDGE = False

# ================= ENVIRONMENT & PATHS =================
IS_COLAB = os.path.exists("/content")
IS_CLOUD = bool(
    os.environ.get("RENDER")
    or os.environ.get("RENDER_SERVICE_ID")
    or os.environ.get("SPACE_ID")
    or os.environ.get("PORT")
    or not IS_COLAB
)
HAS_FFMPEG = bool(shutil.which("ffmpeg"))

BASE_DRIVE_DIR = "/content/drive/MyDrive/AI_Voice_Studio"
if os.path.exists("/content/drive/MyDrive"):
    os.makedirs(BASE_DRIVE_DIR, exist_ok=True)
    CUSTOM_VOICES_DIR = os.path.join(BASE_DRIVE_DIR, "custom_voices")
    XTTS_WORKER_PATH = os.path.join(BASE_DRIVE_DIR, "xtts_worker.py")
    AUTH_CONFIG_PATH = os.path.join(BASE_DRIVE_DIR, ".studio_auth.json")
else:
    CUSTOM_VOICES_DIR = os.path.abspath("./custom_voices")
    os.makedirs(CUSTOM_VOICES_DIR, exist_ok=True)
    XTTS_WORKER_PATH = "/tmp/ai_voice_studio_daw/xtts_worker.py"
    AUTH_CONFIG_PATH = "/tmp/ai_voice_studio_daw/.studio_auth.json"

OUT_DIR = "/tmp/ai_voice_studio_daw/outputs"
XTTS_ENV_DIR = "/content/xtts_env" if (IS_COLAB and os.access("/content", os.W_OK)) else "/tmp/xtts_env"
XTTS_PYTHON = os.path.join(XTTS_ENV_DIR, "bin", "python")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CUSTOM_VOICES_DIR, exist_ok=True)

MAX_TAKES_IN_MEMORY = 15 if IS_CLOUD else 25

XTTS_WORKER_SOURCE = r'''import os
import re
import sys
import json

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch
import soundfile as sf
import numpy as np


def split_script_smart(text, lang="hi"):
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    text = re.sub(r"\s*([।\.!\?])\s*", r"\1 ", text).strip()
    max_len = 165 if lang == "hi" else 220

    raw_sents = re.split(r"(?<=[।\.!\?])\s+", text)
    chunks = []
    for sent in raw_sents:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_len:
            chunks.append(sent)
            continue
        sub_parts = re.split(r"(?<=[,;:\-—])\s+", sent)
        buf = ""
        for part in sub_parts:
            part = part.strip()
            if not part:
                continue
            if len(buf) + len(part) + 1 <= max_len:
                buf = (buf + " " + part).strip() if buf else part
            else:
                if buf:
                    chunks.append(buf)
                    buf = ""
                if len(part) <= max_len:
                    buf = part
                else:
                    words = part.split()
                    wbuf = ""
                    for w in words:
                        if len(wbuf) + len(w) + 1 <= max_len:
                            wbuf = (wbuf + " " + w).strip() if wbuf else w
                        else:
                            if wbuf:
                                chunks.append(wbuf)
                            wbuf = w
                    if wbuf:
                        buf = wbuf
        if buf:
            chunks.append(buf)

    merged = []
    i = 0
    while i < len(chunks):
        cur = chunks[i]
        if len(cur) < 18 and i + 1 < len(chunks) and len(cur) + len(chunks[i + 1]) + 1 <= max_len + 30:
            chunks[i + 1] = cur + " " + chunks[i + 1]
            i += 1
            continue
        if merged and len(cur) < 22 and len(merged[-1]) + len(cur) + 1 <= max_len + 30:
            merged[-1] = merged[-1] + " " + cur
        else:
            merged.append(cur)
        i += 1
    return merged


def apply_fade(audio, sr, fade_ms=15):
    n = int(sr * fade_ms / 1000.0)
    if n <= 1 or len(audio) < 2 * n:
        return audio
    out = audio.copy()
    out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


def trim_chunk_edges(audio, threshold=0.004, pad_samples=1200):
    if len(audio) == 0:
        return audio
    idx = np.where(np.abs(audio) > threshold)[0]
    if len(idx) == 0:
        return audio
    s = max(0, int(idx[0]) - pad_samples)
    e = min(len(audio), int(idx[-1]) + pad_samples)
    return audio[s:e]


def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ref_wav = cfg["ref_wav"]
    lang = cfg.get("lang", "hi")
    out_wav = cfg["out_wav"]
    text = cfg.get("text", "").strip()
    speed = float(cfg.get("speed", 1.0))
    temperature = float(cfg.get("temperature", 0.65))
    rep_penalty = float(cfg.get("repetition_penalty", 5.5))
    pause_sec = float(cfg.get("pause_sec", 0.25))

    chunks = split_script_smart(text, lang=lang)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"DEVICE={dev} | CHUNKS={len(chunks)}", flush=True)

    try:
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
        from TTS.config.shared_configs import BaseDatasetConfig
        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, XttsArgs, BaseDatasetConfig])
    except Exception:
        pass

    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)

    sr = 24000
    segments = []
    use_direct = False
    try:
        xtts_model = tts.synthesizer.tts_model
        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(
            audio_path=[ref_wav], gpt_cond_len=30, max_ref_length=30, sound_norm_refs=True
        )
        use_direct = True
    except Exception as e:
        print(f"WARN_DIRECT_FALLBACK={e}", flush=True)

    pause_arr = np.zeros(int(sr * max(0.05, min(1.2, pause_sec))), dtype=np.float32)

    for idx, ch in enumerate(chunks, 1):
        if use_direct:
            out = xtts_model.inference(
                text=ch, language=lang,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                temperature=temperature,
                length_penalty=1.0,
                repetition_penalty=rep_penalty,
                top_k=50, top_p=0.85,
                speed=speed,
                enable_text_splitting=False,
            )
            wav = np.asarray(out["wav"], dtype=np.float32)
        else:
            tmp_chunk = out_wav + f".part{idx}.wav"
            tts.tts_to_file(text=ch, speaker_wav=ref_wav, language=lang, file_path=tmp_chunk, speed=speed, split_sentences=False)
            wav, sr = sf.read(tmp_chunk, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            try:
                os.remove(tmp_chunk)
            except Exception:
                pass
        wav = apply_fade(trim_chunk_edges(wav), sr, fade_ms=15)
        if len(wav) > 0:
            segments.append(wav)
            if idx < len(chunks):
                segments.append(pause_arr)

    full_audio = np.concatenate(segments, axis=0)
    peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0
    if peak > 0.98:
        full_audio = full_audio * (0.95 / peak)
    sf.write(out_wav, full_audio, sr, subtype="PCM_16")
    print(f"DONE={dev} | SR={sr} | DUR={len(full_audio)/sr:.2f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def ensure_xtts_worker():
    if IS_CLOUD and not IS_COLAB:
        return
    try:
        os.makedirs(os.path.dirname(XTTS_WORKER_PATH), exist_ok=True)
        with open(XTTS_WORKER_PATH, "w", encoding="utf-8") as f:
            f.write(XTTS_WORKER_SOURCE.strip() + "\n")
    except Exception:
        pass


ensure_xtts_worker()

# ================= CONSTANTS & PRESETS =================
GEMINI_VOICES = [
    "Puck — Upbeat / Energetic", "Charon — Deep / Informative", "Kore — Firm / Clear",
    "Fenrir — Bold / Excitable", "Aoede — Smooth / Breezy", "Zephyr — Bright / Fresh",
    "Leda — Youthful / Crisp", "Orus — Firm / Strong", "Callirrhoe — Easygoing",
    "Autonoe — Bright / Clear", "Enceladus — Breathy / Soft", "Iapetus — Clear / Steady",
    "Umbriel — Calm / Easy", "Algieba — Smooth / Warm", "Despina — Smooth / Natural",
    "Erinome — Clear / Direct", "Algenib — Gravelly / Deep", "Rasalgethi — Informative",
    "Laomedeia — Upbeat", "Achernar — Soft / Gentle", "Alnilam — Firm / Confident",
    "Schedar — Even / Balanced", "Gacrux — Mature / Deep", "Pulcherrima — Forward",
    "Achird — Friendly", "Zubenelgenubi — Casual", "Vindemiatrix — Gentle",
    "Sadachbia — Lively", "Sadaltager — Knowledgeable", "Sulafat — Warm / Story"
]

GEMINI_TEXT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
]

OPENROUTER_FALLBACK_MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "deepseek/deepseek-chat-v3-0324:free",
]

FALLBACK_EDGE = [
    "hi-IN-MadhurNeural | hi-IN (Male)",
    "hi-IN-SwaraNeural | hi-IN (Female)",
    "en-US-AndrewMultilingualNeural | en-US (Male)",
    "en-US-AvaMultilingualNeural | en-US (Female)",
    "en-US-BrianMultilingualNeural | en-US (Male)",
    "en-US-EmmaMultilingualNeural | en-US (Female)",
    "de-DE-FlorianMultilingualNeural | de-DE (Male)",
    "fr-FR-RemyMultilingualNeural | fr-FR (Male)",
    "en-IN-PrabhatNeural | en-IN (Male)",
    "en-IN-NeerjaExpressiveNeural | en-IN (Female)"
]

DEFAULT_PERSONA = (
    "You are an expert Indian YouTube creator and voiceover scriptwriter known for energetic, "
    "punchy Hinglish storytelling, scroll-stopping 3-second hooks, and natural spoken rhythm. "
    "Keep spoken scripts clean and TTS-ready with natural punctuation—no emojis, stage notes, "
    "brackets, or timestamps inside spoken lines."
)

PERSONA_PRESETS = [
    {
        "id": "viral_facts",
        "label": "Viral Hinglish Facts",
        "prompt": DEFAULT_PERSONA,
    },
    {
        "id": "suspense",
        "label": "Mystery & Suspense",
        "prompt": (
            "You are a gripping Indian documentary & mystery narrator. Use dark curiosity, "
            "short punchy sentences, dramatic pauses with '...', and high-retention cliffhangers. "
            "Keep scripts clean and TTS-ready with no brackets or emojis."
        ),
    },
    {
        "id": "tech_ai",
        "label": "Tech & AI Explainer",
        "prompt": (
            "You are a sharp, friendly Indian tech & AI creator. Explain complex tech in simple "
            "everyday Hinglish analogies with crisp pacing and practical takeaways. "
            "Avoid jargon overload and keep spoken lines clean for TTS."
        ),
    },
    {
        "id": "finance",
        "label": "Finance & Money",
        "prompt": (
            "You are a trustworthy Indian personal finance educator. Speak clearly, practically, "
            "and energetically in Hinglish using real-life rupee examples and clear hooks. "
            "Keep scripts honest, educational, and TTS-ready."
        ),
    },
    {
        "id": "storyteller",
        "label": "Motivational Story",
        "prompt": (
            "You are a warm, emotionally resonant Hindi/Hinglish storyteller. Build vivid imagery, "
            "relatable struggles, and an uplifting memorable closing line. Keep spoken lines clean for TTS."
        ),
    },
    {
        "id": "pure_hindi",
        "label": "Pure Hindi Narrator",
        "prompt": (
            "You are an authoritative, crisp Hindi voiceover scriptwriter. Write exclusively in clean, "
            "natural Devanagari Hindi with proper punctuation (commas, '।', '...', '!'). "
            "Avoid unnecessary English slang, brackets, emojis, or stage directions."
        ),
    },
]


# ================= SECRETS & MULTI-KEY ROTATION MANAGER =================
def read_secret_one(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v and str(v).strip():
            return str(v).strip()
    except Exception:
        pass
    return ""


def mask_key(key: str) -> str:
    k = (key or "").strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def _parse_retry_after(resp) -> int:
    try:
        ra = resp.headers.get("Retry-After", "").strip()
        if ra.isdigit():
            return max(15, min(180, int(ra)))
    except Exception:
        pass
    return 60


class KeyEntry:
    def __init__(self, key: str, label: str, source: str):
        self.key = key
        self.label = label
        self.source = source
        self.cooldown_until = 0.0
        self.success_count = 0
        self.fail_count = 0
        self.rate_limit_count = 0
        self.last_status = "ready"
        self.last_error = ""
        self.last_used_at = 0.0

    def is_cooling(self) -> bool:
        return time.time() < self.cooldown_until

    def cooldown_left(self) -> int:
        return max(0, int(round(self.cooldown_until - time.time())))

    def mark_success(self):
        self.success_count += 1
        self.cooldown_until = 0.0
        self.last_status = "ok"
        self.last_error = ""
        self.last_used_at = time.time()

    def mark_error(self, err_msg: str, status_code: Optional[int] = None, cooldown_sec: int = 0):
        self.fail_count += 1
        self.last_used_at = time.time()
        self.last_error = (err_msg or "")[:180]
        is_rl = status_code == 429 or "429" in self.last_error or "quota" in self.last_error.lower() or "resource_exhausted" in self.last_error.lower()
        if is_rl:
            self.rate_limit_count += 1
            self.last_status = "rate_limited"
            self.cooldown_until = time.time() + (cooldown_sec or 60)
        elif status_code in (401, 403):
            self.last_status = "auth_error"
            self.cooldown_until = time.time() + (cooldown_sec or 300)
        else:
            self.last_status = "error"
            if cooldown_sec > 0:
                self.cooldown_until = time.time() + cooldown_sec

    def to_public(self) -> Dict[str, Any]:
        cd = self.cooldown_left()
        return {
            "label": self.label,
            "masked": mask_key(self.key),
            "source": self.source,
            "state": "cooldown" if cd > 0 else ("ok" if self.last_status == "ok" else ("error" if self.fail_count > 0 and self.success_count == 0 else "ready")),
            "cooldown_sec": cd,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "rate_limit_count": self.rate_limit_count,
            "last_status": self.last_status,
            "last_error": self.last_error,
        }


class KeyPoolManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.gemini: List[KeyEntry] = []
        self.openrouter: List[KeyEntry] = []
        self._gem_idx = 0
        self._or_idx = 0
        self.load_from_env()

    def load_from_env(self):
        gem_names = [
            "GEMINI_API_KEY",
            "GEMINI_API_KEY_1",
            "GEMINI_API_KEY_2",
            "GEMINI_API_KEY_3",
            "GEMINI_API_KEY_4",
            "GEMINI_API_KEYS",
            "GOOGLE_API_KEY",
        ]
        or_names = [
            "OPENROUTER_API_KEY",
            "OPENROUTER_API_KEY_1",
            "OPENROUTER_API_KEY_2",
            "OPENROUTER_API_KEY_3",
            "OPENROUTER_API_KEYS",
        ]
        with self._lock:
            self.gemini = self._collect_entries(gem_names, "GEMINI")
            self.openrouter = self._collect_entries(or_names, "OPENROUTER")

    def _collect_entries(self, names: List[str], prefix: str) -> List[KeyEntry]:
        entries, seen = [], set()
        for name in names:
            raw = read_secret_one(name)
            if not raw:
                continue
            parts = [p.strip() for p in re.split(r"[\n,;]+", raw) if p.strip()]
            for i, k in enumerate(parts):
                if k in seen:
                    continue
                seen.add(k)
                lbl = name if len(parts) == 1 else f"{name}#{i + 1}"
                entries.append(KeyEntry(key=k, label=lbl, source=f"env:{name}"))
        return entries

    def _get_ordered_unlocked(self, pool: List[KeyEntry], start_idx: int) -> List[KeyEntry]:
        n = len(pool)
        if n == 0:
            return []
        rotated = [pool[(start_idx + i) % n] for i in range(n)]
        healthy = [e for e in rotated if not e.is_cooling()]
        cooling = sorted([e for e in rotated if e.is_cooling()], key=lambda x: x.cooldown_until)
        return healthy + cooling

    def get_gemini_candidates(self) -> List[KeyEntry]:
        with self._lock:
            return self._get_ordered_unlocked(self.gemini, self._gem_idx)

    def get_openrouter_candidates(self) -> List[KeyEntry]:
        with self._lock:
            return self._get_ordered_unlocked(self.openrouter, self._or_idx)

    def advance_gemini(self, used_entry: KeyEntry):
        with self._lock:
            for i, e in enumerate(self.gemini):
                if e is used_entry:
                    self._gem_idx = (i + 1) % max(1, len(self.gemini))
                    break

    def advance_openrouter(self, used_entry: KeyEntry):
        with self._lock:
            for i, e in enumerate(self.openrouter):
                if e is used_entry:
                    self._or_idx = (i + 1) % max(1, len(self.openrouter))
                    break

    def add_or_update(self, gemini_keys: List[str], openrouter_keys: List[str], replace: bool = False):
        added_gem = 0
        added_or = 0
        with self._lock:
            if replace:
                self.gemini = [e for e in self.gemini if e.source.startswith("env:")]
                self._gem_idx = 0
                if openrouter_keys:
                    self.openrouter = [e for e in self.openrouter if e.source.startswith("env:")]
                    self._or_idx = 0

            existing_gem = {e.key: e for e in self.gemini}
            for raw_k in gemini_keys:
                k = (raw_k or "").strip()
                if not k:
                    continue
                if k in existing_gem:
                    existing_gem[k].cooldown_until = 0.0
                    existing_gem[k].last_status = "ready"
                    existing_gem[k].last_error = ""
                else:
                    lbl = f"UI_GEMINI_KEY_{len(self.gemini) + 1}"
                    entry = KeyEntry(key=k, label=lbl, source="ui_runtime")
                    self.gemini.append(entry)
                    existing_gem[k] = entry
                    added_gem += 1

            existing_or = {e.key: e for e in self.openrouter}
            for raw_k in openrouter_keys:
                k = (raw_k or "").strip()
                if not k:
                    continue
                if k in existing_or:
                    existing_or[k].cooldown_until = 0.0
                    existing_or[k].last_status = "ready"
                    existing_or[k].last_error = ""
                else:
                    lbl = f"UI_OPENROUTER_KEY_{len(self.openrouter) + 1}"
                    entry = KeyEntry(key=k, label=lbl, source="ui_runtime")
                    self.openrouter.append(entry)
                    existing_or[k] = entry
                    added_or += 1

        return added_gem, added_or

    def reset_cooldowns(self):
        with self._lock:
            for e in self.gemini + self.openrouter:
                e.cooldown_until = 0.0
                if e.last_status in ("rate_limited", "error", "auth_error"):
                    e.last_status = "ready"
                    e.last_error = ""

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            gem = [e.to_public() for e in self.gemini]
            orr = [e.to_public() for e in self.openrouter]
            return {
                "gemini": gem,
                "openrouter": orr,
                "gemini_total": len(gem),
                "gemini_healthy": sum(1 for e in gem if e["state"] != "cooldown"),
                "openrouter_total": len(orr),
                "openrouter_healthy": sum(1 for e in orr if e["state"] != "cooldown"),
            }


KEY_POOL = KeyPoolManager()


# ================= PERMANENT AUTH =================
def load_permanent_password():
    """Priority: 1) Env/Colab Secret STUDIO_PASSWORD -> 2) Saved .studio_auth.json -> 3) Generate once."""
    sec_pwd = read_secret_one("STUDIO_PASSWORD")
    if sec_pwd:
        return sec_pwd, "Env Secret (STUDIO_PASSWORD)"
    if os.path.exists(AUTH_CONFIG_PATH):
        try:
            with open(AUTH_CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = (json.load(f).get("password") or "").strip()
            if saved:
                return saved, "Saved File (.studio_auth.json)"
        except Exception:
            pass
    new_pwd = secrets.token_urlsafe(8)
    try:
        os.makedirs(os.path.dirname(AUTH_CONFIG_PATH), exist_ok=True)
        with open(AUTH_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"password": new_pwd, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except Exception:
        pass
    return new_pwd, "Auto-Generated (Set STUDIO_PASSWORD env var!)"


def compute_session_token(user: str, pwd: str) -> str:
    """Deterministic HMAC token so user stays logged in across Render sleeps/restarts."""
    return hmac.new(
        f"{user}:{pwd}".encode("utf-8"),
        b"ai_voice_studio_cyber_daw_v52_permanent_lock",
        hashlib.sha256,
    ).hexdigest()


# PASSWORD LOCK IS ALWAYS ON BY DEFAULT
AUTH_REQUIRED = True
STUDIO_USER = "studio_user"
STUDIO_PASS, PWD_SOURCE = load_permanent_password()
ACTIVE_SESSION_TOKEN = compute_session_token(STUDIO_USER, STUDIO_PASS)

EDGE_VOICES_LIST: List[str] = []
TAKES: List[Dict[str, Any]] = []
TAKES_MAP: Dict[str, Dict[str, Any]] = {}
XTTS_INSTALL_STATE = {"running": False, "ok": False, "message": ""}


def preload_edge_voices():
    global EDGE_VOICES_LIST
    if not HAS_EDGE:
        EDGE_VOICES_LIST = list(FALLBACK_EDGE)
        return
    res = {"voices": None}

    def _run():
        try:
            res["voices"] = asyncio.run(edge_tts.list_voices())
        except Exception:
            pass

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=12)
    if res["voices"]:
        out = [
            f"{v.get('ShortName','')} | {v.get('Locale','')} ({v.get('Gender','')})"
            for v in res["voices"]
            if v.get("ShortName")
        ]
        out.sort(
            key=lambda s: (
                0 if "| hi-IN" in s else (1 if "Multilingual" in s else (2 if "| en-IN" in s else (3 if "-IN (" in s else 4))),
                s,
            )
        )
        EDGE_VOICES_LIST = out
    else:
        EDGE_VOICES_LIST = list(FALLBACK_EDGE)


preload_edge_voices()


# ================= HARDWARE, AUDIO & DSP HELPERS =================
def get_gpu_info():
    if IS_CLOUD and not IS_COLAB:
        return False, "Cloud CPU", ""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,temperature.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=4
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            name = parts[0]
            vram = parts[1] if len(parts) > 1 else ""
            temp = f"{parts[2]}°C" if len(parts) > 2 else ""
            return True, name, f"{vram} {temp}".strip()
    except Exception:
        pass
    return False, "CPU Only", ""


def xtts_is_ready():
    if not os.path.exists(XTTS_PYTHON):
        return False
    try:
        r = subprocess.run([XTTS_PYTHON, "-c", "import TTS, torch, soundfile"], capture_output=True, timeout=12)
        return r.returncode == 0
    except Exception:
        return False


def get_system_status():
    gpu_ok, gpu_name, gpu_vram = get_gpu_info()
    vm = psutil.virtual_memory()
    ks = KEY_POOL.snapshot()
    return {
        "is_cloud": IS_CLOUD,
        "has_ffmpeg": HAS_FFMPEG,
        "has_edge": HAS_EDGE,
        "gpu_ok": gpu_ok,
        "gpu_name": gpu_name,
        "gpu_vram": gpu_vram,
        "cpu_pct": int(psutil.cpu_percent(interval=None)),
        "ram_used": round(vm.used / (1024 ** 3), 2),
        "ram_total": round(vm.total / (1024 ** 3), 2),
        "ram_pct": int(vm.percent),
        "gemini_keys": ks["gemini_total"],
        "gemini_healthy": ks["gemini_healthy"],
        "openrouter_keys": ks["openrouter_total"],
        "has_openrouter": ks["openrouter_total"] > 0,
        "key_status": ks,
        "edge_count": len(EDGE_VOICES_LIST),
        "xtts_ready": xtts_is_ready(),
        "pwd_source": PWD_SOURCE,
    }


def list_profiles_meta():
    os.makedirs(CUSTOM_VOICES_DIR, exist_ok=True)
    out = []
    for f in sorted(os.listdir(CUSTOM_VOICES_DIR)):
        if f.lower().endswith(".wav"):
            p = os.path.join(CUSTOM_VOICES_DIR, f)
            out.append({"name": os.path.splitext(f)[0], "size_kb": max(1, os.path.getsize(p) // 1024)})
    return out


def clean_ref_audio(src_path, dst_wav, do_clean=True):
    if not HAS_FFMPEG:
        shutil.copyfile(src_path, dst_wav)
        return dst_wav, "Raw Copy (ffmpeg not installed)"
    if do_clean:
        filt = "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB,highpass=f=75,lowpass=f=8500,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-t", "28", "-af", filt, "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", dst_wav],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if r.returncode == 0 and os.path.exists(dst_wav) and os.path.getsize(dst_wav) > 3000:
            return dst_wav, "Auto-Noise Cut + Normalized"
    r2 = subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-t", "28", "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", dst_wav],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if r2.returncode == 0 and os.path.exists(dst_wav):
        return dst_wav, "Standard 22kHz WAV"
    return src_path, "Raw Audio"


def apply_daw_mastering(src_path, out_wav, out_mp3, mastering: dict):
    """Apply ffmpeg mastering if ffmpeg exists; otherwise pass through raw format cleanly (Render Free safe)."""
    if not HAS_FFMPEG:
        ext = os.path.splitext(src_path)[1].lower()
        final_wav = ""
        final_mp3 = ""
        if ext == ".mp3":
            shutil.copyfile(src_path, out_mp3)
            final_mp3 = out_mp3
        else:
            shutil.copyfile(src_path, out_wav)
            final_wav = out_wav
        return final_wav, final_mp3, False

    filters = []
    gain_db = float(mastering.get("gain_db", 0.0))
    warmth = float(mastering.get("warmth", 25))
    clarity = float(mastering.get("clarity", 30))
    polish = bool(mastering.get("polish", True))
    loudnorm = bool(mastering.get("loudnorm", True))

    if polish:
        filters.append("highpass=f=65")
        bass_g = round((warmth / 100.0) * 4.5, 2)
        clar_g = round((clarity / 100.0) * 4.0, 2)
        if bass_g > 0.2:
            filters.append(f"equalizer=f=180:t=q:w=1.2:g={bass_g}")
        if clar_g > 0.2:
            filters.append(f"equalizer=f=3200:t=q:w=1.4:g={clar_g}")
        filters.append("acompressor=threshold=-18dB:ratio=2.4:attack=15:release=120")

    if abs(gain_db) >= 0.2:
        filters.append(f"volume={gain_db}dB")

    if loudnorm:
        filters.append("loudnorm=I=-15:TP=-1.5:LRA=9")

    af_args = ["-af", ",".join(filters)] if filters else []
    r1 = subprocess.run(
        ["ffmpeg", "-y", "-i", src_path] + af_args + ["-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if r1.returncode != 0 or not os.path.exists(out_wav):
        subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    final_wav = out_wav if os.path.exists(out_wav) else ""
    final_mp3 = ""
    if final_wav:
        subprocess.run(["ffmpeg", "-y", "-i", final_wav, "-b:a", "192k", out_mp3], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if os.path.exists(out_mp3):
            final_mp3 = out_mp3
    elif src_path.lower().endswith(".mp3") and os.path.exists(src_path):
        shutil.copyfile(src_path, out_mp3)
        final_mp3 = out_mp3

    return final_wav, final_mp3, True


def register_take(engine: str, label: str, wav_path: str, mp3_path: str):
    tid = uuid.uuid4().hex[:10]
    rec = {
        "id": tid,
        "engine": engine,
        "label": label,
        "time": time.strftime("%H:%M:%S"),
        "wav": wav_path or "",
        "mp3": mp3_path or "",
        "has_wav": bool(wav_path and os.path.exists(wav_path)),
        "has_mp3": bool(mp3_path and os.path.exists(mp3_path)),
    }
    TAKES.insert(0, rec)
    TAKES_MAP[tid] = rec
    while len(TAKES) > MAX_TAKES_IN_MEMORY:
        old = TAKES.pop()
        TAKES_MAP.pop(old["id"], None)
        for p in (old.get("wav"), old.get("mp3")):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    return {
        "id": tid,
        "engine": engine,
        "label": label,
        "time": rec["time"],
        "has_wav": rec["has_wav"],
        "has_mp3": rec["has_mp3"],
    }


# ================= AI PROVIDER CALLERS (MULTI-KEY + FALLBACK) =================
def _safe_json(resp) -> dict:
    try:
        return resp.json()
    except Exception:
        return {}


def call_gemini_tts_sync(key: str, model_id: str, voice_name: str, prompt_text: str):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}}
        }
    }
    r = requests.post(url, json=payload, timeout=90)
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    for p in data.get("candidates", [{}])[0].get("content", {}).get("parts", []):
        inl = p.get("inlineData") or p.get("inline_data")
        if inl and inl.get("data"):
            return base64.b64decode(inl["data"]), inl.get("mimeType") or inl.get("mime_type") or "audio/L16;rate=24000"
    raise RuntimeError("No audio output from Gemini")


def _normalize_gemini_contents(messages: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    contents: List[Dict[str, Any]] = []
    for m in messages:
        role = "model" if m.get("role") in ("assistant", "model") else "user"
        text = (m.get("content") or "").strip()
        if not text:
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n\n" + text
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if not contents or contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "Hello"}]})
    return contents


def call_gemini_text_sync(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    temperature: float = 0.75,
    max_tokens: int = 2048,
    json_mode: bool = False,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    gen_cfg: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload: Dict[str, Any] = {
        "contents": _normalize_gemini_contents(messages),
        "generationConfig": gen_cfg,
    }
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}

    r = requests.post(url, json=payload, timeout=45)
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:220]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err

    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Empty candidates from Gemini")
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    out = "\n".join(texts).strip()
    if not out:
        raise RuntimeError("Empty text response from Gemini")
    return out


def call_openrouter_text_sync(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    temperature: float = 0.75,
    max_tokens: int = 2048,
) -> tuple[str, str]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ai-voice-studio.onrender.com",
        "X-Title": "AI Voice Studio PRO",
    }

    def _build_msgs(include_system: bool):
        out = []
        if include_system and system_prompt.strip():
            out.append({"role": "system", "content": system_prompt.strip()})
        for m in messages:
            role = m.get("role", "user")
            if role not in ("user", "assistant", "system"):
                role = "user"
            content = (m.get("content") or "").strip()
            if content:
                out.append({"role": role, "content": content})
        if not include_system and system_prompt.strip() and out:
            first_u = next((x for x in out if x["role"] == "user"), None)
            if first_u:
                first_u["content"] = f"Instructions:\n{system_prompt.strip()}\n\n{first_u['content']}"
        return out

    payload = {
        "model": model_id,
        "messages": _build_msgs(include_system=True),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=45)
    data = _safe_json(r)

    # Some free models reject system role -> retry once with instructions merged into user prompt
    if r.status_code == 400 and system_prompt.strip():
        err_text = (data.get("error", {}).get("message") or r.text or "").lower()
        if "system" in err_text or "developer" in err_text:
            payload["messages"] = _build_msgs(include_system=False)
            r = requests.post(url, headers=headers, json=payload, timeout=45)
            data = _safe_json(r)

    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:220]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("No choices returned from OpenRouter")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("Empty content returned from OpenRouter")
    actual_model = data.get("model") or model_id
    return content, actual_model


def generate_text_with_fallback(
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    preferred_or_model: str = "openrouter/free",
    provider_mode: str = "auto",
    temperature: float = 0.75,
    max_tokens: int = 2048,
    json_mode: bool = False,
) -> Dict[str, Any]:
    """
    Auto-rotates through GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3...
    and OPENROUTER_API_KEY with automatic fallback on 429 or any error.
    """
    mode = (provider_mode or "auto").strip().lower()
    if mode == "openrouter_first":
        order = ["openrouter", "gemini"]
    elif mode == "gemini_only":
        order = ["gemini"]
    elif mode == "openrouter_only":
        order = ["openrouter"]
    else:
        order = ["gemini", "openrouter"]

    attempts: List[str] = []
    or_models = [preferred_or_model] if preferred_or_model else []
    for m in OPENROUTER_FALLBACK_MODELS:
        if m not in or_models:
            or_models.append(m)
    or_models = or_models[:3]  # cap fallback depth for fast response

    for provider in order:
        if provider == "gemini":
            candidates = KEY_POOL.get_gemini_candidates()
            if not candidates:
                attempts.append("Gemini: No key configured")
                continue
            for entry in candidates:
                last_err = None
                for gem_model in GEMINI_TEXT_MODELS[:2]:
                    try:
                        text = call_gemini_text_sync(
                            api_key=entry.key,
                            model_id=gem_model,
                            messages=messages,
                            system_prompt=system_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            json_mode=json_mode,
                        )
                        entry.mark_success()
                        KEY_POOL.advance_gemini(entry)
                        attempts.append(f"{entry.label} ({gem_model}): OK")
                        return {
                            "text": text,
                            "provider": "gemini",
                            "model": gem_model,
                            "key_label": entry.label,
                            "attempts": attempts,
                        }
                    except Exception as e:
                        last_err = e
                        sc = getattr(e, "status_code", None)
                        ra = getattr(e, "retry_after", 60)
                        msg = str(e)
                        attempts.append(f"{entry.label} ({gem_model}): {msg[:95]}")
                        # If rate-limited or invalid key, immediately rotate to next key
                        if sc in (429, 401, 403):
                            entry.mark_error(msg, status_code=sc, cooldown_sec=ra if sc == 429 else 300)
                            break
                        # For 404/model issues try next Gemini model on same key
                        if sc == 404:
                            continue
                        # Other transient error -> mark and try next key
                        entry.mark_error(msg, status_code=sc, cooldown_sec=15)
                        break
                if last_err is None:
                    break

        elif provider == "openrouter":
            candidates = KEY_POOL.get_openrouter_candidates()
            if not candidates:
                attempts.append("OpenRouter: No key configured")
                continue
            for entry in candidates:
                for or_model in or_models:
                    try:
                        text, actual_model = call_openrouter_text_sync(
                            api_key=entry.key,
                            model_id=or_model,
                            messages=messages,
                            system_prompt=system_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        entry.mark_success()
                        KEY_POOL.advance_openrouter(entry)
                        attempts.append(f"{entry.label} ({actual_model}): OK")
                        return {
                            "text": text,
                            "provider": "openrouter",
                            "model": actual_model,
                            "key_label": entry.label,
                            "attempts": attempts,
                        }
                    except Exception as e:
                        sc = getattr(e, "status_code", None)
                        ra = getattr(e, "retry_after", 60)
                        msg = str(e)
                        attempts.append(f"{entry.label} ({or_model}): {msg[:95]}")
                        if sc in (401, 402, 403):
                            entry.mark_error(msg, status_code=sc, cooldown_sec=300)
                            break
                        if sc == 429:
                            entry.mark_error(msg, status_code=429, cooldown_sec=ra)
                            # Try next free model OR next key; continue trying next free model if only 1 OR key
                            if len(candidates) > 1:
                                break
                            continue
                        continue

    raise RuntimeError("All configured AI keys/providers failed:\n" + "\n".join(attempts))


def _extract_json_object(raw: str) -> Optional[dict]:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Outermost braces fallback
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _normalize_shorts_pack(raw_text: str, topic: str) -> Dict[str, Any]:
    parsed = _extract_json_object(raw_text)
    if parsed:
        script = str(parsed.get("script") or "").strip()
        hook = str(parsed.get("hook") or "").strip()
        if script and not hook:
            hook = re.split(r"(?<=[।\.!\?])\s+", script)[0].strip()
        if hook and script and hook[:25].lower() not in script[:160].lower():
            # Keep hook accessible both separately and at the start of spoken script
            script = f"{hook} {script}".strip()
        seo_title = str(parsed.get("seo_title") or parsed.get("title") or topic).strip()
        description = str(parsed.get("description") or "").strip()

        raw_ht = parsed.get("hashtags") or []
        if isinstance(raw_ht, str):
            raw_ht = re.split(r"[\s,]+", raw_ht)
        hashtags, seen_h = [], set()
        for h in raw_ht:
            hs = re.sub(r"[^A-Za-z0-9_\u0900-\u097F#]", "", str(h).strip())
            if not hs:
                continue
            if not hs.startswith("#"):
                hs = "#" + hs
            hl = hs.lower()
            if hl not in seen_h:
                seen_h.add(hl)
                hashtags.append(hs)
        if "#shorts" not in seen_h:
            hashtags.insert(0, "#Shorts")

        raw_tags = parsed.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [x.strip() for x in raw_tags.split(",")]
        tags, seen_t = [], set()
        for t in raw_tags:
            ts = str(t).strip().lstrip("#")
            if ts and ts.lower() not in seen_t:
                seen_t.add(ts.lower())
                tags.append(ts)

        return {
            "hook": hook,
            "script": script,
            "seo_title": seo_title[:95],
            "description": description,
            "hashtags": hashtags[:10],
            "tags": tags[:20],
        }

    # Graceful plain-text fallback
    cleaned = raw_text.strip()
    first_line = re.split(r"(?<=[।\.!\?\n])\s*", cleaned)[0].strip()[:140]
    slug_words = [w for w in re.findall(r"[A-Za-z0-9]+", topic) if len(w) > 2][:4]
    return {
        "hook": first_line,
        "script": cleaned,
        "seo_title": (topic[:62] + " | Shocking Truth") if len(topic) < 50 else topic[:70],
        "description": f"{topic} — जानिए पूरी सच्चाई 45 सेकंड में! Like & Subscribe for more shorts.",
        "hashtags": ["#Shorts", "#HindiFacts", "#ViralShorts", "#YouTubeShorts", "#Trending"],
        "tags": list(dict.fromkeys(slug_words + ["youtube shorts", "hindi facts", "hinglish shorts", "viral facts", "shorts india"])),
    }


def _clean_spoken_script(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"\((?:pause|beat|sfx|music|hook|outro|intro)[^)]*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


# ================= FRONTEND HTML (CYBER DAW v6) =================
FRONTEND_HTML = r"""<!DOCTYPE html>
<html lang="hi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>AI Voice Studio PRO — CYBER DAW v6 (Render Cloud)</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎙️</text></svg>" />
<style>
  :root {
    --bg-0: #050810;
    --bg-1: #0a101d;
    --bg-2: #0f172a;
    --glass: rgba(13, 21, 38, 0.84);
    --glass-2: rgba(18, 28, 50, 0.92);
    --border: rgba(56, 189, 248, 0.16);
    --border-hi: rgba(0, 240, 255, 0.55);
    --cyan: #00f0ff;
    --cyan-2: #0ea5e9;
    --violet: #a855f7;
    --magenta: #ec4899;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #f43f5e;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --dim: #64748b;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; height: 100%; width: 100%;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background:
      radial-gradient(circle at 12% 8%, rgba(0, 240, 255, 0.11), transparent 36%),
      radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.13), transparent 40%),
      radial-gradient(circle at 50% 95%, rgba(14, 165, 233, 0.08), transparent 45%),
      var(--bg-0);
    color: var(--text);
    overflow-x: hidden;
  }

  /* LOGIN OVERLAY */
  #loginOverlay {
    position: fixed; inset: 0; z-index: 9999;
    background: radial-gradient(circle at 30% 20%, rgba(0,240,255,0.14), transparent 45%),
                radial-gradient(circle at 80% 80%, rgba(168,85,247,0.16), transparent 45%),
                #04070e;
    display: none; align-items: center; justify-content: center; padding: 20px;
  }
  .login-card {
    width: 100%; max-width: 410px;
    background: var(--glass-2);
    border: 1px solid rgba(0, 240, 255, 0.28);
    border-radius: 20px; padding: 30px 26px;
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.7), 0 0 35px rgba(0, 240, 255, 0.12);
    backdrop-filter: blur(18px);
  }
  .login-logo { display: flex; align-items: center; gap: 12px; margin-bottom: 18px; }
  .logo-orb {
    width: 44px; height: 44px; border-radius: 13px;
    background: linear-gradient(135deg, var(--cyan), var(--violet));
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; box-shadow: 0 0 22px rgba(0, 240, 255, 0.45);
  }
  .login-title { font-size: 20px; font-weight: 800; letter-spacing: 0.4px; }
  .login-sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }
  .inp-group { margin-bottom: 13px; }
  .inp-group label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; font-weight: 700; }
  .cyber-input, .cyber-select, .cyber-textarea {
    width: 100%; background: rgba(6, 11, 22, 0.92); color: var(--text);
    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 11px;
    padding: 10px 13px; font-size: 13.5px; outline: none; transition: 0.2s;
  }
  .cyber-input:focus, .cyber-select:focus, .cyber-textarea:focus {
    border-color: var(--cyan); box-shadow: 0 0 0 3px rgba(0, 240, 255, 0.14);
  }
  .cyber-textarea { resize: vertical; line-height: 1.55; min-height: 115px; font-family: inherit; }
  .btn-neon {
    width: 100%; border: none; border-radius: 12px; padding: 13px 18px;
    font-size: 14px; font-weight: 800; letter-spacing: 0.4px; cursor: pointer;
    color: #030a14;
    background: linear-gradient(90deg, #00f0ff 0%, #38bdf8 48%, #a855f7 100%);
    box-shadow: 0 8px 28px rgba(0, 240, 255, 0.26);
    transition: transform 0.15s, box-shadow 0.2s, opacity 0.2s;
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
  }
  .btn-neon:hover { transform: translateY(-1px); box-shadow: 0 10px 34px rgba(0, 240, 255, 0.38); }
  .btn-neon:active { transform: scale(0.99); }
  .btn-neon:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }

  .btn-ghost {
    background: rgba(15, 25, 48, 0.88); color: #cbd5e1;
    border: 1px solid rgba(148, 163, 184, 0.24); border-radius: 10px;
    padding: 8px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: 0.18s; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    text-decoration: none;
  }
  .btn-ghost:hover { border-color: var(--cyan); color: var(--cyan); background: rgba(0, 240, 255, 0.08); }
  .btn-accent {
    background: rgba(0, 240, 255, 0.14); color: #a5f3fc;
    border: 1px solid rgba(0, 240, 255, 0.45);
  }
  .btn-accent:hover { background: rgba(0, 240, 255, 0.25); color: #fff; }
  .btn-violet {
    background: rgba(168, 85, 247, 0.16); color: #e9d5ff;
    border: 1px solid rgba(168, 85, 247, 0.45);
  }
  .btn-violet:hover { background: rgba(168, 85, 247, 0.28); color: #fff; }
  .btn-danger { border-color: rgba(244, 63, 94, 0.4); color: #fda4af; }
  .btn-danger:hover { border-color: var(--red); background: rgba(244, 63, 94, 0.15); color: #fff; }

  /* APP SHELL */
  #appShell { display: none; min-height: 100vh; flex-direction: column; }

  /* TOP BAR */
  .topbar {
    position: sticky; top: 0; z-index: 50;
    background: rgba(7, 11, 22, 0.92); backdrop-filter: blur(16px);
    border-bottom: 1px solid var(--border);
    padding: 10px 16px; display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap;
  }
  .brand-wrap { display: flex; align-items: center; gap: 10px; }
  .menu-toggle {
    display: none; background: rgba(15,25,48,0.9); border: 1px solid var(--border);
    color: var(--cyan); border-radius: 9px; padding: 7px 10px; font-size: 16px; cursor: pointer;
  }
  .brand-name {
    font-size: 16px; font-weight: 800; letter-spacing: 0.6px;
    background: linear-gradient(90deg, #fff, #7dd3fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .badge-pro {
    font-size: 10px; font-weight: 800; padding: 3px 9px; border-radius: 999px;
    background: linear-gradient(90deg, var(--cyan), var(--violet)); color: #030712;
  }
  .telemetry-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill {
    font-size: 11px; font-weight: 600; color: #cbd5e1;
    background: rgba(13, 22, 42, 0.95); border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 999px; padding: 5px 10px; display: inline-flex; align-items: center; gap: 6px;
    white-space: nowrap;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot-green { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot-amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot-red { background: var(--red); box-shadow: 0 0 8px var(--red); }
  .dot-cyan { background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }

  /* MAIN 3-COLUMN DAW GRID */
  .daw-layout {
    flex: 1; display: grid;
    grid-template-columns: 225px minmax(0, 1fr) 305px;
    gap: 14px; padding: 14px; padding-bottom: 132px;
    max-width: 1720px; width: 100%; margin: 0 auto;
  }

  /* SIDEBAR */
  .sidebar {
    background: var(--glass); border: 1px solid var(--border);
    border-radius: 16px; padding: 12px; display: flex; flex-direction: column;
    justify-content: space-between; gap: 12px; height: fit-content; position: sticky; top: 66px;
  }
  .nav-list { display: flex; flex-direction: column; gap: 4px; }
  .nav-btn {
    width: 100%; text-align: left; background: transparent; color: var(--muted);
    border: 1px solid transparent; border-radius: 11px; padding: 10px 12px;
    font-size: 13px; font-weight: 600; cursor: pointer;
    display: flex; align-items: center; gap: 9px; transition: 0.18s;
  }
  .nav-btn:hover { background: rgba(0, 240, 255, 0.06); color: var(--text); }
  .nav-btn.active {
    background: linear-gradient(90deg, rgba(0, 240, 255, 0.18), rgba(168, 85, 247, 0.08));
    color: var(--cyan); border-color: rgba(0, 240, 255, 0.35);
    box-shadow: inset 3px 0 0 var(--cyan);
  }
  .nav-ico { font-size: 15px; width: 20px; text-align: center; }
  .nav-tag {
    margin-left: auto; font-size: 9px; font-weight: 800; padding: 2px 6px;
    border-radius: 999px; background: rgba(0, 240, 255, 0.16); color: var(--cyan);
  }
  .pipe-card {
    background: rgba(6, 12, 24, 0.9); border: 1px solid rgba(16, 185, 129, 0.25);
    border-radius: 12px; padding: 11px; font-size: 11px; color: var(--muted); line-height: 1.55;
  }
  .pipe-card b { color: var(--green); display: block; margin-bottom: 3px; font-size: 11.5px; }

  /* GLASS PANELS */
  .panel {
    background: var(--glass); border: 1px solid var(--border);
    border-radius: 16px; padding: 16px; backdrop-filter: blur(14px);
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35);
  }
  .panel-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; margin-bottom: 14px;
    padding-bottom: 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  }
  .panel-title { font-size: 16px; font-weight: 800; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .section-lbl {
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.7px; color: var(--muted); margin: 12px 0 7px;
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }

  /* CHIPS & SUB-TABS */
  .chip-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 10px; }
  .chip {
    background: rgba(14, 24, 46, 0.95); color: #bae6fd;
    border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 999px;
    padding: 5px 11px; font-size: 11.5px; font-weight: 600; cursor: pointer; transition: 0.16s;
  }
  .chip:hover, .chip.active {
    background: rgba(0, 240, 255, 0.18); border-color: var(--cyan); color: #fff;
    box-shadow: 0 0 14px rgba(0, 240, 255, 0.22);
  }
  .seg-tabs {
    display: inline-flex; background: rgba(6, 11, 22, 0.92);
    border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 11px; padding: 3px; gap: 3px;
  }
  .seg-tab {
    background: transparent; border: none; color: var(--muted);
    padding: 7px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer; transition: 0.15s;
  }
  .seg-tab.active {
    background: linear-gradient(90deg, rgba(0, 240, 255, 0.22), rgba(168, 85, 247, 0.22));
    color: #fff;
  }

  /* VOICE CARDS */
  .voice-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
    gap: 10px; margin: 10px 0 14px;
  }
  .voice-card {
    background: rgba(8, 15, 30, 0.92); border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 13px; padding: 11px; cursor: pointer; transition: 0.18s;
  }
  .voice-card:hover { border-color: rgba(0, 240, 255, 0.5); transform: translateY(-1px); }
  .voice-card.selected {
    border-color: var(--cyan);
    background: linear-gradient(155deg, rgba(0, 240, 255, 0.14), rgba(168, 85, 247, 0.1));
    box-shadow: 0 0 20px rgba(0, 240, 255, 0.18);
  }
  .mini-wave { height: 24px; width: 100%; margin-bottom: 7px; opacity: 0.85; }
  .vc-name { font-size: 13px; font-weight: 700; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .vc-meta { font-size: 11px; color: var(--muted); margin-top: 2px; display: flex; align-items: center; justify-content: space-between; }
  .vc-tag {
    font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px;
    background: rgba(0, 240, 255, 0.14); color: var(--cyan); border: 1px solid rgba(0, 240, 255, 0.3);
    margin-top: 6px; display: inline-block;
  }
  .vc-tag.v-purple { background: rgba(168, 85, 247, 0.16); color: #d8b4fe; border-color: rgba(168, 85, 247, 0.35); }
  .vc-tag.v-amber { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border-color: rgba(245, 158, 11, 0.35); }

  /* PERSONA BOX */
  .persona-card {
    background: linear-gradient(145deg, rgba(14, 23, 44, 0.92), rgba(23, 18, 46, 0.82));
    border: 1px solid rgba(168, 85, 247, 0.32);
    border-radius: 13px; padding: 12px; margin-bottom: 14px;
  }
  .persona-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    cursor: pointer;
  }
  .persona-title { font-size: 12.5px; font-weight: 800; color: #e9d5ff; display: flex; align-items: center; gap: 7px; }
  .persona-body { margin-top: 10px; }
  .persona-banner {
    background: rgba(168, 85, 247, 0.1); border: 1px solid rgba(168, 85, 247, 0.28);
    border-radius: 10px; padding: 8px 11px; margin-bottom: 12px;
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
    font-size: 11.5px; color: #ddd6fe;
  }

  /* SHORTS PACK CARDS */
  .shorts-card {
    background: rgba(7, 13, 27, 0.92);
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 13px; padding: 13px; margin-top: 12px;
  }
  .hook-callout {
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.14), rgba(244, 63, 94, 0.08));
    border-left: 3px solid var(--amber);
    border-radius: 8px; padding: 9px 11px; margin-bottom: 10px;
    font-size: 13px; color: #fef3c7; line-height: 1.45;
  }
  .tag-wrap { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .hash-chip {
    background: rgba(0, 240, 255, 0.12); border: 1px solid rgba(0, 240, 255, 0.3);
    color: #67e8f9; border-radius: 999px; padding: 3px 9px; font-size: 11.5px; font-weight: 600;
  }
  .seo-tag-chip {
    background: rgba(148, 163, 184, 0.12); border: 1px solid rgba(148, 163, 184, 0.24);
    color: #cbd5e1; border-radius: 7px; padding: 3px 8px; font-size: 11px;
  }

  /* CHAT UI */
  .chat-box {
    background: rgba(5, 10, 22, 0.92); border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 13px; padding: 12px; min-height: 280px; max-height: 440px;
    overflow-y: auto; display: flex; flex-direction: column; gap: 10px; margin-bottom: 10px;
  }
  .chat-msg {
    max-width: 90%; padding: 10px 13px; border-radius: 13px; font-size: 13px; line-height: 1.5;
    white-space: pre-wrap; word-break: break-word;
  }
  .chat-msg.user {
    align-self: flex-end; background: rgba(0, 240, 255, 0.15);
    border: 1px solid rgba(0, 240, 255, 0.35); color: #ecfeff;
  }
  .chat-msg.assistant {
    align-self: flex-start; background: rgba(18, 29, 52, 0.95);
    border: 1px solid rgba(168, 85, 247, 0.32); color: #f1f5f9;
  }
  .chat-meta {
    font-size: 10px; color: var(--muted); margin-bottom: 4px; display: flex; justify-content: space-between; gap: 10px;
  }
  .chat-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .chat-actions .btn-ghost { padding: 4px 8px; font-size: 11px; }

  /* KEY HEALTH GRID */
  .key-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 9px; margin: 10px 0 14px; }
  .key-card {
    background: rgba(7, 13, 27, 0.92); border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 11px; padding: 10px 12px; font-size: 11.5px;
  }
  .key-card.state-ok, .key-card.state-ready { border-color: rgba(16, 185, 129, 0.42); }
  .key-card.state-cooldown { border-color: rgba(245, 158, 11, 0.55); }
  .key-card.state-error { border-color: rgba(244, 63, 94, 0.55); }
  .key-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 5px; }
  .key-head b { color: #f8fafc; font-size: 12px; }
  .k-badge {
    font-size: 9.5px; font-weight: 800; padding: 2px 7px; border-radius: 999px;
    background: rgba(16, 185, 129, 0.16); color: #6ee7b7;
  }
  .k-badge.cooldown { background: rgba(245, 158, 11, 0.2); color: #fcd34d; }
  .k-badge.error { background: rgba(244, 63, 94, 0.2); color: #fda4af; }

  /* HISTORY ITEMS */
  .hist-card {
    background: rgba(8, 15, 30, 0.92); border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px; padding: 12px; margin-bottom: 9px;
  }
  .hist-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; flex-wrap: wrap; }
  .hist-preview {
    font-size: 12px; color: #cbd5e1; margin: 7px 0; line-height: 1.45;
    max-height: 62px; overflow: hidden; white-space: pre-wrap;
  }
  .hist-preview.expanded { max-height: none; }
  .type-badge {
    font-size: 9.5px; font-weight: 800; padding: 2px 7px; border-radius: 999px;
    text-transform: uppercase; letter-spacing: 0.4px;
  }
  .type-shorts_pack { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }
  .type-script { background: rgba(0, 240, 255, 0.15); color: #67e8f9; border: 1px solid rgba(0, 240, 255, 0.32); }
  .type-chat { background: rgba(168, 85, 247, 0.18); color: #d8b4fe; border: 1px solid rgba(168, 85, 247, 0.35); }

  /* RIGHT DAW CONTROLS */
  .knob-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 6px 0 14px; }
  .knob-box {
    display: flex; flex-direction: column; align-items: center; text-align: center;
    background: rgba(7, 13, 26, 0.78); border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 12px; padding: 8px 4px; user-select: none; touch-action: none; cursor: ns-resize;
  }
  .knob-svg { width: 52px; height: 52px; }
  .knob-lbl { font-size: 9.5px; font-weight: 700; color: var(--muted); letter-spacing: 0.4px; margin-top: 2px; }
  .knob-val { font-size: 11px; font-weight: 800; color: var(--cyan); margin-top: 1px; }

  .slider-row { margin-bottom: 11px; }
  .slider-head { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 4px; }
  .slider-head span:first-child { color: var(--muted); font-weight: 700; letter-spacing: 0.4px; }
  .slider-head span:last-child { color: var(--cyan); font-weight: 800; font-family: monospace; }
  input[type=range].cyber-range {
    -webkit-appearance: none; width: 100%; height: 6px; border-radius: 999px;
    background: linear-gradient(90deg, rgba(0,240,255,0.35), rgba(168,85,247,0.45));
    outline: none;
  }
  input[type=range].cyber-range::-webkit-slider-thumb {
    -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%;
    background: #fff; border: 2.5px solid var(--cyan);
    box-shadow: 0 0 10px var(--cyan); cursor: pointer;
  }

  /* TOGGLE SWITCHES */
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 10px; border-radius: 10px; margin-bottom: 7px;
    background: rgba(7, 13, 26, 0.72); border: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 12px; font-weight: 600; color: #cbd5e1;
  }
  .switch { position: relative; display: inline-block; width: 40px; height: 22px; flex-shrink: 0; }
  .switch input { opacity: 0; width: 0; height: 0; }
  .sw-slider {
    position: absolute; cursor: pointer; inset: 0; background: #1e293b;
    border-radius: 999px; transition: 0.2s; border: 1px solid rgba(148,163,184,0.25);
  }
  .sw-slider:before {
    content: ""; position: absolute; height: 16px; width: 16px; left: 2px; bottom: 2px;
    background: #94a3b8; border-radius: 50%; transition: 0.2s;
  }
  .switch input:checked + .sw-slider {
    background: linear-gradient(90deg, var(--cyan), var(--violet)); border-color: var(--cyan);
  }
  .switch input:checked + .sw-slider:before { transform: translateX(18px); background: #fff; }

  /* SPECTRUM CANVAS */
  .spectrum-wrap {
    margin-top: 10px; background: rgba(5, 9, 19, 0.92);
    border: 1px solid rgba(56, 189, 248, 0.18); border-radius: 12px;
    padding: 8px; height: 82px; position: relative;
  }
  #spectrumCanvas { width: 100%; height: 100%; display: block; }

  .upload-zone {
    border: 1.5px dashed rgba(0, 240, 255, 0.35); border-radius: 13px;
    background: rgba(7, 13, 26, 0.75); padding: 14px; text-align: center;
    margin-bottom: 10px;
  }
  .flex-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }

  /* STATUS BANNER */
  .status-box {
    margin-top: 10px; padding: 10px 13px; border-radius: 11px; font-size: 12px;
    background: rgba(8, 16, 32, 0.92); border: 1px solid rgba(56, 189, 248, 0.22);
    color: #cbd5e1; white-space: pre-wrap; line-height: 1.45;
  }
  .status-box.ok { border-color: rgba(16, 185, 129, 0.5); color: #a7f3d0; }
  .status-box.err { border-color: rgba(244, 63, 94, 0.55); color: #fecdd3; }
  .status-box.warn { border-color: rgba(245, 158, 11, 0.55); color: #fde68a; }

  /* BOTTOM FIXED DAW PLAYER BAR */
  .daw-player {
    position: fixed; left: 12px; right: 12px; bottom: 10px; z-index: 60;
    background: rgba(8, 13, 26, 0.95); backdrop-filter: blur(20px);
    border: 1px solid rgba(0, 240, 255, 0.3); border-radius: 16px;
    padding: 10px 16px;
    box-shadow: 0 -10px 45px rgba(0, 0, 0, 0.75), 0 0 28px rgba(0, 240, 255, 0.12);
    max-width: 1696px; margin: 0 auto;
  }
  .player-top {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 6px; font-size: 11.5px; color: var(--muted);
  }
  .player-main {
    display: grid; grid-template-columns: auto minmax(180px, 1fr) 170px auto;
    gap: 14px; align-items: center;
  }
  .transport-btns { display: flex; align-items: center; gap: 6px; }
  .t-btn {
    width: 36px; height: 36px; border-radius: 10px; border: 1px solid rgba(148,163,184,0.22);
    background: rgba(15, 25, 48, 0.9); color: #e2e8f0; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; font-size: 14px;
    transition: 0.15s;
  }
  .t-btn:hover { border-color: var(--cyan); color: var(--cyan); }
  .t-btn.play-main {
    width: 42px; height: 42px; border-radius: 12px; border: none; color: #030a14;
    background: linear-gradient(135deg, var(--cyan), var(--violet));
    font-size: 16px; font-weight: 900; box-shadow: 0 0 18px rgba(0, 240, 255, 0.38);
  }
  .wave-wrap {
    height: 48px; background: rgba(4, 8, 18, 0.95);
    border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 10px;
    overflow: hidden; cursor: pointer; position: relative;
  }
  #waveformCanvas { width: 100%; height: 100%; display: block; }
  .vu-wrap { display: flex; flex-direction: column; gap: 4px; }
  .vu-bar-bg {
    height: 9px; background: #0f172a; border-radius: 4px; overflow: hidden;
    border: 1px solid rgba(148,163,184,0.15);
  }
  .vu-fill {
    height: 100%; width: 4%;
    background: linear-gradient(90deg, #10b981 0%, #22d3ee 55%, #f59e0b 82%, #f43f5e 100%);
    transition: width 0.06s linear;
  }
  .vu-scale { display: flex; justify-content: space-between; font-size: 9.5px; color: var(--dim); font-family: monospace; }
  .dl-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .btn-dl {
    padding: 9px 14px; border-radius: 10px; font-size: 12px; font-weight: 800; cursor: pointer;
    border: none; color: #030a14; background: linear-gradient(90deg, #00f0ff, #38bdf8);
    text-decoration: none; display: inline-flex; align-items: center; gap: 5px;
  }
  .btn-dl.mp3 { background: rgba(168, 85, 247, 0.2); color: #e9d5ff; border: 1px solid rgba(168, 85, 247, 0.5); }
  .btn-dl.disabled { opacity: 0.35; pointer-events: none; }

  .view-pane { display: none; }
  .view-pane.active { display: block; }

  .item-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 10px 12px; border-radius: 11px; margin-bottom: 8px;
    background: rgba(8, 15, 30, 0.9); border: 1px solid rgba(148, 163, 184, 0.16);
  }
  .item-row b { font-size: 13px; color: #f8fafc; }
  .item-row small { display: block; font-size: 11px; color: var(--muted); }

  /* TOAST */
  #toast {
    position: fixed; right: 18px; top: 72px; z-index: 9998;
    background: rgba(12, 24, 46, 0.96); border: 1px solid var(--cyan);
    color: #ecfeff; border-radius: 11px; padding: 9px 14px; font-size: 12.5px; font-weight: 700;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5); display: none;
  }

  @media (max-width: 1160px) {
    .daw-layout { grid-template-columns: 205px minmax(0, 1fr); }
    .right-panel { grid-column: 1 / -1; }
  }
  @media (max-width: 840px) {
    .menu-toggle { display: inline-flex; }
    .daw-layout { grid-template-columns: 1fr; padding: 10px; padding-bottom: 180px; }
    .sidebar {
      display: none; position: fixed; left: 10px; right: 10px; top: 62px; z-index: 80;
      box-shadow: 0 25px 60px rgba(0,0,0,0.85);
    }
    .sidebar.open { display: flex; }
    .player-main { grid-template-columns: 1fr; gap: 8px; }
    .vu-wrap { display: none; }
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>

<div id="toast"></div>

<!-- LOGIN SCREEN -->
<div id="loginOverlay">
  <div class="login-card">
    <div class="login-logo">
      <div class="logo-orb">🎙️</div>
      <div>
        <div class="login-title">AI VOICE STUDIO <span style="color:var(--cyan)">PRO</span></div>
        <div class="login-sub">CYBER DAW v6 • Shorts Pack • Neural 300+ • Gemini</div>
      </div>
    </div>
    <div class="inp-group">
      <label>Username</label>
      <input id="loginUser" class="cyber-input" value="studio_user" autocomplete="username" />
    </div>
    <div class="inp-group">
      <label>Password</label>
      <input id="loginPass" class="cyber-input" type="password" placeholder="STUDIO_PASSWORD डालें..." autocomplete="current-password" />
    </div>
    <button id="loginBtn" class="btn-neon" onclick="doLogin()">🔐 UNLOCK STUDIO DAW</button>
    <div style="font-size:11.5px;color:var(--muted);text-align:center;margin-top:10px;">✅ Login persists on this device across Render sleeps/restarts.</div>
    <div id="loginErr" class="status-box err" style="display:none;margin-top:12px;"></div>
  </div>
</div>

<!-- MAIN APP SHELL -->
<div id="appShell">
  <header class="topbar">
    <div class="brand-wrap">
      <button class="menu-toggle" onclick="toggleSidebar()">☰</button>
      <div class="logo-orb" style="width:34px;height:34px;font-size:17px;border-radius:10px;">🎙️</div>
      <span class="brand-name">AI VOICE STUDIO PRO</span>
      <span class="badge-pro">CYBER DAW v6</span>
    </div>
    <div class="telemetry-strip">
      <span class="pill" id="pillGpu"><span class="dot dot-cyan"></span> Checking env...</span>
      <span class="pill" id="pillApis"><span class="dot dot-cyan"></span> Keys Loading...</span>
      <span class="pill" id="pillSys">CPU --% • RAM --</span>
      <button class="btn-ghost" id="lockBtn" style="display:none;padding:5px 10px;font-size:11px;" onclick="logout()">🔒 Lock</button>
    </div>
  </header>

  <div class="daw-layout">
    <!-- LEFT SIDEBAR -->
    <aside class="sidebar" id="sidebar">
      <div class="nav-list">
        <button class="nav-btn active" data-view="shorts" onclick="switchView('shorts', this)"><span class="nav-ico">🎬</span> Shorts Pack <span class="nav-tag">NEW</span></button>
        <button class="nav-btn" data-view="neural" onclick="switchView('neural', this)"><span class="nav-ico">🌐</span> Neural 300+</button>
        <button class="nav-btn" data-view="gemini" onclick="switchView('gemini', this)"><span class="nav-ico">✨</span> Gemini TTS</button>
        <button class="nav-btn" data-view="script" onclick="switchView('script', this)"><span class="nav-ico">✍️</span> Script &amp; Chat AI</button>
        <button class="nav-btn" data-view="history" onclick="switchView('history', this)"><span class="nav-ico">📚</span> Saved History</button>
        <button class="nav-btn" data-view="xtts" onclick="switchView('xtts', this)"><span class="nav-ico">🧬</span> XTTS (Colab)</button>
        <button class="nav-btn" data-view="library" onclick="switchView('library', this)"><span class="nav-ico">📂</span> Voice Library</button>
        <button class="nav-btn" data-view="settings" onclick="switchView('settings', this)"><span class="nav-ico">⚙️</span> Keys &amp; System</button>
      </div>
      <div class="pipe-card" id="pipeStatus">
        <b>⚡ Pipeline v6-CLOUD</b>
        Checking engine...
      </div>
    </aside>

    <!-- CENTER WORKSPACE -->
    <main class="panel">

      <!-- VIEW 1: ONE-CLICK YOUTUBE SHORTS PACK -->
      <section id="view-shorts" class="view-pane active">
        <div class="panel-head">
          <div class="panel-title">🎬 One-Click YouTube Shorts Pack <span class="badge-pro">45s HINGLISH + SEO</span></div>
          <span class="pill" id="shortsRouterBadge"><span class="dot dot-cyan"></span> Auto Key-Rotation</span>
        </div>

        <div class="persona-banner">
          <span>🎭 <b>Active Persona:</b> <span id="shortsPersonaPreview">Default Viral Hinglish Creator</span></span>
          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="openPersonaEditor()">✏️ Edit Persona</button>
        </div>

        <div class="section-lbl"><span>Niche / Vibe Preset</span></div>
        <div class="chip-row" id="shortsNicheChips">
          <button class="chip active" onclick="pickShortsNiche('Science / Mind-Blowing Facts', this)">🔬 Science/Facts</button>
          <button class="chip" onclick="pickShortsNiche('Tech / AI News & Hacks', this)">🤖 Tech/AI</button>
          <button class="chip" onclick="pickShortsNiche('History / Dark Mystery', this)">🕵️ Mystery</button>
          <button class="chip" onclick="pickShortsNiche('Finance / Money Tips', this)">💰 Finance</button>
          <button class="chip" onclick="pickShortsNiche('Motivation / Real Story', this)">🔥 Motivation</button>
          <button class="chip" onclick="pickShortsNiche('Horror / Unexplained', this)">👻 Suspense</button>
        </div>

        <div class="inp-group">
          <label>Shorts Topic (सिर्फ 1 टॉपिक लिखें — स्क्रिप्ट + हुक + टाइटल + डिस्क्रिप्शन + टैग्स अपने आप तैयार)</label>
          <textarea id="shortsTopic" class="cyber-textarea" style="min-height:76px;" placeholder="जैसे: Why airplanes never fly over Tibet? या Space me cold welding kaise hoti hai?" oninput="saveDrafts()"></textarea>
        </div>

        <div class="grid-3" style="margin-bottom:12px;">
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Language Format</label>
            <select id="shortsLang" class="cyber-select">
              <option value="Hinglish (Natural Devanagari + English tech words, TTS-friendly)">Hinglish (Devanagari — Best for Neural Hi)</option>
              <option value="Hinglish (Roman Hindi + English, crisp YouTube style)">Hinglish (Roman Script)</option>
              <option value="Pure Hindi (Clean Devanagari)">Pure Hindi (Devanagari)</option>
              <option value="English (Punchy Indian-global tone)">English</option>
            </select>
          </div>
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Target Length</label>
            <select id="shortsDuration" class="cyber-select">
              <option value="45" selected>45 sec (~105–125 words)</option>
              <option value="30">30 sec (~70–85 words)</option>
              <option value="60">60 sec (~135–155 words)</option>
            </select>
          </div>
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">AI Provider &amp; Fallback</label>
            <select id="shortsProvider" class="cyber-select" onchange="syncProviderPref(this.value)">
              <option value="auto">Auto (Gemini Keys → OpenRouter)</option>
              <option value="openrouter_first">OpenRouter → Gemini Fallback</option>
              <option value="gemini_only">Gemini Keys Only (Rotate 1→2→3)</option>
              <option value="openrouter_only">OpenRouter Only</option>
            </select>
          </div>
        </div>

        <button id="btnGenShorts" class="btn-neon" onclick="generateShortsPack()">⚡ GENERATE SHORTS PACK (1-CLICK)</button>
        <div id="shortsStatus" class="status-box" style="display:none;"></div>

        <!-- RESULT PACK -->
        <div id="shortsResultCard" style="display:none;">
          <div class="shorts-card">
            <div class="section-lbl" style="margin-top:0;">
              <span>🎙️ Spoken 45s Script (Editable &amp; TTS-Ready)</span>
              <span id="shortsScriptStats" style="color:var(--cyan);font-size:11px;"></span>
            </div>
            <div class="hook-callout" id="shortsHookOut"></div>
            <textarea id="shortsScriptOut" class="cyber-textarea" style="min-height:130px;" oninput="updateShortsStats()"></textarea>
            <div class="flex-row" style="margin-top:10px;">
              <button class="btn-neon" style="width:auto;padding:10px 15px;font-size:12.5px;" onclick="sendShortsTo('neural')">🌐 Send to Neural 300+</button>
              <button class="btn-ghost btn-violet" onclick="sendShortsTo('gemini')">✨ Send to Gemini TTS</button>
              <button class="btn-ghost" onclick="sendShortsTo('xtts')">🧬 Send to XTTS</button>
              <button class="btn-ghost" onclick="copyTextEl('shortsScriptOut','Script copied!')">📋 Copy Script</button>
            </div>
          </div>

          <div class="shorts-card">
            <div class="section-lbl" style="margin-top:0;">
              <span>📌 SEO Title</span>
              <button class="btn-ghost" style="padding:3px 9px;font-size:11px;" onclick="copyTextEl('shortsTitleOut','Title copied!')">📋 Copy</button>
            </div>
            <input id="shortsTitleOut" class="cyber-input" oninput="updateShortsTitleLen()" />
            <div id="shortsTitleLen" style="font-size:11px;color:var(--muted);margin-top:4px;"></div>

            <div class="section-lbl">
              <span>📝 SEO Description</span>
              <button class="btn-ghost" style="padding:3px 9px;font-size:11px;" onclick="copyTextEl('shortsDescOut','Description copied!')">📋 Copy</button>
            </div>
            <textarea id="shortsDescOut" class="cyber-textarea" style="min-height:82px;"></textarea>

            <div class="section-lbl">
              <span>#️⃣ Hashtags</span>
              <button class="btn-ghost" style="padding:3px 9px;font-size:11px;" onclick="copyTextVal(window._shortsHashtagsText || '', 'Hashtags copied!')">📋 Copy Hashtags</button>
            </div>
            <div class="tag-wrap" id="shortsHashtagsWrap"></div>

            <div class="section-lbl">
              <span>🏷️ YouTube Studio Tags (Comma-Separated)</span>
              <button class="btn-ghost" style="padding:3px 9px;font-size:11px;" onclick="copyTextEl('shortsTagsOut','Tags copied!')">📋 Copy Tags</button>
            </div>
            <textarea id="shortsTagsOut" class="cyber-textarea" style="min-height:64px;"></textarea>
            <div class="tag-wrap" id="shortsTagsWrap"></div>

            <div class="flex-row" style="margin-top:12px;">
              <button class="btn-ghost btn-accent" onclick="copyFullShortsPack()">📋 Copy Complete SEO Pack</button>
              <button class="btn-ghost" onclick="switchView('history')">📚 View in Saved History</button>
            </div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: MICROSOFT NEURAL 300+ -->
      <section id="view-neural" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">🌐 Microsoft Neural <span style="color:var(--cyan);font-size:12px;">300+ FREE VOICES</span></div>
          <span class="pill" id="edgeCountPill"><span class="dot dot-cyan"></span> Loading voices...</span>
        </div>

        <div class="section-lbl"><span>Quick Style Presets</span></div>
        <div class="chip-row">
          <button class="chip active" onclick="applyEdgePreset(6,0,this)">🔥 Fact Explainer</button>
          <button class="chip" onclick="applyEdgePreset(14,2,this)">⚡ Fast Shorts</button>
          <button class="chip" onclick="applyEdgePreset(-8,-8,this)">🎬 Suspense Deep</button>
          <button class="chip" onclick="applyEdgePreset(-10,-2,this)">🧘 Calm Story</button>
          <button class="chip" onclick="applyEdgePreset(0,0,this)">🎯 Default Natural</button>
        </div>

        <div class="section-lbl"><span>Popular Hindi &amp; Multilingual Voices (1-Tap Select)</span></div>
        <div class="voice-grid" id="edgeQuickCards"></div>

        <div class="grid-2" style="margin-bottom:10px;">
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Category Filter</label>
            <select id="edgeCat" class="cyber-select" onchange="filterEdgeVoices()">
              <option value="best">Hindi &amp; Multilingual (Best for Hindi/Hinglish)</option>
              <option value="hi">Hindi Only (hi-IN)</option>
              <option value="multi">Multilingual (Hindi Supported)</option>
              <option value="in">All Indian Languages</option>
              <option value="all">All 300+ Global Voices</option>
            </select>
          </div>
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Search Voice</label>
            <input id="edgeSearch" class="cyber-input" placeholder="Madhur, Swara, Andrew, Brian..." oninput="filterEdgeVoices()" />
          </div>
        </div>

        <div style="margin-bottom:12px;">
          <label style="font-size:11px;color:var(--muted);font-weight:700;">Selected Voice (300+ List)</label>
          <select id="edgeVoiceSelect" class="cyber-select" onchange="syncEdgeCardSelection()"></select>
        </div>

        <div class="section-lbl">
          <span>Hindi / Hinglish / English Script (Auto-saved locally)</span>
          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample('edgeScript')">📝 Sample</button>
        </div>
        <textarea id="edgeScript" class="cyber-textarea" placeholder="यहाँ अपनी स्क्रिप्ट लिखें या Shorts Pack से 1-click में भेजें..." oninput="updateStats('edgeScript','edgeStats',10000);saveDrafts()"></textarea>
        <div id="edgeStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>

        <button id="btnGenEdge" class="btn-neon" onclick="generateEdge()">⚡ GENERATE MICROSOFT NEURAL VOICE</button>
        <div id="edgeStatus" class="status-box" style="display:none;"></div>
      </section>

      <!-- VIEW 3: GEMINI STUDIO -->
      <section id="view-gemini" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">✨ Gemini Studio <span style="color:var(--violet);font-size:12px;">30 VOICES • AUTO KEY-SWITCH</span></div>
          <button class="btn-ghost" onclick="probeGeminiKeys()">🧪 Test All Keys</button>
        </div>

        <div class="section-lbl"><span>Emotion / Director Style</span></div>
        <div class="chip-row">
          <button class="chip" onclick="setGemStyle('Confident, crisp, engaging Hindi science and facts explainer narrator', this)">🔥 Fact Explainer</button>
          <button class="chip" onclick="setGemStyle('Deep, mysterious, suspenseful documentary narrator with dramatic pauses', this)">🎬 Suspense</button>
          <button class="chip" onclick="setGemStyle('High-energy, fast-paced, enthusiastic YouTube Shorts narrator', this)">⚡ Energetic</button>
          <button class="chip" onclick="setGemStyle('Warm, calm, soothing Hindi storytelling voice', this)">🧘 Calm Story</button>
        </div>

        <div class="grid-2" style="margin-bottom:10px;">
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Gemini Voice (30 Studio Voices)</label>
            <select id="gemVoice" class="cyber-select"></select>
          </div>
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">Model ID</label>
            <select id="gemModel" class="cyber-select">
              <option value="gemini-2.5-flash-preview-tts">gemini-2.5-flash-preview-tts (Fast)</option>
              <option value="gemini-2.5-pro-preview-tts">gemini-2.5-pro-preview-tts (Pro)</option>
            </select>
          </div>
        </div>

        <div style="margin-bottom:10px;">
          <label style="font-size:11px;color:var(--muted);font-weight:700;">Custom Style / Emotion Prompt (Optional)</label>
          <input id="gemStyle" class="cyber-input" placeholder="e.g. energetic Hindi YouTube narrator with dramatic hook" />
        </div>

        <div class="section-lbl">
          <span>Script (Max 4,000 chars • Auto-saved locally)</span>
          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample('gemScript')">📝 Sample</button>
        </div>
        <textarea id="gemScript" class="cyber-textarea" placeholder="यहाँ अपनी स्क्रिप्ट लिखें या Shorts Pack से 1-click में भेजें..." oninput="updateStats('gemScript','gemStats',4000);saveDrafts()"></textarea>
        <div id="gemStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>

        <button id="btnGenGem" class="btn-neon" onclick="generateGemini()">🎙️ GENERATE GEMINI VOICE (AUTO FAILOVER)</button>
        <div id="gemStatus" class="status-box" style="display:none;"></div>
      </section>

      <!-- VIEW 4: SCRIPT & CHAT AI STUDIO + CUSTOM PERSONA -->
      <section id="view-script" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">✍️ Script &amp; Chat AI Studio</div>
          <div class="seg-tabs">
            <button class="seg-tab active" id="tabBtnScript" onclick="switchScriptSubTab('script')">✍️ Script</button>
            <button class="seg-tab" id="tabBtnChat" onclick="switchScriptSubTab('chat')">💬 AI Chat</button>
          </div>
        </div>

        <!-- CUSTOM SYSTEM PROMPT / PERSONA BOX -->
        <div class="persona-card" id="personaCard">
          <div class="persona-head" onclick="togglePersonaBody()">
            <div class="persona-title">🎭 Custom System Prompt / Persona <span id="personaSavedBadge" class="pill" style="padding:2px 8px;font-size:10px;border-color:rgba(168,85,247,0.4);">Saved Locally</span></div>
            <div class="flex-row" onclick="event.stopPropagation()">
              <label style="font-size:11px;color:#cbd5e1;display:inline-flex;align-items:center;gap:5px;cursor:pointer;">
                <input id="usePersonaToggle" type="checkbox" checked onchange="savePersonaToggle()" /> Active
              </label>
              <button class="btn-ghost" style="padding:3px 8px;font-size:11px;" id="personaToggleBtn" onclick="togglePersonaBody()">▼ Edit</button>
            </div>
          </div>
          <div class="persona-body" id="personaBody" style="display:none;">
            <div class="chip-row" id="personaPresetChips" style="margin-bottom:8px;"></div>
            <textarea id="personaText" class="cyber-textarea" style="min-height:86px;font-size:12.5px;" placeholder="AI को कैसा व्यवहार / टोन / भाषा रखनी चाहिए, यहाँ लिखें..."></textarea>
            <div class="flex-row" style="margin-top:8px;">
              <button class="btn-ghost btn-accent" onclick="savePersona()">💾 Save Persona</button>
              <button class="btn-ghost" onclick="resetPersonaDefault()">↺ Reset Default</button>
              <span style="font-size:11px;color:var(--muted);">Applies to Script Studio, AI Chat &amp; Shorts Pack (stored in browser localStorage).</span>
            </div>
          </div>
        </div>

        <!-- SHARED PROVIDER CONTROLS -->
        <div class="grid-2" style="margin-bottom:10px;">
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">AI Provider &amp; Auto-Fallback</label>
            <select id="aiProviderMode" class="cyber-select" onchange="syncProviderPref(this.value)">
              <option value="auto">Auto (Gemini Keys → OpenRouter)</option>
              <option value="openrouter_first">OpenRouter → Gemini Fallback</option>
              <option value="gemini_only">Gemini Keys Only (1→2→3)</option>
              <option value="openrouter_only">OpenRouter Only</option>
            </select>
          </div>
          <div>
            <label style="font-size:11px;color:var(--muted);font-weight:700;">OpenRouter Free Model (for OR / Fallback)</label>
            <select id="orModel" class="cyber-select">
              <option value="openrouter/free">openrouter/free (Auto Best Free)</option>
              <option value="meta-llama/llama-3.3-70b-instruct:free">Llama 3.3 70B (Free)</option>
              <option value="google/gemma-3-27b-it:free">Gemma 3 27B (Free)</option>
              <option value="deepseek/deepseek-chat-v3-0324:free">DeepSeek V3 (Free)</option>
              <option value="qwen/qwen3-32b:free">Qwen3 32B (Free)</option>
            </select>
          </div>
        </div>

        <!-- SUB-PANEL: SCRIPT GENERATOR -->
        <div id="subScriptPane">
          <div class="inp-group">
            <label>Script Style</label>
            <select id="orStyle" class="cyber-select">
              <option>YouTube Shorts Science/Fact (45-60 sec, Fast Hook)</option>
              <option>Suspense / Mystery Story (Dramatic Pauses)</option>
              <option>Fix &amp; Polish My Rough Hindi/Hinglish Script</option>
              <option>Detailed YouTube Explainer (1.5 - 2 min)</option>
            </select>
          </div>
          <div class="inp-group">
            <label>Topic or Rough Script</label>
            <textarea id="orTopic" class="cyber-textarea" style="min-height:90px;" placeholder="जैसे: अंतरिक्ष में कोल्ड वेल्डिंग कैसे होती है? 45 सेकंड की धमाकेदार Hinglish स्क्रिप्ट लिखो" oninput="saveDrafts()"></textarea>
          </div>
          <button id="btnGenScript" class="btn-neon" onclick="generateScript()">✨ GENERATE VIRAL VOICEOVER SCRIPT</button>
          <div id="orStatus" class="status-box" style="display:none;"></div>
          <div class="section-lbl">
            <span>Generated Voiceover Script (Saved to History)</span>
            <button class="btn-ghost" style="padding:3px 9px;font-size:11px;" onclick="copyTextEl('orOutput','Script copied!')">📋 Copy</button>
          </div>
          <textarea id="orOutput" class="cyber-textarea" placeholder="यहाँ आपकी तैयार स्क्रिप्ट दिखेगी..." oninput="saveDrafts()"></textarea>
          <div class="flex-row" style="margin-top:10px;">
            <button class="btn-ghost btn-accent" onclick="sendScriptTo('neural')">➡️ Neural 300+</button>
            <button class="btn-ghost btn-violet" onclick="sendScriptTo('gemini')">➡️ Gemini TTS</button>
            <button class="btn-ghost" onclick="sendScriptTo('xtts')">➡️ XTTS Clone</button>
          </div>
        </div>

        <!-- SUB-PANEL: PERSISTENT AI CHAT -->
        <div id="subChatPane" style="display:none;">
          <div class="section-lbl" style="margin-top:4px;">
            <span>💬 Persistent AI Chat (Stored in Browser localStorage)</span>
            <button class="btn-ghost btn-danger" style="padding:3px 9px;font-size:11px;" onclick="clearChatHistory()">🗑️ Clear Chat</button>
          </div>
          <div class="chat-box" id="chatMessages"></div>
          <div class="inp-group" style="margin-bottom:8px;">
            <textarea id="chatInput" class="cyber-textarea" style="min-height:66px;" placeholder="हुक brainstorm करें, स्क्रिप्ट रीराइट करवाएं, या कोई सवाल पूछें... (Enter = Send, Shift+Enter = New line)"></textarea>
          </div>
          <div class="flex-row">
            <button id="btnSendChat" class="btn-neon" style="width:auto;padding:10px 20px;" onclick="sendChatMessage()">📨 Send Message</button>
            <span style="font-size:11px;color:var(--muted);">Multi-key auto-rotation + OpenRouter/Gemini fallback active</span>
          </div>
          <div id="chatStatus" class="status-box" style="display:none;"></div>
        </div>
      </section>

      <!-- VIEW 5: SAVED HISTORY (LOCALSTORAGE + SESSION TAKES) -->
      <section id="view-history" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">📚 Saved History &amp; Audio Takes</div>
          <div class="seg-tabs">
            <button class="seg-tab active" id="histTabSaved" onclick="switchHistSubTab('saved')">💾 Scripts &amp; Chat</button>
            <button class="seg-tab" id="histTabAudio" onclick="switchHistSubTab('audio')">🎧 Audio Takes</button>
          </div>
        </div>

        <!-- PERMANENT LOCALSTORAGE HISTORY -->
        <div id="histSavedPane">
          <div class="flex-row" style="justify-content:space-between;margin-bottom:10px;">
            <input id="histSearch" class="cyber-input" style="max-width:290px;padding:7px 11px;font-size:12.5px;" placeholder="Search topic, title, script..." oninput="renderSavedHistory()" />
            <div class="flex-row">
              <button class="btn-ghost" onclick="exportSavedHistory()">⬇ Export JSON</button>
              <button class="btn-ghost btn-danger" onclick="clearSavedHistory()">🗑️ Clear All</button>
            </div>
          </div>
          <div class="chip-row" id="histFilterChips">
            <button class="chip active" onclick="setHistFilter('all', this)">All</button>
            <button class="chip" onclick="setHistFilter('shorts_pack', this)">🎬 Shorts Packs</button>
            <button class="chip" onclick="setHistFilter('script', this)">✍️ Scripts</button>
            <button class="chip" onclick="setHistFilter('chat', this)">💬 Chat Replies</button>
          </div>
          <div id="savedHistoryList"></div>
        </div>

        <!-- SESSION AUDIO TAKES -->
        <div id="histAudioPane" style="display:none;">
          <div class="flex-row" style="justify-content:space-between;margin-bottom:10px;">
            <span style="font-size:12px;color:var(--muted);">Live audio files generated in the current Render session. Use Scripts &amp; Chat for permanent history across restarts.</span>
            <button class="btn-ghost" onclick="refreshHistory()">🔄 Refresh</button>
          </div>
          <div id="historyList"><div style="color:var(--muted);font-size:13px;">No audio generated in this session yet.</div></div>
        </div>
      </section>

      <!-- VIEW 6: XTTS VOICE CLONE PRO (COLAB / LOCAL) -->
      <section id="view-xtts" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">🧬 XTTS Voice Clone <span style="color:var(--amber);font-size:11.5px;font-weight:700;">LOCAL / COLAB GPU</span></div>
          <div class="flex-row">
            <span class="pill" id="xttsBadge"><span class="dot dot-amber"></span> Checking...</span>
            <button class="btn-ghost" id="btnInstallXtts" onclick="installXTTS()">⚙️ 1-Click Install XTTS</button>
          </div>
        </div>
        <div id="xttsCloudNote" class="status-box warn" style="display:none;margin-top:0;margin-bottom:12px;">
          ℹ️ Render Free tier (512MB RAM) does not support heavy local PyTorch/XTTS models. Use <b>🎬 Shorts Pack</b>, <b>🌐 Neural 300+</b>, or <b>✨ Gemini TTS</b> on Render — XTTS stays available when running on Colab/GPU!
        </div>
        <div id="xttsInstallBox" class="status-box warn" style="display:none;margin-top:0;margin-bottom:12px;"></div>

        <div class="section-lbl"><span>Preset Emotion &amp; Style</span><span style="color:var(--cyan);font-size:11px;">1-Tap Sync with DAW Panel →</span></div>
        <div class="chip-row">
          <button class="chip active" onclick="applyXttsPreset('natural', this)">🎯 Natural Clone</button>
          <button class="chip" onclick="applyXttsPreset('explainer', this)">🔥 YouTube Explainer</button>
          <button class="chip" onclick="applyXttsPreset('suspense', this)">🎬 Deep Suspense</button>
          <button class="chip" onclick="applyXttsPreset('stable', this)">🧘 Clear &amp; Stable</button>
          <button class="chip" onclick="applyXttsPreset('shorts', this)">⚡ Fast Shorts</button>
        </div>

        <div class="section-lbl">
          <span>Reference Voice Source (Saved Profile OR Upload / Mic Record)</span>
          <select id="xttsLang" class="cyber-select" style="width:auto;padding:5px 10px;font-size:12px;">
            <option value="hi">🇮🇳 Hindi / Hinglish (hi)</option>
            <option value="en">🇺🇸 English (en)</option>
            <option value="ar">Arabic (ar)</option>
            <option value="es">Spanish (es)</option>
            <option value="fr">French (fr)</option>
            <option value="de">German (de)</option>
          </select>
        </div>

        <div class="voice-grid" id="xttsProfileCards"></div>

        <div class="upload-zone">
          <div class="flex-row" style="justify-content:center;">
            <label class="btn-ghost" style="cursor:pointer;">
              📁 Upload Audio Clip (10–30s)
              <input id="xttsFileInput" type="file" accept="audio/*" style="display:none;" onchange="onRefFilePicked(this)" />
            </label>
            <button class="btn-ghost" id="micRecBtn" onclick="toggleMicRecord()">🎤 Record Mic</button>
            <input id="saveProfileName" class="cyber-input" style="width:170px;padding:8px 10px;font-size:12.5px;" placeholder="Name: Kaushik_Main" />
            <button class="btn-ghost" onclick="saveVoiceProfile()">💾 Save Profile</button>
          </div>
          <div id="refPickedInfo" style="font-size:11.5px;color:var(--muted);margin-top:8px;">
            Select a saved profile above, or upload/record a clean 10–30s voice clip.
          </div>
        </div>

        <div class="section-lbl">
          <span>Script Editor</span>
          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample('xttsScript')">📝 Sample</button>
        </div>
        <textarea id="xttsScript" class="cyber-textarea" placeholder="यहाँ अपनी हिंदी या अंग्रेज़ी स्क्रिप्ट पेस्ट करें..." oninput="updateStats('xttsScript','xttsStats',5000);saveDrafts()"></textarea>
        <div id="xttsStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>

        <button id="btnGenXtts" class="btn-neon" onclick="generateXTTS()">⚡ GENERATE CUSTOM CLONE VOICE (XTTS PRO)</button>
        <div id="xttsStatus" class="status-box" style="display:none;"></div>
      </section>

      <!-- VIEW 7: VOICE LIBRARY -->
      <section id="view-library" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">📂 Voice Library</div>
          <button class="btn-ghost" onclick="refreshProfiles()">🔄 Refresh</button>
        </div>
        <p style="font-size:12.5px;color:var(--muted);margin-top:0;">
          Saved custom voice reference profiles for XTTS Voice Clone.
        </p>
        <div id="libraryList"></div>
      </section>

      <!-- VIEW 8: API KEYS & SYSTEM -->
      <section id="view-settings" class="view-pane">
        <div class="panel-head">
          <div class="panel-title">⚙️ Multi-Key Auto-Rotation Vault &amp; System</div>
          <div class="flex-row">
            <button class="btn-ghost" onclick="resetKeyCooldowns()">🔄 Reset Cooldowns</button>
            <button class="btn-ghost btn-accent" onclick="probeGeminiKeys()">🧪 Test All Gemini Keys</button>
          </div>
        </div>

        <div class="section-lbl" style="margin-top:0;"><span>Live Key Pool Health (Auto-rotates on 429 / Error)</span><span id="keyPoolSummary" style="color:var(--cyan);font-size:11px;"></span></div>
        <div class="key-grid" id="keyHealthGrid"></div>

        <div class="status-box" style="margin-top:4px;margin-bottom:14px;font-size:11.5px;">
          💡 <b>Render Environment Variables:</b> Set <code>GEMINI_API_KEY</code>, <code>GEMINI_API_KEY_2</code>, <code>GEMINI_API_KEY_3</code>, <code>OPENROUTER_API_KEY</code>, and <code>STUDIO_PASSWORD</code> in Render → Environment. On any 429/quota or error, the app cools down the failed key and automatically rotates to the next key/provider.
        </div>

        <div class="inp-group">
          <label>Default AI Routing Order (Saved in Browser)</label>
          <select id="defaultProviderSelect" class="cyber-select" onchange="syncProviderPref(this.value)">
            <option value="auto">Auto: Rotate Gemini Keys (1→2→3) → OpenRouter Fallback</option>
            <option value="openrouter_first">OpenRouter First → Gemini Keys Fallback</option>
            <option value="gemini_only">Gemini Keys Only</option>
            <option value="openrouter_only">OpenRouter Only</option>
          </select>
        </div>

        <div class="section-lbl"><span>Add Extra / Override Keys for Current Session</span></div>
        <div class="grid-2">
          <div class="inp-group"><label>Gemini API Key 1 (Extra)</label><input id="setGem1" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>
          <div class="inp-group"><label>Gemini API Key 2 (Backup)</label><input id="setGem2" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>
          <div class="inp-group"><label>Gemini API Key 3 (Backup)</label><input id="setGem3" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>
          <div class="inp-group"><label>OpenRouter API Key (Extra)</label><input id="setOrKey" class="cyber-input" type="password" placeholder="sk-or-v1-..." /></div>
        </div>
        <div class="flex-row">
          <button class="btn-neon" style="width:auto;" onclick="saveRuntimeKeys()">💾 Save Runtime Keys</button>
          <button class="btn-ghost" onclick="probeGeminiKeys()">🧪 Probe Gemini Keys</button>
        </div>
        <div id="settingsStatus" class="status-box" style="display:none;"></div>

        <div style="margin-top:18px;padding-top:14px;border-top:1px solid rgba(148,163,184,0.16);">
          <div class="section-lbl" style="margin-top:0;"><span>🔐 Studio Login Password (username: <code>studio_user</code>)</span><span id="pwdSourceBadge" style="color:var(--cyan);font-size:11px;"></span></div>
          <p style="font-size:12px;color:var(--muted);margin-top:0;">
            Best practice on Render: set <code>STUDIO_PASSWORD</code> in Render Environment Variables so it survives every redeploy. You can also update it below for the running session.
          </p>
          <div class="grid-2" style="margin-bottom:10px;">
            <input id="newStudioPass" class="cyber-input" type="password" placeholder="New password (min 4 chars)" />
            <button class="btn-ghost" onclick="changeStudioPassword()">🔑 Update Password</button>
          </div>
          <div id="pwdStatus" class="status-box" style="display:none;"></div>
        </div>
      </section>
    </main>

    <!-- RIGHT STUDIO DAW CONTROLS PANEL -->
    <aside class="panel right-panel">
      <div class="panel-head" style="margin-bottom:10px;padding-bottom:8px;">
        <div class="panel-title" style="font-size:13.5px;letter-spacing:0.6px;">🎚️ STUDIO DAW CONTROLS</div>
        <span class="pill" style="padding:3px 8px;font-size:10px;"><span class="dot dot-cyan"></span> MASTERING</span>
      </div>

      <div class="knob-grid">
        <div class="knob-box" data-knob="gain" data-min="-6" data-max="6" data-step="0.5" data-val="0.5" data-unit="dB">
          <svg class="knob-svg" viewBox="0 0 60 60"></svg>
          <div class="knob-lbl">GAIN</div>
          <div class="knob-val" id="kv-gain">+0.5 dB</div>
        </div>
        <div class="knob-box" data-knob="warmth" data-min="0" data-max="100" data-step="5" data-val="25" data-unit="%">
          <svg class="knob-svg" viewBox="0 0 60 60"></svg>
          <div class="knob-lbl">WARMTH</div>
          <div class="knob-val" id="kv-warmth">25%</div>
        </div>
        <div class="knob-box" data-knob="clarity" data-min="0" data-max="100" data-step="5" data-val="30" data-unit="%">
          <svg class="knob-svg" viewBox="0 0 60 60"></svg>
          <div class="knob-lbl">CLARITY</div>
          <div class="knob-val" id="kv-clarity">30%</div>
        </div>
        <div class="knob-box" data-knob="rep" data-min="2" data-max="10" data-step="0.5" data-val="5.5" data-unit="">
          <svg class="knob-svg" viewBox="0 0 60 60"></svg>
          <div class="knob-lbl">STUTTER</div>
          <div class="knob-val" id="kv-rep">5.5</div>
        </div>
      </div>

      <div class="slider-row">
        <div class="slider-head"><span>SPEED</span><span id="sv-speed">1.00x</span></div>
        <input id="sl-speed" class="cyber-range" type="range" min="0.75" max="1.35" step="0.01" value="1.00" oninput="syncSliders()" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>PITCH (Neural)</span><span id="sv-pitch">0 Hz</span></div>
        <input id="sl-pitch" class="cyber-range" type="range" min="-24" max="24" step="1" value="0" oninput="syncSliders()" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>EMOTION / TEMP</span><span id="sv-temp">0.65</span></div>
        <input id="sl-temp" class="cyber-range" type="range" min="0.25" max="0.95" step="0.05" value="0.65" oninput="syncSliders()" />
      </div>
      <div class="slider-row">
        <div class="slider-head"><span>PAUSE DURATION</span><span id="sv-pause">0.25s</span></div>
        <input id="sl-pause" class="cyber-range" type="range" min="0.10" max="0.80" step="0.05" value="0.25" oninput="syncSliders()" />
      </div>

      <div class="toggle-row">
        <span>🎙️ Studio Broadcast Polish (EQ)</span>
        <label class="switch"><input id="tg-polish" type="checkbox" checked /><span class="sw-slider"></span></label>
      </div>
      <div class="toggle-row">
        <span>🧹 Auto-Noise Reduction (Ref)</span>
        <label class="switch"><input id="tg-clean" type="checkbox" checked /><span class="sw-slider"></span></label>
      </div>
      <div class="toggle-row">
        <span>⚡ YouTube -15 LUFS Loudness</span>
        <label class="switch"><input id="tg-loud" type="checkbox" checked /><span class="sw-slider"></span></label>
      </div>

      <div id="ffmpegStatusNote" style="font-size:10.5px;color:var(--muted);margin:6px 0;"></div>

      <div class="section-lbl" style="margin-top:8px;"><span>Live Spectrum Analyzer</span><span id="specMode" style="color:var(--cyan);font-size:10px;">IDLE</span></div>
      <div class="spectrum-wrap">
        <canvas id="spectrumCanvas"></canvas>
      </div>
    </aside>
  </div>

  <!-- BOTTOM FIXED DAW AUDIO PLAYER -->
  <footer class="daw-player">
    <div class="player-top">
      <div><b style="color:#f8fafc;letter-spacing:0.5px;">DAW AUDIO PLAYER</b> &nbsp;•&nbsp; <span id="nowPlayingTitle" style="color:var(--cyan);">No audio loaded</span></div>
      <div style="font-family:monospace;color:#cbd5e1;" id="timeDisplay">00:00 / 00:00</div>
    </div>
    <div class="player-main">
      <div class="transport-btns">
        <button class="t-btn" title="Restart" onclick="seekZero()">⏮</button>
        <button class="t-btn play-main" id="btnPlayPause" onclick="togglePlay()">▶</button>
        <button class="t-btn" title="Loop" id="btnLoop" onclick="toggleLoop()">🔁</button>
        <button class="t-btn" title="Playback Speed" id="btnRate" onclick="cyclePlaybackRate()" style="font-size:11px;font-weight:800;">1x</button>
      </div>
      <div class="wave-wrap" id="waveWrap" onclick="seekWaveform(event)">
        <canvas id="waveformCanvas"></canvas>
      </div>
      <div class="vu-wrap">
        <div class="vu-bar-bg"><div class="vu-fill" id="vuL"></div></div>
        <div class="vu-bar-bg"><div class="vu-fill" id="vuR"></div></div>
        <div class="vu-scale"><span>-48dB</span><span>-24dB</span><span>-6dB</span><span>0dB</span></div>
      </div>
      <div class="dl-group">
        <select id="exportFmt" class="cyber-select" style="width:auto;padding:8px 10px;font-size:12px;">
          <option value="MP3">MP3 192kbps</option>
          <option value="WAV">WAV 24kHz</option>
        </select>
        <a id="dlWavBtn" class="btn-dl disabled" href="#" download>⬇ WAV</a>
        <a id="dlMp3Btn" class="btn-dl mp3 disabled" href="#" download>⬇ MP3</a>
      </div>
    </div>
    <audio id="mainAudio" crossorigin="anonymous" style="display:none;"></audio>
  </footer>
</div>

<script>
const LS_KEYS = {
  token: 'studio_daw_token',
  history: 'avs_script_history_v1',
  chat: 'avs_chat_messages_v1',
  persona: 'avs_custom_persona_v1',
  usePersona: 'avs_use_persona_v1',
  drafts: 'avs_drafts_v1',
  provider: 'avs_provider_pref_v1',
  audioMeta: 'avs_audio_meta_v1',
};

const STATE = {
  token: localStorage.getItem(LS_KEYS.token) || '',
  authRequired: true,
  isCloud: true,
  hasFfmpeg: true,
  allEdgeVoices: [],
  geminiVoices: [],
  profiles: [],
  selectedProfile: '',
  pickedFile: null,
  recordedBlob: null,
  mediaRec: null,
  recChunks: [],
  knobs: { gain: 0.5, warmth: 25, clarity: 30, rep: 5.5 },
  currentTake: null,
  wavePeaks: [],
  audioCtx: null,
  analyser: null,
  sourceNode: null,
  rates: [1, 1.25, 1.5, 0.85],
  rateIdx: 0,
  defaultPersona: '',
  personaPresets: [],
  shortsNiche: 'Science / Mind-Blowing Facts',
  histFilter: 'all',
  savedHistory: [],
  chatMessages: [],
  serverTakes: [],
};

function esc(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function lsGetJSON(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (e) {
    return fallback;
  }
}

function lsSetJSON(key, val) {
  try {
    localStorage.setItem(key, JSON.stringify(val));
    return true;
  } catch (e) {
    showToast('⚠️ Browser storage full — clear old history');
    return false;
  }
}

let _toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  if (_toastTimer) clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => { el.style.display = 'none'; }, 2400);
}

function copyTextVal(txt, okMsg = 'Copied!') {
  if (!txt) return showToast('Nothing to copy');
  navigator.clipboard.writeText(txt).then(() => showToast('✅ ' + okMsg)).catch(() => {
    const ta = document.createElement('textarea');
    ta.value = txt; document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); showToast('✅ ' + okMsg); } catch (e) {}
    document.body.removeChild(ta);
  });
}

function copyTextEl(id, okMsg = 'Copied!') {
  const el = document.getElementById(id);
  copyTextVal(el ? (el.value || el.textContent || '').trim() : '', okMsg);
}

function authHeaders(extra = {}) {
  return Object.assign({
    'X-Studio-Token': STATE.token,
    'ngrok-skip-browser-warning': 'true'
  }, extra);
}

async function apiFetch(url, opts = {}) {
  opts.headers = authHeaders(opts.headers || {});
  const r = await fetch(url, opts);
  if (r.status === 401 && STATE.authRequired) {
    logout();
    throw new Error('Session expired — please login again.');
  }
  return r;
}

async function checkModeAndStart() {
  try {
    const r = await fetch('/api/mode', { headers: { 'ngrok-skip-browser-warning': 'true' } });
    const m = await r.json();
    STATE.authRequired = !!m.auth_required;
    STATE.isCloud = !!m.is_cloud;
    document.getElementById('lockBtn').style.display = STATE.authRequired ? 'inline-flex' : 'none';
    if (!STATE.authRequired || STATE.token) {
      bootApp();
    } else {
      document.getElementById('loginOverlay').style.display = 'flex';
    }
  } catch (e) {
    document.getElementById('loginOverlay').style.display = 'flex';
  }
}

async function doLogin() {
  const u = document.getElementById('loginUser').value.trim();
  const p = document.getElementById('loginPass').value.trim();
  const errBox = document.getElementById('loginErr');
  errBox.style.display = 'none';
  try {
    const r = await fetch('/api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'ngrok-skip-browser-warning': 'true' },
      body: JSON.stringify({ username: u, password: p })
    });
    const d = await r.json();
    if (!r.ok || !d.token) {
      errBox.textContent = d.detail || 'Wrong Username or Password!';
      errBox.style.display = 'block';
      return;
    }
    STATE.token = d.token;
    localStorage.setItem(LS_KEYS.token, d.token);
    bootApp();
  } catch (e) {
    errBox.textContent = 'Connection error: ' + e.message;
    errBox.style.display = 'block';
  }
}

document.getElementById('loginPass').addEventListener('keydown', e => { if (e.key === 'Enter') doLogin(); });

function logout() {
  STATE.token = '';
  localStorage.removeItem(LS_KEYS.token);
  document.getElementById('appShell').style.display = 'none';
  document.getElementById('loginOverlay').style.display = 'flex';
}

async function bootApp() {
  try {
    const r = await apiFetch('/api/bootstrap');
    if (!r.ok) throw new Error('Auth');
    const d = await r.json();
    document.getElementById('loginOverlay').style.display = 'none';
    document.getElementById('appShell').style.display = 'flex';

    STATE.allEdgeVoices = d.edge_voices || [];
    STATE.geminiVoices = d.gemini_voices || [];
    STATE.profiles = d.profiles || [];
    STATE.defaultPersona = d.default_persona || '';
    STATE.personaPresets = d.persona_presets || [];

    const gv = document.getElementById('gemVoice');
    gv.innerHTML = STATE.geminiVoices.map(v => `<option value="${esc(v)}">${esc(v)}</option>`).join('');

    loadPersonaFromStorage();
    loadProviderPref();
    loadDrafts();
    loadSavedHistoryFromStorage();
    loadChatFromStorage();

    renderEdgeQuickCards();
    filterEdgeVoices();
    renderProfiles();
    updateTelemetry(d.status);
    refreshHistory();
    initKnobs();
    syncSliders();
    drawIdleWaveform();
    startSpectrumLoop();
    updateStats('xttsScript', 'xttsStats', 5000);
    updateStats('edgeScript', 'edgeStats', 10000);
    updateStats('gemScript', 'gemStats', 4000);

    // On cloud/Render without XTTS, show Shorts Pack first
    if (d.status && d.status.is_cloud && !d.status.xtts_ready) {
      document.getElementById('xttsCloudNote').style.display = 'block';
    }

    if (!window._telTimer) {
      window._telTimer = setInterval(pollTelemetry, 8000);
    }
  } catch (e) {
    if (STATE.authRequired) logout();
  }
}

async function pollTelemetry() {
  try {
    const r = await apiFetch('/api/status');
    const d = await r.json();
    updateTelemetry(d);
  } catch (e) {}
}

function updateTelemetry(st) {
  if (!st) return;
  STATE.isCloud = !!st.is_cloud;
  STATE.hasFfmpeg = !!st.has_ffmpeg;

  const gpuPill = document.getElementById('pillGpu');
  if (st.gpu_ok) {
    gpuPill.innerHTML = `<span class="dot dot-green"></span> ${esc(st.gpu_name)} • ${esc(st.gpu_vram || 'CUDA')}`;
  } else if (st.is_cloud) {
    gpuPill.innerHTML = `<span class="dot dot-green"></span> Render Cloud Ready`;
  } else {
    gpuPill.innerHTML = `<span class="dot dot-amber"></span> CPU Mode`;
  }

  const gHealthy = st.gemini_healthy != null ? st.gemini_healthy : st.gemini_keys;
  const apisPill = document.getElementById('pillApis');
  apisPill.innerHTML = `<span class="dot ${gHealthy > 0 || st.has_openrouter ? 'dot-cyan' : 'dot-red'}"></span> Gemini: ${gHealthy}/${st.gemini_keys}K • OR: ${st.has_openrouter ? 'OK' : 'Off'} • Neural: ${st.edge_count}`;
  document.getElementById('pillSys').textContent = `CPU ${st.cpu_pct}% • RAM ${Math.round(st.ram_used * 1024)}/${Math.round(st.ram_total * 1024)}MB`;
  document.getElementById('edgeCountPill').innerHTML = `<span class="dot dot-green"></span> ${st.edge_count} Voices Ready`;

  const ffNote = document.getElementById('ffmpegStatusNote');
  if (ffNote) {
    ffNote.innerHTML = st.has_ffmpeg
      ? '✅ ffmpeg active — EQ/Loudness Mastering enabled'
      : 'ℹ️ Direct Audio Mode (ffmpeg not installed — Neural outputs MP3, Gemini outputs WAV)';
  }

  const xb = document.getElementById('xttsBadge');
  if (st.xtts_ready) {
    xb.innerHTML = `<span class="dot dot-green"></span> XTTS v2 Ready`;
    document.getElementById('btnInstallXtts').textContent = '🔄 Repair XTTS';
  } else if (st.is_cloud) {
    xb.innerHTML = `<span class="dot dot-amber"></span> Disabled on Free Tier`;
  } else {
    xb.innerHTML = `<span class="dot dot-red"></span> Not Installed`;
  }

  const psb = document.getElementById('pwdSourceBadge');
  if (psb && st.pwd_source) psb.textContent = st.pwd_source;

  document.getElementById('pipeStatus').innerHTML = `
    <b>⚡ Pipeline v6-CLOUD</b>
    Auth: ${STATE.authRequired ? 'Locked (studio_user)' : 'Open'}<br/>
    Mode: ${st.is_cloud ? 'Cloud / 512MB Safe' : 'Local / Colab'}<br/>
    Gemini Pool: ${gHealthy}/${st.gemini_keys} healthy<br/>
    OpenRouter: ${st.has_openrouter ? st.openrouter_keys + ' key(s) ✅' : 'Not set'}<br/>
    ffmpeg: ${st.has_ffmpeg ? 'Enabled ✅' : 'Passthrough'}
  `;

  if (st.key_status) renderKeyHealth(st.key_status);
}

function renderKeyHealth(ks) {
  const grid = document.getElementById('keyHealthGrid');
  const sum = document.getElementById('keyPoolSummary');
  if (!grid || !ks) return;
  const all = (ks.gemini || []).concat(ks.openrouter || []);
  sum.textContent = `Gemini: ${ks.gemini_healthy}/${ks.gemini_total} ready • OpenRouter: ${ks.openrouter_healthy}/${ks.openrouter_total} ready`;
  if (!all.length) {
    grid.innerHTML = `<div class="status-box warn" style="grid-column:1/-1;margin:0;">⚠️ No API keys detected yet. Add GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3, and OPENROUTER_API_KEY in Render Environment Variables or below.</div>`;
    return;
  }
  grid.innerHTML = all.map(k => {
    const badgeCls = k.state === 'cooldown' ? 'cooldown' : (k.state === 'error' ? 'error' : '');
    const badgeTxt = k.state === 'cooldown' ? `COOLDOWN ${k.cooldown_sec}s` : (k.state === 'error' ? 'ERROR' : (k.last_status === 'ok' ? 'HEALTHY ✓' : 'READY'));
    return `<div class="key-card state-${esc(k.state)}">
      <div class="key-head"><b>${esc(k.label)}</b><span class="k-badge ${badgeCls}">${esc(badgeTxt)}</span></div>
      <div style="font-family:monospace;color:var(--muted);margin-bottom:4px;">${esc(k.masked)} • ${esc(k.source)}</div>
      <div style="color:#cbd5e1;">OK: <b style="color:var(--green)">${k.success_count}</b> • Err: <b style="color:var(--red)">${k.fail_count}</b> • 429: <b style="color:var(--amber)">${k.rate_limit_count}</b></div>
      ${k.last_error ? `<div style="color:#fda4af;font-size:10.5px;margin-top:4px;word-break:break-word;">${esc(k.last_error)}</div>` : ''}
    </div>`;
  }).join('');
}

function switchView(name, btn) {
  document.querySelectorAll('.view-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(el => el.classList.remove('active'));
  const target = document.getElementById('view-' + name);
  if (target) target.classList.add('active');
  if (btn) btn.classList.add('active');
  else {
    const b = document.querySelector(`.nav-btn[data-view="${name}"]`);
    if (b) b.classList.add('active');
  }
  document.getElementById('sidebar').classList.remove('open');
  if (name === 'library') refreshProfiles();
  if (name === 'history') { renderSavedHistory(); refreshHistory(); }
  if (name === 'settings') pollTelemetry();
  if (name === 'shorts') updatePersonaPreview();
}
function toggleSidebar() { document.getElementById('sidebar').classList.toggle('open'); }

function switchScriptSubTab(tab) {
  document.getElementById('tabBtnScript').classList.toggle('active', tab === 'script');
  document.getElementById('tabBtnChat').classList.toggle('active', tab === 'chat');
  document.getElementById('subScriptPane').style.display = tab === 'script' ? 'block' : 'none';
  document.getElementById('subChatPane').style.display = tab === 'chat' ? 'block' : 'none';
  if (tab === 'chat') scrollChatBottom();
}

function switchHistSubTab(tab) {
  document.getElementById('histTabSaved').classList.toggle('active', tab === 'saved');
  document.getElementById('histTabAudio').classList.toggle('active', tab === 'audio');
  document.getElementById('histSavedPane').style.display = tab === 'saved' ? 'block' : 'none';
  document.getElementById('histAudioPane').style.display = tab === 'audio' ? 'block' : 'none';
  if (tab === 'audio') refreshHistory();
  else renderSavedHistory();
}

/* ================= PROVIDER PREFERENCE ================= */
function loadProviderPref() {
  const pref = localStorage.getItem(LS_KEYS.provider) || 'auto';
  ['shortsProvider', 'aiProviderMode', 'defaultProviderSelect'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = pref;
  });
}
function syncProviderPref(val) {
  localStorage.setItem(LS_KEYS.provider, val);
  ['shortsProvider', 'aiProviderMode', 'defaultProviderSelect'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = val;
  });
}

/* ================= CUSTOM PERSONA / SYSTEM PROMPT ================= */
function loadPersonaFromStorage() {
  const saved = localStorage.getItem(LS_KEYS.persona);
  const useP = localStorage.getItem(LS_KEYS.usePersona);
  document.getElementById('personaText').value = saved !== null ? saved : STATE.defaultPersona;
  document.getElementById('usePersonaToggle').checked = useP !== '0';

  const chips = document.getElementById('personaPresetChips');
  if (chips && STATE.personaPresets.length) {
    chips.innerHTML = STATE.personaPresets.map((p, i) =>
      `<button class="chip" onclick="applyPersonaPreset(${i})">${esc(p.label)}</button>`
    ).join('');
  }
  updatePersonaPreview();
}
function applyPersonaPreset(idx) {
  const p = STATE.personaPresets[idx];
  if (!p) return;
  document.getElementById('personaText').value = p.prompt;
  savePersona();
}
function getActivePersona() {
  const use = document.getElementById('usePersonaToggle').checked;
  if (!use) return '';
  return (document.getElementById('personaText').value || '').trim();
}
function savePersona() {
  const txt = document.getElementById('personaText').value.trim();
  localStorage.setItem(LS_KEYS.persona, txt);
  updatePersonaPreview();
  const badge = document.getElementById('personaSavedBadge');
  badge.textContent = 'Saved ✓';
  showToast('✅ Persona saved to browser!');
  setTimeout(() => { badge.textContent = 'Saved Locally'; }, 1800);
}
function savePersonaToggle() {
  localStorage.setItem(LS_KEYS.usePersona, document.getElementById('usePersonaToggle').checked ? '1' : '0');
  updatePersonaPreview();
}
function resetPersonaDefault() {
  document.getElementById('personaText').value = STATE.defaultPersona;
  localStorage.setItem(LS_KEYS.persona, STATE.defaultPersona);
  document.getElementById('usePersonaToggle').checked = true;
  localStorage.setItem(LS_KEYS.usePersona, '1');
  updatePersonaPreview();
  showToast('↺ Default persona restored');
}
function updatePersonaPreview() {
  const prev = document.getElementById('shortsPersonaPreview');
  if (!prev) return;
  const use = document.getElementById('usePersonaToggle').checked;
  const txt = (document.getElementById('personaText').value || '').trim();
  if (!use || !txt) {
    prev.textContent = 'Disabled (Using standard script prompt)';
  } else {
    prev.textContent = txt.length > 72 ? txt.slice(0, 72) + '...' : txt;
  }
}
function togglePersonaBody(forceOpen) {
  const body = document.getElementById('personaBody');
  const btn = document.getElementById('personaToggleBtn');
  const open = forceOpen !== undefined ? forceOpen : (body.style.display === 'none');
  body.style.display = open ? 'block' : 'none';
  btn.textContent = open ? '▲ Hide' : '▼ Edit';
}
function openPersonaEditor() {
  switchView('script');
  togglePersonaBody(true);
  document.getElementById('personaText').focus();
}

/* ================= DRAFTS AUTO-SAVE ================= */
function saveDrafts() {
  const d = {
    shortsTopic: document.getElementById('shortsTopic').value,
    edgeScript: document.getElementById('edgeScript').value,
    gemScript: document.getElementById('gemScript').value,
    xttsScript: document.getElementById('xttsScript').value,
    orTopic: document.getElementById('orTopic').value,
    orOutput: document.getElementById('orOutput').value,
  };
  try { localStorage.setItem(LS_KEYS.drafts, JSON.stringify(d)); } catch (e) {}
}
function loadDrafts() {
  const d = lsGetJSON(LS_KEYS.drafts, {});
  Object.keys(d).forEach(k => {
    const el = document.getElementById(k);
    if (el && typeof d[k] === 'string') el.value = d[k];
  });
}

/* ================= PERSISTENT SCRIPT & CHAT HISTORY ================= */
function loadSavedHistoryFromStorage() {
  STATE.savedHistory = lsGetJSON(LS_KEYS.history, []);
  if (!Array.isArray(STATE.savedHistory)) STATE.savedHistory = [];
}
function pushSavedHistory(entry) {
  const item = Object.assign({
    id: 'h_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
    timestamp: new Date().toLocaleString(),
  }, entry);
  STATE.savedHistory.unshift(item);
  if (STATE.savedHistory.length > 100) STATE.savedHistory = STATE.savedHistory.slice(0, 100);
  lsSetJSON(LS_KEYS.history, STATE.savedHistory);
}
function setHistFilter(f, btn) {
  STATE.histFilter = f;
  btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
  renderSavedHistory();
}
function renderSavedHistory() {
  const el = document.getElementById('savedHistoryList');
  if (!el) return;
  const q = (document.getElementById('histSearch').value || '').trim().toLowerCase();
  const filtered = STATE.savedHistory.filter(it => {
    if (STATE.histFilter !== 'all' && it.type !== STATE.histFilter) return false;
    if (q) {
      const hay = `${it.title || ''} ${it.topic || ''} ${it.script || ''} ${it.response || ''} ${it.provider || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  if (!filtered.length) {
    el.innerHTML = `<div class="status-box" style="margin:0;">No saved items yet. Generate a Shorts Pack, script, or chat reply — everything persists in browser localStorage across refreshes &amp; Render sleeps!</div>`;
    return;
  }
  el.innerHTML = filtered.map(it => {
    const tLabel = it.type === 'shorts_pack' ? 'Shorts Pack' : (it.type === 'chat' ? 'Chat Reply' : 'Script');
    const body = it.script || it.response || '';
    return `<div class="hist-card">
      <div class="hist-top">
        <div>
          <span class="type-badge type-${esc(it.type)}">${esc(tLabel)}</span>
          <b style="margin-left:6px;font-size:13px;color:#f8fafc;">${esc(it.title || it.topic || 'Untitled')}</b>
          <div style="font-size:11px;color:var(--muted);margin-top:3px;">${esc(it.timestamp || '')} • ${esc(it.provider || 'AI')}${it.keyLabel ? ' [' + esc(it.keyLabel) + ']' : ''}</div>
        </div>
        <button class="btn-ghost btn-danger" style="padding:3px 8px;font-size:11px;" onclick="deleteSavedItem('${esc(it.id)}')">✕</button>
      </div>
      <div class="hist-preview" id="hp_${esc(it.id)}">${esc(body)}</div>
      <div class="flex-row">
        <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="toggleHistExpand('${esc(it.id)}')">↕ Expand</button>
        ${it.type === 'shorts_pack' ? `<button class="btn-ghost btn-accent" style="padding:4px 9px;font-size:11px;" onclick="loadShortsFromHistory('${esc(it.id)}')">🎬 Open Pack</button>` : ''}
        <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="sendHistoryTo('${esc(it.id)}','neural')">🌐 Neural</button>
        <button class="btn-ghost btn-violet" style="padding:4px 9px;font-size:11px;" onclick="sendHistoryTo('${esc(it.id)}','gemini')">✨ Gemini</button>
        <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="copySavedItem('${esc(it.id)}')">📋 Copy</button>
      </div>
    </div>`;
  }).join('');
}
function toggleHistExpand(id) {
  const el = document.getElementById('hp_' + id);
  if (el) el.classList.toggle('expanded');
}
function copySavedItem(id) {
  const it = STATE.savedHistory.find(x => x.id === id);
  if (it) copyTextVal(it.script || it.response || '', 'Copied from history!');
}
function sendHistoryTo(id, dest) {
  const it = STATE.savedHistory.find(x => x.id === id);
  if (!it) return;
  routeTextToTTS(it.script || it.response || '', dest);
}
function loadShortsFromHistory(id) {
  const it = STATE.savedHistory.find(x => x.id === id);
  if (!it || !it.pack) return;
  document.getElementById('shortsTopic').value = it.topic || '';
  renderShortsPack(it.pack);
  switchView('shorts');
  showToast('🎬 Loaded Shorts Pack from history');
}
function deleteSavedItem(id) {
  STATE.savedHistory = STATE.savedHistory.filter(x => x.id !== id);
  lsSetJSON(LS_KEYS.history, STATE.savedHistory);
  renderSavedHistory();
}
function clearSavedHistory() {
  if (!confirm('Clear all saved scripts, Shorts packs, and chat replies from browser storage?')) return;
  STATE.savedHistory = [];
  lsSetJSON(LS_KEYS.history, []);
  renderSavedHistory();
}
function exportSavedHistory() {
  const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), items: STATE.savedHistory, chat: STATE.chatMessages }, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = 'ai_voice_studio_history.json'; a.click();
  URL.revokeObjectURL(url);
}

/* ================= ONE-CLICK YOUTUBE SHORTS PACK ================= */
function pickShortsNiche(niche, btn) {
  STATE.shortsNiche = niche;
  btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
}

async function generateShortsPack() {
  const topic = document.getElementById('shortsTopic').value.trim();
  if (!topic) return setStatus('shortsStatus', '⚠️ Please enter a topic first!', 'warn');
  const btn = document.getElementById('btnGenShorts');
  btn.disabled = true;
  btn.textContent = '⏳ GENERATING 45s SCRIPT + SEO PACK...';
  setStatus('shortsStatus', '🎬 Generating punchy Hinglish script, hook, SEO title, description, hashtags & tags...', '');
  try {
    const r = await apiFetch('/api/shorts/pack', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic,
        duration_sec: parseInt(document.getElementById('shortsDuration').value, 10) || 45,
        language: document.getElementById('shortsLang').value,
        niche: STATE.shortsNiche,
        model: document.getElementById('orModel').value,
        provider_mode: document.getElementById('shortsProvider').value,
        system_prompt: getActivePersona(),
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Shorts Pack generation failed');

    renderShortsPack(d.pack);
    const trace = (d.attempts && d.attempts.length > 1) ? '\nFailover trace: ' + d.attempts.join(' → ') : '';
    setStatus('shortsStatus', d.message + trace, 'ok');

    pushSavedHistory({
      type: 'shorts_pack',
      title: d.pack.seo_title || topic,
      topic,
      script: d.pack.script,
      pack: d.pack,
      provider: `${d.provider} (${d.model})`,
      keyLabel: d.key_label,
    });
    pollTelemetry();
  } catch (e) {
    setStatus('shortsStatus', '❌ ' + e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ GENERATE SHORTS PACK (1-CLICK)';
  }
}

function renderShortsPack(pack) {
  if (!pack) return;
  document.getElementById('shortsResultCard').style.display = 'block';
  document.getElementById('shortsHookOut').innerHTML = `<b>🪝 3-Second Hook:</b> ${esc(pack.hook || '')}`;
  document.getElementById('shortsScriptOut').value = pack.script || '';
  document.getElementById('shortsTitleOut').value = pack.seo_title || '';
  document.getElementById('shortsDescOut').value = pack.description || '';
  const tags = Array.isArray(pack.tags) ? pack.tags : [];
  const hashtags = Array.isArray(pack.hashtags) ? pack.hashtags : [];
  document.getElementById('shortsTagsOut').value = tags.join(', ');
  window._shortsHashtagsText = hashtags.join(' ');
  document.getElementById('shortsHashtagsWrap').innerHTML = hashtags.map(h => `<span class="hash-chip">${esc(h)}</span>`).join('');
  document.getElementById('shortsTagsWrap').innerHTML = tags.map(t => `<span class="seo-tag-chip">${esc(t)}</span>`).join('');
  updateShortsStats();
  updateShortsTitleLen();
}

function updateShortsStats() {
  const txt = document.getElementById('shortsScriptOut').value || '';
  const w = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  const sec = Math.round((w / 145) * 60);
  document.getElementById('shortsScriptStats').textContent = `${w} words • ~${sec}s • ${txt.length} chars`;
}
function updateShortsTitleLen() {
  const len = (document.getElementById('shortsTitleOut').value || '').length;
  document.getElementById('shortsTitleLen').innerHTML = `Characters: <b style="color:${len > 70 ? '#f59e0b' : 'var(--cyan)'}">${len} / 100</b> (under 70 ideal for Shorts)`;
}
function sendShortsTo(dest) {
  const s = document.getElementById('shortsScriptOut').value.trim();
  if (!s) return showToast('Generate a script first!');
  routeTextToTTS(s, dest);
}
function copyFullShortsPack() {
  const title = document.getElementById('shortsTitleOut').value.trim();
  const desc = document.getElementById('shortsDescOut').value.trim();
  const script = document.getElementById('shortsScriptOut').value.trim();
  const ht = window._shortsHashtagsText || '';
  const tags = document.getElementById('shortsTagsOut').value.trim();
  const out = `TITLE:\n${title}\n\nDESCRIPTION:\n${desc}\n\nHASHTAGS:\n${ht}\n\nTAGS:\n${tags}\n\nVOICEOVER SCRIPT:\n${script}`;
  copyTextVal(out, 'Complete Shorts Pack copied!');
}

function routeTextToTTS(text, dest) {
  const s = (text || '').trim();
  if (!s) return;
  if (dest === 'neural') {
    document.getElementById('edgeScript').value = s;
    // Auto-select Hindi-compatible voice if Devanagari detected and current voice is English-only
    const hasDeva = /[\u0900-\u097F]/.test(s);
    const curV = (document.getElementById('edgeVoiceSelect').value || '').split('|')[0].trim();
    if (hasDeva && !curV.startsWith('hi-IN') && !curV.includes('Multilingual')) {
      pickQuickEdge('hi-IN-MadhurNeural');
      showToast('🔄 Auto-switched to Madhur (Hindi-compatible)');
    }
    updateStats('edgeScript', 'edgeStats', 10000);
    saveDrafts();
    switchView('neural');
    showToast('🌐 Script loaded in Neural 300+');
  } else if (dest === 'gemini') {
    document.getElementById('gemScript').value = s;
    updateStats('gemScript', 'gemStats', 4000);
    saveDrafts();
    switchView('gemini');
    showToast('✨ Script loaded in Gemini TTS');
  } else if (dest === 'xtts') {
    document.getElementById('xttsScript').value = s;
    updateStats('xttsScript', 'xttsStats', 5000);
    saveDrafts();
    switchView('xtts');
    showToast('🧬 Script loaded in XTTS');
  }
}

/* ================= SCRIPT GENERATOR & PERSISTENT CHAT ================= */
async function generateScript() {
  const topic = document.getElementById('orTopic').value.trim();
  if (!topic) return setStatus('orStatus', '⚠️ Enter a topic or rough script first.', 'warn');
  const btn = document.getElementById('btnGenScript');
  btn.disabled = true;
  btn.textContent = '⏳ WRITING SCRIPT...';
  setStatus('orStatus', '✍️ Generating voiceover script (with multi-key auto-rotation & fallback)...', '');
  try {
    const r = await apiFetch('/api/script/openrouter', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic,
        model: document.getElementById('orModel').value,
        style: document.getElementById('orStyle').value,
        system_prompt: getActivePersona(),
        provider_mode: document.getElementById('aiProviderMode').value,
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Script generation failed');
    document.getElementById('orOutput').value = d.script;
    saveDrafts();
    const trace = (d.attempts && d.attempts.length > 1) ? '\nFailover trace: ' + d.attempts.join(' → ') : '';
    setStatus('orStatus', d.message + trace, 'ok');
    pushSavedHistory({
      type: 'script',
      title: topic.slice(0, 65),
      topic,
      script: d.script,
      provider: `${d.provider} (${d.model})`,
      keyLabel: d.key_label,
    });
    pollTelemetry();
  } catch (e) {
    setStatus('orStatus', '❌ ' + e.message, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = '✨ GENERATE VIRAL VOICEOVER SCRIPT';
  }
}

function sendScriptTo(dest) {
  routeTextToTTS(document.getElementById('orOutput').value, dest);
}

function loadChatFromStorage() {
  STATE.chatMessages = lsGetJSON(LS_KEYS.chat, []);
  if (!Array.isArray(STATE.chatMessages)) STATE.chatMessages = [];
  renderChatMessages();
}
function renderChatMessages() {
  const box = document.getElementById('chatMessages');
  if (!box) return;
  if (!STATE.chatMessages.length) {
    box.innerHTML = `<div style="color:var(--muted);font-size:12.5px;text-align:center;margin:auto;padding:24px;">
      💬 Ask anything — brainstorm viral Shorts hooks, rewrite scripts, tweak tone, or polish Hinglish.<br/>
      <span style="color:var(--cyan);font-size:11.5px;">All messages persist in browser localStorage across Render sleeps!</span>
    </div>`;
    return;
  }
  box.innerHTML = STATE.chatMessages.map((m, idx) => {
    const isUser = m.role === 'user';
    return `<div class="chat-msg ${isUser ? 'user' : 'assistant'}">
      <div class="chat-meta"><span>${isUser ? 'You' : esc(m.meta || 'AI Studio')}</span><span>${esc(m.time || '')}</span></div>
      <div>${esc(m.content)}</div>
      ${!isUser ? `<div class="chat-actions">
        <button class="btn-ghost" onclick="copyChatMsg(${idx})">📋 Copy</button>
        <button class="btn-ghost btn-accent" onclick="sendChatToTTS(${idx},'neural')">🌐 Neural</button>
        <button class="btn-ghost btn-violet" onclick="sendChatToTTS(${idx},'gemini')">✨ Gemini</button>
      </div>` : ''}
    </div>`;
  }).join('');
  scrollChatBottom();
}
function scrollChatBottom() {
  const box = document.getElementById('chatMessages');
  if (box) box.scrollTop = box.scrollHeight;
}
function copyChatMsg(idx) {
  const m = STATE.chatMessages[idx];
  if (m) copyTextVal(m.content, 'Reply copied!');
}
function sendChatToTTS(idx, dest) {
  const m = STATE.chatMessages[idx];
  if (m) routeTextToTTS(m.content, dest);
}
function clearChatHistory() {
  if (!confirm('Clear current chat thread? (Saved History tab keeps copies unless cleared there too.)')) return;
  STATE.chatMessages = [];
  lsSetJSON(LS_KEYS.chat, []);
  renderChatMessages();
}

async function sendChatMessage() {
  const inp = document.getElementById('chatInput');
  const text = inp.value.trim();
  if (!text) return;
  const btn = document.getElementById('btnSendChat');
  btn.disabled = true;
  document.getElementById('chatStatus').style.display = 'none';

  STATE.chatMessages.push({ role: 'user', content: text, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });
  if (STATE.chatMessages.length > 60) STATE.chatMessages = STATE.chatMessages.slice(-60);
  lsSetJSON(LS_KEYS.chat, STATE.chatMessages);
  inp.value = '';
  renderChatMessages();

  try {
    const historyPayload = STATE.chatMessages.slice(-14).map(m => ({ role: m.role, content: m.content }));
    const r = await apiFetch('/api/ai/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        messages: historyPayload,
        model: document.getElementById('orModel').value,
        system_prompt: getActivePersona(),
        provider_mode: document.getElementById('aiProviderMode').value,
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Chat failed');

    const meta = `${d.provider} • ${d.key_label}`;
    STATE.chatMessages.push({ role: 'assistant', content: d.reply, meta, time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) });
    lsSetJSON(LS_KEYS.chat, STATE.chatMessages);
    renderChatMessages();

    pushSavedHistory({
      type: 'chat',
      title: text.slice(0, 65),
      topic: text,
      response: d.reply,
      script: d.reply,
      provider: `${d.provider} (${d.model})`,
      keyLabel: d.key_label,
    });
    if (d.attempts && d.attempts.length > 1) {
      setStatus('chatStatus', 'Failover used: ' + d.attempts.join(' → '), 'warn');
    }
    pollTelemetry();
  } catch (e) {
    setStatus('chatStatus', '❌ ' + e.message, 'err');
  } finally {
    btn.disabled = false;
  }
}

document.getElementById('chatInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendChatMessage();
  }
});

/* ================= PROFILES & XTTS ================= */
function miniWaveSVG(seed, colorA, colorB) {
  let bars = '';
  for (let i = 0; i < 28; i++) {
    const h = 4 + Math.abs(Math.sin(i * 0.6 + seed) * Math.cos(i * 0.25 + seed * 2)) * 20;
    const y = (26 - h) / 2;
    const x = i * 6.5;
    bars += `<rect x="${x}" y="${y.toFixed(1)}" width="3.5" height="${h.toFixed(1)}" rx="1.7" fill="url(#wg${seed})" />`;
  }
  return `<svg class="mini-wave" viewBox="0 0 182 26" preserveAspectRatio="none">
    <defs><linearGradient id="wg${seed}" x1="0" x2="1" y1="0" y2="0"><stop offset="0%" stop-color="${colorA}"/><stop offset="100%" stop-color="${colorB}"/></linearGradient></defs>
    ${bars}
  </svg>`;
}

function renderProfiles() {
  const grid = document.getElementById('xttsProfileCards');
  const lib = document.getElementById('libraryList');
  if (!STATE.profiles.length) {
    grid.innerHTML = `<div class="voice-card selected" style="grid-column:1/-1;cursor:default;">
      <div class="vc-name">🎤 No saved voice profiles yet</div>
      <div class="vc-meta">Upload or record a clean 10–30s audio clip below to save a profile (for local/Colab XTTS).</div>
    </div>`;
    lib.innerHTML = `<div style="color:var(--muted);font-size:13px;">No saved profiles yet.</div>`;
    return;
  }
  if (!STATE.selectedProfile || !STATE.profiles.find(p => p.name === STATE.selectedProfile)) {
    STATE.selectedProfile = STATE.profiles[0].name;
  }
  grid.innerHTML = STATE.profiles.map((p, idx) => `
    <div class="voice-card ${STATE.selectedProfile === p.name ? 'selected' : ''}" onclick="selectProfile('${esc(p.name)}')">
      ${miniWaveSVG(idx + 1, '#00f0ff', '#a855f7')}
      <div class="vc-name">Custom: ${esc(p.name)}</div>
      <div class="vc-meta"><span>Saved WAV</span><span>${p.size_kb} KB</span></div>
      <span class="vc-tag">User Clone</span>
    </div>
  `).join('');

  lib.innerHTML = STATE.profiles.map(p => `
    <div class="item-row">
      <div><b>🧬 ${esc(p.name)}</b><small>${p.size_kb} KB WAV</small></div>
      <div class="flex-row">
        <button class="btn-ghost" onclick="playProfileSample('${esc(p.name)}')">▶ Play</button>
        <button class="btn-ghost" onclick="useProfileInXtts('${esc(p.name)}')">⚡ Use in XTTS</button>
        <button class="btn-ghost btn-danger" onclick="deleteProfile('${esc(p.name)}')">🗑️</button>
      </div>
    </div>
  `).join('');
}
function selectProfile(name) {
  STATE.selectedProfile = name; STATE.pickedFile = null; STATE.recordedBlob = null;
  document.getElementById('refPickedInfo').innerHTML = `📂 Selected profile: <b style="color:var(--cyan)">${esc(name)}</b>`;
  renderProfiles();
}
function useProfileInXtts(name) { selectProfile(name); switchView('xtts'); }
function playProfileSample(name) {
  const url = `/api/profiles/${encodeURIComponent(name)}/audio?token=${encodeURIComponent(STATE.token)}`;
  loadAudioIntoDAW(url, `Profile Sample: ${name}`, url, null);
}
async function refreshProfiles() {
  const r = await apiFetch('/api/profiles');
  const d = await r.json();
  STATE.profiles = d.profiles || [];
  renderProfiles();
}
function onRefFilePicked(inp) {
  if (inp.files && inp.files[0]) {
    STATE.pickedFile = inp.files[0]; STATE.recordedBlob = null;
    document.getElementById('refPickedInfo').innerHTML = `📎 Picked file: <b style="color:var(--cyan)">${esc(STATE.pickedFile.name)}</b> (${Math.round(STATE.pickedFile.size/1024)} KB)`;
  }
}
async function toggleMicRecord() {
  const btn = document.getElementById('micRecBtn');
  if (STATE.mediaRec && STATE.mediaRec.state === 'recording') {
    STATE.mediaRec.stop(); btn.textContent = '🎤 Record Mic'; return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    STATE.recChunks = [];
    STATE.mediaRec = new MediaRecorder(stream);
    STATE.mediaRec.ondataavailable = e => { if (e.data.size > 0) STATE.recChunks.push(e.data); };
    STATE.mediaRec.onstop = () => {
      stream.getTracks().forEach(t => t.stop());
      STATE.recordedBlob = new Blob(STATE.recChunks, { type: 'audio/webm' });
      STATE.pickedFile = null;
      document.getElementById('refPickedInfo').innerHTML = `🎙️ Recording ready (${Math.round(STATE.recordedBlob.size/1024)} KB)`;
    };
    STATE.mediaRec.start();
    btn.textContent = '⏹ Stop Recording';
  } catch (e) { alert('Mic error: ' + e.message); }
}
async function saveVoiceProfile() {
  const fileOrBlob = STATE.pickedFile || STATE.recordedBlob;
  if (!fileOrBlob) return setStatus('xttsStatus', '⚠️ Upload or record an audio clip first.', 'warn');
  const fd = new FormData();
  fd.append('audio', fileOrBlob, STATE.pickedFile ? STATE.pickedFile.name : 'mic_record.webm');
  fd.append('name', document.getElementById('saveProfileName').value.trim());
  fd.append('clean', document.getElementById('tg-clean').checked ? 'true' : 'false');
  try {
    const r = await apiFetch('/api/profiles/save', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Save failed');
    STATE.profiles = d.profiles; STATE.selectedProfile = d.saved_name;
    STATE.pickedFile = null; STATE.recordedBlob = null;
    document.getElementById('saveProfileName').value = '';
    renderProfiles();
    setStatus('xttsStatus', `✅ Profile "${d.saved_name}" saved! (${d.note})`, 'ok');
  } catch (e) { setStatus('xttsStatus', '❌ ' + e.message, 'err'); }
}
async function deleteProfile(name) {
  if (!confirm(`Delete profile "${name}"?`)) return;
  const r = await apiFetch(`/api/profiles/${encodeURIComponent(name)}`, { method: 'DELETE' });
  const d = await r.json();
  STATE.profiles = d.profiles || [];
  renderProfiles();
}
async function installXTTS() {
  const box = document.getElementById('xttsInstallBox');
  const btn = document.getElementById('btnInstallXtts');
  box.style.display = 'block'; box.className = 'status-box warn';
  box.textContent = '⏳ Starting XTTS installer...';
  btn.disabled = true;
  try {
    const resp = await apiFetch('/api/xtts/install', { method: 'POST' });
    const initD = await resp.json();
    if (!initD.started) {
      box.textContent = initD.message || 'Blocked';
      box.className = 'status-box warn';
      btn.disabled = false;
      return;
    }
    const iv = setInterval(async () => {
      try {
        const r = await apiFetch('/api/xtts/install/status');
        const d = await r.json();
        box.textContent = d.message;
        if (!d.running) {
          clearInterval(iv); btn.disabled = false;
          box.className = d.ok ? 'status-box ok' : 'status-box err';
          pollTelemetry();
        }
      } catch (e) {}
    }, 3000);
  } catch (e) { box.textContent = '❌ ' + e.message; box.className = 'status-box err'; btn.disabled = false; }
}

/* ================= NEURAL 300+ ================= */
const QUICK_EDGE = [
  { sn: 'hi-IN-MadhurNeural', label: 'Madhur Neural', meta: 'hi-IN • Male', tag: 'Popular', cls: 'v-amber' },
  { sn: 'hi-IN-SwaraNeural', label: 'Swara Neural', meta: 'hi-IN • Female', tag: 'Natural', cls: '' },
  { sn: 'en-US-AndrewMultilingualNeural', label: 'Andrew Multi', meta: 'Hindi + EN • Male', tag: 'Multilingual', cls: 'v-purple' },
  { sn: 'en-US-AvaMultilingualNeural', label: 'Ava Multi', meta: 'Hindi + EN • Female', tag: 'Multilingual', cls: 'v-purple' }
];
function renderEdgeQuickCards() {
  const cur = (document.getElementById('edgeVoiceSelect').value || 'hi-IN-MadhurNeural').split('|')[0].trim();
  document.getElementById('edgeQuickCards').innerHTML = QUICK_EDGE.map((v, i) => `
    <div class="voice-card ${cur === v.sn ? 'selected' : ''}" onclick="pickQuickEdge('${v.sn}')">
      ${miniWaveSVG(i + 10, '#38bdf8', '#a855f7')}
      <div class="vc-name">${esc(v.label)}</div>
      <div class="vc-meta"><span>${esc(v.meta)}</span></div>
      <span class="vc-tag ${v.cls}">${esc(v.tag)}</span>
    </div>
  `).join('');
}
function pickQuickEdge(sn) {
  const sel = document.getElementById('edgeVoiceSelect');
  for (let opt of sel.options) {
    if (opt.value.startsWith(sn)) { sel.value = opt.value; renderEdgeQuickCards(); return; }
  }
  document.getElementById('edgeCat').value = 'all';
  document.getElementById('edgeSearch').value = '';
  filterEdgeVoices();
  for (let opt of sel.options) {
    if (opt.value.startsWith(sn)) { sel.value = opt.value; break; }
  }
  renderEdgeQuickCards();
}
function syncEdgeCardSelection() { renderEdgeQuickCards(); }
function filterEdgeVoices() {
  const cat = document.getElementById('edgeCat').value;
  const q = document.getElementById('edgeSearch').value.trim().toLowerCase();
  const list = STATE.allEdgeVoices.filter(item => {
    if (cat === 'best' && !(item.includes('| hi-IN') || item.includes('Multilingual'))) return false;
    if (cat === 'hi' && !item.includes('| hi-IN')) return false;
    if (cat === 'multi' && !item.includes('Multilingual')) return false;
    if (cat === 'in' && !(item.includes('-IN') || item.includes('ur-PK'))) return false;
    if (q && !item.toLowerCase().includes(q)) return false;
    return true;
  });
  const sel = document.getElementById('edgeVoiceSelect');
  sel.innerHTML = (list.length ? list : ['hi-IN-MadhurNeural | hi-IN (Male)']).map(x => `<option value="${esc(x)}">${esc(x)}</option>`).join('');
  renderEdgeQuickCards();
}

/* ================= KNOBS & SLIDERS ================= */
function applyXttsPreset(mode, btn) {
  btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
  const map = {
    natural: { speed: 1.00, temp: 0.65, pause: 0.25, rep: 5.5 },
    explainer: { speed: 1.08, temp: 0.72, pause: 0.18, rep: 5.5 },
    suspense: { speed: 0.90, temp: 0.58, pause: 0.42, rep: 6.5 },
    stable: { speed: 0.98, temp: 0.42, pause: 0.28, rep: 7.5 },
    shorts: { speed: 1.14, temp: 0.75, pause: 0.14, rep: 5.0 }
  };
  const m = map[mode];
  document.getElementById('sl-speed').value = m.speed;
  document.getElementById('sl-temp').value = m.temp;
  document.getElementById('sl-pause').value = m.pause;
  STATE.knobs.rep = m.rep;
  syncSliders(); renderAllKnobs();
}
function applyEdgePreset(ratePct, pitchHz, btn) {
  btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('sl-speed').value = (1 + ratePct / 100).toFixed(2);
  document.getElementById('sl-pitch').value = pitchHz;
  syncSliders();
}
function setGemStyle(st, btn) {
  btn.parentElement.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('gemStyle').value = st;
}
function syncSliders() {
  const sp = parseFloat(document.getElementById('sl-speed').value);
  const pi = parseInt(document.getElementById('sl-pitch').value, 10);
  const tp = parseFloat(document.getElementById('sl-temp').value);
  const pa = parseFloat(document.getElementById('sl-pause').value);
  document.getElementById('sv-speed').textContent = sp.toFixed(2) + 'x';
  document.getElementById('sv-pitch').textContent = (pi >= 0 ? '+' : '') + pi + ' Hz';
  document.getElementById('sv-temp').textContent = tp.toFixed(2);
  document.getElementById('sv-pause').textContent = pa.toFixed(2) + 's';
}
function drawKnobSVG(box) {
  const key = box.dataset.knob;
  const min = parseFloat(box.dataset.min), max = parseFloat(box.dataset.max);
  const val = STATE.knobs[key];
  const pct = Math.max(0, Math.min(1, (val - min) / (max - min)));
  const startA = -225 * Math.PI / 180, endA = 45 * Math.PI / 180;
  const curA = startA + pct * (endA - startA);
  const cx = 30, cy = 30, r = 22;
  function arcPath(a0, a1) {
    const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0);
    const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
    const large = (a1 - a0) > Math.PI ? 1 : 0;
    return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 ${large} 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
  }
  const px = cx + 14 * Math.cos(curA), py = cy + 14 * Math.sin(curA);
  const gid = 'kg_' + key;
  box.querySelector('svg').innerHTML = `
    <defs><linearGradient id="${gid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#00f0ff"/><stop offset="100%" stop-color="#a855f7"/></linearGradient></defs>
    <path d="${arcPath(startA, endA)}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="5" stroke-linecap="round"/>
    ${pct > 0.01 ? `<path d="${arcPath(startA, curA)}" fill="none" stroke="url(#${gid})" stroke-width="5" stroke-linecap="round"/>` : ''}
    <circle cx="${cx}" cy="${cy}" r="15" fill="#0d1629" stroke="rgba(56,189,248,0.35)" stroke-width="1.5"/>
    <line x1="${cx}" y1="${cy}" x2="${px.toFixed(1)}" y2="${py.toFixed(1)}" stroke="#00f0ff" stroke-width="2.5" stroke-linecap="round"/>
  `;
  const unit = box.dataset.unit;
  const disp = key === 'gain' ? ((val >= 0 ? '+' : '') + val.toFixed(1) + ' ' + unit) : (unit ? Math.round(val) + unit : val.toFixed(1));
  document.getElementById('kv-' + key).textContent = disp;
}
function renderAllKnobs() { document.querySelectorAll('.knob-box').forEach(drawKnobSVG); }
function initKnobs() {
  document.querySelectorAll('.knob-box').forEach(box => {
    drawKnobSVG(box);
    let dragging = false, startY = 0, startVal = 0;
    const key = box.dataset.knob;
    const min = parseFloat(box.dataset.min), max = parseFloat(box.dataset.max), step = parseFloat(box.dataset.step);
    const onMove = (clientY) => {
      if (!dragging) return;
      const dy = startY - clientY;
      let nv = startVal + (dy / 110) * (max - min);
      nv = Math.round(nv / step) * step;
      nv = Math.max(min, Math.min(max, nv));
      STATE.knobs[key] = parseFloat(nv.toFixed(2));
      drawKnobSVG(box);
    };
    box.addEventListener('pointerdown', e => { dragging = true; startY = e.clientY; startVal = STATE.knobs[key]; box.setPointerCapture(e.pointerId); });
    box.addEventListener('pointermove', e => onMove(e.clientY));
    box.addEventListener('pointerup', () => { dragging = false; });
    box.addEventListener('dblclick', () => { STATE.knobs[key] = parseFloat(box.dataset.val); drawKnobSVG(box); });
  });
}

function getMasteringPayload() {
  return {
    gain_db: STATE.knobs.gain,
    warmth: STATE.knobs.warmth,
    clarity: STATE.knobs.clarity,
    rep_penalty: STATE.knobs.rep,
    speed: parseFloat(document.getElementById('sl-speed').value),
    pitch_hz: parseInt(document.getElementById('sl-pitch').value, 10),
    temperature: parseFloat(document.getElementById('sl-temp').value),
    pause_sec: parseFloat(document.getElementById('sl-pause').value),
    polish: document.getElementById('tg-polish').checked,
    clean_ref: document.getElementById('tg-clean').checked,
    loudnorm: document.getElementById('tg-loud').checked,
    fmt: document.getElementById('exportFmt').value
  };
}

function updateStats(taId, outId, maxC) {
  const txt = document.getElementById(taId).value || '';
  const c = txt.length;
  const w = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  const sec = Math.round((w / 145) * 60);
  const col = c > maxC ? '#f43f5e' : '#00f0ff';
  document.getElementById(outId).innerHTML = `<span>Words: <b style="color:#f8fafc">${w}</b> • Est. Audio: <b style="color:var(--cyan)">~${sec}s</b></span><span>Chars: <b style="color:${col}">${c} / ${maxC}</b></span>`;
}
function fillSample(taId) {
  document.getElementById(taId).value = 'रुकिए! क्या आप जानते हैं कि अंतरिक्ष में अगर एक ही धातु के दो टुकड़े आपस में छू जाएं, तो वे बिना किसी आग या वेल्डिंग के हमेशा के लिए चिपक जाते हैं? इसे कोल्ड वेल्डिंग कहते हैं!';
  updateStats(taId, taId.replace('Script', 'Stats'), taId === 'gemScript' ? 4000 : 10000);
  saveDrafts();
}
function setStatus(id, msg, cls = '') {
  const el = document.getElementById(id);
  if (!el) return;
  el.style.display = 'block';
  el.className = 'status-box ' + cls;
  el.textContent = msg;
}

/* ================= TTS GENERATORS ================= */
async function generateXTTS() {
  const text = document.getElementById('xttsScript').value.trim();
  if (!text) return setStatus('xttsStatus', '⚠️ Enter a script first.', 'warn');
  const fileOrBlob = STATE.pickedFile || STATE.recordedBlob;
  if (!fileOrBlob && !STATE.selectedProfile) return setStatus('xttsStatus', '⚠️ Select a profile or upload/record audio.', 'warn');
  const btn = document.getElementById('btnGenXtts');
  btn.disabled = true;
  setStatus('xttsStatus', '🧬 Cloning voice with XTTS...', '');
  try {
    const fd = new FormData();
    fd.append('text', text);
    fd.append('lang', document.getElementById('xttsLang').value);
    fd.append('profile_name', fileOrBlob ? '' : STATE.selectedProfile);
    fd.append('mastering', JSON.stringify(getMasteringPayload()));
    if (fileOrBlob) fd.append('audio', fileOrBlob, STATE.pickedFile ? STATE.pickedFile.name : 'mic.webm');
    const r = await apiFetch('/api/generate/xtts', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'XTTS generation failed');
    setStatus('xttsStatus', d.message, 'ok');
    loadTakeIntoDAW(d.take);
    refreshHistory();
  } catch (e) { setStatus('xttsStatus', '❌ ' + e.message, 'err'); }
  finally { btn.disabled = false; btn.textContent = '⚡ GENERATE CUSTOM CLONE VOICE (XTTS PRO)'; }
}

async function generateEdge() {
  const text = document.getElementById('edgeScript').value.trim();
  if (!text) return setStatus('edgeStatus', '⚠️ Enter a script first.', 'warn');
  const btn = document.getElementById('btnGenEdge');
  btn.disabled = true; btn.textContent = '⏳ GENERATING NEURAL AUDIO...';
  setStatus('edgeStatus', '🌐 Generating Microsoft Neural voiceover...', '');
  try {
    const r = await apiFetch('/api/generate/edge', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, voice: document.getElementById('edgeVoiceSelect').value, mastering: getMasteringPayload() })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Edge-TTS failed');
    setStatus('edgeStatus', d.message, 'ok');
    loadTakeIntoDAW(d.take);
    refreshHistory();
  } catch (e) { setStatus('edgeStatus', '❌ ' + e.message, 'err'); }
  finally { btn.disabled = false; btn.textContent = '⚡ GENERATE MICROSOFT NEURAL VOICE'; }
}

async function generateGemini() {
  const text = document.getElementById('gemScript').value.trim();
  if (!text) return setStatus('gemStatus', '⚠️ Enter a script first.', 'warn');
  const btn = document.getElementById('btnGenGem');
  btn.disabled = true; btn.textContent = '⏳ GENERATING GEMINI AUDIO...';
  setStatus('gemStatus', '✨ Generating Gemini TTS (auto-rotating keys on 429/error)...', '');
  try {
    const r = await apiFetch('/api/generate/gemini', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text,
        voice: document.getElementById('gemVoice').value,
        model: document.getElementById('gemModel').value,
        style: document.getElementById('gemStyle').value.trim(),
        mastering: getMasteringPayload()
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Gemini TTS failed');
    const trace = (d.attempts && d.attempts.length > 1) ? '\nRotation trace: ' + d.attempts.join(' → ') : '';
    setStatus('gemStatus', d.message + trace, 'ok');
    loadTakeIntoDAW(d.take);
    refreshHistory();
    pollTelemetry();
  } catch (e) { setStatus('gemStatus', '❌ ' + e.message, 'err'); }
  finally { btn.disabled = false; btn.textContent = '🎙️ GENERATE GEMINI VOICE (AUTO FAILOVER)'; }
}

async function probeGeminiKeys() {
  setStatus('gemStatus', '🧪 Probing all Gemini keys...', '');
  setStatus('settingsStatus', '🧪 Probing all Gemini keys...', '');
  try {
    const r = await apiFetch('/api/gemini/probe', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: document.getElementById('gemModel').value })
    });
    const d = await r.json();
    const cls = d.any_pass ? 'ok' : 'err';
    setStatus('gemStatus', d.report, cls);
    setStatus('settingsStatus', d.report, cls);
    pollTelemetry();
  } catch (e) {
    setStatus('gemStatus', '❌ ' + e.message, 'err');
    setStatus('settingsStatus', '❌ ' + e.message, 'err');
  }
}

async function resetKeyCooldowns() {
  try {
    const r = await apiFetch('/api/keys/reset-cooldowns', { method: 'POST' });
    const d = await r.json();
    showToast('✅ ' + (d.message || 'Cooldowns reset'));
    pollTelemetry();
  } catch (e) { showToast('❌ ' + e.message); }
}

async function saveRuntimeKeys() {
  const payload = {
    gemini_keys: [
      document.getElementById('setGem1').value.trim(),
      document.getElementById('setGem2').value.trim(),
      document.getElementById('setGem3').value.trim()
    ].filter(Boolean),
    openrouter_key: document.getElementById('setOrKey').value.trim()
  };
  try {
    const r = await apiFetch('/api/keys', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Save failed');
    setStatus('settingsStatus', d.message, 'ok');
    ['setGem1', 'setGem2', 'setGem3', 'setOrKey'].forEach(id => { document.getElementById(id).value = ''; });
    pollTelemetry();
  } catch (e) { setStatus('settingsStatus', '❌ ' + e.message, 'err'); }
}

async function changeStudioPassword() {
  const np = document.getElementById('newStudioPass').value.trim();
  if (np.length < 4) return setStatus('pwdStatus', '⚠️ Password must be at least 4 characters.', 'warn');
  try {
    const r = await apiFetch('/api/password', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_password: np })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Update failed');
    if (d.token) {
      STATE.token = d.token;
      localStorage.setItem(LS_KEYS.token, d.token);
    }
    document.getElementById('newStudioPass').value = '';
    setStatus('pwdStatus', d.message, 'ok');
    pollTelemetry();
  } catch (e) { setStatus('pwdStatus', '❌ ' + e.message, 'err'); }
}

/* ================= AUDIO HISTORY & DAW PLAYER ================= */
async function refreshHistory() {
  try {
    const r = await apiFetch('/api/history');
    const d = await r.json();
    STATE.serverTakes = d.takes || [];
    const el = document.getElementById('historyList');
    if (!STATE.serverTakes.length) {
      el.innerHTML = `<div style="color:var(--muted);font-size:13px;">No audio generated in this server session yet.</div>`;
      return;
    }
    el.innerHTML = STATE.serverTakes.map((t, idx) => `
      <div class="item-row">
        <div><b>🎧 ${esc(t.label)}</b><small>${esc(t.time)} • ${esc(t.engine)}</small></div>
        <div class="flex-row">
          <button class="btn-ghost btn-accent" onclick="loadTakeByIndex(${idx})">▶ Play in DAW</button>
          ${t.has_wav !== false ? `<a class="btn-ghost" href="/api/audio/${encodeURIComponent(t.id)}?fmt=wav&token=${encodeURIComponent(STATE.token)}" download>⬇ WAV</a>` : ''}
          ${t.has_mp3 !== false ? `<a class="btn-ghost" href="/api/audio/${encodeURIComponent(t.id)}?fmt=mp3&token=${encodeURIComponent(STATE.token)}" download>⬇ MP3</a>` : ''}
        </div>
      </div>
    `).join('');
  } catch (e) {}
}

function loadTakeByIndex(idx) {
  const t = STATE.serverTakes[idx];
  if (t) loadTakeIntoDAW(t);
}

const mainAudio = document.getElementById('mainAudio');
function loadTakeIntoDAW(take) {
  STATE.currentTake = take;
  const hasWav = take.has_wav !== false;
  const hasMp3 = take.has_mp3 !== false;
  const wavUrl = hasWav ? `/api/audio/${take.id}?fmt=wav&token=${encodeURIComponent(STATE.token)}` : '';
  const mp3Url = hasMp3 ? `/api/audio/${take.id}?fmt=mp3&token=${encodeURIComponent(STATE.token)}` : '';
  const streamUrl = wavUrl || mp3Url || `/api/audio/${take.id}?fmt=mp3&token=${encodeURIComponent(STATE.token)}`;
  loadAudioIntoDAW(streamUrl, take.label, wavUrl, mp3Url);
}
async function loadAudioIntoDAW(streamUrl, title, wavUrl, mp3Url) {
  document.getElementById('nowPlayingTitle').textContent = title;
  const dw = document.getElementById('dlWavBtn');
  const dm = document.getElementById('dlMp3Btn');
  if (wavUrl) { dw.href = wavUrl; dw.classList.remove('disabled'); } else { dw.removeAttribute('href'); dw.classList.add('disabled'); }
  if (mp3Url) { dm.href = mp3Url; dm.classList.remove('disabled'); } else { dm.removeAttribute('href'); dm.classList.add('disabled'); }
  mainAudio.src = streamUrl;
  mainAudio.load();
  initWebAudioNodes();
  try {
    const resp = await fetch(streamUrl);
    const buf = await resp.arrayBuffer();
    const ctx = STATE.audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ctx.decodeAudioData(buf.slice(0));
    const chData = decoded.getChannelData(0);
    const buckets = 140;
    const step = Math.max(1, Math.floor(chData.length / buckets));
    const peaks = [];
    for (let i = 0; i < buckets; i++) {
      let maxV = 0;
      for (let j = 0; j < step; j++) {
        const v = Math.abs(chData[i * step + j] || 0);
        if (v > maxV) maxV = v;
      }
      peaks.push(maxV);
    }
    STATE.wavePeaks = peaks; drawWaveform(0);
  } catch (e) { drawIdleWaveform(); }
  try {
    if (STATE.audioCtx && STATE.audioCtx.state === 'suspended') await STATE.audioCtx.resume();
    await mainAudio.play();
  } catch (e) {}
}
function initWebAudioNodes() {
  if (STATE.audioCtx) return;
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    STATE.audioCtx = new AC();
    STATE.analyser = STATE.audioCtx.createAnalyser();
    STATE.analyser.fftSize = 128;
    STATE.sourceNode = STATE.audioCtx.createMediaElementSource(mainAudio);
    STATE.sourceNode.connect(STATE.analyser);
    STATE.analyser.connect(STATE.audioCtx.destination);
  } catch (e) {}
}
function togglePlay() {
  if (!mainAudio.src) return;
  initWebAudioNodes();
  if (STATE.audioCtx && STATE.audioCtx.state === 'suspended') STATE.audioCtx.resume();
  if (mainAudio.paused) mainAudio.play(); else mainAudio.pause();
}
function seekZero() { if (mainAudio.src) mainAudio.currentTime = 0; }
function toggleLoop() {
  mainAudio.loop = !mainAudio.loop;
  document.getElementById('btnLoop').style.borderColor = mainAudio.loop ? 'var(--cyan)' : '';
  document.getElementById('btnLoop').style.color = mainAudio.loop ? 'var(--cyan)' : '';
}
function cyclePlaybackRate() {
  STATE.rateIdx = (STATE.rateIdx + 1) % STATE.rates.length;
  mainAudio.playbackRate = STATE.rates[STATE.rateIdx];
  document.getElementById('btnRate').textContent = STATE.rates[STATE.rateIdx] + 'x';
}
function seekWaveform(e) {
  if (!mainAudio.duration) return;
  const rect = document.getElementById('waveWrap').getBoundingClientRect();
  const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  mainAudio.currentTime = pct * mainAudio.duration;
}
function fmtSec(s) {
  if (!isFinite(s)) return '00:00';
  const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return String(m).padStart(2, '0') + ':' + String(r).padStart(2, '0');
}
mainAudio.addEventListener('play', () => { document.getElementById('btnPlayPause').textContent = '⏸'; document.getElementById('specMode').textContent = 'LIVE'; });
mainAudio.addEventListener('pause', () => { document.getElementById('btnPlayPause').textContent = '▶'; document.getElementById('specMode').textContent = 'PAUSED'; });
mainAudio.addEventListener('ended', () => { document.getElementById('btnPlayPause').textContent = '▶'; document.getElementById('specMode').textContent = 'DONE'; });
mainAudio.addEventListener('timeupdate', () => {
  const pct = mainAudio.duration ? mainAudio.currentTime / mainAudio.duration : 0;
  document.getElementById('timeDisplay').textContent = `${fmtSec(mainAudio.currentTime)} / ${fmtSec(mainAudio.duration)}`;
  drawWaveform(pct);
});
function drawIdleWaveform() {
  STATE.wavePeaks = Array.from({ length: 140 }, (_, i) => 0.14 + Math.abs(Math.sin(i * 0.22) * Math.cos(i * 0.09)) * 0.45);
  drawWaveform(0);
}
function drawWaveform(progress) {
  const c = document.getElementById('waveformCanvas');
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 400, h = c.clientHeight || 48;
  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  const peaks = STATE.wavePeaks;
  if (!peaks.length) return;
  const barW = w / peaks.length;
  const gradPlayed = ctx.createLinearGradient(0, 0, w, 0);
  gradPlayed.addColorStop(0, '#00f0ff'); gradPlayed.addColorStop(0.55, '#38bdf8'); gradPlayed.addColorStop(1, '#a855f7');
  for (let i = 0; i < peaks.length; i++) {
    const bh = Math.max(3, peaks[i] * (h - 8));
    const x = i * barW, y = (h - bh) / 2;
    ctx.fillStyle = (i / peaks.length) <= progress ? gradPlayed : 'rgba(148, 163, 184, 0.26)';
    ctx.fillRect(x + 0.5, y, Math.max(1.5, barW - 1.5), bh);
  }
  if (progress > 0) {
    const px = progress * w;
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }
}
function startSpectrumLoop() {
  const sc = document.getElementById('spectrumCanvas');
  const vuL = document.getElementById('vuL');
  const vuR = document.getElementById('vuR');
  const data = new Uint8Array(64);
  let tick = 0;
  function frame() {
    requestAnimationFrame(frame);
    tick += 0.04;
    const dpr = window.devicePixelRatio || 1;
    const w = sc.clientWidth || 260, h = sc.clientHeight || 64;
    if (sc.width !== w * dpr || sc.height !== h * dpr) { sc.width = w * dpr; sc.height = h * dpr; }
    const ctx = sc.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const playing = !mainAudio.paused && mainAudio.src;
    if (playing && STATE.analyser) STATE.analyser.getByteFrequencyData(data);
    else for (let i = 0; i < 32; i++) data[i] = Math.round(14 + Math.abs(Math.sin(tick + i * 0.35)) * 22);
    const bars = 28, bw = w / bars;
    const g = ctx.createLinearGradient(0, h, 0, 0);
    g.addColorStop(0, '#0ea5e9'); g.addColorStop(0.55, '#00f0ff'); g.addColorStop(1, '#a855f7');
    let energy = 0;
    for (let i = 0; i < bars; i++) {
      const val = data[i] || 0;
      energy += val;
      const bh = Math.max(3, (val / 255) * (h - 6));
      ctx.fillStyle = g;
      ctx.fillRect(i * bw + 1.5, h - bh, Math.max(2, bw - 3), bh);
    }
    const vuPct = playing ? Math.min(98, Math.max(8, ((energy / bars) / 190) * 100)) : 4;
    vuL.style.width = vuPct.toFixed(0) + '%';
    vuR.style.width = Math.max(4, vuPct - 4 + Math.sin(tick * 3) * 3).toFixed(0) + '%';
  }
  frame();
}

checkModeAndStart();
</script>
</body>
</html>
"""


# ================= FASTAPI APP =================
app = FastAPI(title="AI Voice Studio PRO DAW v6")


def require_auth(x_studio_token: Optional[str] = None, token_q: Optional[str] = None):
    if not AUTH_REQUIRED:
        return
    tok = (x_studio_token or token_q or "").strip()
    if not tok or not hmac.compare_digest(tok, ACTIVE_SESSION_TOKEN):
        raise HTTPException(status_code=401, detail="Unauthorized")


class LoginReq(BaseModel):
    username: str
    password: str


class PasswordReq(BaseModel):
    new_password: str


class EdgeReq(BaseModel):
    text: str
    voice: str
    mastering: dict = {}


class GemReq(BaseModel):
    text: str
    voice: str
    model: str = "gemini-2.5-flash-preview-tts"
    style: str = ""
    mastering: dict = {}


class ProbeReq(BaseModel):
    model: str = "gemini-2.5-flash-preview-tts"


class ScriptReq(BaseModel):
    topic: str
    model: str = "openrouter/free"
    style: str = "YouTube Shorts Science/Fact (45-60 sec, Fast Hook)"
    system_prompt: str = ""
    provider_mode: str = "auto"


class ChatReq(BaseModel):
    message: str
    messages: List[Dict[str, str]] = []
    model: str = "openrouter/free"
    system_prompt: str = ""
    provider_mode: str = "auto"


class ShortsPackReq(BaseModel):
    topic: str
    duration_sec: int = 45
    language: str = "Hinglish (Natural Devanagari + English tech words, TTS-friendly)"
    niche: str = "Science / Mind-Blowing Facts"
    model: str = "openrouter/free"
    provider_mode: str = "auto"
    system_prompt: str = ""


class KeysReq(BaseModel):
    gemini_keys: List[str] = []
    openrouter_key: str = ""
    openrouter_keys: List[str] = []
    replace: bool = False


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(FRONTEND_HTML)


@app.get("/api/health")
def api_health():
    return {"ok": True, "service": "ai-voice-studio", "version": "6.0"}


@app.get("/api/mode")
def api_mode():
    return {"auth_required": AUTH_REQUIRED, "is_cloud": IS_CLOUD}


@app.post("/api/login")
def api_login(req: LoginReq):
    u_ok = hmac.compare_digest(req.username.strip(), STUDIO_USER)
    p_ok = hmac.compare_digest(req.password.strip(), STUDIO_PASS)
    if u_ok and p_ok:
        return {"token": ACTIVE_SESSION_TOKEN}
    raise HTTPException(status_code=401, detail="Username or Password is incorrect!")


@app.post("/api/password")
def api_change_password(req: PasswordReq, x_studio_token: Optional[str] = Header(None)):
    global STUDIO_PASS, PWD_SOURCE, ACTIVE_SESSION_TOKEN
    require_auth(x_studio_token)
    np = req.new_password.strip()
    if len(np) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")
    STUDIO_PASS = np
    ACTIVE_SESSION_TOKEN = compute_session_token(STUDIO_USER, STUDIO_PASS)
    try:
        os.makedirs(os.path.dirname(AUTH_CONFIG_PATH), exist_ok=True)
        with open(AUTH_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"password": np, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except Exception:
        pass
    has_secret = bool(read_secret_one("STUDIO_PASSWORD"))
    PWD_SOURCE = "Updated (Also update STUDIO_PASSWORD env var!)" if has_secret else "Saved File (.studio_auth.json)"
    extra = " (Note: Update STUDIO_PASSWORD in Render Environment so it persists across redeploys.)" if has_secret else ""
    return {"token": ACTIVE_SESSION_TOKEN, "message": "✅ Password updated!" + extra}


@app.get("/api/bootstrap")
def api_bootstrap(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return {
        "edge_voices": EDGE_VOICES_LIST,
        "gemini_voices": GEMINI_VOICES,
        "profiles": list_profiles_meta(),
        "status": get_system_status(),
        "default_persona": DEFAULT_PERSONA,
        "persona_presets": PERSONA_PRESETS,
    }


@app.get("/api/status")
def api_status(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return get_system_status()


@app.get("/api/keys/status")
def api_keys_status(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return KEY_POOL.snapshot()


@app.post("/api/keys/reset-cooldowns")
def api_keys_reset_cooldowns(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    KEY_POOL.reset_cooldowns()
    return {"message": "All key cooldowns cleared.", "key_status": KEY_POOL.snapshot()}


@app.post("/api/keys")
def api_save_keys(req: KeysReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    or_list = list(req.openrouter_keys or [])
    if req.openrouter_key.strip():
        or_list.append(req.openrouter_key.strip())
    added_g, added_o = KEY_POOL.add_or_update(req.gemini_keys, or_list, replace=req.replace)
    ks = KEY_POOL.snapshot()
    return {
        "message": f"✅ Saved! Active Gemini keys: {ks['gemini_total']} (+{added_g} new) • OpenRouter keys: {ks['openrouter_total']} (+{added_o} new)",
        "key_status": ks,
    }


@app.get("/api/history")
def api_history(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return {
        "takes": [
            {
                "id": t["id"],
                "engine": t["engine"],
                "label": t["label"],
                "time": t["time"],
                "has_wav": t.get("has_wav", True),
                "has_mp3": t.get("has_mp3", True),
            }
            for t in TAKES
        ]
    }


@app.get("/api/audio/{take_id}")
def api_audio(take_id: str, fmt: str = Query("wav"), token: Optional[str] = Query(None), x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token, token)
    rec = TAKES_MAP.get(take_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Audio not found (may have cleared on server restart)")
    want_mp3 = fmt.lower() == "mp3"
    wav_p = rec.get("wav") or ""
    mp3_p = rec.get("mp3") or ""
    if want_mp3 and mp3_p and os.path.exists(mp3_p):
        path = mp3_p
    elif (not want_mp3) and wav_p and os.path.exists(wav_p):
        path = wav_p
    elif mp3_p and os.path.exists(mp3_p):
        path = mp3_p
    elif wav_p and os.path.exists(wav_p):
        path = wav_p
    else:
        raise HTTPException(status_code=404, detail="Audio file missing")
    ext = "mp3" if path.endswith(".mp3") else "wav"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", rec["label"])[:32]
    return FileResponse(path, media_type="audio/mpeg" if ext == "mp3" else "audio/wav", filename=f"{safe}.{ext}")


@app.get("/api/profiles")
def api_profiles(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return {"profiles": list_profiles_meta()}


@app.get("/api/profiles/{name}/audio")
def api_profile_audio(name: str, token: Optional[str] = Query(None), x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token, token)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    p = os.path.join(CUSTOM_VOICES_DIR, safe + ".wav")
    if not os.path.exists(p):
        raise HTTPException(status_code=404, detail="Profile not found")
    return FileResponse(p, media_type="audio/wav", filename=f"{safe}.wav")


@app.post("/api/profiles/save")
async def api_profile_save(
    audio: UploadFile = File(...),
    name: str = Form(""),
    clean: str = Form("true"),
    x_studio_token: Optional[str] = Header(None)
):
    require_auth(x_studio_token)
    clean_name = re.sub(r"[^A-Za-z0-9_-]", "_", (name or "").strip()) or f"Voice_{time.strftime('%H%M%S')}"
    tmp_in = os.path.join(OUT_DIR, f"up_{uuid.uuid4().hex[:8]}_{audio.filename or 'ref.wav'}")
    with open(tmp_in, "wb") as f:
        f.write(await audio.read())
    dst = os.path.join(CUSTOM_VOICES_DIR, clean_name + ".wav")
    _, note = clean_ref_audio(tmp_in, dst, do_clean=(clean.lower() == "true"))
    try:
        os.remove(tmp_in)
    except Exception:
        pass
    return {"saved_name": clean_name, "note": note, "profiles": list_profiles_meta()}


@app.delete("/api/profiles/{name}")
def api_profile_delete(name: str, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    p = os.path.join(CUSTOM_VOICES_DIR, safe + ".wav")
    if os.path.exists(p):
        os.remove(p)
    return {"profiles": list_profiles_meta()}


@app.post("/api/xtts/install")
def api_xtts_install(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    total_gb = psutil.virtual_memory().total / (1024 ** 3)
    if IS_CLOUD and os.environ.get("ALLOW_XTTS_INSTALL") != "1" and total_gb < 2.5:
        return {
            "started": False,
            "message": "⚠️ XTTS local install is disabled on low-RAM cloud tiers (<2.5GB RAM / Render Free tier). Use Neural 300+ or Gemini TTS instead."
        }
    if XTTS_INSTALL_STATE["running"]:
        return {"started": False, "message": XTTS_INSTALL_STATE["message"]}

    def _installer():
        XTTS_INSTALL_STATE.update({"running": True, "ok": False, "message": "⏳ Step 1/3: preparing uv..."})
        ensure_xtts_worker()
        if not shutil.which("uv"):
            r1 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], capture_output=True, text=True)
            if r1.returncode != 0:
                XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 1 failed: {r1.stderr[-250:]}"})
                return
        XTTS_INSTALL_STATE["message"] = "⏳ Step 2/3: creating Python 3.11 venv..."
        r2 = subprocess.run(["uv", "venv", "--clear", "--python", "3.11", XTTS_ENV_DIR], capture_output=True, text=True)
        if r2.returncode != 0:
            XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 2 failed: {r2.stderr[-300:]}"})
            return
        gpu_ok, _, _ = get_gpu_info()
        if gpu_ok:
            XTTS_INSTALL_STATE["message"] = "⏳ Step 3/3: installing Coqui XTTS v2 + CUDA PyTorch..."
            r3 = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "coqui-tts", "torch>=2.4,<2.6", "torchaudio>=2.4,<2.6", "transformers>=4.43,<4.47", "soundfile", "numpy<2.0"],
                capture_output=True, text=True
            )
        else:
            XTTS_INSTALL_STATE["message"] = "⏳ Step 3/3: installing CPU PyTorch + Coqui XTTS v2..."
            r3a = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.5.1+cpu", "torchaudio==2.5.1+cpu"],
                capture_output=True, text=True
            )
            if r3a.returncode != 0:
                XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Torch CPU failed: {(r3a.stderr or r3a.stdout)[-350:]}"})
                return
            r3 = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "coqui-tts", "transformers>=4.43,<4.47", "soundfile", "numpy<2.0"],
                capture_output=True, text=True
            )
        if r3.returncode != 0:
            XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 3 failed: {(r3.stderr or r3.stdout)[-400:]}"})
            return
        ensure_xtts_worker()
        XTTS_INSTALL_STATE.update({"running": False, "ok": True, "message": "✅ XTTS v2 PRO ready!"})

    threading.Thread(target=_installer, daemon=True).start()
    return {"started": True}


@app.get("/api/xtts/install/status")
def api_xtts_install_status(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return XTTS_INSTALL_STATE


@app.post("/api/generate/xtts")
async def api_gen_xtts(
    text: str = Form(...),
    lang: str = Form("hi"),
    profile_name: str = Form(""),
    mastering: str = Form("{}"),
    audio: Optional[UploadFile] = File(None),
    x_studio_token: Optional[str] = Header(None)
):
    require_auth(x_studio_token)
    if not xtts_is_ready():
        raise HTTPException(status_code=400, detail="XTTS v2 is not installed (disabled on Render Free tier). Use Neural 300+ or Gemini TTS.")
    ensure_xtts_worker()
    m = json.loads(mastering or "{}")
    uid = uuid.uuid4().hex[:8]
    ref_wav = None
    tag = "Custom"
    tmp_files = []

    if audio is not None:
        tmp_up = os.path.join(OUT_DIR, f"xup_{uid}_{audio.filename or 'ref.wav'}")
        with open(tmp_up, "wb") as f:
            f.write(await audio.read())
        ref_clean = os.path.join(OUT_DIR, f"xref_{uid}.wav")
        ref_wav, _ = clean_ref_audio(tmp_up, ref_clean, do_clean=bool(m.get("clean_ref", True)))
        tmp_files.extend([tmp_up, ref_clean])
        tag = "Upload"
    elif profile_name.strip():
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", profile_name.strip())
        p = os.path.join(CUSTOM_VOICES_DIR, safe + ".wav")
        if os.path.exists(p):
            ref_wav = p
            tag = safe[:16]

    if not ref_wav:
        raise HTTPException(status_code=400, detail="No reference audio or saved profile found.")

    raw_wav = os.path.join(OUT_DIR, f"xraw_{uid}.wav")
    cfg_path = os.path.join(OUT_DIR, f"xcfg_{uid}.json")
    final_wav = os.path.join(OUT_DIR, f"xtts_{uid}.wav")
    final_mp3 = os.path.join(OUT_DIR, f"xtts_{uid}.mp3")
    tmp_files.extend([raw_wav, cfg_path])

    cfg = {
        "ref_wav": ref_wav,
        "lang": lang,
        "out_wav": raw_wav,
        "text": text.strip(),
        "speed": float(m.get("speed", 1.0)),
        "temperature": float(m.get("temperature", 0.65)),
        "repetition_penalty": float(m.get("rep_penalty", 5.5)),
        "pause_sec": float(m.get("pause_sec", 0.25)),
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)

    t0 = time.time()
    proc = await asyncio.to_thread(subprocess.run, [XTTS_PYTHON, XTTS_WORKER_PATH, cfg_path], capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0 or not os.path.exists(raw_wav):
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
        raise HTTPException(status_code=500, detail=f"XTTS error: {err}")

    out_wav, out_mp3, mastered = apply_daw_mastering(raw_wav, final_wav, final_mp3, m)
    for tf in tmp_files:
        if os.path.exists(tf):
            try:
                os.remove(tf)
            except Exception:
                pass

    take = register_take("XTTS Clone PRO", f"XTTS • {tag} ({lang})", out_wav, out_mp3)
    return {"take": take, "message": f"✅ XTTS ready! ({tag}, {elapsed:.1f}s){' • DAW Mastering applied' if mastered else ''}"}


@app.post("/api/generate/edge")
async def api_gen_edge(req: EdgeReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    if not HAS_EDGE:
        raise HTTPException(status_code=500, detail="edge-tts is not installed.")
    script = req.text.strip()
    if not script:
        raise HTTPException(status_code=400, detail="Script cannot be empty.")
    sn = (req.voice or "hi-IN-MadhurNeural").split("|")[0].strip()
    if re.search(r"[\u0900-\u097F]", script) and (not sn.startswith("hi-IN")) and ("Multilingual" not in sn):
        raise HTTPException(status_code=400, detail=f"{sn} cannot read Devanagari Hindi! Choose hi-IN-MadhurNeural, Swara, or a Multilingual voice.")

    m = req.mastering or {}
    speed = float(m.get("speed", 1.0))
    rate_pct = max(-50, min(50, int(round((speed - 1.0) * 100))))
    pitch_hz = 0 if "Multilingual" in sn else max(-24, min(24, int(m.get("pitch_hz", 0))))

    uid = uuid.uuid4().hex[:8]
    raw_mp3 = os.path.join(OUT_DIR, f"eraw_{uid}.mp3")
    final_wav = os.path.join(OUT_DIR, f"edge_{uid}.wav")
    final_mp3 = os.path.join(OUT_DIR, f"edge_{uid}.mp3")

    note = ""
    try:
        comm = edge_tts.Communicate(text=script, voice=sn, rate=f"{rate_pct:+d}%", pitch=f"{pitch_hz:+d}Hz")
        await comm.save(raw_mp3)
    except Exception:
        try:
            comm = edge_tts.Communicate(text=script, voice=sn)
            await comm.save(raw_mp3)
            note = " (Default Prosody Retry)"
        except Exception as e2:
            raise HTTPException(status_code=502, detail=f"Edge-TTS error: {e2}")

    out_wav, out_mp3, mastered = apply_daw_mastering(raw_mp3, final_wav, final_mp3, m)
    try:
        os.remove(raw_mp3)
    except Exception:
        pass
    short = sn.replace("Neural", "")[:22]
    take = register_take("Microsoft Neural", f"Neural • {short}", out_wav, out_mp3)
    suffix = "" if mastered else " • Direct MP3 (no ffmpeg)"
    return {"take": take, "message": f"✅ Microsoft Neural ready: {sn}{note}{suffix}"}


@app.post("/api/gemini/probe")
def api_gemini_probe(req: ProbeReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    candidates = KEY_POOL.get_gemini_candidates()
    if not candidates:
        return {"any_pass": False, "report": "⚠️ No Gemini API keys found. Set GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3 in Render Environment or Settings."}
    lines, any_pass = [], False
    for entry in candidates:
        masked = mask_key(entry.key)
        try:
            b, _ = call_gemini_tts_sync(entry.key, req.model, "Puck", "नमस्ते।")
            entry.mark_success()
            lines.append(f"✅ {entry.label} ({masked}): PASS ({len(b)} bytes)")
            any_pass = True
        except Exception as e:
            sc = getattr(e, "status_code", None)
            ra = getattr(e, "retry_after", 60)
            entry.mark_error(str(e), status_code=sc, cooldown_sec=ra if sc == 429 else 0)
            lines.append(f"❌ {entry.label} ({masked}): {str(e)[:140]}")
    return {"any_pass": any_pass, "report": "\n".join(lines), "key_status": KEY_POOL.snapshot()}


@app.post("/api/generate/gemini")
async def api_gen_gemini(req: GemReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Script cannot be empty.")
    candidates = KEY_POOL.get_gemini_candidates()
    if not candidates:
        raise HTTPException(status_code=400, detail="No Gemini API keys configured! Add GEMINI_API_KEY / _2 / _3 in Environment or Keys & System.")

    vname = (req.voice or "Puck").split("—")[0].strip()
    prompt = f"Speak in this style ({req.style}). Read only:\n\n{req.text.strip()}" if req.style else req.text.strip()

    attempts: List[str] = []
    raw_bytes, mime, used_label = None, None, ""
    for entry in candidates:
        try:
            raw_bytes, mime = await asyncio.to_thread(call_gemini_tts_sync, entry.key, req.model, vname, prompt)
            entry.mark_success()
            KEY_POOL.advance_gemini(entry)
            used_label = entry.label
            attempts.append(f"{entry.label}: OK")
            break
        except Exception as e:
            sc = getattr(e, "status_code", None)
            ra = getattr(e, "retry_after", 60)
            msg = str(e)
            entry.mark_error(msg, status_code=sc, cooldown_sec=ra if sc == 429 else (300 if sc in (401, 403) else 15))
            attempts.append(f"{entry.label}: {msg[:100]}")

    if raw_bytes is None:
        raise HTTPException(status_code=429, detail="All Gemini keys failed:\n" + "\n".join(attempts))

    uid = uuid.uuid4().hex[:8]
    raw_wav = os.path.join(OUT_DIR, f"graw_{uid}.wav")
    final_wav = os.path.join(OUT_DIR, f"gem_{uid}.wav")
    final_mp3 = os.path.join(OUT_DIR, f"gem_{uid}.mp3")
    if "pcm" in (mime or "").lower() or "l16" in (mime or "").lower():
        rm = re.search(r"rate=(\d+)", mime or "")
        with wave.open(raw_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(rm.group(1)) if rm else 24000)
            wf.writeframes(raw_bytes)
    else:
        with open(raw_wav, "wb") as wf_bin:
            wf_bin.write(raw_bytes)

    out_wav, out_mp3, mastered = apply_daw_mastering(raw_wav, final_wav, final_mp3, req.mastering or {})
    try:
        os.remove(raw_wav)
    except Exception:
        pass
    take = register_take("Gemini Studio", f"Gemini • {vname} ({used_label})", out_wav, out_mp3)
    suffix = "" if mastered else " • Direct WAV (no ffmpeg)"
    return {
        "take": take,
        "used_key": used_label,
        "attempts": attempts,
        "message": f"✅ Gemini audio ready: {vname} [{used_label}]{suffix}",
    }


@app.post("/api/script/openrouter")
async def api_script_generate(req: ScriptReq, x_studio_token: Optional[str] = Header(None)):
    """Upgraded script writer with custom persona + Gemini/OpenRouter multi-key auto-rotation & fallback."""
    require_auth(x_studio_token)
    if not req.topic.strip():
        raise HTTPException(status_code=400, detail="Topic cannot be empty.")

    persona = (req.system_prompt or "").strip() or DEFAULT_PERSONA
    sys_p = (
        f"{persona}\n\n"
        "IMPORTANT OUTPUT RULES:\n"
        "- Return ONLY the spoken voiceover script text.\n"
        "- Use natural punctuation (commas, '।', '...', '!').\n"
        "- Do NOT include brackets, emojis, timestamps, titles, or stage directions."
    )
    user_p = f"Style: {req.style}\nTopic / Rough Draft:\n{req.topic.strip()}\n\nWrite a crisp spoken voiceover script:"

    try:
        res = await asyncio.to_thread(
            generate_text_with_fallback,
            [{"role": "user", "content": user_p}],
            sys_p,
            req.model,
            req.provider_mode,
            0.75,
            1800,
            False,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    out = _clean_spoken_script(res["text"])
    return {
        "script": out,
        "provider": res["provider"],
        "model": res["model"],
        "key_label": res["key_label"],
        "attempts": res["attempts"],
        "message": f"✅ Script ready via {res['provider'].title()} ({res['model']}) [{res['key_label']}]",
    }


@app.post("/api/ai/chat")
async def api_ai_chat(req: ChatReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    msg = (req.message or "").strip()
    if not msg and not req.messages:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    msgs = list(req.messages or [])
    if not msgs or msgs[-1].get("content", "").strip() != msg:
        if msg:
            msgs.append({"role": "user", "content": msg})
    msgs = msgs[-16:]

    sys_p = (req.system_prompt or "").strip() or DEFAULT_PERSONA

    try:
        res = await asyncio.to_thread(
            generate_text_with_fallback,
            msgs,
            sys_p,
            req.model,
            req.provider_mode,
            0.75,
            2048,
            False,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    return {
        "reply": res["text"],
        "provider": res["provider"],
        "model": res["model"],
        "key_label": res["key_label"],
        "attempts": res["attempts"],
    }


@app.post("/api/shorts/pack")
async def api_shorts_pack(req: ShortsPackReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please enter a topic for the YouTube Shorts Pack.")

    dur = max(20, min(90, int(req.duration_sec or 45)))
    target_words = max(55, int(round((dur / 60.0) * 148)))
    persona = (req.system_prompt or "").strip() or DEFAULT_PERSONA

    sys_p = (
        f"{persona}\n\n"
        "You are generating a complete viral YouTube Shorts production pack.\n"
        "Return ONLY a valid JSON object (no markdown fences, no commentary) with EXACTLY these keys:\n"
        "{\n"
        '  "hook": "A punchy scroll-stopping 3-second opening line",\n'
        f'  "script": "Complete ~{dur}-second spoken voiceover script ({target_words-15} to {target_words+15} words). Start directly with the hook. Clean TTS-ready spoken text with natural punctuation—NO emojis, NO brackets, NO stage notes, NO timestamps.",\n'
        '  "seo_title": "Catchy curiosity-driven YouTube Shorts title under 70 characters",\n'
        '  "description": "2-3 punchy SEO-optimized lines summarizing the video plus a short subscribe/comment CTA",\n'
        '  "hashtags": ["#Shorts", "#HindiFacts", "...5 to 8 relevant hashtags"],\n'
        '  "tags": ["12 to 18 comma-ready YouTube search tags without #"]\n'
        "}"
    )

    user_p = (
        f"Topic: {topic}\n"
        f"Niche / Vibe: {req.niche}\n"
        f"Language & Script Format: {req.language}\n"
        f"Target Duration: {dur} seconds (~{target_words} spoken words)\n\n"
        "Generate the complete viral YouTube Shorts pack as valid JSON now."
    )

    try:
        res = await asyncio.to_thread(
            generate_text_with_fallback,
            [{"role": "user", "content": user_p}],
            sys_p,
            req.model,
            req.provider_mode,
            0.8,
            2048,
            True,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    pack = _normalize_shorts_pack(res["text"], topic)
    pack["script"] = _clean_spoken_script(pack["script"])
    words = len(pack["script"].split()) if pack["script"] else 0
    est_sec = int(round((words / 145.0) * 60))

    return {
        "pack": pack,
        "word_count": words,
        "est_seconds": est_sec,
        "provider": res["provider"],
        "model": res["model"],
        "key_label": res["key_label"],
        "attempts": res["attempts"],
        "message": f"✅ Shorts Pack ready (~{words} words / ~{est_sec}s) via {res['provider'].title()} ({res['model']}) [{res['key_label']}]",
    }


# ================= LAUNCH (RENDER / CLOUD / LOCAL / COLAB) =================
def find_free_port(start=7865):
    for p in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return 7865


def sanitize_domain(raw_domain: str) -> str:
    d = (raw_domain or "").strip()
    d = re.sub(r"^https?://", "", d, flags=re.IGNORECASE)
    return d.split("/")[0].strip()


def start_ngrok_permanent(port):
    token = read_secret_one("NGROK_AUTHTOKEN")
    domain = sanitize_domain(read_secret_one("NGROK_DOMAIN"))
    if not token:
        return None, None
    try:
        from pyngrok import ngrok, conf
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyngrok"], capture_output=True)
        try:
            from pyngrok import ngrok, conf
        except Exception:
            return None, None
    try:
        conf.get_default().auth_token = token
        ngrok.kill()
        if domain:
            tun = ngrok.connect(addr=port, proto="http", domain=domain)
        else:
            tun = ngrok.connect(addr=port, proto="http")
        return tun.public_url, ngrok
    except Exception as e:
        print(f"⚠️ Ngrok error ({e}) — switching to Cloudflare Tunnel...")
        return None, None


def start_cloudflared_tunnel(port):
    bin_path = "/usr/local/bin/cloudflared"
    if not os.path.exists(bin_path):
        r = subprocess.run(
            ["curl", "-sL", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-o", bin_path],
            capture_output=True
        )
        if r.returncode == 0 and os.path.exists(bin_path):
            os.chmod(bin_path, 0o755)
        else:
            return None, None
    proc = subprocess.Popen(
        [bin_path, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    t0 = time.time()
    while time.time() - t0 < 22:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            time.sleep(0.1)
            continue
        m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            return m.group(1), proc
    return None, proc


def start_gradio_fallback_tunnel(port):
    try:
        from gradio.networking import setup_tunnel
        return setup_tunnel("127.0.0.1", port, secrets.token_urlsafe(12), None, None)
    except Exception:
        return None


def launch_studio():
    use_tunnel = os.environ.get("USE_TUNNEL", "").strip() == "1"
    if IS_CLOUD and not use_tunnel:
        port = int(os.environ.get("PORT", "7860"))
        ks = KEY_POOL.snapshot()
        print("=" * 64, flush=True)
        print("🎙️  AI VOICE STUDIO PRO — CYBER DAW v6 CLOUD EDITION", flush=True)
        print(f"🔐 Username: {STUDIO_USER} | Password Source: {PWD_SOURCE}", flush=True)
        print(f"🌐 Neural: {len(EDGE_VOICES_LIST)} Voices | ffmpeg: {'ON' if HAS_FFMPEG else 'Direct Passthrough'}", flush=True)
        print(f"🔑 Gemini Keys: {ks['gemini_total']} | OpenRouter Keys: {ks['openrouter_total']}", flush=True)
        print(f"🚀 Listening on http://0.0.0.0:{port}", flush=True)
        print("=" * 64, flush=True)
        uvicorn.run(app, host="0.0.0.0", port=port)
        return

    port = find_free_port(7865)
    server_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning"),
        daemon=True
    )
    server_thread.start()
    time.sleep(1.5)

    pub_url, ng_mod, cf_proc = None, None, None
    pub_url, ng_mod = start_ngrok_permanent(port)
    tunnel_type = "Ngrok Permanent Link" if pub_url else "Cloudflare Temporary Link"
    if not pub_url:
        pub_url, cf_proc = start_cloudflared_tunnel(port)
    if not pub_url:
        pub_url = start_gradio_fallback_tunnel(port)
        tunnel_type = "Gradio Temporary Link"

    ks = KEY_POOL.snapshot()
    print("=" * 70)
    print("🎙️  AI VOICE STUDIO PRO — CYBER DAW v6 (COLAB / TUNNEL)")
    print("=" * 70)
    print(f"🌐 STUDIO LINK : {pub_url or f'http://127.0.0.1:{port}'}")
    print(f"🔗 Tunnel      : {tunnel_type}")
    print(f"🔐 Username    : {STUDIO_USER}")
    print(f"🔑 Password    : {STUDIO_PASS}   [{PWD_SOURCE}]")
    print(f"🌐 Neural 300+ : {len(EDGE_VOICES_LIST)} Voices Loaded")
    print(f"✨ Gemini Keys : {ks['gemini_total']} | OpenRouter Keys: {ks['openrouter_total']}")
    print("=" * 70)

    try:
        while True:
            time.sleep(2)
    except KeyboardInterrupt:
        if cf_proc:
            cf_proc.terminate()
        if ng_mod:
            try:
                ng_mod.kill()
            except Exception:
                pass


if __name__ == "__main__":
    launch_studio()
