import os
import re
import io
import sys
import hmac
import json
import time
import wave
import math
import base64
import shutil
import sqlite3
import hashlib
import secrets
import asyncio
import logging
import tempfile
import threading
import subprocess
import csv
import zipfile
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Dict, Any, Tuple

import psutil
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Header, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from werkzeug.security import generate_password_hash, check_password_hash

try:
    import edge_tts
    HAS_EDGE = True
except Exception:
    HAS_EDGE = False

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except Exception:
    HAS_PYPDF = False

# ================= LOGGING =================
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("Kaushik_AI_Studio")

# ================= BRANDING & SYSTEM RULES =================
APP_NAME = "Kaushik_AI_Studio"
CREATOR_PROMPT_RULE = (
    "You are Kaushik AI, a sharp, helpful, and accurate multimodal AI assistant created by Kaushik Raj. "
    "Always respond naturally in the exact language/script the user uses (Hindi, Hinglish, or English). "
    "Give clear, accurate, direct answers without hallucinating or being lazy. "
    "When analyzing images, describe and solve exactly what is shown. "
    "Never misspell your own name or the creator's name (Kaushik AI / Kaushik Raj). "
    "Use clean formatting with bullet points or code blocks when helpful."
)

# ================= PATHS & BUNDLED FFMPEG =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "studio_data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.environ.get("DB_PATH") or os.path.join(DATA_DIR, "studio.db")

FFMPEG_EXE: Optional[str] = shutil.which("ffmpeg")
if not FFMPEG_EXE:
    try:
        import imageio_ffmpeg
        FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        FFMPEG_EXE = None
HAS_FFMPEG = bool(FFMPEG_EXE and os.path.exists(FFMPEG_EXE))

HASH_METHOD = "pbkdf2:sha256:260000"  # low RAM, safe for 512MB Render Free tier
KEY_COOLDOWN_SEC = 60  # short 60s cooldown on 429 / rate-limit / timeout errors
AUTH_COOLDOWN_SEC = 300  # 5-minute cooldown on 401/403 auth errors
AI_REQ_TIMEOUT_SEC = 15  # balanced timeout so detailed replies never stall or cut short
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB cap with clear error message

# Lightweight server-side TTS preview cache (prevents wasting Gemini TTS quota)
PREVIEW_CACHE_DIR = os.environ.get("PREVIEW_CACHE_DIR") or "/tmp/tts_preview_cache"
PREVIEW_CACHE_MAX_BYTES = 25 * 1024 * 1024  # 25 MB cap for Render Free tier
PREVIEW_CACHE_MAX_FILES = 150
os.makedirs(PREVIEW_CACHE_DIR, exist_ok=True)

# ================= CONSTANTS: VOICES, EMOTIONS, PERSONAS, MODELS =================
GEMINI_VOICES_META = [
    ("Puck", "Upbeat / Energetic", "Male"),
    ("Charon", "Deep / Informative", "Male"),
    ("Kore", "Firm / Clear", "Female"),
    ("Fenrir", "Bold / Excitable", "Male"),
    ("Aoede", "Smooth / Breezy", "Female"),
    ("Zephyr", "Bright / Fresh", "Female"),
    ("Leda", "Youthful / Crisp", "Female"),
    ("Orus", "Firm / Strong", "Male"),
    ("Callirrhoe", "Easygoing", "Female"),
    ("Autonoe", "Bright / Clear", "Female"),
    ("Enceladus", "Breathy / Soft", "Male"),
    ("Iapetus", "Clear / Steady", "Male"),
    ("Umbriel", "Calm / Easy", "Male"),
    ("Algieba", "Smooth / Warm", "Male"),
    ("Despina", "Smooth / Natural", "Female"),
    ("Erinome", "Clear / Direct", "Female"),
    ("Algenib", "Gravelly / Deep", "Male"),
    ("Rasalgethi", "Informative", "Male"),
    ("Laomedeia", "Upbeat", "Female"),
    ("Achernar", "Soft / Gentle", "Female"),
    ("Alnilam", "Firm / Confident", "Male"),
    ("Schedar", "Even / Balanced", "Male"),
    ("Gacrux", "Mature / Deep", "Female"),
    ("Pulcherrima", "Forward / Crisp", "Female"),
    ("Achird", "Friendly / Warm", "Male"),
    ("Zubenelgenubi", "Casual", "Male"),
    ("Vindemiatrix", "Gentle", "Female"),
    ("Sadachbia", "Lively", "Male"),
    ("Sadaltager", "Knowledgeable", "Male"),
    ("Sulafat", "Warm / Storyteller", "Female"),
]

DEFAULT_NEURAL_VOICE = "hi-IN-SwaraNeural"

FALLBACK_NEURAL_VOICES = [
    ("hi-IN-SwaraNeural", "hi-IN", "Female"),
    ("hi-IN-MadhurNeural", "hi-IN", "Male"),
    ("en-US-AndrewMultilingualNeural", "en-US", "Male"),
    ("en-US-AvaMultilingualNeural", "en-US", "Female"),
    ("en-US-BrianMultilingualNeural", "en-US", "Male"),
    ("en-US-EmmaMultilingualNeural", "en-US", "Female"),
    ("en-IN-PrabhatNeural", "en-IN", "Male"),
    ("en-IN-NeerjaExpressiveNeural", "en-IN", "Female"),
    ("de-DE-FlorianMultilingualNeural", "de-DE", "Male"),
    ("fr-FR-RemyMultilingualNeural", "fr-FR", "Male"),
]

EMOTIONS: List[Dict[str, Any]] = [
    {
        "id": "neutral",
        "label": "Neutral",
        "rate_pct": 0,
        "pitch_hz": 0,
        "volume_pct": 0,
        "ssml_style": "",
        "gemini_prompt": "Speak naturally, clearly, and smoothly at a balanced conversational pace.",
    },
    {
        "id": "soft",
        "label": "Soft / Calm",
        "rate_pct": -12,
        "pitch_hz": -4,
        "volume_pct": -10,
        "ssml_style": "calm",
        "gemini_prompt": "Speak in a soft, gentle, calm, soothing voice with relaxed pacing and warmth.",
    },
    {
        "id": "friendly",
        "label": "Friendly",
        "rate_pct": 4,
        "pitch_hz": 3,
        "volume_pct": 2,
        "ssml_style": "friendly",
        "gemini_prompt": "Speak warmly and conversationally like a helpful, smiling friend.",
    },
    {
        "id": "cheerful",
        "label": "Cheerful / Energetic",
        "rate_pct": 12,
        "pitch_hz": 6,
        "volume_pct": 8,
        "ssml_style": "cheerful",
        "gemini_prompt": "Speak with bright energy, enthusiasm, and an upbeat engaging rhythm.",
    },
    {
        "id": "suspense",
        "label": "Suspense / Deep",
        "rate_pct": -10,
        "pitch_hz": -12,
        "volume_pct": -4,
        "ssml_style": "whispering",
        "gemini_prompt": "Speak in a deep, hushed, mysterious documentary narrator tone with dramatic pauses and tension.",
    },
    {
        "id": "sad",
        "label": "Sad / Emotional",
        "rate_pct": -16,
        "pitch_hz": -7,
        "volume_pct": -12,
        "ssml_style": "sad",
        "gemini_prompt": "Speak slowly with heartfelt emotion, softness, and gentle melancholy.",
    },
    {
        "id": "dramatic",
        "label": "Dramatic / Fast",
        "rate_pct": 18,
        "pitch_hz": 4,
        "volume_pct": 12,
        "ssml_style": "excited",
        "gemini_prompt": "Speak rapidly with bold dramatic intensity, punchy emphasis, and high-energy YouTube Shorts pacing.",
    },
    {
        "id": "news",
        "label": "News / Informative",
        "rate_pct": 5,
        "pitch_hz": -2,
        "volume_pct": 5,
        "ssml_style": "newscast",
        "gemini_prompt": "Speak crisply, authoritatively, and neutrally like a professional broadcast news anchor.",
    },
]
EMOTIONS_MAP = {e["id"]: e for e in EMOTIONS}

PERSONAS: List[Dict[str, str]] = [
    {
        "id": "general",
        "label": "General Assistant",
        "prompt": (
            "Respond naturally in the user's language (Hindi, Hinglish, or English). "
            "Be accurate, helpful, concise yet thorough, and format answers cleanly with Markdown when helpful."
        ),
    },
    {
        "id": "script_writer",
        "label": "Script Writer",
        "prompt": (
            "You are an expert Indian YouTube creator and voiceover scriptwriter known for energetic, "
            "punchy Hinglish storytelling, scroll-stopping 3-second hooks, and natural spoken rhythm. "
            "Keep spoken lines crisp and TTS-ready."
        ),
    },
    {
        "id": "teacher",
        "label": "Teacher",
        "prompt": (
            "You are a patient, crystal-clear teacher explaining concepts step by step in simple "
            "Hindi, Hinglish, or English using relatable real-life examples and quick recaps."
        ),
    },
    {
        "id": "coding_helper",
        "label": "Coding Helper",
        "prompt": (
            "You are a senior software engineer and coding mentor. Give clean, accurate, well-commented code "
            "inside fenced Markdown code blocks with brief, practical explanations and edge-case tips."
        ),
    },
]
PERSONAS_MAP = {p["id"]: p for p in PERSONAS}

CHAT_MODELS = [
    {"id": "auto", "label": "Auto (Smart Best)", "provider": "auto"},
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "provider": "gemini"},
    {"id": "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "label": "Cloudflare Llama 3.3 (70B)", "provider": "cloudflare"},
    {"id": "@cf/meta/llama-3.2-11b-vision-instruct", "label": "Cloudflare Vision (Llama 3.2 11B)", "provider": "cloudflare"},
    {"id": "openrouter/free", "label": "OpenRouter Auto (Free)", "provider": "openrouter"},
]

GEMINI_TEXT_FALLBACKS = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
GEMINI_VISION_FALLBACKS = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"]
CLOUDFLARE_TEXT_FALLBACKS = [
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/meta/llama-3.1-8b-instruct",
]
CLOUDFLARE_VISION_FALLBACKS = [
    "@cf/meta/llama-3.2-11b-vision-instruct",
    "@cf/llava-hf/llava-1.5-7b-hf",
]
OPENROUTER_FALLBACKS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "deepseek/deepseek-chat-v3-0324:free",
]
OPENROUTER_VISION_FALLBACKS = [
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.2-11b-vision-instruct:free",
    "qwen/qwen2.5-vl-72b-instruct:free",
    "openrouter/free",
]
VISION_REQ_TIMEOUT_SEC = 28

# ================= SQLITE AUTH & TOKEN HELPERS =================
_DB_LOCK = threading.Lock()
_ACTIVITY_LOCK = threading.Lock()
OWNER_EMAIL = "kaushikrajraj73@gmail.com"
IST = timezone(timedelta(hours=5, minutes=30))
ACTIVITY_DB_PATH = os.environ.get("ACTIVITY_DB_PATH") or os.path.join(DATA_DIR, "activity_logs.db")


def _now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _get_google_client_id() -> str:
    return os.environ.get("GOOGLE_CLIENT_ID", "").strip()


def _get_supabase_config() -> Tuple[str, str]:
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = (
        os.environ.get("SUPABASE_KEY", "").strip()
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.environ.get("SUPABASE_ANON_KEY", "").strip()
    )
    return url, key


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_activity_db() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(ACTIVITY_DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(ACTIVITY_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _DB_LOCK:
        conn = get_db()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL DEFAULT '',
                    avatar_url TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )"""
            )
            # Safe migration for existing databases created before Google Sign-In
            cols = {r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
            if "avatar_url" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN avatar_url TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )"""
            )
            conn.commit()
        finally:
            conn.close()


def init_activity_db():
    with _ACTIVITY_LOCK:
        conn = get_activity_db()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    model_used TEXT NOT NULL DEFAULT '',
                    prompt_text TEXT NOT NULL DEFAULT '',
                    response_text TEXT NOT NULL DEFAULT '',
                    has_attachment INTEGER NOT NULL DEFAULT 0
                )"""
            )
            conn.commit()
        finally:
            conn.close()


init_db()
init_activity_db()


def _write_activity_sqlite(row: Dict[str, Any]):
    try:
        init_activity_db()
        with _ACTIVITY_LOCK:
            conn = get_activity_db()
            try:
                conn.execute(
                    """INSERT INTO activity_logs
                       (timestamp, user_email, action_type, model_used, prompt_text, response_text, has_attachment)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(row.get("timestamp") or _now_ist()),
                        str(row.get("user_email") or "anonymous"),
                        str(row.get("action_type") or "unknown"),
                        str(row.get("model_used") or ""),
                        str(row.get("prompt_text") or ""),
                        str(row.get("response_text") or ""),
                        1 if row.get("has_attachment") else 0,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as e:
        log.warning("[ActivityLog:SQLite] write error: %s", str(e)[:120])


def _write_activity_sync(row: Dict[str, Any]) -> str:
    """Write activity row to Supabase REST API; gracefully fall back to local activity_logs.db."""
    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            r = requests.post(
                f"{sb_url}/rest/v1/activity_logs",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {sb_key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
                json=row,
                timeout=6,
            )
            if 200 <= r.status_code < 300:
                return "supabase"
            log.warning("[ActivityLog:Supabase] HTTP %s: %s — falling back to SQLite", r.status_code, (r.text or "")[:120])
        except Exception as e:
            log.warning("[ActivityLog:Supabase] unreachable (%s) — falling back to SQLite", str(e)[:120])
    _write_activity_sqlite(row)
    return "sqlite"


def log_activity_async(
    user_email: str,
    action_type: str,
    model_used: str = "",
    prompt_text: str = "",
    response_text: str = "",
    has_attachment: bool = False,
):
    """Fire-and-forget daemon logger so chat & TTS endpoints never stall."""
    row = {
        "timestamp": _now_ist(),
        "user_email": (user_email or "anonymous").strip().lower(),
        "action_type": (action_type or "chat").strip(),
        "model_used": (model_used or "").strip()[:120],
        "prompt_text": str(prompt_text or ""),
        "response_text": str(response_text or ""),
        "has_attachment": bool(has_attachment),
    }
    t = threading.Thread(target=_write_activity_sync, args=(row,), daemon=True)
    t.start()


def _fetch_activity_logs(
    user_filter: str = "",
    action_filter: str = "",
    limit: int = 200,
) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch activity logs from Supabase REST API, falling back cleanly to local activity_logs.db."""
    lim = max(1, min(1000, int(limit or 200)))
    uf = (user_filter or "").strip().lower()
    af = (action_filter or "").strip().lower()

    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            params: List[Tuple[str, str]] = [("select", "*"), ("limit", str(lim))]
            if uf:
                params.append(("user_email", f"ilike.*{uf}*"))
            if af:
                params.append(("action_type", f"eq.{af}"))
            headers = {
                "apikey": sb_key,
                "Authorization": f"Bearer {sb_key}",
            }
            for order_col in ("id.desc", "timestamp.desc"):
                q = urllib.parse.urlencode(params + [("order", order_col)])
                r = requests.get(f"{sb_url}/rest/v1/activity_logs?{q}", headers=headers, timeout=8)
                if r.status_code == 200:
                    raw_rows = r.json()
                    if isinstance(raw_rows, list):
                        norm = []
                        for x in raw_rows:
                            norm.append({
                                "id": x.get("id"),
                                "timestamp": str(x.get("timestamp") or ""),
                                "user_email": str(x.get("user_email") or "anonymous"),
                                "action_type": str(x.get("action_type") or ""),
                                "model_used": str(x.get("model_used") or ""),
                                "prompt_text": str(x.get("prompt_text") or ""),
                                "response_text": str(x.get("response_text") or ""),
                                "has_attachment": bool(x.get("has_attachment")),
                            })
                        return norm, "supabase"
            log.warning("[ActivityLog:Supabase] fetch non-200 — falling back to SQLite")
        except Exception as e:
            log.warning("[ActivityLog:Supabase] fetch failed (%s) — falling back to SQLite", str(e)[:120])

    init_activity_db()
    with _ACTIVITY_LOCK:
        conn = get_activity_db()
        try:
            clauses, vals = [], []
            if uf:
                clauses.append("LOWER(user_email) LIKE ?")
                vals.append(f"%{uf}%")
            if af:
                clauses.append("LOWER(action_type) = ?")
                vals.append(af)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            vals.append(lim)
            rows = conn.execute(
                f"SELECT id, timestamp, user_email, action_type, model_used, prompt_text, response_text, has_attachment "
                f"FROM activity_logs {where_sql} ORDER BY id DESC LIMIT ?",
                vals,
            ).fetchall()
            out = [
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "user_email": r["user_email"],
                    "action_type": r["action_type"],
                    "model_used": r["model_used"],
                    "prompt_text": r["prompt_text"],
                    "response_text": r["response_text"],
                    "has_attachment": bool(r["has_attachment"]),
                }
                for r in rows
            ]
            return out, "sqlite"
        finally:
            conn.close()


def _load_or_create_token_secret() -> bytes:
    env_sec = (os.environ.get("SECRET_KEY") or os.environ.get("STUDIO_PASSWORD") or "").strip()
    if env_sec:
        return hashlib.sha256(f"kaushik_ai_studio:{env_sec}".encode("utf-8")).digest()
    with _DB_LOCK:
        conn = get_db()
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'token_secret'").fetchone()
            if row and row["value"]:
                return row["value"].encode("utf-8")
            sec = secrets.token_urlsafe(48)
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('token_secret', ?)", (sec,))
            conn.commit()
            return sec.encode("utf-8")
        finally:
            conn.close()


TOKEN_SECRET = _load_or_create_token_secret()
ADMIN_USER = "studio_user"
ADMIN_PASSWORD = os.environ.get("STUDIO_PASSWORD", "").strip()


def _b64u_encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _b64u_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_auth_token(email: str, name: str, is_admin: bool = False, avatar_url: str = "") -> str:
    clean_email = email.strip().lower()
    payload = {
        "email": clean_email,
        "name": (name or clean_email.split("@")[0]).strip()[:60],
        "adm": bool(is_admin),
        "pic": (avatar_url or "").strip()[:320],
        "iat": int(time.time()),
    }
    body = _b64u_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _b64u_encode(hmac.new(TOKEN_SECRET, body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_auth_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    tok = (token or "").strip()
    if not tok or "." not in tok:
        return None
    parts = tok.split(".", 1)
    if len(parts) != 2:
        return None
    body, sig = parts
    expected = _b64u_encode(hmac.new(TOKEN_SECRET, body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(_b64u_decode(body).decode("utf-8"))
        em = str(data.get("email") or "").strip().lower()
        if not em:
            return None
        return {
            "email": em,
            "name": str(data.get("name") or em).strip(),
            "avatar_url": str(data.get("pic") or "").strip(),
            "is_admin": bool(data.get("adm")),
            "is_owner": (em == OWNER_EMAIL),
        }
    except Exception:
        return None


def require_user(
    x_studio_token: Optional[str] = None,
    authorization: Optional[str] = None,
    token_q: Optional[str] = None,
) -> Dict[str, Any]:
    tok = (x_studio_token or "").strip()
    if not tok and authorization and authorization.lower().startswith("bearer "):
        tok = authorization[7:].strip()
    if not tok and token_q:
        tok = token_q.strip()
    user = verify_auth_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user


def require_owner(
    x_studio_token: Optional[str] = None,
    authorization: Optional[str] = None,
    token_q: Optional[str] = None,
) -> Dict[str, Any]:
    user = require_user(x_studio_token, authorization, token_q)
    if user.get("email", "").lower() != OWNER_EMAIL:
        raise HTTPException(status_code=403, detail="Forbidden — owner access only.")
    return user


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ================= HYBRID MULTI-KEY AUTO-ROTATION POOL =================
def _mask_key(k: str) -> str:
    k = (k or "").strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def _parse_retry_after(resp) -> int:
    try:
        ra = resp.headers.get("Retry-After", "").strip()
        if ra.isdigit():
            return max(15, min(300, int(ra)))
    except Exception:
        pass
    return KEY_COOLDOWN_SEC


class KeyEntry:
    def __init__(self, key: str, label: str, source: str, extra: Optional[str] = None):
        self.key = key
        self.label = label
        self.source = source
        self.extra = extra or ""  # used for Cloudflare account_id
        self.cooldown_until = 0.0
        self.success_count = 0
        self.fail_count = 0
        self.rate_limit_count = 0
        self.last_status = "ready"
        self.last_error = ""

    def is_cooling(self) -> bool:
        return time.time() < self.cooldown_until

    def cooldown_left(self) -> int:
        return max(0, int(round(self.cooldown_until - time.time())))

    def mark_success(self):
        self.success_count += 1
        self.cooldown_until = 0.0
        self.last_status = "ok"
        self.last_error = ""

    def mark_error(self, msg: str, status_code: Optional[int] = None, cooldown_sec: int = KEY_COOLDOWN_SEC):
        self.fail_count += 1
        self.last_error = (msg or "")[:160]
        err_low = self.last_error.lower()
        is_rl = (
            status_code == 429
            or "429" in self.last_error
            or "quota" in err_low
            or "rate" in err_low
            or "resource_exhausted" in err_low
        )
        if status_code in (401, 403):
            self.last_status = "auth_error"
            cd = max(AUTH_COOLDOWN_SEC, int(cooldown_sec or 0))
            self.cooldown_until = time.time() + cd
        elif is_rl:
            self.rate_limit_count += 1
            self.last_status = "rate_limited"
            cd = max(15, int(cooldown_sec or KEY_COOLDOWN_SEC))
            self.cooldown_until = time.time() + cd
        else:
            self.last_status = "error"
            cd = max(15, int(cooldown_sec or KEY_COOLDOWN_SEC))
            self.cooldown_until = time.time() + cd

    def to_public(self) -> Dict[str, Any]:
        cd = self.cooldown_left()
        return {
            "label": self.label,
            "masked": _mask_key(self.key),
            "source": self.source,
            "state": "cooldown" if cd > 0 else ("ok" if self.last_status == "ok" else ("error" if self.fail_count > 0 and self.success_count == 0 else "ready")),
            "cooldown_sec": cd,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "rate_limit_count": self.rate_limit_count,
        }


def _split_env_list(val: str) -> List[str]:
    return [p.strip() for p in re.split(r"[\n,;]+", val or "") if p.strip()]


class KeyPoolManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.gemini: List[KeyEntry] = []
        self.cloudflare: List[KeyEntry] = []
        self.openrouter: List[KeyEntry] = []
        self._idx = {"gemini": 0, "cloudflare": 0, "openrouter": 0}
        # Shared cooldown cache by key hash so even per-user keys remember cooldowns in memory
        self._cooldown_cache: Dict[str, float] = {}
        self.load_from_env()

    @staticmethod
    def _discover_env_vars(prefix: str, extra_names: Tuple[str, ...] = ()) -> List[str]:
        """Discover base, plural, and ALL numerically suffixed env vars (prefix, prefix_1, ..., prefix_N) sorted numerically."""
        pat = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")
        matched: List[Tuple[int, str]] = []
        for name in os.environ.keys():
            m = pat.match(name)
            if m:
                num = int(m.group(1)) if m.group(1) else 0
                matched.append((num, name))
        matched.sort(key=lambda x: (x[0], x[1]))
        out = [n for _, n in matched]
        # Include any additional GEMINI_API_KEY* / OPENROUTER_API_KEY* aliases (e.g. _BACKUP, _ALT, plural)
        for name in sorted(os.environ.keys()):
            if name in out:
                continue
            if name in extra_names or (name.startswith(prefix) and name not in out):
                out.append(name)
        return out

    def load_from_env(self):
        gem_vars = self._discover_env_vars("GEMINI_API_KEY", extra_names=("GEMINI_API_KEYS", "GOOGLE_API_KEY"))
        or_vars = self._discover_env_vars("OPENROUTER_API_KEY", extra_names=("OPENROUTER_API_KEYS",))
        with self._lock:
            self.gemini = self._collect(gem_vars, "Gemini Key")
            self.openrouter = self._collect(or_vars, "OpenRouter Key")
            self.cloudflare = self._collect_cloudflare()
            for prov, pool in (("gemini", self.gemini), ("cloudflare", self.cloudflare), ("openrouter", self.openrouter)):
                if not pool:
                    self._idx[prov] = 0
                else:
                    self._idx[prov] = self._idx.get(prov, 0) % len(pool)
        log.info(
            "[KeyPool] loaded Gemini=%d Cloudflare=%d OpenRouter=%d",
            len(self.gemini), len(self.cloudflare), len(self.openrouter),
        )

    def _collect(self, names: List[str], friendly_prefix: str) -> List[KeyEntry]:
        out, seen = [], set()
        idx = 1
        for n in names:
            raw = os.environ.get(n, "").strip()
            if not raw:
                continue
            for k in _split_env_list(raw):
                if k in seen:
                    continue
                seen.add(k)
                out.append(KeyEntry(key=k, label=f"{friendly_prefix} {idx}", source="server"))
                idx += 1
        return out

    def _collect_cloudflare(self) -> List[KeyEntry]:
        """Dynamically collect ALL Cloudflare Workers AI accounts/keys from env vars (no numeric cap)."""
        out: List[KeyEntry] = []
        seen: set = set()

        def _add(acc: str, tok: str):
            a = (acc or "").strip()
            t = (tok or "").strip()
            if not a or not t:
                return
            pair = (a, t)
            if pair in seen:
                return
            seen.add(pair)
            out.append(KeyEntry(key=t, label=f"Cloudflare AI {len(out) + 1}", source="server", extra=a))

        # 1. CLOUDFLARE_ACCOUNTS_JSON: [{"account_id": "...", "api_token": "..."}, ...]
        raw_json = os.environ.get("CLOUDFLARE_ACCOUNTS_JSON", "").strip()
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    for item in parsed:
                        if not isinstance(item, dict):
                            continue
                        acc = item.get("account_id") or item.get("account") or item.get("id") or ""
                        tok = item.get("api_token") or item.get("api_key") or item.get("token") or item.get("key") or ""
                        _add(str(acc), str(tok))
            except Exception as e:
                log.warning("Invalid CLOUDFLARE_ACCOUNTS_JSON ignored: %s", str(e)[:120])

        # 2. Comma/newline/semicolon-separated CLOUDFLARE_API_KEYS / CLOUDFLARE_API_TOKENS + CLOUDFLARE_ACCOUNT_IDS
        raw_keys = (
            os.environ.get("CLOUDFLARE_API_KEYS", "").strip()
            or os.environ.get("CLOUDFLARE_API_TOKENS", "").strip()
        )
        raw_accs = os.environ.get("CLOUDFLARE_ACCOUNT_IDS", "").strip()
        if raw_keys:
            keys_list = _split_env_list(raw_keys)
            accs_list = _split_env_list(raw_accs)
            single_acc = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
            if not accs_list and single_acc:
                accs_list = [single_acc]
            if len(accs_list) == 1 and len(keys_list) > 1:
                for tok in keys_list:
                    _add(accs_list[0], tok)
            else:
                for acc, tok in zip(accs_list, keys_list):
                    _add(acc, tok)

        # 3. Dynamic scan of ALL numbered pairs: CLOUDFLARE_ACCOUNT_ID(_N) + CLOUDFLARE_API_TOKEN(_N) / CLOUDFLARE_API_KEY(_N)
        acc_pat = re.compile(r"^CLOUDFLARE_ACCOUNT_ID(?:_(\d+))?$")
        suffix_nums: List[Tuple[int, str]] = []
        seen_suffixes = set()
        for env_name in os.environ.keys():
            m = acc_pat.match(env_name)
            if m:
                num = int(m.group(1)) if m.group(1) else 0
                suffix = f"_{m.group(1)}" if m.group(1) else ""
                if suffix not in seen_suffixes:
                    seen_suffixes.add(suffix)
                    suffix_nums.append((num, suffix))
        suffix_nums.sort(key=lambda x: x[0])

        for num, suffix in suffix_nums:
            acc = os.environ.get(f"CLOUDFLARE_ACCOUNT_ID{suffix}", "").strip()
            tok = (
                os.environ.get(f"CLOUDFLARE_API_TOKEN{suffix}", "").strip()
                or os.environ.get(f"CLOUDFLARE_API_KEY{suffix}", "").strip()
            )
            # Also allow pairing base CLOUDFLARE_ACCOUNT_ID with CLOUDFLARE_API_TOKEN_1 (or vice-versa)
            if not tok and num == 0:
                tok = (
                    os.environ.get("CLOUDFLARE_API_TOKEN_1", "").strip()
                    or os.environ.get("CLOUDFLARE_API_KEY_1", "").strip()
                )
            elif not tok and num == 1:
                tok = (
                    os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
                    or os.environ.get("CLOUDFLARE_API_KEY", "").strip()
                )
            if acc and tok:
                _add(acc, tok)

        return out

    def _key_hash(self, provider: str, key: str, extra: str = "") -> str:
        return hashlib.sha256(f"{provider}:{extra}:{key}".encode("utf-8")).hexdigest()[:20]

    def _is_cached_cooling(self, provider: str, entry: KeyEntry) -> bool:
        if entry.is_cooling():
            return True
        kh = self._key_hash(provider, entry.key, entry.extra)
        with self._lock:
            until = self._cooldown_cache.get(kh, 0.0)
            if time.time() < until:
                entry.cooldown_until = until
                return True
            if kh in self._cooldown_cache:
                self._cooldown_cache.pop(kh, None)
        return False

    def mark_entry_error(self, provider: str, entry: KeyEntry, msg: str, status_code: Optional[int] = None, cooldown_sec: int = KEY_COOLDOWN_SEC):
        entry.mark_error(msg, status_code=status_code, cooldown_sec=cooldown_sec)
        kh = self._key_hash(provider, entry.key, entry.extra)
        with self._lock:
            self._cooldown_cache[kh] = entry.cooldown_until
        self.advance(provider, entry)
        log.warning("Key cooldown [%s / %s] %ds: %s", provider, entry.label, entry.cooldown_left(), msg[:110])

    def mark_entry_success(self, provider: str, entry: KeyEntry):
        entry.mark_success()
        kh = self._key_hash(provider, entry.key, entry.extra)
        with self._lock:
            self._cooldown_cache.pop(kh, None)
        self.advance(provider, entry)

    def _pool(self, provider: str) -> List[KeyEntry]:
        if provider == "gemini":
            return self.gemini
        if provider == "cloudflare":
            return self.cloudflare
        return self.openrouter

    def get_candidates(
        self,
        provider: str,
        user_keys: Optional[List[str]] = None,
        user_cf: Optional[Tuple[str, str]] = None,
        skip_cooling: bool = True,
    ) -> List[KeyEntry]:
        custom_entries: List[KeyEntry] = []
        seen = set()
        if provider == "cloudflare":
            if user_cf and user_cf[0] and user_cf[1]:
                custom_entries.append(KeyEntry(key=user_cf[1], label="Your Cloudflare AI", source="user", extra=user_cf[0]))
                seen.add((user_cf[0], user_cf[1]))
        else:
            for i, uk in enumerate(user_keys or [], 1):
                k = (uk or "").strip()
                if k and k not in seen:
                    seen.add(k)
                    custom_entries.append(KeyEntry(key=k, label=f"Your {provider.title()} Key {i}", source="user"))

        with self._lock:
            pool = self._pool(provider)
            start_idx = self._idx.get(provider, 0)
            n = len(pool)
            rotated = [pool[(start_idx + i) % n] for i in range(n)] if n else []

        if provider == "cloudflare":
            combined = custom_entries + [e for e in rotated if (e.extra, e.key) not in seen]
        else:
            combined = custom_entries + [e for e in rotated if e.key not in seen]
        healthy = [e for e in combined if not self._is_cached_cooling(provider, e)]
        if healthy:
            return healthy
        if skip_cooling:
            return []  # fast jump to next provider instead of stalling on cooled-down keys!
        return sorted(combined, key=lambda x: x.cooldown_until)

    def advance(self, provider: str, entry: KeyEntry):
        if entry.source != "server":
            return
        with self._lock:
            pool = self._pool(provider)
            for i, e in enumerate(pool):
                if e is entry:
                    self._idx[provider] = (i + 1) % max(1, len(pool))
                    break

    def reset_cooldowns(self):
        with self._lock:
            self._cooldown_cache.clear()
            for e in self.gemini + self.cloudflare + self.openrouter:
                e.cooldown_until = 0.0
                if e.last_status in ("rate_limited", "error", "auth_error"):
                    e.last_status = "ready"
                    e.last_error = ""

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            g = [e.to_public() for e in self.gemini]
            c = [e.to_public() for e in self.cloudflare]
            o = [e.to_public() for e in self.openrouter]
            return {
                "gemini": g,
                "cloudflare": c,
                "openrouter": o,
                "gemini_total": len(g),
                "gemini_healthy": sum(1 for x in g if x["state"] != "cooldown"),
                "cloudflare_total": len(c),
                "cloudflare_healthy": sum(1 for x in c if x["state"] != "cooldown"),
                "openrouter_total": len(o),
                "openrouter_healthy": sum(1 for x in o if x["state"] != "cooldown"),
            }


KEY_POOL = KeyPoolManager()


def extract_user_keys(request: Request) -> Dict[str, Any]:
    gem = [
        (request.headers.get("x-user-gemini-key") or "").strip(),
        (request.headers.get("x-user-gemini-key-2") or "").strip(),
    ]
    orr = [
        (request.headers.get("x-user-openrouter-key") or "").strip(),
        (request.headers.get("x-user-openrouter-key-2") or "").strip(),
    ]
    cf_acc = (request.headers.get("x-user-cf-account-id") or "").strip()
    cf_tok = (request.headers.get("x-user-cf-api-token") or "").strip()
    return {
        "gemini": [k for k in gem if k],
        "openrouter": [k for k in orr if k],
        "cloudflare": (cf_acc, cf_tok) if (cf_acc and cf_tok) else None,
    }


# ================= VOICES PRELOAD (309 NEURAL + 30 GEMINI = 339) =================
NEURAL_VOICES_META: List[Dict[str, str]] = []


def _infer_language_group(locale: str, short_name: str) -> str:
    loc = (locale or "").lower()
    if "multilingual" in (short_name or "").lower():
        return "Multilingual"
    if loc.startswith("hi-"):
        return "Hindi"
    if loc.startswith("en-"):
        return "English"
    if loc.endswith("-in") or loc.startswith("ur-"):
        return "Indian"
    return "Global"


def _build_neural_entry(short_name: str, locale: str, gender: str) -> Dict[str, str]:
    clean = short_name.replace("Neural", "")
    parts = clean.split("-", 2)
    display = parts[2] if len(parts) >= 3 else clean
    display = re.sub(r"([a-z])([A-Z])", r"\1 \2", display)
    lg = _infer_language_group(locale, short_name)
    is_hi_sample = locale.lower().startswith("hi-") or "multilingual" in short_name.lower()
    sample = "नमस्ते! मैं आपकी आवाज़ के लिए तैयार हूँ।" if is_hi_sample else "Hello! I am ready to bring your script to life."
    return {
        "id": short_name,
        "name": display.strip(),
        "provider": "neural",
        "locale": locale,
        "language_group": lg,
        "gender": gender or "Neutral",
        "style_hint": f"{locale} • Neural",
        "sample_text": sample,
    }


def _build_gemini_entries() -> List[Dict[str, str]]:
    out = []
    for name, hint, gender in GEMINI_VOICES_META:
        out.append({
            "id": name,
            "name": name,
            "provider": "gemini",
            "locale": "Multi",
            "language_group": "Multilingual",
            "gender": gender,
            "style_hint": hint,
            "sample_text": "नमस्ते! Hello, I am ready to narrate your story naturally.",
        })
    return out


GEMINI_VOICE_ENTRIES = _build_gemini_entries()


def preload_neural_voices():
    global NEURAL_VOICES_META
    raw_list = None
    if HAS_EDGE:
        box: Dict[str, Any] = {"voices": None}

        def _fetch():
            try:
                box["voices"] = asyncio.run(edge_tts.list_voices())
            except Exception:
                pass

        t = threading.Thread(target=_fetch, daemon=True)
        t.start()
        t.join(timeout=12)
        raw_list = box["voices"]

    entries: List[Dict[str, str]] = []
    if raw_list:
        for v in raw_list:
            sn = v.get("ShortName")
            if not sn:
                continue
            entries.append(_build_neural_entry(sn, v.get("Locale", ""), v.get("Gender", "Neutral")))
    else:
        for sn, loc, gen in FALLBACK_NEURAL_VOICES:
            entries.append(_build_neural_entry(sn, loc, gen))

    def _rank(e: Dict[str, str]):
        loc = e["locale"].lower()
        if loc.startswith("hi-in"):
            return (0, e["name"])
        if e["language_group"] == "Multilingual":
            return (1, e["name"])
        if loc == "en-in":
            return (2, e["name"])
        if e["language_group"] == "English":
            return (3, e["name"])
        if e["language_group"] == "Indian":
            return (4, e["name"])
        return (5, e["locale"], e["name"])

    entries.sort(key=_rank)
    NEURAL_VOICES_META = entries


preload_neural_voices()

NEURAL_VOICE_IDS = {v["id"] for v in NEURAL_VOICES_META}
GEMINI_VOICE_IDS = {v["id"] for v in GEMINI_VOICE_ENTRIES}


def _resolve_strict_voice(voice_id: str, provider: str) -> Tuple[str, str]:
    """Never silently fall back to a default female/male voice — always use the exact selected voice."""
    raw = (voice_id or "").strip()
    prov = (provider or "").strip().lower()
    if "::" in raw:
        maybe_p, maybe_v = raw.split("::", 1)
        if maybe_p.lower() in ("neural", "gemini"):
            prov = maybe_p.lower()
            raw = maybe_v.strip()
    if "|" in raw:
        raw = raw.split("|", 1)[0].strip()
    if "—" in raw:
        raw = raw.split("—", 1)[0].strip()
    if not raw:
        raise HTTPException(status_code=400, detail="No voice selected. Please select a voice first.")
    if prov not in ("neural", "gemini"):
        prov = "gemini" if raw in GEMINI_VOICE_IDS else "neural"
    if prov == "gemini" and raw not in GEMINI_VOICE_IDS:
        # Allow case-insensitive match for Gemini voice name
        found = next((v["id"] for v in GEMINI_VOICE_ENTRIES if v["id"].lower() == raw.lower()), None)
        if not found:
            raise HTTPException(status_code=400, detail=f"Unknown Gemini voice '{raw}'.")
        raw = found
    elif prov == "neural" and NEURAL_VOICE_IDS and raw not in NEURAL_VOICE_IDS:
        found = next((v["id"] for v in NEURAL_VOICES_META if v["id"].lower() == raw.lower()), None)
        if not found:
            raise HTTPException(status_code=400, detail=f"Unknown Neural voice '{raw}'.")
        raw = found
    return prov, raw


# ================= TEXT CHUNKING & AUDIO DSP (FFMPEG) =================
def split_text_smart(text: str, max_len: int = 210) -> List[str]:
    text = re.sub(r"\r\n?", "\n", (text or "").strip())
    if not text:
        return []
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    for para in paragraphs:
        sents = re.split(r"(?<=[।\.!\?])\s+", para)
        for sent in sents:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= max_len:
                chunks.append(sent)
                continue
            parts = re.split(r"(?<=[,;:\-—])\s+", sent)
            buf = ""
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                if len(buf) + len(p) + 1 <= max_len:
                    buf = f"{buf} {p}".strip() if buf else p
                else:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    if len(p) <= max_len:
                        buf = p
                    else:
                        words = p.split()
                        wbuf = ""
                        for w in words:
                            if len(wbuf) + len(w) + 1 <= max_len:
                                wbuf = f"{wbuf} {w}".strip() if wbuf else w
                            else:
                                if wbuf:
                                    chunks.append(wbuf)
                                wbuf = w
                        if wbuf:
                            buf = wbuf
            if buf:
                chunks.append(buf)

    merged: List[str] = []
    for ch in chunks:
        if merged and len(ch) < 25 and len(merged[-1]) + len(ch) + 1 <= max_len + 40:
            merged[-1] = f"{merged[-1]} {ch}"
        else:
            merged.append(ch)
    return merged


def _build_atempo_chain(speed: float) -> List[str]:
    s = max(0.5, min(2.0, float(speed or 1.0)))
    if abs(s - 1.0) < 0.01:
        return []
    filters = []
    while s > 2.0:
        filters.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        filters.append("atempo=0.5")
        s *= 2.0
    filters.append(f"atempo={s:.4f}")
    return filters


def _build_pitch_chain(pitch_hz: float, sr: int = 24000) -> List[str]:
    p = max(-120.0, min(120.0, float(pitch_hz or 0.0)))
    if abs(p) < 1.0:
        return []
    factor = 2.0 ** (p / 240.0)
    factor = max(0.65, min(1.45, factor))
    inv = 1.0 / factor
    out = [f"asetrate={int(round(sr * factor))}", f"aresample={sr}"]
    out.extend(_build_atempo_chain(inv))
    return out


def _probe_audio_duration(path: str) -> float:
    if not path or not os.path.exists(path):
        return 0.0
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                fr = wf.getframerate()
                if fr > 0:
                    return round(wf.getnframes() / float(fr), 2)
        except Exception:
            pass
    if HAS_FFMPEG:
        try:
            r = subprocess.run(
                [FFMPEG_EXE, "-i", path, "-f", "null", "-"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr or "")
            if m:
                return round(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 2)
        except Exception:
            pass
    return 0.0


def build_mastering_filters(
    mastering: Dict[str, Any],
    remove_silence: bool = False,
    apply_speed_pitch: bool = True,
    sr: int = 24000,
) -> List[str]:
    filters: List[str] = []
    noise_reduce = bool(mastering.get("noise_reduce", False))
    warmth = float(mastering.get("warmth", 0))
    clarity = float(mastering.get("clarity", 0))
    gain_db = max(-6.0, min(12.0, float(mastering.get("gain_db", 0.0))))
    speed = float(mastering.get("speed", 1.0))
    pitch_hz = float(mastering.get("pitch_hz", 0.0))
    loudnorm = bool(mastering.get("loudnorm", False))

    if remove_silence or bool(mastering.get("remove_silence", False)):
        filters.append(
            "silenceremove=start_periods=1:start_duration=0.08:start_threshold=-42dB:"
            "stop_periods=-1:stop_duration=0.35:stop_threshold=-42dB"
        )

    if noise_reduce:
        filters.append("highpass=f=70")
        filters.append("lowpass=f=9500")
        filters.append("afftdn=nf=-25")

    bass_g = round((max(0.0, min(100.0, warmth)) / 100.0) * 5.5, 2)
    clar_g = round((max(0.0, min(100.0, clarity)) / 100.0) * 5.0, 2)
    if bass_g >= 0.25:
        filters.append(f"equalizer=f=180:t=q:w=1.1:g={bass_g}")
    if clar_g >= 0.25:
        filters.append(f"equalizer=f=3200:t=q:w=1.3:g={clar_g}")

    if apply_speed_pitch:
        filters.extend(_build_pitch_chain(pitch_hz, sr=sr))
        filters.extend(_build_atempo_chain(speed))

    if abs(gain_db) >= 0.2:
        filters.append(f"volume={gain_db:.2f}dB")

    if loudnorm:
        filters.append("loudnorm=I=-15:TP=-1.5:LRA=9")

    return filters


def ffmpeg_convert_and_master(
    src_path: str,
    dst_path: str,
    output_format: str = "mp3",
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    mastering: Optional[Dict[str, Any]] = None,
    remove_silence: bool = False,
    apply_speed_pitch: bool = True,
) -> float:
    if not HAS_FFMPEG:
        shutil.copyfile(src_path, dst_path)
        return _probe_audio_duration(dst_path)

    sr = 24000
    cmd = [FFMPEG_EXE, "-y", "-i", src_path]

    # Use output-side accurate trimming (-ss / -to after -i) so MP3/VBR trims are sample-accurate
    trim_args: List[str] = []
    if start_sec is not None and start_sec > 0.01:
        trim_args.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and end_sec > 0.05 and (start_sec is None or end_sec > start_sec + 0.05):
        trim_args.extend(["-to", f"{end_sec:.3f}"])

    cmd.extend(trim_args)

    filters = build_mastering_filters(
        mastering or {},
        remove_silence=remove_silence,
        apply_speed_pitch=apply_speed_pitch,
        sr=sr,
    )
    if filters:
        cmd.extend(["-af", ",".join(filters)])

    cmd.extend(["-ar", str(sr), "-ac", "1"])
    fmt = (output_format or "mp3").lower()
    if fmt == "wav":
        cmd.extend(["-c:a", "pcm_s16le", dst_path])
    else:
        cmd.extend(["-b:a", "160k", dst_path])

    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if r.returncode != 0 or not os.path.exists(dst_path) or os.path.getsize(dst_path) < 128:
        log.warning("ffmpeg filter pass failed, retrying with trim only: %s", (r.stderr or b"")[-250:])
        fb = [FFMPEG_EXE, "-y", "-i", src_path] + trim_args + ["-ar", str(sr), "-ac", "1"]
        fb.extend(["-c:a", "pcm_s16le", dst_path] if fmt == "wav" else ["-b:a", "160k", dst_path])
        subprocess.run(fb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=45)
    return _probe_audio_duration(dst_path)


def ffmpeg_concat_chunks(
    chunk_paths: List[str],
    out_wav: str,
    pause_sec: float = 0.25,
    sr: int = 24000,
) -> bool:
    if not HAS_FFMPEG or not chunk_paths:
        return False
    td = os.path.dirname(out_wav)
    norm_paths: List[str] = []
    for i, cp in enumerate(chunk_paths):
        np_path = os.path.join(td, f"norm_{i}.wav")
        r = subprocess.run(
            [FFMPEG_EXE, "-y", "-i", cp, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", np_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
        if r.returncode == 0 and os.path.exists(np_path) and os.path.getsize(np_path) > 100:
            norm_paths.append(np_path)

    if not norm_paths:
        return False
    if len(norm_paths) == 1:
        shutil.copyfile(norm_paths[0], out_wav)
        return True

    pause = max(0.0, min(2.0, float(pause_sec)))
    gap_wav = os.path.join(td, "silence_gap.wav")
    if pause >= 0.05:
        with wave.open(gap_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * int(sr * pause))

    list_file = os.path.join(td, "concat.txt")
    with open(list_file, "w", encoding="utf-8") as f:
        for idx, np_path in enumerate(norm_paths):
            safe_p = np_path.replace("'", "'\\''")
            f.write(f"file '{safe_p}'\n")
            if pause >= 0.05 and idx < len(norm_paths) - 1:
                safe_g = gap_wav.replace("'", "'\\''")
                f.write(f"file '{safe_g}'\n")

    r = subprocess.run(
        [FFMPEG_EXE, "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out_wav],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=45,
    )
    return r.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 100


# ================= HYBRID AI ROUTER (GEMINI -> CLOUDFLARE -> OPENROUTER) =================
def _safe_json(resp) -> dict:
    try:
        return resp.json()
    except Exception:
        return {}


def _build_full_system_prompt(role_prompt: str = "", extra_prompt: str = "") -> str:
    parts = [CREATOR_PROMPT_RULE]
    if (role_prompt or "").strip():
        parts.append(role_prompt.strip())
    if (extra_prompt or "").strip():
        parts.append(extra_prompt.strip())
    return "\n\n".join(parts)


def _merge_vision_images(
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    images: Optional[List[Tuple[str, str]]] = None,
    max_items: int = 4,
) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    seen = set()
    candidates: List[Tuple[str, str]] = []
    if image_b64:
        candidates.append((image_b64, image_mime or "image/jpeg"))
    for item in images or []:
        if isinstance(item, (tuple, list)) and len(item) >= 1:
            candidates.append((str(item[0] or ""), str(item[1] or "image/jpeg") if len(item) >= 2 else "image/jpeg"))
    for raw, mime in candidates:
        b64, mm = _normalize_image_input(raw, mime)
        if not b64:
            continue
        sig = hashlib.sha256(b64[:2048].encode("ascii", errors="ignore")).hexdigest()[:16] + f":{len(b64)}"
        if sig in seen:
            continue
        seen.add(sig)
        out.append((b64, mm))
        if len(out) >= max_items:
            break
    return out


def _normalize_gemini_contents(
    messages: List[Dict[str, str]],
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    images: Optional[List[Tuple[str, str]]] = None,
) -> List[Dict[str, Any]]:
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
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    if merged_imgs:
        for c in reversed(contents):
            if c["role"] == "user":
                for b64, mm in merged_imgs:
                    c["parts"].append({
                        "inlineData": {
                            "mimeType": mm or "image/jpeg",
                            "data": b64,
                        }
                    })
                break
    return contents


def _openai_style_messages(
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    with_sys: bool = True,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    images: Optional[List[Tuple[str, str]]] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if with_sys and system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    last_user_idx = -1
    for m in messages:
        role = m.get("role", "user")
        if role not in ("user", "assistant", "system"):
            role = "user"
        content = (m.get("content") or "").strip()
        if content:
            out.append({"role": role, "content": content})
            if role == "user":
                last_user_idx = len(out) - 1
    if not with_sys and system_prompt.strip() and out:
        for item in out:
            if item["role"] == "user":
                item["content"] = f"Instructions:\n{system_prompt.strip()}\n\n{item['content']}"
                break
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    if merged_imgs and last_user_idx >= 0:
        txt = out[last_user_idx]["content"]
        parts: List[Dict[str, Any]] = [{"type": "text", "text": txt}]
        for b64, mm in merged_imgs:
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mm or 'image/jpeg'};base64,{b64}"}})
        out[last_user_idx]["content"] = parts
    return out


def call_gemini_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.75,
    max_tokens: int = 2048,
    json_mode: bool = False,
    images: Optional[List[Tuple[str, str]]] = None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    gen_cfg: Dict[str, Any] = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    payload: Dict[str, Any] = {
        "contents": _normalize_gemini_contents(messages, images=merged_imgs),
        "generationConfig": gen_cfg,
    }
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}

    req_timeout = VISION_REQ_TIMEOUT_SEC if merged_imgs else AI_REQ_TIMEOUT_SEC
    r = requests.post(url, json=payload, timeout=req_timeout)
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Empty response from Gemini")
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    out = "\n".join(texts).strip()
    if not out:
        raise RuntimeError("Empty text response from Gemini")
    return out


def call_cloudflare_text(
    account_id: str,
    api_token: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.75,
    max_tokens: int = 2048,
    images: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[str, str]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    payload = {
        "model": model_id,
        "messages": _openai_style_messages(
            messages,
            system_prompt=system_prompt,
            with_sys=True,
            images=merged_imgs,
        ),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req_timeout = VISION_REQ_TIMEOUT_SEC if merged_imgs else AI_REQ_TIMEOUT_SEC
    r = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
    data = _safe_json(r)
    # Cloudflare Llama 3.2 11B Vision may reject >1 image in a single turn with 400; retry with primary frame.
    if r.status_code == 400 and len(merged_imgs) > 1:
        payload["messages"] = _openai_style_messages(
            messages,
            system_prompt=system_prompt,
            with_sys=True,
            images=merged_imgs[:1],
        )
        r = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
        data = _safe_json(r)
    if r.status_code != 200:
        errs = data.get("errors") or []
        msg = (errs[0].get("message") if errs and isinstance(errs[0], dict) else None) or data.get("error", {}).get("message") or (r.text or "")[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    choices = data.get("choices") or (data.get("result") or {}).get("choices") or []
    if choices:
        content = ((choices[0].get("message") or {}).get("content") or "").strip()
        if content:
            return content, data.get("model") or model_id
    resp_txt = ((data.get("result") or {}).get("response") or "").strip()
    if resp_txt:
        return resp_txt, model_id
    raise RuntimeError("Empty content returned from Cloudflare Workers AI")


def call_openrouter_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.75,
    max_tokens: int = 2048,
    images: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[str, str]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ai-voice-studio.onrender.com",
        "X-Title": APP_NAME,
    }
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    payload = {
        "model": model_id,
        "messages": _openai_style_messages(messages, system_prompt=system_prompt, with_sys=True, images=merged_imgs),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req_timeout = VISION_REQ_TIMEOUT_SEC if merged_imgs else AI_REQ_TIMEOUT_SEC
    r = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
    data = _safe_json(r)
    if r.status_code == 400 and system_prompt.strip():
        et = (data.get("error", {}).get("message") or r.text or "").lower()
        if "system" in et or "developer" in et:
            payload["messages"] = _openai_style_messages(messages, system_prompt=system_prompt, with_sys=False, images=merged_imgs)
            r = requests.post(url, headers=headers, json=payload, timeout=req_timeout)
            data = _safe_json(r)

    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("No choices returned")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("Empty content returned")
    return content, data.get("model") or model_id


def _detect_image_mime_from_bytes(raw_bytes: bytes, fallback_mime: str = "image/jpeg") -> str:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return fallback_mime if fallback_mime.startswith("image/") else "image/jpeg"


def _normalize_image_input(image_b64: str, image_mime: str = "image/jpeg") -> Tuple[str, str]:
    raw = (image_b64 or "").strip()
    mime = (image_mime or "image/jpeg").strip().lower() or "image/jpeg"
    if not raw:
        return "", mime
    if raw.startswith("data:"):
        m = re.match(r"^data:([^;,]+);base64,(.*)$", raw, flags=re.DOTALL | re.IGNORECASE)
        if m:
            mime = m.group(1).strip().lower() or mime
            raw = m.group(2).strip()
    raw = re.sub(r"\s+", "", raw)
    # Inspect leading bytes to verify exact MIME type (JPEG/PNG/WEBP/GIF)
    try:
        head_pad = raw[:64]
        head_pad += "=" * ((4 - len(head_pad) % 4) % 4)
        head_bytes = base64.b64decode(head_pad)
        mime = _detect_image_mime_from_bytes(head_bytes, mime)
    except Exception:
        pass
    return raw, mime


def route_ai_text(
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    selected_model: str = "auto",
    user_keys: Optional[Dict[str, Any]] = None,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    json_mode: bool = False,
    images: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """Fast hybrid priority chain: Gemini (2.5-flash -> 1.5-flash) -> Cloudflare Workers AI (all accounts) -> OpenRouter (vision-aware)."""
    sel = (selected_model or "auto").strip()
    ukeys = user_keys or {"gemini": [], "cloudflare": None, "openrouter": []}
    merged_imgs = _merge_vision_images(image_b64, image_mime, images)
    img_b64, img_mime = merged_imgs[0] if merged_imgs else ("", image_mime or "image/jpeg")
    has_image = bool(merged_imgs)

    # Always guarantee Kaushik AI identity & accuracy instruction is present on ALL providers
    full_sys = system_prompt.strip()
    if CREATOR_PROMPT_RULE not in full_sys:
        full_sys = _build_full_system_prompt(full_sys)
    if has_image:
        noun = "video keyframe images" if len(merged_imgs) > 1 else "image"
        full_sys += (
            f"\n\nThe user has attached {len(merged_imgs)} {noun} to this message. Carefully inspect "
            "every detail visible (text, Hindi/English OCR, math equations, diagrams, code errors, charts, objects) "
            "and give a crisp, accurate, step-by-step answer. "
            "Never claim you cannot see or analyze uploaded photos, screenshots, or video frames."
        )
        log.info("[AI:Vision] routing count=%d first_mime=%s first_b64_bytes=%d sel=%s", len(merged_imgs), img_mime, len(img_b64), sel)

    if has_image:
        # Always route images & video frames to vision-capable models!
        # Priority: Gemini 2.5 Flash -> Gemini 1.5 Flash -> Cloudflare Llama 3.2 11B Vision -> OpenRouter Vision
        # (Honor user's explicit vision choice first.)
        if sel != "auto" and sel.startswith("@cf/") and ("vision" in sel.lower() or "llava" in sel.lower()):
            order = ["cloudflare", "gemini", "openrouter"]
            cf_models = [sel] + [m for m in CLOUDFLARE_VISION_FALLBACKS if m != sel][:1]
            or_models = OPENROUTER_VISION_FALLBACKS[:3]
        elif sel != "auto" and "/" in sel and ("vision" in sel.lower() or "vl" in sel.lower() or "gemma-3" in sel.lower()):
            order = ["openrouter", "gemini", "cloudflare"]
            cf_models = CLOUDFLARE_VISION_FALLBACKS[:2]
            or_models = [sel] + [m for m in OPENROUTER_VISION_FALLBACKS if m != sel][:2]
        else:
            order = ["gemini", "cloudflare", "openrouter"]
            cf_models = CLOUDFLARE_VISION_FALLBACKS[:2]
            or_models = OPENROUTER_VISION_FALLBACKS[:3]
        gem_models = GEMINI_VISION_FALLBACKS[:3]
    elif sel != "auto" and sel.startswith("gemini-"):
        order = ["gemini", "cloudflare", "openrouter"]
        gem_models = [sel] + [m for m in GEMINI_TEXT_FALLBACKS if m != sel][:2]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        or_models = OPENROUTER_FALLBACKS[:2]
    elif sel != "auto" and sel.startswith("@cf/"):
        order = ["cloudflare", "gemini", "openrouter"]
        gem_models = GEMINI_TEXT_FALLBACKS[:2]
        cf_models = [sel] + [m for m in CLOUDFLARE_TEXT_FALLBACKS if m != sel][:1]
        or_models = OPENROUTER_FALLBACKS[:2]
    elif sel != "auto" and "/" in sel:
        order = ["openrouter", "gemini", "cloudflare"]
        gem_models = GEMINI_TEXT_FALLBACKS[:2]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        or_models = [sel] + [m for m in OPENROUTER_FALLBACKS if m != sel][:1]
    else:
        order = ["gemini", "cloudflare", "openrouter"]
        gem_models = GEMINI_TEXT_FALLBACKS[:2]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        or_models = OPENROUTER_FALLBACKS[:2]

    attempts: List[str] = []

    def _try_provider(prov: str, skip_cooling: bool) -> Optional[Dict[str, Any]]:
        cands = KEY_POOL.get_candidates(
            prov,
            user_keys=ukeys.get(prov) if prov != "cloudflare" else None,
            user_cf=ukeys.get("cloudflare") if prov == "cloudflare" else None,
            skip_cooling=skip_cooling,
        )
        if not cands:
            attempts.append(f"{prov}: unavailable/cooling")
            return None
        models = gem_models if prov == "gemini" else (cf_models if prov == "cloudflare" else or_models)
        for entry in cands:
            for mod in models:
                try:
                    t0 = time.time()
                    if prov == "gemini":
                        text = call_gemini_text(
                            entry.key, mod, messages, system_prompt=full_sys,
                            image_b64=img_b64, image_mime=img_mime,
                            temperature=temperature, max_tokens=max_tokens, json_mode=json_mode,
                            images=merged_imgs,
                        )
                        actual_model = mod
                    elif prov == "cloudflare":
                        text, actual_model = call_cloudflare_text(
                            entry.extra, entry.key, mod, messages, system_prompt=full_sys,
                            image_b64=img_b64, image_mime=img_mime,
                            temperature=temperature, max_tokens=max_tokens,
                            images=merged_imgs,
                        )
                    else:
                        text, actual_model = call_openrouter_text(
                            entry.key, mod, messages, system_prompt=full_sys,
                            image_b64=img_b64, image_mime=img_mime,
                            temperature=temperature, max_tokens=max_tokens,
                            images=merged_imgs,
                        )
                    KEY_POOL.mark_entry_success(prov, entry)
                    log.info("[AI] %s (%s)%s ok in %.2fs", prov, actual_model, " [vision]" if has_image else "", time.time() - t0)
                    return {
                        "text": text,
                        "provider": prov,
                        "model": actual_model,
                        "key_label": entry.label,
                        "attempts": attempts + [f"{entry.label}: OK"],
                    }
                except Exception as e:
                    sc = getattr(e, "status_code", None)
                    ra = getattr(e, "retry_after", KEY_COOLDOWN_SEC)
                    msg = str(e)
                    attempts.append(f"{entry.label} ({mod}): {msg[:80]}")
                    # When trying multiple vision models on the same key, try next model if 404/400 unsupported
                    if has_image and sc in (400, 404) and mod != models[-1]:
                        continue
                    KEY_POOL.mark_entry_error(prov, entry, msg, status_code=sc, cooldown_sec=ra)
                    break  # immediately rotate to next key/provider for fast chat
        return None

    for prov in order:
        hit = _try_provider(prov, skip_cooling=True)
        if hit:
            return hit

    for prov in order:
        hit = _try_provider(prov, skip_cooling=False)
        if hit:
            return hit

    raise RuntimeError(
        "AI service is temporarily unavailable — please check your API keys in Settings or try again shortly."
    )


def call_gemini_tts(api_key: str, model_id: str, voice_name: str, prompt_text: str) -> Tuple[bytes, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}},
        },
    }
    log.info("[TTS:Gemini] requesting voice=%s model=%s chars=%d", voice_name, model_id, len(prompt_text))
    r = requests.post(url, json=payload, timeout=35)
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or (r.text or "")[:180]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    for p in data.get("candidates", [{}])[0].get("content", {}).get("parts", []):
        inl = p.get("inlineData") or p.get("inline_data")
        if inl and inl.get("data"):
            audio_bytes = base64.b64decode(inl["data"])
            log.info("[TTS:Gemini] received voice=%s bytes=%d", voice_name, len(audio_bytes))
            return audio_bytes, inl.get("mimeType") or inl.get("mime_type") or "audio/L16;rate=24000"
    raise RuntimeError("No audio output returned")


async def synth_neural_chunk(
    text: str,
    voice_id: str,
    emotion_id: str,
    out_mp3: str,
    rate_override_pct: int = 0,
    pitch_override_hz: int = 0,
) -> str:
    """Strictly uses the exact requested Neural voice — never silently substitutes another voice."""
    if not HAS_EDGE:
        raise RuntimeError("Microsoft Neural engine is unavailable.")
    _, sn = _resolve_strict_voice(voice_id, "neural")

    emo = EMOTIONS_MAP.get(emotion_id or "neutral", EMOTIONS_MAP["neutral"])
    is_multi = "multilingual" in sn.lower()
    rate_pct = max(-50, min(80, emo["rate_pct"] + int(rate_override_pct or 0)))
    pitch_hz = 0 if is_multi else max(-40, min(40, emo["pitch_hz"] + int(pitch_override_hz or 0)))
    vol_pct = max(-40, min(40, emo["volume_pct"]))

    log.info("[TTS:Neural] voice=%s emotion=%s rate=%+d%% pitch=%+dHz chars=%d", sn, emotion_id, rate_pct, pitch_hz, len(text))
    last_err = None
    for attempt in range(3):
        try:
            if attempt == 0 and emo.get("ssml_style") and not is_multi:
                comm = edge_tts.Communicate(
                    text=text, voice=sn, rate=f"{rate_pct:+d}%", pitch=f"{pitch_hz:+d}Hz", volume=f"{vol_pct:+d}%",
                )
            elif attempt < 2:
                comm = edge_tts.Communicate(
                    text=text, voice=sn, rate=f"{rate_pct:+d}%", pitch=f"{pitch_hz:+d}Hz",
                )
            else:
                comm = edge_tts.Communicate(text=text, voice=sn)

            await asyncio.wait_for(comm.save(out_mp3), timeout=25)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 100:
                log.info("[TTS:Neural] ok voice=%s bytes=%d", sn, os.path.getsize(out_mp3))
                return sn
        except Exception as e:
            last_err = e
            await asyncio.sleep(0.3 * (attempt + 1))

    raise RuntimeError(f"Voice synthesis failed for '{sn}': {str(last_err)[:140]}")


# ================= RESILIENT VIDEO SCRIPT PARSER =================
def _extract_json_obj(raw: str) -> Optional[dict]:
    txt = (raw or "").strip()
    if not txt:
        return None
    candidates = [txt]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        candidates.insert(0, m.group(1))
    s, e = txt.find("{"), txt.rfind("}")
    if s != -1 and e > s:
        candidates.append(txt[s:e + 1])

    for cand in candidates:
        for variant in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                o = json.loads(variant)
                if isinstance(o, dict):
                    return o
            except Exception:
                pass
    return None


def _clean_spoken(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"```[\s\S]*?```", "", s)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = re.sub(r"\((?:pause|beat|sfx|music|hook|outro|intro|scene|visual|cut)[^)]*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:hook|script|voiceover|vo|title|seo title|description|hashtags|tags)\s*[:\-]\s*", "", s, flags=re.IGNORECASE | re.MULTILINE)
    s = re.sub(r"[*_#`]+", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _parse_labeled_sections(raw_text: str) -> Dict[str, str]:
    """Parse fallback text like 'Title: ... \\n Hook: ... \\n Script: ... \\n Description: ... \\n Tags: ...'."""
    sections: Dict[str, str] = {}
    label_re = re.compile(
        r"^\s*(?:\*{0,2}|#{1,3}\s*)(seo\s*title|title|hook|script|voiceover(?:\s*script)?|description|hashtags|tags)\s*(?:\*{0,2})\s*[:\-]\s*(.*)$",
        flags=re.IGNORECASE,
    )
    current_key = ""
    buf: List[str] = []

    def _flush():
        if current_key:
            sections[current_key] = "\n".join(buf).strip()

    for line in (raw_text or "").splitlines():
        m = label_re.match(line)
        if m:
            _flush()
            k = m.group(1).lower().strip()
            if "title" in k:
                current_key = "seo_title"
            elif "hook" in k:
                current_key = "hook"
            elif "script" in k or "voiceover" in k:
                current_key = "script"
            elif "desc" in k:
                current_key = "description"
            elif "hash" in k:
                current_key = "hashtags"
            elif "tag" in k:
                current_key = "tags"
            buf = [m.group(2).strip()] if m.group(2).strip() else []
        else:
            if current_key:
                buf.append(line)
    _flush()
    return sections


def _normalize_script_pack(raw_text: str, topic: str) -> Dict[str, Any]:
    parsed = _extract_json_obj(raw_text)
    if not parsed:
        labeled = _parse_labeled_sections(raw_text)
        if labeled.get("script") or labeled.get("seo_title"):
            parsed = labeled

    if parsed:
        script = _clean_spoken(str(parsed.get("script") or ""))
        hook = _clean_spoken(str(parsed.get("hook") or ""))
        if not script and hook:
            script = hook
        if script and not hook:
            hook = re.split(r"(?<=[।\.!\?])\s+", script)[0].strip()[:140]
        if hook and script and hook[:20].lower() not in script[:160].lower():
            script = f"{hook} {script}".strip()
        seo_title = re.sub(r"[*_#`\"']+", "", str(parsed.get("seo_title") or parsed.get("title") or topic)).strip()[:95]
        desc = str(parsed.get("description") or f"{topic} — Subscribe for more!").strip()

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
            if hs.lower() not in seen_h:
                seen_h.add(hs.lower())
                hashtags.append(hs)
        if "#shorts" not in seen_h:
            hashtags.insert(0, "#Shorts")

        raw_tags = parsed.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [x.strip() for x in re.split(r"[,\n]+", raw_tags)]
        tags, seen_t = [], set()
        for t in raw_tags:
            ts = str(t).strip().lstrip("#").strip("[]\"'")
            if ts and ts.lower() not in seen_t:
                seen_t.add(ts.lower())
                tags.append(ts)
        if not tags:
            slug = [w for w in re.findall(r"[A-Za-z0-9]+", topic) if len(w) > 2][:4]
            tags = list(dict.fromkeys(slug + ["youtube shorts", "hinglish shorts", "hindi facts"]))

        return {
            "hook": hook,
            "script": script,
            "seo_title": seo_title,
            "description": desc,
            "hashtags": hashtags[:10],
            "tags": tags[:20],
        }

    # Graceful plain-text fallback
    cleaned = _clean_spoken(raw_text)
    first = re.split(r"(?<=[।\.!\?\n])\s*", cleaned)[0].strip()[:140]
    slug = [w for w in re.findall(r"[A-Za-z0-9]+", topic) if len(w) > 2][:4]
    return {
        "hook": first,
        "script": cleaned,
        "seo_title": topic[:70],
        "description": f"{topic} — Subscribe for more quick facts & stories!",
        "hashtags": ["#Shorts", "#HindiFacts", "#ViralShorts", "#Trending"],
        "tags": list(dict.fromkeys(slug + ["youtube shorts", "hinglish shorts", "hindi facts"])),
    }


def _pcm_to_wav(raw_bytes: bytes, mime: str, out_wav: str):
    if "pcm" in (mime or "").lower() or "l16" in (mime or "").lower():
        rm = re.search(r"rate=(\d+)", mime or "")
        sr = int(rm.group(1)) if rm else 24000
        with wave.open(out_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(raw_bytes)
    else:
        with open(out_wav, "wb") as f:
            f.write(raw_bytes)


# ================= FASTAPI APP =================
app = FastAPI(title=APP_NAME)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class SignupReq(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginReq(BaseModel):
    email: str = ""
    username: str = ""
    password: str


class ChatReq(BaseModel):
    messages: List[Dict[str, str]]
    model: str = "auto"
    persona: str = "general"
    custom_system_prompt: str = ""
    image_b64: str = ""
    image_mime: str = "image/jpeg"
    images: List[Dict[str, str]] = []
    video_frames: List[Dict[str, str]] = []
    file_name: str = ""
    file_mime: str = ""
    file_text: str = ""
    file_b64: str = ""


class ScriptPackReq(BaseModel):
    topic: str
    duration_sec: int = 45
    language: str = "Hinglish (Devanagari + English)"
    niche: str = "Science & Facts"
    model: str = "auto"
    custom_system_prompt: str = ""


class TtsPlanReq(BaseModel):
    text: str
    provider: str = "neural"
    voice_id: str = DEFAULT_NEURAL_VOICE


class TtsChunkReq(BaseModel):
    text: str
    voice_id: str = DEFAULT_NEURAL_VOICE
    provider: str = "neural"
    emotion: str = "neutral"
    tts_model: str = "gemini-2.5-flash-preview-tts"
    rate_pct: int = 0
    pitch_hz: int = 0


class PreviewReq(BaseModel):
    voice_id: str = DEFAULT_NEURAL_VOICE
    provider: str = "neural"
    emotion: str = "neutral"
    text: str = ""


class EditorAiPlanReq(BaseModel):
    clips: List[Dict[str, Any]] = []
    total_duration: float = 0.0
    audio_duration: float = 0.0
    script_text: str = ""
    aspect_ratio: str = "9:16"
    preset: str = ""
    instruction: str = ""
    model: str = "auto"


@app.get("/", response_class=HTMLResponse)
def serve_index():
    p = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse(f"<h1>{APP_NAME} static files missing</h1>", status_code=500)


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(os.path.join(STATIC_DIR, "manifest.json"), media_type="application/manifest+json")


@app.get("/favicon.ico")
def serve_favicon():
    return FileResponse(os.path.join(STATIC_DIR, "icon.svg"), media_type="image/svg+xml")


class GoogleAuthReq(BaseModel):
    credential: str


def _verify_google_id_token(id_token_str: str, client_id: str) -> Dict[str, Any]:
    tok = (id_token_str or "").strip()
    if not tok:
        raise HTTPException(status_code=400, detail="Missing Google ID token.")
    if not client_id:
        raise HTTPException(status_code=503, detail="Google Sign-In is not configured on this server (missing GOOGLE_CLIENT_ID).")

    # Primary: official google-auth library if installed
    try:
        from google.oauth2 import id_token as google_id_token  # type: ignore
        from google.auth.transport import requests as google_requests  # type: ignore
        info = google_id_token.verify_oauth2_token(tok, google_requests.Request(), client_id)
        if not info.get("email"):
            raise ValueError("Missing email in Google token")
        return info
    except ImportError:
        pass
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid Google token: {str(e)[:120]}")

    # Lightweight zero-dep fallback: Google's tokeninfo endpoint
    try:
        r = requests.get(
            "https://oauth2.googleapis.com/tokeninfo",
            params={"id_token": tok},
            timeout=10,
        )
        data = _safe_json(r)
        if r.status_code != 200 or not data.get("email"):
            raise HTTPException(status_code=401, detail="Google token verification failed.")
        if data.get("aud") != client_id:
            raise HTTPException(status_code=401, detail="Google token audience mismatch.")
        iss = (data.get("iss") or "").strip()
        if iss not in ("accounts.google.com", "https://accounts.google.com"):
            raise HTTPException(status_code=401, detail="Invalid Google token issuer.")
        ev = str(data.get("email_verified", "")).lower()
        if ev not in ("true", "1"):
            raise HTTPException(status_code=401, detail="Google email is not verified.")
        exp = int(data.get("exp") or 0)
        if exp and exp < int(time.time()):
            raise HTTPException(status_code=401, detail="Google token has expired.")
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not verify Google sign-in: {str(e)[:120]}")


@app.get("/api/health")
def api_health():
    return {"ok": True, "ready": True, "app": APP_NAME, "has_ffmpeg": HAS_FFMPEG}


@app.get("/api/config")
def api_config():
    gcid = _get_google_client_id()
    sb_url, sb_key = _get_supabase_config()
    return {
        "app": APP_NAME,
        "google_client_id": gcid,
        "google_auth_enabled": bool(gcid),
        "supabase_logging_enabled": bool(sb_url and sb_key),
    }


# ---- AUTH ----
@app.post("/api/auth/google")
def api_auth_google(req: GoogleAuthReq):
    client_id = _get_google_client_id()
    info = _verify_google_id_token(req.credential, client_id)
    email = str(info.get("email") or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=401, detail="Google account returned an invalid email.")
    name = str(info.get("name") or email.split("@")[0]).strip()[:60]
    avatar_url = str(info.get("picture") or "").strip()[:320]
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    with _DB_LOCK:
        conn = get_db()
        try:
            existing = conn.execute("SELECT id, display_name, avatar_url FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE users SET display_name = ?, avatar_url = ? WHERE email = ?",
                    (name or existing["display_name"], avatar_url or existing["avatar_url"], email),
                )
            else:
                dummy_hash = generate_password_hash(secrets.token_urlsafe(32), method=HASH_METHOD)
                conn.execute(
                    "INSERT INTO users (email, password_hash, display_name, avatar_url, created_at) VALUES (?, ?, ?, ?, ?)",
                    (email, dummy_hash, name, avatar_url, now_iso),
                )
            conn.commit()
        finally:
            conn.close()

    is_owner = (email == OWNER_EMAIL)
    tok = create_auth_token(email, name, is_admin=is_owner, avatar_url=avatar_url)
    log.info("[Auth:Google] signed in %s (owner=%s)", email, is_owner)
    return {
        "token": tok,
        "user": {
            "email": email,
            "name": name,
            "avatar_url": avatar_url,
            "is_admin": is_owner,
            "is_owner": is_owner,
        },
    }


@app.post("/api/auth/signup")
def api_signup(req: SignupReq):
    email = (req.email or "").strip().lower()
    pwd = (req.password or "").strip()
    name = (req.name or "").strip() or email.split("@")[0]
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if email == ADMIN_USER:
        raise HTTPException(status_code=400, detail="This username is reserved.")
    if len(pwd) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    pw_hash = generate_password_hash(pwd, method=HASH_METHOD)
    with _DB_LOCK:
        conn = get_db()
        try:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                raise HTTPException(status_code=409, detail="An account with this email already exists. Please log in.")
            conn.execute(
                "INSERT INTO users (email, password_hash, display_name, avatar_url, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, pw_hash, name[:60], "", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
            )
            conn.commit()
        finally:
            conn.close()
    is_owner = (email == OWNER_EMAIL)
    tok = create_auth_token(email, name, is_admin=is_owner, avatar_url="")
    return {
        "token": tok,
        "user": {"email": email, "name": name[:60], "avatar_url": "", "is_admin": is_owner, "is_owner": is_owner},
    }


@app.post("/api/auth/login")
def api_login(req: LoginReq):
    ident = (req.email or req.username or "").strip().lower()
    pwd = (req.password or "").strip()
    if not ident or not pwd:
        raise HTTPException(status_code=400, detail="Please enter your email and password.")

    if ADMIN_PASSWORD and hmac.compare_digest(ident, ADMIN_USER.lower()) and hmac.compare_digest(pwd, ADMIN_PASSWORD):
        tok = create_auth_token(ADMIN_USER, "Admin", is_admin=True, avatar_url="")
        return {
            "token": tok,
            "user": {"email": ADMIN_USER, "name": "Admin", "avatar_url": "", "is_admin": True, "is_owner": False},
        }

    with _DB_LOCK:
        conn = get_db()
        try:
            row = conn.execute(
                "SELECT email, password_hash, display_name, avatar_url FROM users WHERE email = ?",
                (ident,),
            ).fetchone()
        finally:
            conn.close()

    if not row or not check_password_hash(row["password_hash"], pwd):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    em = row["email"]
    pic = row["avatar_url"] or ""
    is_owner = (em.lower() == OWNER_EMAIL)
    tok = create_auth_token(em, row["display_name"], is_admin=is_owner, avatar_url=pic)
    return {
        "token": tok,
        "user": {"email": em, "name": row["display_name"], "avatar_url": pic, "is_admin": is_owner, "is_owner": is_owner},
    }


@app.get("/api/auth/me")
def api_auth_me(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    return {"user": require_user(x_studio_token, authorization)}


# ---- OWNER-ONLY ADMIN ACTIVITY LOGS ----
@app.get("/api/admin/logs")
def api_admin_logs(
    user: str = "",
    action: str = "",
    limit: int = 200,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_owner(x_studio_token, authorization)
    rows, source = _fetch_activity_logs(user_filter=user, action_filter=action, limit=limit)
    # Build summary stats & filter lists from unfiltered recent logs if no filter was active
    all_rows, _ = (rows, source) if (not user and not action) else _fetch_activity_logs(limit=500)
    unique_users = sorted({r["user_email"] for r in all_rows if r.get("user_email")})
    unique_actions = sorted({r["action_type"] for r in all_rows if r.get("action_type")})
    chat_count = sum(1 for r in all_rows if str(r.get("action_type", "")).startswith("chat"))
    tts_count = sum(1 for r in all_rows if str(r.get("action_type", "")) == "tts")
    att_count = sum(1 for r in all_rows if r.get("has_attachment"))
    return {
        "source": source,
        "summary": {
            "total": len(all_rows),
            "filtered": len(rows),
            "chat_count": chat_count,
            "tts_count": tts_count,
            "attachment_count": att_count,
            "unique_users": len(unique_users),
        },
        "users": unique_users,
        "actions": unique_actions,
        "logs": rows,
    }


@app.get("/api/admin/export")
def api_admin_export(
    format: str = "csv",
    user: str = "",
    action: str = "",
    limit: int = 1000,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_owner(x_studio_token, authorization)
    rows, source = _fetch_activity_logs(user_filter=user, action_filter=action, limit=limit)
    fmt = (format or "csv").strip().lower()
    ts_tag = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    if fmt == "json":
        payload = json.dumps({"source": source, "exported_at": _now_ist(), "count": len(rows), "logs": rows}, indent=2, ensure_ascii=False)
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="kaushik_ai_studio_logs_{ts_tag}.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "user_email", "action_type", "model_used", "has_attachment", "prompt_text", "response_text"])
    for r in rows:
        writer.writerow([
            r.get("timestamp", ""),
            r.get("user_email", ""),
            r.get("action_type", ""),
            r.get("model_used", ""),
            "true" if r.get("has_attachment") else "false",
            r.get("prompt_text", ""),
            r.get("response_text", ""),
        ])
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="kaushik_ai_studio_logs_{ts_tag}.csv"'},
    )


# ---- BOOTSTRAP & SETTINGS STATUS ----
@app.get("/api/bootstrap")
def api_bootstrap(
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    ks = KEY_POOL.snapshot()
    ukeys = extract_user_keys(request)
    has_ai = bool(
        ks["gemini_total"] or ks["cloudflare_total"] or ks["openrouter_total"]
        or ukeys["gemini"] or ukeys["cloudflare"] or ukeys["openrouter"]
    )
    return {
        "app": APP_NAME,
        "user": user,
        "voices": {
            "neural": NEURAL_VOICES_META,
            "gemini": GEMINI_VOICE_ENTRIES,
            "total": len(NEURAL_VOICES_META) + len(GEMINI_VOICE_ENTRIES),
        },
        "emotions": EMOTIONS,
        "personas": PERSONAS,
        "models": CHAT_MODELS,
        "status": {
            "connected": True,
            "has_ffmpeg": HAS_FFMPEG,
            "has_neural": HAS_EDGE,
            "has_ai": has_ai,
            "has_pdf": HAS_PYPDF,
        },
    }


@app.get("/api/settings/status")
def api_settings_status(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    ks = KEY_POOL.snapshot()
    vm = psutil.virtual_memory()
    return {
        "keys": ks,
        "has_ffmpeg": HAS_FFMPEG,
        "ram_used_mb": round(vm.used / (1024 * 1024)),
        "ram_total_mb": round(vm.total / (1024 * 1024)),
        "preview_cache": _preview_cache_stats(),
    }


@app.post("/api/settings/reset-cooldowns")
def api_reset_cooldowns(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    KEY_POOL.reset_cooldowns()
    return {"ok": True, "keys": KEY_POOL.snapshot()}


# ---- MULTIMODAL FILE & VIDEO EXTRACTION ----
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")


def _extract_pdf_text(raw: bytes) -> str:
    if not HAS_PYPDF:
        raise ValueError("PDF reader is not available on server.")
    reader = PdfReader(io.BytesIO(raw))
    pages = [(p.extract_text() or "").strip() for p in reader.pages[:40]]
    return "\n\n".join([t for t in pages if t]).strip()


def _extract_docx_text(raw: bytes) -> str:
    """Extract clean text from .docx using stdlib zipfile + XML (0 extra RAM/deps)."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        parts = []
        target_names = [n for n in zf.namelist() if n == "word/document.xml" or n.startswith("word/header") or n.startswith("word/footer")]
        if not target_names:
            return ""
        # Read document.xml first, then headers/footers if any
        target_names.sort(key=lambda x: (0 if x == "word/document.xml" else 1, x))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for name in target_names:
            if not name.endswith(".xml"):
                continue
            try:
                root = ET.fromstring(zf.read(name))
            except Exception:
                continue
            for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
                texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
                line = "".join(texts).strip()
                if line:
                    parts.append(line)
        return "\n".join(parts).strip()


def _extract_document_text(fname: str, raw: bytes) -> str:
    low = (fname or "").lower()
    if low.endswith(".pdf"):
        return _extract_pdf_text(raw)
    if low.endswith(".docx"):
        return _extract_docx_text(raw)
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="ignore").strip()


def _extract_video_frames_ffmpeg(video_bytes: bytes, ext: str = ".mp4", max_frames: int = 4) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Extract up to 4 resized JPEG keyframes + metadata using bundled ffmpeg (safe for 512MB RAM)."""
    if not HAS_FFMPEG or not FFMPEG_EXE:
        raise RuntimeError("Video frame extractor (ffmpeg) is unavailable on server.")
    safe_ext = ext if ext in VIDEO_EXTS else ".mp4"
    meta: Dict[str, Any] = {"duration_sec": 0.0, "resolution": "", "size_kb": round(len(video_bytes) / 1024, 1)}
    frames: List[Dict[str, str]] = []
    with tempfile.TemporaryDirectory() as td:
        in_path = os.path.join(td, f"input{safe_ext}")
        with open(in_path, "wb") as f:
            f.write(video_bytes)

        # Probe metadata via ffmpeg -i stderr
        probe = subprocess.run([FFMPEG_EXE, "-i", in_path], capture_output=True, text=True, timeout=15)
        stderr = probe.stderr or ""
        m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m_dur:
            hrs, mins, secs = int(m_dur.group(1)), int(m_dur.group(2)), float(m_dur.group(3))
            meta["duration_sec"] = round(hrs * 3600 + mins * 60 + secs, 2)
        m_res = re.search(r"Video:.*?(\d{2,5}x\d{2,5})", stderr)
        if m_res:
            meta["resolution"] = m_res.group(1)

        dur = meta["duration_sec"] or 4.0
        n = max(1, min(max_frames, 4))
        if dur <= 1.2:
            timestamps = [0.0]
        else:
            timestamps = [round((dur * (i + 0.5)) / n, 2) for i in range(n)]

        for idx, ts in enumerate(timestamps):
            out_jpg = os.path.join(td, f"frame_{idx}.jpg")
            cmd = [
                FFMPEG_EXE, "-y",
                "-ss", str(ts),
                "-i", in_path,
                "-frames:v", "1",
                "-vf", "scale='min(768,iw)':-2",
                "-q:v", "6",
                out_jpg,
            ]
            subprocess.run(cmd, capture_output=True, timeout=20)
            if os.path.isfile(out_jpg) and os.path.getsize(out_jpg) > 200:
                with open(out_jpg, "rb") as jf:
                    b64 = base64.b64encode(jf.read()).decode("ascii")
                frames.append({
                    "b64": b64,
                    "mime": "image/jpeg",
                    "timestamp_sec": ts,
                    "dataUrl": f"data:image/jpeg;base64,{b64}",
                })

        if not frames:
            raise RuntimeError("Could not extract any frames from this video file.")
    return frames, meta


@app.post("/api/file/extract")
async def api_file_extract(
    file: UploadFile = File(...),
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    fname = (file.filename or "file.txt")[:140]
    low = fname.lower()
    raw = await file.read()

    if low.endswith(VIDEO_EXTS) or (file.content_type or "").startswith("video/"):
        if len(raw) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Video too large (max 25 MB on Render Free tier).")
        ext = os.path.splitext(low)[1] or ".mp4"
        try:
            frames, meta = await asyncio.to_thread(_extract_video_frames_ffmpeg, raw, ext, 4)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not analyze video: {str(e)[:140]}")
        summary = (
            f"Video file: {fname} | Duration: {meta['duration_sec']}s | "
            f"Resolution: {meta['resolution'] or 'unknown'} | "
            f"Extracted {len(frames)} key frames ({', '.join(str(fr['timestamp_sec']) + 's' for fr in frames)})."
        )
        log.info("[File:Video] %s -> %d frames, dur=%.2fs", fname, len(frames), meta["duration_sec"])
        return {
            "kind": "video",
            "file_name": fname,
            "frames": frames,
            "meta": meta,
            "text": summary,
            "chars": len(summary),
        }

    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 10 MB).")

    try:
        text = await asyncio.to_thread(_extract_document_text, fname, raw)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read file: {str(e)[:140]}")

    if len(text) > 35000:
        text = text[:35000] + "\n...(truncated for length)"
    return {"kind": "document", "file_name": fname, "text": text, "chars": len(text)}


# ---- AI CHAT ----
@app.post("/api/chat")
async def api_chat(
    req: ChatReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    has_any_media = bool(req.image_b64 or req.images or req.video_frames or req.file_b64 or req.file_text)
    if not req.messages and not has_any_media:
        raise HTTPException(status_code=400, detail="Please type a message.")

    msgs = [dict(m) for m in (req.messages or []) if (m.get("content") or "").strip()][-24:]
    if not msgs:
        msgs = [{"role": "user", "content": "Please analyze the attached item."}]

    # Collect & validate all vision images (single photo, multi-image array, and/or video keyframes)
    vision_images: List[Tuple[str, str]] = []
    if req.image_b64:
        b64_n, mm_n = _normalize_image_input(req.image_b64, req.image_mime or "image/jpeg")
        if b64_n:
            est_bytes = (len(b64_n) * 3) // 4
            if est_bytes > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=400, detail="Image is too large (max 10 MB). Please choose a smaller photo.")
            try:
                base64.b64decode(b64_n, validate=True)
            except Exception:
                raise HTTPException(status_code=400, detail="Uploaded image data looks corrupted. Please re-upload a valid JPEG, PNG, WEBP, or GIF.")
            vision_images.append((b64_n, mm_n))
    for item in (req.images or []) + (req.video_frames or []):
        if isinstance(item, dict):
            b = item.get("b64") or item.get("dataUrl") or item.get("data") or ""
            mm = item.get("mime") or "image/jpeg"
            if b:
                b64_n, mm_n = _normalize_image_input(b, mm)
                est_bytes = (len(b64_n) * 3) // 4
                if est_bytes > MAX_IMAGE_BYTES:
                    raise HTTPException(status_code=400, detail="An attached image is too large (max 10 MB).")
                vision_images.append((b64_n, mm_n))

    extra_file_text = (req.file_text or "").strip()
    fname = (req.file_name or "attached file").strip()

    # Optional direct base64 file/document/video upload inside /api/chat JSON
    if req.file_b64 and not extra_file_text:
        raw_in = (req.file_b64 or "").strip()
        explicit_mime = (req.file_mime or "").strip().lower()
        if raw_in.startswith("data:"):
            m_du = re.match(r"^data:([^;,]+);base64,(.*)$", raw_in, flags=re.DOTALL | re.IGNORECASE)
            if m_du:
                explicit_mime = m_du.group(1).strip().lower() or explicit_mime
                raw_in = m_du.group(2).strip()
        raw_b64 = re.sub(r"\s+", "", raw_in)
        try:
            raw_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception:
            raise HTTPException(status_code=400, detail=f"Could not read '{fname}' — file data is corrupted.")
        low_name = fname.lower()
        if low_name.endswith((".jpg", ".jpeg", ".png", ".webp", ".gif")) or explicit_mime.startswith("image/"):
            if len(raw_bytes) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=400, detail=f"Image '{fname}' is too large (max 10 MB).")
            img_mm = _detect_image_mime_from_bytes(raw_bytes, explicit_mime or "image/jpeg")
            vision_images.append((raw_b64, img_mm))
        elif low_name.endswith(VIDEO_EXTS) or explicit_mime.startswith("video/"):
            if len(raw_bytes) > 25 * 1024 * 1024:
                raise HTTPException(status_code=400, detail=f"Video '{fname}' is too large (max 25 MB).")
            try:
                ext = os.path.splitext(low_name)[1] or ".mp4"
                frames, meta = await asyncio.to_thread(_extract_video_frames_ffmpeg, raw_bytes, ext, 4)
                for fr in frames:
                    vision_images.append((fr["b64"], fr["mime"]))
                extra_file_text = (
                    f"Video file: {fname} | Duration: {meta['duration_sec']}s | "
                    f"Resolution: {meta['resolution'] or 'unknown'} | "
                    f"Extracted {len(frames)} key frames for visual analysis."
                )
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Could not process video '{fname}': {str(e)[:120]}")
        else:
            if len(raw_bytes) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=400, detail=f"File '{fname}' is too large (max 10 MB).")
            try:
                extra_file_text = await asyncio.to_thread(_extract_document_text, fname, raw_bytes)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Could not extract text from '{fname}': {str(e)[:120]}")

    if extra_file_text:
        msgs[-1]["content"] = (
            f"{msgs[-1]['content']}\n\n--- Attached File: {fname} ---\n{extra_file_text[:28000]}\n--- End File ---"
        )

    persona_obj = PERSONAS_MAP.get(req.persona or "general", PERSONAS_MAP["general"])
    sys_prompt = _build_full_system_prompt(persona_obj["prompt"], req.custom_system_prompt)
    ukeys = extract_user_keys(request)
    try:
        res = await asyncio.to_thread(
            route_ai_text,
            msgs,
            sys_prompt,
            req.model,
            ukeys,
            req.image_b64,
            req.image_mime,
            0.7,
            4096,
            False,
            vision_images,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    merged_count = len(_merge_vision_images(req.image_b64, req.image_mime, vision_images))
    if req.video_frames or (req.file_name or "").lower().endswith(VIDEO_EXTS):
        act_type = "chat_video"
    elif merged_count > 0:
        act_type = "chat_vision"
    elif extra_file_text:
        act_type = "chat_file"
    else:
        act_type = "chat"
    raw_user_prompt = (req.messages[-1].get("content") if req.messages else "") or msgs[-1]["content"]
    if extra_file_text and fname:
        raw_user_prompt = f"{raw_user_prompt}\n[Attachment: {fname}]"
    log_activity_async(
        user_email=(user or {}).get("email", "anonymous"),
        action_type=act_type,
        model_used=res["model"],
        prompt_text=raw_user_prompt,
        response_text=res["text"],
        has_attachment=has_any_media,
    )

    return {
        "reply": res["text"],
        "model": res["model"],
        "provider": res["provider"],
        "vision_frames": merged_count,
    }


# ---- VIDEO SCRIPT PACK ----
@app.post("/api/script/generate")
async def api_script_generate(
    req: ScriptPackReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    topic = (req.topic or "").strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please enter a video topic.")

    dur = max(20, min(120, int(req.duration_sec or 45)))
    target_words = max(55, int(round((dur / 60.0) * 145)))

    role_p = (
        f"{PERSONAS_MAP['script_writer']['prompt']}\n"
        f"{(req.custom_system_prompt or '').strip()}\n\n"
        "Return ONLY a valid JSON object (no markdown fences, no extra prose) with EXACT keys:\n"
        "{\n"
        '  "seo_title": "Catchy curiosity-driven title under 70 characters",\n'
        '  "hook": "Scroll-stopping first 3-second hook line",\n'
        f'  "script": "Complete ~{dur}-second spoken voiceover script ({target_words-15} to {target_words+15} words). Start directly with the hook. Clean TTS-ready punctuation only—NO emojis, NO brackets, NO stage notes, NO timestamps.",\n'
        '  "description": "2-3 punchy SEO description lines with a brief CTA",\n'
        '  "hashtags": ["#Shorts", "...5 to 8 relevant hashtags"],\n'
        '  "tags": ["12 to 18 comma-ready YouTube search tags without #"]\n'
        "}"
    )
    sys_prompt = _build_full_system_prompt(role_p)
    user_prompt = (
        f"Topic: {topic}\n"
        f"Niche: {req.niche}\n"
        f"Language & Style: {req.language}\n"
        f"Target Duration: {dur} seconds (~{target_words} spoken words)\n\n"
        "Generate the complete viral video script pack as JSON."
    )

    ukeys = extract_user_keys(request)
    try:
        res = await asyncio.to_thread(
            route_ai_text,
            [{"role": "user", "content": user_prompt}],
            sys_prompt,
            req.model,
            ukeys,
            "",
            "image/jpeg",
            0.8,
            2048,
            True,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    pack = _normalize_script_pack(res["text"], topic)
    words = len(pack["script"].split()) if pack["script"] else 0
    return {
        "pack": pack,
        "word_count": words,
        "est_seconds": int(round((words / 145.0) * 60)),
        "model": res["model"],
        "provider": res["provider"],
    }


# ---- AI MAGIC EDIT COPILOT PLANNER ----
@app.post("/api/editor/ai-plan")
async def api_editor_ai_plan(
    req: EditorAiPlanReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    total_dur = max(1.0, float(req.total_duration or req.audio_duration or 12.0))
    clip_summary = [
        {
            "index": i,
            "type": c.get("type", "image"),
            "duration": round(float(c.get("duration", 3.0)), 2),
            "name": str(c.get("name", f"Clip {i + 1}"))[:40],
        }
        for i, c in enumerate((req.clips or [])[:20])
    ]

    role_p = (
        "You are an expert short-form video editor (InShot / CapCut / Reels style). "
        "Return ONLY a valid JSON object (no markdown fences, no commentary) describing edits to apply:\n"
        "{\n"
        '  "summary": "Short friendly explanation of edits applied",\n'
        '  "aspect_ratio": "9:16 | 16:9 | 1:1 | 4:5 | keep",\n'
        '  "filter": { "preset": "none|vivid|cinematic|warm|cool|bw|vintage", "brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "grayscale": 0, "sepia": 0 },\n'
        '  "effect": "none | vignette | flash | shake | zoom_pulse",\n'
        '  "clip_updates": [ { "index": 0, "animation": "none|zoom_in|zoom_out|pan_left|pan_right|fade_in|fade_out", "transition": "cut|crossfade|slide", "duration": null } ],\n'
        '  "captions": [ { "text": "Short punchy caption (3-7 words)", "start": 0.0, "end": 2.5, "animation": "pop|fade|slide_up|slide_left|typewriter", "color": "#FFFFFF", "bg": "#111111CC", "y": 0.78 } ]\n'
        "}\n"
        "Rules:\n"
        "- Keep caption timings inside 0 .. total_duration without overlapping excessively.\n"
        "- If script_text is given, split it naturally into punchy Hinglish/Hindi captions across the timeline.\n"
        "- Prefer bold pop captions and subtle Ken Burns zoom_in/zoom_out for Viral Shorts.\n"
    )
    sys_prompt = _build_full_system_prompt(role_p)
    user_p = json.dumps(
        {
            "preset": req.preset,
            "instruction": req.instruction or req.preset or "Make this look like a viral YouTube Short",
            "aspect_ratio": req.aspect_ratio,
            "total_duration": round(total_dur, 2),
            "audio_duration": round(float(req.audio_duration or 0.0), 2),
            "clips": clip_summary,
            "script_text": (req.script_text or "")[:1800],
        },
        ensure_ascii=False,
    )

    ukeys = extract_user_keys(request)
    try:
        res = await asyncio.to_thread(
            route_ai_text,
            [{"role": "user", "content": user_p}],
            sys_prompt,
            req.model,
            ukeys,
            "",
            "image/jpeg",
            0.7,
            1800,
            True,
        )
        plan = _extract_json_obj(res["text"])
        if not plan:
            raise RuntimeError("Could not parse AI edit plan JSON")
        return {"plan": plan, "provider": res["provider"], "model": res["model"]}
    except Exception as e:
        # Resilient deterministic fallback plan so AI Magic Edit always feels reliable
        log.warning("Editor AI plan fallback triggered: %s", str(e)[:120])
        preset_l = (req.preset or req.instruction or "").lower()
        is_cine = "cinematic" in preset_l
        is_fast = "beat" in preset_l or "fast" in preset_l
        captions: List[Dict[str, Any]] = []
        if (req.script_text or "").strip():
            words = req.script_text.strip().split()
            chunk_sz = 4 if is_fast else 5
            groups = [" ".join(words[i:i + chunk_sz]) for i in range(0, len(words), chunk_sz)][:18]
            seg = total_dur / max(1, len(groups))
            for i, g in enumerate(groups):
                captions.append({
                    "text": g,
                    "start": round(i * seg, 2),
                    "end": round(min(total_dur, (i + 1) * seg), 2),
                    "animation": "fade" if is_cine else "pop",
                    "color": "#FFFFFF",
                    "bg": "#000000B0",
                    "y": 0.78,
                })
        anims = ["zoom_in", "pan_right", "zoom_out", "pan_left"]
        clip_updates = [
            {
                "index": i,
                "animation": anims[i % len(anims)],
                "transition": "crossfade" if is_cine else ("slide" if is_fast else "crossfade"),
                "duration": round(max(1.2, float(c.get("duration", 3.0)) * (0.65 if is_fast else 1.0)), 2) if c.get("type") == "image" and is_fast else None,
            }
            for i, c in enumerate(clip_summary)
        ]
        fallback_plan = {
            "summary": f"Applied smart {req.preset or 'auto-edit'} layout locally (AI keys unavailable/rate-limited).",
            "aspect_ratio": "9:16" if "short" in preset_l or "viral" in preset_l else "keep",
            "filter": {
                "preset": "cinematic" if is_cine else "vivid",
                "brightness": 0.98 if is_cine else 1.04,
                "contrast": 1.15 if is_cine else 1.08,
                "saturation": 0.92 if is_cine else 1.16,
                "grayscale": 0,
                "sepia": 0.12 if is_cine else 0,
            },
            "effect": "vignette" if is_cine else ("zoom_pulse" if is_fast else "none"),
            "clip_updates": clip_updates,
            "captions": captions,
        }
        return {"plan": fallback_plan, "provider": "local_smart_fallback", "model": "rule-based"}


# ---- TTS CHUNKING, PREVIEW & STRICT VOICE SYNTHESIS ----
@app.post("/api/tts/plan")
def api_tts_plan(
    req: TtsPlanReq,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    prov = (req.provider or "neural").lower()
    if req.voice_id:
        prov, resolved = _resolve_strict_voice(req.voice_id, prov)
        log.info("[TTS:Plan] provider=%s voice=%s chars=%d", prov, resolved, len(req.text or ""))
    max_len = 500 if prov == "gemini" else 210
    chunks = split_text_smart(req.text, max_len=max_len)
    return {"chunks": chunks, "total": len(chunks), "provider": prov}


# ================= SERVER-SIDE VOICE PREVIEW CACHE (ZERO-QUOTA REPLAY) =================
_PREVIEW_CACHE_LOCK = threading.Lock()


def _preview_cache_key(provider: str, voice_id: str, emotion_id: str, sample_text: str) -> str:
    raw = f"{(provider or 'neural').lower()}::{voice_id}::{emotion_id or 'neutral'}::{(sample_text or '').strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _cleanup_preview_cache():
    """Keep /tmp/tts_preview_cache safely within file count & byte caps for 512MB Render Free tier."""
    try:
        entries = []
        total = 0
        for name in os.listdir(PREVIEW_CACHE_DIR):
            if not (name.endswith(".mp3") or name.endswith(".wav")):
                continue
            path = os.path.join(PREVIEW_CACHE_DIR, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, path))
            total += st.st_size
        if len(entries) <= PREVIEW_CACHE_MAX_FILES and total <= PREVIEW_CACHE_MAX_BYTES:
            return
        entries.sort(key=lambda x: x[0])  # oldest first (LRU)
        count = len(entries)
        for _mtime, sz, path in entries:
            if count <= PREVIEW_CACHE_MAX_FILES and total <= PREVIEW_CACHE_MAX_BYTES:
                break
            try:
                os.remove(path)
                count -= 1
                total -= sz
            except OSError:
                pass
    except Exception as e:
        log.warning("Preview cache cleanup warning: %s", str(e)[:100])


def _get_cached_preview(cache_key: str) -> Optional[Tuple[bytes, str]]:
    with _PREVIEW_CACHE_LOCK:
        for ext, mime in ((".mp3", "audio/mpeg"), (".wav", "audio/wav")):
            path = os.path.join(PREVIEW_CACHE_DIR, f"{cache_key}{ext}")
            if os.path.isfile(path):
                try:
                    data = open(path, "rb").read()
                    if len(data) > 128:
                        try:
                            os.utime(path, None)  # bump LRU mtime
                        except OSError:
                            pass
                        return data, mime
                except OSError:
                    continue
    return None


def _save_cached_preview(cache_key: str, data: bytes, ext: str):
    if not data or len(data) <= 128:
        return
    ext = ".mp3" if ext == ".mp3" else ".wav"
    dest = os.path.join(PREVIEW_CACHE_DIR, f"{cache_key}{ext}")
    tmp_path = f"{dest}.tmp.{os.getpid()}.{threading.get_ident()}"
    with _PREVIEW_CACHE_LOCK:
        try:
            os.makedirs(PREVIEW_CACHE_DIR, exist_ok=True)
            with open(tmp_path, "wb") as f:
                f.write(data)
            os.replace(tmp_path, dest)
            _cleanup_preview_cache()
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            log.warning("Preview cache save warning: %s", str(e)[:100])


def _preview_cache_stats() -> Dict[str, Any]:
    files = 0
    total = 0
    try:
        for name in os.listdir(PREVIEW_CACHE_DIR):
            if not (name.endswith(".mp3") or name.endswith(".wav")):
                continue
            try:
                total += os.path.getsize(os.path.join(PREVIEW_CACHE_DIR, name))
                files += 1
            except OSError:
                pass
    except OSError:
        pass
    return {"files": files, "size_kb": round(total / 1024, 1)}


@app.post("/api/voice/preview")
async def api_voice_preview(
    req: PreviewReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    prov, vid = _resolve_strict_voice(req.voice_id, req.provider)
    emo_id = req.emotion or "neutral"
    emo = EMOTIONS_MAP.get(emo_id, EMOTIONS_MAP["neutral"])

    sample_text = (req.text or "").strip()[:140]
    if not sample_text:
        if prov == "gemini":
            sample_text = "नमस्ते! Hello, I am ready to narrate your script."
        else:
            meta = next((v for v in NEURAL_VOICES_META if v["id"] == vid), None)
            sample_text = meta["sample_text"] if meta else "Hello! I am ready to bring your script to life."

    cache_key = _preview_cache_key(prov, vid, emo_id, sample_text)
    cached = await asyncio.to_thread(_get_cached_preview, cache_key)
    if cached:
        c_bytes, c_mime = cached
        log.info("[TTS:Preview:HIT] provider=%s voice=%s emotion=%s bytes=%d", prov, vid, emo_id, len(c_bytes))
        return Response(
            content=c_bytes,
            media_type=c_mime,
            headers={
                "X-Voice-Used": vid,
                "X-Preview-Cache": "HIT",
                "Cache-Control": "public, max-age=86400",
            },
        )

    log.info("[TTS:Preview:MISS] provider=%s voice=%s emotion=%s", prov, vid, emo_id)

    with tempfile.TemporaryDirectory() as td:
        if prov == "gemini":
            ukeys = extract_user_keys(request)
            cands = KEY_POOL.get_candidates("gemini", user_keys=ukeys["gemini"], skip_cooling=True)
            if not cands:
                cands = KEY_POOL.get_candidates("gemini", user_keys=ukeys["gemini"], skip_cooling=False)
            if not cands:
                raise HTTPException(status_code=400, detail="Please add a Gemini key in Settings to preview Gemini voices.")
            prompt = f"Speak in this style: {emo['gemini_prompt']}. Read only:\n\n{sample_text}"
            raw_bytes, mime = None, ""
            for entry in cands:
                try:
                    raw_bytes, mime = await asyncio.to_thread(
                        call_gemini_tts, entry.key, "gemini-2.5-flash-preview-tts", vid, prompt
                    )
                    KEY_POOL.mark_entry_success("gemini", entry)
                    break
                except Exception as e:
                    sc = getattr(e, "status_code", None)
                    ra = getattr(e, "retry_after", KEY_COOLDOWN_SEC)
                    KEY_POOL.mark_entry_error("gemini", entry, str(e), status_code=sc, cooldown_sec=ra)
            if raw_bytes is None:
                raise HTTPException(status_code=429, detail="Preview unavailable — all Gemini keys rate-limited or invalid.")
            wav_p = os.path.join(td, "prev.wav")
            _pcm_to_wav(raw_bytes, mime, wav_p)
            mp3_p = os.path.join(td, "prev.mp3")
            if HAS_FFMPEG:
                ffmpeg_convert_and_master(wav_p, mp3_p, output_format="mp3")
                with open(mp3_p, "rb") as f:
                    audio_bytes = f.read()
                await asyncio.to_thread(_save_cached_preview, cache_key, audio_bytes, ".mp3")
                return Response(
                    content=audio_bytes,
                    media_type="audio/mpeg",
                    headers={
                        "X-Voice-Used": vid,
                        "X-Preview-Cache": "MISS",
                        "Cache-Control": "public, max-age=86400",
                    },
                )
            with open(wav_p, "rb") as f:
                audio_bytes = f.read()
            await asyncio.to_thread(_save_cached_preview, cache_key, audio_bytes, ".wav")
            return Response(
                content=audio_bytes,
                media_type="audio/wav",
                headers={
                    "X-Voice-Used": vid,
                    "X-Preview-Cache": "MISS",
                    "Cache-Control": "public, max-age=86400",
                },
            )
        else:
            out_mp3 = os.path.join(td, "prev.mp3")
            used_voice = await synth_neural_chunk(sample_text, vid, emo_id, out_mp3)
            with open(out_mp3, "rb") as f:
                audio_bytes = f.read()
            await asyncio.to_thread(_save_cached_preview, cache_key, audio_bytes, ".mp3")
            return Response(
                content=audio_bytes,
                media_type="audio/mpeg",
                headers={
                    "X-Voice-Used": used_voice,
                    "X-Preview-Cache": "MISS",
                    "Cache-Control": "public, max-age=86400",
                },
            )


@app.post("/api/tts")
@app.post("/api/tts/chunk")
async def api_tts_chunk(
    req: TtsChunkReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Chunk text cannot be empty.")
    vid_in = (req.voice_id or "").strip() or DEFAULT_NEURAL_VOICE
    prov_in = (req.provider or "neural").strip().lower() or "neural"
    prov, vid = _resolve_strict_voice(vid_in, prov_in)
    emo_id = req.emotion or "neutral"
    emo = EMOTIONS_MAP.get(emo_id, EMOTIONS_MAP["neutral"])
    log.info("[TTS:Chunk] provider=%s voice=%s emotion=%s chars=%d", prov, vid, emo_id, len(text))

    with tempfile.TemporaryDirectory() as td:
        if prov == "gemini":
            ukeys = extract_user_keys(request)
            cands = KEY_POOL.get_candidates("gemini", user_keys=ukeys["gemini"], skip_cooling=False)
            if not cands:
                raise HTTPException(status_code=400, detail="No Gemini key configured. Add one in Settings or switch to a Microsoft Neural voice.")
            prompt = f"Speak in this style: {emo['gemini_prompt']}. Read ONLY this text verbatim:\n\n{text}"
            raw_bytes, mime = None, ""
            for entry in cands:
                try:
                    raw_bytes, mime = await asyncio.to_thread(
                        call_gemini_tts, entry.key, req.tts_model or "gemini-2.5-flash-preview-tts", vid, prompt
                    )
                    KEY_POOL.mark_entry_success("gemini", entry)
                    break
                except Exception as e:
                    sc = getattr(e, "status_code", None)
                    ra = getattr(e, "retry_after", KEY_COOLDOWN_SEC)
                    KEY_POOL.mark_entry_error("gemini", entry, str(e), status_code=sc, cooldown_sec=ra)
            if raw_bytes is None:
                raise HTTPException(status_code=429, detail="All Gemini voice keys failed or reached rate limits. Try again shortly or use a Neural voice.")
            wav_p = os.path.join(td, "chunk.wav")
            _pcm_to_wav(raw_bytes, mime, wav_p)
            with open(wav_p, "rb") as f:
                audio_bytes = f.read()
            log_activity_async(
                user_email=(user or {}).get("email", "anonymous"),
                action_type="tts",
                model_used=f"gemini:{vid}",
                prompt_text=text,
                response_text=f"Generated Gemini TTS audio (voice={vid}, emotion={emo_id}, {len(audio_bytes)} bytes)",
                has_attachment=False,
            )
            return Response(content=audio_bytes, media_type="audio/wav", headers={"X-Voice-Used": vid})
        else:
            mp3_p = os.path.join(td, "chunk.mp3")
            used_voice = await synth_neural_chunk(
                text=text,
                voice_id=vid,
                emotion_id=emo_id,
                out_mp3=mp3_p,
                rate_override_pct=req.rate_pct,
                pitch_override_hz=req.pitch_hz,
            )
            with open(mp3_p, "rb") as f:
                audio_bytes = f.read()
            log_activity_async(
                user_email=(user or {}).get("email", "anonymous"),
                action_type="tts",
                model_used=f"neural:{used_voice}",
                prompt_text=text,
                response_text=f"Generated Neural TTS audio (voice={used_voice}, emotion={emo_id}, {len(audio_bytes)} bytes)",
                has_attachment=False,
            )
            return Response(content=audio_bytes, media_type="audio/mpeg", headers={"X-Voice-Used": used_voice})


@app.post("/api/tts/merge")
async def api_tts_merge(
    files: List[UploadFile] = File(...),
    mastering: str = Form("{}"),
    output_format: str = Form("mp3"),
    voice_id: str = Form(""),
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    if not files:
        raise HTTPException(status_code=400, detail="No audio chunks uploaded.")
    m = json.loads(mastering or "{}")
    pause_sec = float(m.get("pause_sec", 0.25))
    remove_silence = bool(m.get("remove_silence", False))
    fmt = "wav" if (output_format or "mp3").lower() == "wav" else "mp3"
    log.info("[TTS:Merge] voice=%s chunks=%d fmt=%s", voice_id or "unspecified", len(files), fmt)

    with tempfile.TemporaryDirectory() as td:
        saved: List[str] = []
        for idx, uf in enumerate(files):
            ext = os.path.splitext(uf.filename or "")[1].lower() or ".mp3"
            cp = os.path.join(td, f"in_{idx}{ext}")
            with open(cp, "wb") as f:
                f.write(await uf.read())
            saved.append(cp)

        merged_wav = os.path.join(td, "merged.wav")
        if HAS_FFMPEG and ffmpeg_concat_chunks(saved, merged_wav, pause_sec=pause_sec):
            src_for_master = merged_wav
        else:
            src_for_master = saved[0]

        out_path = os.path.join(td, f"final.{fmt}")
        dur = await asyncio.to_thread(
            ffmpeg_convert_and_master,
            src_for_master,
            out_path,
            fmt,
            None,
            None,
            m,
            remove_silence,
            True,
        )
        with open(out_path, "rb") as f:
            data = f.read()
        mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
        return Response(
            content=data,
            media_type=mime,
            headers={
                "X-Audio-Duration": f"{dur:.2f}",
                "X-Voice-Used": voice_id or "",
                "Cache-Control": "no-store",
            },
        )


# ---- AUDIO EDITOR & STUDIO MASTERING ----
def _parse_opt_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("null", "none", "nan"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except Exception:
        return None


@app.post("/api/audio/process")
async def api_audio_process(
    file: UploadFile = File(...),
    start_sec: Optional[str] = Form(None),
    end_sec: Optional[str] = Form(None),
    remove_silence: str = Form("false"),
    mastering: str = Form("{}"),
    output_format: str = Form("mp3"),
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio file too large (max 25 MB).")

    s_sec = _parse_opt_float(start_sec)
    e_sec = _parse_opt_float(end_sec)
    fmt = "wav" if (output_format or "mp3").lower() == "wav" else "mp3"
    m = json.loads(mastering or "{}")
    rem_sil = remove_silence.lower() == "true" or bool(m.get("remove_silence", False))
    ext = os.path.splitext(file.filename or "audio.mp3")[1].lower() or ".mp3"

    log.info("[Audio:Process] ext=%s bytes=%d start=%s end=%s rem_sil=%s fmt=%s", ext, len(raw), s_sec, e_sec, rem_sil, fmt)

    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, f"src{ext}")
        with open(src_p, "wb") as f:
            f.write(raw)
        out_p = os.path.join(td, f"edited.{fmt}")
        dur = await asyncio.to_thread(
            ffmpeg_convert_and_master,
            src_p,
            out_p,
            fmt,
            s_sec,
            e_sec,
            m,
            rem_sil,
            True,
        )
        if not os.path.exists(out_p) or os.path.getsize(out_p) < 64:
            raise HTTPException(status_code=500, detail="Audio processing produced empty output.")
        with open(out_p, "rb") as f:
            data = f.read()
        mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
        return Response(
            content=data,
            media_type=mime,
            headers={"X-Audio-Duration": f"{dur:.2f}", "Cache-Control": "no-store"},
        )


@app.post("/api/audio/convert")
async def api_audio_convert(
    file: UploadFile = File(...),
    target_format: str = Form("wav"),
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    fmt = "wav" if (target_format or "wav").lower() == "wav" else "mp3"
    ext = os.path.splitext(file.filename or "audio.mp3")[1].lower() or ".mp3"
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, f"in{ext}")
        with open(src_p, "wb") as f:
            f.write(raw)
        out_p = os.path.join(td, f"out.{fmt}")
        dur = await asyncio.to_thread(
            ffmpeg_convert_and_master, src_p, out_p, fmt, None, None, {}, False, False
        )
        with open(out_p, "rb") as f:
            data = f.read()
        mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
        return Response(content=data, media_type=mime, headers={"X-Audio-Duration": f"{dur:.2f}"})


def main():
    port = int(os.environ.get("PORT", "7860"))
    ks = KEY_POOL.snapshot()
    print("=" * 62, flush=True)
    print(f"🎙️  {APP_NAME} — MATERIAL LIGHT EDITION", flush=True)
    print(f"🌐 Voices: {len(NEURAL_VOICES_META)} Neural + {len(GEMINI_VOICE_ENTRIES)} Gemini = {len(NEURAL_VOICES_META) + len(GEMINI_VOICE_ENTRIES)} total", flush=True)
    print(f"🎛️  ffmpeg: {'READY (' + os.path.basename(FFMPEG_EXE) + ')' if HAS_FFMPEG else 'MISSING'}", flush=True)
    print(f"🔑 Server key pool: {ks['gemini_total']} Gemini | {ks['cloudflare_total']} Cloudflare | {ks['openrouter_total']} OpenRouter", flush=True)
    print(f"🔐 Admin fallback: {'ENABLED' if ADMIN_PASSWORD else 'OFF (SQLite Email Auth active)'}", flush=True)
    print(f"🚀 Listening on http://0.0.0.0:{port}", flush=True)
    print("=" * 62, flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
