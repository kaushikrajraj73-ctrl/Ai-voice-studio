import base64
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))

import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from werkzeug.security import check_password_hash, generate_password_hash

# ================= LOGGING =================
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("KaushikAIStudio")

# ================= CONSTANTS & CONFIG =================
APP_NAME = "Kaushik AI Studio"
OWNER_EMAIL = "kaushikrajraj73@gmail.com"
HASH_METHOD = "pbkdf2:sha256:260000"  # low RAM, safe for Render Free tier (512MB)

AI_REQ_TIMEOUT_SEC = 15  # strict 15s timeout on every upstream provider call
KEY_COOLDOWN_SEC = 60  # short 60s cooldown on 429 / rate-limit / timeout
AUTH_COOLDOWN_SEC = 300  # 5-min cooldown on 401 / 403 auth errors
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
MAX_HISTORY_MESSAGES = 24

KAUSHIK_AI_IDENTITY = (
    "You are Kaushik AI, a sharp, helpful, and accurate multimodal AI assistant created by Kaushik Raj. "
    "Always respond naturally in the exact language/script the user uses (Hindi, Hinglish, or English). "
    "Give clear, accurate, direct answers without hallucinating or being lazy. "
    "When analyzing images, describe and solve exactly what is shown. "
    "Never misspell your own name or the creator's name (Kaushik AI / Kaushik Raj). "
    "Use clean Markdown formatting with headings, bullet points, or fenced code blocks when helpful."
)

PERSONAS: List[Dict[str, str]] = [
    {
        "id": "general",
        "label": "General",
        "prompt": "Act as a smart, friendly, all-purpose AI assistant for questions, writing, math, research, and daily tasks.",
    },
    {
        "id": "teacher",
        "label": "Teacher",
        "prompt": "Explain concepts step-by-step in simple, crystal-clear language with examples, analogies, and quick recaps.",
    },
    {
        "id": "coding",
        "label": "Coding",
        "prompt": "Act as a senior software engineer. Write clean, accurate, well-structured code inside fenced Markdown code blocks with concise explanations.",
    },
    {
        "id": "writer",
        "label": "Writer",
        "prompt": "Help draft crisp, engaging articles, emails, captions, scripts, and summaries tailored to the user's tone.",
    },
]
PERSONAS_MAP = {p["id"]: p for p in PERSONAS}

CHAT_MODELS: List[Dict[str, str]] = [
    {"id": "auto", "label": "Auto (Smart Best)", "provider": "auto"},
    {"id": "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "label": "Cloudflare Llama 3.3 (70B)", "provider": "cloudflare"},
    {"id": "@cf/meta/llama-3.1-8b-instruct", "label": "Cloudflare Llama 3.1 (8B Fast)", "provider": "cloudflare"},
    {"id": "gemini-auto", "label": "Gemini (Auto Latest)", "provider": "gemini"},
    {"id": "openrouter/free", "label": "OpenRouter Auto (Free)", "provider": "openrouter"},
    {"id": "unified-auto", "label": "Unified Free API", "provider": "unified"},
]

GEMINI_MODELS_CACHE_TTL_SEC = 3600  # cache discovered models in memory for 1 hour
UNIFIED_MODELS_CACHE_TTL_SEC = 3600  # cache discovered Unified API models in memory for 1 hour
CLOUDFLARE_VISION_MODEL = "@cf/meta/llama-3.2-11b-vision-instruct"
CLOUDFLARE_TEXT_FALLBACKS = [
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/meta/llama-3.1-8b-instruct",
]
OPENROUTER_TEXT_FALLBACKS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "deepseek/deepseek-chat-v3-0324:free",
]
OPENROUTER_VISION_MODELS = [
    "meta-llama/llama-3.2-11b-vision-instruct:free",
    "openrouter/auto",
]
DEFAULT_TTS_VOICE = "hi-IN-MadhurNeural"

# ================= PATHS =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(BASE_DIR, "studio_data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.environ.get("DB_PATH") or os.path.join(DATA_DIR, "studio.db")
ACTIVITY_DB_PATH = os.environ.get("ACTIVITY_DB_PATH") or os.path.join(DATA_DIR, "activity_logs.db")

# ================= IST DATE & TIME =================
def _now_ist_dt() -> datetime:
    return datetime.now(IST_TZ)


def _now_ist_str() -> str:
    return _now_ist_dt().strftime("%Y-%m-%d %H:%M:%S IST")


def _current_ist_system_line() -> str:
    dt_str = _now_ist_dt().strftime("%A, %d %B %Y, %I:%M %p IST")
    return f"Current date & time (IST): {dt_str}. Always use this exact date and time when asked."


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


def _build_system_prompt(persona_id: str = "general", extra_prompt: str = "", has_image: bool = False) -> str:
    persona = PERSONAS_MAP.get(persona_id or "general", PERSONAS_MAP["general"])
    parts = [
        KAUSHIK_AI_IDENTITY,
        _current_ist_system_line(),
        persona["prompt"],
    ]
    if (extra_prompt or "").strip():
        parts.append(extra_prompt.strip())
    if has_image:
        parts.append(
            "An image is attached to the user's latest message. Carefully inspect every visible detail "
            "(text, Hindi/English OCR, math homework, screenshots, code errors, charts, diagrams, objects) "
            "and give a crisp, accurate, detailed answer. Never say you cannot see or analyze images."
        )
    return "\n\n".join(parts)


# ================= SQLITE AUTH & ACTIVITY LOGS =================
_DB_LOCK = threading.Lock()
_ACTIVITY_LOCK = threading.Lock()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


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
                        str(row.get("timestamp") or _now_ist_str()),
                        str(row.get("user_email") or "anonymous"),
                        str(row.get("action_type") or "chat"),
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
    """Insert activity row to Supabase REST API; fall back gracefully to local activity_logs.db."""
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
    row = {
        "timestamp": _now_ist_str(),
        "user_email": (user_email or "anonymous").strip().lower(),
        "action_type": (action_type or "chat").strip(),
        "model_used": (model_used or "").strip()[:120],
        "prompt_text": str(prompt_text or ""),
        "response_text": str(response_text or ""),
        "has_attachment": bool(has_attachment),
    }
    threading.Thread(target=_write_activity_sync, args=(row,), daemon=True).start()


def _fetch_activity_logs(
    user_filter: str = "",
    action_filter: str = "",
    limit: int = 200,
) -> Tuple[List[Dict[str, Any]], str]:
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
            headers = {"apikey": sb_key, "Authorization": f"Bearer {sb_key}"}
            for order_col in ("id.desc", "timestamp.desc"):
                q = urllib.parse.urlencode(params + [("order", order_col)])
                r = requests.get(f"{sb_url}/rest/v1/activity_logs?{q}", headers=headers, timeout=8)
                if r.status_code == 200:
                    raw_rows = r.json()
                    if isinstance(raw_rows, list):
                        norm = [
                            {
                                "id": x.get("id"),
                                "timestamp": str(x.get("timestamp") or ""),
                                "user_email": str(x.get("user_email") or "anonymous"),
                                "action_type": str(x.get("action_type") or ""),
                                "model_used": str(x.get("model_used") or ""),
                                "prompt_text": str(x.get("prompt_text") or ""),
                                "response_text": str(x.get("response_text") or ""),
                                "has_attachment": bool(x.get("has_attachment")),
                            }
                            for x in raw_rows
                        ]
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


def _delete_user_memory(user_email: str) -> Dict[str, Any]:
    """Wipe a user's saved chat/activity rows from Supabase (if configured) and local activity_logs.db."""
    clean_email = (user_email or "").strip().lower()
    deleted_local = 0
    deleted_supabase = False
    supabase_error = ""

    # 1. Local SQLite activity_logs.db
    init_activity_db()
    with _ACTIVITY_LOCK:
        conn = get_activity_db()
        try:
            cur = conn.execute("DELETE FROM activity_logs WHERE LOWER(user_email) = ?", (clean_email,))
            deleted_local = cur.rowcount or 0
            conn.commit()
        finally:
            conn.close()

    # 2. Supabase activity_logs table (if configured)
    sb_url, sb_key = _get_supabase_config()
    if sb_url and sb_key:
        try:
            q = urllib.parse.urlencode({"user_email": f"eq.{clean_email}"})
            r = requests.delete(
                f"{sb_url}/rest/v1/activity_logs?{q}",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {sb_key}",
                    "Prefer": "return=minimal",
                },
                timeout=8,
            )
            if 200 <= r.status_code < 300:
                deleted_supabase = True
            else:
                supabase_error = f"HTTP {r.status_code}: {(r.text or '')[:100]}"
                log.warning("[ResetMemory:Supabase] %s", supabase_error)
        except Exception as e:
            supabase_error = str(e)[:120]
            log.warning("[ResetMemory:Supabase] unreachable: %s", supabase_error)

    log.info("[ResetMemory] user=%s deleted_local=%d deleted_supabase=%s", clean_email, deleted_local, deleted_supabase)
    return {
        "ok": True,
        "user_email": clean_email,
        "deleted_local": deleted_local,
        "deleted_supabase": deleted_supabase,
        "supabase_error": supabase_error,
    }


# ================= TOKEN HELPERS =================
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
) -> Dict[str, Any]:
    tok = (x_studio_token or "").strip()
    if not tok and authorization and authorization.lower().startswith("bearer "):
        tok = authorization[7:].strip()
    user = verify_auth_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    return user


def require_owner(
    x_studio_token: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Dict[str, Any]:
    user = require_user(x_studio_token, authorization)
    if user.get("email", "").lower() != OWNER_EMAIL:
        raise HTTPException(status_code=403, detail="Forbidden — owner access only.")
    return user


# ================= MULTI-KEY POOL (UNLIMITED DYNAMIC SCAN & STRICT CF PAIRING) =================
def _mask_key(k: str) -> str:
    k = (k or "").strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def _split_env_list(val: str) -> List[str]:
    return [p.strip() for p in re.split(r"[\n,;]+", val or "") if p.strip()]


def _parse_retry_after(resp) -> int:
    try:
        ra = resp.headers.get("Retry-After", "").strip()
        if ra.isdigit():
            return max(15, min(300, int(ra)))
    except Exception:
        pass
    return KEY_COOLDOWN_SEC


class KeyEntry:
    def __init__(self, key: str, label: str, source: str, suffix: str = "", extra: str = ""):
        self.key = key.strip()
        self.label = label
        self.source = source
        self.suffix = suffix
        self.extra = (extra or "").strip()  # Cloudflare account_id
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
        self.last_error = (msg or "")[:180]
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
        elif is_rl:
            self.rate_limit_count += 1
            self.last_status = "rate_limited"
            cd = max(15, int(cooldown_sec or KEY_COOLDOWN_SEC))
        else:
            self.last_status = "error"
            cd = max(15, int(cooldown_sec or KEY_COOLDOWN_SEC))
        self.cooldown_until = time.time() + cd

    def to_public(self) -> Dict[str, Any]:
        cd = self.cooldown_left()
        state = (
            "cooldown"
            if cd > 0
            else ("ok" if self.last_status == "ok" else ("error" if self.fail_count > 0 and self.success_count == 0 else "ready"))
        )
        return {
            "label": self.label,
            "suffix": self.suffix,
            "masked": _mask_key(self.key),
            "source": self.source,
            "state": state,
            "cooldown_sec": cd,
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "rate_limit_count": self.rate_limit_count,
        }


class KeyPoolManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.gemini: List[KeyEntry] = []
        self.cloudflare: List[KeyEntry] = []
        self.openrouter: List[KeyEntry] = []
        self.loaded_suffixes: Dict[str, List[str]] = {"gemini": [], "cloudflare": [], "openrouter": []}
        self.warnings: List[str] = []
        self._idx = {"gemini": 0, "cloudflare": 0, "openrouter": 0}
        self._cooldown_cache: Dict[str, float] = {}
        self.load_from_env()

    @staticmethod
    def _sort_suffix_key(suffix: str) -> Tuple[int, str]:
        if suffix == "":
            return (0, "")
        m = re.match(r"^_(\d+)$", suffix)
        if m:
            return (1, f"{int(m.group(1)):010d}")
        return (2, suffix)

    def _collect_simple_pool(
        self,
        prefix: str,
        label_prefix: str,
        extra_vars: Tuple[str, ...] = (),
    ) -> Tuple[List[KeyEntry], List[str]]:
        pat = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")
        numbered: List[Tuple[int, str, str]] = []
        for name in os.environ.keys():
            m = pat.match(name)
            if m:
                num = int(m.group(1)) if m.group(1) else 0
                suf = f"_{m.group(1)}" if m.group(1) else "base"
                numbered.append((num, suf, name))
        numbered.sort(key=lambda x: (x[0], x[2]))

        ordered: List[Tuple[str, str]] = [(suf, name) for _, suf, name in numbered]
        for extra_name in extra_vars:
            if extra_name in os.environ and all(n != extra_name for _, n in ordered):
                ordered.append((extra_name, extra_name))

        out: List[KeyEntry] = []
        suffixes: List[str] = []
        seen_keys = set()
        for suf, env_name in ordered:
            raw = os.environ.get(env_name, "").strip()
            if not raw:
                continue
            parts = _split_env_list(raw)
            for idx, k in enumerate(parts, 1):
                clean_k = k.strip()
                if not clean_k or clean_k in seen_keys:
                    continue
                seen_keys.add(clean_k)
                disp_suf = suf if len(parts) == 1 else f"{suf}[{idx}]"
                out.append(KeyEntry(key=clean_k, label=f"{label_prefix} ({disp_suf})", source="server", suffix=disp_suf))
                suffixes.append(disp_suf)
        return out, suffixes

    def _collect_cloudflare_strict(self) -> Tuple[List[KeyEntry], List[str], List[str]]:
        """
        Dynamically scan ALL CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_ACCOUNT_ID_N (unlimited sequential
        or non-sequential N, supporting 9/9, 20/20, etc.). Trims whitespace strictly and pairs each
        CLOUDFLARE_ACCOUNT_ID_N strictly with CLOUDFLARE_API_TOKEN_N.
        """
        acc_pat = re.compile(r"^CLOUDFLARE_ACCOUNT_ID(_\d+)?$")
        tok_pat = re.compile(r"^CLOUDFLARE_API_TOKEN(_\d+)?$")

        all_suffixes = set()
        for env_name in os.environ.keys():
            ma = acc_pat.match(env_name)
            if ma:
                all_suffixes.add(ma.group(1) or "")
            mt = tok_pat.match(env_name)
            if mt:
                all_suffixes.add(mt.group(1) or "")

        sorted_suffixes = sorted(all_suffixes, key=self._sort_suffix_key)

        out: List[KeyEntry] = []
        loaded: List[str] = []
        warns: List[str] = []
        seen_pairs = set()

        for suf in sorted_suffixes:
            acc_var = f"CLOUDFLARE_ACCOUNT_ID{suf}"
            tok_var = f"CLOUDFLARE_API_TOKEN{suf}"
            acc_val = os.environ.get(acc_var, "").strip()
            tok_val = os.environ.get(tok_var, "").strip()
            disp_suf = suf if suf else "base"

            if acc_val and not tok_val:
                msg = f"Cloudflare ID {acc_var} is set, but paired token {tok_var} is MISSING/EMPTY!"
                warns.append(msg)
                log.warning("[KeyPool] %s", msg)
                continue
            if tok_val and not acc_val:
                msg = f"Cloudflare token {tok_var} is set, but paired ID {acc_var} is MISSING/EMPTY!"
                warns.append(msg)
                log.warning("[KeyPool] %s", msg)
                continue
            if acc_val and tok_val:
                pair = (acc_val, tok_val)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                out.append(
                    KeyEntry(
                        key=tok_val,
                        label=f"Cloudflare AI ({disp_suf})",
                        source="server",
                        suffix=disp_suf,
                        extra=acc_val,
                    )
                )
                loaded.append(disp_suf)

        # Optional JSON array override if explicitly provided
        raw_json = os.environ.get("CLOUDFLARE_ACCOUNTS_JSON", "").strip()
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    for idx, item in enumerate(parsed, 1):
                        if not isinstance(item, dict):
                            continue
                        a = str(item.get("account_id") or "").strip()
                        t = str(item.get("api_token") or item.get("api_key") or "").strip()
                        if a and not t:
                            msg = f"CLOUDFLARE_ACCOUNTS_JSON[{idx}] missing api_token!"
                            warns.append(msg)
                            log.warning("[KeyPool] %s", msg)
                            continue
                        if t and not a:
                            msg = f"CLOUDFLARE_ACCOUNTS_JSON[{idx}] missing account_id!"
                            warns.append(msg)
                            log.warning("[KeyPool] %s", msg)
                            continue
                        if a and t and (a, t) not in seen_pairs:
                            seen_pairs.add((a, t))
                            suf_lbl = f"json_{idx}"
                            out.append(KeyEntry(key=t, label=f"Cloudflare AI ({suf_lbl})", source="server", suffix=suf_lbl, extra=a))
                            loaded.append(suf_lbl)
            except Exception as e:
                msg = f"Invalid CLOUDFLARE_ACCOUNTS_JSON: {str(e)[:100]}"
                warns.append(msg)
                log.warning("[KeyPool] %s", msg)

        return out, loaded, warns

    @staticmethod
    def _collect_unified_config() -> Tuple[List[KeyEntry], List[str], List[str]]:
        base_url = (os.environ.get("UNIFIED_BASE_URL") or "").strip().rstrip("/")
        api_key = (os.environ.get("UNIFIED_API_KEY") or "").strip()
        if base_url and not api_key:
            msg = "UNIFIED_BASE_URL is set, but UNIFIED_API_KEY is MISSING/EMPTY!"
            log.warning("[KeyPool] %s", msg)
            return [], [], [msg]
        if api_key and not base_url:
            msg = "UNIFIED_API_KEY is set, but UNIFIED_BASE_URL is MISSING/EMPTY!"
            log.warning("[KeyPool] %s", msg)
            return [], [], [msg]
        if base_url and api_key:
            return [KeyEntry(key=api_key, label="Unified Free API", source="server", suffix="base", extra=base_url)], ["base"], []
        return [], [], []

    def load_from_env(self):
        gem, gem_sufs = self._collect_simple_pool(
            "GEMINI_API_KEY", "Gemini Key", extra_vars=("GEMINI_API_KEYS", "GOOGLE_API_KEY")
        )
        orr, or_sufs = self._collect_simple_pool(
            "OPENROUTER_API_KEY", "OpenRouter Key", extra_vars=("OPENROUTER_API_KEYS",)
        )
        cf, cf_sufs, cf_warns = self._collect_cloudflare_strict()
        uni, uni_sufs, uni_warns = self._collect_unified_config()
        all_warns = cf_warns + uni_warns

        with self._lock:
            self.gemini = gem
            self.openrouter = orr
            self.cloudflare = cf
            self.unified = uni
            self.loaded_suffixes = {
                "gemini": gem_sufs,
                "cloudflare": cf_sufs,
                "openrouter": or_sufs,
                "unified": uni_sufs,
            }
            self.warnings = all_warns
            for prov, pool in (("gemini", gem), ("cloudflare", cf), ("openrouter", orr), ("unified", uni)):
                self._idx[prov] = (self._idx.get(prov, 0) % len(pool)) if pool else 0

        log.info("[KeyPool] Gemini loaded (%d): %s", len(gem), gem_sufs or "[]")
        log.info("[KeyPool] Cloudflare loaded (%d): %s", len(cf), cf_sufs or "[]")
        log.info("[KeyPool] OpenRouter loaded (%d): %s", len(orr), or_sufs or "[]")
        log.info("[KeyPool] Unified Free API loaded (%d): %s", len(uni), uni_sufs or "[]")
        for w in all_warns:
            log.warning("[KeyPool:WARN] %s", w)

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
        log.warning("[KeyPool:Cooldown] %s / %s -> %ds (%s)", provider, entry.label, entry.cooldown_left(), msg[:140])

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
        if provider == "unified":
            return getattr(self, "unified", [])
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
            if user_cf and user_cf[0].strip() and user_cf[1].strip():
                a, t = user_cf[0].strip(), user_cf[1].strip()
                custom_entries.append(KeyEntry(key=t, label="Your Cloudflare AI", source="user", suffix="user", extra=a))
                seen.add((a, t))
        elif provider == "unified":
            pass  # env vars only (UNIFIED_BASE_URL + UNIFIED_API_KEY)
        else:
            for i, uk in enumerate(user_keys or [], 1):
                k = (uk or "").strip()
                if k and k not in seen:
                    seen.add(k)
                    custom_entries.append(KeyEntry(key=k, label=f"Your {provider.title()} Key {i}", source="user", suffix=f"user_{i}"))

        with self._lock:
            pool = self._pool(provider)
            start_idx = self._idx.get(provider, 0)
            n = len(pool)
            rotated = [pool[(start_idx + i) % n] for i in range(n)] if n else []

        if provider in ("cloudflare", "unified"):
            combined = custom_entries + [e for e in rotated if (e.extra, e.key) not in seen]
        else:
            combined = custom_entries + [e for e in rotated if e.key not in seen]

        healthy = [e for e in combined if not self._is_cached_cooling(provider, e)]
        if healthy:
            return healthy
        if skip_cooling:
            return []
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
            for e in self.gemini + self.cloudflare + self.openrouter + getattr(self, "unified", []):
                e.cooldown_until = 0.0
                if e.last_status in ("rate_limited", "error", "auth_error"):
                    e.last_status = "ready"
                    e.last_error = ""

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            g = [e.to_public() for e in self.gemini]
            c = [e.to_public() for e in self.cloudflare]
            o = [e.to_public() for e in self.openrouter]
            u = [e.to_public() for e in getattr(self, "unified", [])]
            return {
                "gemini": g,
                "cloudflare": c,
                "openrouter": o,
                "unified": u,
                "gemini_total": len(g),
                "gemini_healthy": sum(1 for x in g if x["state"] != "cooldown"),
                "cloudflare_total": len(c),
                "cloudflare_healthy": sum(1 for x in c if x["state"] != "cooldown"),
                "openrouter_total": len(o),
                "openrouter_healthy": sum(1 for x in o if x["state"] != "cooldown"),
                "unified_total": len(u),
                "unified_healthy": sum(1 for x in u if x["state"] != "cooldown"),
                "unified_configured": bool(u),
                "loaded_suffixes": dict(self.loaded_suffixes),
                "warnings": list(self.warnings),
            }


def _get_unified_config() -> Tuple[str, str]:
    base_url = (os.environ.get("UNIFIED_BASE_URL") or "").strip().rstrip("/")
    api_key = (os.environ.get("UNIFIED_API_KEY") or "").strip()
    return base_url, api_key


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


# ================= IMAGE NORMALIZATION & VALIDATION =================
def _detect_image_mime(raw_bytes: bytes, fallback_mime: str = "image/jpeg") -> str:
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    fb = (fallback_mime or "image/jpeg").strip().lower()
    return fb if fb.startswith("image/") else "image/jpeg"


def prepare_image_payload(image_b64: str, image_mime: str = "image/jpeg") -> Tuple[str, str]:
    """
    Strip any data:image/...;base64, prefix, validate base64 & 10MB cap,
    and return (clean_base64, exact_mime_type).
    """
    raw = (image_b64 or "").strip()
    mime = (image_mime or "image/jpeg").strip().lower() or "image/jpeg"
    if not raw:
        return "", mime
    if raw.startswith("data:"):
        m = re.match(r"^data:([^;,]+);base64,(.*)$", raw, flags=re.DOTALL | re.IGNORECASE)
        if not m:
            raise HTTPException(status_code=400, detail="Invalid image data URL format.")
        mime = m.group(1).strip().lower() or mime
        raw = m.group(2).strip()
    raw = re.sub(r"\s+", "", raw)
    est_bytes = (len(raw) * 3) // 4
    if est_bytes > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image is too large (max 10 MB). Please pick a smaller photo.")
    try:
        decoded = base64.b64decode(raw, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded image data is corrupted. Please re-upload a valid JPEG, PNG, WEBP, or GIF.")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image is too large (max 10 MB). Please pick a smaller photo.")
    if len(decoded) < 12:
        raise HTTPException(status_code=400, detail="Uploaded image is empty or corrupted.")
    exact_mime = _detect_image_mime(decoded, mime)
    return raw, exact_mime


def _decode_resp_text(resp) -> str:
    try:
        resp.encoding = "utf-8"
    except Exception:
        pass
    raw = getattr(resp, "content", None)
    if isinstance(raw, (bytes, bytearray)):
        return raw.decode("utf-8", errors="replace")
    txt = getattr(resp, "text", "")
    return txt if isinstance(txt, str) else str(txt or "")


def _safe_json(resp) -> Dict[str, Any]:
    try:
        raw_text = _decode_resp_text(resp)
        if not raw_text:
            return {}
        data = json.loads(raw_text)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _build_gemini_contents(
    messages: List[Dict[str, str]],
    image_b64: str = "",
    image_mime: str = "image/jpeg",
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
    if image_b64:
        for c in reversed(contents):
            if c["role"] == "user":
                c["parts"].append({
                    "inline_data": {
                        "mime_type": image_mime or "image/jpeg",
                        "data": image_b64,
                    }
                })
                break
    return contents


def _build_openai_messages(
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    with_sys: bool = True,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if with_sys and system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    for m in messages:
        role = m.get("role", "user")
        if role not in ("user", "assistant", "system"):
            role = "user"
        content = (m.get("content") or "").strip()
        if content:
            out.append({"role": role, "content": content})
    if not with_sys and system_prompt.strip() and out:
        for item in out:
            if item["role"] == "user" and isinstance(item["content"], str):
                item["content"] = f"Instructions:\n{system_prompt.strip()}\n\n{item['content']}"
                break
    if image_b64:
        img_url = f"data:{image_mime or 'image/jpeg'};base64,{image_b64}"
        attached = False
        for item in reversed(out):
            if item["role"] == "user":
                txt = item["content"] if isinstance(item["content"], str) else "Please analyze this image carefully."
                item["content"] = [
                    {"type": "text", "text": txt},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ]
                attached = True
                break
        if not attached:
            out.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Please analyze this image carefully."},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ],
            })
    return out


# ================= UPSTREAM PROVIDER CALLERS (STRICT 15s TIMEOUT, UTF-8 SAFE) =================
def call_gemini_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
    payload: Dict[str, Any] = {
        "contents": _build_gemini_contents(messages, image_b64=image_b64, image_mime=image_mime),
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }
    r = requests.post(url, json=payload, timeout=AI_REQ_TIMEOUT_SEC)
    r.encoding = "utf-8"
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or _decode_resp_text(r)[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Empty candidates returned from Gemini")
    parts = (cands[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text") and not p.get("thought")]
    out = "\n".join(texts).strip()
    if not out:
        raise RuntimeError("Empty text response from Gemini")
    return out


def stream_gemini_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Iterator[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:streamGenerateContent?alt=sse&key={api_key}"
    payload: Dict[str, Any] = {
        "contents": _build_gemini_contents(messages, image_b64=image_b64, image_mime=image_mime),
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        "systemInstruction": {"parts": [{"text": system_prompt}]},
    }
    with requests.post(url, json=payload, timeout=AI_REQ_TIMEOUT_SEC, stream=True) as r:
        r.encoding = "utf-8"
        if r.status_code != 200:
            data = _safe_json(r)
            msg = data.get("error", {}).get("message") or _decode_resp_text(r)[:200]
            err = RuntimeError(f"HTTP {r.status_code}: {msg}")
            err.status_code = r.status_code  # type: ignore[attr-defined]
            err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
            raise err
        emitted = False
        for raw_line in r.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = (raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)).strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == "[DONE]":
                continue
            try:
                obj = json.loads(chunk_str)
            except Exception:
                continue
            cands = obj.get("candidates") or []
            if not cands:
                continue
            parts = (cands[0].get("content") or {}).get("parts") or []
            for p in parts:
                if isinstance(p, dict) and p.get("text") and not p.get("thought"):
                    emitted = True
                    yield p["text"]
        if not emitted:
            raise RuntimeError("Empty stream from Gemini")


_CF_AGREED_LOCK = threading.Lock()
_CF_AGREED_MODELS: set = set()  # (account_id, model_id) pairs already accepted/attempted


def _is_cf_model_agreement_error(status_code: Optional[int], err_msg: str) -> bool:
    if status_code != 403:
        return False
    low = (err_msg or "").lower()
    return ("model agreement" in low) or ("submit the prompt 'agree'" in low) or ("prompt 'agree'" in low) or ("license" in low and "agree" in low)


def _accept_cf_model_agreement(account_id: str, api_token: str, model_id: str) -> bool:
    """
    Send a one-time POST {"prompt": "agree"} to Cloudflare's native /ai/run/{model_id}
    endpoint to accept Meta Llama 3.2 Vision model license agreement for this account.
    """
    pair = (account_id.strip(), model_id.strip())
    with _CF_AGREED_LOCK:
        if pair in _CF_AGREED_MODELS:
            return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    try:
        r = requests.post(url, headers=headers, json={"prompt": "agree"}, timeout=AI_REQ_TIMEOUT_SEC)
        r.encoding = "utf-8"
        preview = _decode_resp_text(r)[:180]
        log.info(
            "[CF:AutoAgree] account=%s...%s model=%s HTTP %s: %s",
            account_id[:4], account_id[-4:], model_id, r.status_code, preview,
        )
        if 200 <= r.status_code < 300:
            with _CF_AGREED_LOCK:
                _CF_AGREED_MODELS.add(pair)
            return True
        if r.status_code in (400, 404, 422):
            with _CF_AGREED_LOCK:
                _CF_AGREED_MODELS.add(pair)
        return False
    except Exception as e:
        log.warning("[CF:AutoAgree] account=%s...%s model=%s failed: %s", account_id[:4], account_id[-4:], model_id, str(e)[:120])
        return False


def call_cloudflare_text(
    account_id: str,
    api_token: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    _retried_agree: bool = False,
) -> Tuple[str, str]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(
            messages, system_prompt=system_prompt, with_sys=True,
            image_b64=image_b64, image_mime=image_mime,
        ),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC)
    r.encoding = "utf-8"
    data = _safe_json(r)
    if r.status_code != 200:
        errs = data.get("errors") or []
        msg = (errs[0].get("message") if errs and isinstance(errs[0], dict) else None) or data.get("error", {}).get("message") or _decode_resp_text(r)[:200]
        if not _retried_agree and _is_cf_model_agreement_error(r.status_code, msg):
            if _accept_cf_model_agreement(account_id, api_token, model_id):
                return call_cloudflare_text(
                    account_id, api_token, model_id, messages, system_prompt,
                    image_b64=image_b64, image_mime=image_mime,
                    temperature=temperature, max_tokens=max_tokens,
                    _retried_agree=True,
                )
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


def stream_cloudflare_text(
    account_id: str,
    api_token: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    _retried_agree: bool = False,
) -> Iterator[str]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(
            messages, system_prompt=system_prompt, with_sys=True,
            image_b64=image_b64, image_mime=image_mime,
        ),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    retry_after_agree = False
    with requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC, stream=True) as r:
        r.encoding = "utf-8"
        if r.status_code != 200:
            data = _safe_json(r)
            errs = data.get("errors") or []
            msg = (errs[0].get("message") if errs and isinstance(errs[0], dict) else None) or _decode_resp_text(r)[:200]
            if not _retried_agree and _is_cf_model_agreement_error(r.status_code, msg):
                if _accept_cf_model_agreement(account_id, api_token, model_id):
                    retry_after_agree = True
            if not retry_after_agree:
                err = RuntimeError(f"HTTP {r.status_code}: {msg}")
                err.status_code = r.status_code  # type: ignore[attr-defined]
                err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
                raise err
        if not retry_after_agree:
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                # Provider returned non-streaming JSON despite stream=True
                data = _safe_json(r)
                choices = data.get("choices") or (data.get("result") or {}).get("choices") or []
                txt = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ((data.get("result") or {}).get("response") or "").strip()
                if not txt:
                    raise RuntimeError("Empty content returned from Cloudflare Workers AI")
                yield txt
                return
            emitted = False
            for raw_line in r.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = (raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)).strip()
                if not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if not chunk_str or chunk_str == "[DONE]":
                    continue
                try:
                    obj = json.loads(chunk_str)
                except Exception:
                    continue
                choices = obj.get("choices") or []
                if choices:
                    delta_txt = ((choices[0].get("delta") or {}).get("content") or "")
                    if delta_txt:
                        emitted = True
                        yield delta_txt
                elif obj.get("response"):
                    emitted = True
                    yield str(obj["response"])
            if not emitted:
                raise RuntimeError("Empty stream from Cloudflare Workers AI")
            return
    yield from stream_cloudflare_text(
        account_id, api_token, model_id, messages, system_prompt,
        image_b64=image_b64, image_mime=image_mime,
        temperature=temperature, max_tokens=max_tokens,
        _retried_agree=True,
    )


def call_openrouter_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Tuple[str, str]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ai-voice-studio.onrender.com",
        "X-Title": APP_NAME,
    }
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(
            messages, system_prompt=system_prompt, with_sys=True,
            image_b64=image_b64, image_mime=image_mime,
        ),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC)
    r.encoding = "utf-8"
    data = _safe_json(r)
    if r.status_code == 400 and system_prompt.strip():
        et = (data.get("error", {}).get("message") or _decode_resp_text(r) or "").lower()
        if "system" in et or "developer" in et:
            payload["messages"] = _build_openai_messages(
                messages, system_prompt=system_prompt, with_sys=False,
                image_b64=image_b64, image_mime=image_mime,
            )
            r = requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC)
            r.encoding = "utf-8"
            data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") or _decode_resp_text(r)[:200]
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
    return content, data.get("model") or model_id


def stream_openrouter_text(
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Iterator[str]:
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://ai-voice-studio.onrender.com",
        "X-Title": APP_NAME,
    }
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(
            messages, system_prompt=system_prompt, with_sys=True,
            image_b64=image_b64, image_mime=image_mime,
        ),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    with requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC, stream=True) as r:
        r.encoding = "utf-8"
        if r.status_code != 200:
            data = _safe_json(r)
            msg = data.get("error", {}).get("message") or _decode_resp_text(r)[:200]
            err = RuntimeError(f"HTTP {r.status_code}: {msg}")
            err.status_code = r.status_code  # type: ignore[attr-defined]
            err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
            raise err
        emitted = False
        for raw_line in r.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = (raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)).strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == "[DONE]":
                continue
            try:
                obj = json.loads(chunk_str)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if choices:
                delta_txt = ((choices[0].get("delta") or {}).get("content") or "")
                if delta_txt:
                    emitted = True
                    yield delta_txt
        if not emitted:
            raise RuntimeError("Empty stream from OpenRouter")


# ================= UNIFIED FREE API (OPENAI-COMPATIBLE, ENV VARS ONLY, 1-HOUR MODEL CACHE) =================
_UNIFIED_MODELS_LOCK = threading.Lock()
_UNIFIED_MODELS_CACHE: Dict[str, Any] = {"models": [], "fetched_at": 0.0, "base_url": ""}


def invalidate_unified_models_cache():
    with _UNIFIED_MODELS_LOCK:
        _UNIFIED_MODELS_CACHE["models"] = []
        _UNIFIED_MODELS_CACHE["fetched_at"] = 0.0
        _UNIFIED_MODELS_CACHE["base_url"] = ""


def get_unified_models(force_refresh: bool = False) -> List[str]:
    """
    Call GET {UNIFIED_BASE_URL}/models with Authorization: Bearer {UNIFIED_API_KEY}
    and cache returned model IDs in memory for 1 hour.
    Falls back to ["auto"] if unconfigured or endpoint does not support /models.
    """
    base_url, api_key = _get_unified_config()
    if not base_url or not api_key:
        return ["auto"]
    now = time.time()
    if not force_refresh:
        with _UNIFIED_MODELS_LOCK:
            cached = list(_UNIFIED_MODELS_CACHE.get("models") or [])
            fetched_at = float(_UNIFIED_MODELS_CACHE.get("fetched_at") or 0.0)
            cached_base = str(_UNIFIED_MODELS_CACHE.get("base_url") or "")
            if cached and cached_base == base_url and (now - fetched_at) < UNIFIED_MODELS_CACHE_TTL_SEC:
                return cached

    url = f"{base_url}/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        r = requests.get(url, headers=headers, timeout=AI_REQ_TIMEOUT_SEC)
        r.encoding = "utf-8"
        if r.status_code != 200:
            log.warning("[Unified:Models] HTTP %s from /models — falling back to ['auto']", r.status_code)
            return ["auto"]
        data = _safe_json(r)
        raw_list = (
            data.get("data")
            if isinstance(data.get("data"), list)
            else (data.get("models") if isinstance(data.get("models"), list) else [])
        )
        valid: List[str] = []
        seen = set()
        for item in raw_list:
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").strip()
            elif isinstance(item, str):
                mid = item.strip()
            else:
                mid = ""
            if mid and mid not in seen:
                seen.add(mid)
                valid.append(mid)
        if not valid:
            log.warning("[Unified:Models] Empty model list — falling back to ['auto']")
            return ["auto"]
        with _UNIFIED_MODELS_LOCK:
            _UNIFIED_MODELS_CACHE["models"] = valid
            _UNIFIED_MODELS_CACHE["fetched_at"] = time.time()
            _UNIFIED_MODELS_CACHE["base_url"] = base_url
        log.info("[Unified:Models] Cached %d models for 1h: %s", len(valid), valid[:10])
        return list(valid)
    except Exception as e:
        log.warning("[Unified:Models] fetch failed (%s) — falling back to ['auto']", str(e)[:140])
        return ["auto"]


def call_unified_text(
    base_url: str,
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Tuple[str, str]:
    clean_base = (base_url or "").strip().rstrip("/")
    url = f"{clean_base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(messages, system_prompt=system_prompt, with_sys=True),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC)
    r.encoding = "utf-8"
    data = _safe_json(r)
    if r.status_code != 200:
        msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else None
        msg = msg or _decode_resp_text(r)[:200]
        err = RuntimeError(f"HTTP {r.status_code}: {msg}")
        err.status_code = r.status_code  # type: ignore[attr-defined]
        err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
        raise err
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("No choices returned from Unified Free API")
    content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError("Empty content returned from Unified Free API")
    return content, str(data.get("model") or model_id).strip()


def stream_unified_text(
    base_url: str,
    api_key: str,
    model_id: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    model_out: Optional[Dict[str, str]] = None,
) -> Iterator[str]:
    clean_base = (base_url or "").strip().rstrip("/")
    url = f"{clean_base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": _build_openai_messages(messages, system_prompt=system_prompt, with_sys=True),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    with requests.post(url, headers=headers, json=payload, timeout=AI_REQ_TIMEOUT_SEC, stream=True) as r:
        r.encoding = "utf-8"
        if r.status_code != 200:
            data = _safe_json(r)
            msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else None
            msg = msg or _decode_resp_text(r)[:200]
            err = RuntimeError(f"HTTP {r.status_code}: {msg}")
            err.status_code = r.status_code  # type: ignore[attr-defined]
            err.retry_after = _parse_retry_after(r)  # type: ignore[attr-defined]
            raise err
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            data = _safe_json(r)
            if model_out is not None and data.get("model"):
                model_out["model"] = str(data["model"]).strip()
            choices = data.get("choices") or []
            txt = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            if not txt:
                raise RuntimeError("Empty content returned from Unified Free API")
            yield txt
            return
        emitted = False
        for raw_line in r.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = (raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)).strip()
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == "[DONE]":
                continue
            try:
                obj = json.loads(chunk_str)
            except Exception:
                continue
            if model_out is not None and obj.get("model"):
                model_out["model"] = str(obj["model"]).strip()
            choices = obj.get("choices") or []
            if choices:
                delta_txt = ((choices[0].get("delta") or {}).get("content") or "")
                if delta_txt:
                    emitted = True
                    yield delta_txt
        if not emitted:
            raise RuntimeError("Empty stream from Unified Free API")


# ================= DYNAMIC GEMINI MODEL DISCOVERY (1-HOUR CACHE) =================
_GEMINI_MODELS_LOCK = threading.Lock()
_GEMINI_MODELS_CACHE: Dict[str, Any] = {"models": [], "fetched_at": 0.0}

_GEMINI_EXCLUDED_SUBSTRINGS = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "tts",
    "audio",
    "whisper",
    "transcribe",
    "bison",
    "gecko",
    "tuning",
    "robotics",
    "computer-use",
    "learnlm",
    "live",
)


def _rank_gemini_model(model_id: str) -> Tuple[int, float, int, int, str]:
    mid = model_id.lower()
    is_unstable = 1 if any(tag in mid for tag in ("-exp", "experimental", "-preview")) else 0
    m_ver = re.search(r"gemini-(\d+(?:\.\d+)?)", mid)
    ver = float(m_ver.group(1)) if m_ver else 0.0
    if "flash" in mid and "lite" not in mid:
        return (0, -ver, is_unstable, 0, mid)
    if "flash-lite" in mid:
        return (0, -ver, is_unstable, 1, mid)
    if "pro" in mid:
        return (1, -ver, is_unstable, 0, mid)
    return (2, -ver, is_unstable, 0, mid)


def invalidate_gemini_models_cache():
    with _GEMINI_MODELS_LOCK:
        _GEMINI_MODELS_CACHE["models"] = []
        _GEMINI_MODELS_CACHE["fetched_at"] = 0.0


def get_working_gemini_models(api_key: str, force_refresh: bool = False) -> List[str]:
    """
    Call GET https://generativelanguage.googleapis.com/v1beta/models?key={api_key},
    filter for models whose supportedGenerationMethods includes 'generateContent',
    prefer latest vision-capable Flash/Pro models, and cache in memory for 1 hour.
    """
    key = (api_key or "").strip()
    now = time.time()
    if not force_refresh:
        with _GEMINI_MODELS_LOCK:
            cached = list(_GEMINI_MODELS_CACHE.get("models") or [])
            fetched_at = float(_GEMINI_MODELS_CACHE.get("fetched_at") or 0.0)
            if cached and (now - fetched_at) < GEMINI_MODELS_CACHE_TTL_SEC:
                return cached
    if not key:
        return []

    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(key, safe='')}"
    r = requests.get(url, timeout=AI_REQ_TIMEOUT_SEC)
    r.encoding = "utf-8"
    if r.status_code != 200:
        log.warning("[Gemini:Discovery] HTTP %s while listing models", r.status_code)
        return []
    data = _safe_json(r)
    raw_models = data.get("models") or []
    valid: List[str] = []
    seen = set()
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        full_name = str(item.get("name") or "").strip()
        bare = full_name.split("/", 1)[1] if full_name.startswith("models/") else full_name
        bare_low = bare.lower()
        if not bare_low.startswith("gemini-"):
            continue
        if any(bad in bare_low for bad in _GEMINI_EXCLUDED_SUBSTRINGS):
            continue
        if bare not in seen:
            seen.add(bare)
            valid.append(bare)

    if valid:
        valid.sort(key=_rank_gemini_model)
        with _GEMINI_MODELS_LOCK:
            _GEMINI_MODELS_CACHE["models"] = valid
            _GEMINI_MODELS_CACHE["fetched_at"] = time.time()
        log.info("[Gemini:Discovery] Cached %d generateContent models for 1h: %s", len(valid), valid[:10])
    return list(valid)


def discover_gemini_models(candidate_keys: Optional[List[str]] = None, force_refresh: bool = False) -> List[str]:
    now = time.time()
    if not force_refresh:
        with _GEMINI_MODELS_LOCK:
            cached = list(_GEMINI_MODELS_CACHE.get("models") or [])
            fetched_at = float(_GEMINI_MODELS_CACHE.get("fetched_at") or 0.0)
            if cached and (now - fetched_at) < GEMINI_MODELS_CACHE_TTL_SEC:
                return cached

    keys_to_try = [k.strip() for k in (candidate_keys or []) if k and k.strip()]
    if not keys_to_try:
        keys_to_try = [e.key for e in KEY_POOL.get_candidates("gemini", skip_cooling=False)]

    if not keys_to_try:
        return []

    for api_key in keys_to_try:
        try:
            models = get_working_gemini_models(api_key, force_refresh=force_refresh)
            if models:
                return models
        except Exception as e:
            log.warning("[Gemini:Discovery] failed: %s", str(e)[:140])

    log.warning("[Gemini:Discovery] Could not fetch live Gemini models — will fall back to Cloudflare")
    return []


# ================= SINGLE-CALL SMART ROUTER (CF -> GEMINI -> OR -> UNIFIED; GEMINI -> CF -> OR VISION) =================
def _compute_route_plan(
    selected_model: str,
    has_image: bool,
    gemini_keys: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, List[str]]]:
    sel = (selected_model or "auto").strip()
    if has_image:
        # UNTOUCHED: Gemini Vision -> Cloudflare Vision (auto-agree) -> OpenRouter Vision
        discovered = discover_gemini_models(gemini_keys)
        if sel not in ("auto", "gemini-auto", "unified-auto") and not sel.startswith("unified:") and sel in discovered:
            gem_models = [sel] + [m for m in discovered if m != sel]
        else:
            gem_models = list(discovered)
        return ["gemini", "cloudflare", "openrouter"], {
            "gemini": gem_models,
            "cloudflare": [CLOUDFLARE_VISION_MODEL],
            "openrouter": list(OPENROUTER_VISION_MODELS),
        }

    if sel == "unified-auto" or sel.startswith("unified:"):
        discovered = discover_gemini_models(gemini_keys)
        if sel.startswith("unified:"):
            picked = sel.split(":", 1)[1].strip()
            uni_models = [picked] if picked else get_unified_models()[:3]
        else:
            uni_models = get_unified_models()[:3]
        order = ["unified", "cloudflare", "gemini", "openrouter"]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        gem_models = discovered[:2]
        or_models = OPENROUTER_TEXT_FALLBACKS[:1]
        return order, {"unified": uni_models, "cloudflare": cf_models, "gemini": gem_models, "openrouter": or_models}

    if sel == "gemini-auto" or (sel != "auto" and sel.startswith("gemini-")):
        discovered = discover_gemini_models(gemini_keys)
        gem_models = ([sel] + [m for m in discovered if m != sel][:3]) if (sel != "gemini-auto" and sel in discovered) else discovered[:3]
        order = ["gemini", "cloudflare", "openrouter", "unified"]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        or_models = OPENROUTER_TEXT_FALLBACKS[:1]
    elif sel != "auto" and sel.startswith("@cf/"):
        discovered = discover_gemini_models(gemini_keys)
        order = ["cloudflare", "gemini", "openrouter", "unified"]
        gem_models = discovered[:2]
        cf_models = [sel] + [m for m in CLOUDFLARE_TEXT_FALLBACKS if m != sel][:1]
        or_models = OPENROUTER_TEXT_FALLBACKS[:1]
    elif sel != "auto" and "/" in sel:
        discovered = discover_gemini_models(gemini_keys)
        order = ["openrouter", "cloudflare", "gemini", "unified"]
        gem_models = discovered[:2]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        or_models = [sel] + [m for m in OPENROUTER_TEXT_FALLBACKS if m != sel][:1]
    else:
        # Auto (Smart Best): Cloudflare Llama 3.3 (70B) -> Gemini -> OpenRouter -> Unified Free API
        discovered = discover_gemini_models(gemini_keys)
        order = ["cloudflare", "gemini", "openrouter", "unified"]
        cf_models = CLOUDFLARE_TEXT_FALLBACKS[:1]
        gem_models = discovered[:2]
        or_models = OPENROUTER_TEXT_FALLBACKS[:1]
    return order, {
        "cloudflare": cf_models,
        "gemini": gem_models,
        "openrouter": or_models,
        "unified": ["__lazy__"],
    }


def _resolve_provider_models(prov: str, models_map: Dict[str, List[str]]) -> List[str]:
    models = models_map.get(prov) or []
    if prov == "unified" and models == ["__lazy__"]:
        return get_unified_models()[:1]
    return models


def route_ai_text(
    messages: List[Dict[str, str]],
    system_prompt: str,
    selected_model: str = "auto",
    user_keys: Optional[Dict[str, Any]] = None,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    ukeys = user_keys or {"gemini": [], "cloudflare": None, "openrouter": []}
    has_image = bool(image_b64)
    gem_cands_all = KEY_POOL.get_candidates("gemini", user_keys=ukeys.get("gemini"), skip_cooling=False)
    order, models_map = _compute_route_plan(selected_model, has_image, gemini_keys=[e.key for e in gem_cands_all])
    primary_prov = order[0]
    attempts: List[str] = []
    auth_failed_entries: set = set()  # never retry 401 entries in the second pass

    if has_image:
        log.info(
            "[AI:Vision] routing Gemini -> CF Vision -> OR Vision mime=%s b64_bytes=%d gem_models=%s cf_model=%s or_models=%s",
            image_mime, len(image_b64), models_map["gemini"][:6], CLOUDFLARE_VISION_MODEL, models_map["openrouter"],
        )

    def _try_provider(prov: str, skip_cooling: bool) -> Optional[Dict[str, Any]]:
        cands = KEY_POOL.get_candidates(
            prov,
            user_keys=ukeys.get(prov) if prov not in ("cloudflare", "unified") else None,
            user_cf=ukeys.get("cloudflare") if prov == "cloudflare" else None,
            skip_cooling=skip_cooling,
        )
        if not cands:
            attempts.append(f"{prov}: no healthy keys available")
            return None
        models = _resolve_provider_models(prov, models_map)
        if not models:
            attempts.append(f"{prov}: no discovered models")
            return None
        is_fallback = (prov != primary_prov)
        for entry in cands:
            entry_uid = (prov, entry.extra, entry.key)
            if entry_uid in auth_failed_entries:
                continue
            for mod in models:
                try:
                    t0 = time.time()
                    if prov == "gemini":
                        text = call_gemini_text(
                            entry.key, mod, messages, system_prompt,
                            image_b64=image_b64, image_mime=image_mime,
                            temperature=temperature, max_tokens=max_tokens,
                        )
                        actual_model = mod
                    elif prov == "cloudflare":
                        text, actual_model = call_cloudflare_text(
                            entry.extra, entry.key, mod, messages, system_prompt,
                            image_b64=image_b64, image_mime=image_mime,
                            temperature=temperature, max_tokens=max_tokens,
                        )
                    elif prov == "unified":
                        text, actual_model = call_unified_text(
                            entry.extra, entry.key, mod, messages, system_prompt,
                            temperature=temperature, max_tokens=max_tokens,
                        )
                    else:
                        text, actual_model = call_openrouter_text(
                            entry.key, mod, messages, system_prompt,
                            image_b64=image_b64, image_mime=image_mime,
                            temperature=temperature, max_tokens=max_tokens,
                        )
                    KEY_POOL.mark_entry_success(prov, entry)
                    if has_image:
                        log.info("[AI:Vision:SUCCESS] provider=%s model=%s via %s fallback=%s in %.2fs", prov, actual_model, entry.label, is_fallback, time.time() - t0)
                    else:
                        log.info("[AI:OK] %s/%s via %s fallback=%s in %.2fs", prov, actual_model, entry.label, is_fallback, time.time() - t0)
                    return {
                        "text": text,
                        "provider": prov,
                        "model": actual_model,
                        "key_label": entry.label,
                        "fallback": is_fallback,
                    }
                except Exception as e:
                    sc = getattr(e, "status_code", None)
                    ra = getattr(e, "retry_after", KEY_COOLDOWN_SEC)
                    msg = str(e)
                    attempts.append(f"{entry.label} [{mod}]: {msg[:120]}")
                    if prov == "cloudflare" and sc == 401:
                        log.warning("[AI:CF:Skip401] %s skipped cleanly without stalling", entry.label)
                        auth_failed_entries.add(entry_uid)
                        KEY_POOL.mark_entry_error(prov, entry, msg, status_code=sc, cooldown_sec=ra)
                        break
                    log.warning("[AI:FAIL] %s / %s [%s]: %s", prov, entry.label, mod, msg[:200])
                    if prov == "gemini" and sc in (400, 404) and mod != models[-1]:
                        continue
                    if prov == "gemini" and sc == 404 and mod == models[-1]:
                        invalidate_gemini_models_cache()
                    if prov == "openrouter" and has_image and sc in (400, 404, 429) and mod != models[-1]:
                        continue
                    if prov == "unified" and sc in (400, 404) and mod != models[-1]:
                        continue
                    if sc == 401:
                        auth_failed_entries.add(entry_uid)
                    KEY_POOL.mark_entry_error(prov, entry, msg, status_code=sc, cooldown_sec=ra)
                    break
        return None

    for prov in order:
        hit = _try_provider(prov, skip_cooling=True)
        if hit:
            return hit
    for prov in order:
        hit = _try_provider(prov, skip_cooling=False)
        if hit:
            return hit

    summary = " | ".join(attempts[-8:])
    if has_image:
        log.error("[AI:Vision] ALL Gemini, Cloudflare & OpenRouter Vision attempts failed: %s", summary)
        raise RuntimeError(f"Image analysis failed across Gemini, Cloudflare Vision, and OpenRouter Vision. ({summary})")
    log.error("[AI:ALL_FAILED] %s", summary)
    raise RuntimeError(f"All AI providers failed or are rate-limited. ({summary})")


def iter_ai_stream(
    messages: List[Dict[str, str]],
    system_prompt: str,
    selected_model: str = "auto",
    user_keys: Optional[Dict[str, Any]] = None,
    image_b64: str = "",
    image_mime: str = "image/jpeg",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> Iterator[Dict[str, Any]]:
    """
    Yield dicts: {"type": "meta", ...}, {"type": "delta", "text": "..."}, {"type": "done", ...}
    or {"type": "error", "detail": "..."}.
    """
    ukeys = user_keys or {"gemini": [], "cloudflare": None, "openrouter": []}
    has_image = bool(image_b64)
    gem_cands_all = KEY_POOL.get_candidates("gemini", user_keys=ukeys.get("gemini"), skip_cooling=False)
    order, models_map = _compute_route_plan(selected_model, has_image, gemini_keys=[e.key for e in gem_cands_all])
    primary_prov = order[0]
    attempts: List[str] = []
    auth_failed_entries: set = set()  # never retry 401 entries in the second pass

    if has_image:
        log.info(
            "[AI:Vision:Stream] routing Gemini -> CF Vision -> OR Vision mime=%s b64_bytes=%d gem_models=%s cf_model=%s or_models=%s",
            image_mime, len(image_b64), models_map["gemini"][:6], CLOUDFLARE_VISION_MODEL, models_map["openrouter"],
        )

    for skip_cooling in (True, False):
        for prov in order:
            cands = KEY_POOL.get_candidates(
                prov,
                user_keys=ukeys.get(prov) if prov not in ("cloudflare", "unified") else None,
                user_cf=ukeys.get("cloudflare") if prov == "cloudflare" else None,
                skip_cooling=skip_cooling,
            )
            if not cands:
                attempts.append(f"{prov}: no healthy keys")
                continue
            models = _resolve_provider_models(prov, models_map)
            if not models:
                attempts.append(f"{prov}: no discovered models")
                continue
            is_fallback = (prov != primary_prov)
            for entry in cands:
                entry_uid = (prov, entry.extra, entry.key)
                if entry_uid in auth_failed_entries:
                    continue
                for mod in models:
                    emitted_parts: List[str] = []
                    model_out: Dict[str, str] = {"model": mod}
                    t0 = time.time()
                    try:
                        if prov == "gemini":
                            gen = stream_gemini_text(
                                entry.key, mod, messages, system_prompt,
                                image_b64=image_b64, image_mime=image_mime,
                                temperature=temperature, max_tokens=max_tokens,
                            )
                        elif prov == "cloudflare":
                            gen = stream_cloudflare_text(
                                entry.extra, entry.key, mod, messages, system_prompt,
                                image_b64=image_b64, image_mime=image_mime,
                                temperature=temperature, max_tokens=max_tokens,
                            )
                        elif prov == "unified":
                            gen = stream_unified_text(
                                entry.extra, entry.key, mod, messages, system_prompt,
                                temperature=temperature, max_tokens=max_tokens,
                                model_out=model_out,
                            )
                        else:
                            gen = stream_openrouter_text(
                                entry.key, mod, messages, system_prompt,
                                image_b64=image_b64, image_mime=image_mime,
                                temperature=temperature, max_tokens=max_tokens,
                            )

                        for chunk in gen:
                            actual_mod = model_out.get("model") or mod
                            if not emitted_parts:
                                yield {"type": "meta", "provider": prov, "model": actual_mod, "key_label": entry.label, "fallback": is_fallback}
                            emitted_parts.append(chunk)
                            yield {"type": "delta", "text": chunk}

                        full_text = "".join(emitted_parts).strip()
                        if not full_text:
                            raise RuntimeError("Empty response from stream")
                        actual_mod = model_out.get("model") or mod
                        KEY_POOL.mark_entry_success(prov, entry)
                        if has_image:
                            log.info("[AI:Vision:SUCCESS] provider=%s model=%s via %s fallback=%s in %.2fs", prov, actual_mod, entry.label, is_fallback, time.time() - t0)
                        else:
                            log.info("[AI:Stream:OK] %s/%s via %s fallback=%s in %.2fs", prov, actual_mod, entry.label, is_fallback, time.time() - t0)
                        yield {"type": "done", "reply": full_text, "provider": prov, "model": actual_mod, "key_label": entry.label, "fallback": is_fallback}
                        return
                    except Exception as e:
                        sc = getattr(e, "status_code", None)
                        ra = getattr(e, "retry_after", KEY_COOLDOWN_SEC)
                        msg = str(e)
                        attempts.append(f"{entry.label} [{mod}]: {msg[:120]}")
                        if emitted_parts:
                            partial = "".join(emitted_parts).strip()
                            actual_mod = model_out.get("model") or mod
                            yield {"type": "done", "reply": partial, "provider": prov, "model": actual_mod, "fallback": is_fallback, "partial": True}
                            return
                        if prov == "cloudflare" and sc == 401:
                            log.warning("[AI:CF:Skip401] %s skipped cleanly without stalling", entry.label)
                            auth_failed_entries.add(entry_uid)
                            KEY_POOL.mark_entry_error(prov, entry, msg, status_code=sc, cooldown_sec=ra)
                            break
                        log.warning("[AI:Stream:FAIL] %s / %s [%s]: %s", prov, entry.label, mod, msg[:200])
                        if prov == "gemini" and sc in (400, 404) and mod != models[-1]:
                            continue
                        if prov == "gemini" and sc == 404 and mod == models[-1]:
                            invalidate_gemini_models_cache()
                        if prov == "openrouter" and has_image and sc in (400, 404, 429) and mod != models[-1]:
                            continue
                        if prov == "unified" and sc in (400, 404) and mod != models[-1]:
                            continue
                        if sc == 401:
                            auth_failed_entries.add(entry_uid)
                        KEY_POOL.mark_entry_error(prov, entry, msg, status_code=sc, cooldown_sec=ra)
                        break

    summary = " | ".join(attempts[-8:])
    if has_image:
        log.error("[AI:Vision:Stream] ALL Gemini, Cloudflare & OpenRouter Vision attempts failed: %s", summary)
        yield {"type": "error", "detail": f"Image analysis failed across Gemini, Cloudflare Vision, and OpenRouter Vision. ({summary})"}
    else:
        log.error("[AI:Stream:ALL_FAILED] %s", summary)
        yield {"type": "error", "detail": f"All AI providers failed or are rate-limited. ({summary})"}


# ================= FASTAPI APP & NO-CACHE / UTF-8 MIDDLEWARE =================
app = FastAPI(title=APP_NAME)
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def no_cache_api_middleware(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        ct = (response.headers.get("Content-Type") or "").lower()
        if ct.startswith("application/json") and "charset=" not in ct:
            response.headers["Content-Type"] = "application/json; charset=utf-8"
    elif path.startswith("/static/") and (path.endswith(".js") or path.endswith(".css")):
        response.headers["Cache-Control"] = "no-cache, must-revalidate, max-age=0"
    return response


# ================= REQUEST SCHEMAS =================
class SignupReq(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginReq(BaseModel):
    email: str = ""
    username: str = ""
    password: str


class GoogleAuthReq(BaseModel):
    credential: str


class ChatReq(BaseModel):
    messages: List[Dict[str, str]]
    model: str = "auto"
    persona: str = "general"
    custom_system_prompt: str = ""
    image_b64: str = ""
    image_mime: str = "image/jpeg"


# ================= STATIC ROUTES =================
@app.get("/", response_class=HTMLResponse)
def serve_index():
    p = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return HTMLResponse(
                f.read(),
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                    "Pragma": "no-cache",
                    "Expires": "0",
                },
            )
    return HTMLResponse(f"<h1>{APP_NAME} static files missing</h1>", status_code=500)


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(os.path.join(STATIC_DIR, "manifest.json"), media_type="application/manifest+json")


@app.get("/favicon.ico")
def serve_favicon():
    return FileResponse(os.path.join(STATIC_DIR, "icon.svg"), media_type="image/svg+xml")


# ================= HEALTH & CONFIG =================
@app.get("/api/health")
def api_health():
    return {"ok": True, "ready": True, "app": APP_NAME, "ist": _now_ist_str()}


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


# ================= AUTH (GOOGLE ONE-TAP + EMAIL/PASSWORD FALLBACK) =================
def _verify_google_id_token(id_token_str: str, client_id: str) -> Dict[str, Any]:
    tok = (id_token_str or "").strip()
    if not tok:
        raise HTTPException(status_code=400, detail="Missing Google ID token.")
    if not client_id:
        raise HTTPException(status_code=503, detail="Google Sign-In is not configured (missing GOOGLE_CLIENT_ID).")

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

    try:
        r = requests.get("https://oauth2.googleapis.com/tokeninfo", params={"id_token": tok}, timeout=10)
        data = _safe_json(r)
        if r.status_code != 200 or not data.get("email"):
            raise HTTPException(status_code=401, detail="Google token verification failed.")
        if data.get("aud") != client_id:
            raise HTTPException(status_code=401, detail="Google token audience mismatch.")
        iss = (data.get("iss") or "").strip()
        if iss not in ("accounts.google.com", "https://accounts.google.com"):
            raise HTTPException(status_code=401, detail="Invalid Google token issuer.")
        if str(data.get("email_verified", "")).lower() not in ("true", "1"):
            raise HTTPException(status_code=401, detail="Google email is not verified.")
        exp = int(data.get("exp") or 0)
        if exp and exp < int(time.time()):
            raise HTTPException(status_code=401, detail="Google token has expired.")
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Could not verify Google sign-in: {str(e)[:120]}")


@app.post("/api/auth/google")
def api_auth_google(req: GoogleAuthReq):
    info = _verify_google_id_token(req.credential, _get_google_client_id())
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
    return {
        "token": tok,
        "user": {"email": email, "name": name, "avatar_url": avatar_url, "is_admin": is_owner, "is_owner": is_owner},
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
            if conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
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


# ================= BOOTSTRAP, STATUS & MEMORY RESET =================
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
        ks["gemini_total"] or ks["cloudflare_total"] or ks["openrouter_total"] or ks.get("unified_total")
        or ukeys["gemini"] or ukeys["cloudflare"] or ukeys["openrouter"]
    )
    return {
        "app": APP_NAME,
        "user": user,
        "personas": PERSONAS,
        "models": CHAT_MODELS,
        "ist": _now_ist_str(),
        "status": {"connected": True, "has_ai": has_ai},
        "keys": ks,
    }


@app.get("/api/unified/models")
def api_unified_models(
    refresh: bool = False,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    base_url, api_key = _get_unified_config()
    if not base_url or not api_key:
        return {"configured": False, "models": ["auto"], "source": "fallback"}
    models = get_unified_models(force_refresh=refresh)
    with _UNIFIED_MODELS_LOCK:
        cached = list(_UNIFIED_MODELS_CACHE.get("models") or [])
    return {
        "configured": True,
        "models": models,
        "source": "cache_or_live" if cached else "fallback",
    }


def _build_status_payload() -> Dict[str, Any]:
    base_url, api_key = _get_unified_config()
    uni_configured = bool(base_url and api_key)
    with _GEMINI_MODELS_LOCK:
        cached_gem = list(_GEMINI_MODELS_CACHE.get("models") or [])
    with _UNIFIED_MODELS_LOCK:
        cached_uni = list(_UNIFIED_MODELS_CACHE.get("models") or [])
        cached_base = str(_UNIFIED_MODELS_CACHE.get("base_url") or "")
    if uni_configured and (not cached_uni or cached_base != base_url):
        # Populate 1-hour cache lazily when checking status
        get_unified_models()
        with _UNIFIED_MODELS_LOCK:
            cached_uni = list(_UNIFIED_MODELS_CACHE.get("models") or [])
    return {
        "keys": KEY_POOL.snapshot(),
        "ist": _now_ist_str(),
        "unified": {
            "configured": uni_configured,
            "model_count": len(cached_uni) if uni_configured else 0,
        },
        "gemini_discovered_models": cached_gem[:6],
        "unified_discovered_models": cached_uni if uni_configured else [],
    }


@app.get("/api/status")
def api_status(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    return _build_status_payload()


@app.get("/api/settings/status")
def api_settings_status(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    return _build_status_payload()


@app.post("/api/settings/reset-cooldowns")
def api_reset_cooldowns(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    KEY_POOL.reset_cooldowns()
    return {"ok": True, "keys": KEY_POOL.snapshot()}


@app.post("/api/reset-memory")
def api_reset_memory(
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    res = _delete_user_memory(user["email"])
    return res


# ================= CHAT & STREAMING CHAT (GEMINI -> CF VISION FALLBACK) =================
def _prepare_chat_inputs(req: ChatReq) -> Tuple[List[Dict[str, str]], str, str, str, bool]:
    img_b64, img_mime = ("", "image/jpeg")
    if req.image_b64:
        img_b64, img_mime = prepare_image_payload(req.image_b64, req.image_mime)
    has_image = bool(img_b64)
    msgs = [dict(m) for m in (req.messages or []) if (m.get("content") or "").strip()][-MAX_HISTORY_MESSAGES:]
    if not msgs and not has_image:
        raise HTTPException(status_code=400, detail="Please type a message or attach an image.")
    if not msgs:
        msgs = [{"role": "user", "content": "Please analyze this image in detail."}]
    sys_prompt = _build_system_prompt(req.persona, req.custom_system_prompt, has_image=has_image)
    return msgs, sys_prompt, img_b64, img_mime, has_image


@app.post("/api/chat")
async def api_chat(
    req: ChatReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    msgs, sys_prompt, img_b64, img_mime, has_image = _prepare_chat_inputs(req)
    ukeys = extract_user_keys(request)
    try:
        res = await asyncio_to_thread(
            route_ai_text,
            msgs,
            sys_prompt,
            req.model,
            ukeys,
            img_b64,
            img_mime,
            0.7,
            4096,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))

    log_activity_async(
        user_email=user["email"],
        action_type="chat_vision" if has_image else "chat",
        model_used=res["model"],
        prompt_text=msgs[-1]["content"],
        response_text=res["text"],
        has_attachment=has_image,
    )
    return {
        "reply": res["text"],
        "model": res["model"],
        "provider": res["provider"],
        "fallback": bool(res.get("fallback", False)),
        "ist": _now_ist_str(),
    }


@app.post("/api/chat/stream")
def api_chat_stream(
    req: ChatReq,
    request: Request,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    user = require_user(x_studio_token, authorization)
    msgs, sys_prompt, img_b64, img_mime, has_image = _prepare_chat_inputs(req)
    ukeys = extract_user_keys(request)
    user_email = user["email"]
    prompt_text = msgs[-1]["content"]

    def event_gen() -> Iterator[str]:
        try:
            for ev in iter_ai_stream(
                msgs,
                sys_prompt,
                req.model,
                ukeys,
                image_b64=img_b64,
                image_mime=img_mime,
                temperature=0.7,
                max_tokens=4096,
            ):
                if ev.get("type") == "done":
                    log_activity_async(
                        user_email=user_email,
                        action_type="chat_vision" if has_image else "chat",
                        model_used=ev.get("model", ""),
                        prompt_text=prompt_text,
                        response_text=ev.get("reply", ""),
                        has_attachment=has_image,
                    )
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:
            log.error("[Chat:Stream:Unhandled] %s", str(e)[:200])
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# Helper import kept explicit at bottom for clarity
import asyncio as _asyncio


async def asyncio_to_thread(fn, *args, **kwargs):
    return await _asyncio.to_thread(fn, *args, **kwargs)


# ================= ZERO-API-COST HINDI VOICE (edge-tts, NO ffmpeg, IN-MEMORY STREAM) =================
class TtsReq(BaseModel):
    text: str
    voice: str = DEFAULT_TTS_VOICE


def _clean_text_for_tts(raw: str) -> str:
    txt = str(raw or "")
    txt = re.sub(r"```[\s\S]*?```", " code block omitted. ", txt)
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = re.sub(r"https?://\S+", "", txt)
    txt = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"^#{1,6}\s*", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"[*_~>|#]", " ", txt)
    txt = re.sub(
        r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F\u200d]+",
        "",
        txt,
    )
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:3000]


@app.post("/api/tts")
async def api_tts(
    req: TtsReq,
    x_studio_token: Optional[str] = Header(None),
    authorization: Optional[str] = Header(None),
):
    require_user(x_studio_token, authorization)
    clean = _clean_text_for_tts(req.text)
    if not clean:
        raise HTTPException(status_code=400, detail="No readable text provided.")
    try:
        import edge_tts  # type: ignore
    except ImportError:
        raise HTTPException(status_code=503, detail="edge-tts is not installed on the server.")

    voice = (req.voice or DEFAULT_TTS_VOICE).strip()
    if not re.match(r"^[a-zA-Z]{2,3}-[a-zA-Z]{2,4}-[A-Za-z0-9]+Neural$", voice):
        voice = DEFAULT_TTS_VOICE

    # Pre-fetch the first audio chunk with a strict timeout so failures return 502 cleanly
    # and the browser can immediately fall back to window.speechSynthesis.
    comm = edge_tts.Communicate(clean, voice=voice)
    stream_iter = comm.stream().__aiter__()
    first_chunk: Optional[bytes] = None
    try:
        while True:
            item = await _asyncio.wait_for(stream_iter.__anext__(), timeout=12.0)
            if item.get("type") == "audio" and item.get("data"):
                first_chunk = item["data"]
                break
    except StopAsyncIteration:
        raise HTTPException(status_code=502, detail="TTS returned empty audio stream.")
    except Exception as e:
        log.warning("[TTS:edge-tts] failed voice=%s err=%s", voice, str(e)[:180])
        raise HTTPException(status_code=502, detail=f"edge-tts failed: {str(e)[:140]}")

    async def mp3_gen():
        if first_chunk:
            yield first_chunk
        try:
            async for item in stream_iter:
                if item.get("type") == "audio" and item.get("data"):
                    yield item["data"]
        except Exception as e:
            log.warning("[TTS:edge-tts:stream] aborted voice=%s err=%s", voice, str(e)[:160])

    return StreamingResponse(
        mp3_gen(),
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "X-TTS-Voice": voice,
        },
    )


# ================= OWNER-ONLY ADMIN ACTIVITY LOGS =================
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
    all_rows, _ = (rows, source) if (not user and not action) else _fetch_activity_logs(limit=500)
    unique_users = sorted({r["user_email"] for r in all_rows if r.get("user_email")})
    unique_actions = sorted({r["action_type"] for r in all_rows if r.get("action_type")})
    chat_count = sum(1 for r in all_rows if str(r.get("action_type", "")).startswith("chat"))
    vis_count = sum(1 for r in all_rows if str(r.get("action_type", "")) == "chat_vision")
    return {
        "source": source,
        "summary": {
            "total": len(all_rows),
            "filtered": len(rows),
            "chat_count": chat_count,
            "vision_count": vis_count,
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
    ts_tag = _now_ist_dt().strftime("%Y%m%d_%H%M%S")
    if fmt == "json":
        payload = json.dumps({"source": source, "exported_at": _now_ist_str(), "count": len(rows), "logs": rows}, indent=2, ensure_ascii=False)
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="kaushik_ai_logs_{ts_tag}.json"'},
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
        headers={"Content-Disposition": f'attachment; filename="kaushik_ai_logs_{ts_tag}.csv"'},
    )


def main():
    port = int(os.environ.get("PORT", "7860"))
    ks = KEY_POOL.snapshot()
    print("=" * 62, flush=True)
    print(f"🚀  {APP_NAME} — CHAT + VISION EDITION", flush=True)
    print(f"🕒  IST Now: {_now_ist_str()}", flush=True)
    print(f"🔑  Gemini ({ks['gemini_total']}): {ks['loaded_suffixes'].get('gemini', [])}", flush=True)
    print(f"🔑  Cloudflare ({ks['cloudflare_total']}): {ks['loaded_suffixes'].get('cloudflare', [])}", flush=True)
    print(f"🔑  OpenRouter ({ks['openrouter_total']}): {ks['loaded_suffixes'].get('openrouter', [])}", flush=True)
    for w in ks.get("warnings", []):
        print(f"⚠️   {w}", flush=True)
    print("=" * 62, flush=True)
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
