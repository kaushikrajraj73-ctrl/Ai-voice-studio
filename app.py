import os
import re
import sys
import hmac
import json
import time
import wave
import uuid
import base64
import socket
import hashlib
import secrets
import asyncio
import threading
import subprocess
from typing import Optional, List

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

# ================= PATHS & DIRECTORIES =================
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
XTTS_ENV_DIR = "/content/xtts_env" if (os.path.exists("/content") and os.access("/content", os.W_OK)) else "/tmp/xtts_env"
XTTS_PYTHON = os.path.join(XTTS_ENV_DIR, "bin", "python")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CUSTOM_VOICES_DIR, exist_ok=True)

XTTS_WORKER_SOURCE = 'import os\nimport re\nimport sys\nimport json\n\nos.environ["COQUI_TOS_AGREED"] = "1"\nos.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"\n\nimport torch\nimport soundfile as sf\nimport numpy as np\n\n\ndef split_script_smart(text, lang="hi"):\n    text = re.sub(r"\\s+", " ", (text or "").strip())\n    if not text:\n        return []\n    text = re.sub(r"\\s*([।\\.!\\?])\\s*", r"\\1 ", text).strip()\n    max_len = 165 if lang == "hi" else 220\n\n    raw_sents = re.split(r"(?<=[।\\.!\\?])\\s+", text)\n    chunks = []\n    for sent in raw_sents:\n        sent = sent.strip()\n        if not sent:\n            continue\n        if len(sent) <= max_len:\n            chunks.append(sent)\n            continue\n        sub_parts = re.split(r"(?<=[,;:\\-—])\\s+", sent)\n        buf = ""\n        for part in sub_parts:\n            part = part.strip()\n            if not part:\n                continue\n            if len(buf) + len(part) + 1 <= max_len:\n                buf = (buf + " " + part).strip() if buf else part\n            else:\n                if buf:\n                    chunks.append(buf)\n                    buf = ""\n                if len(part) <= max_len:\n                    buf = part\n                else:\n                    words = part.split()\n                    wbuf = ""\n                    for w in words:\n                        if len(wbuf) + len(w) + 1 <= max_len:\n                            wbuf = (wbuf + " " + w).strip() if wbuf else w\n                        else:\n                            if wbuf:\n                                chunks.append(wbuf)\n                            wbuf = w\n                    if wbuf:\n                        buf = wbuf\n        if buf:\n            chunks.append(buf)\n\n    merged = []\n    i = 0\n    while i < len(chunks):\n        cur = chunks[i]\n        if len(cur) < 18 and i + 1 < len(chunks) and len(cur) + len(chunks[i + 1]) + 1 <= max_len + 30:\n            chunks[i + 1] = cur + " " + chunks[i + 1]\n            i += 1\n            continue\n        if merged and len(cur) < 22 and len(merged[-1]) + len(cur) + 1 <= max_len + 30:\n            merged[-1] = merged[-1] + " " + cur\n        else:\n            merged.append(cur)\n        i += 1\n    return merged\n\n\ndef apply_fade(audio, sr, fade_ms=15):\n    n = int(sr * fade_ms / 1000.0)\n    if n <= 1 or len(audio) < 2 * n:\n        return audio\n    out = audio.copy()\n    out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)\n    out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)\n    return out\n\n\ndef trim_chunk_edges(audio, threshold=0.004, pad_samples=1200):\n    if len(audio) == 0:\n        return audio\n    idx = np.where(np.abs(audio) > threshold)[0]\n    if len(idx) == 0:\n        return audio\n    s = max(0, int(idx[0]) - pad_samples)\n    e = min(len(audio), int(idx[-1]) + pad_samples)\n    return audio[s:e]\n\n\ndef main():\n    with open(sys.argv[1], "r", encoding="utf-8") as f:\n        cfg = json.load(f)\n\n    ref_wav = cfg["ref_wav"]\n    lang = cfg.get("lang", "hi")\n    out_wav = cfg["out_wav"]\n    text = cfg.get("text", "").strip()\n    speed = float(cfg.get("speed", 1.0))\n    temperature = float(cfg.get("temperature", 0.65))\n    rep_penalty = float(cfg.get("repetition_penalty", 5.5))\n    pause_sec = float(cfg.get("pause_sec", 0.25))\n\n    chunks = split_script_smart(text, lang=lang)\n    dev = "cuda" if torch.cuda.is_available() else "cpu"\n    print(f"DEVICE={dev} | CHUNKS={len(chunks)}", flush=True)\n\n    try:\n        from TTS.tts.configs.xtts_config import XttsConfig\n        from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs\n        from TTS.config.shared_configs import BaseDatasetConfig\n        if hasattr(torch.serialization, "add_safe_globals"):\n            torch.serialization.add_safe_globals([XttsConfig, XttsAudioConfig, XttsArgs, BaseDatasetConfig])\n    except Exception:\n        pass\n\n    from TTS.api import TTS\n    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dev)\n\n    sr = 24000\n    segments = []\n    use_direct = False\n    try:\n        xtts_model = tts.synthesizer.tts_model\n        gpt_cond_latent, speaker_embedding = xtts_model.get_conditioning_latents(\n            audio_path=[ref_wav], gpt_cond_len=30, max_ref_length=30, sound_norm_refs=True\n        )\n        use_direct = True\n    except Exception as e:\n        print(f"WARN_DIRECT_FALLBACK={e}", flush=True)\n\n    pause_arr = np.zeros(int(sr * max(0.05, min(1.2, pause_sec))), dtype=np.float32)\n\n    for idx, ch in enumerate(chunks, 1):\n        if use_direct:\n            out = xtts_model.inference(\n                text=ch, language=lang,\n                gpt_cond_latent=gpt_cond_latent,\n                speaker_embedding=speaker_embedding,\n                temperature=temperature,\n                length_penalty=1.0,\n                repetition_penalty=rep_penalty,\n                top_k=50, top_p=0.85,\n                speed=speed,\n                enable_text_splitting=False,\n            )\n            wav = np.asarray(out["wav"], dtype=np.float32)\n        else:\n            tmp_chunk = out_wav + f".part{idx}.wav"\n            tts.tts_to_file(text=ch, speaker_wav=ref_wav, language=lang, file_path=tmp_chunk, speed=speed, split_sentences=False)\n            wav, sr = sf.read(tmp_chunk, dtype="float32")\n            if wav.ndim > 1:\n                wav = wav.mean(axis=1)\n            try:\n                os.remove(tmp_chunk)\n            except Exception:\n                pass\n        wav = apply_fade(trim_chunk_edges(wav), sr, fade_ms=15)\n        if len(wav) > 0:\n            segments.append(wav)\n            if idx < len(chunks):\n                segments.append(pause_arr)\n\n    full_audio = np.concatenate(segments, axis=0)\n    peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0\n    if peak > 0.98:\n        full_audio = full_audio * (0.95 / peak)\n    sf.write(out_wav, full_audio, sr, subtype="PCM_16")\n    print(f"DONE={dev} | SR={sr} | DUR={len(full_audio)/sr:.2f}s", flush=True)\n\n\nif __name__ == "__main__":\n    main()\n'
FRONTEND_HTML = '<!DOCTYPE html>\n<html lang="hi">\n<head>\n<meta charset="UTF-8" />\n<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />\n<title>AI Voice Studio PRO — CYBER DAW v5</title>\n<style>\n  :root {\n    --bg-0: #050810;\n    --bg-1: #0a101d;\n    --bg-2: #0f172a;\n    --glass: rgba(13, 21, 38, 0.84);\n    --glass-2: rgba(18, 28, 50, 0.92);\n    --border: rgba(56, 189, 248, 0.16);\n    --border-hi: rgba(0, 240, 255, 0.55);\n    --cyan: #00f0ff;\n    --cyan-2: #0ea5e9;\n    --violet: #a855f7;\n    --magenta: #ec4899;\n    --green: #10b981;\n    --amber: #f59e0b;\n    --red: #f43f5e;\n    --text: #f1f5f9;\n    --muted: #94a3b8;\n    --dim: #64748b;\n  }\n  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }\n  html, body {\n    margin: 0; padding: 0; height: 100%; width: 100%;\n    font-family: \'Inter\', -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif;\n    background:\n      radial-gradient(circle at 12% 8%, rgba(0, 240, 255, 0.11), transparent 36%),\n      radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.13), transparent 40%),\n      radial-gradient(circle at 50% 95%, rgba(14, 165, 233, 0.08), transparent 45%),\n      var(--bg-0);\n    color: var(--text);\n    overflow-x: hidden;\n  }\n\n  /* OPTIONAL LOGIN OVERLAY (Hidden automatically in Direct Open mode) */\n  #loginOverlay {\n    position: fixed; inset: 0; z-index: 9999;\n    background: radial-gradient(circle at 30% 20%, rgba(0,240,255,0.14), transparent 45%),\n                radial-gradient(circle at 80% 80%, rgba(168,85,247,0.16), transparent 45%),\n                #04070e;\n    display: none; align-items: center; justify-content: center; padding: 20px;\n  }\n  .login-card {\n    width: 100%; max-width: 410px;\n    background: var(--glass-2);\n    border: 1px solid rgba(0, 240, 255, 0.28);\n    border-radius: 20px; padding: 30px 26px;\n    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.7), 0 0 35px rgba(0, 240, 255, 0.12);\n    backdrop-filter: blur(18px);\n  }\n  .login-logo { display: flex; align-items: center; gap: 12px; margin-bottom: 18px; }\n  .logo-orb {\n    width: 44px; height: 44px; border-radius: 13px;\n    background: linear-gradient(135deg, var(--cyan), var(--violet));\n    display: flex; align-items: center; justify-content: center;\n    font-size: 22px; box-shadow: 0 0 22px rgba(0, 240, 255, 0.45);\n  }\n  .login-title { font-size: 20px; font-weight: 800; letter-spacing: 0.4px; }\n  .login-sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }\n  .inp-group { margin-bottom: 14px; }\n  .inp-group label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }\n  .cyber-input, .cyber-select, .cyber-textarea {\n    width: 100%; background: rgba(6, 11, 22, 0.92); color: var(--text);\n    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 11px;\n    padding: 11px 13px; font-size: 14px; outline: none; transition: 0.2s;\n  }\n  .cyber-input:focus, .cyber-select:focus, .cyber-textarea:focus {\n    border-color: var(--cyan); box-shadow: 0 0 0 3px rgba(0, 240, 255, 0.14);\n  }\n  .cyber-textarea { resize: vertical; line-height: 1.55; min-height: 125px; font-family: inherit; }\n  .btn-neon {\n    width: 100%; border: none; border-radius: 12px; padding: 13px 18px;\n    font-size: 14.5px; font-weight: 800; letter-spacing: 0.5px; cursor: pointer;\n    color: #030a14;\n    background: linear-gradient(90deg, #00f0ff 0%, #38bdf8 48%, #a855f7 100%);\n    box-shadow: 0 8px 28px rgba(0, 240, 255, 0.26);\n    transition: transform 0.15s, box-shadow 0.2s, opacity 0.2s;\n    display: inline-flex; align-items: center; justify-content: center; gap: 8px;\n  }\n  .btn-neon:hover { transform: translateY(-1px); box-shadow: 0 10px 34px rgba(0, 240, 255, 0.38); }\n  .btn-neon:active { transform: scale(0.99); }\n  .btn-neon:disabled { opacity: 0.55; cursor: not-allowed; transform: none; }\n\n  .btn-ghost {\n    background: rgba(15, 25, 48, 0.85); color: #cbd5e1;\n    border: 1px solid rgba(148, 163, 184, 0.22); border-radius: 10px;\n    padding: 9px 13px; font-size: 12.5px; font-weight: 600; cursor: pointer;\n    transition: 0.18s; display: inline-flex; align-items: center; justify-content: center; gap: 6px;\n  }\n  .btn-ghost:hover { border-color: var(--cyan); color: var(--cyan); background: rgba(0, 240, 255, 0.08); }\n  .btn-danger { border-color: rgba(244, 63, 94, 0.4); color: #fda4af; }\n  .btn-danger:hover { border-color: var(--red); background: rgba(244, 63, 94, 0.15); color: #fff; }\n\n  /* APP SHELL */\n  #appShell { display: none; min-height: 100vh; flex-direction: column; }\n\n  /* TOP BAR */\n  .topbar {\n    position: sticky; top: 0; z-index: 50;\n    background: rgba(7, 11, 22, 0.92); backdrop-filter: blur(16px);\n    border-bottom: 1px solid var(--border);\n    padding: 10px 16px; display: flex; align-items: center; justify-content: space-between;\n    gap: 10px; flex-wrap: wrap;\n  }\n  .brand-wrap { display: flex; align-items: center; gap: 10px; }\n  .menu-toggle {\n    display: none; background: rgba(15,25,48,0.9); border: 1px solid var(--border);\n    color: var(--cyan); border-radius: 9px; padding: 7px 10px; font-size: 16px; cursor: pointer;\n  }\n  .brand-name {\n    font-size: 16px; font-weight: 800; letter-spacing: 0.6px;\n    background: linear-gradient(90deg, #fff, #7dd3fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent;\n  }\n  .badge-pro {\n    font-size: 10px; font-weight: 800; padding: 3px 9px; border-radius: 999px;\n    background: linear-gradient(90deg, var(--cyan), var(--violet)); color: #030712;\n  }\n  .telemetry-strip { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }\n  .pill {\n    font-size: 11.5px; font-weight: 600; color: #cbd5e1;\n    background: rgba(13, 22, 42, 0.95); border: 1px solid rgba(56, 189, 248, 0.22);\n    border-radius: 999px; padding: 5px 11px; display: inline-flex; align-items: center; gap: 6px;\n    white-space: nowrap;\n  }\n  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }\n  .dot-green { background: var(--green); box-shadow: 0 0 8px var(--green); }\n  .dot-amber { background: var(--amber); box-shadow: 0 0 8px var(--amber); }\n  .dot-red { background: var(--red); box-shadow: 0 0 8px var(--red); }\n  .dot-cyan { background: var(--cyan); box-shadow: 0 0 8px var(--cyan); }\n\n  /* MAIN 3-COLUMN DAW GRID */\n  .daw-layout {\n    flex: 1; display: grid;\n    grid-template-columns: 220px minmax(0, 1fr) 310px;\n    gap: 14px; padding: 14px; padding-bottom: 132px;\n    max-width: 1700px; width: 100%; margin: 0 auto;\n  }\n\n  /* SIDEBAR */\n  .sidebar {\n    background: var(--glass); border: 1px solid var(--border);\n    border-radius: 16px; padding: 12px; display: flex; flex-direction: column;\n    justify-content: space-between; gap: 12px; height: fit-content; position: sticky; top: 66px;\n  }\n  .nav-list { display: flex; flex-direction: column; gap: 5px; }\n  .nav-btn {\n    width: 100%; text-align: left; background: transparent; color: var(--muted);\n    border: 1px solid transparent; border-radius: 11px; padding: 11px 12px;\n    font-size: 13.5px; font-weight: 600; cursor: pointer;\n    display: flex; align-items: center; gap: 10px; transition: 0.18s;\n  }\n  .nav-btn:hover { background: rgba(0, 240, 255, 0.06); color: var(--text); }\n  .nav-btn.active {\n    background: linear-gradient(90deg, rgba(0, 240, 255, 0.18), rgba(168, 85, 247, 0.08));\n    color: var(--cyan); border-color: rgba(0, 240, 255, 0.35);\n    box-shadow: inset 3px 0 0 var(--cyan);\n  }\n  .nav-ico { font-size: 16px; width: 22px; text-align: center; }\n  .pipe-card {\n    background: rgba(6, 12, 24, 0.9); border: 1px solid rgba(16, 185, 129, 0.25);\n    border-radius: 12px; padding: 11px; font-size: 11.5px; color: var(--muted);\n  }\n  .pipe-card b { color: var(--green); display: block; margin-bottom: 3px; font-size: 12px; }\n\n  /* GLASS PANELS */\n  .panel {\n    background: var(--glass); border: 1px solid var(--border);\n    border-radius: 16px; padding: 16px; backdrop-filter: blur(14px);\n    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35);\n  }\n  .panel-head {\n    display: flex; align-items: center; justify-content: space-between;\n    gap: 10px; flex-wrap: wrap; margin-bottom: 14px;\n    padding-bottom: 10px; border-bottom: 1px solid rgba(148, 163, 184, 0.12);\n  }\n  .panel-title { font-size: 16px; font-weight: 800; display: flex; align-items: center; gap: 8px; }\n  .section-lbl {\n    font-size: 11.5px; font-weight: 700; text-transform: uppercase;\n    letter-spacing: 0.7px; color: var(--muted); margin: 12px 0 7px;\n    display: flex; align-items: center; justify-content: space-between;\n  }\n\n  /* PRESET CHIPS */\n  .chip-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 10px; }\n  .chip {\n    background: rgba(14, 24, 46, 0.95); color: #bae6fd;\n    border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 999px;\n    padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.16s;\n  }\n  .chip:hover, .chip.active {\n    background: rgba(0, 240, 255, 0.18); border-color: var(--cyan); color: #fff;\n    box-shadow: 0 0 14px rgba(0, 240, 255, 0.22);\n  }\n\n  /* VOICE CARDS */\n  .voice-grid {\n    display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));\n    gap: 10px; margin: 10px 0 14px;\n  }\n  .voice-card {\n    background: rgba(8, 15, 30, 0.92); border: 1px solid rgba(148, 163, 184, 0.18);\n    border-radius: 13px; padding: 11px; cursor: pointer; transition: 0.18s;\n    position: relative; overflow: hidden;\n  }\n  .voice-card:hover { border-color: rgba(0, 240, 255, 0.5); transform: translateY(-1px); }\n  .voice-card.selected {\n    border-color: var(--cyan);\n    background: linear-gradient(155deg, rgba(0, 240, 255, 0.14), rgba(168, 85, 247, 0.1));\n    box-shadow: 0 0 20px rgba(0, 240, 255, 0.18);\n  }\n  .mini-wave { height: 26px; width: 100%; margin-bottom: 8px; opacity: 0.85; }\n  .vc-name { font-size: 13px; font-weight: 700; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n  .vc-meta { font-size: 11px; color: var(--muted); margin-top: 2px; display: flex; align-items: center; justify-content: space-between; }\n  .vc-tag {\n    font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 999px;\n    background: rgba(0, 240, 255, 0.14); color: var(--cyan); border: 1px solid rgba(0, 240, 255, 0.3);\n    margin-top: 6px; display: inline-block;\n  }\n  .vc-tag.v-purple { background: rgba(168, 85, 247, 0.16); color: #d8b4fe; border-color: rgba(168, 85, 247, 0.35); }\n  .vc-tag.v-amber { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border-color: rgba(245, 158, 11, 0.35); }\n\n  /* RIGHT DAW CONTROLS */\n  .knob-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin: 6px 0 14px; }\n  .knob-box {\n    display: flex; flex-direction: column; align-items: center; text-align: center;\n    background: rgba(7, 13, 26, 0.78); border: 1px solid rgba(148, 163, 184, 0.12);\n    border-radius: 12px; padding: 8px 4px; user-select: none; touch-action: none; cursor: ns-resize;\n  }\n  .knob-svg { width: 52px; height: 52px; }\n  .knob-lbl { font-size: 9.5px; font-weight: 700; color: var(--muted); letter-spacing: 0.4px; margin-top: 2px; }\n  .knob-val { font-size: 11px; font-weight: 800; color: var(--cyan); margin-top: 1px; }\n\n  .slider-row { margin-bottom: 11px; }\n  .slider-head { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 4px; }\n  .slider-head span:first-child { color: var(--muted); font-weight: 700; letter-spacing: 0.4px; }\n  .slider-head span:last-child { color: var(--cyan); font-weight: 800; font-family: monospace; }\n  input[type=range].cyber-range {\n    -webkit-appearance: none; width: 100%; height: 6px; border-radius: 999px;\n    background: linear-gradient(90deg, rgba(0,240,255,0.35), rgba(168,85,247,0.45));\n    outline: none;\n  }\n  input[type=range].cyber-range::-webkit-slider-thumb {\n    -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%;\n    background: #fff; border: 2.5px solid var(--cyan);\n    box-shadow: 0 0 10px var(--cyan); cursor: pointer;\n  }\n\n  /* TOGGLE SWITCHES */\n  .toggle-row {\n    display: flex; align-items: center; justify-content: space-between;\n    padding: 8px 10px; border-radius: 10px; margin-bottom: 7px;\n    background: rgba(7, 13, 26, 0.72); border: 1px solid rgba(148, 163, 184, 0.12);\n    font-size: 12px; font-weight: 600; color: #cbd5e1;\n  }\n  .switch { position: relative; display: inline-block; width: 40px; height: 22px; flex-shrink: 0; }\n  .switch input { opacity: 0; width: 0; height: 0; }\n  .sw-slider {\n    position: absolute; cursor: pointer; inset: 0; background: #1e293b;\n    border-radius: 999px; transition: 0.2s; border: 1px solid rgba(148,163,184,0.25);\n  }\n  .sw-slider:before {\n    content: ""; position: absolute; height: 16px; width: 16px; left: 2px; bottom: 2px;\n    background: #94a3b8; border-radius: 50%; transition: 0.2s;\n  }\n  .switch input:checked + .sw-slider {\n    background: linear-gradient(90deg, var(--cyan), var(--violet)); border-color: var(--cyan);\n  }\n  .switch input:checked + .sw-slider:before { transform: translateX(18px); background: #fff; }\n\n  /* SPECTRUM CANVAS */\n  .spectrum-wrap {\n    margin-top: 10px; background: rgba(5, 9, 19, 0.92);\n    border: 1px solid rgba(56, 189, 248, 0.18); border-radius: 12px;\n    padding: 8px; height: 82px; position: relative;\n  }\n  #spectrumCanvas { width: 100%; height: 100%; display: block; }\n\n  /* UPLOAD / MIC BOX */\n  .upload-zone {\n    border: 1.5px dashed rgba(0, 240, 255, 0.35); border-radius: 13px;\n    background: rgba(7, 13, 26, 0.75); padding: 14px; text-align: center;\n    margin-bottom: 10px;\n  }\n  .flex-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }\n  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }\n\n  /* STATUS BANNER */\n  .status-box {\n    margin-top: 10px; padding: 10px 13px; border-radius: 11px; font-size: 12.5px;\n    background: rgba(8, 16, 32, 0.92); border: 1px solid rgba(56, 189, 248, 0.22);\n    color: #cbd5e1; white-space: pre-wrap; line-height: 1.45;\n  }\n  .status-box.ok { border-color: rgba(16, 185, 129, 0.5); color: #a7f3d0; }\n  .status-box.err { border-color: rgba(244, 63, 94, 0.55); color: #fecdd3; }\n  .status-box.warn { border-color: rgba(245, 158, 11, 0.55); color: #fde68a; }\n\n  /* BOTTOM FIXED DAW PLAYER BAR */\n  .daw-player {\n    position: fixed; left: 12px; right: 12px; bottom: 10px; z-index: 60;\n    background: rgba(8, 13, 26, 0.95); backdrop-filter: blur(20px);\n    border: 1px solid rgba(0, 240, 255, 0.3); border-radius: 16px;\n    padding: 10px 16px;\n    box-shadow: 0 -10px 45px rgba(0, 0, 0, 0.75), 0 0 28px rgba(0, 240, 255, 0.12);\n    max-width: 1676px; margin: 0 auto;\n  }\n  .player-top {\n    display: flex; align-items: center; justify-content: space-between;\n    gap: 10px; margin-bottom: 6px; font-size: 11.5px; color: var(--muted);\n  }\n  .player-main {\n    display: grid; grid-template-columns: auto minmax(180px, 1fr) 170px auto;\n    gap: 14px; align-items: center;\n  }\n  .transport-btns { display: flex; align-items: center; gap: 6px; }\n  .t-btn {\n    width: 36px; height: 36px; border-radius: 10px; border: 1px solid rgba(148,163,184,0.22);\n    background: rgba(15, 25, 48, 0.9); color: #e2e8f0; cursor: pointer;\n    display: inline-flex; align-items: center; justify-content: center; font-size: 14px;\n    transition: 0.15s;\n  }\n  .t-btn:hover { border-color: var(--cyan); color: var(--cyan); }\n  .t-btn.play-main {\n    width: 42px; height: 42px; border-radius: 12px; border: none; color: #030a14;\n    background: linear-gradient(135deg, var(--cyan), var(--violet));\n    font-size: 16px; font-weight: 900; box-shadow: 0 0 18px rgba(0, 240, 255, 0.38);\n  }\n  .wave-wrap {\n    height: 48px; background: rgba(4, 8, 18, 0.95);\n    border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 10px;\n    overflow: hidden; cursor: pointer; position: relative;\n  }\n  #waveformCanvas { width: 100%; height: 100%; display: block; }\n  .vu-wrap { display: flex; flex-direction: column; gap: 4px; }\n  .vu-bar-bg {\n    height: 9px; background: #0f172a; border-radius: 4px; overflow: hidden;\n    border: 1px solid rgba(148,163,184,0.15);\n  }\n  .vu-fill {\n    height: 100%; width: 4%;\n    background: linear-gradient(90deg, #10b981 0%, #22d3ee 55%, #f59e0b 82%, #f43f5e 100%);\n    transition: width 0.06s linear;\n  }\n  .vu-scale { display: flex; justify-content: space-between; font-size: 9.5px; color: var(--dim); font-family: monospace; }\n  .dl-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }\n  .btn-dl {\n    padding: 9px 14px; border-radius: 10px; font-size: 12px; font-weight: 800; cursor: pointer;\n    border: none; color: #030a14; background: linear-gradient(90deg, #00f0ff, #38bdf8);\n    text-decoration: none; display: inline-flex; align-items: center; gap: 5px;\n  }\n  .btn-dl.mp3 { background: rgba(168, 85, 247, 0.2); color: #e9d5ff; border: 1px solid rgba(168, 85, 247, 0.5); }\n  .btn-dl.disabled { opacity: 0.4; pointer-events: none; }\n\n  .view-pane { display: none; }\n  .view-pane.active { display: block; }\n\n  .item-row {\n    display: flex; align-items: center; justify-content: space-between; gap: 10px;\n    padding: 10px 12px; border-radius: 11px; margin-bottom: 8px;\n    background: rgba(8, 15, 30, 0.9); border: 1px solid rgba(148, 163, 184, 0.16);\n  }\n  .item-row b { font-size: 13px; color: #f8fafc; }\n  .item-row small { display: block; font-size: 11px; color: var(--muted); }\n\n  @media (max-width: 1120px) {\n    .daw-layout { grid-template-columns: 200px minmax(0, 1fr); }\n    .right-panel { grid-column: 1 / -1; }\n  }\n  @media (max-width: 820px) {\n    .menu-toggle { display: inline-flex; }\n    .daw-layout { grid-template-columns: 1fr; padding: 10px; padding-bottom: 175px; }\n    .sidebar {\n      display: none; position: fixed; left: 10px; right: 10px; top: 62px; z-index: 80;\n      box-shadow: 0 25px 60px rgba(0,0,0,0.85);\n    }\n    .sidebar.open { display: flex; }\n    .player-main { grid-template-columns: 1fr; gap: 8px; }\n    .vu-wrap { display: none; }\n    .grid-2 { grid-template-columns: 1fr; }\n  }\n</style>\n</head>\n<body>\n\n<!-- OPTIONAL LOGIN SCREEN (Only shown if STUDIO_LOCK=1) -->\n<div id="loginOverlay">\n  <div class="login-card">\n    <div class="login-logo">\n      <div class="logo-orb">🎙️</div>\n      <div>\n        <div class="login-title">AI VOICE STUDIO <span style="color:var(--cyan)">PRO</span></div>\n        <div class="login-sub">CYBER DAW v5 • XTTS Clone • 300+ Neural • Gemini</div>\n      </div>\n    </div>\n    <div class="inp-group">\n      <label>Username</label>\n      <input id="loginUser" class="cyber-input" value="studio_user" autocomplete="username" />\n    </div>\n    <div class="inp-group">\n      <label>Password</label>\n      <input id="loginPass" class="cyber-input" type="password" placeholder="अपना परमानेंट पासवर्ड डालें..." autocomplete="current-password" />\n    </div>\n    <button id="loginBtn" class="btn-neon" onclick="doLogin()">🔐 UNLOCK STUDIO DAW</button>\n    <div style="font-size:11.5px;color:var(--muted);text-align:center;margin-top:10px;">✅ एक बार लॉग-इन करने पर आपके इस डिवाइस पर याद रहेगा।</div>\n    <div id="loginErr" class="status-box err" style="display:none;margin-top:12px;"></div>\n  </div>\n</div>\n\n<!-- MAIN APP SHELL -->\n<div id="appShell">\n  <header class="topbar">\n    <div class="brand-wrap">\n      <button class="menu-toggle" onclick="toggleSidebar()">☰</button>\n      <div class="logo-orb" style="width:34px;height:34px;font-size:17px;border-radius:10px;">🎙️</div>\n      <span class="brand-name">AI VOICE STUDIO PRO</span>\n      <span class="badge-pro">CYBER DAW v5.2</span>\n    </div>\n    <div class="telemetry-strip">\n      <span class="pill" id="pillGpu"><span class="dot dot-amber"></span> Checking GPU...</span>\n      <span class="pill" id="pillApis"><span class="dot dot-cyan"></span> APIs Loading...</span>\n      <span class="pill" id="pillSys">CPU --% • RAM --</span>\n      <button class="btn-ghost" id="lockBtn" style="display:none;padding:5px 10px;font-size:11.5px;" onclick="logout()">🔒 Lock</button>\n    </div>\n  </header>\n\n  <div class="daw-layout">\n    <!-- LEFT SIDEBAR -->\n    <aside class="sidebar" id="sidebar">\n      <div class="nav-list">\n        <button class="nav-btn active" data-view="xtts" onclick="switchView(\'xtts\', this)"><span class="nav-ico">🧬</span> XTTS Voice Clone</button>\n        <button class="nav-btn" data-view="neural" onclick="switchView(\'neural\', this)"><span class="nav-ico">🌐</span> Neural 300+</button>\n        <button class="nav-btn" data-view="gemini" onclick="switchView(\'gemini\', this)"><span class="nav-ico">✨</span> Gemini Studio (3K)</button>\n        <button class="nav-btn" data-view="script" onclick="switchView(\'script\', this)"><span class="nav-ico">✍️</span> OpenRouter Script</button>\n        <button class="nav-btn" data-view="library" onclick="switchView(\'library\', this)"><span class="nav-ico">📂</span> Voice Library</button>\n        <button class="nav-btn" data-view="history" onclick="switchView(\'history\', this)"><span class="nav-ico">🎛️</span> Takes & History</button>\n        <button class="nav-btn" data-view="settings" onclick="switchView(\'settings\', this)"><span class="nav-ico">⚙️</span> API Keys & System</button>\n      </div>\n      <div class="pipe-card" id="pipeStatus">\n        <b>⚡ Pipeline v5.2-DAW</b>\n        Checking engine...\n      </div>\n    </aside>\n\n    <!-- CENTER WORKSPACE -->\n    <main class="panel">\n\n      <!-- VIEW 1: XTTS VOICE CLONE PRO -->\n      <section id="view-xtts" class="view-pane active">\n        <div class="panel-head">\n          <div class="panel-title">🧬 XTTS Voice Clone <span style="color:var(--cyan);font-size:12px;font-weight:700;">PRO ENGINE</span></div>\n          <div class="flex-row">\n            <span class="pill" id="xttsBadge"><span class="dot dot-amber"></span> Checking XTTS...</span>\n            <button class="btn-ghost" id="btnInstallXtts" onclick="installXTTS()">⚙️ 1-Click Install XTTS</button>\n          </div>\n        </div>\n        <div id="xttsInstallBox" class="status-box warn" style="display:none;margin-top:0;margin-bottom:12px;"></div>\n\n        <div class="section-lbl"><span>Preset Emotion & Style</span><span style="color:var(--cyan);font-size:11px;">1-Tap Sync with DAW Panel →</span></div>\n        <div class="chip-row">\n          <button class="chip active" onclick="applyXttsPreset(\'natural\', this)">🎯 Natural Clone</button>\n          <button class="chip" onclick="applyXttsPreset(\'explainer\', this)">🔥 YouTube Explainer</button>\n          <button class="chip" onclick="applyXttsPreset(\'suspense\', this)">🎬 Deep Suspense</button>\n          <button class="chip" onclick="applyXttsPreset(\'stable\', this)">🧘 Clear & Stable</button>\n          <button class="chip" onclick="applyXttsPreset(\'shorts\', this)">⚡ Fast Shorts</button>\n        </div>\n\n        <div class="section-lbl">\n          <span>Reference Voice Source (Saved Profile OR Upload / Mic Record)</span>\n          <select id="xttsLang" class="cyber-select" style="width:auto;padding:5px 10px;font-size:12px;">\n            <option value="hi">🇮🇳 Hindi / Hinglish (hi)</option>\n            <option value="en">🇺🇸 English (en)</option>\n            <option value="ar">Arabic (ar)</option>\n            <option value="es">Spanish (es)</option>\n            <option value="fr">French (fr)</option>\n            <option value="de">German (de)</option>\n          </select>\n        </div>\n\n        <div class="voice-grid" id="xttsProfileCards"></div>\n\n        <div class="upload-zone">\n          <div class="flex-row" style="justify-content:center;">\n            <label class="btn-ghost" style="cursor:pointer;">\n              📁 ऑडियो क्लिप अपलोड करें (10–30s)\n              <input id="xttsFileInput" type="file" accept="audio/*" style="display:none;" onchange="onRefFilePicked(this)" />\n            </label>\n            <button class="btn-ghost" id="micRecBtn" onclick="toggleMicRecord()">🎤 माइक से रिकॉर्ड करें</button>\n            <input id="saveProfileName" class="cyber-input" style="width:180px;padding:8px 10px;font-size:12.5px;" placeholder="नाम: Kaushik_Main" />\n            <button class="btn-ghost" onclick="saveVoiceProfile()">💾 Drive में सेव करें</button>\n          </div>\n          <div id="refPickedInfo" style="font-size:11.5px;color:var(--muted);margin-top:8px;">\n            ऊपर कोई सेव प्रोफाइल चुनें, या 10–30 सेकंड की बिना म्यूज़िक वाली साफ़ ऑडियो क्लिप अपलोड/रिकॉर्ड करें।\n          </div>\n        </div>\n\n        <div class="section-lbl">\n          <span>Advanced Script Editor (Smart Chunking for Long Hindi/English Scripts)</span>\n          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample(\'xttsScript\')">📝 सैंपल स्क्रिप्ट</button>\n        </div>\n        <textarea id="xttsScript" class="cyber-textarea" placeholder="यहाँ अपनी हिंदी या अंग्रेज़ी स्क्रिप्ट पेस्ट करें..." oninput="updateStats(\'xttsScript\',\'xttsStats\',5000)"></textarea>\n        <div id="xttsStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>\n\n        <button id="btnGenXtts" class="btn-neon" onclick="generateXTTS()">⚡ GENERATE CUSTOM CLONE VOICE (XTTS PRO)</button>\n        <div id="xttsStatus" class="status-box" style="display:none;"></div>\n      </section>\n\n      <!-- VIEW 2: MICROSOFT NEURAL 300+ -->\n      <section id="view-neural" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">🌐 Microsoft Neural <span style="color:var(--cyan);font-size:12px;">300+ FREE VOICES</span></div>\n          <span class="pill" id="edgeCountPill"><span class="dot dot-cyan"></span> Loading voices...</span>\n        </div>\n\n        <div class="section-lbl"><span>Quick Style Presets</span></div>\n        <div class="chip-row">\n          <button class="chip active" onclick="applyEdgePreset(6,0,this)">🔥 Fact Explainer</button>\n          <button class="chip" onclick="applyEdgePreset(14,2,this)">⚡ Fast Shorts</button>\n          <button class="chip" onclick="applyEdgePreset(-8,-8,this)">🎬 Suspense Deep</button>\n          <button class="chip" onclick="applyEdgePreset(-10,-2,this)">🧘 Calm Story</button>\n          <button class="chip" onclick="applyEdgePreset(0,0,this)">🎯 Default Natural</button>\n        </div>\n\n        <div class="section-lbl"><span>Popular Hindi & Multilingual Voices (1-Tap Select)</span></div>\n        <div class="voice-grid" id="edgeQuickCards"></div>\n\n        <div class="grid-2" style="margin-bottom:10px;">\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">कैटेगरी फ़िल्टर</label>\n            <select id="edgeCat" class="cyber-select" onchange="filterEdgeVoices()">\n              <option value="best">Hindi & Multilingual (हिंदी के लिए बेस्ट)</option>\n              <option value="hi">Hindi Only (hi-IN)</option>\n              <option value="multi">Multilingual (Hindi Supported)</option>\n              <option value="in">All Indian Languages</option>\n              <option value="all">All 300+ Global Voices</option>\n            </select>\n          </div>\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">आवाज़ सर्च करें</label>\n            <input id="edgeSearch" class="cyber-input" placeholder="Madhur, Swara, Andrew, Brian..." oninput="filterEdgeVoices()" />\n          </div>\n        </div>\n\n        <div style="margin-bottom:12px;">\n          <label style="font-size:11px;color:var(--muted);font-weight:700;">चुनी हुई आवाज़ (300+ लिस्ट)</label>\n          <select id="edgeVoiceSelect" class="cyber-select" onchange="syncEdgeCardSelection()"></select>\n        </div>\n\n        <div class="section-lbl">\n          <span>Hindi / English Script</span>\n          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample(\'edgeScript\')">📝 सैंपल स्क्रिप्ट</button>\n        </div>\n        <textarea id="edgeScript" class="cyber-textarea" placeholder="यहाँ अपनी स्क्रिप्ट लिखें..." oninput="updateStats(\'edgeScript\',\'edgeStats\',10000)"></textarea>\n        <div id="edgeStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>\n\n        <button id="btnGenEdge" class="btn-neon" onclick="generateEdge()">⚡ GENERATE MICROSOFT NEURAL VOICE</button>\n        <div id="edgeStatus" class="status-box" style="display:none;"></div>\n      </section>\n\n      <!-- VIEW 3: GEMINI STUDIO -->\n      <section id="view-gemini" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">✨ Gemini Studio <span style="color:var(--violet);font-size:12px;">30 VOICES • AUTO KEY-SWITCH</span></div>\n          <button class="btn-ghost" onclick="probeGeminiKeys()">🧪 सभी Keys टेस्ट करें</button>\n        </div>\n\n        <div class="section-lbl"><span>Emotion / Director Style</span></div>\n        <div class="chip-row">\n          <button class="chip" onclick="setGemStyle(\'Confident, crisp, engaging Hindi science and facts explainer narrator\', this)">🔥 Fact Explainer</button>\n          <button class="chip" onclick="setGemStyle(\'Deep, mysterious, suspenseful documentary narrator with dramatic pauses\', this)">🎬 Suspense</button>\n          <button class="chip" onclick="setGemStyle(\'High-energy, fast-paced, enthusiastic YouTube Shorts narrator\', this)">⚡ Energetic</button>\n          <button class="chip" onclick="setGemStyle(\'Warm, calm, soothing Hindi storytelling voice\', this)">🧘 Calm Story</button>\n        </div>\n\n        <div class="grid-2" style="margin-bottom:10px;">\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">Gemini आवाज़ (30 Studio Voices)</label>\n            <select id="gemVoice" class="cyber-select"></select>\n          </div>\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">मॉडल ID</label>\n            <select id="gemModel" class="cyber-select">\n              <option value="gemini-2.5-flash-preview-tts">gemini-2.5-flash-preview-tts (Fast)</option>\n              <option value="gemini-2.5-pro-preview-tts">gemini-2.5-pro-preview-tts (Pro)</option>\n            </select>\n          </div>\n        </div>\n\n        <div style="margin-bottom:10px;">\n          <label style="font-size:11px;color:var(--muted);font-weight:700;">कस्टम स्टाइल / इमोशन प्रॉम्प्ट (वैकल्पिक)</label>\n          <input id="gemStyle" class="cyber-input" placeholder="जैसे: energetic Hindi YouTube narrator with dramatic hook" />\n        </div>\n\n        <div class="section-lbl">\n          <span>Script (Max 4,000 chars)</span>\n          <button class="btn-ghost" style="padding:4px 9px;font-size:11px;" onclick="fillSample(\'gemScript\')">📝 सैंपल स्क्रिप्ट</button>\n        </div>\n        <textarea id="gemScript" class="cyber-textarea" placeholder="यहाँ अपनी स्क्रिप्ट लिखें..." oninput="updateStats(\'gemScript\',\'gemStats\',4000)"></textarea>\n        <div id="gemStats" style="font-size:11.5px;color:var(--muted);margin:6px 0 12px;display:flex;justify-content:space-between;"></div>\n\n        <button id="btnGenGem" class="btn-neon" onclick="generateGemini()">🎙️ GENERATE GEMINI VOICE (AUTO FAILOVER)</button>\n        <div id="gemStatus" class="status-box" style="display:none;"></div>\n      </section>\n\n      <!-- VIEW 4: OPENROUTER SCRIPT WRITER -->\n      <section id="view-script" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">✍️ OpenRouter AI Script Studio</div>\n          <span class="pill" id="orPill"><span class="dot dot-cyan"></span> Free Models Ready</span>\n        </div>\n        <div class="grid-2" style="margin-bottom:10px;">\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">OpenRouter Free Model</label>\n            <select id="orModel" class="cyber-select">\n              <option value="openrouter/free">openrouter/free (Auto Best Free)</option>\n              <option value="meta-llama/llama-3.3-70b-instruct:free">Llama 3.3 70B (Free)</option>\n              <option value="google/gemma-3-27b-it:free">Gemma 3 27B (Free)</option>\n              <option value="deepseek/deepseek-chat-v3-0324:free">DeepSeek V3 (Free)</option>\n              <option value="qwen/qwen3-32b:free">Qwen3 32B (Free)</option>\n            </select>\n          </div>\n          <div>\n            <label style="font-size:11px;color:var(--muted);font-weight:700;">स्क्रिप्ट स्टाइल</label>\n            <select id="orStyle" class="cyber-select">\n              <option>YouTube Shorts Science/Fact (45-60 sec, Fast Hook)</option>\n              <option>Suspense / Mystery Story (Dramatic Pauses)</option>\n              <option>Fix & Polish My Rough Hindi/Hinglish Script</option>\n              <option>Detailed YouTube Explainer (1.5 - 2 min)</option>\n            </select>\n          </div>\n        </div>\n        <div style="margin-bottom:10px;">\n          <label style="font-size:11px;color:var(--muted);font-weight:700;">टॉपिक या कच्ची स्क्रिप्ट लिखें</label>\n          <textarea id="orTopic" class="cyber-textarea" style="min-height:95px;" placeholder="जैसे: अंतरिक्ष में कोल्ड वेल्डिंग कैसे होती है? 45 सेकंड का धमाकेदार हिंदी शॉर्ट्स स्क्रिप्ट लिखो"></textarea>\n        </div>\n        <button id="btnGenScript" class="btn-neon" onclick="generateScript()">✨ GENERATE VIRAL VOICEOVER SCRIPT</button>\n        <div id="orStatus" class="status-box" style="display:none;"></div>\n        <div class="section-lbl"><span>तैयार वॉइसओवर स्क्रिप्ट</span></div>\n        <textarea id="orOutput" class="cyber-textarea" placeholder="यहाँ आपकी तैयार स्क्रिप्ट दिखेगी..."></textarea>\n        <div class="flex-row" style="margin-top:10px;">\n          <button class="btn-ghost" onclick="sendScriptTo(\'xtts\')">➡️ XTTS Clone में भेजें</button>\n          <button class="btn-ghost" onclick="sendScriptTo(\'neural\')">➡️ Neural 300+ में भेजें</button>\n          <button class="btn-ghost" onclick="sendScriptTo(\'gemini\')">➡️ Gemini में भेजें</button>\n        </div>\n      </section>\n\n      <!-- VIEW 5: VOICE LIBRARY -->\n      <section id="view-library" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">📂 Google Drive Voice Library</div>\n          <button class="btn-ghost" onclick="refreshProfiles()">🔄 रिफ्रेश</button>\n        </div>\n        <p style="font-size:12.5px;color:var(--muted);margin-top:0;">\n          यहाँ आपकी Google Drive (`/AI_Voice_Studio/custom_voices`) में सेव की हुई सभी कस्टम आवाज़ें दिखती हैं — 1 क्लिक में सुनें या XTTS Clone में लोड करें।\n        </p>\n        <div id="libraryList"></div>\n      </section>\n\n      <!-- VIEW 6: HISTORY -->\n      <section id="view-history" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">🎛️ Session Takes & Export History</div>\n          <button class="btn-ghost" onclick="refreshHistory()">🔄 रिफ्रेश</button>\n        </div>\n        <div id="historyList"><div style="color:var(--muted);font-size:13px;">अभी तक इस सेशन में कोई ऑडियो नहीं बना है।</div></div>\n      </section>\n\n      <!-- VIEW 7: API KEYS & SYSTEM -->\n      <section id="view-settings" class="view-pane">\n        <div class="panel-head">\n          <div class="panel-title">⚙️ Multi-Key API Vault & System</div>\n          <button class="btn-ghost" onclick="saveRuntimeKeys()">💾 सेशन में सेव करें</button>\n        </div>\n        <p style="font-size:12.5px;color:var(--muted);margin-top:0;">\n          Colab Secrets (`🔑`) में सेव की हुई Keys अपने आप जुड़ जाती हैं। आप नीचे 3 एक्स्ट्रा **Gemini Backup Keys** और **OpenRouter Key** सीधे डाल सकते हैं।\n        </p>\n        <div class="inp-group"><label>Gemini API Key 1 (Extra / Override)</label><input id="setGem1" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>\n        <div class="inp-group"><label>Gemini API Key 2 (Backup)</label><input id="setGem2" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>\n        <div class="inp-group"><label>Gemini API Key 3 (Backup)</label><input id="setGem3" class="cyber-input" type="password" placeholder="AIzaSy..." /></div>\n        <div class="inp-group"><label>OpenRouter API Key (Extra / Override)</label><input id="setOrKey" class="cyber-input" type="password" placeholder="sk-or-v1-..." /></div>\n        <div class="flex-row">\n          <button class="btn-neon" style="width:auto;" onclick="saveRuntimeKeys()">💾 Save Keys</button>\n          <button class="btn-ghost" onclick="probeGeminiKeys()">🧪 Test All Gemini Keys</button>\n        </div>\n        <div id="settingsStatus" class="status-box" style="display:none;"></div>\n        <div style="margin-top:18px;padding-top:14px;border-top:1px solid rgba(148,163,184,0.16);">\n          <div class="section-lbl" style="margin-top:0;"><span>🔐 Permanent Studio Password</span><span id="pwdSourceBadge" style="color:var(--cyan);font-size:11px;"></span></div>\n          <p style="font-size:12px;color:var(--muted);margin-top:0;">\n            यहाँ से अपना हमेशा का एक ही पासवर्ड सेट कर सकते हैं (Google Drive में सेव रहता है, कभी अपने आप नहीं बदलेगा)।\n          </p>\n          <div class="grid-2" style="margin-bottom:10px;">\n            <input id="newStudioPass" class="cyber-input" type="password" placeholder="नया परमानेंट पासवर्ड (कम से कम 4 अक्षर)" />\n            <button class="btn-ghost" onclick="changeStudioPassword()">🔑 पासवर्ड अपडेट करें</button>\n          </div>\n          <div id="pwdStatus" class="status-box" style="display:none;"></div>\n        </div>\n      </section>\n    </main>\n\n    <!-- RIGHT STUDIO DAW CONTROLS PANEL -->\n    <aside class="panel right-panel">\n      <div class="panel-head" style="margin-bottom:10px;padding-bottom:8px;">\n        <div class="panel-title" style="font-size:13.5px;letter-spacing:0.6px;">🎚️ STUDIO DAW CONTROLS</div>\n        <span class="pill" style="padding:3px 8px;font-size:10px;"><span class="dot dot-cyan"></span> MASTERING</span>\n      </div>\n\n      <div class="knob-grid">\n        <div class="knob-box" data-knob="gain" data-min="-6" data-max="6" data-step="0.5" data-val="0.5" data-unit="dB">\n          <svg class="knob-svg" viewBox="0 0 60 60"></svg>\n          <div class="knob-lbl">GAIN</div>\n          <div class="knob-val" id="kv-gain">+0.5 dB</div>\n        </div>\n        <div class="knob-box" data-knob="warmth" data-min="0" data-max="100" data-step="5" data-val="25" data-unit="%">\n          <svg class="knob-svg" viewBox="0 0 60 60"></svg>\n          <div class="knob-lbl">WARMTH</div>\n          <div class="knob-val" id="kv-warmth">25%</div>\n        </div>\n        <div class="knob-box" data-knob="clarity" data-min="0" data-max="100" data-step="5" data-val="30" data-unit="%">\n          <svg class="knob-svg" viewBox="0 0 60 60"></svg>\n          <div class="knob-lbl">CLARITY</div>\n          <div class="knob-val" id="kv-clarity">30%</div>\n        </div>\n        <div class="knob-box" data-knob="rep" data-min="2" data-max="10" data-step="0.5" data-val="5.5" data-unit="">\n          <svg class="knob-svg" viewBox="0 0 60 60"></svg>\n          <div class="knob-lbl">STUTTER</div>\n          <div class="knob-val" id="kv-rep">5.5</div>\n        </div>\n      </div>\n\n      <div class="slider-row">\n        <div class="slider-head"><span>SPEED</span><span id="sv-speed">1.00x</span></div>\n        <input id="sl-speed" class="cyber-range" type="range" min="0.75" max="1.35" step="0.02" value="1.00" oninput="syncSliders()" />\n      </div>\n      <div class="slider-row">\n        <div class="slider-head"><span>PITCH (Neural)</span><span id="sv-pitch">0 Hz</span></div>\n        <input id="sl-pitch" class="cyber-range" type="range" min="-24" max="24" step="1" value="0" oninput="syncSliders()" />\n      </div>\n      <div class="slider-row">\n        <div class="slider-head"><span>EMOTION / TEMP</span><span id="sv-temp">0.65</span></div>\n        <input id="sl-temp" class="cyber-range" type="range" min="0.25" max="0.95" step="0.05" value="0.65" oninput="syncSliders()" />\n      </div>\n      <div class="slider-row">\n        <div class="slider-head"><span>PAUSE DURATION</span><span id="sv-pause">0.25s</span></div>\n        <input id="sl-pause" class="cyber-range" type="range" min="0.10" max="0.80" step="0.05" value="0.25" oninput="syncSliders()" />\n      </div>\n\n      <div class="toggle-row">\n        <span>🎙️ Studio Broadcast Polish (EQ)</span>\n        <label class="switch"><input id="tg-polish" type="checkbox" checked /><span class="sw-slider"></span></label>\n      </div>\n      <div class="toggle-row">\n        <span>🧹 Auto-Noise Reduction (Ref)</span>\n        <label class="switch"><input id="tg-clean" type="checkbox" checked /><span class="sw-slider"></span></label>\n      </div>\n      <div class="toggle-row">\n        <span>⚡ YouTube -15 LUFS Loudness</span>\n        <label class="switch"><input id="tg-loud" type="checkbox" checked /><span class="sw-slider"></span></label>\n      </div>\n\n      <div class="section-lbl" style="margin-top:8px;"><span>Live Spectrum Analyzer</span><span id="specMode" style="color:var(--cyan);font-size:10px;">IDLE</span></div>\n      <div class="spectrum-wrap">\n        <canvas id="spectrumCanvas"></canvas>\n      </div>\n    </aside>\n  </div>\n\n  <!-- BOTTOM FIXED DAW AUDIO PLAYER -->\n  <footer class="daw-player">\n    <div class="player-top">\n      <div><b style="color:#f8fafc;letter-spacing:0.5px;">DAW AUDIO PLAYER & MASTERING BAR</b> &nbsp;•&nbsp; <span id="nowPlayingTitle" style="color:var(--cyan);">कोई ऑडियो लोड नहीं है</span></div>\n      <div style="font-family:monospace;color:#cbd5e1;" id="timeDisplay">00:00 / 00:00</div>\n    </div>\n    <div class="player-main">\n      <div class="transport-btns">\n        <button class="t-btn" title="Restart" onclick="seekZero()">⏮</button>\n        <button class="t-btn play-main" id="btnPlayPause" onclick="togglePlay()">▶</button>\n        <button class="t-btn" title="Loop" id="btnLoop" onclick="toggleLoop()">🔁</button>\n        <button class="t-btn" title="Playback Speed" id="btnRate" onclick="cyclePlaybackRate()" style="font-size:11px;font-weight:800;">1x</button>\n      </div>\n      <div class="wave-wrap" id="waveWrap" onclick="seekWaveform(event)">\n        <canvas id="waveformCanvas"></canvas>\n      </div>\n      <div class="vu-wrap">\n        <div class="vu-bar-bg"><div class="vu-fill" id="vuL"></div></div>\n        <div class="vu-bar-bg"><div class="vu-fill" id="vuR"></div></div>\n        <div class="vu-scale"><span>-48dB</span><span>-24dB</span><span>-6dB</span><span>0dB</span></div>\n      </div>\n      <div class="dl-group">\n        <select id="exportFmt" class="cyber-select" style="width:auto;padding:8px 10px;font-size:12px;">\n          <option value="WAV">WAV 24kHz Lossless</option>\n          <option value="MP3">MP3 192kbps</option>\n        </select>\n        <a id="dlWavBtn" class="btn-dl disabled" href="#" download>⬇ WAV</a>\n        <a id="dlMp3Btn" class="btn-dl mp3 disabled" href="#" download>⬇ MP3</a>\n      </div>\n    </div>\n    <audio id="mainAudio" crossorigin="anonymous" style="display:none;"></audio>\n  </footer>\n</div>\n\n<script>\nconst STATE = {\n  token: localStorage.getItem(\'studio_daw_token\') || \'\',\n  authRequired: false,\n  allEdgeVoices: [],\n  geminiVoices: [],\n  profiles: [],\n  selectedProfile: \'\',\n  pickedFile: null,\n  recordedBlob: null,\n  mediaRec: null,\n  recChunks: [],\n  knobs: { gain: 0.5, warmth: 25, clarity: 30, rep: 5.5 },\n  currentTake: null,\n  wavePeaks: [],\n  audioCtx: null,\n  analyser: null,\n  sourceNode: null,\n  rates: [1, 1.25, 1.5, 0.85],\n  rateIdx: 0\n};\n\nfunction authHeaders(extra = {}) {\n  return Object.assign({\n    \'X-Studio-Token\': STATE.token,\n    \'ngrok-skip-browser-warning\': \'true\'\n  }, extra);\n}\n\nasync function apiFetch(url, opts = {}) {\n  opts.headers = authHeaders(opts.headers || {});\n  const r = await fetch(url, opts);\n  if (r.status === 401 && STATE.authRequired) {\n    logout();\n    throw new Error(\'Session expired — कृपया दोबारा लॉग-इन करें।\');\n  }\n  return r;\n}\n\nasync function checkModeAndStart() {\n  try {\n    const r = await fetch(\'/api/mode\', { headers: { \'ngrok-skip-browser-warning\': \'true\' } });\n    const m = await r.json();\n    STATE.authRequired = !!m.auth_required;\n    document.getElementById(\'lockBtn\').style.display = STATE.authRequired ? \'inline-flex\' : \'none\';\n    if (!STATE.authRequired) {\n      bootApp();\n    } else if (STATE.token) {\n      bootApp();\n    } else {\n      document.getElementById(\'loginOverlay\').style.display = \'flex\';\n    }\n  } catch (e) {\n    bootApp();\n  }\n}\n\nasync function doLogin() {\n  const u = document.getElementById(\'loginUser\').value.trim();\n  const p = document.getElementById(\'loginPass\').value.trim();\n  const errBox = document.getElementById(\'loginErr\');\n  errBox.style.display = \'none\';\n  try {\n    const r = await fetch(\'/api/login\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify({ username: u, password: p })\n    });\n    const d = await r.json();\n    if (!r.ok || !d.token) {\n      errBox.textContent = d.detail || \'गलत Username या Password!\';\n      errBox.style.display = \'block\';\n      return;\n    }\n    STATE.token = d.token;\n    localStorage.setItem(\'studio_daw_token\', d.token);\n    bootApp();\n  } catch (e) {\n    errBox.textContent = \'कनेक्शन एरर: \' + e.message;\n    errBox.style.display = \'block\';\n  }\n}\n\ndocument.getElementById(\'loginPass\').addEventListener(\'keydown\', e => { if (e.key === \'Enter\') doLogin(); });\n\nfunction logout() {\n  STATE.token = \'\';\n  localStorage.removeItem(\'studio_daw_token\');\n  document.getElementById(\'appShell\').style.display = \'none\';\n  document.getElementById(\'loginOverlay\').style.display = \'flex\';\n}\n\nasync function bootApp() {\n  try {\n    const r = await apiFetch(\'/api/bootstrap\');\n    if (!r.ok) throw new Error(\'Auth\');\n    const d = await r.json();\n    document.getElementById(\'loginOverlay\').style.display = \'none\';\n    document.getElementById(\'appShell\').style.display = \'flex\';\n\n    STATE.allEdgeVoices = d.edge_voices || [];\n    STATE.geminiVoices = d.gemini_voices || [];\n    STATE.profiles = d.profiles || [];\n\n    const gv = document.getElementById(\'gemVoice\');\n    gv.innerHTML = STATE.geminiVoices.map(v => `<option value="${v}">${v}</option>`).join(\'\');\n\n    renderEdgeQuickCards();\n    filterEdgeVoices();\n    renderProfiles();\n    updateTelemetry(d.status);\n    refreshHistory();\n    initKnobs();\n    syncSliders();\n    drawIdleWaveform();\n    startSpectrumLoop();\n    updateStats(\'xttsScript\',\'xttsStats\',5000);\n    updateStats(\'edgeScript\',\'edgeStats\',10000);\n    updateStats(\'gemScript\',\'gemStats\',4000);\n\n    if (!window._telTimer) {\n      window._telTimer = setInterval(pollTelemetry, 7000);\n    }\n  } catch (e) {\n    if (STATE.authRequired) logout();\n  }\n}\n\nasync function pollTelemetry() {\n  try {\n    const r = await apiFetch(\'/api/status\');\n    const d = await r.json();\n    updateTelemetry(d);\n  } catch (e) {}\n}\n\nfunction updateTelemetry(st) {\n  if (!st) return;\n  const gpuPill = document.getElementById(\'pillGpu\');\n  if (st.gpu_ok) {\n    gpuPill.innerHTML = `<span class="dot dot-green"></span> ${st.gpu_name} • ${st.gpu_vram || \'CUDA\'}`;\n  } else {\n    gpuPill.innerHTML = `<span class="dot dot-amber"></span> CPU Mode (Switch to T4 for Fast XTTS)`;\n  }\n  const apisPill = document.getElementById(\'pillApis\');\n  apisPill.innerHTML = `<span class="dot dot-cyan"></span> Gemini: ${st.gemini_keys}K • Neural: ${st.edge_count} • OR: ${st.has_openrouter ? \'OK\' : \'Off\'}`;\n  document.getElementById(\'pillSys\').textContent = `CPU ${st.cpu_pct}% • RAM ${st.ram_used}/${st.ram_total}GB`;\n  document.getElementById(\'edgeCountPill\').innerHTML = `<span class="dot dot-green"></span> ${st.edge_count} Voices Loaded`;\n\n  const xb = document.getElementById(\'xttsBadge\');\n  if (st.xtts_ready) {\n    xb.innerHTML = `<span class="dot dot-green"></span> XTTS v2 Ready (${st.gpu_ok ? \'GPU\' : \'CPU\'})`;\n    document.getElementById(\'btnInstallXtts\').textContent = \'🔄 Re-Check / Repair XTTS\';\n  } else {\n    xb.innerHTML = `<span class="dot dot-red"></span> XTTS Not Installed`;\n  }\n  const psb = document.getElementById(\'pwdSourceBadge\');\n  if (psb && st.pwd_source) psb.textContent = st.pwd_source;\n  document.getElementById(\'pipeStatus\').innerHTML = `\n    <b>⚡ Pipeline v5.2-DAW</b>\n    Access: ${STATE.authRequired ? \'Locked 🔒\' : \'Direct Open ⚡\'}<br/>\n    Engine: ${st.xtts_ready ? \'XTTS Ready ✅\' : \'Install XTTS ⚠️\'}<br/>\n    Hardware: ${st.gpu_ok ? st.gpu_name : \'CPU Runtime\'}<br/>\n    Keys: ${st.gemini_keys} Gemini • ${st.has_openrouter ? \'OpenRouter ✅\' : \'OR Optional\'}\n  `;\n}\n\nfunction switchView(name, btn) {\n  document.querySelectorAll(\'.view-pane\').forEach(el => el.classList.remove(\'active\'));\n  document.querySelectorAll(\'.nav-btn\').forEach(el => el.classList.remove(\'active\'));\n  const target = document.getElementById(\'view-\' + name);\n  if (target) target.classList.add(\'active\');\n  if (btn) btn.classList.add(\'active\');\n  else {\n    const b = document.querySelector(`.nav-btn[data-view="${name}"]`);\n    if (b) b.classList.add(\'active\');\n  }\n  document.getElementById(\'sidebar\').classList.remove(\'open\');\n  if (name === \'library\') refreshProfiles();\n  if (name === \'history\') refreshHistory();\n}\nfunction toggleSidebar() { document.getElementById(\'sidebar\').classList.toggle(\'open\'); }\n\nfunction miniWaveSVG(seed, colorA, colorB) {\n  let bars = \'\';\n  for (let i = 0; i < 28; i++) {\n    const h = 4 + Math.abs(Math.sin(i * 0.6 + seed) * Math.cos(i * 0.25 + seed * 2)) * 20;\n    const y = (26 - h) / 2;\n    const x = i * 6.5;\n    bars += `<rect x="${x}" y="${y.toFixed(1)}" width="3.5" height="${h.toFixed(1)}" rx="1.7" fill="url(#wg${seed})" />`;\n  }\n  return `<svg class="mini-wave" viewBox="0 0 182 26" preserveAspectRatio="none">\n    <defs><linearGradient id="wg${seed}" x1="0" x2="1" y1="0" y2="0"><stop offset="0%" stop-color="${colorA}"/><stop offset="100%" stop-color="${colorB}"/></linearGradient></defs>\n    ${bars}\n  </svg>`;\n}\n\nfunction renderProfiles() {\n  const grid = document.getElementById(\'xttsProfileCards\');\n  const lib = document.getElementById(\'libraryList\');\n  if (!STATE.profiles.length) {\n    grid.innerHTML = `<div class="voice-card selected" style="grid-column:1/-1;cursor:default;">\n      <div class="vc-name">🎤 अभी कोई सेव प्रोफाइल नहीं है</div>\n      <div class="vc-meta">नीचे 10–30 सेकंड की साफ़ ऑडियो क्लिप अपलोड/रिकॉर्ड करें और "Drive में सेव करें" दबाएं।</div>\n    </div>`;\n    lib.innerHTML = `<div style="color:var(--muted);font-size:13px;">अभी कोई सेव प्रोफाइल नहीं है। XTTS Clone टैब से अपनी पहली आवाज़ सेव करें।</div>`;\n    return;\n  }\n  if (!STATE.selectedProfile || !STATE.profiles.find(p => p.name === STATE.selectedProfile)) {\n    STATE.selectedProfile = STATE.profiles[0].name;\n  }\n  grid.innerHTML = STATE.profiles.map((p, idx) => `\n    <div class="voice-card ${STATE.selectedProfile === p.name ? \'selected\' : \'\'}" onclick="selectProfile(\'${p.name}\')">\n      ${miniWaveSVG(idx + 1, \'#00f0ff\', \'#a855f7\')}\n      <div class="vc-name">Custom: ${p.name}</div>\n      <div class="vc-meta"><span>Saved WAV</span><span>${p.size_kb} KB</span></div>\n      <span class="vc-tag">User Clone</span>\n    </div>\n  `).join(\'\');\n\n  lib.innerHTML = STATE.profiles.map(p => `\n    <div class="item-row">\n      <div><b>🧬 ${p.name}</b><small>Google Drive • ${p.size_kb} KB WAV</small></div>\n      <div class="flex-row">\n        <button class="btn-ghost" onclick="playProfileSample(\'${p.name}\')">▶ सुनें</button>\n        <button class="btn-ghost" onclick="useProfileInXtts(\'${p.name}\')">⚡ Clone में चुनें</button>\n        <button class="btn-ghost btn-danger" onclick="deleteProfile(\'${p.name}\')">🗑️</button>\n      </div>\n    </div>\n  `).join(\'\');\n}\n\nfunction selectProfile(name) {\n  STATE.selectedProfile = name;\n  STATE.pickedFile = null;\n  STATE.recordedBlob = null;\n  document.getElementById(\'refPickedInfo\').innerHTML = `📂 चुनी हुई Drive प्रोफाइल: <b style="color:var(--cyan)">${name}</b>`;\n  renderProfiles();\n}\nfunction useProfileInXtts(name) { selectProfile(name); switchView(\'xtts\'); }\nfunction playProfileSample(name) {\n  const url = `/api/profiles/${encodeURIComponent(name)}/audio?token=${encodeURIComponent(STATE.token)}`;\n  loadAudioIntoDAW(url, `Profile Sample: ${name}`, url, null);\n}\nasync function refreshProfiles() {\n  const r = await apiFetch(\'/api/profiles\');\n  const d = await r.json();\n  STATE.profiles = d.profiles || [];\n  renderProfiles();\n}\nfunction onRefFilePicked(inp) {\n  if (inp.files && inp.files[0]) {\n    STATE.pickedFile = inp.files[0];\n    STATE.recordedBlob = null;\n    document.getElementById(\'refPickedInfo\').innerHTML = `📎 नई फाइल चुनी गई: <b style="color:var(--cyan)">${STATE.pickedFile.name}</b> (${Math.round(STATE.pickedFile.size/1024)} KB)`;\n  }\n}\nasync function toggleMicRecord() {\n  const btn = document.getElementById(\'micRecBtn\');\n  if (STATE.mediaRec && STATE.mediaRec.state === \'recording\') {\n    STATE.mediaRec.stop();\n    btn.textContent = \'🎤 माइक से रिकॉर्ड करें\';\n    return;\n  }\n  try {\n    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });\n    STATE.recChunks = [];\n    STATE.mediaRec = new MediaRecorder(stream);\n    STATE.mediaRec.ondataavailable = e => { if (e.data.size > 0) STATE.recChunks.push(e.data); };\n    STATE.mediaRec.onstop = () => {\n      stream.getTracks().forEach(t => t.stop());\n      STATE.recordedBlob = new Blob(STATE.recChunks, { type: \'audio/webm\' });\n      STATE.pickedFile = null;\n      document.getElementById(\'refPickedInfo\').innerHTML = `🎙️ माइक रिकॉर्डिंग तैयार है (${Math.round(STATE.recordedBlob.size/1024)} KB) — अब "Drive में सेव करें" या सीधे Clone करें!`;\n    };\n    STATE.mediaRec.start();\n    btn.textContent = \'⏹ रिकॉर्डिंग रोकें...\';\n    document.getElementById(\'refPickedInfo\').innerHTML = `🔴 <b style="color:#f43f5e">रिकॉर्डिंग चालू है...</b> 15–20 सेकंड साफ़ हिंदी बोलें फिर रोकें।`;\n  } catch (e) {\n    alert(\'माइक एक्सेस नहीं मिला: \' + e.message);\n  }\n}\nasync function saveVoiceProfile() {\n  const fileOrBlob = STATE.pickedFile || STATE.recordedBlob;\n  if (!fileOrBlob) {\n    setStatus(\'xttsStatus\', \'⚠️ पहले कोई ऑडियो क्लिप अपलोड या माइक से रिकॉर्ड करें।\', \'warn\');\n    return;\n  }\n  const fd = new FormData();\n  fd.append(\'audio\', fileOrBlob, STATE.pickedFile ? STATE.pickedFile.name : \'mic_record.webm\');\n  fd.append(\'name\', document.getElementById(\'saveProfileName\').value.trim());\n  fd.append(\'clean\', document.getElementById(\'tg-clean\').checked ? \'true\' : \'false\');\n  setStatus(\'xttsStatus\', \'⏳ रेफरेंस ऑडियो क्लीन करके Google Drive में सेव हो रहा है...\', \'\');\n  try {\n    const r = await apiFetch(\'/api/profiles/save\', { method: \'POST\', body: fd });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'Save failed\');\n    STATE.profiles = d.profiles;\n    STATE.selectedProfile = d.saved_name;\n    STATE.pickedFile = null;\n    STATE.recordedBlob = null;\n    document.getElementById(\'saveProfileName\').value = \'\';\n    renderProfiles();\n    setStatus(\'xttsStatus\', `✅ प्रोफाइल "${d.saved_name}" Google Drive में हमेशा के लिए सेव हो गई! (${d.note})`, \'ok\');\n  } catch (e) {\n    setStatus(\'xttsStatus\', \'❌ \' + e.message, \'err\');\n  }\n}\nasync function deleteProfile(name) {\n  if (!confirm(`क्या आप प्रोफाइल "${name}" को हटाना चाहते हैं?`)) return;\n  const r = await apiFetch(`/api/profiles/${encodeURIComponent(name)}`, { method: \'DELETE\' });\n  const d = await r.json();\n  STATE.profiles = d.profiles || [];\n  renderProfiles();\n}\n\nasync function installXTTS() {\n  const box = document.getElementById(\'xttsInstallBox\');\n  const btn = document.getElementById(\'btnInstallXtts\');\n  box.style.display = \'block\';\n  box.className = \'status-box warn\';\n  box.textContent = \'⏳ XTTS v2 Engine इंस्टॉल शुरू हो रहा है (Python 3.11 + Coqui TTS + PyTorch)... कृपया 2–3 मिनट इंतज़ार करें।\';\n  btn.disabled = true;\n  try {\n    await apiFetch(\'/api/xtts/install\', { method: \'POST\' });\n    const iv = setInterval(async () => {\n      try {\n        const r = await apiFetch(\'/api/xtts/install/status\');\n        const d = await r.json();\n        box.textContent = d.message;\n        if (!d.running) {\n          clearInterval(iv);\n          btn.disabled = false;\n          box.className = d.ok ? \'status-box ok\' : \'status-box err\';\n          pollTelemetry();\n        }\n      } catch (e) {}\n    }, 3000);\n  } catch (e) {\n    box.textContent = \'❌ \' + e.message;\n    box.className = \'status-box err\';\n    btn.disabled = false;\n  }\n}\n\nconst QUICK_EDGE = [\n  { sn: \'hi-IN-MadhurNeural\', label: \'Madhur Neural\', meta: \'hi-IN • Male\', tag: \'Popular\', cls: \'v-amber\' },\n  { sn: \'hi-IN-SwaraNeural\', label: \'Swara Neural\', meta: \'hi-IN • Female\', tag: \'Natural\', cls: \'\' },\n  { sn: \'en-US-AndrewMultilingualNeural\', label: \'Andrew Multi\', meta: \'Hindi + EN • Male\', tag: \'Multilingual\', cls: \'v-purple\' },\n  { sn: \'en-US-AvaMultilingualNeural\', label: \'Ava Multi\', meta: \'Hindi + EN • Female\', tag: \'Multilingual\', cls: \'v-purple\' }\n];\nfunction renderEdgeQuickCards() {\n  const cur = (document.getElementById(\'edgeVoiceSelect\').value || \'hi-IN-MadhurNeural\').split(\'|\')[0].trim();\n  document.getElementById(\'edgeQuickCards\').innerHTML = QUICK_EDGE.map((v, i) => `\n    <div class="voice-card ${cur === v.sn ? \'selected\' : \'\'}" onclick="pickQuickEdge(\'${v.sn}\')">\n      ${miniWaveSVG(i + 10, \'#38bdf8\', \'#a855f7\')}\n      <div class="vc-name">${v.label}</div>\n      <div class="vc-meta"><span>${v.meta}</span></div>\n      <span class="vc-tag ${v.cls}">${v.tag}</span>\n    </div>\n  `).join(\'\');\n}\nfunction pickQuickEdge(sn) {\n  const sel = document.getElementById(\'edgeVoiceSelect\');\n  for (let opt of sel.options) {\n    if (opt.value.startsWith(sn)) { sel.value = opt.value; renderEdgeQuickCards(); return; }\n  }\n  document.getElementById(\'edgeCat\').value = \'all\';\n  document.getElementById(\'edgeSearch\').value = \'\';\n  filterEdgeVoices();\n  for (let opt of sel.options) {\n    if (opt.value.startsWith(sn)) { sel.value = opt.value; break; }\n  }\n  renderEdgeQuickCards();\n}\nfunction syncEdgeCardSelection() { renderEdgeQuickCards(); }\nfunction filterEdgeVoices() {\n  const cat = document.getElementById(\'edgeCat\').value;\n  const q = document.getElementById(\'edgeSearch\').value.trim().toLowerCase();\n  const list = STATE.allEdgeVoices.filter(item => {\n    if (cat === \'best\' && !(item.includes(\'| hi-IN\') || item.includes(\'Multilingual\'))) return false;\n    if (cat === \'hi\' && !item.includes(\'| hi-IN\')) return false;\n    if (cat === \'multi\' && !item.includes(\'Multilingual\')) return false;\n    if (cat === \'in\' && !(item.includes(\'-IN\') || item.includes(\'ur-PK\'))) return false;\n    if (q && !item.toLowerCase().includes(q)) return false;\n    return true;\n  });\n  const sel = document.getElementById(\'edgeVoiceSelect\');\n  sel.innerHTML = (list.length ? list : [\'hi-IN-MadhurNeural | hi-IN (Male)\']).map(x => `<option value="${x}">${x}</option>`).join(\'\');\n  renderEdgeQuickCards();\n}\n\nfunction applyXttsPreset(mode, btn) {\n  btn.parentElement.querySelectorAll(\'.chip\').forEach(c => c.classList.remove(\'active\'));\n  btn.classList.add(\'active\');\n  const map = {\n    natural:   { speed: 1.00, temp: 0.65, pause: 0.25, rep: 5.5 },\n    explainer: { speed: 1.08, temp: 0.72, pause: 0.18, rep: 5.5 },\n    suspense:  { speed: 0.90, temp: 0.58, pause: 0.42, rep: 6.5 },\n    stable:    { speed: 0.98, temp: 0.42, pause: 0.28, rep: 7.5 },\n    shorts:    { speed: 1.14, temp: 0.75, pause: 0.14, rep: 5.0 }\n  };\n  const m = map[mode];\n  document.getElementById(\'sl-speed\').value = m.speed;\n  document.getElementById(\'sl-temp\').value = m.temp;\n  document.getElementById(\'sl-pause\').value = m.pause;\n  STATE.knobs.rep = m.rep;\n  syncSliders();\n  renderAllKnobs();\n}\nfunction applyEdgePreset(ratePct, pitchHz, btn) {\n  btn.parentElement.querySelectorAll(\'.chip\').forEach(c => c.classList.remove(\'active\'));\n  btn.classList.add(\'active\');\n  document.getElementById(\'sl-speed\').value = (1 + ratePct / 100).toFixed(2);\n  document.getElementById(\'sl-pitch\').value = pitchHz;\n  syncSliders();\n}\nfunction setGemStyle(st, btn) {\n  btn.parentElement.querySelectorAll(\'.chip\').forEach(c => c.classList.remove(\'active\'));\n  btn.classList.add(\'active\');\n  document.getElementById(\'gemStyle\').value = st;\n}\nfunction syncSliders() {\n  const sp = parseFloat(document.getElementById(\'sl-speed\').value);\n  const pi = parseInt(document.getElementById(\'sl-pitch\').value);\n  const tp = parseFloat(document.getElementById(\'sl-temp\').value);\n  const pa = parseFloat(document.getElementById(\'sl-pause\').value);\n  document.getElementById(\'sv-speed\').textContent = sp.toFixed(2) + \'x\';\n  document.getElementById(\'sv-pitch\').textContent = (pi >= 0 ? \'+\' : \'\') + pi + \' Hz\';\n  document.getElementById(\'sv-temp\').textContent = tp.toFixed(2);\n  document.getElementById(\'sv-pause\').textContent = pa.toFixed(2) + \'s\';\n}\n\nfunction drawKnobSVG(box) {\n  const key = box.dataset.knob;\n  const min = parseFloat(box.dataset.min), max = parseFloat(box.dataset.max);\n  const val = STATE.knobs[key];\n  const pct = Math.max(0, Math.min(1, (val - min) / (max - min)));\n  const startA = -225 * Math.PI / 180;\n  const endA = 45 * Math.PI / 180;\n  const curA = startA + pct * (endA - startA);\n  const cx = 30, cy = 30, r = 22;\n  function arcPath(a0, a1) {\n    const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0);\n    const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);\n    const large = (a1 - a0) > Math.PI ? 1 : 0;\n    return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${r} ${r} 0 ${large} 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;\n  }\n  const px = cx + 14 * Math.cos(curA), py = cy + 14 * Math.sin(curA);\n  const gid = \'kg_\' + key;\n  box.querySelector(\'svg\').innerHTML = `\n    <defs><linearGradient id="${gid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#00f0ff"/><stop offset="100%" stop-color="#a855f7"/></linearGradient></defs>\n    <path d="${arcPath(startA, endA)}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="5" stroke-linecap="round"/>\n    ${pct > 0.01 ? `<path d="${arcPath(startA, curA)}" fill="none" stroke="url(#${gid})" stroke-width="5" stroke-linecap="round"/>` : \'\'}\n    <circle cx="${cx}" cy="${cy}" r="15" fill="#0d1629" stroke="rgba(56,189,248,0.35)" stroke-width="1.5"/>\n    <line x1="${cx}" y1="${cy}" x2="${px.toFixed(1)}" y2="${py.toFixed(1)}" stroke="#00f0ff" stroke-width="2.5" stroke-linecap="round"/>\n  `;\n  const unit = box.dataset.unit;\n  const disp = key === \'gain\' ? ((val >= 0 ? \'+\' : \'\') + val.toFixed(1) + \' \' + unit) : (unit ? Math.round(val) + unit : val.toFixed(1));\n  document.getElementById(\'kv-\' + key).textContent = disp;\n}\nfunction renderAllKnobs() { document.querySelectorAll(\'.knob-box\').forEach(drawKnobSVG); }\nfunction initKnobs() {\n  document.querySelectorAll(\'.knob-box\').forEach(box => {\n    drawKnobSVG(box);\n    let dragging = false, startY = 0, startVal = 0;\n    const key = box.dataset.knob;\n    const min = parseFloat(box.dataset.min), max = parseFloat(box.dataset.max), step = parseFloat(box.dataset.step);\n    const onMove = (clientY) => {\n      if (!dragging) return;\n      const dy = startY - clientY;\n      let nv = startVal + (dy / 110) * (max - min);\n      nv = Math.round(nv / step) * step;\n      nv = Math.max(min, Math.min(max, nv));\n      STATE.knobs[key] = parseFloat(nv.toFixed(2));\n      drawKnobSVG(box);\n    };\n    box.addEventListener(\'pointerdown\', e => {\n      dragging = true; startY = e.clientY; startVal = STATE.knobs[key];\n      box.setPointerCapture(e.pointerId);\n    });\n    box.addEventListener(\'pointermove\', e => onMove(e.clientY));\n    box.addEventListener(\'pointerup\', () => { dragging = false; });\n    box.addEventListener(\'dblclick\', () => { STATE.knobs[key] = parseFloat(box.dataset.val); drawKnobSVG(box); });\n  });\n}\n\nfunction getMasteringPayload() {\n  return {\n    gain_db: STATE.knobs.gain,\n    warmth: STATE.knobs.warmth,\n    clarity: STATE.knobs.clarity,\n    rep_penalty: STATE.knobs.rep,\n    speed: parseFloat(document.getElementById(\'sl-speed\').value),\n    pitch_hz: parseInt(document.getElementById(\'sl-pitch\').value),\n    temperature: parseFloat(document.getElementById(\'sl-temp\').value),\n    pause_sec: parseFloat(document.getElementById(\'sl-pause\').value),\n    polish: document.getElementById(\'tg-polish\').checked,\n    clean_ref: document.getElementById(\'tg-clean\').checked,\n    loudnorm: document.getElementById(\'tg-loud\').checked,\n    fmt: document.getElementById(\'exportFmt\').value\n  };\n}\n\nfunction updateStats(taId, outId, maxC) {\n  const txt = document.getElementById(taId).value || \'\';\n  const c = txt.length;\n  const w = txt.trim() ? txt.trim().split(/\\s+/).length : 0;\n  const sec = Math.round((w / 145) * 60);\n  const col = c > maxC ? \'#f43f5e\' : \'#00f0ff\';\n  document.getElementById(outId).innerHTML = `<span>शब्द: <b style="color:#f8fafc">${w}</b> • अनुमानित ऑडियो: <b style="color:var(--cyan)">~${sec}s</b></span><span>अक्षर: <b style="color:${col}">${c} / ${maxC}</b></span>`;\n}\nfunction fillSample(taId) {\n  document.getElementById(taId).value = \'रुकिए! क्या आप जानते हैं कि अंतरिक्ष में अगर एक ही धातु के दो टुकड़े आपस में छू जाएं, तो वे बिना किसी आग या वेल्डिंग के हमेशा के लिए चिपक जाते हैं? इसे कोल्ड वेल्डिंग कहते हैं, और धरती पर ऐसा सिर्फ़ हवा की परत की वजह से नहीं हो पाता!\';\n  updateStats(taId, taId.replace(\'Script\', \'Stats\'), taId === \'gemScript\' ? 4000 : 10000);\n}\nfunction setStatus(id, msg, cls=\'\') {\n  const el = document.getElementById(id);\n  el.style.display = \'block\';\n  el.className = \'status-box \' + cls;\n  el.textContent = msg;\n}\n\nasync function generateXTTS() {\n  const text = document.getElementById(\'xttsScript\').value.trim();\n  if (!text) return setStatus(\'xttsStatus\', \'⚠️ कृपया पहले स्क्रिप्ट लिखें।\', \'warn\');\n  const fileOrBlob = STATE.pickedFile || STATE.recordedBlob;\n  if (!fileOrBlob && !STATE.selectedProfile) {\n    return setStatus(\'xttsStatus\', \'⚠️ कोई सेव प्रोफाइल चुनें या नई ऑडियो क्लिप अपलोड/रिकॉर्ड करें।\', \'warn\');\n  }\n  const btn = document.getElementById(\'btnGenXtts\');\n  btn.disabled = true;\n  const t0 = Date.now();\n  const timer = setInterval(() => { btn.textContent = `⏳ CLONING VOICE... (${((Date.now()-t0)/1000).toFixed(1)}s)`; }, 200);\n  setStatus(\'xttsStatus\', \'🧬 XTTS v2 PRO आपकी आवाज़ क्लोन कर रहा है...\', \'\');\n  try {\n    const fd = new FormData();\n    fd.append(\'text\', text);\n    fd.append(\'lang\', document.getElementById(\'xttsLang\').value);\n    fd.append(\'profile_name\', fileOrBlob ? \'\' : STATE.selectedProfile);\n    fd.append(\'mastering\', JSON.stringify(getMasteringPayload()));\n    if (fileOrBlob) fd.append(\'audio\', fileOrBlob, STATE.pickedFile ? STATE.pickedFile.name : \'mic.webm\');\n    const r = await apiFetch(\'/api/generate/xtts\', { method: \'POST\', body: fd });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'XTTS generation failed\');\n    setStatus(\'xttsStatus\', d.message, \'ok\');\n    loadTakeIntoDAW(d.take);\n    refreshHistory();\n  } catch (e) {\n    setStatus(\'xttsStatus\', \'❌ \' + e.message, \'err\');\n  } finally {\n    clearInterval(timer);\n    btn.disabled = false;\n    btn.textContent = \'⚡ GENERATE CUSTOM CLONE VOICE (XTTS PRO)\';\n  }\n}\n\nasync function generateEdge() {\n  const text = document.getElementById(\'edgeScript\').value.trim();\n  if (!text) return setStatus(\'edgeStatus\', \'⚠️ कृपया पहले स्क्रिप्ट लिखें।\', \'warn\');\n  const btn = document.getElementById(\'btnGenEdge\');\n  btn.disabled = true;\n  btn.textContent = \'⏳ GENERATING NEURAL AUDIO...\';\n  setStatus(\'edgeStatus\', \'🌐 Microsoft Neural ऑडियो बन रहा है...\', \'\');\n  try {\n    const r = await apiFetch(\'/api/generate/edge\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify({ text, voice: document.getElementById(\'edgeVoiceSelect\').value, mastering: getMasteringPayload() })\n    });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'Edge-TTS failed\');\n    setStatus(\'edgeStatus\', d.message, \'ok\');\n    loadTakeIntoDAW(d.take);\n    refreshHistory();\n  } catch (e) {\n    setStatus(\'edgeStatus\', \'❌ \' + e.message, \'err\');\n  } finally {\n    btn.disabled = false;\n    btn.textContent = \'⚡ GENERATE MICROSOFT NEURAL VOICE\';\n  }\n}\n\nasync function generateGemini() {\n  const text = document.getElementById(\'gemScript\').value.trim();\n  if (!text) return setStatus(\'gemStatus\', \'⚠️ कृपया पहले स्क्रिप्ट लिखें।\', \'warn\');\n  const btn = document.getElementById(\'btnGenGem\');\n  btn.disabled = true;\n  btn.textContent = \'⏳ GENERATING GEMINI AUDIO...\';\n  setStatus(\'gemStatus\', \'✨ Gemini Studio (Auto Key-Switch) ऑडियो बना रहा है...\', \'\');\n  try {\n    const r = await apiFetch(\'/api/generate/gemini\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify({\n        text,\n        voice: document.getElementById(\'gemVoice\').value,\n        model: document.getElementById(\'gemModel\').value,\n        style: document.getElementById(\'gemStyle\').value.trim(),\n        mastering: getMasteringPayload()\n      })\n    });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'Gemini TTS failed\');\n    setStatus(\'gemStatus\', d.message, \'ok\');\n    loadTakeIntoDAW(d.take);\n    refreshHistory();\n  } catch (e) {\n    setStatus(\'gemStatus\', \'❌ \' + e.message, \'err\');\n  } finally {\n    btn.disabled = false;\n    btn.textContent = \'🎙️ GENERATE GEMINI VOICE (AUTO FAILOVER)\';\n  }\n}\n\nasync function probeGeminiKeys() {\n  setStatus(\'gemStatus\', \'🧪 सभी Gemini API Keys टेस्ट हो रही हैं...\', \'\');\n  setStatus(\'settingsStatus\', \'🧪 सभी Gemini API Keys टेस्ट हो रही हैं...\', \'\');\n  try {\n    const r = await apiFetch(\'/api/gemini/probe\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify({ model: document.getElementById(\'gemModel\').value })\n    });\n    const d = await r.json();\n    const cls = d.any_pass ? \'ok\' : \'err\';\n    setStatus(\'gemStatus\', d.report, cls);\n    setStatus(\'settingsStatus\', d.report, cls);\n  } catch (e) {\n    setStatus(\'gemStatus\', \'❌ \' + e.message, \'err\');\n  }\n}\n\nasync function generateScript() {\n  const topic = document.getElementById(\'orTopic\').value.trim();\n  if (!topic) return setStatus(\'orStatus\', \'⚠️ पहले टॉपिक या कच्ची स्क्रिप्ट लिखें।\', \'warn\');\n  const btn = document.getElementById(\'btnGenScript\');\n  btn.disabled = true;\n  btn.textContent = \'⏳ WRITING SCRIPT...\';\n  setStatus(\'orStatus\', \'✍️ OpenRouter AI आपकी वॉइसओवर स्क्रिप्ट लिख रहा है...\', \'\');\n  try {\n    const r = await apiFetch(\'/api/script/openrouter\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify({ topic, model: document.getElementById(\'orModel\').value, style: document.getElementById(\'orStyle\').value })\n    });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'OpenRouter failed\');\n    document.getElementById(\'orOutput\').value = d.script;\n    setStatus(\'orStatus\', d.message, \'ok\');\n  } catch (e) {\n    setStatus(\'orStatus\', \'❌ \' + e.message, \'err\');\n  } finally {\n    btn.disabled = false;\n    btn.textContent = \'✨ GENERATE VIRAL VOICEOVER SCRIPT\';\n  }\n}\n\nfunction sendScriptTo(dest) {\n  const s = document.getElementById(\'orOutput\').value.trim();\n  if (!s) return;\n  if (dest === \'xtts\') { document.getElementById(\'xttsScript\').value = s; updateStats(\'xttsScript\',\'xttsStats\',5000); switchView(\'xtts\'); }\n  if (dest === \'neural\') { document.getElementById(\'edgeScript\').value = s; updateStats(\'edgeScript\',\'edgeStats\',10000); switchView(\'neural\'); }\n  if (dest === \'gemini\') { document.getElementById(\'gemScript\').value = s; updateStats(\'gemScript\',\'gemStats\',4000); switchView(\'gemini\'); }\n}\n\nasync function changeStudioPassword() {\n  const np = document.getElementById(\'newStudioPass\').value.trim();\n  if (np.length < 4) return setStatus(\'pwdStatus\', \'⚠️ पासवर्ड कम से कम 4 अक्षरों का रखें।\', \'warn\');\n  try {\n    const r = await apiFetch(\'/api/password\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\' },\n      body: JSON.stringify({ new_password: np })\n    });\n    const d = await r.json();\n    if (!r.ok) throw new Error(d.detail || \'Update failed\');\n    if (d.token) {\n      STATE.token = d.token;\n      localStorage.setItem(\'studio_daw_token\', d.token);\n    }\n    document.getElementById(\'newStudioPass\').value = \'\';\n    setStatus(\'pwdStatus\', d.message, \'ok\');\n    pollTelemetry();\n  } catch (e) {\n    setStatus(\'pwdStatus\', \'❌ \' + e.message, \'err\');\n  }\n}\n\nasync function saveRuntimeKeys() {\n  const payload = {\n    gemini_keys: [\n      document.getElementById(\'setGem1\').value.trim(),\n      document.getElementById(\'setGem2\').value.trim(),\n      document.getElementById(\'setGem3\').value.trim()\n    ].filter(Boolean),\n    openrouter_key: document.getElementById(\'setOrKey\').value.trim()\n  };\n  try {\n    const r = await apiFetch(\'/api/keys\', {\n      method: \'POST\', headers: { \'Content-Type\': \'application/json\', \'ngrok-skip-browser-warning\': \'true\' },\n      body: JSON.stringify(payload)\n    });\n    const d = await r.json();\n    setStatus(\'settingsStatus\', d.message, \'ok\');\n    pollTelemetry();\n  } catch (e) {\n    setStatus(\'settingsStatus\', \'❌ \' + e.message, \'err\');\n  }\n}\n\nasync function refreshHistory() {\n  try {\n    const r = await apiFetch(\'/api/history\');\n    const d = await r.json();\n    const el = document.getElementById(\'historyList\');\n    if (!d.takes || !d.takes.length) {\n      el.innerHTML = `<div style="color:var(--muted);font-size:13px;">अभी तक इस सेशन में कोई ऑडियो नहीं बना है।</div>`;\n      return;\n    }\n    el.innerHTML = d.takes.map(t => `\n      <div class="item-row">\n        <div><b>🎧 ${t.label}</b><small>${t.time} • ${t.engine}</small></div>\n        <div class="flex-row">\n          <button class="btn-ghost" onclick=\'loadTakeIntoDAW(${JSON.stringify(t)})\'>▶ DAW में लोड करें</button>\n          <a class="btn-ghost" href="/api/audio/${t.id}?fmt=wav&token=${encodeURIComponent(STATE.token)}" download>⬇ WAV</a>\n          <a class="btn-ghost" href="/api/audio/${t.id}?fmt=mp3&token=${encodeURIComponent(STATE.token)}" download>⬇ MP3</a>\n        </div>\n      </div>\n    `).join(\'\');\n  } catch (e) {}\n}\n\nconst mainAudio = document.getElementById(\'mainAudio\');\nfunction loadTakeIntoDAW(take) {\n  STATE.currentTake = take;\n  const wavUrl = `/api/audio/${take.id}?fmt=wav&token=${encodeURIComponent(STATE.token)}`;\n  const mp3Url = `/api/audio/${take.id}?fmt=mp3&token=${encodeURIComponent(STATE.token)}`;\n  loadAudioIntoDAW(wavUrl, take.label, wavUrl, mp3Url);\n}\nasync function loadAudioIntoDAW(streamUrl, title, wavUrl, mp3Url) {\n  document.getElementById(\'nowPlayingTitle\').textContent = title;\n  const dw = document.getElementById(\'dlWavBtn\');\n  const dm = document.getElementById(\'dlMp3Btn\');\n  if (wavUrl) { dw.href = wavUrl; dw.classList.remove(\'disabled\'); } else dw.classList.add(\'disabled\');\n  if (mp3Url) { dm.href = mp3Url; dm.classList.remove(\'disabled\'); } else dm.classList.add(\'disabled\');\n  mainAudio.src = streamUrl;\n  mainAudio.load();\n  initWebAudioNodes();\n  try {\n    const resp = await fetch(streamUrl);\n    const buf = await resp.arrayBuffer();\n    const ctx = STATE.audioCtx || new (window.AudioContext || window.webkitAudioContext)();\n    const decoded = await ctx.decodeAudioData(buf.slice(0));\n    const chData = decoded.getChannelData(0);\n    const buckets = 140;\n    const step = Math.max(1, Math.floor(chData.length / buckets));\n    const peaks = [];\n    for (let i = 0; i < buckets; i++) {\n      let maxV = 0;\n      for (let j = 0; j < step; j++) {\n        const v = Math.abs(chData[i * step + j] || 0);\n        if (v > maxV) maxV = v;\n      }\n      peaks.push(maxV);\n    }\n    STATE.wavePeaks = peaks;\n    drawWaveform(0);\n  } catch (e) { drawIdleWaveform(); }\n  try {\n    if (STATE.audioCtx && STATE.audioCtx.state === \'suspended\') await STATE.audioCtx.resume();\n    await mainAudio.play();\n  } catch (e) {}\n}\nfunction initWebAudioNodes() {\n  if (STATE.audioCtx) return;\n  try {\n    const AC = window.AudioContext || window.webkitAudioContext;\n    STATE.audioCtx = new AC();\n    STATE.analyser = STATE.audioCtx.createAnalyser();\n    STATE.analyser.fftSize = 128;\n    STATE.sourceNode = STATE.audioCtx.createMediaElementSource(mainAudio);\n    STATE.sourceNode.connect(STATE.analyser);\n    STATE.analyser.connect(STATE.audioCtx.destination);\n  } catch (e) {}\n}\nfunction togglePlay() {\n  if (!mainAudio.src) return;\n  initWebAudioNodes();\n  if (STATE.audioCtx && STATE.audioCtx.state === \'suspended\') STATE.audioCtx.resume();\n  if (mainAudio.paused) mainAudio.play(); else mainAudio.pause();\n}\nfunction seekZero() { if (mainAudio.src) mainAudio.currentTime = 0; }\nfunction toggleLoop() {\n  mainAudio.loop = !mainAudio.loop;\n  document.getElementById(\'btnLoop\').style.borderColor = mainAudio.loop ? \'var(--cyan)\' : \'\';\n  document.getElementById(\'btnLoop\').style.color = mainAudio.loop ? \'var(--cyan)\' : \'\';\n}\nfunction cyclePlaybackRate() {\n  STATE.rateIdx = (STATE.rateIdx + 1) % STATE.rates.length;\n  mainAudio.playbackRate = STATE.rates[STATE.rateIdx];\n  document.getElementById(\'btnRate\').textContent = STATE.rates[STATE.rateIdx] + \'x\';\n}\nfunction seekWaveform(e) {\n  if (!mainAudio.duration) return;\n  const rect = document.getElementById(\'waveWrap\').getBoundingClientRect();\n  const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));\n  mainAudio.currentTime = pct * mainAudio.duration;\n}\nfunction fmtSec(s) {\n  if (!isFinite(s)) return \'00:00\';\n  const m = Math.floor(s / 60), r = Math.floor(s % 60);\n  return String(m).padStart(2,\'0\') + \':\' + String(r).padStart(2,\'0\');\n}\nmainAudio.addEventListener(\'play\', () => { document.getElementById(\'btnPlayPause\').textContent = \'⏸\'; document.getElementById(\'specMode\').textContent = \'LIVE\'; });\nmainAudio.addEventListener(\'pause\', () => { document.getElementById(\'btnPlayPause\').textContent = \'▶\'; document.getElementById(\'specMode\').textContent = \'PAUSED\'; });\nmainAudio.addEventListener(\'ended\', () => { document.getElementById(\'btnPlayPause\').textContent = \'▶\'; document.getElementById(\'specMode\').textContent = \'DONE\'; });\nmainAudio.addEventListener(\'timeupdate\', () => {\n  const pct = mainAudio.duration ? mainAudio.currentTime / mainAudio.duration : 0;\n  document.getElementById(\'timeDisplay\').textContent = `${fmtSec(mainAudio.currentTime)} / ${fmtSec(mainAudio.duration)}`;\n  drawWaveform(pct);\n});\nfunction drawIdleWaveform() {\n  STATE.wavePeaks = Array.from({length: 140}, (_, i) => 0.14 + Math.abs(Math.sin(i * 0.22) * Math.cos(i * 0.09)) * 0.45);\n  drawWaveform(0);\n}\nfunction drawWaveform(progress) {\n  const c = document.getElementById(\'waveformCanvas\');\n  const dpr = window.devicePixelRatio || 1;\n  const w = c.clientWidth || 400, h = c.clientHeight || 48;\n  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }\n  const ctx = c.getContext(\'2d\');\n  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);\n  ctx.clearRect(0, 0, w, h);\n  ctx.strokeStyle = \'rgba(148,163,184,0.16)\';\n  ctx.beginPath(); ctx.moveTo(0, h/2); ctx.lineTo(w, h/2); ctx.stroke();\n  const peaks = STATE.wavePeaks;\n  if (!peaks.length) return;\n  const barW = w / peaks.length;\n  const gradPlayed = ctx.createLinearGradient(0, 0, w, 0);\n  gradPlayed.addColorStop(0, \'#00f0ff\');\n  gradPlayed.addColorStop(0.55, \'#38bdf8\');\n  gradPlayed.addColorStop(1, \'#a855f7\');\n  for (let i = 0; i < peaks.length; i++) {\n    const bh = Math.max(3, peaks[i] * (h - 8));\n    const x = i * barW;\n    const y = (h - bh) / 2;\n    ctx.fillStyle = (i / peaks.length) <= progress ? gradPlayed : \'rgba(148, 163, 184, 0.26)\';\n    ctx.fillRect(x + 0.5, y, Math.max(1.5, barW - 1.5), bh);\n  }\n  if (progress > 0) {\n    const px = progress * w;\n    ctx.strokeStyle = \'#ffffff\';\n    ctx.lineWidth = 1.5;\n    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();\n  }\n}\nfunction startSpectrumLoop() {\n  const sc = document.getElementById(\'spectrumCanvas\');\n  const vuL = document.getElementById(\'vuL\');\n  const vuR = document.getElementById(\'vuR\');\n  const data = new Uint8Array(64);\n  let tick = 0;\n  function frame() {\n    requestAnimationFrame(frame);\n    tick += 0.04;\n    const dpr = window.devicePixelRatio || 1;\n    const w = sc.clientWidth || 260, h = sc.clientHeight || 64;\n    if (sc.width !== w * dpr || sc.height !== h * dpr) { sc.width = w * dpr; sc.height = h * dpr; }\n    const ctx = sc.getContext(\'2d\');\n    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);\n    ctx.clearRect(0, 0, w, h);\n    const playing = !mainAudio.paused && mainAudio.src;\n    if (playing && STATE.analyser) STATE.analyser.getByteFrequencyData(data);\n    else for (let i = 0; i < 32; i++) data[i] = Math.round(14 + Math.abs(Math.sin(tick + i * 0.35)) * 22);\n    const bars = 28, bw = w / bars;\n    const g = ctx.createLinearGradient(0, h, 0, 0);\n    g.addColorStop(0, \'#0ea5e9\'); g.addColorStop(0.55, \'#00f0ff\'); g.addColorStop(1, \'#a855f7\');\n    let energy = 0;\n    for (let i = 0; i < bars; i++) {\n      const val = data[i] || 0;\n      energy += val;\n      const bh = Math.max(3, (val / 255) * (h - 6));\n      ctx.fillStyle = g;\n      ctx.fillRect(i * bw + 1.5, h - bh, Math.max(2, bw - 3), bh);\n    }\n    const vuPct = playing ? Math.min(98, Math.max(8, ((energy / bars) / 190) * 100)) : 4;\n    vuL.style.width = vuPct.toFixed(0) + \'%\';\n    vuR.style.width = Math.max(4, vuPct - 4 + Math.sin(tick * 3) * 3).toFixed(0) + \'%\';\n  }\n  frame();\n}\n\ncheckModeAndStart();\n</script>\n</body>\n</html>\n'


def ensure_xtts_worker():
    try:
        os.makedirs(os.path.dirname(XTTS_WORKER_PATH), exist_ok=True)
        with open(XTTS_WORKER_PATH, "w", encoding="utf-8") as f:
            f.write(XTTS_WORKER_SOURCE.strip() + "\n")
    except Exception:
        pass


ensure_xtts_worker()

# ================= SECRETS & PERMANENT PASSWORD =================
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


def read_secret_one(name):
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


def load_all_gemini_secrets():
    keys, seen = [], set()
    for n in ["GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4", "GEMINI_API_KEYS", "GOOGLE_API_KEY"]:
        raw = read_secret_one(n)
        if not raw:
            continue
        for part in re.split(r"[\n,;]+", raw):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def load_permanent_password():
    """Priority: 1) Colab Secret STUDIO_PASSWORD -> 2) Google Drive .studio_auth.json -> 3) Create once & save permanently in Drive."""
    sec_pwd = read_secret_one("STUDIO_PASSWORD")
    if sec_pwd:
        return sec_pwd, "Permanent Secret (STUDIO_PASSWORD)"
    if os.path.exists(AUTH_CONFIG_PATH):
        try:
            with open(AUTH_CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = (json.load(f).get("password") or "").strip()
            if saved:
                return saved, "Google Drive (Permanent Saved)"
        except Exception:
            pass
    # First-time setup: generate one permanent password and save it to Drive so it NEVER changes randomly again
    new_pwd = secrets.token_urlsafe(8)
    try:
        with open(AUTH_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"password": new_pwd, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except Exception:
        pass
    return new_pwd, "Google Drive (Auto-Saved Permanent)"


def compute_session_token(user: str, pwd: str) -> str:
    """Deterministic HMAC token so your own tablet stays logged in across Colab restarts, while strangers are blocked."""
    return hmac.new(
        f"{user}:{pwd}".encode("utf-8"),
        b"ai_voice_studio_cyber_daw_v52_permanent_lock",
        hashlib.sha256,
    ).hexdigest()


RUNTIME_GEMINI_KEYS = load_all_gemini_secrets()
RUNTIME_OPENROUTER_KEY = read_secret_one("OPENROUTER_API_KEY")

# PASSWORD LOCK IS ALWAYS ON BY DEFAULT!
AUTH_REQUIRED = True
STUDIO_USER = "studio_user"
STUDIO_PASS, PWD_SOURCE = load_permanent_password()
ACTIVE_SESSION_TOKEN = compute_session_token(STUDIO_USER, STUDIO_PASS)

GEMINI_KEY_IDX = 0
EDGE_VOICES_LIST = []
TAKES = []
TAKES_MAP = {}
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
    t.join(timeout=18)
    if res["voices"]:
        out = [f"{v.get('ShortName','')} | {v.get('Locale','')} ({v.get('Gender','')})" for v in res["voices"] if v.get("ShortName")]
        out.sort(key=lambda s: (0 if "| hi-IN" in s else (1 if "Multilingual" in s else (2 if "| en-IN" in s else (3 if "-IN (" in s else 4))), s))
        EDGE_VOICES_LIST = out
    else:
        EDGE_VOICES_LIST = list(FALLBACK_EDGE)


preload_edge_voices()


# ================= HARDWARE & DSP HELPERS =================
def get_gpu_info():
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
    return {
        "gpu_ok": gpu_ok,
        "gpu_name": gpu_name,
        "gpu_vram": gpu_vram,
        "cpu_pct": int(psutil.cpu_percent(interval=None)),
        "ram_used": round(vm.used / (1024**3), 1),
        "ram_total": round(vm.total / (1024**3), 1),
        "gemini_keys": len(RUNTIME_GEMINI_KEYS),
        "has_openrouter": bool(RUNTIME_OPENROUTER_KEY),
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
    if do_clean:
        filt = "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB,highpass=f=75,lowpass=f=8500,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"
        r = subprocess.run(["ffmpeg", "-y", "-i", src_path, "-t", "28", "-af", filt, "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", dst_wav], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode == 0 and os.path.exists(dst_wav) and os.path.getsize(dst_wav) > 3000:
            return dst_wav, "Auto-Noise Cut + Normalized"
    r2 = subprocess.run(["ffmpeg", "-y", "-i", src_path, "-t", "28", "-ar", "22050", "-ac", "1", "-c:a", "pcm_s16le", dst_wav], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r2.returncode == 0 and os.path.exists(dst_wav):
        return dst_wav, "Standard 22kHz WAV"
    return src_path, "Raw Audio"


def apply_daw_mastering(src_path, out_wav, out_mp3, mastering: dict):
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
    r1 = subprocess.run(["ffmpeg", "-y", "-i", src_path] + af_args + ["-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r1.returncode != 0 or not os.path.exists(out_wav):
        subprocess.run(["ffmpeg", "-y", "-i", src_path, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    subprocess.run(["ffmpeg", "-y", "-i", out_wav, "-b:a", "192k", out_mp3], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out_wav, out_mp3


def register_take(engine, label, wav_path, mp3_path):
    tid = uuid.uuid4().hex[:10]
    rec = {
        "id": tid,
        "engine": engine,
        "label": label,
        "time": time.strftime("%H:%M:%S"),
        "wav": wav_path,
        "mp3": mp3_path,
    }
    TAKES.insert(0, rec)
    if len(TAKES) > 25:
        TAKES.pop()
    TAKES_MAP[tid] = rec
    return {"id": tid, "engine": engine, "label": label, "time": rec["time"]}


# ================= FASTAPI APP =================
app = FastAPI(title="AI Voice Studio PRO DAW v5.2")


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


class KeysReq(BaseModel):
    gemini_keys: List[str] = []
    openrouter_key: str = ""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(FRONTEND_HTML)


@app.get("/api/mode")
def api_mode():
    return {"auth_required": AUTH_REQUIRED}


@app.post("/api/login")
def api_login(req: LoginReq):
    u_ok = hmac.compare_digest(req.username.strip(), STUDIO_USER)
    p_ok = hmac.compare_digest(req.password.strip(), STUDIO_PASS)
    if u_ok and p_ok:
        return {"token": ACTIVE_SESSION_TOKEN}
    raise HTTPException(status_code=401, detail="Username या Password गलत है!")


@app.post("/api/password")
def api_change_password(req: PasswordReq, x_studio_token: Optional[str] = Header(None)):
    global STUDIO_PASS, PWD_SOURCE, ACTIVE_SESSION_TOKEN
    require_auth(x_studio_token)
    np = req.new_password.strip()
    if len(np) < 4:
        raise HTTPException(status_code=400, detail="पासवर्ड कम से कम 4 अक्षरों का रखें।")
    STUDIO_PASS = np
    ACTIVE_SESSION_TOKEN = compute_session_token(STUDIO_USER, STUDIO_PASS)
    try:
        with open(AUTH_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"password": np, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    except Exception:
        pass
    has_secret = bool(read_secret_one("STUDIO_PASSWORD"))
    PWD_SOURCE = "Updated (Note: Colab Secret में भी यही बदल दें)" if has_secret else "Google Drive (Permanent Saved)"
    extra = " (ध्यान: Colab 🔑 Secrets में STUDIO_PASSWORD को भी यही कर देना ताकि रीस्टार्ट पर यही रहे।)" if has_secret else " (Google Drive में हमेशा के लिए सेव हो गया!)"
    return {"token": ACTIVE_SESSION_TOKEN, "message": "✅ नया परमानेंट पासवर्ड सेट हो गया!" + extra}


@app.get("/api/bootstrap")
def api_bootstrap(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return {
        "edge_voices": EDGE_VOICES_LIST,
        "gemini_voices": GEMINI_VOICES,
        "profiles": list_profiles_meta(),
        "status": get_system_status(),
    }


@app.get("/api/status")
def api_status(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return get_system_status()


@app.get("/api/history")
def api_history(x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    return {"takes": [{"id": t["id"], "engine": t["engine"], "label": t["label"], "time": t["time"]} for t in TAKES]}


@app.get("/api/audio/{take_id}")
def api_audio(take_id: str, fmt: str = Query("wav"), token: Optional[str] = Query(None), x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token, token)
    rec = TAKES_MAP.get(take_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Audio not found")
    is_mp3 = fmt.lower() == "mp3"
    path = rec["mp3"] if (is_mp3 and os.path.exists(rec["mp3"])) else rec["wav"]
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File missing")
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
    if XTTS_INSTALL_STATE["running"]:
        return {"started": False, "message": XTTS_INSTALL_STATE["message"]}

    def _installer():
        import shutil as _sh
        XTTS_INSTALL_STATE.update({"running": True, "ok": False, "message": "⏳ स्टेप 1/3: uv तैयार हो रहा है..."})
        ensure_xtts_worker()
        if not _sh.which("uv"):
            r1 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], capture_output=True, text=True)
            if r1.returncode != 0:
                XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 1 फेल: {r1.stderr[-250:]}"})
                return
        XTTS_INSTALL_STATE["message"] = "⏳ स्टेप 2/3: Python 3.11 एनवायरनमेंट बन रहा है..."
        r2 = subprocess.run(["uv", "venv", "--clear", "--python", "3.11", XTTS_ENV_DIR], capture_output=True, text=True)
        if r2.returncode != 0:
            XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 2 फेल: {r2.stderr[-300:]}"})
            return
        gpu_ok, _, _ = get_gpu_info()
        if gpu_ok:
            XTTS_INSTALL_STATE["message"] = "⏳ स्टेप 3/3: Coqui XTTS v2 + CUDA PyTorch इंस्टॉल हो रहे हैं (2–3 मिनट)..."
            r3 = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "coqui-tts", "torch>=2.4,<2.6", "torchaudio>=2.4,<2.6", "transformers>=4.43,<4.47", "soundfile", "numpy<2.0"],
                capture_output=True, text=True
            )
        else:
            XTTS_INSTALL_STATE["message"] = "⏳ स्टेप 3/3: लाइटवेट CPU PyTorch + Coqui XTTS v2 इंस्टॉल हो रहे हैं (1–2 मिनट)..."
            r3a = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.5.1+cpu", "torchaudio==2.5.1+cpu"],
                capture_output=True, text=True
            )
            if r3a.returncode != 0:
                XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Torch CPU फेल: {(r3a.stderr or r3a.stdout)[-350:]}"})
                return
            r3 = subprocess.run(
                ["uv", "pip", "install", "--python", XTTS_PYTHON, "coqui-tts", "transformers>=4.43,<4.47", "soundfile", "numpy<2.0"],
                capture_output=True, text=True
            )
        if r3.returncode != 0:
            XTTS_INSTALL_STATE.update({"running": False, "ok": False, "message": f"❌ Step 3 फेल: {(r3.stderr or r3.stdout)[-400:]}"})
            return
        ensure_xtts_worker()
        XTTS_INSTALL_STATE.update({"running": False, "ok": True, "message": "✅ XTTS v2 PRO पूरी तरह इंस्टॉल और तैयार है! अब कोई भी आवाज़ क्लोन करें।"})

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
        raise HTTPException(status_code=400, detail="XTTS v2 Engine इंस्टॉल नहीं है! ऊपर '⚙️ 1-Click Install XTTS' बटन दबाएं।")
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
        raise HTTPException(status_code=400, detail="कोई रेफरेंस ऑडियो या सेव प्रोफाइल नहीं मिली।")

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
        raise HTTPException(status_code=500, detail=f"XTTS एरर: {err}")

    apply_daw_mastering(raw_wav, final_wav, final_mp3, m)
    for tf in tmp_files:
        if os.path.exists(tf):
            try:
                os.remove(tf)
            except Exception:
                pass

    take = register_take("XTTS Clone PRO", f"XTTS • {tag} ({lang})", final_wav, final_mp3)
    return {"take": take, "message": f"✅ XTTS Clone PRO तैयार! ({tag}, {elapsed:.1f}s) • DAW Mastering लागू हुई।"}


@app.post("/api/generate/edge")
async def api_gen_edge(req: EdgeReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    if not HAS_EDGE:
        raise HTTPException(status_code=500, detail="edge-tts इंस्टॉल नहीं है।")
    script = req.text.strip()
    sn = (req.voice or "hi-IN-MadhurNeural").split("|")[0].strip()
    if re.search(r"[\u0900-\u097F]", script) and (not sn.startswith("hi-IN")) and ("Multilingual" not in sn):
        raise HTTPException(status_code=400, detail=f"{sn} देवनागरी हिंदी नहीं पढ़ सकती! hi-IN-MadhurNeural, Swara या कोई Multilingual आवाज़ चुनें।")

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
            raise HTTPException(status_code=502, detail=f"Edge-TTS एरर: {e2}")

    apply_daw_mastering(raw_mp3, final_wav, final_mp3, m)
    try:
        os.remove(raw_mp3)
    except Exception:
        pass
    short = sn.replace("Neural", "")[:22]
    take = register_take("Microsoft Neural", f"Neural • {short}", final_wav, final_mp3)
    return {"take": take, "message": f"✅ Microsoft Neural ऑडियो तैयार: {sn}{note}"}


def call_gemini_tts_sync(key, model_id, voice_name, prompt_text):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}}
        }
    }
    r = requests.post(url, json=payload, timeout=90)
    data = r.json()
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {data.get('error', {}).get('message', r.text[:180])}")
    for p in data.get("candidates", [{}])[0].get("content", {}).get("parts", []):
        inl = p.get("inlineData") or p.get("inline_data")
        if inl and inl.get("data"):
            return base64.b64decode(inl["data"]), inl.get("mimeType") or inl.get("mime_type") or "audio/L16;rate=24000"
    raise RuntimeError("No audio output from Gemini")


@app.post("/api/gemini/probe")
def api_gemini_probe(req: ProbeReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    if not RUNTIME_GEMINI_KEYS:
        return {"any_pass": False, "report": "⚠️ कोई Gemini API Key नहीं मिली — ⚙️ API Keys टैब या Colab 🔑 Secrets में जोड़ें।"}
    lines, any_pass = [], False
    for i, key in enumerate(RUNTIME_GEMINI_KEYS, 1):
        masked = key[:6] + "..." + key[-4:] if len(key) > 10 else "***"
        try:
            b, _ = call_gemini_tts_sync(key, req.model, "Puck", "नमस्ते।")
            lines.append(f"✅ Key #{i} ({masked}): PASS ({len(b)} bytes)")
            any_pass = True
        except Exception as e:
            lines.append(f"❌ Key #{i} ({masked}): {str(e)[:140]}")
    return {"any_pass": any_pass, "report": "\n".join(lines)}


@app.post("/api/generate/gemini")
async def api_gen_gemini(req: GemReq, x_studio_token: Optional[str] = Header(None)):
    global GEMINI_KEY_IDX
    require_auth(x_studio_token)
    if not RUNTIME_GEMINI_KEYS:
        raise HTTPException(status_code=400, detail="कोई Gemini API Key नहीं मिली! बाएँ ⚙️ API Keys & System टैब में अपनी Keys डालें।")
    vname = (req.voice or "Puck").split("—")[0].strip()
    prompt = f"Speak in this style ({req.style}). Read only:\n\n{req.text.strip()}" if req.style else req.text.strip()

    n = len(RUNTIME_GEMINI_KEYS)
    start = GEMINI_KEY_IDX % n
    errs, raw_bytes, mime, used_i = [], None, None, 0
    for step in range(n):
        idx = (start + step) % n
        try:
            raw_bytes, mime = await asyncio.to_thread(call_gemini_tts_sync, RUNTIME_GEMINI_KEYS[idx], req.model, vname, prompt)
            used_i = idx + 1
            GEMINI_KEY_IDX = (idx + 1) % n
            break
        except Exception as e:
            errs.append(f"Key #{idx+1}: {str(e)[:140]}")

    if raw_bytes is None:
        raise HTTPException(status_code=429, detail="सभी Gemini Keys फेल हुईं:\n" + "\n".join(errs))

    uid = uuid.uuid4().hex[:8]
    raw_wav = os.path.join(OUT_DIR, f"graw_{uid}.wav")
    final_wav = os.path.join(OUT_DIR, f"gem_{uid}.wav")
    final_mp3 = os.path.join(OUT_DIR, f"gem_{uid}.mp3")
    if "pcm" in mime.lower() or "l16" in mime.lower():
        rm = re.search(r"rate=(\d+)", mime)
        with wave.open(raw_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(rm.group(1)) if rm else 24000)
            wf.writeframes(raw_bytes)
    else:
        open(raw_wav, "wb").write(raw_bytes)

    apply_daw_mastering(raw_wav, final_wav, final_mp3, req.mastering or {})
    try:
        os.remove(raw_wav)
    except Exception:
        pass
    take = register_take("Gemini Studio", f"Gemini • {vname} (K#{used_i})", final_wav, final_mp3)
    return {"take": take, "message": f"✅ Gemini ऑडियो तैयार: {vname} [Key #{used_i}/{n} इस्तेमाल हुई]"}


@app.post("/api/script/openrouter")
async def api_openrouter(req: ScriptReq, x_studio_token: Optional[str] = Header(None)):
    require_auth(x_studio_token)
    if not RUNTIME_OPENROUTER_KEY:
        raise HTTPException(status_code=400, detail="OpenRouter API Key नहीं मिली — ⚙️ API Keys टैब या Colab Secrets में जोड़ें।")
    sys_p = (
        "You are an expert Indian YouTube voiceover scriptwriter. Return ONLY the spoken Hindi/Hinglish voiceover text "
        "in clean Devanagari Hindi with natural punctuation (commas, '।', '...', '!'). No brackets, emojis, timestamps, or stage notes."
    )
    user_p = f"Style: {req.style}\nTopic / Rough Draft:\n{req.topic}\n\nWrite a crisp spoken voiceover script:"
    r = await asyncio.to_thread(
        requests.post,
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {RUNTIME_OPENROUTER_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://colab.research.google.com",
            "X-Title": "AI Voice Studio PRO DAW v5.2"
        },
        json={"model": req.model, "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], "temperature": 0.7},
        timeout=60
    )
    data = r.json()
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=data.get("error", {}).get("message", r.text[:200]))
    out = data["choices"][0]["message"]["content"].strip()
    return {"script": out, "message": f"✅ OpenRouter ({data.get('model', req.model)}) से स्क्रिप्ट तैयार!"}


@app.post("/api/keys")
def api_save_keys(req: KeysReq, x_studio_token: Optional[str] = Header(None)):
    global RUNTIME_OPENROUTER_KEY
    require_auth(x_studio_token)
    added = 0
    for k in req.gemini_keys:
        k = k.strip()
        if k and k not in RUNTIME_GEMINI_KEYS:
            RUNTIME_GEMINI_KEYS.append(k)
            added += 1
    if req.openrouter_key.strip():
        RUNTIME_OPENROUTER_KEY = req.openrouter_key.strip()
    return {"message": f"✅ सेव हो गया! कुल {len(RUNTIME_GEMINI_KEYS)} Gemini Key(s) एक्टिव हैं (+{added} नई) • OpenRouter: {'ON ✅' if RUNTIME_OPENROUTER_KEY else 'OFF'}"}


# ================= PERMANENT / TUNNEL LAUNCH =================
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
        print(f"⚠️ Ngrok एरर ({e}) — Cloudflare Tunnel पर स्विच हो रहा है...")
        return None, None


def start_cloudflared_tunnel(port):
    bin_path = "/usr/local/bin/cloudflared"
    if not os.path.exists(bin_path):
        print("⬇️ Cloudflare Quick Tunnel डाउनलोड हो रहा है (बस 3 सेकंड)...")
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
    is_cloud = bool(os.environ.get("SPACE_ID") or os.environ.get("RENDER") or (os.environ.get("PORT") and not os.path.exists("/content")))
    if is_cloud:
        port = int(os.environ.get("PORT", "7860"))
        print("=" * 64, flush=True)
        print("🎙️  AI VOICE STUDIO PRO — CYBER DAW v5.2 CLOUD EDITION LIVE!", flush=True)
        print(f"🔐 Username: {STUDIO_USER} | Password Source: {PWD_SOURCE}", flush=True)
        print(f"🌐 Neural: {len(EDGE_VOICES_LIST)} Voices | Gemini Keys: {len(RUNTIME_GEMINI_KEYS)} | OpenRouter: {'ON' if RUNTIME_OPENROUTER_KEY else 'OFF'}", flush=True)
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
    tunnel_type = "Ngrok Permanent Link 🔒 (हमेशा यही रहेगा)" if pub_url else "Cloudflare Temporary Link (परमानेंट के लिए NGROK_AUTHTOKEN + NGROK_DOMAIN जोड़ें)"
    if not pub_url:
        pub_url, cf_proc = start_cloudflared_tunnel(port)
    if not pub_url:
        pub_url = start_gradio_fallback_tunnel(port)
        tunnel_type = "Gradio Temporary Link"

    gpu_ok, gpu_name, gpu_vram = get_gpu_info()
    print("=" * 70)
    print("🎙️  AI VOICE STUDIO PRO — CYBER DAW v5.2 (PERMANENT LOCKED EDITION)")
    print("=" * 70)
    print(f"🌐 STUDIO LINK : {pub_url or f'http://127.0.0.1:{port}'}")
    print(f"🔗 Tunnel      : {tunnel_type}")
    print(f"🔐 Username    : {STUDIO_USER}")
    print(f"🔑 Password    : {STUDIO_PASS}   [{PWD_SOURCE}]")
    print("💡 टिप: इस टैबलेट पर 1 बार लॉग-इन करते ही पासवर्ड याद रहेगा — दूसरों के लिए लॉक रहेगा!")
    print("-" * 70)
    print(f"⚡ Hardware    : {gpu_name} ({gpu_vram})" if gpu_ok else "⚡ Hardware    : CPU Only")
    print(f"🧬 XTTS Engine : {'Ready ✅' if xtts_is_ready() else 'ऐप के अंदर 1-Click Install XTTS दबाएं'}")
    print(f"🌐 Neural 300+ : {len(EDGE_VOICES_LIST)} Voices Loaded ✅")
    print(f"✨ Gemini Keys : {len(RUNTIME_GEMINI_KEYS)} Secret(s) Active")
    print(f"✍️ OpenRouter  : {'Connected ✅' if RUNTIME_OPENROUTER_KEY else 'UI Settings में डालें'}")
    print("=" * 70)
    print("⏳ यह सेल चालू रहने दें (बंद करने के लिए Stop दबाएं)...")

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
        print("🛑 AI Voice Studio PRO बंद हो गया।")


if __name__ == "__main__":
    launch_studio()
