/* ============================================================
 * Kaushik_AI_Studio — Clean Material Design 3 SPA
 * Strict per-user IndexedDB & localStorage isolation
 * ============================================================ */

const SESSION_KEYS = {
  token: 'avs_session_token',
  email: 'avs_session_email',
};

const DEFAULT_SETTINGS = {
  theme: 'light',
  persona: 'general',
  customSystemPrompt: '',
  model: 'auto',
  autoSpeak: false,
  voiceId: 'hi-IN-SwaraNeural',
  voiceProvider: 'neural',
  ttsModel: 'gemini-2.5-flash-preview-tts',
  emotion: 'neutral',
  speed: 1.0,
  pitch_hz: 0,
  pause_sec: 0.25,
  gain_db: 0,
  warmth: 20,
  clarity: 25,
  noise_reduce: true,
  remove_silence: false,
  loudnorm: true,
  micLang: 'hi-IN',
  keys: { gem1: '', gem2: '', cfAcc: '', cfTok: '', or1: '', or2: '' },
};

const STATE = {
  token: localStorage.getItem(SESSION_KEYS.token) || '',
  user: null,
  db: null,
  authMode: 'login',
  activeView: 'chat',

  voices: { neural: [], gemini: [], all: [], total: 0 },
  emotions: [],
  personas: [],
  models: [],
  voiceFilter: 'all',
  voicesShown: 60,

  settings: cloneDefaults(),
  chats: [],
  activeChatId: null,
  pendingPhoto: null, // { dataUrl, b64, mime, name }
  pendingFile: null,  // { name, text, chars, mime }
  pendingVideo: null, // { name, frames: [{dataUrl, b64, mime, timestamp_sec}], durationSec, resolution, metaText }
  chatAbort: null,
  chatStreaming: false,

  ttsAbort: null,
  lastScriptPack: null,

  clips: [],
  playerClip: null,
  playerBlobUrl: null,
  playerSpeeds: [1, 1.25, 1.5, 2, 0.75],
  playerSpeedIdx: 0,

  previewAudio: null,
  previewBlobUrl: null,
  previewMemCache: new Map(), // cacheKey -> { blob, url, createdAt }

  editorClip: null, // { id?, title, blob, mimeType, duration, script, voiceId, voiceName, provider, emotion }
  editorPeaks: [],
  trimStartPct: 0,
  trimEndPct: 1,
  editorPreviewAudio: null,
  editorPreviewUrl: null,

  recognition: null,
  isListening: false,

  speakingMsgIdx: null,
  speakLoadingIdx: null,
  speakAbort: null,
  speakAudio: null,
  speakBlobUrl: null,
  listenMemCache: new Map(), // cacheKey -> { blob, url, createdAt }

  objectUrls: new Set(),
};

function cloneDefaults() {
  return JSON.parse(JSON.stringify(DEFAULT_SETTINGS));
}

function userEmailNs() {
  return (STATE.user && STATE.user.email ? STATE.user.email : '').trim().toLowerCase();
}

function lsKey(prefix) {
  return `${prefix}_${userEmailNs()}`;
}

function esc(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toast(msg, type = '') {
  const wrap = document.getElementById('toastContainer');
  if (!wrap) return;
  const el = document.createElement('div');
  el.className = 'toast ' + type;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => { el.remove(); }, type === 'error' ? 4500 : 2800);
}

function copyText(txt, label = 'Copied') {
  if (!txt) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(() => toast(label, 'success')).catch(() => fallbackCopy(txt, label));
  } else {
    fallbackCopy(txt, label);
  }
}
function fallbackCopy(txt, label) {
  const ta = document.createElement('textarea');
  ta.value = txt;
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand('copy'); toast(label, 'success'); } catch (_) {}
  document.body.removeChild(ta);
}
function copyTextEl(id, label = 'Copied') {
  const el = document.getElementById(id);
  if (el) copyText(el.value || el.textContent || '', label);
}

function trackUrl(blob) {
  const u = URL.createObjectURL(blob);
  STATE.objectUrls.add(u);
  return u;
}
function revokeUrl(url) {
  if (url && STATE.objectUrls.has(url)) {
    try { URL.revokeObjectURL(url); } catch (_) {}
    STATE.objectUrls.delete(url);
  }
}
function revokeAllUrls() {
  for (const u of STATE.objectUrls) {
    try { URL.revokeObjectURL(u); } catch (_) {}
  }
  STATE.objectUrls.clear();
}

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function fmtBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function stripMarkdownForSpeech(md) {
  return String(md || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\[([^\]]+)\]\((?:[^)]+)\)/g, '$1')
    .replace(/https?:\/\/\S+|www\.\S+/gi, ' ')
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE00}-\u{FE0F}\u{200D}]/gu, '')
    .replace(/[#*_~>`|]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/* ============================================================
 * PER-USER INDEXEDDB (STRICT ISOLATION)
 * ============================================================ */
function openUserDb(email) {
  return new Promise((resolve, reject) => {
    const safeNs = String(email || 'anon').trim().toLowerCase().replace(/[^a-z0-9@._-]/g, '_');
    const dbName = `avs_user_${safeNs}`;
    const req = indexedDB.open(dbName, 2);
    req.onupgradeneeded = (ev) => {
      const db = ev.target.result;
      if (!db.objectStoreNames.contains('chats')) db.createObjectStore('chats', { keyPath: 'id' });
      if (!db.objectStoreNames.contains('clips')) db.createObjectStore('clips', { keyPath: 'id' });
      if (!db.objectStoreNames.contains('previews')) db.createObjectStore('previews', { keyPath: 'key' });
      if (!db.objectStoreNames.contains('scripts')) db.createObjectStore('scripts', { keyPath: 'id' });
      if (!db.objectStoreNames.contains('video_projects')) db.createObjectStore('video_projects', { keyPath: 'id' });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function idbPut(store, obj) {
  return new Promise((resolve, reject) => {
    if (!STATE.db) return resolve();
    const tx = STATE.db.transaction(store, 'readwrite');
    tx.objectStore(store).put(obj);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

function idbGet(store, key) {
  return new Promise((resolve) => {
    if (!STATE.db) return resolve(null);
    const tx = STATE.db.transaction(store, 'readonly');
    const req = tx.objectStore(store).get(key);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => resolve(null);
  });
}

function idbGetAll(store) {
  return new Promise((resolve) => {
    if (!STATE.db) return resolve([]);
    const tx = STATE.db.transaction(store, 'readonly');
    const req = tx.objectStore(store).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => resolve([]);
  });
}

function idbDelete(store, key) {
  return new Promise((resolve) => {
    if (!STATE.db) return resolve();
    const tx = STATE.db.transaction(store, 'readwrite');
    tx.objectStore(store).delete(key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}

/* ============================================================
 * API HELPERS + RENDER WAKE-UP BANNER
 * ============================================================ */
function authHeaders(extra = {}) {
  const k = (STATE.settings && STATE.settings.keys) || {};
  const h = Object.assign({ 'X-Studio-Token': STATE.token }, extra);
  if (k.gem1) h['X-User-Gemini-Key'] = k.gem1;
  if (k.gem2) h['X-User-Gemini-Key-2'] = k.gem2;
  if (k.cfAcc) h['X-User-CF-Account-Id'] = k.cfAcc;
  if (k.cfTok) h['X-User-CF-Api-Token'] = k.cfTok;
  if (k.or1) h['X-User-OpenRouter-Key'] = k.or1;
  if (k.or2) h['X-User-OpenRouter-Key-2'] = k.or2;
  return h;
}

async function apiFetch(url, opts = {}) {
  opts.headers = authHeaders(opts.headers || {});
  const res = await fetch(url, opts);
  if (res.status === 401) {
    logout(true);
    throw new Error('Session expired. Please log in again.');
  }
  return res;
}

async function pingHealthWithWakeup() {
  const banner = document.getElementById('wakeupBanner');
  const timer = setTimeout(() => { banner.style.display = 'flex'; }, 3000);
  try {
    await fetch('/api/health', { cache: 'no-store' });
  } catch (_) {
    // Keep banner briefly if unreachable
  } finally {
    clearTimeout(timer);
    banner.style.display = 'none';
  }
}

/* ============================================================
 * AUTHENTICATION & STRICT LOGOUT/SWITCH ISOLATION
 * ============================================================ */
const OWNER_EMAIL = 'kaushikrajraj73@gmail.com';
let GOOGLE_CLIENT_ID = '';
let GOOGLE_GSI_INIT_DONE = false;

function isOwnerUser() {
  return Boolean(STATE.user && String(STATE.user.email || '').trim().toLowerCase() === OWNER_EMAIL);
}

function toggleManualAuthForm(forceShow = null) {
  const wrap = document.getElementById('manualAuthWrap');
  const btn = document.getElementById('toggleManualAuthBtn');
  if (!wrap) return;
  const show = forceShow !== null ? forceShow : (wrap.style.display === 'none');
  wrap.style.display = show ? 'block' : 'none';
  if (btn) btn.textContent = show ? 'Hide email & password form' : 'Sign in with email & password';
}

function handleGoogleFallbackClick() {
  const hint = document.getElementById('googleStatusHint');
  if (!GOOGLE_CLIENT_ID) {
    if (hint) {
      hint.textContent = 'Google Sign-In is ready — add GOOGLE_CLIENT_ID in Render Environment to enable the one-tap account picker. Meanwhile, sign in below with email & password.';
      hint.style.display = 'block';
    }
    toggleManualAuthForm(true);
    const em = document.getElementById('authEmail');
    if (em) em.focus();
    return;
  }
  initGoogleIdentity(true);
}

async function fetchPublicConfig() {
  try {
    const r = await fetch('/api/config');
    if (!r.ok) return;
    const cfg = await r.json();
    GOOGLE_CLIENT_ID = String(cfg.google_client_id || '').trim();
  } catch (_) {}
}

function initGoogleIdentity(triggerPrompt = true) {
  const btnWrap = document.getElementById('googleBtnWrap');
  const fallbackBtn = document.getElementById('googleFallbackBtn');
  const hint = document.getElementById('googleStatusHint');
  if (!GOOGLE_CLIENT_ID) {
    if (btnWrap) btnWrap.style.display = 'none';
    if (fallbackBtn) fallbackBtn.style.display = 'inline-flex';
    return;
  }
  if (!window.google || !window.google.accounts || !window.google.accounts.id) {
    // Wait briefly for deferred GSI script
    let tries = 0;
    const timer = setInterval(() => {
      tries += 1;
      if (window.google && window.google.accounts && window.google.accounts.id) {
        clearInterval(timer);
        initGoogleIdentity(triggerPrompt);
      } else if (tries >= 25) {
        clearInterval(timer);
        if (btnWrap) btnWrap.style.display = 'none';
        if (fallbackBtn) fallbackBtn.style.display = 'inline-flex';
        if (hint) {
          hint.textContent = 'Could not load Google Sign-In. You can use email & password below.';
          hint.style.display = 'block';
        }
      }
    }, 200);
    return;
  }
  if (!GOOGLE_GSI_INIT_DONE) {
    window.google.accounts.id.initialize({
      client_id: GOOGLE_CLIENT_ID,
      callback: handleGoogleCredentialResponse,
      auto_select: false,
      cancel_on_tap_outside: true,
      context: 'signin',
      ux_mode: 'popup',
    });
    GOOGLE_GSI_INIT_DONE = true;
  }
  if (btnWrap) {
    btnWrap.innerHTML = '';
    btnWrap.style.display = 'flex';
    window.google.accounts.id.renderButton(btnWrap, {
      theme: document.documentElement.getAttribute('data-theme') === 'dark' ? 'filled_black' : 'outline',
      size: 'large',
      shape: 'pill',
      text: 'continue_with',
      logo_alignment: 'left',
      width: Math.min(320, Math.max(240, (window.innerWidth || 360) - 72)),
    });
  }
  if (fallbackBtn) fallbackBtn.style.display = 'none';
  if (hint) hint.style.display = 'none';
  if (triggerPrompt && !STATE.token) {
    try { window.google.accounts.id.prompt(); } catch (_) {}
  }
}

async function handleGoogleCredentialResponse(response) {
  const errBox = document.getElementById('authError');
  const hint = document.getElementById('googleStatusHint');
  if (!response || !response.credential) {
    toast('Google sign-in was cancelled.', 'error');
    return;
  }
  if (hint) {
    hint.textContent = 'Signing in with Google...';
    hint.style.display = 'block';
  }
  if (errBox) errBox.style.display = 'none';
  try {
    const r = await fetch('/api/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ credential: response.credential }),
    });
    const d = await r.json();
    if (!r.ok || !d.token) throw new Error(d.detail || 'Google sign-in failed');
    clearInMemorySessionUI();
    STATE.token = d.token;
    STATE.user = d.user;
    localStorage.setItem(SESSION_KEYS.token, d.token);
    localStorage.setItem(SESSION_KEYS.email, d.user.email);
    await bootUserSession();
    toast(`Welcome, ${d.user.name || d.user.email}`, 'success');
  } catch (e) {
    if (hint) {
      hint.textContent = e.message || 'Google sign-in failed.';
      hint.style.display = 'block';
    }
    toast(e.message || 'Google sign-in failed', 'error');
  }
}

function setAuthMode(mode) {
  STATE.authMode = mode;
  document.getElementById('authTabLogin').classList.toggle('active', mode === 'login');
  document.getElementById('authTabSignup').classList.toggle('active', mode === 'signup');
  document.getElementById('authNameWrap').style.display = mode === 'signup' ? 'block' : 'none';
  document.getElementById('authSubmitBtn').textContent = mode === 'signup' ? 'Create Account' : 'Log In';
  document.getElementById('authPassword').autocomplete = mode === 'signup' ? 'new-password' : 'current-password';
  document.getElementById('authError').style.display = 'none';
}

async function handleAuthSubmit(ev) {
  ev.preventDefault();
  const btn = document.getElementById('authSubmitBtn');
  const errBox = document.getElementById('authError');
  errBox.style.display = 'none';
  const email = document.getElementById('authEmail').value.trim();
  const password = document.getElementById('authPassword').value;
  const name = document.getElementById('authName').value.trim();
  btn.disabled = true;

  try {
    const endpoint = STATE.authMode === 'signup' ? '/api/auth/signup' : '/api/auth/login';
    const body = STATE.authMode === 'signup' ? { email, password, name } : { email, password };
    const r = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok || !d.token) {
      throw new Error(d.detail || 'Authentication failed');
    }
    // Strict wipe of previous account's in-memory UI state before switching
    clearInMemorySessionUI();
    STATE.token = d.token;
    STATE.user = d.user;
    localStorage.setItem(SESSION_KEYS.token, d.token);
    localStorage.setItem(SESSION_KEYS.email, d.user.email);
    document.getElementById('authPassword').value = '';
    await bootUserSession();
  } catch (e) {
    errBox.textContent = e.message;
    errBox.style.display = 'block';
  } finally {
    btn.disabled = false;
  }
}

function clearInMemorySessionUI() {
  if (STATE.chatAbort) { STATE.chatAbort.abort(); STATE.chatAbort = null; }
  if (STATE.ttsAbort) { STATE.ttsAbort.abort(); STATE.ttsAbort = null; }
  stopMic();
  stopSpeakingReply();
  clearListenMemCache();
  dismissPlayer();
  stopPreviewAudio();
  clearPreviewMemCache();
  stopEditorPreview();
  revokeAllUrls();

  if (STATE.db) {
    try { STATE.db.close(); } catch (_) {}
    STATE.db = null;
  }

  STATE.chats = [];
  STATE.activeChatId = null;
  STATE.clips = [];
  STATE.pendingPhoto = null;
  STATE.pendingFile = null;
  STATE.pendingVideo = null;
  STATE.lastScriptPack = null;
  STATE.editorClip = null;
  STATE.editorPeaks = [];
  STATE.settings = cloneDefaults();

  // Clear DOM content so nothing from previous account remains visible
  const clearIds = [
    'chatMessages', 'chatHistoryList', 'composerAttachments', 'libraryList',
    'scriptPackBody', 'scriptSeoTitle', 'scriptSeoDesc', 'scriptSeoTags',
    'scriptHookBox', 'scriptHashtagsWrap', 'adminLogsList', 'adminLogsSummary',
  ];
  clearIds.forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    if ('value' in el) el.value = '';
    else el.innerHTML = '';
  });
  const adminSec = document.getElementById('adminLogsSection');
  if (adminSec) adminSec.style.display = 'none';
  ['chatInput', 'voiceScriptInput', 'scriptTopicInput', 'chatSearchInput', 'libSearchInput', 'voiceSearchInput', 'keyGem1', 'keyGem2', 'keyCfAcc', 'keyCfTok', 'keyOr1', 'keyOr2'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.value = '';
  });
  document.getElementById('scriptPackCard').style.display = 'none';
  document.getElementById('editorClipTitle').textContent = 'No clip selected';
  document.getElementById('editorClipMeta').textContent = 'Open a clip from Library, click Trim in the bottom player, or upload an audio file.';
  document.getElementById('btnEditorPreview').disabled = true;
  document.getElementById('btnEditorReset').disabled = true;
  document.getElementById('btnApplyTrim').disabled = true;
  document.getElementById('btnRemoveSilence').disabled = true;
  drawEditorWaveform();
  if (typeof window.veResetOnLogout === 'function') window.veResetOnLogout();

  document.documentElement.setAttribute('data-theme', 'light');
}

function logout(silent = false) {
  if (window.google && window.google.accounts && window.google.accounts.id) {
    try { window.google.accounts.id.disableAutoSelect(); } catch (_) {}
  }
  clearInMemorySessionUI();
  STATE.token = '';
  STATE.user = null;
  localStorage.removeItem(SESSION_KEYS.token);
  localStorage.removeItem(SESSION_KEYS.email);
  closeSettings();
  closeDrawers();
  document.getElementById('appShell').style.display = 'none';
  document.getElementById('authScreen').style.display = 'flex';
  toggleManualAuthForm(false);
  initGoogleIdentity(!silent);
  if (!silent) toast('Logged out cleanly');
}

/* ============================================================
 * SESSION BOOTSTRAP
 * ============================================================ */
async function initApp() {
  await Promise.all([pingHealthWithWakeup(), fetchPublicConfig()]);
  const tok = localStorage.getItem(SESSION_KEYS.token);
  if (!tok) {
    document.getElementById('authScreen').style.display = 'flex';
    initGoogleIdentity(true);
    return;
  }
  STATE.token = tok;
  await bootUserSession();
}

function renderUserAvatar(user) {
  const av = document.getElementById('userAvatar');
  if (!av) return;
  const fallbackLetter = esc((user.name || user.email || 'U')[0].toUpperCase());
  if (user.avatar_url && /^https?:\/\//i.test(user.avatar_url)) {
    av.innerHTML = `<img src="${esc(user.avatar_url)}" alt="${fallbackLetter}" referrerpolicy="no-referrer" onerror="this.parentElement.textContent='${fallbackLetter}'" />`;
  } else {
    av.textContent = (user.name || user.email || 'U')[0].toUpperCase();
  }
}

async function bootUserSession() {
  try {
    const r = await apiFetch('/api/bootstrap');
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Could not load studio');

    STATE.user = data.user;
    localStorage.setItem(SESSION_KEYS.email, data.user.email);

    // Open strictly isolated per-user IndexedDB
    STATE.db = await openUserDb(data.user.email);

    // Load voices & catalog
    const nVoices = (data.voices && data.voices.neural) || [];
    const gVoices = (data.voices && data.voices.gemini) || [];
    STATE.voices = {
      neural: nVoices,
      gemini: gVoices,
      all: [...gVoices, ...nVoices],
      total: nVoices.length + gVoices.length,
    };
    STATE.emotions = data.emotions || [];
    STATE.personas = data.personas || [];
    STATE.models = data.models || [];

    // Load per-user settings & drafts
    loadUserSettings();
    loadDrafts();

    // Update header/account UI (with Google profile picture if available)
    document.getElementById('userDisplayName').textContent = data.user.name || data.user.email;
    document.getElementById('userDisplayEmail').textContent = data.user.email;
    renderUserAvatar(data.user);
    document.getElementById('settingsAccountInfo').textContent = `Signed in as ${data.user.email}`;

    // Strictly show Admin Logs section ONLY for kaushikrajraj73@gmail.com
    const adminSec = document.getElementById('adminLogsSection');
    if (adminSec) adminSec.style.display = isOwnerUser() ? 'block' : 'none';

    const pill = document.getElementById('statusPill');
    if (data.status && data.status.connected) {
      pill.classList.remove('warn');
      pill.innerHTML = `<span class="status-dot"></span><span>Connected<span class="status-txt-long"> • Ready</span></span>`;
    }

    // Populate dropdowns & controls
    populateSelectors();
    applySettingsToUI();

    // Load per-user chats & clips from IndexedDB
    await loadUserChats();
    await loadUserClips();

    // Show app shell
    document.getElementById('authScreen').style.display = 'none';
    document.getElementById('appShell').style.display = 'flex';
    switchView('chat');
    renderVoicesGrid();
    updateVoiceStats();
    updateActiveVoiceBadge();
    drawEditorWaveform();
  } catch (e) {
    logout(true);
    toast(e.message || 'Please log in', 'error');
  }
}

/* ============================================================
 * SETTINGS & DRAFTS (PER-USER LOCALSTORAGE)
 * ============================================================ */
function loadUserSettings() {
  const defaults = cloneDefaults();
  try {
    const raw = localStorage.getItem(lsKey('settings'));
    if (raw) {
      const parsed = JSON.parse(raw);
      STATE.settings = Object.assign({}, defaults, parsed, {
        keys: Object.assign({}, defaults.keys, (parsed && parsed.keys) || {}),
      });
    } else {
      STATE.settings = defaults;
    }
  } catch (_) {
    STATE.settings = defaults;
  }
  applyTheme(STATE.settings.theme || 'light');
}

function onChatModelChange(val) {
  const chosen = val || 'auto';
  STATE.settings.model = chosen;
  ['chatModelSelect', 'chatModelSelectInline'].forEach((id) => {
    const el = document.getElementById(id);
    if (el && Array.from(el.options).some((o) => o.value === chosen)) el.value = chosen;
  });
  saveUserSettings();
}

function saveUserSettings() {
  if (!STATE.user) return;
  const s = STATE.settings;
  const csp = document.getElementById('customSystemPrompt');
  const cm = document.getElementById('chatModelSelect');
  const cmi = document.getElementById('chatModelSelectInline');
  const as = document.getElementById('autoSpeakToggle');
  const em = document.getElementById('emotionSelect');
  if (csp) s.customSystemPrompt = csp.value;
  if (cm && cm.value) s.model = cm.value;
  else if (cmi && cmi.value) s.model = cmi.value;
  if (as) s.autoSpeak = as.checked;
  if (em) s.emotion = em.value;
  s.speed = parseFloat(document.getElementById('slSpeed').value);
  s.pitch_hz = parseInt(document.getElementById('slPitch').value, 10);
  s.pause_sec = parseFloat(document.getElementById('slPause').value);
  s.gain_db = parseFloat(document.getElementById('slGain').value);
  s.warmth = parseInt(document.getElementById('slWarmth').value, 10);
  s.clarity = parseInt(document.getElementById('slClarity').value, 10);
  s.noise_reduce = document.getElementById('tgNoise').checked;
  s.remove_silence = document.getElementById('tgSilence').checked;
  s.loudnorm = document.getElementById('tgLoud').checked;
  try { localStorage.setItem(lsKey('settings'), JSON.stringify(s)); } catch (_) {}
}

function savePersonalKeys() {
  STATE.settings.keys = {
    gem1: document.getElementById('keyGem1').value.trim(),
    gem2: document.getElementById('keyGem2').value.trim(),
    cfAcc: document.getElementById('keyCfAcc').value.trim(),
    cfTok: document.getElementById('keyCfTok').value.trim(),
    or1: document.getElementById('keyOr1').value.trim(),
    or2: document.getElementById('keyOr2').value.trim(),
  };
  saveUserSettings();
  toast('Personal keys saved locally for this account', 'success');
}

function applySettingsToUI() {
  const s = STATE.settings;
  document.getElementById('customSystemPrompt').value = s.customSystemPrompt || '';
  const desiredModel = s.model || 'auto';
  ['chatModelSelect', 'chatModelSelectInline'].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    if (Array.from(el.options).some((o) => o.value === desiredModel)) el.value = desiredModel;
    else el.value = 'auto';
  });
  document.getElementById('autoSpeakToggle').checked = !!s.autoSpeak;
  document.getElementById('emotionSelect').value = s.emotion || 'neutral';
  document.getElementById('slSpeed').value = s.speed;
  document.getElementById('slPitch').value = s.pitch_hz;
  document.getElementById('slPause').value = s.pause_sec;
  document.getElementById('slGain').value = s.gain_db;
  document.getElementById('slWarmth').value = s.warmth;
  document.getElementById('slClarity').value = s.clarity;
  document.getElementById('tgNoise').checked = !!s.noise_reduce;
  document.getElementById('tgSilence').checked = !!s.remove_silence;
  document.getElementById('tgLoud').checked = !!s.loudnorm;
  document.getElementById('micLangBtn').textContent = s.micLang || 'hi-IN';

  const k = s.keys || {};
  document.getElementById('keyGem1').value = k.gem1 || '';
  document.getElementById('keyGem2').value = k.gem2 || '';
  document.getElementById('keyCfAcc').value = k.cfAcc || '';
  document.getElementById('keyCfTok').value = k.cfTok || '';
  document.getElementById('keyOr1').value = k.or1 || '';
  document.getElementById('keyOr2').value = k.or2 || '';

  syncAudioControlLabels();
  syncVoiceDropdowns();
  renderPersonaChips();
}

function syncAudioControls() {
  syncAudioControlLabels();
  saveUserSettings();
}
function syncAudioControlLabels() {
  document.getElementById('valSpeed').textContent = parseFloat(document.getElementById('slSpeed').value).toFixed(2) + 'x';
  const pi = parseInt(document.getElementById('slPitch').value, 10);
  document.getElementById('valPitch').textContent = (pi >= 0 ? '+' : '') + pi + ' Hz';
  document.getElementById('valPause').textContent = parseFloat(document.getElementById('slPause').value).toFixed(2) + 's';
  const g = parseFloat(document.getElementById('slGain').value);
  document.getElementById('valGain').textContent = (g >= 0 ? '+' : '') + g.toFixed(1) + ' dB';
  document.getElementById('valWarmth').textContent = document.getElementById('slWarmth').value + '%';
  document.getElementById('valClarity').textContent = document.getElementById('slClarity').value + '%';
}
function resetAudioControls() {
  Object.assign(STATE.settings, {
    speed: 1.0, pitch_hz: 0, pause_sec: 0.25, gain_db: 0,
    warmth: 20, clarity: 25, noise_reduce: true, remove_silence: false, loudnorm: true, emotion: 'neutral',
  });
  applySettingsToUI();
  saveUserSettings();
  toast('Audio controls reset');
}
function getMasteringObj() {
  return {
    speed: parseFloat(document.getElementById('slSpeed').value),
    pitch_hz: parseInt(document.getElementById('slPitch').value, 10),
    pause_sec: parseFloat(document.getElementById('slPause').value),
    gain_db: parseFloat(document.getElementById('slGain').value),
    warmth: parseInt(document.getElementById('slWarmth').value, 10),
    clarity: parseInt(document.getElementById('slClarity').value, 10),
    noise_reduce: document.getElementById('tgNoise').checked,
    remove_silence: document.getElementById('tgSilence').checked,
    loudnorm: document.getElementById('tgLoud').checked,
  };
}

function saveDrafts() {
  if (!STATE.user) return;
  const d = {
    chatInput: document.getElementById('chatInput').value,
    voiceScript: document.getElementById('voiceScriptInput').value,
    scriptTopic: document.getElementById('scriptTopicInput').value,
    scriptBody: document.getElementById('scriptPackBody').value,
  };
  try { localStorage.setItem(lsKey('drafts'), JSON.stringify(d)); } catch (_) {}
}
function loadDrafts() {
  if (!STATE.user) return;
  try {
    const raw = localStorage.getItem(lsKey('drafts'));
    if (!raw) return;
    const d = JSON.parse(raw);
    if (d.chatInput) document.getElementById('chatInput').value = d.chatInput;
    if (d.voiceScript) document.getElementById('voiceScriptInput').value = d.voiceScript;
    if (d.scriptTopic) document.getElementById('scriptTopicInput').value = d.scriptTopic;
    if (d.scriptBody) document.getElementById('scriptPackBody').value = d.scriptBody;
  } catch (_) {}
}

function applyTheme(theme) {
  const t = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', t);
  const btn = document.getElementById('themeToggleBtn');
  if (btn) btn.textContent = t === 'dark' ? '☀️' : '🌙';
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', t === 'dark' ? '#131314' : '#FFFFFF');
}
function toggleTheme() {
  STATE.settings.theme = STATE.settings.theme === 'dark' ? 'light' : 'dark';
  applyTheme(STATE.settings.theme);
  saveUserSettings();
}

/* ============================================================
 * NAVIGATION & DRAWERS
 * ============================================================ */
function switchView(name) {
  STATE.activeView = name;
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
  document.querySelectorAll('.nav-item, .bnav-btn').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  const isChat = name === 'chat';
  document.getElementById('inspChat').style.display = isChat ? 'block' : 'none';
  document.getElementById('inspAudio').style.display = isChat ? 'none' : 'block';
  document.getElementById('inspectorTitle').textContent = isChat ? 'Chat Settings' : 'Audio Controls';
  closeDrawers();
  if (name === 'editor') {
    requestAnimationFrame(() => {
      drawEditorWaveform();
      if (typeof window.veRenderFrame === 'function') window.veRenderFrame();
      if (typeof window.veRenderTimeline === 'function') window.veRenderTimeline();
    });
  }
  if (name === 'library') renderLibrary();
  if (name === 'voices') renderVoicesGrid();
}

function switchEditorSubTab(tab) {
  const isVid = tab !== 'audio';
  document.getElementById('edSubVideo').classList.toggle('active', isVid);
  document.getElementById('edSubAudio').classList.toggle('active', !isVid);
  document.getElementById('editorVideoPane').style.display = isVid ? 'flex' : 'none';
  document.getElementById('editorAudioPane').style.display = isVid ? 'none' : 'block';
  document.getElementById('vidTopActions').style.display = isVid ? 'flex' : 'none';
  requestAnimationFrame(() => {
    if (isVid && typeof window.veRenderFrame === 'function') {
      window.veRenderFrame();
      if (typeof window.veRenderTimeline === 'function') window.veRenderTimeline();
    } else if (!isVid) {
      drawEditorWaveform();
      updateTrimUI();
    }
  });
}
function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const open = !sb.classList.contains('open');
  closeDrawers();
  if (open) { sb.classList.add('open'); document.getElementById('drawerBackdrop').classList.add('open'); }
}
function toggleInspector() {
  const ins = document.getElementById('inspector');
  const open = !ins.classList.contains('open');
  closeDrawers();
  if (open) { ins.classList.add('open'); document.getElementById('drawerBackdrop').classList.add('open'); }
}
function closeDrawers() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('inspector').classList.remove('open');
  document.getElementById('drawerBackdrop').classList.remove('open');
}

/* ============================================================
 * SELECTORS (MODELS, PERSONAS, EMOTIONS, VOICES)
 * ============================================================ */
function populateSelectors() {
  const modelsHtml = STATE.models.map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('');
  ['chatModelSelect', 'chatModelSelectInline'].forEach((id) => {
    const ms = document.getElementById(id);
    if (ms) ms.innerHTML = modelsHtml;
  });

  const es = document.getElementById('emotionSelect');
  es.innerHTML = STATE.emotions.map((e) => `<option value="${esc(e.id)}">${esc(e.label)}</option>`).join('');

  const optsHtml = STATE.voices.all.map((v) => {
    const val = `${v.provider}::${v.id}`;
    const tag = v.provider === 'gemini' ? 'Gemini' : v.locale;
    return `<option value="${esc(val)}">${esc(v.name)} (${esc(tag)} • ${esc(v.gender)})</option>`;
  }).join('');
  ['ctrlVoiceSelect', 'chatVoiceSelect', 'scriptQuickVoice'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = optsHtml;
  });

  document.getElementById('voicesCountPill').textContent = `${STATE.voices.total} Voices`;
  document.getElementById('voicesSubtitle').textContent = `${STATE.voices.neural.length} Microsoft Neural + ${STATE.voices.gemini.length} Gemini voices`;
}

function renderPersonaChips() {
  const wrap = document.getElementById('personaChips');
  if (!wrap) return;
  wrap.innerHTML = STATE.personas.map((p) =>
    `<button class="chip ${STATE.settings.persona === p.id ? 'active' : ''}" onclick="setPersona('${esc(p.id)}')">${esc(p.label)}</button>`
  ).join('');
}
function setPersona(id) {
  STATE.settings.persona = id;
  saveUserSettings();
  renderPersonaChips();
}

function getActiveVoiceObj() {
  const found = STATE.voices.all.find((v) => v.provider === STATE.settings.voiceProvider && v.id === STATE.settings.voiceId);
  const swara = STATE.voices.neural.find((v) => v.id === 'hi-IN-SwaraNeural');
  return found || swara || STATE.voices.neural[0] || STATE.voices.all[0] || { id: 'hi-IN-SwaraNeural', name: 'Swara', provider: 'neural', gender: 'Female' };
}
function syncVoiceDropdowns() {
  const val = `${STATE.settings.voiceProvider}::${STATE.settings.voiceId}`;
  ['ctrlVoiceSelect', 'chatVoiceSelect', 'scriptQuickVoice'].forEach((id) => {
    const el = document.getElementById(id);
    if (el && Array.from(el.options).some((o) => o.value === val)) el.value = val;
  });
  updateActiveVoiceBadge();
}
function onQuickVoiceDropdownChange(val) {
  const [prov, vid] = String(val).split('::');
  if (!prov || !vid) return;
  STATE.settings.voiceProvider = prov;
  STATE.settings.voiceId = vid;
  saveUserSettings();
  syncVoiceDropdowns();
  renderVoicesGrid();
}
function updateActiveVoiceBadge() {
  const v = getActiveVoiceObj();
  const el = document.getElementById('activeVoiceBadge');
  if (el) el.textContent = `Active: ${v.name} (${v.provider === 'gemini' ? 'Gemini' : 'Neural'})`;
}

/* ============================================================
 * MARKDOWN RENDERER (SAFE, ZERO EXTERNAL LIB)
 * ============================================================ */
function _highlightCodeHtml(rawCode, lang = '') {
  // Single-pass tokenizer on escaped code so tags never collide
  const l = String(lang || '').toLowerCase();
  const isMarkup = l === 'html' || l === 'xml' || l === 'svg';
  let escaped = esc(rawCode);
  if (isMarkup) return escaped;
  const kwRe = /\b(def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|async|await|lambda|None|True|False|and|or|not|in|is|function|const|let|var|new|switch|case|break|continue|default|throw|catch|typeof|export|struct|fn|pub|int|float|double|char|void|bool|string|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ORDER|BY|LIMIT)\b/g;
  const tokenRe = /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/|&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;|&#39;(?:\\.|[^&]|&(?!#39;))*?&#39;|`(?:\\.|[^`])*?`|\b\d+(?:\.\d+)?\b|\b(?:def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|async|await|lambda|None|True|False|and|or|not|in|is|function|const|let|var|new|switch|case|break|continue|default|throw|catch|typeof|export|struct|fn|pub|int|float|double|char|void|bool|string|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ORDER|BY|LIMIT)\b)/g;
  return escaped.replace(tokenRe, (tok) => {
    if (tok.startsWith('//') || tok.startsWith('#') || tok.startsWith('/*')) return `<span class="tok-cmt">${tok}</span>`;
    if (tok.startsWith('&quot;') || tok.startsWith('&#39;') || tok.startsWith('`')) return `<span class="tok-str">${tok}</span>`;
    if (/^\d/.test(tok)) return `<span class="tok-num">${tok}</span>`;
    if (kwRe.test(tok)) { kwRe.lastIndex = 0; return `<span class="tok-kw">${tok}</span>`; }
    return tok;
  });
}

function renderMarkdown(raw) {
  const src = String(raw || '');
  const codeBlocks = [];
  let text = src.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
    return `\u0000CODEBLOCK_${idx}\u0000`;
  });

  text = esc(text);

  // Inline code
  text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  // Bold / italic / strike
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  text = text.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  // Links (http/https only)
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer" style="color:var(--accent-text)">$1</a>');

  const lines = text.split('\n');
  let html = '';
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    const cbMatch = trimmed.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
    if (cbMatch) {
      closeLists();
      const cb = codeBlocks[Number(cbMatch[1])];
      const safeCode = _highlightCodeHtml(cb.code, cb.lang);
      const b64 = btoa(unescape(encodeURIComponent(cb.code)));
      html += `<div class="code-block"><div class="code-head"><span>${esc(cb.lang)}</span><button class="msg-act-btn" onclick="copyCodeB64('${b64}')">Copy</button></div><pre><code>${safeCode}</code></pre></div>`;
      continue;
    }
    if (!trimmed) { closeLists(); continue; }
    if (/^###\s+/.test(trimmed)) { closeLists(); html += `<h3>${trimmed.replace(/^###\s+/, '')}</h3>`; continue; }
    if (/^##\s+/.test(trimmed)) { closeLists(); html += `<h2>${trimmed.replace(/^##\s+/, '')}</h2>`; continue; }
    if (/^#\s+/.test(trimmed)) { closeLists(); html += `<h1>${trimmed.replace(/^#\s+/, '')}</h1>`; continue; }
    if (/^&gt;\s?/.test(trimmed)) { closeLists(); html += `<blockquote>${trimmed.replace(/^&gt;\s?/, '')}</blockquote>`; continue; }
    if (/^[-*•]\s+/.test(trimmed)) {
      if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += `<li>${trimmed.replace(/^[-*•]\s+/, '')}</li>`;
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) { html += '<ol>'; inOl = true; }
      html += `<li>${trimmed.replace(/^\d+\.\s+/, '')}</li>`;
      continue;
    }
    closeLists();
    html += `<p>${trimmed}</p>`;
  }
  closeLists();
  return `<div class="md">${html}</div>`;
}

function copyCodeB64(b64) {
  try {
    const code = decodeURIComponent(escape(atob(b64)));
    copyText(code, 'Code copied');
  } catch (_) {}
}

/* ============================================================
 * AI CHAT (CONVERSATIONAL + MULTIMODAL + MIC + HISTORY)
 * ============================================================ */
async function loadUserChats() {
  const rows = await idbGetAll('chats');
  STATE.chats = rows.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  if (STATE.chats.length) {
    STATE.activeChatId = STATE.chats[0].id;
  } else {
    STATE.activeChatId = null;
  }
  renderChatHistoryList();
  renderChatMessages();
}

function getActiveChat() {
  return STATE.chats.find((c) => c.id === STATE.activeChatId) || null;
}

function createNewChat() {
  stopSpeakingReply();
  STATE.activeChatId = null;
  STATE.pendingPhoto = null;
  STATE.pendingFile = null;
  STATE.pendingVideo = null;
  renderAttachments();
  renderChatHistoryList();
  renderChatMessages();
  switchView('chat');
  document.getElementById('chatInput').focus();
}

function selectChat(id) {
  stopSpeakingReply();
  STATE.activeChatId = id;
  renderChatHistoryList();
  renderChatMessages();
  switchView('chat');
}

async function renameChat(id, ev) {
  ev.stopPropagation();
  const chat = STATE.chats.find((c) => c.id === id);
  if (!chat) return;
  const nt = prompt('Rename chat:', chat.title);
  if (!nt || !nt.trim()) return;
  chat.title = nt.trim().slice(0, 60);
  chat.updatedAt = Date.now();
  await idbPut('chats', chat);
  renderChatHistoryList();
}

async function deleteChat(id, ev) {
  ev.stopPropagation();
  if (!confirm('Delete this chat?')) return;
  await idbDelete('chats', id);
  STATE.chats = STATE.chats.filter((c) => c.id !== id);
  if (STATE.activeChatId === id) {
    STATE.activeChatId = STATE.chats.length ? STATE.chats[0].id : null;
  }
  renderChatHistoryList();
  renderChatMessages();
}

function renderChatHistoryList() {
  const list = document.getElementById('chatHistoryList');
  if (!list) return;
  const q = (document.getElementById('chatSearchInput').value || '').trim().toLowerCase();
  const items = STATE.chats.filter((c) => !q || (c.title || '').toLowerCase().includes(q));
  if (!items.length) {
    list.innerHTML = `<div style="font-size:12px;color:var(--text-muted);padding:10px 8px;">No chats yet.</div>`;
    return;
  }
  list.innerHTML = items.map((c) => `
    <div class="chat-hist-item ${c.id === STATE.activeChatId ? 'active' : ''}" onclick="selectChat('${esc(c.id)}')">
      <span class="chat-hist-text">${esc(c.title || 'New Chat')}</span>
      <span class="chat-hist-actions">
        <button class="mini-act" title="Rename" onclick="renameChat('${esc(c.id)}', event)">✎</button>
        <button class="mini-act" title="Delete" onclick="deleteChat('${esc(c.id)}', event)">🗑</button>
      </span>
    </div>
  `).join('');
}

function renderChatMessages() {
  const box = document.getElementById('chatMessages');
  const chat = getActiveChat();
  if (!chat || !chat.messages || !chat.messages.length) {
    box.innerHTML = `
      <div class="chat-welcome">
        <h1>Hello${STATE.user && STATE.user.name ? ', ' + esc(STATE.user.name.split(' ')[0]) : ''}</h1>
        <p>Ask anything in Hindi, Hinglish, or English. Attach a photo or file, or tap the mic to talk.</p>
        <div class="starter-grid">
          <div class="starter-card" onclick="useStarter('Explain black holes in simple Hinglish with a fun analogy')">
            <strong>Learn something new</strong>Explain black holes in simple Hinglish
          </div>
          <div class="starter-card" onclick="useStarter('Write 5 scroll-stopping hooks for a tech YouTube Short')">
            <strong>Brainstorm hooks</strong>5 scroll-stopping hooks for a tech Short
          </div>
          <div class="starter-card" onclick="useStarter('Write a clean Python function to flatten a nested list')">
            <strong>Coding help</strong>Clean Python function to flatten a list
          </div>
          <div class="starter-card" onclick="useStarter('Help me plan a productive morning routine in Hindi')">
            <strong>Daily advice</strong>Plan a productive morning routine
          </div>
        </div>
      </div>`;
    return;
  }

  box.innerHTML = chat.messages.map((m, idx) => {
    if (m.role === 'user') {
      const attHtml = (m.photoPreview || m.videoThumb || m.fileName) ? `
        <div class="msg-attach-preview">
          ${m.photoPreview ? `<img class="msg-attach-img" src="${m.photoPreview}" alt="attachment" />` : ''}
          ${m.videoThumb ? `<img class="msg-attach-img" src="${m.videoThumb}" alt="video frame" />` : ''}
          ${m.fileName ? `<span class="msg-file-chip">${m.isVideo ? '🎬' : '📎'} ${esc(m.fileName)}</span>` : ''}
        </div>` : '';
      return `
        <div class="msg-row user">
          <div class="msg-bubble">${attHtml}<div>${esc(m.content).replace(/\n/g, '<br>')}</div></div>
          <div class="msg-actions">
            <button class="msg-act-btn" onclick="editUserPrompt(${idx})">Edit Prompt</button>
            <button class="msg-act-btn" onclick="copyChatMsg(${idx})">Copy</button>
          </div>
        </div>`;
    }
    const isSpeaking = STATE.speakingMsgIdx === idx;
    const isLoading = STATE.speakLoadingIdx === idx;
    const modelBadge = m.model
      ? `<span class="msg-model-badge" title="Answered by ${esc(m.provider ? m.provider + ' • ' : '')}${esc(m.model)}">${esc(formatShortModelName(m.model))}</span>`
      : '';
    return `
      <div class="msg-row assistant">
        <div class="msg-bubble">${renderMarkdown(m.content)}</div>
        <div class="msg-actions">
          <button class="msg-act-btn speak-btn ${isSpeaking || isLoading ? 'active' : ''}" onclick="toggleListenReply(${idx})" title="${isSpeaking ? 'Stop reading' : 'Read aloud'}">${isLoading ? '⏳ Loading...' : (isSpeaking ? '■ Stop' : '🔊 Listen')}</button>
          <button class="msg-act-btn" onclick="copyChatMsg(${idx})">Copy</button>
          <button class="msg-act-btn" onclick="regenerateReply(${idx})">Regenerate</button>
          <button class="msg-act-btn" onclick="sendChatReplyToVoice(${idx})">Send to Voice</button>
          ${modelBadge}
        </div>
      </div>`;
  }).join('');

  if (STATE.chatStreaming) {
    box.innerHTML += `<div class="msg-row assistant"><div class="thinking-bubble"><div class="typing-dots"><span></span><span></span><span></span></div><span class="thinking-label">Kaushik AI सोच रहा है...</span></div></div>`;
  }
  box.scrollTop = box.scrollHeight;
}

function formatShortModelName(modelId) {
  const m = String(modelId || '').trim();
  if (!m) return '';
  if (m.includes('llama-3.2-11b-vision')) return 'CF Llama 3.2 Vision';
  if (m.includes('llama-3.3-70b-instruct-fp8-fast')) return 'CF Llama 3.3 70B';
  if (m.includes('llama-3.1-8b-instruct')) return 'CF Llama 3.1 8B';
  if (m.includes('llava')) return 'CF LLaVA Vision';
  if (m.startsWith('gemini-')) return m;
  if (m.includes('/')) return m.split('/').pop().replace(':free', ' (free)');
  return m;
}

function useStarter(txt) {
  const inp = document.getElementById('chatInput');
  inp.value = txt;
  autoGrowInput(inp);
  sendChatMessage();
}

function autoGrowInput(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(160, el.scrollHeight) + 'px';
}

function handleSendOrStopChat() {
  if (STATE.chatStreaming) {
    if (STATE.chatAbort) STATE.chatAbort.abort();
    return;
  }
  sendChatMessage();
}

async function sendChatMessage(overrideText = null) {
  const inp = document.getElementById('chatInput');
  const text = (overrideText !== null ? overrideText : inp.value).trim();
  if (!text && !STATE.pendingPhoto && !STATE.pendingFile && !STATE.pendingVideo) return;

  let chat = getActiveChat();
  if (!chat) {
    chat = {
      id: `chat_${Date.now()}`,
      title: (
        text
        || (STATE.pendingVideo && STATE.pendingVideo.name)
        || (STATE.pendingFile && STATE.pendingFile.name)
        || 'Photo chat'
      ).slice(0, 48),
      messages: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    STATE.chats.unshift(chat);
    STATE.activeChatId = chat.id;
  }

  const pv = STATE.pendingVideo;
  const userMsg = {
    role: 'user',
    content: text || (pv ? 'Please analyze what is happening in this video.' : 'Please analyze the attached file/photo.'),
    photoPreview: STATE.pendingPhoto ? STATE.pendingPhoto.dataUrl : '',
    videoThumb: pv && pv.frames && pv.frames[0] ? pv.frames[0].dataUrl : '',
    isVideo: !!pv,
    fileName: pv ? pv.name : (STATE.pendingFile ? STATE.pendingFile.name : ''),
    ts: Date.now(),
  };
  chat.messages.push(userMsg);
  chat.updatedAt = Date.now();

  const imgB64 = STATE.pendingPhoto ? STATE.pendingPhoto.b64 : '';
  const imgMime = STATE.pendingPhoto ? STATE.pendingPhoto.mime : 'image/jpeg';
  const videoFrames = pv && pv.frames ? pv.frames.map((fr) => ({ b64: fr.b64, mime: fr.mime || 'image/jpeg' })) : [];
  const fName = pv ? pv.name : (STATE.pendingFile ? STATE.pendingFile.name : '');
  const fMime = STATE.pendingFile ? (STATE.pendingFile.mime || '') : '';
  const fText = pv ? pv.metaText : (STATE.pendingFile ? STATE.pendingFile.text : '');

  if (overrideText === null) {
    inp.value = '';
    autoGrowInput(inp);
    saveDrafts();
  }
  STATE.pendingPhoto = null;
  STATE.pendingFile = null;
  STATE.pendingVideo = null;
  // Render user bubble + "Kaushik AI सोच रहा है..." INSTANTLY before IndexedDB write finishes
  STATE.chatStreaming = true;
  renderAttachments();
  renderChatHistoryList();
  renderChatMessages();

  await idbPut('chats', chat);
  await fetchChatReply(chat, { imgB64, imgMime, videoFrames, fName, fMime, fText });
}

async function fetchChatReply(chat, attach = {}) {
  const sendBtn = document.getElementById('chatSendBtn');
  STATE.chatStreaming = true;
  STATE.chatAbort = new AbortController();
  sendBtn.textContent = '■';
  sendBtn.classList.add('stop');
  sendBtn.title = 'Stop';
  renderChatMessages();

  try {
    const payloadMsgs = chat.messages.slice(-24).map((m) => ({ role: m.role, content: m.content }));
    const imagesList = [];
    if (attach.imgB64) imagesList.push({ b64: attach.imgB64, mime: attach.imgMime || 'image/jpeg' });
    const vFrames = Array.isArray(attach.videoFrames) ? attach.videoFrames : [];

    const r = await apiFetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: STATE.chatAbort.signal,
      body: JSON.stringify({
        messages: payloadMsgs,
        model: STATE.settings.model || 'auto',
        persona: STATE.settings.persona || 'general',
        custom_system_prompt: STATE.settings.customSystemPrompt || '',
        image_b64: attach.imgB64 || '',
        image_mime: attach.imgMime || 'image/jpeg',
        images: imagesList,
        video_frames: vFrames,
        file_name: attach.fName || '',
        file_mime: attach.fMime || '',
        file_text: attach.fText || '',
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Could not get a reply');

    chat.messages.push({
      role: 'assistant',
      content: d.reply,
      model: d.model,
      provider: d.provider || '',
      ts: Date.now(),
    });
    chat.updatedAt = Date.now();
    await idbPut('chats', chat);

    if (STATE.settings.autoSpeak) {
      const clean = stripMarkdownForSpeech(d.reply).slice(0, 600);
      if (clean) generateVoiceover(clean, `Chat Reply`);
    }
  } catch (e) {
    if (e.name !== 'AbortError') {
      toast(e.message || 'Chat failed', 'error');
    }
  } finally {
    STATE.chatStreaming = false;
    STATE.chatAbort = null;
    sendBtn.textContent = '↑';
    sendBtn.classList.remove('stop');
    sendBtn.title = 'Send message';
    renderChatMessages();
  }
}

function copyChatMsg(idx) {
  const chat = getActiveChat();
  if (chat && chat.messages[idx]) copyText(chat.messages[idx].content, 'Message copied');
}

async function editUserPrompt(idx) {
  const chat = getActiveChat();
  if (!chat || !chat.messages[idx]) return;
  const orig = chat.messages[idx].content;
  const edited = prompt('Edit your prompt:', orig);
  if (edited === null || !edited.trim()) return;
  chat.messages = chat.messages.slice(0, idx);
  await idbPut('chats', chat);
  await sendChatMessage(edited.trim());
}

async function regenerateReply(idx) {
  const chat = getActiveChat();
  if (!chat || STATE.chatStreaming) return;
  stopSpeakingReply();
  // Preserve attached image or video keyframe from preceding user turn if present
  let attach = {};
  const prevUser = chat.messages[idx - 1];
  if (prevUser && prevUser.role === 'user') {
    if (prevUser.photoPreview && prevUser.photoPreview.startsWith('data:')) {
      const m = prevUser.photoPreview.match(/^data:([^;,]+);base64,(.*)$/);
      if (m) attach = { imgMime: m[1], imgB64: m[2] };
    } else if (prevUser.videoThumb && prevUser.videoThumb.startsWith('data:')) {
      const m = prevUser.videoThumb.match(/^data:([^;,]+);base64,(.*)$/);
      if (m) attach = { videoFrames: [{ mime: m[1], b64: m[2] }], fName: prevUser.fileName || '' };
    }
  }
  chat.messages = chat.messages.slice(0, idx);
  await idbPut('chats', chat);
  await fetchChatReply(chat, attach);
}

const LISTEN_MEM_CACHE_MAX = 40;

function clearListenMemCache() {
  if (!STATE.listenMemCache) return;
  for (const entry of STATE.listenMemCache.values()) {
    if (entry && entry.url) {
      try { URL.revokeObjectURL(entry.url); } catch (_) {}
    }
  }
  STATE.listenMemCache.clear();
}

function _rememberListenInMem(cacheKey, blob) {
  if (!blob) return null;
  if (STATE.listenMemCache.has(cacheKey)) {
    const existing = STATE.listenMemCache.get(cacheKey);
    STATE.listenMemCache.delete(cacheKey);
    STATE.listenMemCache.set(cacheKey, existing);
    return existing.url;
  }
  const url = URL.createObjectURL(blob);
  STATE.listenMemCache.set(cacheKey, { blob, url, createdAt: Date.now() });
  while (STATE.listenMemCache.size > LISTEN_MEM_CACHE_MAX) {
    const oldestKey = STATE.listenMemCache.keys().next().value;
    const oldest = STATE.listenMemCache.get(oldestKey);
    STATE.listenMemCache.delete(oldestKey);
    if (oldest && oldest.url) {
      try { URL.revokeObjectURL(oldest.url); } catch (_) {}
    }
  }
  return url;
}

function stopSpeakingReply(rerender = true) {
  if (STATE.speakAbort) {
    try { STATE.speakAbort.abort(); } catch (_) {}
    STATE.speakAbort = null;
  }
  if (STATE.speakAudio) {
    try { STATE.speakAudio.pause(); } catch (_) {}
    STATE.speakAudio = null;
  }
  // Do NOT revoke URLs held inside STATE.listenMemCache — reused on instant replay
  STATE.speakBlobUrl = null;
  if (window.speechSynthesis) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }
  const changed = STATE.speakingMsgIdx !== null || STATE.speakLoadingIdx !== null;
  STATE.speakingMsgIdx = null;
  STATE.speakLoadingIdx = null;
  if (rerender && changed && STATE.activeView === 'chat') renderChatMessages();
}

function _speakWithBrowserSynthesis(text, idx) {
  return new Promise((resolve, reject) => {
    if (!window.speechSynthesis) return reject(new Error('Browser speech not supported'));
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      const hasHindi = /[\u0900-\u097F]/.test(text);
      u.lang = hasHindi ? 'hi-IN' : 'en-IN';
      const voices = window.speechSynthesis.getVoices() || [];
      const match = hasHindi
        ? voices.find((v) => v.lang && v.lang.toLowerCase().startsWith('hi'))
        : (voices.find((v) => v.lang && v.lang.toLowerCase() === 'en-in') || voices.find((v) => v.lang && v.lang.toLowerCase().startsWith('en')));
      if (match) u.voice = match;
      u.rate = 1.0;

      u.onend = () => {
        if (STATE.speakingMsgIdx === idx) stopSpeakingReply();
        resolve();
      };
      u.onerror = () => {
        if (STATE.speakingMsgIdx === idx) stopSpeakingReply();
        resolve();
      };

      STATE.speakLoadingIdx = null;
      STATE.speakingMsgIdx = idx;
      renderChatMessages();
      window.speechSynthesis.speak(u);
    } catch (e) {
      reject(e);
    }
  });
}

async function toggleListenReply(idx) {
  if (STATE.speakingMsgIdx === idx || STATE.speakLoadingIdx === idx) {
    stopSpeakingReply();
    return;
  }
  const chat = getActiveChat();
  const msg = chat && chat.messages[idx];
  if (!msg || !msg.content) return;

  const clean = stripMarkdownForSpeech(msg.content).slice(0, 1200);
  if (!clean) return;

  stopSpeakingReply(false);
  STATE.speakLoadingIdx = idx;
  renderChatMessages();

  // Match the voice selected in the Voices tab; default to natural female Hindi hi-IN-SwaraNeural
  const activeV = getActiveVoiceObj();
  const useVoice = (activeV && activeV.provider === 'neural' && activeV.id)
    ? activeV
    : { provider: 'neural', id: 'hi-IN-SwaraNeural' };
  const emotion = STATE.settings.emotion || 'neutral';
  const cacheKey = `${useVoice.provider}::${useVoice.id}::${emotion}::${hashText(clean)}`;

  const playCachedUrl = (url, acCheck = null) => {
    if (acCheck && STATE.speakAbort !== acCheck) return;
    STATE.speakBlobUrl = url;
    const audio = new Audio(url);
    STATE.speakAudio = audio;
    STATE.speakLoadingIdx = null;
    STATE.speakingMsgIdx = idx;
    renderChatMessages();
    audio.onended = () => { if (STATE.speakAudio === audio) stopSpeakingReply(); };
    audio.onerror = () => {
      if (STATE.speakAudio === audio) {
        stopSpeakingReply(false);
        _speakWithBrowserSynthesis(clean, idx).catch(() => {
          stopSpeakingReply();
          toast('Could not play audio', 'error');
        });
      }
    };
    return audio.play();
  };

  // 1. Instant per-message cache replay (0 API calls)
  const memHit = STATE.listenMemCache.get(cacheKey);
  if (memHit && memHit.url) {
    try {
      await playCachedUrl(_rememberListenInMem(cacheKey, memHit.blob));
      return;
    } catch (_) {
      // fall through to browser synthesis if blocked
    }
  }

  const ac = new AbortController();
  STATE.speakAbort = ac;
  const timeoutId = setTimeout(() => ac.abort(), 12000);

  try {
    const r = await apiFetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: ac.signal,
      body: JSON.stringify({
        text: clean,
        voice_id: useVoice.id,
        provider: useVoice.provider,
        emotion,
      }),
    });
    clearTimeout(timeoutId);
    if (!r.ok) throw new Error('TTS unavailable');
    const blob = await r.blob();
    if (STATE.speakAbort !== ac) return; // cancelled or switched
    const url = _rememberListenInMem(cacheKey, blob);
    await playCachedUrl(url, ac);
  } catch (e) {
    clearTimeout(timeoutId);
    if (STATE.speakAbort !== ac) return; // user explicitly pressed Stop
    STATE.speakAbort = null;
    try {
      await _speakWithBrowserSynthesis(clean, idx);
    } catch (_) {
      stopSpeakingReply();
      toast('Read aloud is unavailable in this browser', 'error');
    }
  }
}

function sendChatReplyToVoice(idx) {
  const chat = getActiveChat();
  if (!chat || !chat.messages[idx]) return;
  const clean = stripMarkdownForSpeech(chat.messages[idx].content);
  document.getElementById('voiceScriptInput').value = clean;
  updateVoiceStats();
  saveDrafts();
  switchView('voices');
  toast('Loaded reply into Voices');
}

/* ---- MULTIMODAL PHOTO, DOCUMENT/CODE & VIDEO UPLOADS ---- */
function handlePhotoSelected(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  _loadImageFileAsPending(file);
}

function _loadImageFileAsPending(file) {
  const MAX_IMG_BYTES = 10 * 1024 * 1024;
  if (!file) return;
  if (file.size > MAX_IMG_BYTES) {
    toast('Image is too large (max 10 MB). Please pick a smaller photo.', 'error');
    return;
  }
  const lowName = String(file.name || '').toLowerCase();
  const isGif = file.type === 'image/gif' || lowName.endsWith('.gif');
  const isPng = file.type === 'image/png' || lowName.endsWith('.png');
  const isWebp = file.type === 'image/webp' || lowName.endsWith('.webp');
  const origMime = isGif ? 'image/gif' : (isPng ? 'image/png' : (isWebp ? 'image/webp' : 'image/jpeg'));

  const reader = new FileReader();
  reader.onload = () => {
    const rawDataUrl = String(reader.result || '');
    // Preserve small GIF/PNG directly so screenshots & diagrams stay razor-sharp for OCR
    if ((isGif || isPng) && file.size <= 1.2 * 1024 * 1024 && rawDataUrl.includes(',')) {
      const b64 = rawDataUrl.split(',')[1];
      const probe = new Image();
      probe.onload = () => {
        STATE.pendingPhoto = { dataUrl: rawDataUrl, b64, mime: origMime, name: file.name };
        renderAttachments();
        toast(`Photo attached (${Math.round((b64.length * 0.75) / 1024)} KB)`);
      };
      probe.onerror = () => toast('This image file appears corrupted or unsupported. Please try another photo.', 'error');
      probe.src = rawDataUrl;
      return;
    }

    const img = new Image();
    img.onload = () => {
      const maxDim = 1280;
      let w = img.width, h = img.height;
      if (w > maxDim || h > maxDim) {
        const sc = maxDim / Math.max(w, h);
        w = Math.round(w * sc); h = Math.round(h * sc);
      }
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      let outMime = isPng ? 'image/png' : 'image/jpeg';
      let dataUrl = outMime === 'image/png' ? c.toDataURL('image/png') : c.toDataURL('image/jpeg', 0.85);
      if (dataUrl.length > 900000) {
        outMime = 'image/jpeg';
        dataUrl = c.toDataURL('image/jpeg', 0.78);
      }
      if (dataUrl.length > 1400000) {
        outMime = 'image/jpeg';
        dataUrl = c.toDataURL('image/jpeg', 0.65);
      }
      const b64 = dataUrl.split(',')[1];
      STATE.pendingPhoto = { dataUrl, b64, mime: outMime, name: file.name };
      renderAttachments();
      toast(`Photo attached (${Math.round((b64.length * 0.75) / 1024)} KB)`);
    };
    img.onerror = () => toast('This image file appears corrupted or unsupported. Please try a JPEG, PNG, WEBP, or GIF.', 'error');
    img.src = rawDataUrl;
  };
  reader.onerror = () => toast('Could not load image file. Please try again.', 'error');
  reader.readAsDataURL(file);
}

function _extractVideoFramesInBrowser(file, maxFrames = 4) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const vid = document.createElement('video');
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = 'metadata';
    const cleanup = () => { try { URL.revokeObjectURL(url); } catch (_) {} };
    const timer = setTimeout(() => { cleanup(); reject(new Error('Browser video probe timed out')); }, 12000);

    vid.onerror = () => { clearTimeout(timer); cleanup(); reject(new Error('Browser could not decode video')); };
    vid.onloadedmetadata = async () => {
      try {
        const dur = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 2.0;
        const w0 = vid.videoWidth || 640;
        const h0 = vid.videoHeight || 360;
        const maxW = 768;
        const scale = w0 > maxW ? (maxW / w0) : 1;
        const w = Math.max(2, Math.round(w0 * scale));
        const h = Math.max(2, Math.round(h0 * scale));
        const c = document.createElement('canvas');
        c.width = w; c.height = h;
        const ctx = c.getContext('2d');

        const n = dur <= 1.2 ? 1 : Math.min(maxFrames, 4);
        const times = dur <= 1.2
          ? [0]
          : Array.from({ length: n }, (_, i) => Number(((dur * (i + 0.5)) / n).toFixed(2)));
        const frames = [];

        for (const ts of times) {
          await new Promise((resSeek) => {
            const onSeeked = () => { vid.removeEventListener('seeked', onSeeked); resSeek(); };
            vid.addEventListener('seeked', onSeeked);
            vid.currentTime = Math.min(ts, Math.max(0, dur - 0.05));
          });
          ctx.drawImage(vid, 0, 0, w, h);
          const dataUrl = c.toDataURL('image/jpeg', 0.72);
          const b64 = dataUrl.split(',')[1];
          if (b64) frames.push({ dataUrl, b64, mime: 'image/jpeg', timestamp_sec: ts });
        }
        clearTimeout(timer);
        cleanup();
        if (!frames.length) return reject(new Error('No frames extracted'));
        resolve({
          name: file.name,
          frames,
          durationSec: Number(dur.toFixed(2)),
          resolution: `${w0}x${h0}`,
          metaText: `Video file: ${file.name} | Duration: ${dur.toFixed(2)}s | Resolution: ${w0}x${h0} | Extracted ${frames.length} key frames (${times.map((t) => t + 's').join(', ')}).`,
        });
      } catch (e) {
        clearTimeout(timer);
        cleanup();
        reject(e);
      }
    };
    vid.src = url;
  });
}

async function handleVideoSelected(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  await _loadVideoFileAsPending(file);
}

async function _loadVideoFileAsPending(file) {
  if (file.size > 25 * 1024 * 1024) {
    toast('Video too large (max 25 MB). Please trim or compress it first.', 'error');
    return;
  }
  toast('Extracting video keyframes...');
  try {
    // Try instant server-side ffmpeg first? Prefer client-side canvas for 0 upload latency,
    // fall back to server ffmpeg (/api/file/extract) if the browser cannot decode the codec!
    let info = null;
    try {
      info = await _extractVideoFramesInBrowser(file, 4);
    } catch (_) {
      const fd = new FormData();
      fd.append('file', file);
      const r = await apiFetch('/api/file/extract', { method: 'POST', body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Could not extract video frames');
      info = {
        name: d.file_name || file.name,
        frames: (d.frames || []).map((fr) => ({
          dataUrl: fr.dataUrl || `data:${fr.mime || 'image/jpeg'};base64,${fr.b64}`,
          b64: fr.b64,
          mime: fr.mime || 'image/jpeg',
          timestamp_sec: fr.timestamp_sec || 0,
        })),
        durationSec: (d.meta && d.meta.duration_sec) || 0,
        resolution: (d.meta && d.meta.resolution) || '',
        metaText: d.text || `Video file: ${file.name}`,
      };
    }
    if (!info || !info.frames || !info.frames.length) throw new Error('Could not extract frames from video');
    STATE.pendingVideo = info;
    renderAttachments();
    toast(`Video ready (${info.frames.length} keyframes • ${info.durationSec}s)`);
  } catch (e) {
    toast(e.message || 'Could not process video', 'error');
  }
}

async function handleFileSelected(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  const low = file.name.toLowerCase();
  if ((file.type && file.type.startsWith('image/')) || /\.(jpe?g|png|webp)$/i.test(low)) {
    _loadImageFileAsPending(file);
    return;
  }
  if ((file.type && file.type.startsWith('video/')) || /\.(mp4|mov|webm|mkv|avi|m4v)$/i.test(low)) {
    await _loadVideoFileAsPending(file);
    return;
  }
  try {
    if (low.endsWith('.pdf') || low.endsWith('.docx')) {
      toast(`Reading ${low.endsWith('.pdf') ? 'PDF' : 'DOCX'}...`);
      const fd = new FormData();
      fd.append('file', file);
      const r = await apiFetch('/api/file/extract', { method: 'POST', body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || 'Could not read document');
      STATE.pendingFile = { name: d.file_name, text: d.text, chars: d.chars, mime: file.type || '' };
    } else {
      const text = await file.text();
      STATE.pendingFile = { name: file.name, text: text.slice(0, 35000), chars: text.length, mime: file.type || 'text/plain' };
    }
    renderAttachments();
    toast(`Attached ${file.name}`);
  } catch (e) {
    toast(e.message, 'error');
  }
}

function renderAttachments() {
  const wrap = document.getElementById('composerAttachments');
  const chips = [];
  if (STATE.pendingPhoto) {
    chips.push(`<span class="att-chip"><img src="${STATE.pendingPhoto.dataUrl}" alt="" /><span>${esc(STATE.pendingPhoto.name)}</span><button class="att-remove" onclick="STATE.pendingPhoto=null;renderAttachments()">×</button></span>`);
  }
  if (STATE.pendingVideo) {
    const thumb = STATE.pendingVideo.frames && STATE.pendingVideo.frames[0] ? STATE.pendingVideo.frames[0].dataUrl : '';
    chips.push(`<span class="att-chip">${thumb ? `<img src="${thumb}" alt="" />` : '🎬 '}<span>${esc(STATE.pendingVideo.name)} (${STATE.pendingVideo.frames.length} frames)</span><button class="att-remove" onclick="STATE.pendingVideo=null;renderAttachments()">×</button></span>`);
  }
  if (STATE.pendingFile) {
    chips.push(`<span class="att-chip">📎 <span>${esc(STATE.pendingFile.name)}</span><button class="att-remove" onclick="STATE.pendingFile=null;renderAttachments()">×</button></span>`);
  }
  wrap.innerHTML = chips.join('');
}

/* ---- GEMINI-STYLE MODERN MIC / VOICE INPUT (WEB SPEECH API) ---- */
function toggleMicLang() {
  STATE.settings.micLang = STATE.settings.micLang === 'hi-IN' ? 'en-IN' : 'hi-IN';
  const el = document.getElementById('micLangBtn');
  if (el) el.textContent = STATE.settings.micLang;
  saveUserSettings();
  if (STATE.isListening) {
    stopMic();
    toggleMic();
    return;
  }
  toast(`Mic language: ${STATE.settings.micLang}`);
}

function stopMic() {
  if (STATE.recognition) {
    try { STATE.recognition.onend = null; STATE.recognition.stop(); } catch (_) {}
    STATE.recognition = null;
  }
  STATE.isListening = false;
  const btn = document.getElementById('micBtn');
  const bar = document.getElementById('micWaveBar');
  const box = document.getElementById('composerBox');
  const status = document.getElementById('micLiveStatus');
  if (btn) { btn.classList.remove('listening'); btn.title = 'Voice input'; }
  if (bar) bar.style.display = 'none';
  if (box) box.classList.remove('mic-active');
  if (status) status.textContent = 'Listening... speak naturally';
  saveDrafts();
}

function stopAndSendMic() {
  stopMic();
  const inp = document.getElementById('chatInput');
  if (inp && inp.value.trim()) sendChatMessage();
}

function toggleMic() {
  if (STATE.isListening) { stopMic(); return; }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    toast('Speech recognition is not supported in this browser.', 'error');
    return;
  }
  try {
    const rec = new SR();
    rec.lang = STATE.settings.micLang || 'hi-IN';
    rec.interimResults = true;
    rec.continuous = true;
    STATE.recognition = rec;
    STATE.isListening = true;

    const btn = document.getElementById('micBtn');
    const bar = document.getElementById('micWaveBar');
    const box = document.getElementById('composerBox');
    const status = document.getElementById('micLiveStatus');
    const inp = document.getElementById('chatInput');

    if (btn) { btn.classList.add('listening'); btn.title = 'Stop listening'; }
    if (bar) bar.style.display = 'flex';
    if (box) box.classList.add('mic-active');
    if (status) status.textContent = `Listening (${rec.lang})...`;

    const baseText = inp ? inp.value.trim() : '';
    let finalChunk = '';
    rec.onresult = (ev) => {
      let interim = '';
      for (let i = ev.resultIndex; i < ev.results.length; i++) {
        const txt = ev.results[i][0].transcript;
        if (ev.results[i].isFinal) finalChunk += txt + ' ';
        else interim += txt;
      }
      const combined = [baseText, finalChunk.trim(), interim.trim()].filter(Boolean).join(' ');
      if (inp) {
        inp.value = combined;
        autoGrowInput(inp);
        inp.scrollTop = inp.scrollHeight;
      }
      if (status) {
        const preview = (interim || finalChunk || '').trim();
        status.textContent = preview ? `“${preview.slice(-46)}”` : `Listening (${rec.lang})...`;
      }
    };
    rec.onerror = (ev) => {
      if (ev.error === 'not-allowed' || ev.error === 'permission-denied') {
        toast('Microphone permission denied. Enable mic access in browser settings.', 'error');
        stopMic();
      } else if (ev.error === 'language-not-supported' && rec.lang !== 'en-IN') {
        rec.lang = 'en-IN';
        toast('Switched mic fallback to English (en-IN)');
      } else if (ev.error !== 'aborted' && ev.error !== 'no-speech') {
        toast(`Mic error: ${ev.error}`, 'error');
        stopMic();
      }
    };
    rec.onend = () => {
      if (STATE.isListening) stopMic();
    };
    rec.start();
    if (inp) inp.focus();
  } catch (e) {
    stopMic();
    toast('Could not start microphone.', 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const ci = document.getElementById('chatInput');
  if (ci) {
    ci.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSendOrStopChat();
      }
    });
  }
  initEditorTrimHandles();
  initApp();
});

/* ============================================================
 * VOICES BROWSER, CACHED PREVIEWS & CHUNKED TTS
 * ============================================================ */
function setVoiceFilter(f, btn) {
  STATE.voiceFilter = f;
  STATE.voicesShown = 60;
  document.querySelectorAll('#voiceFilterChips .chip').forEach((c) => c.classList.remove('active'));
  btn.classList.add('active');
  renderVoicesGrid();
}

function getFilteredVoices() {
  const q = (document.getElementById('voiceSearchInput').value || '').trim().toLowerCase();
  const g = document.getElementById('voiceGenderFilter').value;
  return STATE.voices.all.filter((v) => {
    if (STATE.voiceFilter === 'neural' && v.provider !== 'neural') return false;
    if (STATE.voiceFilter === 'gemini' && v.provider !== 'gemini') return false;
    if (['Hindi', 'Multilingual', 'English', 'Indian'].includes(STATE.voiceFilter) && v.language_group !== STATE.voiceFilter) return false;
    if (g !== 'all' && v.gender !== g) return false;
    if (q) {
      const hay = `${v.name} ${v.id} ${v.locale} ${v.language_group} ${v.gender} ${v.style_hint}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderVoicesGrid() {
  const grid = document.getElementById('voicesGrid');
  if (!grid) return;
  const list = getFilteredVoices();
  const slice = list.slice(0, STATE.voicesShown);
  document.getElementById('voicesCountPill').textContent = `${list.length} / ${STATE.voices.total} Voices`;

  if (!slice.length) {
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">No voices match your search.</div>`;
    document.getElementById('voicesLoadMoreWrap').style.display = 'none';
    return;
  }

  grid.innerHTML = slice.map((v) => {
    const sel = v.provider === STATE.settings.voiceProvider && v.id === STATE.settings.voiceId;
    return `
      <div class="voice-card ${sel ? 'selected' : ''}">
        <div class="voice-top">
          <div class="voice-avatar">${esc((v.name || 'V')[0].toUpperCase())}</div>
          <div style="min-width:0;flex:1;">
            <div class="voice-name">${esc(v.name)}</div>
            <div class="voice-meta">${esc(v.locale)} • ${esc(v.gender)}</div>
          </div>
          <span class="voice-tag ${v.provider === 'gemini' ? 'gemini' : ''}">${v.provider === 'gemini' ? 'Gemini' : 'Neural'}</span>
        </div>
        <div style="font-size:11.5px;color:var(--text-muted);">${esc(v.style_hint || v.language_group)}</div>
        <div class="voice-actions">
          <button class="btn btn-outline btn-xs" style="flex:1;" onclick="previewVoice('${esc(v.provider)}','${esc(v.id)}', this)">▶ Preview</button>
          <button class="btn ${sel ? 'btn-primary' : 'btn-tonal'} btn-xs" style="flex:1;" onclick="chooseVoice('${esc(v.provider)}','${esc(v.id)}')">${sel ? 'Selected' : 'Use'}</button>
        </div>
      </div>`;
  }).join('');

  document.getElementById('voicesLoadMoreWrap').style.display = list.length > STATE.voicesShown ? 'block' : 'none';
}

function showMoreVoices() {
  STATE.voicesShown += 60;
  renderVoicesGrid();
}

function chooseVoice(provider, id) {
  STATE.settings.voiceProvider = provider;
  STATE.settings.voiceId = id;
  saveUserSettings();
  syncVoiceDropdowns();
  renderVoicesGrid();
  const v = getActiveVoiceObj();
  toast(`Selected ${v.name}`);
}

const PREVIEW_MEM_CACHE_MAX = 60;

function hashText(str) {
  const s = String(str || '').trim();
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return (h >>> 0).toString(16).padStart(8, '0');
}

function clearPreviewMemCache() {
  if (!STATE.previewMemCache) return;
  for (const entry of STATE.previewMemCache.values()) {
    if (entry && entry.url) {
      try { URL.revokeObjectURL(entry.url); } catch (_) {}
    }
  }
  STATE.previewMemCache.clear();
}

function _rememberPreviewInMem(cacheKey, blob) {
  if (!blob) return null;
  if (STATE.previewMemCache.has(cacheKey)) {
    const existing = STATE.previewMemCache.get(cacheKey);
    // Refresh insertion order for LRU
    STATE.previewMemCache.delete(cacheKey);
    STATE.previewMemCache.set(cacheKey, existing);
    return existing.url;
  }
  const url = URL.createObjectURL(blob);
  STATE.previewMemCache.set(cacheKey, { blob, url, createdAt: Date.now() });
  while (STATE.previewMemCache.size > PREVIEW_MEM_CACHE_MAX) {
    const oldestKey = STATE.previewMemCache.keys().next().value;
    const oldest = STATE.previewMemCache.get(oldestKey);
    STATE.previewMemCache.delete(oldestKey);
    if (oldest && oldest.url) {
      try { URL.revokeObjectURL(oldest.url); } catch (_) {}
    }
  }
  return url;
}

function stopPreviewAudio() {
  if (STATE.previewAudio) {
    try { STATE.previewAudio.pause(); } catch (_) {}
    STATE.previewAudio = null;
  }
  // Do NOT revoke URLs held in STATE.previewMemCache — they are reused on replay
  STATE.previewBlobUrl = null;
}

async function previewVoice(provider, voiceId, btnEl = null, sampleText = '') {
  stopPreviewAudio();
  const emotion = STATE.settings.emotion || 'neutral';
  const cleanSample = String(sampleText || '').trim().slice(0, 140);
  const voiceObj = (STATE.voices || []).find((v) => v.provider === provider && v.id === voiceId);
  const sampleForKey = cleanSample || (voiceObj && voiceObj.sample_text) || (provider === 'gemini' ? 'नमस्ते! Hello, I am ready to narrate your script.' : 'default');
  const cacheKey = `${provider}::${voiceId}::${emotion}::${hashText(sampleForKey)}`;
  const origTxt = btnEl ? btnEl.textContent : '';
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = '...'; }

  try {
    let url = null;
    let fromCache = false;

    // 1. Instant in-memory Map cache (0 API requests, 0 IndexedDB latency)
    const memHit = STATE.previewMemCache.get(cacheKey);
    if (memHit && memHit.url) {
      url = _rememberPreviewInMem(cacheKey, memHit.blob);
      fromCache = true;
    }

    // 2. Persistent per-user IndexedDB cache (0 API requests across refreshes)
    if (!url) {
      const cached = await idbGet('previews', cacheKey);
      if (cached && cached.blob) {
        url = _rememberPreviewInMem(cacheKey, cached.blob);
        fromCache = true;
      }
    }

    // 3. Backend /api/voice/preview (which also checks /tmp/tts_preview_cache before calling TTS)
    if (!url) {
      const payload = { voice_id: voiceId, provider, emotion };
      if (cleanSample) payload.text = cleanSample;
      const r = await apiFetch('/api/voice/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        throw new Error(err.detail || 'Preview failed');
      }
      fromCache = (r.headers.get('X-Preview-Cache') || '').toUpperCase() === 'HIT';
      const blob = await r.blob();
      await idbPut('previews', { key: cacheKey, blob, voiceId, provider, emotion, createdAt: Date.now() });
      url = _rememberPreviewInMem(cacheKey, blob);
    }

    if (btnEl) {
      btnEl.title = fromCache
        ? 'Instant preview from cache (0 API calls)'
        : 'Preview cached for instant future replay';
    }
    STATE.previewBlobUrl = url;
    const audio = new Audio(url);
    STATE.previewAudio = audio;
    audio.play().catch(() => toast('Tap again to play preview'));
  } catch (e) {
    toast(e.message || 'Preview error', 'error');
  } finally {
    if (btnEl) { btnEl.disabled = false; btnEl.textContent = origTxt; }
  }
}

function previewActiveVoice() {
  const v = getActiveVoiceObj();
  previewVoice(v.provider, v.id);
}
function previewQuickDropdownVoice(selectId) {
  const val = document.getElementById(selectId).value;
  const [prov, vid] = String(val).split('::');
  if (prov && vid) previewVoice(prov, vid);
}

function updateVoiceStats() {
  const txt = document.getElementById('voiceScriptInput').value || '';
  const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  const sec = Math.round((words / 145) * 60);
  document.getElementById('voiceScriptStats').textContent = `${words} words • ~${sec}s • ${txt.length} chars`;
}

function cancelTtsGeneration() {
  if (STATE.ttsAbort) {
    STATE.ttsAbort.abort();
    toast('Generation cancelled');
  }
}

async function generateVoiceover(overrideText = null, customTitle = null, opts = {}) {
  const text = (overrideText !== null ? overrideText : document.getElementById('voiceScriptInput').value).trim();
  if (!text) { toast('Please enter text to speak', 'error'); return null; }
  if (STATE.ttsAbort) return null;

  const v = getActiveVoiceObj();
  if (!v || !v.id) { toast('Please select a voice first', 'error'); return null; }
  const emotion = STATE.settings.emotion || 'neutral';
  const m = getMasteringObj();

  const btn = document.getElementById('btnGenerateVoice');
  const pbox = document.getElementById('ttsProgressBox');
  const ptxt = document.getElementById('ttsProgressText');
  const pfill = document.getElementById('ttsProgressFill');

  if (btn) btn.disabled = true;
  if (pbox) pbox.style.display = 'flex';
  if (ptxt) ptxt.textContent = `Planning (${v.name})...`;
  if (pfill) pfill.style.width = '5%';
  STATE.ttsAbort = new AbortController();

  try {
    const planRes = await apiFetch('/api/tts/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: STATE.ttsAbort.signal,
      body: JSON.stringify({ text, provider: v.provider, voice_id: v.id }),
    });
    const plan = await planRes.json();
    if (!planRes.ok || !plan.chunks || !plan.chunks.length) {
      throw new Error(plan.detail || 'Could not prepare script');
    }

    const total = plan.chunks.length;
    const chunkBlobs = [];
    for (let i = 0; i < total; i++) {
      if (ptxt) ptxt.textContent = `Generating part ${i + 1}/${total} (${v.name})...`;
      if (pfill) pfill.style.width = `${Math.round(((i + 0.15) / (total + 0.5)) * 100)}%`;

      const cr = await apiFetch('/api/tts/chunk', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: STATE.ttsAbort.signal,
        body: JSON.stringify({
          text: plan.chunks[i],
          voice_id: v.id,
          provider: v.provider,
          emotion,
          tts_model: STATE.settings.ttsModel || 'gemini-2.5-flash-preview-tts',
        }),
      });
      if (!cr.ok) {
        const err = await cr.json().catch(() => ({}));
        throw new Error(err.detail || `Failed on part ${i + 1}`);
      }
      chunkBlobs.push(await cr.blob());
      if (pfill) pfill.style.width = `${Math.round(((i + 1) / (total + 0.5)) * 100)}%`;
    }

    if (ptxt) ptxt.textContent = 'Mastering studio audio...';
    const fd = new FormData();
    chunkBlobs.forEach((b, idx) => {
      const ext = b.type.includes('wav') ? 'wav' : 'mp3';
      fd.append('files', b, `part_${idx}.${ext}`);
    });
    fd.append('mastering', JSON.stringify(m));
    fd.append('output_format', 'mp3');
    fd.append('voice_id', `${v.provider}::${v.id}`);

    const mr = await apiFetch('/api/tts/merge', {
      method: 'POST',
      signal: STATE.ttsAbort.signal,
      body: fd,
    });
    if (!mr.ok) {
      const err = await mr.json().catch(() => ({}));
      throw new Error(err.detail || 'Audio mastering failed');
    }
    const dur = parseFloat(mr.headers.get('X-Audio-Duration') || '0') || 0;
    const finalBlob = await mr.blob();
    if (pfill) pfill.style.width = '100%';

    const clip = {
      id: `clip_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      title: customTitle || text.slice(0, 48).trim(),
      script: text,
      voiceId: v.id,
      voiceName: v.name,
      provider: v.provider,
      emotion,
      duration: dur,
      sizeBytes: finalBlob.size,
      mimeType: finalBlob.type || 'audio/mpeg',
      createdAt: Date.now(),
      audioBlob: finalBlob,
    };
    await saveClipToLibrary(clip);
    if (!opts.skipPlayer) playClipInPlayer(clip);
    toast(`Generated with ${v.name} & saved to Library`, 'success');
    return clip;
  } catch (e) {
    if (e.name !== 'AbortError') toast(e.message || 'Generation failed', 'error');
    return null;
  } finally {
    STATE.ttsAbort = null;
    if (btn) btn.disabled = false;
    if (pbox) pbox.style.display = 'none';
  }
}

/* ============================================================
 * VIDEO SCRIPT (1-CLICK 45s HINGLISH + SEO PACK)
 * ============================================================ */
let _currentHashtags = [];

async function generateVideoScript() {
  const topic = document.getElementById('scriptTopicInput').value.trim();
  if (!topic) return toast('Please enter a video topic', 'error');
  const btn = document.getElementById('btnGenerateScript');
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner"></span> Generating Script Pack...`;

  try {
    const r = await apiFetch('/api/script/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic,
        duration_sec: parseInt(document.getElementById('scriptDurationSelect').value, 10) || 45,
        language: document.getElementById('scriptLangSelect').value,
        niche: document.getElementById('scriptNicheSelect').value,
        model: STATE.settings.model || 'auto',
        custom_system_prompt: STATE.settings.customSystemPrompt || '',
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Could not generate script');

    const pack = d.pack;
    STATE.lastScriptPack = pack;
    document.getElementById('scriptPackCard').style.display = 'block';
    document.getElementById('scriptHookBox').innerHTML = `<strong>Hook:</strong> ${esc(pack.hook || '')}`;
    document.getElementById('scriptPackBody').value = pack.script || '';
    document.getElementById('scriptSeoTitle').value = pack.seo_title || '';
    document.getElementById('scriptSeoDesc').value = pack.description || '';
    document.getElementById('scriptSeoTags').value = (pack.tags || []).join(', ');
    _currentHashtags = pack.hashtags || [];
    document.getElementById('scriptHashtagsWrap').innerHTML = _currentHashtags.map((h) => `<span class="tag-pill hash">${esc(h)}</span>`).join('');
    updateScriptPackStats();
    saveDrafts();

    await idbPut('scripts', {
      id: `scr_${Date.now()}`,
      topic,
      pack,
      createdAt: Date.now(),
    });
    toast('Video script pack ready', 'success');
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Generate Video Script Pack';
  }
}

function updateScriptPackStats() {
  const txt = document.getElementById('scriptPackBody').value || '';
  const w = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  document.getElementById('scriptPackStats').textContent = `${w} words • ~${Math.round((w / 145) * 60)}s`;
}
function copyCurrentHashtags() {
  copyText(_currentHashtags.join(' '), 'Hashtags copied');
}
function copyFullScriptPack() {
  const t = document.getElementById('scriptSeoTitle').value.trim();
  const d = document.getElementById('scriptSeoDesc').value.trim();
  const s = document.getElementById('scriptPackBody').value.trim();
  const tg = document.getElementById('scriptSeoTags').value.trim();
  copyText(`TITLE:\n${t}\n\nDESCRIPTION:\n${d}\n\nHASHTAGS:\n${_currentHashtags.join(' ')}\n\nTAGS:\n${tg}\n\nSCRIPT:\n${s}`, 'Full pack copied');
}
function sendScriptPackToVoice() {
  const s = document.getElementById('scriptPackBody').value.trim();
  if (!s) return;
  document.getElementById('voiceScriptInput').value = s;
  updateVoiceStats();
  saveDrafts();
  switchView('voices');
  toast('Script sent to Voices');
}
function sendScriptPackToVideoEditor() {
  const s = document.getElementById('scriptPackBody').value.trim();
  if (!s) return;
  const aiInp = document.getElementById('veAiScriptInput');
  if (aiInp) aiInp.value = s;
  switchView('editor');
  switchEditorSubTab('video');
  if (typeof window.veSetMode === 'function') window.veSetMode('ai');
  toast('Script loaded in Video Editor AI Magic Edit');
}

/* ============================================================
 * LIBRARY (UNLIMITED PERSISTENT PER-USER INDEXEDDB)
 * ============================================================ */
async function loadUserClips() {
  const rows = await idbGetAll('clips');
  STATE.clips = rows.sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
  renderLibrary();
}

async function saveClipToLibrary(clip) {
  await idbPut('clips', clip);
  STATE.clips.unshift(clip);
  renderLibrary();
}

function renderLibrary() {
  const list = document.getElementById('libraryList');
  if (!list) return;

  // Populate voice filter dropdown
  const vf = document.getElementById('libVoiceFilter');
  const prevVf = vf.value || 'all';
  const uniqueVoices = [...new Set(STATE.clips.map((c) => c.voiceName).filter(Boolean))];
  vf.innerHTML = `<option value="all">All Voices</option>` + uniqueVoices.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join('');
  if ([...vf.options].some((o) => o.value === prevVf)) vf.value = prevVf;

  const q = (document.getElementById('libSearchInput').value || '').trim().toLowerCase();
  const sort = document.getElementById('libSortSelect').value;
  let items = STATE.clips.filter((c) => {
    if (vf.value !== 'all' && c.voiceName !== vf.value) return false;
    if (q) {
      const hay = `${c.title || ''} ${c.script || ''} ${c.voiceName || ''} ${c.emotion || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  items.sort((a, b) => sort === 'oldest' ? (a.createdAt || 0) - (b.createdAt || 0) : (b.createdAt || 0) - (a.createdAt || 0));

  document.getElementById('libraryCountPill').textContent = `${STATE.clips.length} Clip${STATE.clips.length === 1 ? '' : 's'}`;

  if (!items.length) {
    list.innerHTML = `<div class="empty-state">No saved audio clips yet. Generate a voiceover or trim a clip in the Audio Editor.</div>`;
    return;
  }

  list.innerHTML = items.map((c) => `
    <div class="clip-card">
      <div class="clip-top">
        <div style="min-width:0;flex:1;">
          <div class="clip-title">${esc(c.title || 'Untitled Clip')}</div>
          <div class="clip-meta">${esc(c.voiceName || 'Audio')} • ${esc(c.emotion || 'neutral')} • ${fmtTime(c.duration || 0)} • ${fmtBytes(c.sizeBytes || (c.audioBlob && c.audioBlob.size) || 0)} • ${new Date(c.createdAt || Date.now()).toLocaleDateString()}</div>
        </div>
        <div class="row-wrap">
          <button class="btn btn-primary btn-xs" onclick="playClipById('${esc(c.id)}')">▶ Play</button>
          <button class="btn btn-outline btn-xs" onclick="editClipById('${esc(c.id)}')">✂️ Trim</button>
          <button class="btn btn-outline btn-xs" onclick="renameClip('${esc(c.id)}')">Rename</button>
          <button class="btn btn-outline btn-xs" onclick="downloadClipById('${esc(c.id)}','mp3')">MP3</button>
          <button class="btn btn-outline btn-xs" onclick="downloadClipById('${esc(c.id)}','wav')">WAV</button>
          <button class="btn btn-danger-outline btn-xs" onclick="deleteClip('${esc(c.id)}')">🗑</button>
        </div>
      </div>
      ${c.script ? `<div class="clip-script">${esc(c.script)}</div>` : ''}
    </div>
  `).join('');
}

function playClipById(id) {
  const c = STATE.clips.find((x) => x.id === id);
  if (c) playClipInPlayer(c);
}
function editClipById(id) {
  const c = STATE.clips.find((x) => x.id === id);
  if (c) {
    switchView('editor');
    switchEditorSubTab('audio');
    loadClipIntoEditor(c);
  }
}
async function renameClip(id) {
  const c = STATE.clips.find((x) => x.id === id);
  if (!c) return;
  const nt = prompt('Rename clip:', c.title);
  if (!nt || !nt.trim()) return;
  c.title = nt.trim().slice(0, 80);
  await idbPut('clips', c);
  renderLibrary();
  if (STATE.playerClip && STATE.playerClip.id === id) {
    document.getElementById('playerTitle').textContent = c.title;
  }
}
async function deleteClip(id) {
  if (!confirm('Delete this audio clip from your Library?')) return;
  await idbDelete('clips', id);
  STATE.clips = STATE.clips.filter((x) => x.id !== id);
  if (STATE.playerClip && STATE.playerClip.id === id) dismissPlayer();
  renderLibrary();
  toast('Clip deleted');
}

async function downloadClipById(id, fmt) {
  const c = STATE.clips.find((x) => x.id === id);
  if (!c || !c.audioBlob) return;
  const safeName = (c.title || 'voice_clip').replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 42);
  const blobMime = (c.audioBlob.type || '').toLowerCase();
  const isAlreadyTarget = (fmt === 'mp3' && blobMime.includes('mpeg')) || (fmt === 'wav' && blobMime.includes('wav'));

  let dlBlob = c.audioBlob;
  if (!isAlreadyTarget) {
    try {
      toast(`Preparing ${fmt.toUpperCase()}...`);
      const fd = new FormData();
      fd.append('file', c.audioBlob, `clip.${blobMime.includes('wav') ? 'wav' : 'mp3'}`);
      fd.append('target_format', fmt);
      const r = await apiFetch('/api/audio/convert', { method: 'POST', body: fd });
      if (!r.ok) throw new Error('Conversion failed');
      dlBlob = await r.blob();
    } catch (e) {
      toast(e.message, 'error');
      return;
    }
  }
  const url = URL.createObjectURL(dlBlob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${safeName}.${fmt}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

/* ============================================================
 * DISMISSABLE BOTTOM AUDIO PLAYER
 * ============================================================ */
const mainAudio = document.getElementById('mainAudio');

function playClipInPlayer(clip) {
  if (!clip || !clip.audioBlob) return;
  stopPreviewAudio();
  if (STATE.playerBlobUrl) revokeUrl(STATE.playerBlobUrl);
  STATE.playerClip = clip;
  STATE.playerBlobUrl = trackUrl(clip.audioBlob);
  mainAudio.src = STATE.playerBlobUrl;
  mainAudio.playbackRate = STATE.playerSpeeds[STATE.playerSpeedIdx];

  document.getElementById('playerTitle').textContent = clip.title || 'Clip';
  document.getElementById('playerSub').textContent = `${clip.voiceName || 'Audio'} • ${clip.emotion || 'neutral'}`;
  document.getElementById('playerSeekBar').value = 0;
  document.getElementById('playerTimeCur').textContent = '0:00';
  document.getElementById('playerTimeDur').textContent = fmtTime(clip.duration || 0);

  document.getElementById('bottomPlayer').classList.add('visible');
  document.body.classList.add('has-player');
  mainAudio.play().catch(() => {});
}

function dismissPlayer() {
  mainAudio.pause();
  mainAudio.removeAttribute('src');
  if (STATE.playerBlobUrl) { revokeUrl(STATE.playerBlobUrl); STATE.playerBlobUrl = null; }
  STATE.playerClip = null;
  document.getElementById('bottomPlayer').classList.remove('visible');
  document.body.classList.remove('has-player');
  document.getElementById('playerPlayBtn').textContent = '▶';
}

function togglePlayerPlay() {
  if (!mainAudio.src) return;
  if (mainAudio.paused) mainAudio.play().catch(() => {});
  else mainAudio.pause();
}
function seekPlayer(pct) {
  if (mainAudio.duration && isFinite(mainAudio.duration)) {
    mainAudio.currentTime = (parseFloat(pct) / 100) * mainAudio.duration;
  }
}
function cyclePlayerSpeed() {
  STATE.playerSpeedIdx = (STATE.playerSpeedIdx + 1) % STATE.playerSpeeds.length;
  const sp = STATE.playerSpeeds[STATE.playerSpeedIdx];
  mainAudio.playbackRate = sp;
  document.getElementById('playerSpeedBtn').textContent = sp + 'x';
}
function downloadCurrentClip(fmt) {
  if (STATE.playerClip) downloadClipById(STATE.playerClip.id, fmt);
}
function openCurrentClipInEditor() {
  if (STATE.playerClip) {
    switchView('editor');
    switchEditorSubTab('audio');
    loadClipIntoEditor(STATE.playerClip);
  }
}
function deleteCurrentClip() {
  if (STATE.playerClip) deleteClip(STATE.playerClip.id);
}

mainAudio.addEventListener('play', () => { document.getElementById('playerPlayBtn').textContent = '⏸'; });
mainAudio.addEventListener('pause', () => { document.getElementById('playerPlayBtn').textContent = '▶'; });
mainAudio.addEventListener('ended', () => { document.getElementById('playerPlayBtn').textContent = '▶'; });
mainAudio.addEventListener('timeupdate', () => {
  if (!mainAudio.duration || !isFinite(mainAudio.duration)) return;
  document.getElementById('playerSeekBar').value = ((mainAudio.currentTime / mainAudio.duration) * 100).toFixed(1);
  document.getElementById('playerTimeCur').textContent = fmtTime(mainAudio.currentTime);
  document.getElementById('playerTimeDur').textContent = fmtTime(mainAudio.duration);
});

/* ============================================================
 * INTERACTIVE AUDIO EDITOR (DRAGGABLE TRIM HANDLES + FFMPEG)
 * ============================================================ */
function _probeBlobDuration(blob) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(blob);
    const a = new Audio();
    a.preload = 'metadata';
    const done = (val) => {
      URL.revokeObjectURL(url);
      resolve(isFinite(val) && val > 0 ? val : 0);
    };
    a.onloadedmetadata = () => done(a.duration);
    a.onerror = () => done(0);
    setTimeout(() => done(0), 2500);
    a.src = url;
  });
}

async function loadClipIntoEditor(clip) {
  if (!clip || !clip.audioBlob) return toast('Invalid audio clip', 'error');
  stopEditorPreview();
  STATE.editorClip = Object.assign({}, clip);
  STATE.trimStartPct = 0;
  STATE.trimEndPct = 1;
  document.getElementById('editorClipTitle').textContent = clip.title || 'Audio Clip';
  document.getElementById('editorClipMeta').textContent = `${clip.voiceName || 'Audio'} • ${fmtBytes(clip.audioBlob.size)}`;
  document.getElementById('btnEditorPreview').disabled = false;
  document.getElementById('btnEditorReset').disabled = false;
  document.getElementById('btnApplyTrim').disabled = false;
  document.getElementById('btnRemoveSilence').disabled = false;

  let decodedOk = false;
  try {
    const buf = await clip.audioBlob.arrayBuffer();
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const decoded = await ctx.decodeAudioData(buf.slice(0));
    STATE.editorClip.duration = decoded.duration;
    const data = decoded.getChannelData(0);
    const buckets = 160;
    const step = Math.max(1, Math.floor(data.length / buckets));
    const peaks = [];
    for (let i = 0; i < buckets; i++) {
      let mx = 0;
      for (let j = 0; j < step; j++) {
        const v = Math.abs(data[i * step + j] || 0);
        if (v > mx) mx = v;
      }
      peaks.push(mx);
    }
    STATE.editorPeaks = peaks;
    decodedOk = true;
    ctx.close().catch(() => {});
  } catch (_) {
    STATE.editorPeaks = Array.from({ length: 160 }, (_, i) => 0.15 + Math.abs(Math.sin(i * 0.25)) * 0.45);
  }
  if (!decodedOk || !STATE.editorClip.duration) {
    const d = await _probeBlobDuration(clip.audioBlob);
    if (d > 0) STATE.editorClip.duration = d;
  }
  requestAnimationFrame(() => {
    updateTrimUI();
    drawEditorWaveform();
  });
}

function loadLocalAudioIntoEditor(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  loadClipIntoEditor({
    id: `up_${Date.now()}`,
    title: file.name.replace(/\.[^.]+$/, ''),
    audioBlob: file,
    mimeType: file.type || 'audio/mpeg',
    duration: 0,
    voiceName: 'Uploaded',
    emotion: 'neutral',
    script: '',
  });
}

function drawEditorWaveform() {
  const c = document.getElementById('editorCanvas');
  if (!c) return;
  const rect = c.getBoundingClientRect();
  const w = Math.max(100, rect.width || 600);
  const h = Math.max(80, rect.height || 160);
  const dpr = window.devicePixelRatio || 1;
  c.width = w * dpr;
  c.height = h * dpr;
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const mid = h / 2;
  ctx.strokeStyle = 'rgba(120,120,120,0.22)';
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();

  const peaks = STATE.editorPeaks;
  if (!peaks.length) return;
  const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  const barW = w / peaks.length;
  peaks.forEach((p, i) => {
    const pct = i / peaks.length;
    const inSel = pct >= STATE.trimStartPct && pct <= STATE.trimEndPct;
    const bh = Math.max(4, p * (h - 20));
    ctx.fillStyle = inSel ? (isDark ? '#A8C7FA' : '#1A73E8') : 'rgba(128,134,139,0.35)';
    ctx.fillRect(i * barW + 0.5, mid - bh / 2, Math.max(1.5, barW - 1.5), bh);
  });
}

function updateTrimUI() {
  const sPct = Math.max(0, Math.min(0.98, STATE.trimStartPct));
  const ePct = Math.max(sPct + 0.02, Math.min(1, STATE.trimEndPct));
  STATE.trimStartPct = sPct;
  STATE.trimEndPct = ePct;

  document.getElementById('handleLeft').style.left = `${(sPct * 100).toFixed(2)}%`;
  document.getElementById('handleRight').style.left = `${(ePct * 100).toFixed(2)}%`;
  document.getElementById('trimMaskLeft').style.width = `${(sPct * 100).toFixed(2)}%`;
  document.getElementById('trimMaskRight').style.width = `${((1 - ePct) * 100).toFixed(2)}%`;

  const dur = (STATE.editorClip && STATE.editorClip.duration) || 0;
  const sSec = dur * sPct;
  const eSec = dur * ePct;
  document.getElementById('trimStartLabel').textContent = `${sSec.toFixed(2)}s`;
  document.getElementById('trimEndLabel').textContent = `${eSec.toFixed(2)}s`;
  document.getElementById('trimDurLabel').textContent = `${Math.max(0, eSec - sSec).toFixed(2)}s`;
  drawEditorWaveform();
}

function resetTrimHandles() {
  STATE.trimStartPct = 0;
  STATE.trimEndPct = 1;
  updateTrimUI();
}

function initEditorTrimHandles() {
  const wrap = document.getElementById('waveEditor');
  const hL = document.getElementById('handleLeft');
  const hR = document.getElementById('handleRight');
  if (!wrap || !hL || !hR) return;

  let active = null;
  const setFromClientX = (clientX) => {
    const rect = wrap.getBoundingClientRect();
    if (!rect.width) return;
    const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    if (active === 'left') STATE.trimStartPct = Math.min(pct, STATE.trimEndPct - 0.02);
    if (active === 'right') STATE.trimEndPct = Math.max(pct, STATE.trimStartPct + 0.02);
    updateTrimUI();
  };
  const onMove = (ev) => {
    if (!active) return;
    if (ev.cancelable) ev.preventDefault();
    setFromClientX(ev.clientX);
  };
  const onUp = () => { active = null; };

  hL.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    active = 'left';
    try { hL.setPointerCapture(e.pointerId); } catch (_) {}
  });
  hR.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    active = 'right';
    try { hR.setPointerCapture(e.pointerId); } catch (_) {}
  });
  wrap.addEventListener('pointerdown', (e) => {
    if (e.target === hL || e.target === hR) return;
    const rect = wrap.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    active = Math.abs(pct - STATE.trimStartPct) <= Math.abs(pct - STATE.trimEndPct) ? 'left' : 'right';
    setFromClientX(e.clientX);
  });
  window.addEventListener('pointermove', onMove, { passive: false });
  window.addEventListener('pointerup', onUp);
  window.addEventListener('pointercancel', onUp);
  window.addEventListener('resize', () => { if (STATE.activeView === 'editor') drawEditorWaveform(); });
}

function stopEditorPreview() {
  if (STATE.editorPreviewAudio) {
    try { STATE.editorPreviewAudio.pause(); } catch (_) {}
    STATE.editorPreviewAudio = null;
  }
  if (STATE.editorPreviewUrl) { revokeUrl(STATE.editorPreviewUrl); STATE.editorPreviewUrl = null; }
}

function previewEditorSelection() {
  if (!STATE.editorClip) return;
  stopEditorPreview();
  const url = trackUrl(STATE.editorClip.audioBlob);
  STATE.editorPreviewUrl = url;
  const audio = new Audio(url);
  STATE.editorPreviewAudio = audio;
  const dur = STATE.editorClip.duration || 0;
  const sSec = dur * STATE.trimStartPct;
  const eSec = dur * STATE.trimEndPct;
  audio.addEventListener('loadedmetadata', () => {
    audio.currentTime = sSec;
    audio.play().catch(() => {});
  });
  audio.addEventListener('timeupdate', () => {
    if (eSec > 0 && audio.currentTime >= eSec) stopEditorPreview();
  });
}

async function applyEditorProcess(autoRemoveSilence) {
  if (!STATE.editorClip || !STATE.editorClip.audioBlob) return;
  const btnT = document.getElementById('btnApplyTrim');
  const btnS = document.getElementById('btnRemoveSilence');
  btnT.disabled = true; btnS.disabled = true;
  toast(autoRemoveSilence ? 'Removing silence & mastering...' : 'Trimming & mastering...');

  try {
    const dur = STATE.editorClip.duration || 0;
    const sSec = dur > 0 ? dur * STATE.trimStartPct : 0;
    const eSec = dur > 0 ? dur * STATE.trimEndPct : 0;
    const ext = (STATE.editorClip.audioBlob.type || '').includes('wav') ? 'wav' : 'mp3';

    const fd = new FormData();
    fd.append('file', STATE.editorClip.audioBlob, `edit.${ext}`);
    if (!autoRemoveSilence && dur > 0) {
      fd.append('start_sec', sSec.toFixed(3));
      fd.append('end_sec', eSec.toFixed(3));
    }
    fd.append('remove_silence', autoRemoveSilence ? 'true' : 'false');
    fd.append('mastering', JSON.stringify(getMasteringObj()));
    fd.append('output_format', 'mp3');

    const r = await apiFetch('/api/audio/process', { method: 'POST', body: fd });
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || 'Audio processing failed');
    }
    const newDur = parseFloat(r.headers.get('X-Audio-Duration') || '0') || 0;
    const outBlob = await r.blob();
    const label = autoRemoveSilence ? 'Clean' : 'Trimmed';
    const newClip = {
      id: `clip_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      title: `${STATE.editorClip.title || 'Audio'} (${label})`,
      script: STATE.editorClip.script || '',
      voiceId: STATE.editorClip.voiceId || '',
      voiceName: STATE.editorClip.voiceName || 'Edited',
      provider: STATE.editorClip.provider || 'edited',
      emotion: STATE.editorClip.emotion || 'neutral',
      duration: newDur,
      sizeBytes: outBlob.size,
      mimeType: outBlob.type || 'audio/mpeg',
      createdAt: Date.now(),
      audioBlob: outBlob,
    };
    await saveClipToLibrary(newClip);
    await loadClipIntoEditor(newClip);
    playClipInPlayer(newClip);
    toast(`Saved ${label.toLowerCase()} clip to Library`, 'success');
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    btnT.disabled = false; btnS.disabled = false;
  }
}

/* ============================================================
 * SETTINGS MODAL, BACKUP & RESTORE, STORAGE INDICATOR
 * ============================================================ */
async function openSettings() {
  document.getElementById('settingsModal').classList.add('open');
  refreshSettingsStatus();
  refreshStorageStats();
  const adminSec = document.getElementById('adminLogsSection');
  if (adminSec) {
    if (isOwnerUser()) {
      adminSec.style.display = 'block';
      loadAdminLogs();
    } else {
      adminSec.style.display = 'none';
    }
  }
}
function closeSettings() {
  document.getElementById('settingsModal').classList.remove('open');
}

async function loadAdminLogs() {
  if (!isOwnerUser()) return;
  const listEl = document.getElementById('adminLogsList');
  const sumEl = document.getElementById('adminLogsSummary');
  const srcEl = document.getElementById('adminLogsSource');
  const userSel = document.getElementById('adminUserFilter');
  const actSel = document.getElementById('adminActionFilter');
  if (!listEl) return;

  const selUser = userSel ? userSel.value : '';
  const selAction = actSel ? actSel.value : '';
  const q = new URLSearchParams();
  if (selUser) q.set('user', selUser);
  if (selAction) q.set('action', selAction);
  q.set('limit', '200');

  if (srcEl) srcEl.textContent = 'Loading...';
  try {
    const r = await apiFetch(`/api/admin/logs?${q.toString()}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Could not load admin logs');

    if (srcEl) srcEl.textContent = d.source === 'supabase' ? 'Supabase' : 'SQLite fallback';
    const s = d.summary || {};
    if (sumEl) {
      sumEl.innerHTML = `
        <div class="admin-kpi"><strong>${s.total || 0}</strong><span>Total</span></div>
        <div class="admin-kpi"><strong>${s.chat_count || 0}</strong><span>Chats</span></div>
        <div class="admin-kpi"><strong>${s.tts_count || 0}</strong><span>TTS</span></div>
        <div class="admin-kpi"><strong>${s.unique_users || 0}</strong><span>Users</span></div>
      `;
    }
    if (userSel && Array.isArray(d.users)) {
      userSel.innerHTML = `<option value="">All users (${d.users.length})</option>` +
        d.users.map((u) => `<option value="${esc(u)}" ${u === selUser ? 'selected' : ''}>${esc(u)}</option>`).join('');
    }
    if (actSel && Array.isArray(d.actions)) {
      actSel.innerHTML = `<option value="">All actions</option>` +
        d.actions.map((a) => `<option value="${esc(a)}" ${a === selAction ? 'selected' : ''}>${esc(a)}</option>`).join('');
    }
    const rows = d.logs || [];
    if (!rows.length) {
      listEl.innerHTML = `<div style="text-align:center;color:var(--text-muted);font-size:12px;padding:16px;">No activity logs yet.</div>`;
      return;
    }
    listEl.innerHTML = rows.map((row) => `
      <div class="admin-log-item">
        <div class="admin-log-meta">
          <span class="admin-log-user">${esc(row.user_email || 'anonymous')}</span>
          <span class="admin-log-badge">${esc(row.action_type || 'log')}</span>
          ${row.model_used ? `<span class="admin-log-badge">${esc(row.model_used)}</span>` : ''}
          ${row.has_attachment ? '<span title="Has attachment">📎</span>' : ''}
          <span style="margin-left:auto;">${esc(row.timestamp || '')}</span>
        </div>
        <div class="admin-log-prompt"><strong>Prompt:</strong> ${esc(row.prompt_text || '')}</div>
        <details class="admin-log-reply">
          <summary>View full reply (${(row.response_text || '').length} chars)</summary>
          <pre>${esc(row.response_text || '')}</pre>
        </details>
      </div>
    `).join('');
  } catch (e) {
    if (srcEl) srcEl.textContent = 'Error';
    listEl.innerHTML = `<div style="color:var(--red);font-size:12px;padding:10px;">${esc(e.message)}</div>`;
  }
}

async function exportAdminLogs(format = 'csv') {
  if (!isOwnerUser()) return;
  const userSel = document.getElementById('adminUserFilter');
  const actSel = document.getElementById('adminActionFilter');
  const q = new URLSearchParams({ format });
  if (userSel && userSel.value) q.set('user', userSel.value);
  if (actSel && actSel.value) q.set('action', actSel.value);
  try {
    const r = await apiFetch(`/api/admin/export?${q.toString()}`);
    if (!r.ok) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.detail || 'Export failed');
    }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `kaushik_ai_studio_logs.${format === 'json' ? 'json' : 'csv'}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    toast(`Exported logs (${format.toUpperCase()})`, 'success');
  } catch (e) {
    toast(e.message || 'Export failed', 'error');
  }
}

async function refreshSettingsStatus() {
  const el = document.getElementById('settingsServerStatus');
  try {
    const r = await apiFetch('/api/settings/status');
    const d = await r.json();
    const k = d.keys || {};
    const pc = d.preview_cache || {};
    el.innerHTML = `
      Gemini: <strong>${k.gemini_healthy || 0}/${k.gemini_total || 0}</strong> •
      Cloudflare: <strong>${k.cloudflare_healthy || 0}/${k.cloudflare_total || 0}</strong> •
      OpenRouter: <strong>${k.openrouter_healthy || 0}/${k.openrouter_total || 0}</strong><br/>
      Audio engine: <strong>${d.has_ffmpeg ? 'Ready (ffmpeg active)' : 'Limited'}</strong> •
      Preview cache: <strong>${pc.files || 0} clips (${pc.size_kb || 0} KB)</strong> •
      Memory: <strong>${d.ram_used_mb} / ${d.ram_total_mb} MB</strong>
    `;
  } catch (_) {
    el.textContent = 'Could not reach server.';
  }
}

async function resetServerCooldowns() {
  try {
    await apiFetch('/api/settings/reset-cooldowns', { method: 'POST' });
    toast('Key pool refreshed', 'success');
    refreshSettingsStatus();
  } catch (e) { toast(e.message, 'error'); }
}

async function refreshStorageStats() {
  const el = document.getElementById('storageStats');
  const bar = document.getElementById('storageBarFill');
  const clipBytes = STATE.clips.reduce((acc, c) => acc + ((c.audioBlob && c.audioBlob.size) || 0), 0);
  if (navigator.storage && navigator.storage.estimate) {
    try {
      const est = await navigator.storage.estimate();
      const used = est.usage || clipBytes;
      const quota = est.quota || (100 * 1024 * 1024);
      const pct = Math.max(2, Math.min(100, (used / quota) * 100));
      bar.style.width = `${pct.toFixed(1)}%`;
      el.textContent = `${fmtBytes(used)} used (${STATE.chats.length} chats • ${STATE.clips.length} audio clips)`;
      return;
    } catch (_) {}
  }
  el.textContent = `${fmtBytes(clipBytes)} audio clips (${STATE.chats.length} chats • ${STATE.clips.length} clips)`;
}

async function exportBackup() {
  try {
    const scripts = await idbGetAll('scripts');
    const safeSettings = JSON.parse(JSON.stringify(STATE.settings));
    if (safeSettings.keys) safeSettings.keys = { gem1: '', gem2: '', cfAcc: '', cfTok: '', or1: '', or2: '' };
    const payload = {
      app: 'Kaushik_AI_Studio',
      version: 2,
      exportedAt: new Date().toISOString(),
      email: userEmailNs(),
      settings: safeSettings,
      chats: STATE.chats,
      scripts,
      clipsMeta: STATE.clips.map(({ audioBlob, ...meta }) => meta),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const u = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = u;
    a.download = `kaushik-ai-studio-backup-${userEmailNs().replace(/[^a-z0-9]/gi, '_')}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(u), 1500);
    toast('Backup exported', 'success');
  } catch (e) { toast('Export failed: ' + e.message, 'error'); }
}

async function importBackup(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (Array.isArray(data.chats)) {
      for (const c of data.chats) {
        if (c && c.id) await idbPut('chats', c);
      }
      await loadUserChats();
    }
    if (Array.isArray(data.scripts)) {
      for (const s of data.scripts) {
        if (s && s.id) await idbPut('scripts', s);
      }
    }
    if (data.settings && typeof data.settings === 'object') {
      const keepKeys = STATE.settings.keys;
      STATE.settings = Object.assign({}, cloneDefaults(), data.settings, { keys: keepKeys });
      saveUserSettings();
      applySettingsToUI();
    }
    toast('Backup imported into your account', 'success');
    refreshStorageStats();
  } catch (e) {
    toast('Invalid backup file', 'error');
  }
}
