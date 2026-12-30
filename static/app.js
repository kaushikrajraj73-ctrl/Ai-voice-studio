/* ============================================================
 * Kaushik AI Studio — Ultra-fast AI Chat + Gemini Vision SPA
 * Strict per-user IndexedDB & localStorage isolation
 * ============================================================ */

const OWNER_EMAIL = 'kaushikrajraj73@gmail.com';
const SESSION_KEYS = {
  token: 'kaushik_session_token',
  email: 'kaushik_session_email',
};
const DEFAULT_SETTINGS = {
  theme: 'light',
  persona: 'general',
  customSystemPrompt: '',
  model: 'auto',
  keys: { gem1: '', gem2: '', cfAcc: '', cfTok: '', or1: '', or2: '' },
};

const STATE = {
  token: localStorage.getItem(SESSION_KEYS.token) || '',
  user: null,
  db: null,
  authMode: 'login',
  googleClientId: '',
  gsiInitDone: false,

  personas: [],
  models: [],
  unifiedModels: [],
  settings: cloneDefaults(),

  chats: [],
  activeChatId: null,
  pendingPhoto: null, // { dataUrl, b64, mime, name }
  chatAbort: null,
  chatStreaming: false,
  micLang: 'hi-IN',
  micActive: false,
  micRecog: null,
  speakingIdx: null,
  ttsAudio: null,
  ttsAudioUrl: '',
  ttsAbort: null,
};

function cloneDefaults() {
  return JSON.parse(JSON.stringify(DEFAULT_SETTINGS));
}

function esc(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function lsKey(suffix) {
  const email = (STATE.user && STATE.user.email) || localStorage.getItem(SESSION_KEYS.email) || 'anon';
  return `kaushik_${suffix}_${String(email).trim().toLowerCase()}`;
}

function isOwnerUser() {
  return Boolean(STATE.user && String(STATE.user.email || '').trim().toLowerCase() === OWNER_EMAIL);
}

/* ============================================================
 * TOASTS & API HELPERS
 * ============================================================ */
function toast(msg, type = 'info') {
  const box = document.getElementById('toastContainer');
  if (!box) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = String(msg || '');
  box.appendChild(el);
  setTimeout(() => el.remove(), type === 'error' ? 5200 : 3200);
}

function authHeaders(extra = {}) {
  const k = (STATE.settings && STATE.settings.keys) || {};
  const h = { ...extra };
  if (STATE.token) h['X-Studio-Token'] = STATE.token;
  if (k.gem1) h['X-User-Gemini-Key'] = k.gem1;
  if (k.gem2) h['X-User-Gemini-Key-2'] = k.gem2;
  if (k.cfAcc) h['X-User-CF-Account-Id'] = k.cfAcc;
  if (k.cfTok) h['X-User-CF-Api-Token'] = k.cfTok;
  if (k.or1) h['X-User-OpenRouter-Key'] = k.or1;
  if (k.or2) h['X-User-OpenRouter-Key-2'] = k.or2;
  return h;
}

async function apiFetch(url, opts = {}) {
  const r = await fetch(url, {
    ...opts,
    cache: 'no-store',
    headers: authHeaders(opts.headers || {}),
  });
  if (r.status === 401 && STATE.token) {
    logout(true);
    throw new Error('Session expired — please sign in again.');
  }
  return r;
}

async function pingHealthWithWakeup() {
  const banner = document.getElementById('wakeupBanner');
  const timer = setTimeout(() => {
    if (banner) banner.style.display = 'flex';
  }, 3000);
  try {
    await fetch('/api/health', { cache: 'no-store' });
  } catch (_) {
    // non-fatal during cold start
  } finally {
    clearTimeout(timer);
    if (banner) banner.style.display = 'none';
  }
}

/* ============================================================
 * PER-USER INDEXEDDB (CHATS ONLY)
 * ============================================================ */
function openUserDb(email) {
  return new Promise((resolve, reject) => {
    const safe = String(email || 'anon').trim().toLowerCase().replace(/[^a-z0-9@._-]/g, '_');
    const req = indexedDB.open(`kaushik_chats_${safe}`, 1);
    req.onupgradeneeded = (ev) => {
      const db = ev.target.result;
      if (!db.objectStoreNames.contains('chats')) db.createObjectStore('chats', { keyPath: 'id' });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function idbPut(store, val) {
  return new Promise((resolve, reject) => {
    if (!STATE.db) return resolve();
    const tx = STATE.db.transaction(store, 'readwrite');
    tx.objectStore(store).put(val);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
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

function idbClear(store) {
  return new Promise((resolve) => {
    if (!STATE.db) return resolve();
    const tx = STATE.db.transaction(store, 'readwrite');
    tx.objectStore(store).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => resolve();
  });
}

/* ============================================================
 * AUTHENTICATION (GOOGLE ONE-TAP + EMAIL/PASSWORD FALLBACK)
 * ============================================================ */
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
  if (!STATE.googleClientId) {
    if (hint) {
      hint.textContent = 'Add GOOGLE_CLIENT_ID in Render Environment to enable the one-tap Google picker. You can sign in below meanwhile.';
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
    const r = await fetch('/api/config', { cache: 'no-store' });
    if (!r.ok) return;
    const cfg = await r.json();
    STATE.googleClientId = String(cfg.google_client_id || '').trim();
  } catch (_) {}
}

function initGoogleIdentity(triggerPrompt = true) {
  const btnWrap = document.getElementById('googleBtnWrap');
  const fallbackBtn = document.getElementById('googleFallbackBtn');
  const hint = document.getElementById('googleStatusHint');
  if (!STATE.googleClientId) {
    if (btnWrap) btnWrap.style.display = 'none';
    if (fallbackBtn) fallbackBtn.style.display = 'inline-flex';
    return;
  }
  if (!window.google || !window.google.accounts || !window.google.accounts.id) {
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
          hint.textContent = 'Could not load Google Sign-In. Use email & password below.';
          hint.style.display = 'block';
        }
      }
    }, 200);
    return;
  }
  if (!STATE.gsiInitDone) {
    window.google.accounts.id.initialize({
      client_id: STATE.googleClientId,
      callback: handleGoogleCredentialResponse,
      auto_select: false,
      cancel_on_tap_outside: true,
      context: 'signin',
      ux_mode: 'popup',
    });
    STATE.gsiInitDone = true;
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
  const hint = document.getElementById('googleStatusHint');
  if (!response || !response.credential) {
    toast('Google sign-in cancelled.', 'error');
    return;
  }
  if (hint) { hint.textContent = 'Signing in with Google...'; hint.style.display = 'block'; }
  try {
    const r = await fetch('/api/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      cache: 'no-store',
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
    if (hint) { hint.textContent = e.message || 'Google sign-in failed.'; hint.style.display = 'block'; }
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
  btn.disabled = true;
  try {
    const endpoint = STATE.authMode === 'signup' ? '/api/auth/signup' : '/api/auth/login';
    const email = document.getElementById('authEmail').value.trim();
    const password = document.getElementById('authPassword').value;
    const name = document.getElementById('authName').value.trim();
    const body = STATE.authMode === 'signup' ? { email, password, name } : { email, password };
    const r = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      cache: 'no-store',
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok || !d.token) throw new Error(d.detail || 'Authentication failed');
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
  stopMic();
  stopSpeakingReply();
  if (STATE.chatAbort) { try { STATE.chatAbort.abort(); } catch (_) {} STATE.chatAbort = null; }
  STATE.chatStreaming = false;
  if (STATE.db) { try { STATE.db.close(); } catch (_) {} STATE.db = null; }
  STATE.chats = [];
  STATE.activeChatId = null;
  STATE.pendingPhoto = null;
  STATE.settings = cloneDefaults();

  ['chatMessages', 'chatHistoryList', 'composerAttachments', 'adminLogsList', 'adminLogsSummary'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = '';
  });
  ['chatInput', 'chatSearchInput', 'keyGem1', 'keyGem2', 'keyCfAcc', 'keyCfTok', 'keyOr1', 'keyOr2'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.value = '';
  });
  const adminSec = document.getElementById('adminLogsSection');
  if (adminSec) adminSec.style.display = 'none';
  resetSendButtonUI();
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
  closeSidebar();
  document.getElementById('appShell').style.display = 'none';
  document.getElementById('authScreen').style.display = 'flex';
  toggleManualAuthForm(false);
  initGoogleIdentity(!silent);
  if (!silent) toast('Logged out');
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
  const letter = (user.name || user.email || 'U')[0].toUpperCase();
  if (user.avatar_url && /^https?:\/\//i.test(user.avatar_url)) {
    av.innerHTML = `<img src="${esc(user.avatar_url)}" alt="${esc(letter)}" referrerpolicy="no-referrer" onerror="this.parentElement.textContent='${esc(letter)}'" />`;
  } else {
    av.textContent = letter;
  }
}

async function bootUserSession() {
  try {
    const r = await apiFetch('/api/bootstrap');
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || 'Could not load studio');

    STATE.user = data.user;
    localStorage.setItem(SESSION_KEYS.email, data.user.email);
    STATE.db = await openUserDb(data.user.email);
    STATE.personas = data.personas || [];
    STATE.models = data.models || [];

    loadUserSettings();
    loadDraft();

    document.getElementById('userDisplayName').textContent = data.user.name || data.user.email;
    document.getElementById('userDisplayEmail').textContent = data.user.email;
    renderUserAvatar(data.user);
    document.getElementById('settingsAccountInfo').textContent = `Signed in as ${data.user.email}`;

    const adminSec = document.getElementById('adminLogsSection');
    if (adminSec) adminSec.style.display = isOwnerUser() ? 'block' : 'none';

    populateSelectors();
    applySettingsToUI();
    loadUnifiedModels();

    await loadUserChats();

    document.getElementById('authScreen').style.display = 'none';
    document.getElementById('appShell').style.display = 'flex';
    renderChatHistoryList();
    renderChatMessages();
  } catch (e) {
    logout(true);
    toast(e.message || 'Please sign in', 'error');
  }
}

/* ============================================================
 * SETTINGS, THEME, DRAFTS & CLEAR MEMORY
 * ============================================================ */
function loadUserSettings() {
  try {
    const raw = localStorage.getItem(lsKey('settings'));
    if (raw) {
      const parsed = JSON.parse(raw);
      STATE.settings = { ...cloneDefaults(), ...parsed, keys: { ...DEFAULT_SETTINGS.keys, ...(parsed.keys || {}) } };
    } else {
      STATE.settings = cloneDefaults();
    }
  } catch (_) {
    STATE.settings = cloneDefaults();
  }
  applyTheme(STATE.settings.theme || 'light');
}

function saveUserSettings() {
  if (!STATE.user) return;
  const s = STATE.settings;
  const csp = document.getElementById('customSystemPrompt');
  const cm = document.getElementById('chatModelSelect');
  if (csp) s.customSystemPrompt = csp.value;
  if (cm && cm.value) s.model = cm.value;
  try { localStorage.setItem(lsKey('settings'), JSON.stringify(s)); } catch (_) {}
}

function onChatModelChange(val) {
  STATE.settings.model = val || 'auto';
  saveUserSettings();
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
  toast('Personal keys saved locally', 'success');
}

function applySettingsToUI() {
  const s = STATE.settings;
  const csp = document.getElementById('customSystemPrompt');
  if (csp) csp.value = s.customSystemPrompt || '';
  const cm = document.getElementById('chatModelSelect');
  if (cm) {
    cm.value = Array.from(cm.options).some((o) => o.value === (s.model || 'auto')) ? (s.model || 'auto') : 'auto';
  }
  const k = s.keys || {};
  document.getElementById('keyGem1').value = k.gem1 || '';
  document.getElementById('keyGem2').value = k.gem2 || '';
  document.getElementById('keyCfAcc').value = k.cfAcc || '';
  document.getElementById('keyCfTok').value = k.cfTok || '';
  document.getElementById('keyOr1').value = k.or1 || '';
  document.getElementById('keyOr2').value = k.or2 || '';
  renderPersonaChips();
}

function applyTheme(theme) {
  const t = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', t);
  const btn = document.getElementById('themeToggleBtn');
  if (btn) btn.textContent = t === 'dark' ? '☀️' : '🌙';
}

function toggleTheme() {
  STATE.settings.theme = STATE.settings.theme === 'dark' ? 'light' : 'dark';
  applyTheme(STATE.settings.theme);
  saveUserSettings();
}

function populateSelectors() {
  const cm = document.getElementById('chatModelSelect');
  if (!cm) return;
  const baseHtml = STATE.models.map((m) => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('');
  const uniList = Array.isArray(STATE.unifiedModels)
    ? STATE.unifiedModels.filter((id) => id && id !== 'auto')
    : [];
  const uniHtml = uniList.length
    ? `<optgroup label="Unified Free API Models">${uniList.map((id) => `<option value="unified:${esc(id)}">${esc(id)}</option>`).join('')}</optgroup>`
    : '';
  cm.innerHTML = baseHtml + uniHtml;
  const cur = (STATE.settings && STATE.settings.model) || 'auto';
  cm.value = Array.from(cm.options).some((o) => o.value === cur) ? cur : 'auto';
}

async function loadUnifiedModels() {
  try {
    const r = await apiFetch('/api/unified/models');
    if (!r.ok) return;
    const d = await r.json();
    STATE.unifiedModels = d && d.configured && Array.isArray(d.models) ? d.models : [];
    populateSelectors();
  } catch (_) {
    // non-fatal when Unified API env vars are unset or unreachable
  }
}

function renderPersonaChips() {
  const wrap = document.getElementById('personaChips');
  if (!wrap) return;
  wrap.innerHTML = STATE.personas.map((p) =>
    `<button class="chip ${STATE.settings.persona === p.id ? 'active' : ''}" type="button" onclick="setPersona('${esc(p.id)}')">${esc(p.label)}</button>`
  ).join('');
}

function setPersona(id) {
  STATE.settings.persona = id;
  saveUserSettings();
  renderPersonaChips();
}

function saveDraft() {
  if (!STATE.user) return;
  const inp = document.getElementById('chatInput');
  try { localStorage.setItem(lsKey('draft'), inp ? inp.value : ''); } catch (_) {}
}

function loadDraft() {
  try {
    const inp = document.getElementById('chatInput');
    if (inp) {
      inp.value = localStorage.getItem(lsKey('draft')) || '';
      autoGrowInput(inp);
    }
  } catch (_) {}
}

async function clearAndResetMemory() {
  if (!confirm('Clear ALL saved chat history and reset memory for this account?')) return;
  const btn = document.getElementById('btnResetMemory');
  if (btn) btn.disabled = true;
  try {
    stopMic();
    stopSpeakingReply();
    if (STATE.chatAbort) { try { STATE.chatAbort.abort(); } catch (_) {} STATE.chatAbort = null; }
    // 1. Wipe browser localStorage chat/memory keys (keep auth session & theme/keys intact)
    const keep = new Set([SESSION_KEYS.token, SESSION_KEYS.email, lsKey('settings')]);
    const toRemove = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && !keep.has(k) && (k.includes('draft') || k.includes('chat') || k.includes('memory') || k.includes('history') || k.startsWith('avs_'))) {
        toRemove.push(k);
      }
    }
    toRemove.forEach((k) => localStorage.removeItem(k));
    // Clear sessionStorage completely
    sessionStorage.clear();

    // 2. Wipe per-user IndexedDB chats
    await idbClear('chats');
    STATE.chats = [];
    STATE.activeChatId = null;
    STATE.pendingPhoto = null;
    const inp = document.getElementById('chatInput');
    if (inp) { inp.value = ''; autoGrowInput(inp); }

    // 3. Call backend /api/reset-memory to wipe Supabase + local activity_logs.db
    const r = await apiFetch('/api/reset-memory', { method: 'POST' });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || 'Server memory reset failed');

    renderAttachments();
    renderChatHistoryList();
    renderChatMessages();
    updateChatMemoryCount();
    if (isOwnerUser()) loadAdminLogs();
    closeSettings();
    toast('Memory & chat history cleared cleanly', 'success');
  } catch (e) {
    toast(e.message || 'Could not reset memory', 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

/* ============================================================
 * DRAWER & SETTINGS MODAL
 * ============================================================ */
function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const bd = document.getElementById('drawerBackdrop');
  const open = sb.classList.toggle('open');
  bd.classList.toggle('open', open);
}
function closeSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('drawerBackdrop').classList.remove('open');
}

function updateChatMemoryCount() {
  const el = document.getElementById('chatMemoryCount');
  if (!el) return;
  const chatCount = (STATE.chats || []).length;
  const msgCount = (STATE.chats || []).reduce((acc, c) => acc + ((c.messages && c.messages.length) || 0), 0);
  el.textContent = `Saved in this account: ${chatCount} chat${chatCount === 1 ? '' : 's'} • ${msgCount} message${msgCount === 1 ? '' : 's'}`;
}

function openSettings() {
  document.getElementById('settingsModal').classList.add('open');
  refreshSettingsStatus();
  updateChatMemoryCount();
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

async function refreshSettingsStatus() {
  const el = document.getElementById('settingsServerStatus');
  if (!el) return;
  el.textContent = 'Checking live status...';
  try {
    const r = await apiFetch('/api/settings/status');
    const d = await r.json();
    const k = d.keys || {};
    const suf = k.loaded_suffixes || {};
    const warns = k.warnings || [];
    const gemDisc = Array.isArray(d.gemini_discovered_models) && d.gemini_discovered_models.length
      ? `<div>Vision models: <span class="muted">${esc(d.gemini_discovered_models.join(', '))}</span></div>`
      : '';
    const uniDisc = Array.isArray(d.unified_discovered_models) && d.unified_discovered_models.length
      ? `<div>Unified models: <span class="muted">${esc(d.unified_discovered_models.join(', '))}</span></div>`
      : '';
    el.innerHTML = `
      <div>Gemini: <strong>${k.gemini_healthy || 0}/${k.gemini_total || 0}</strong> <span class="muted">${esc((suf.gemini || []).join(', ') || 'none')}</span></div>
      <div>Cloudflare: <strong>${k.cloudflare_healthy || 0}/${k.cloudflare_total || 0}</strong> <span class="muted">${esc((suf.cloudflare || []).join(', ') || 'none')}</span></div>
      <div>OpenRouter: <strong>${k.openrouter_healthy || 0}/${k.openrouter_total || 0}</strong> <span class="muted">${esc((suf.openrouter || []).join(', ') || 'none')}</span></div>
      <div>Unified API: <strong>${k.unified_healthy || 0}/${k.unified_total || 0}</strong> <span class="muted">${k.unified_configured ? 'env configured' : 'not set'}</span></div>
      ${gemDisc}
      ${uniDisc}
      <div style="margin-top:4px;">IST: <strong>${esc(d.ist || '')}</strong></div>
      ${warns.length ? `<div class="status-warn">⚠️ ${warns.map(esc).join('<br/>⚠️ ')}</div>` : ''}
    `;
  } catch (e) {
    el.textContent = e.message || 'Could not reach server.';
  }
}

async function resetServerCooldowns() {
  try {
    await apiFetch('/api/settings/reset-cooldowns', { method: 'POST' });
    toast('Cooldowns reset', 'success');
    await refreshSettingsStatus();
  } catch (e) {
    toast(e.message || 'Failed to reset cooldowns', 'error');
  }
}

/* ============================================================
 * MARKDOWN & SYNTAX HIGHLIGHTING + 1-CLICK COPY
 * ============================================================ */
function copyText(text, okMsg = 'Copied') {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => toast(okMsg, 'success')).catch(() => fallbackCopy(text, okMsg));
  } else {
    fallbackCopy(text, okMsg);
  }
}
function fallbackCopy(text, okMsg) {
  const ta = document.createElement('textarea');
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand('copy'); toast(okMsg, 'success'); } catch (_) { toast('Copy failed', 'error'); }
  ta.remove();
}
function copyCodeB64(b64, btnEl) {
  try {
    const code = decodeURIComponent(escape(atob(b64)));
    copyText(code, 'Code copied');
    if (btnEl) {
      const orig = btnEl.textContent;
      btnEl.textContent = 'Copied!';
      setTimeout(() => { btnEl.textContent = orig; }, 1400);
    }
  } catch (_) {}
}

function highlightCode(rawCode, lang = '') {
  const l = String(lang || '').toLowerCase();
  const escaped = esc(rawCode);
  if (l === 'html' || l === 'xml' || l === 'svg') return escaped;
  const kwRe = /^(def|class|return|import|from|as|if|elif|else|for|while|try|except|finally|with|async|await|lambda|None|True|False|and|or|not|in|is|function|const|let|var|new|switch|case|break|continue|default|throw|catch|typeof|export|struct|fn|pub|int|float|double|char|void|bool|string|SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ORDER|BY|LIMIT)$/;
  const tokRe = /(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/|&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;|&#39;(?:\\.|[^&]|&(?!#39;))*?&#39;|`(?:\\.|[^`])*?`|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  return escaped.replace(tokRe, (tok) => {
    if (tok.startsWith('//') || tok.startsWith('#') || tok.startsWith('/*')) return `<span class="tok-cmt">${tok}</span>`;
    if (tok.startsWith('&quot;') || tok.startsWith('&#39;') || tok.startsWith('`')) return `<span class="tok-str">${tok}</span>`;
    if (/^\d/.test(tok)) return `<span class="tok-num">${tok}</span>`;
    if (kwRe.test(tok)) return `<span class="tok-kw">${tok}</span>`;
    return tok;
  });
}

function renderMarkdown(raw) {
  const src = String(raw || '');
  const codeBlocks = [];
  let text = src.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
    return `\u0000CB_${idx}\u0000`;
  });

  text = esc(text);
  text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  text = text.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer" style="color:var(--accent-text)">$1</a>');

  const lines = text.split('\n');
  let html = '';
  let inUl = false;
  let inOl = false;
  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    const cb = trimmed.match(/^\u0000CB_(\d+)\u0000$/);
    if (cb) {
      closeLists();
      const b = codeBlocks[Number(cb[1])];
      const b64 = btoa(unescape(encodeURIComponent(b.code)));
      html += `<div class="code-block"><div class="code-head"><span>${esc(b.lang)}</span><button class="code-copy-btn" type="button" onclick="copyCodeB64('${b64}', this)">Copy</button></div><pre><code>${highlightCode(b.code, b.lang)}</code></pre></div>`;
      continue;
    }
    if (!trimmed) { closeLists(); continue; }
    if (/^\|.+\|$/.test(trimmed) && i + 1 < lines.length && /^\|[\s:-]+\|/.test(lines[i + 1].trim())) {
      closeLists();
      const heads = trimmed.slice(1, -1).split('|').map((c) => `<th>${c.trim()}</th>`).join('');
      let tbody = '';
      i += 2;
      while (i < lines.length && /^\|.+\|$/.test(lines[i].trim())) {
        const cells = lines[i].trim().slice(1, -1).split('|').map((c) => `<td>${c.trim()}</td>`).join('');
        tbody += `<tr>${cells}</tr>`;
        i++;
      }
      i--;
      html += `<table><thead><tr>${heads}</tr></thead><tbody>${tbody}</tbody></table>`;
      continue;
    }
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

/* ============================================================
 * CHATS, STREAMING & IMAGE UPLOAD (1024px / JPEG 0.75)
 * ============================================================ */
async function loadUserChats() {
  const rows = await idbGetAll('chats');
  STATE.chats = rows.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  STATE.activeChatId = STATE.chats.length ? STATE.chats[0].id : null;
}

function getActiveChat() {
  return STATE.chats.find((c) => c.id === STATE.activeChatId) || null;
}

function createNewChat() {
  stopMic();
  stopSpeakingReply();
  if (STATE.chatAbort) { try { STATE.chatAbort.abort(); } catch (_) {} STATE.chatAbort = null; }
  STATE.chatStreaming = false;
  STATE.activeChatId = null;
  STATE.pendingPhoto = null;
  resetSendButtonUI();
  renderAttachments();
  renderChatHistoryList();
  renderChatMessages();
  closeSidebar();
  const inp = document.getElementById('chatInput');
  if (inp) inp.focus();
}

function selectChat(id) {
  stopMic();
  stopSpeakingReply();
  if (STATE.chatAbort) { try { STATE.chatAbort.abort(); } catch (_) {} STATE.chatAbort = null; }
  STATE.chatStreaming = false;
  STATE.activeChatId = id;
  resetSendButtonUI();
  renderChatHistoryList();
  renderChatMessages();
  closeSidebar();
}

async function renameChat(id, ev) {
  ev.stopPropagation();
  const chat = STATE.chats.find((c) => c.id === id);
  if (!chat) return;
  const next = prompt('Rename chat:', chat.title || 'Chat');
  if (!next || !next.trim()) return;
  chat.title = next.trim().slice(0, 60);
  chat.updatedAt = Date.now();
  await idbPut('chats', chat);
  renderChatHistoryList();
}

async function deleteChat(id, ev) {
  ev.stopPropagation();
  if (!confirm('Delete this chat?')) return;
  stopSpeakingReply();
  await idbDelete('chats', id);
  STATE.chats = STATE.chats.filter((c) => c.id !== id);
  if (STATE.activeChatId === id) STATE.activeChatId = STATE.chats.length ? STATE.chats[0].id : null;
  renderChatHistoryList();
  renderChatMessages();
}

function renderChatHistoryList() {
  const wrap = document.getElementById('chatHistoryList');
  if (!wrap) return;
  const q = (document.getElementById('chatSearchInput')?.value || '').trim().toLowerCase();
  const list = q
    ? STATE.chats.filter((c) => (c.title || '').toLowerCase().includes(q) || (c.messages || []).some((m) => (m.content || '').toLowerCase().includes(q)))
    : STATE.chats;
  if (!list.length) {
    wrap.innerHTML = `<div style="padding:14px 10px;font-size:12px;color:var(--text-muted);text-align:center;">No chats yet</div>`;
    return;
  }
  wrap.innerHTML = list.map((c) => `
    <div class="chat-hist-item ${c.id === STATE.activeChatId ? 'active' : ''}" onclick="selectChat('${esc(c.id)}')">
      <span class="chat-hist-label">${esc(c.title || 'New Chat')}</span>
      <span class="chat-hist-acts">
        <button class="hist-act-btn" type="button" onclick="renameChat('${esc(c.id)}', event)" title="Rename">✎</button>
        <button class="hist-act-btn" type="button" onclick="deleteChat('${esc(c.id)}', event)" title="Delete">🗑</button>
      </span>
    </div>
  `).join('');
}

function formatShortModelName(modelId, provider = '', isFallback = false) {
  const m = String(modelId || '').trim();
  const prov = String(provider || '').trim().toLowerCase();
  if (!m) return '';
  let label = m;
  if (prov === 'unified') label = m;
  else if (prov === 'cloudflare' && m.includes('llama-3.2-11b-vision')) label = 'CF Llama 3.2 Vision';
  else if (m.includes('llama-3.3-70b') && prov !== 'openrouter') label = 'Cloudflare Llama 3.3 (70B)';
  else if (m.includes('llama-3.1-8b') && prov !== 'openrouter') label = 'Cloudflare Llama 3.1 (8B)';
  else if (m.includes('llama-3.2-11b-vision') && prov === 'openrouter') label = 'OpenRouter Llama 3.2 Vision';
  else if (m.includes('llama-3.2-11b-vision')) label = 'CF Llama 3.2 Vision';
  else if (m.startsWith('gemini-')) label = `Gemini (${m})`;
  else if (prov === 'openrouter' || m.startsWith('openrouter/')) {
    label = (m === 'openrouter/free' || m === 'openrouter/auto')
      ? `OpenRouter (${m.split('/').pop()})`
      : `OpenRouter (${m.split('/').pop().replace(':free', '')})`;
  } else if (m.includes('/')) {
    label = m.split('/').pop().replace(':free', ' (free)');
  }
  return isFallback ? `Fallback: ${label}` : label;
}

function renderChatMessages() {
  const box = document.getElementById('chatMessages');
  if (!box) return;
  const chat = getActiveChat();
  if (!chat || !(chat.messages || []).length) {
    box.innerHTML = `
      <div class="empty-state">
        <img src="/static/icon.svg" alt="" class="empty-logo" />
        <h2>Kaushik AI Studio</h2>
        <p>Fast, accurate Chat &amp; Vision in Hindi, Hinglish, and English.</p>
        <div class="starter-grid">
          <div class="starter-card" onclick="useStarter('Aaj ka exact date aur time kya hai IST mein?')">
            <strong>Live IST Date &amp; Time</strong>Ask current date, day &amp; time in India
          </div>
          <div class="starter-card" onclick="useStarter('Write a clean Python function to reverse a linked list with explanation')">
            <strong>Coding Help</strong>Clean code with syntax highlighting
          </div>
          <div class="starter-card" onclick="useStarter('Quantum computing ko simple Hinglish mein samjhao')">
            <strong>Simple Explanation</strong>Learn any concept in Hinglish
          </div>
          <div class="starter-card" onclick="document.getElementById('chatPhotoInput').click()">
            <strong>Analyze a Photo</strong>Upload math, screenshots, or OCR images
          </div>
        </div>
      </div>`;
    return;
  }

  box.innerHTML = chat.messages.map((m, idx) => {
    if (m.role === 'user') {
      return `
        <div class="msg-row user">
          <div class="msg-bubble">
            ${m.photoPreview ? `<img class="msg-attach-img" src="${m.photoPreview}" alt="uploaded photo" />` : ''}
            <div>${esc(m.content).replace(/\n/g, '<br>')}</div>
          </div>
          <div class="msg-actions">
            <button class="msg-act-btn" type="button" onclick="editUserPrompt(${idx})">Edit</button>
            <button class="msg-act-btn" type="button" onclick="copyChatMsg(${idx})">Copy</button>
          </div>
        </div>`;
    }
    const isSpeaking = STATE.speakingIdx === idx;
    const badge = m.model
      ? `<span class="msg-model-badge" title="${esc((m.provider ? m.provider + ' • ' : '') + m.model)}">${esc(formatShortModelName(m.model, m.provider, Boolean(m.fallback)))}</span>`
      : '';
    return `
      <div class="msg-row assistant">
        <div class="msg-bubble">${renderMarkdown(m.content)}</div>
        <div class="msg-actions">
          <button class="msg-act-btn msg-listen-btn ${isSpeaking ? 'active' : ''}" type="button" onclick="toggleSpeakReply(${idx})" title="${isSpeaking ? 'Stop reading' : 'Listen (Free Hindi voice)'}">${isSpeaking ? '■ Stop' : '🔊 Listen'}</button>
          <button class="msg-act-btn" type="button" onclick="copyChatMsg(${idx})">Copy</button>
          <button class="msg-act-btn" type="button" onclick="regenerateReply(${idx})">Regenerate</button>
          ${badge}
        </div>
      </div>`;
  }).join('');

  if (STATE.chatStreaming) {
    box.innerHTML += `<div id="thinkingRow" class="msg-row assistant"><div class="thinking-bubble"><div class="typing-dots"><span></span><span></span><span></span></div><span class="thinking-label">Kaushik AI सोच रहा है...</span></div></div>`;
  }
  box.scrollTop = box.scrollHeight;
}

function useStarter(txt) {
  const inp = document.getElementById('chatInput');
  if (!inp) return;
  inp.value = txt;
  autoGrowInput(inp);
  sendChatMessage();
}

function autoGrowInput(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(160, el.scrollHeight) + 'px';
}

function resetSendButtonUI() {
  const btn = document.getElementById('chatSendBtn');
  if (!btn) return;
  btn.disabled = false;
  btn.textContent = '↑';
  btn.classList.remove('stop');
  btn.title = 'Send message';
}

function handleSendOrStopChat() {
  if (STATE.chatStreaming) {
    if (STATE.chatAbort) { try { STATE.chatAbort.abort(); } catch (_) {} }
    return;
  }
  stopMic();
  sendChatMessage();
}

async function sendChatMessage(overrideText = null) {
  const inp = document.getElementById('chatInput');
  const text = (overrideText !== null ? overrideText : (inp ? inp.value : '')).trim();
  if (!text && !STATE.pendingPhoto) return;

  try {
    let chat = getActiveChat();
    if (!chat) {
      chat = {
        id: `chat_${Date.now()}`,
        title: (text || 'Photo analysis').slice(0, 48),
        messages: [],
        createdAt: Date.now(),
        updatedAt: Date.now(),
      };
      STATE.chats.unshift(chat);
      STATE.activeChatId = chat.id;
    }

    const photo = STATE.pendingPhoto;
    chat.messages.push({
      role: 'user',
      content: text || 'Please analyze this image carefully.',
      photoPreview: photo ? photo.dataUrl : '',
      ts: Date.now(),
    });
    chat.updatedAt = Date.now();

    if (overrideText === null && inp) {
      inp.value = '';
      autoGrowInput(inp);
      saveDraft();
    }
    STATE.pendingPhoto = null;
    STATE.chatStreaming = true;
    renderAttachments();
    renderChatHistoryList();
    renderChatMessages();

    await idbPut('chats', chat);
    await fetchChatReplyStream(chat, photo ? { imgB64: photo.b64, imgMime: photo.mime } : {});
  } catch (e) {
    STATE.chatStreaming = false;
    resetSendButtonUI();
    renderChatMessages();
    toast(e.message || 'Could not send message', 'error');
  }
}

async function fetchChatReplyStream(chat, attach = {}) {
  const sendBtn = document.getElementById('chatSendBtn');
  STATE.chatStreaming = true;
  const ac = new AbortController();
  STATE.chatAbort = ac;
  // Safety abort timeout (covers full multi-key failover chain cleanly)
  const safetyTimer = setTimeout(() => { try { ac.abort('timeout'); } catch (_) {} }, 90000);

  if (sendBtn) {
    sendBtn.textContent = '■';
    sendBtn.classList.add('stop');
    sendBtn.title = 'Stop';
  }
  renderChatMessages();

  let streamMsg = null;
  let streamRowBubble = null;
  const box = document.getElementById('chatMessages');

  try {
    const payloadMsgs = chat.messages.slice(-24).map((m) => ({ role: m.role, content: m.content }));
    const r = await apiFetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: ac.signal,
      body: JSON.stringify({
        messages: payloadMsgs,
        model: STATE.settings.model || 'auto',
        persona: STATE.settings.persona || 'general',
        custom_system_prompt: STATE.settings.customSystemPrompt || '',
        image_b64: attach.imgB64 || '',
        image_mime: attach.imgMime || 'image/jpeg',
      }),
    });

    if (!r.ok) {
      const errData = await r.json().catch(() => ({}));
      throw new Error(errData.detail || `Server error (${r.status})`);
    }
    if (!r.body) throw new Error('Streaming unavailable in this browser.');

    const reader = r.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let gotDone = false;

    const ensureStreamBubble = (meta = {}) => {
      if (!streamMsg) {
        streamMsg = {
          role: 'assistant',
          content: '',
          model: meta.model || '',
          provider: meta.provider || '',
          fallback: Boolean(meta.fallback),
          ts: Date.now(),
        };
        chat.messages.push(streamMsg);
        const thinking = document.getElementById('thinkingRow');
        if (thinking) thinking.remove();
        const row = document.createElement('div');
        row.className = 'msg-row assistant';
        row.innerHTML = `<div class="msg-bubble"></div>`;
        box.appendChild(row);
        streamRowBubble = row.querySelector('.msg-bubble');
      } else {
        if (meta.model) streamMsg.model = meta.model;
        if (meta.provider) streamMsg.provider = meta.provider;
        if (typeof meta.fallback === 'boolean') streamMsg.fallback = meta.fallback;
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';
      for (const block of parts) {
        const line = block.trim();
        if (!line.startsWith('data:')) continue;
        let ev;
        try { ev = JSON.parse(line.slice(5).trim()); } catch (_) { continue; }
        if (ev.type === 'meta') {
          ensureStreamBubble(ev);
        } else if (ev.type === 'delta' && ev.text) {
          ensureStreamBubble(ev);
          streamMsg.content += ev.text;
          if (streamRowBubble) streamRowBubble.innerHTML = renderMarkdown(streamMsg.content);
          box.scrollTop = box.scrollHeight;
        } else if (ev.type === 'done') {
          gotDone = true;
          ensureStreamBubble(ev);
          if (ev.reply) streamMsg.content = ev.reply;
          if (ev.model) streamMsg.model = ev.model;
          if (ev.provider) streamMsg.provider = ev.provider;
          if (typeof ev.fallback === 'boolean') streamMsg.fallback = ev.fallback;
        } else if (ev.type === 'error') {
          throw new Error(ev.detail || 'AI provider failed');
        }
      }
    }

    if (streamMsg && streamMsg.content.trim()) {
      chat.updatedAt = Date.now();
      await idbPut('chats', chat);
    } else if (!gotDone) {
      throw new Error('No response received from AI provider.');
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      if (ac.signal.reason === 'timeout') toast('Request timed out — please try again.', 'error');
      if (streamMsg && streamMsg.content.trim()) {
        chat.updatedAt = Date.now();
        await idbPut('chats', chat).catch(() => {});
      }
    } else {
      toast(e.message || 'Chat failed', 'error');
      if (streamMsg && !streamMsg.content.trim()) {
        chat.messages = chat.messages.filter((m) => m !== streamMsg);
      }
    }
  } finally {
    clearTimeout(safetyTimer);
    STATE.chatStreaming = false;
    STATE.chatAbort = null;
    resetSendButtonUI();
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
  const edited = prompt('Edit your prompt:', chat.messages[idx].content);
  if (edited === null || !edited.trim()) return;
  const prevPhoto = chat.messages[idx].photoPreview || '';
  chat.messages = chat.messages.slice(0, idx);
  if (prevPhoto && prevPhoto.startsWith('data:')) {
    const m = prevPhoto.match(/^data:([^;,]+);base64,(.*)$/);
    if (m) STATE.pendingPhoto = { dataUrl: prevPhoto, mime: m[1], b64: m[2], name: 'photo.jpg' };
  }
  await idbPut('chats', chat);
  await sendChatMessage(edited.trim());
}

async function regenerateReply(idx) {
  const chat = getActiveChat();
  if (!chat || STATE.chatStreaming) return;
  let attach = {};
  const prevUser = chat.messages[idx - 1];
  if (prevUser && prevUser.role === 'user' && prevUser.photoPreview && prevUser.photoPreview.startsWith('data:')) {
    const m = prevUser.photoPreview.match(/^data:([^;,]+);base64,(.*)$/);
    if (m) attach = { imgMime: m[1], imgB64: m[2] };
  }
  chat.messages = chat.messages.slice(0, idx);
  await idbPut('chats', chat);
  await fetchChatReplyStream(chat, attach);
}

/* ---- IMAGE UPLOAD & CANVAS COMPRESSION (MAX 1024px, JPEG 0.75) ---- */
function handlePhotoSelected(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  try {
    if (file.size > 10 * 1024 * 1024) {
      toast('Image is too large (max 10 MB). Please pick a smaller photo.', 'error');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const img = new Image();
        img.onload = () => {
          try {
            const MAX_DIM = 1024;
            let w = img.width;
            let h = img.height;
            if (w > MAX_DIM || h > MAX_DIM) {
              const scale = MAX_DIM / Math.max(w, h);
              w = Math.max(1, Math.round(w * scale));
              h = Math.max(1, Math.round(h * scale));
            }
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#FFFFFF';
            ctx.fillRect(0, 0, w, h);
            ctx.drawImage(img, 0, 0, w, h);
            const dataUrl = canvas.toDataURL('image/jpeg', 0.75);
            const b64 = dataUrl.split(',')[1];
            STATE.pendingPhoto = { dataUrl, b64, mime: 'image/jpeg', name: file.name || 'photo.jpg' };
            renderAttachments();
            toast(`Photo ready (${Math.round((b64.length * 0.75) / 1024)} KB • ${w}×${h})`, 'success');
          } catch (err) {
            toast('Could not compress image. Please try another photo.', 'error');
          }
        };
        img.onerror = () => toast('Corrupted or unsupported image file.', 'error');
        img.src = String(reader.result || '');
      } catch (err) {
        toast('Could not process image.', 'error');
      }
    };
    reader.onerror = () => toast('Could not read image file.', 'error');
    reader.readAsDataURL(file);
  } catch (e) {
    toast(e.message || 'Image upload failed', 'error');
  }
}

function renderAttachments() {
  const wrap = document.getElementById('composerAttachments');
  if (!wrap) return;
  if (!STATE.pendingPhoto) {
    wrap.innerHTML = '';
    return;
  }
  wrap.innerHTML = `
    <span class="att-chip">
      <img src="${STATE.pendingPhoto.dataUrl}" alt="preview" />
      <span>${esc(STATE.pendingPhoto.name)}</span>
      <button class="att-remove" type="button" onclick="STATE.pendingPhoto=null;renderAttachments()" title="Remove photo">×</button>
    </span>`;
}

/* ============================================================
 * OWNER-ONLY ADMIN LOGS
 * ============================================================ */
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
  const q = new URLSearchParams({ limit: '200' });
  if (selUser) q.set('user', selUser);
  if (selAction) q.set('action', selAction);

  if (srcEl) srcEl.textContent = 'Loading...';
  try {
    const r = await apiFetch(`/api/admin/logs?${q.toString()}`);
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'Could not load logs');
    if (srcEl) srcEl.textContent = d.source === 'supabase' ? 'Supabase' : 'SQLite fallback';
    const s = d.summary || {};
    if (sumEl) {
      sumEl.innerHTML = `
        <div class="admin-kpi"><strong>${s.total || 0}</strong><span>Total</span></div>
        <div class="admin-kpi"><strong>${s.chat_count || 0}</strong><span>Chats</span></div>
        <div class="admin-kpi"><strong>${s.vision_count || 0}</strong><span>Vision</span></div>
        <div class="admin-kpi"><strong>${s.unique_users || 0}</strong><span>Users</span></div>`;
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
    listEl.innerHTML = rows.length
      ? rows.map((row) => `
          <div class="admin-log-item">
            <div class="admin-log-meta">
              <span class="admin-log-user">${esc(row.user_email || 'anonymous')}</span>
              <span class="admin-log-badge">${esc(row.action_type || 'chat')}</span>
              ${row.model_used ? `<span class="admin-log-badge">${esc(row.model_used)}</span>` : ''}
              ${row.has_attachment ? '<span title="Image attached">📷</span>' : ''}
              <span style="margin-left:auto;">${esc(row.timestamp || '')}</span>
            </div>
            <div class="admin-log-prompt"><strong>Prompt:</strong> ${esc(row.prompt_text || '')}</div>
            <details class="admin-log-reply">
              <summary>View full reply (${(row.response_text || '').length} chars)</summary>
              <pre>${esc(row.response_text || '')}</pre>
            </details>
          </div>`).join('')
      : `<div style="text-align:center;color:var(--text-muted);font-size:12px;padding:16px;">No activity logs yet.</div>`;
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
    a.download = `kaushik_ai_logs.${format === 'json' ? 'json' : 'csv'}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    toast(`Exported ${format.toUpperCase()}`, 'success');
  } catch (e) {
    toast(e.message || 'Export failed', 'error');
  }
}

/* ============================================================
 * LIGHTWEIGHT BROWSER-NATIVE MIC (SpeechRecognition)
 * Zero backend calls, zero API cost
 * ============================================================ */
function toggleMicLang() {
  STATE.micLang = STATE.micLang === 'hi-IN' ? 'en-IN' : 'hi-IN';
  const btn = document.getElementById('micLangBtn');
  if (btn) btn.textContent = STATE.micLang;
  if (STATE.micActive) {
    stopMic();
    toggleMic();
  } else {
    toast(`Voice input language: ${STATE.micLang}`);
  }
}

function setMicButtonUI(active) {
  const btn = document.getElementById('mic-btn');
  if (!btn) return;
  btn.classList.toggle('listening', Boolean(active));
  btn.title = active ? 'Stop listening' : 'Speak';
  btn.setAttribute('aria-pressed', active ? 'true' : 'false');
}

function stopMic() {
  STATE.micActive = false;
  if (STATE.micRecog) {
    try { STATE.micRecog.onend = null; STATE.micRecog.stop(); } catch (_) {}
    STATE.micRecog = null;
  }
  setMicButtonUI(false);
}

function toggleMic() {
  if (STATE.micActive) {
    stopMic();
    return;
  }
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    toast('Voice input is not supported in this browser. Try Chrome or Edge.', 'error');
    return;
  }
  stopSpeakingReply();
  const inp = document.getElementById('chatInput');
  const baseText = inp && inp.value ? (inp.value.trimEnd() + ' ') : '';
  let finalText = '';
  try {
    const rec = new SR();
    rec.lang = STATE.micLang || 'hi-IN';
    rec.interimResults = true;
    rec.continuous = true;
    rec.maxAlternatives = 1;

    rec.onstart = () => {
      STATE.micActive = true;
      setMicButtonUI(true);
      toast(`Listening (${rec.lang})...`);
    };

    rec.onresult = (event) => {
      let interim = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcript = (event.results[i][0] && event.results[i][0].transcript) || '';
        if (event.results[i].isFinal) {
          finalText += transcript.trim() + ' ';
        } else {
          interim += transcript;
        }
      }
      if (inp) {
        inp.value = (baseText + finalText + interim).trimStart();
        autoGrowInput(inp);
        saveDraft();
      }
    };

    rec.onerror = (ev) => {
      const code = (ev && ev.error) || '';
      if (code === 'not-allowed' || code === 'service-not-allowed') {
        toast('Microphone permission denied. Please allow mic access in browser settings.', 'error');
      } else if (code === 'audio-capture') {
        toast('No microphone found on this device.', 'error');
      } else if (code && code !== 'aborted' && code !== 'no-speech') {
        toast(`Mic error: ${code}`, 'error');
      }
      stopMic();
    };

    rec.onend = () => {
      STATE.micActive = false;
      STATE.micRecog = null;
      setMicButtonUI(false);
    };

    STATE.micRecog = rec;
    rec.start();
  } catch (e) {
    stopMic();
    toast(e.message || 'Could not start microphone.', 'error');
  }
}

/* ============================================================
 * LIGHTWEIGHT BROWSER-NATIVE SPEAKER (window.speechSynthesis ONLY)
 * Zero backend calls, zero API cost — prefers Google हिन्दी
 * ============================================================ */
let _cachedSpeechVoices = [];

function _refreshSpeechVoices() {
  if (!('speechSynthesis' in window) || typeof window.speechSynthesis.getVoices !== 'function') {
    _cachedSpeechVoices = [];
    return [];
  }
  const list = window.speechSynthesis.getVoices() || [];
  if (list.length) _cachedSpeechVoices = list;
  return _cachedSpeechVoices;
}

if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
  _refreshSpeechVoices();
  window.speechSynthesis.onvoiceschanged = () => { _refreshSpeechVoices(); };
}

function pickBestHindiVoice(voicesInput = null) {
  const voices = Array.isArray(voicesInput) && voicesInput.length ? voicesInput : _refreshSpeechVoices();
  if (!voices.length) return null;
  const norm = (v) => ({
    voice: v,
    name: String(v.name || '').trim(),
    nameLow: String(v.name || '').trim().toLowerCase(),
    langLow: String(v.lang || '').trim().toLowerCase().replace('_', '-'),
  });
  const items = voices.map(norm);

  // 1) "Google हिन्दी" or any hi-IN voice containing "Google"
  const googleHindiExact = items.find((x) => x.name.includes('Google हिन्दी') || x.nameLow.includes('google hindi'));
  if (googleHindiExact) return googleHindiExact.voice;
  const googleHiIn = items.find((x) => x.langLow === 'hi-in' && x.nameLow.includes('google'));
  if (googleHiIn) return googleHiIn.voice;

  // 2) any hi-IN voice (or hi* fallback)
  const anyHiIn = items.find((x) => x.langLow === 'hi-in');
  if (anyHiIn) return anyHiIn.voice;
  const anyHi = items.find((x) => x.langLow.startsWith('hi'));
  if (anyHi) return anyHi.voice;

  // 3) "Google UK English Male" / en-IN voice
  const googleUkMale = items.find((x) => x.nameLow === 'google uk english male' || x.nameLow.includes('google uk english male'));
  if (googleUkMale) return googleUkMale.voice;
  const anyEnIn = items.find((x) => x.langLow === 'en-in');
  if (anyEnIn) return anyEnIn.voice;

  return null;
}

function stripMarkdownForSpeech(raw) {
  let txt = String(raw || '');
  txt = txt.replace(/```[\s\S]*?```/g, ' code block omitted. ');
  txt = txt.replace(/`([^`]+)`/g, '$1');
  txt = txt.replace(/https?:\/\/\S+/gi, '');
  txt = txt.replace(/!\[([^\]]*)\]\([^)]+\)/g, '$1');
  txt = txt.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
  txt = txt.replace(/^#{1,6}\s*/gm, '');
  txt = txt.replace(/[*_~>|]/g, ' ');
  // Remove most emoji / pictographs so speech stays natural
  txt = txt.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, '');
  txt = txt.replace(/\s+/g, ' ').trim();
  return txt;
}

function _cleanupTtsAudio() {
  if (STATE.ttsAbort) {
    try { STATE.ttsAbort.abort(); } catch (_) {}
    STATE.ttsAbort = null;
  }
  if (STATE.ttsAudio) {
    try { STATE.ttsAudio.pause(); STATE.ttsAudio.src = ''; } catch (_) {}
    STATE.ttsAudio = null;
  }
  if (STATE.ttsAudioUrl) {
    try { URL.revokeObjectURL(STATE.ttsAudioUrl); } catch (_) {}
    STATE.ttsAudioUrl = '';
  }
}

function stopSpeakingReply() {
  const prev = STATE.speakingIdx;
  STATE.speakingIdx = null;
  _cleanupTtsAudio();
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }
  if (prev !== null) renderChatMessages();
}

function _speakWithBrowserFallback(cleanText, idx) {
  if (!('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') {
    if (STATE.speakingIdx === idx) {
      STATE.speakingIdx = null;
      renderChatMessages();
    }
    toast('Speech playback unavailable in this browser.', 'error');
    return;
  }
  try { window.speechSynthesis.cancel(); } catch (_) {}

  const utterance = new SpeechSynthesisUtterance(cleanText);
  const voice = pickBestHindiVoice();
  if (voice) utterance.voice = voice;
  utterance.lang = 'hi-IN';
  utterance.rate = 1.0;
  utterance.pitch = 1.0;

  STATE.speakingIdx = idx;
  renderChatMessages();

  utterance.onend = () => {
    if (STATE.speakingIdx === idx) {
      STATE.speakingIdx = null;
      renderChatMessages();
    }
  };
  utterance.onerror = (ev) => {
    if (STATE.speakingIdx === idx) {
      STATE.speakingIdx = null;
      renderChatMessages();
    }
    const err = (ev && ev.error) || '';
    if (err && err !== 'canceled' && err !== 'interrupted') {
      toast('Could not play browser speech.', 'error');
    }
  };

  try {
    window.speechSynthesis.speak(utterance);
  } catch (e) {
    if (STATE.speakingIdx === idx) {
      STATE.speakingIdx = null;
      renderChatMessages();
    }
    toast(e.message || 'Speech playback failed.', 'error');
  }
}

async function toggleSpeakReply(idx) {
  if (STATE.speakingIdx === idx) {
    stopSpeakingReply();
    return;
  }
  const chat = getActiveChat();
  const msg = chat && chat.messages && chat.messages[idx];
  if (!msg || !msg.content) return;

  const cleanText = stripMarkdownForSpeech(msg.content);
  if (!cleanText) {
    toast('Nothing readable in this message.', 'info');
    return;
  }

  _cleanupTtsAudio();
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }
  stopMic();

  STATE.speakingIdx = idx;
  const ac = new AbortController();
  STATE.ttsAbort = ac;
  const timer = setTimeout(() => { try { ac.abort('timeout'); } catch (_) {} }, 12000);
  renderChatMessages();

  try {
    const r = await apiFetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: ac.signal,
      body: JSON.stringify({ text: cleanText }),
    });
    clearTimeout(timer);
    if (STATE.speakingIdx !== idx) return; // stopped/switched meanwhile
    if (!r.ok) throw new Error(`TTS HTTP ${r.status}`);

    const blob = await r.blob();
    if (!blob || blob.size < 100) throw new Error('Empty TTS audio');
    if (STATE.speakingIdx !== idx) return;

    const url = URL.createObjectURL(blob);
    STATE.ttsAudioUrl = url;
    const audio = new Audio(url);
    STATE.ttsAudio = audio;
    STATE.ttsAbort = null;

    audio.onended = () => {
      if (STATE.speakingIdx === idx) {
        STATE.speakingIdx = null;
        _cleanupTtsAudio();
        renderChatMessages();
      }
    };
    audio.onerror = () => {
      if (STATE.speakingIdx !== idx) return;
      _cleanupTtsAudio();
      _speakWithBrowserFallback(cleanText, idx);
    };

    await audio.play();
  } catch (e) {
    clearTimeout(timer);
    if (STATE.speakingIdx !== idx) return; // cancelled by user
    _cleanupTtsAudio();
    _speakWithBrowserFallback(cleanText, idx);
  }
}

/* ============================================================
 * INIT
 * ============================================================ */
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
  initApp();
});

