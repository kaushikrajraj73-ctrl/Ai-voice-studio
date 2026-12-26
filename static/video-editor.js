/* ============================================================
 * Kaushik_AI_Studio — InShot-Style Client-Side Hybrid Video Editor
 * 100% browser rendering (HTML5 Canvas + Web Audio API + MediaRecorder)
 * Zero video load on Render Free tier!
 * ============================================================ */

const VE_ASPECTS = {
  '9:16': [720, 1280],
  '16:9': [1280, 720],
  '1:1': [960, 960],
  '4:5': [768, 960],
  '3:4': [720, 960],
  '4:3': [960, 720],
  '2:3': [640, 960],
  '3:2': [960, 640],
  'fit': [720, 1280],
};

const VE_GRADIENTS = [
  ['#1A73E8', '#4F46E5'],
  ['#FF512F', '#DD2476'],
  ['#0F2027', '#2C5364'],
  ['#11998E', '#38EF7D'],
  ['#FC466B', '#3F5EFB'],
  ['#232526', '#414345'],
];

const VE_FILTER_PRESETS = {
  none:      { brightness: 1, contrast: 1, saturation: 1, blur: 0, grayscale: 0, sepia: 0 },
  vivid:     { brightness: 1.05, contrast: 1.12, saturation: 1.28, blur: 0, grayscale: 0, sepia: 0 },
  cinematic: { brightness: 0.96, contrast: 1.18, saturation: 0.88, blur: 0, grayscale: 0, sepia: 0.14 },
  warm:      { brightness: 1.04, contrast: 1.06, saturation: 1.15, blur: 0, grayscale: 0, sepia: 0.25 },
  cool:      { brightness: 1.02, contrast: 1.08, saturation: 0.92, blur: 0, grayscale: 0, sepia: 0 },
  bw:        { brightness: 1.02, contrast: 1.22, saturation: 0, blur: 0, grayscale: 1, sepia: 0 },
  vintage:   { brightness: 0.98, contrast: 0.95, saturation: 0.72, blur: 0, grayscale: 0, sepia: 0.55 },
};

const VE_STICKERS = ['🔥', '✨', '🚀', '💯', '❤️', '😂', '😱', '🎯', '⚡', '👑', '🎉', '👀', '💡', '✅', '⬇️', '🔔', '🎙️', '🎬'];

function veNewProjectObj() {
  return {
    id: `proj_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    title: 'Untitled Draft',
    aspect: '9:16',
    bgMode: 'blur', // 'solid' | 'gradient' | 'blur'
    bgColor: '#111111',
    bgGradIdx: 0,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    filter: { ...VE_FILTER_PRESETS.none },
    effect: 'none', // none | vignette | flash | shake | zoom_pulse
    clips: [],    // { id, type:'image'|'video', name, blob, srcUrl, thumbUrl, duration, startOffset, speed, ease, reverse, animation, transition, rotate, flipH, flipV, opacity, mask, cropScale, cropX, cropY, muted }
    overlays: [], // { id, type:'text'|'sticker'|'pip', text, font, color, bg, outline, animation, start, end, x, y, scale, opacity, blob, srcUrl, mediaType }
    audios: [],   // { id, type:'music'|'sfx'|'voice'|'ai', name, blob, srcUrl, duration, start, volume, muted, fadeIn, fadeOut, fx:'normal'|'deep'|'chipmunk'|'echo'|'radio' }
    updatedAt: Date.now(),
  };
}

const VE = {
  proj: veNewProjectObj(),
  mode: 'manual',
  selected: null, // { kind: 'clip'|'overlay'|'audio', id }
  playhead: 0,
  playing: false,
  rafId: null,
  lastTs: 0,
  mediaCache: new Map(), // id -> HTMLImageElement | HTMLVideoElement
  audioCtx: null,
  audioNodes: [],
  undoStack: [],
  redoStack: [],
  activeTool: '',
  micRec: null,
  micChunks: [],
  micRecording: false,
  exporting: false,
  pinchDist0: 0,
  pinchZoom0: 1,
  draggingCanvas: false,
  dragX0: 0,
  dragY0: 0,
  panX0: 0,
  panY0: 0,
};

function veTotalDuration() {
  const vDur = VE.proj.clips.reduce((acc, c) => acc + veClipDur(c), 0);
  const aDur = VE.proj.audios.reduce((acc, a) => Math.max(acc, (a.start || 0) + (a.duration || 0)), 0);
  const oDur = VE.proj.overlays.reduce((acc, o) => Math.max(acc, o.end || 0), 0);
  return Math.max(0.1, vDur, aDur, oDur);
}

function veClipDur(c) {
  return Math.max(0.2, (c.duration || 3) / Math.max(0.5, Math.min(2, c.speed || 1)));
}

function vePushUndo() {
  const snap = {
    aspect: VE.proj.aspect,
    bgMode: VE.proj.bgMode,
    bgColor: VE.proj.bgColor,
    bgGradIdx: VE.proj.bgGradIdx,
    zoom: VE.proj.zoom,
    panX: VE.proj.panX,
    panY: VE.proj.panY,
    filter: { ...VE.proj.filter },
    effect: VE.proj.effect,
    clips: VE.proj.clips.map((c) => ({ ...c })),
    overlays: VE.proj.overlays.map((o) => ({ ...o })),
    audios: VE.proj.audios.map((a) => ({ ...a })),
  };
  VE.undoStack.push(snap);
  if (VE.undoStack.length > 30) VE.undoStack.shift();
  VE.redoStack = [];
}

function veApplySnap(snap) {
  Object.assign(VE.proj, snap);
  veEnsureCanvasSize();
  veRenderTimeline();
  veRenderFrame();
}

function veUndo() {
  if (!VE.undoStack.length) return toast('Nothing to undo');
  VE.redoStack.push({
    aspect: VE.proj.aspect, bgMode: VE.proj.bgMode, bgColor: VE.proj.bgColor, bgGradIdx: VE.proj.bgGradIdx,
    zoom: VE.proj.zoom, panX: VE.proj.panX, panY: VE.proj.panY,
    filter: { ...VE.proj.filter }, effect: VE.proj.effect,
    clips: VE.proj.clips.map((c) => ({ ...c })),
    overlays: VE.proj.overlays.map((o) => ({ ...o })),
    audios: VE.proj.audios.map((a) => ({ ...a })),
  });
  veApplySnap(VE.undoStack.pop());
  toast('Undid last change');
}

function veRedo() {
  if (!VE.redoStack.length) return toast('Nothing to redo');
  VE.undoStack.push({
    aspect: VE.proj.aspect, bgMode: VE.proj.bgMode, bgColor: VE.proj.bgColor, bgGradIdx: VE.proj.bgGradIdx,
    zoom: VE.proj.zoom, panX: VE.proj.panX, panY: VE.proj.panY,
    filter: { ...VE.proj.filter }, effect: VE.proj.effect,
    clips: VE.proj.clips.map((c) => ({ ...c })),
    overlays: VE.proj.overlays.map((o) => ({ ...o })),
    audios: VE.proj.audios.map((a) => ({ ...a })),
  });
  veApplySnap(VE.redoStack.pop());
  toast('Redid change');
}

function veResetOnLogout() {
  vePause();
  veStopAudioPlayback();
  for (const el of VE.mediaCache.values()) {
    try { if (el.src && el.src.startsWith('blob:')) URL.revokeObjectURL(el.src); } catch (_) {}
  }
  VE.mediaCache.clear();
  VE.proj = veNewProjectObj();
  VE.selected = null;
  VE.playhead = 0;
  VE.undoStack = [];
  VE.redoStack = [];
  const d = document.getElementById('veToolDrawer');
  if (d) d.style.display = 'none';
  const b = document.getElementById('veProjectBadge');
  if (b) b.textContent = 'Untitled Draft';
  veRenderTimeline();
  veRenderFrame();
}
window.veResetOnLogout = veResetOnLogout;

function veSetMode(mode) {
  VE.mode = mode === 'ai' ? 'ai' : 'manual';
  document.getElementById('modeManualBtn').classList.toggle('active', VE.mode === 'manual');
  document.getElementById('modeAiBtn').classList.toggle('active', VE.mode === 'ai');
  document.getElementById('veAiPanel').style.display = VE.mode === 'ai' ? 'block' : 'none';
}
window.veSetMode = veSetMode;

function veEnsureCanvasSize() {
  const c = document.getElementById('veCanvas');
  if (!c) return;
  const [w, h] = VE_ASPECTS[VE.proj.aspect] || VE_ASPECTS['9:16'];
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
  }
}

/* ---- MEDIA LOADING & THUMBNAILS ---- */
function veLoadImageEl(id, blob) {
  if (VE.mediaCache.has(id)) return Promise.resolve(VE.mediaCache.get(id));
  return new Promise((resolve, reject) => {
    const url = trackUrl(blob);
    const img = new Image();
    img.onload = () => { VE.mediaCache.set(id, img); resolve(img); };
    img.onerror = reject;
    img.src = url;
  });
}

function veLoadVideoEl(id, blob) {
  if (VE.mediaCache.has(id)) return Promise.resolve(VE.mediaCache.get(id));
  return new Promise((resolve) => {
    const url = trackUrl(blob);
    const vid = document.createElement('video');
    vid.muted = true;
    vid.playsInline = true;
    vid.preload = 'auto';
    vid.onloadedmetadata = () => { VE.mediaCache.set(id, vid); resolve(vid); };
    vid.onerror = () => resolve(vid);
    vid.src = url;
  });
}

function veMakeThumbDataUrl(mediaEl) {
  try {
    const c = document.createElement('canvas');
    c.width = 96; c.height = 96;
    const ctx = c.getContext('2d');
    const sw = mediaEl.videoWidth || mediaEl.naturalWidth || 96;
    const sh = mediaEl.videoHeight || mediaEl.naturalHeight || 96;
    const sc = Math.max(96 / sw, 96 / sh);
    ctx.drawImage(mediaEl, (96 - sw * sc) / 2, (96 - sh * sc) / 2, sw * sc, sh * sc);
    return c.toDataURL('image/jpeg', 0.65);
  } catch (_) {
    return '';
  }
}

async function veAddMediaFiles(inp) {
  const files = Array.from(inp.files || []);
  inp.value = '';
  if (!files.length) return;
  vePushUndo();
  for (const file of files) {
    const isVid = (file.type || '').startsWith('video/');
    const id = `c_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    let dur = 3.0;
    let thumbUrl = '';
    if (isVid) {
      const vid = await veLoadVideoEl(id, file);
      dur = isFinite(vid.duration) && vid.duration > 0.2 ? vid.duration : 5.0;
      try { vid.currentTime = 0.05; } catch (_) {}
      thumbUrl = veMakeThumbDataUrl(vid);
    } else {
      const img = await veLoadImageEl(id, file);
      thumbUrl = veMakeThumbDataUrl(img);
    }
    const clip = {
      id,
      type: isVid ? 'video' : 'image',
      name: file.name.replace(/\.[^.]+$/, '').slice(0, 28),
      blob: file,
      thumbUrl,
      duration: dur,
      startOffset: 0,
      speed: 1.0,
      ease: 'linear',
      reverse: false,
      animation: 'none',
      transition: 'crossfade',
      rotate: 0,
      flipH: false,
      flipV: false,
      opacity: 1,
      mask: 'none',
      cropScale: 1,
      cropX: 0,
      cropY: 0,
      muted: false,
    };
    VE.proj.clips.push(clip);
    VE.selected = { kind: 'clip', id };
  }
  veEnsureCanvasSize();
  veRenderTimeline();
  veRenderFrame();
  toast(`Added ${files.length} media item${files.length > 1 ? 's' : ''}`, 'success');
}

/* ---- PROJECT DRAFTS (PER-USER INDEXEDDB) ---- */
function veNewProject() {
  vePause();
  VE.proj = veNewProjectObj();
  VE.selected = null;
  VE.playhead = 0;
  VE.undoStack = [];
  VE.redoStack = [];
  document.getElementById('veProjectBadge').textContent = VE.proj.title;
  veRenderTimeline();
  veRenderFrame();
  toast('New video project started');
}

async function veSaveProject(showMsg = false) {
  if (!STATE.db) return toast('Please log in first', 'error');
  const title = showMsg ? (prompt('Project name:', VE.proj.title) || VE.proj.title) : VE.proj.title;
  VE.proj.title = title.trim().slice(0, 60) || 'Untitled Draft';
  VE.proj.updatedAt = Date.now();
  const c = document.getElementById('veCanvas');
  let thumb = '';
  try {
    const tc = document.createElement('canvas');
    tc.width = 128; tc.height = 128;
    const tctx = tc.getContext('2d');
    const sc = Math.max(128 / c.width, 128 / c.height);
    tctx.drawImage(c, (128 - c.width * sc) / 2, (128 - c.height * sc) / 2, c.width * sc, c.height * sc);
    thumb = tc.toDataURL('image/jpeg', 0.6);
  } catch (_) {}
  const record = {
    ...VE.proj,
    thumb,
    totalDuration: veTotalDuration(),
  };
  try {
    await idbPut('video_projects', record);
    document.getElementById('veProjectBadge').textContent = VE.proj.title;
    if (showMsg) toast('Project draft saved', 'success');
  } catch (e) {
    if (showMsg) toast('Could not save draft: ' + e.message, 'error');
  }
}

async function veOpenDrafts() {
  document.getElementById('veDraftsModal').classList.add('open');
  const list = document.getElementById('veDraftsList');
  const rows = (await idbGetAll('video_projects')).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  if (!rows.length) {
    list.innerHTML = `<div class="empty-state">No saved drafts yet.</div>`;
    return;
  }
  list.innerHTML = rows.map((p) => `
    <div class="ve-draft-card">
      ${p.thumb ? `<img class="ve-draft-thumb" src="${p.thumb}" alt="" />` : `<div class="ve-draft-thumb"></div>`}
      <div style="flex:1;min-width:0;">
        <strong style="font-size:13.5px;">${esc(p.title || 'Draft')}</strong>
        <div style="font-size:11.5px;color:var(--text-muted);">${esc(p.aspect || '9:16')} • ${(p.totalDuration || 0).toFixed(1)}s • ${new Date(p.updatedAt || Date.now()).toLocaleDateString()}</div>
      </div>
      <button class="btn btn-primary btn-xs" onclick="veLoadDraft('${esc(p.id)}')">Open</button>
      <button class="btn btn-danger-outline btn-xs" onclick="veDeleteDraft('${esc(p.id)}')">🗑</button>
    </div>
  `).join('');
}
function veCloseDrafts() { document.getElementById('veDraftsModal').classList.remove('open'); }

async function veLoadDraft(id) {
  const rec = await idbGet('video_projects', id);
  if (!rec) return;
  vePause();
  VE.proj = { ...veNewProjectObj(), ...rec };
  VE.playhead = 0;
  VE.selected = VE.proj.clips[0] ? { kind: 'clip', id: VE.proj.clips[0].id } : null;
  for (const c of VE.proj.clips) {
    if (c.blob) {
      if (c.type === 'video') await veLoadVideoEl(c.id, c.blob);
      else await veLoadImageEl(c.id, c.blob);
    }
  }
  for (const o of VE.proj.overlays) {
    if (o.blob) {
      if (o.mediaType === 'video') await veLoadVideoEl(o.id, o.blob);
      else await veLoadImageEl(o.id, o.blob);
    }
  }
  document.getElementById('veProjectBadge').textContent = VE.proj.title;
  veEnsureCanvasSize();
  veRenderTimeline();
  veRenderFrame();
  veCloseDrafts();
  toast(`Opened "${VE.proj.title}"`, 'success');
}

async function veDeleteDraft(id) {
  if (!confirm('Delete this video draft?')) return;
  await idbDelete('video_projects', id);
  veOpenDrafts();
}

/* ---- RENDER ENGINE (CANVAS 2D) ---- */
function veGetActiveClipAt(t) {
  let cursor = 0;
  for (let i = 0; i < VE.proj.clips.length; i++) {
    const c = VE.proj.clips[i];
    const d = veClipDur(c);
    if (t >= cursor && t <= cursor + d) {
      return { clip: c, index: i, localT: t - cursor, clipDur: d, start: cursor };
    }
    cursor += d;
  }
  if (VE.proj.clips.length) {
    const last = VE.proj.clips[VE.proj.clips.length - 1];
    return { clip: last, index: VE.proj.clips.length - 1, localT: veClipDur(last), clipDur: veClipDur(last), start: cursor - veClipDur(last) };
  }
  return null;
}

function veApplyEase(p, ease) {
  if (ease === 'ease_in') return p * p;
  if (ease === 'ease_out') return 1 - (1 - p) * (1 - p);
  if (ease === 'ease_in_out') return p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
  return p;
}

function veBuildCanvasFilterStr() {
  const f = VE.proj.filter || VE_FILTER_PRESETS.none;
  const parts = [];
  if (Math.abs((f.brightness ?? 1) - 1) > 0.01) parts.push(`brightness(${f.brightness})`);
  if (Math.abs((f.contrast ?? 1) - 1) > 0.01) parts.push(`contrast(${f.contrast})`);
  if (Math.abs((f.saturation ?? 1) - 1) > 0.01) parts.push(`saturate(${f.saturation})`);
  if ((f.blur || 0) > 0.1) parts.push(`blur(${f.blur}px)`);
  if ((f.grayscale || 0) > 0.01) parts.push(`grayscale(${f.grayscale})`);
  if ((f.sepia || 0) > 0.01) parts.push(`sepia(${f.sepia})`);
  return parts.length ? parts.join(' ') : 'none';
}

function veDrawBackground(ctx, w, h, mediaEl) {
  if (VE.proj.bgMode === 'gradient') {
    const [a, b] = VE_GRADIENTS[VE.proj.bgGradIdx % VE_GRADIENTS.length];
    const g = ctx.createLinearGradient(0, 0, w, h);
    g.addColorStop(0, a); g.addColorStop(1, b);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  } else if (VE.proj.bgMode === 'blur' && mediaEl) {
    ctx.save();
    ctx.filter = 'blur(26px) brightness(0.65)';
    const sw = mediaEl.videoWidth || mediaEl.naturalWidth || w;
    const sh = mediaEl.videoHeight || mediaEl.naturalHeight || h;
    const sc = Math.max(w / sw, h / sh) * 1.1;
    ctx.drawImage(mediaEl, (w - sw * sc) / 2, (h - sh * sc) / 2, sw * sc, sh * sc);
    ctx.restore();
  } else {
    ctx.fillStyle = VE.proj.bgColor || '#111111';
    ctx.fillRect(0, 0, w, h);
  }
}

function veDrawMediaClip(ctx, w, h, info, t) {
  const { clip, localT, clipDur } = info;
  const el = VE.mediaCache.get(clip.id);
  if (!el) return;

  const rawP = Math.max(0, Math.min(1, localT / Math.max(0.01, clipDur)));
  const p = veApplyEase(clip.reverse ? (1 - rawP) : rawP, clip.ease || 'linear');

  if (clip.type === 'video' && el.tagName === 'VIDEO' && !VE.exporting) {
    const target = Math.max(0, Math.min((el.duration || clip.duration) - 0.05, (clip.startOffset || 0) + p * clip.duration));
    if (Math.abs((el.currentTime || 0) - target) > 0.14 && !el.seeking) {
      try { el.currentTime = target; } catch (_) {}
    }
  }

  let scale = (VE.proj.zoom || 1) * (clip.cropScale || 1);
  let tx = (VE.proj.panX || 0) + (clip.cropX || 0);
  let ty = (VE.proj.panY || 0) + (clip.cropY || 0);
  let alpha = clip.opacity ?? 1;

  // Clip animations (Ken Burns, pan, fade)
  if (clip.animation === 'zoom_in') scale *= 1 + p * 0.22;
  else if (clip.animation === 'zoom_out') scale *= 1.22 - p * 0.22;
  else if (clip.animation === 'pan_left') { scale *= 1.18; tx += (0.5 - p) * w * 0.14; }
  else if (clip.animation === 'pan_right') { scale *= 1.18; tx += (p - 0.5) * w * 0.14; }
  else if (clip.animation === 'fade_in' && rawP < 0.35) alpha *= rawP / 0.35;
  else if (clip.animation === 'fade_out' && rawP > 0.65) alpha *= (1 - rawP) / 0.35;

  // Transition in
  if (clip.transition === 'crossfade' && rawP < 0.18 && info.index > 0) {
    alpha *= rawP / 0.18;
  } else if (clip.transition === 'slide' && rawP < 0.18 && info.index > 0) {
    tx += (1 - rawP / 0.18) * w;
  }

  // Global effect shake / zoom pulse
  if (VE.proj.effect === 'shake') {
    tx += Math.sin(t * 42) * 9;
    ty += Math.cos(t * 35) * 6;
  } else if (VE.proj.effect === 'zoom_pulse') {
    scale *= 1 + Math.abs(Math.sin(t * 3.5)) * 0.08;
  }

  const sw = el.videoWidth || el.naturalWidth || w;
  const sh = el.videoHeight || el.naturalHeight || h;
  const fitSc = Math.min(w / sw, h / sh) * scale;
  const dw = sw * fitSc;
  const dh = sh * fitSc;

  ctx.save();
  ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
  ctx.filter = veBuildCanvasFilterStr();
  ctx.translate(w / 2 + tx, h / 2 + ty);
  ctx.rotate(((clip.rotate || 0) * Math.PI) / 180);
  ctx.scale(clip.flipH ? -1 : 1, clip.flipV ? -1 : 1);

  if (clip.mask === 'circle') {
    ctx.beginPath();
    ctx.arc(0, 0, Math.min(dw, dh) / 2, 0, Math.PI * 2);
    ctx.clip();
  } else if (clip.mask === 'rounded') {
    const r = Math.min(dw, dh) * 0.12;
    ctx.beginPath();
    ctx.roundRect(-dw / 2, -dh / 2, dw, dh, r);
    ctx.clip();
  } else if (clip.mask === 'split') {
    ctx.beginPath();
    ctx.rect(-dw / 2, -dh / 4, dw, dh / 2);
    ctx.clip();
  }

  try { ctx.drawImage(el, -dw / 2, -dh / 2, dw, dh); } catch (_) {}
  ctx.restore();
}

function veDrawOverlays(ctx, w, h, t) {
  for (const ov of VE.proj.overlays) {
    if (t < (ov.start || 0) || t > (ov.end || 999)) continue;
    const dur = Math.max(0.1, (ov.end || 3) - (ov.start || 0));
    const lp = (t - (ov.start || 0)) / dur;
    let x = (ov.x ?? 0.5) * w;
    let y = (ov.y ?? 0.78) * h;
    let sc = ov.scale ?? 1;
    let al = ov.opacity ?? 1;

    if (ov.animation === 'fade') al *= Math.min(1, lp * 4, (1 - lp) * 4);
    else if (ov.animation === 'pop' && lp < 0.2) sc *= 0.6 + 0.5 * Math.sin((lp / 0.2) * (Math.PI * 0.7));
    else if (ov.animation === 'slide_up' && lp < 0.25) y += (1 - lp / 0.25) * 60;
    else if (ov.animation === 'slide_left' && lp < 0.25) x += (1 - lp / 0.25) * 120;

    ctx.save();
    ctx.globalAlpha = Math.max(0, Math.min(1, al));
    ctx.translate(x, y);
    ctx.scale(sc, sc);

    if (ov.type === 'text') {
      let displayTxt = String(ov.text || '');
      if (ov.animation === 'typewriter') {
        const count = Math.max(1, Math.ceil(displayTxt.length * Math.min(1, lp * 1.45)));
        displayTxt = displayTxt.slice(0, count);
      }
      const fontSize = Math.round(w * 0.056);
      ctx.font = `700 ${fontSize}px ${ov.font || "'Inter','Noto Sans Devanagari',sans-serif"}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const maxW = w * 0.86;
      const lines = veWrapText(ctx, displayTxt, maxW);
      const lineH = fontSize * 1.28;
      const blockH = lines.length * lineH + 18;
      const blockW = Math.min(maxW, Math.max(...lines.map((l) => ctx.measureText(l).width)) + 30);

      if (ov.bg && ov.bg !== 'transparent') {
        ctx.fillStyle = ov.bg;
        ctx.beginPath();
        ctx.roundRect(-blockW / 2, -blockH / 2, blockW, blockH, 14);
        ctx.fill();
      }
      lines.forEach((ln, idx) => {
        const ly = -((lines.length - 1) * lineH) / 2 + idx * lineH;
        if (ov.outline !== false) {
          ctx.lineWidth = Math.max(3, fontSize * 0.12);
          ctx.strokeStyle = 'rgba(0,0,0,0.68)';
          ctx.strokeText(ln, 0, ly);
        }
        ctx.fillStyle = ov.color || '#FFFFFF';
        ctx.fillText(ln, 0, ly);
      });
    } else if (ov.type === 'sticker' && !ov.blob) {
      const sz = Math.round(w * 0.14);
      ctx.font = `${sz}px sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(ov.text || '🔥', 0, 0);
    } else if (ov.blob) {
      const el = VE.mediaCache.get(ov.id);
      if (el) {
        const baseW = w * (ov.type === 'pip' ? 0.34 : 0.24);
        const sw = el.videoWidth || el.naturalWidth || baseW;
        const sh = el.videoHeight || el.naturalHeight || baseW;
        const hBox = baseW * (sh / sw);
        if (ov.type === 'pip') {
          ctx.beginPath();
          ctx.roundRect(-baseW / 2, -hBox / 2, baseW, hBox, 12);
          ctx.clip();
        }
        try { ctx.drawImage(el, -baseW / 2, -hBox / 2, baseW, hBox); } catch (_) {}
      }
    }
    ctx.restore();
  }
}

function veWrapText(ctx, text, maxW) {
  const words = text.split(/\s+/);
  const lines = [];
  let cur = '';
  for (const wd of words) {
    const test = cur ? `${cur} ${wd}` : wd;
    if (ctx.measureText(test).width > maxW && cur) { lines.push(cur); cur = wd; }
    else cur = test;
  }
  if (cur) lines.push(cur);
  return lines.length ? lines : [''];
}

function veDrawGlobalEffects(ctx, w, h, t) {
  if (VE.proj.effect === 'vignette') {
    const g = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.28, w / 2, h / 2, Math.max(w, h) * 0.7);
    g.addColorStop(0, 'rgba(0,0,0,0)');
    g.addColorStop(1, 'rgba(0,0,0,0.58)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  } else if (VE.proj.effect === 'flash') {
    const f = Math.max(0, Math.sin(t * 9) - 0.85) * 3.5;
    if (f > 0) {
      ctx.fillStyle = `rgba(255,255,255,${Math.min(0.45, f)})`;
      ctx.fillRect(0, 0, w, h);
    }
  }
}

function veRenderFrame() {
  const c = document.getElementById('veCanvas');
  if (!c) return;
  veEnsureCanvasSize();
  const ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);

  const empty = document.getElementById('veEmptyOverlay');
  if (empty) empty.style.display = (VE.proj.clips.length || VE.proj.overlays.length) ? 'none' : 'flex';

  const info = veGetActiveClipAt(VE.playhead);
  const mediaEl = info ? VE.mediaCache.get(info.clip.id) : null;
  veDrawBackground(ctx, w, h, mediaEl);
  if (info) veDrawMediaClip(ctx, w, h, info, VE.playhead);
  veDrawOverlays(ctx, w, h, VE.playhead);
  veDrawGlobalEffects(ctx, w, h, VE.playhead);

  const dur = veTotalDuration();
  const tc = document.getElementById('veTimecode');
  if (tc) tc.textContent = `${VE.playhead.toFixed(1)}s / ${dur.toFixed(1)}s`;
  const ph = document.getElementById('vePlayhead');
  const tl = document.getElementById('veTrackVideo');
  if (ph && tl) {
    const laneLeft = 64;
    const laneW = tl.clientWidth || 400;
    ph.style.left = `${laneLeft + Math.max(0, Math.min(1, VE.playhead / dur)) * laneW}px`;
  }
}
window.veRenderFrame = veRenderFrame;

/* ---- TIMELINE RENDER & SCRUB ---- */
function veRenderTimeline() {
  const vLane = document.getElementById('veTrackVideo');
  const oLane = document.getElementById('veTrackOverlay');
  const aLane = document.getElementById('veTrackAudio');
  if (!vLane || !oLane || !aLane) return;

  const dur = veTotalDuration();
  let cursor = 0;
  vLane.innerHTML = VE.proj.clips.map((c) => {
    const d = veClipDur(c);
    const lPct = (cursor / dur) * 100;
    const wPct = Math.max(4, (d / dur) * 100);
    cursor += d;
    const sel = VE.selected && VE.selected.kind === 'clip' && VE.selected.id === c.id;
    return `<div class="ve-clip-block ${sel ? 'selected' : ''}" style="left:${lPct}%;width:${wPct}%;" onclick="event.stopPropagation();veSelect('clip','${esc(c.id)}')">
      ${c.thumbUrl ? `<img class="ve-thumb" src="${c.thumbUrl}" alt="" />` : ''}
      <span>${esc(c.name)} (${d.toFixed(1)}s)</span>
    </div>`;
  }).join('');

  oLane.innerHTML = VE.proj.overlays.map((o) => {
    const lPct = ((o.start || 0) / dur) * 100;
    const wPct = Math.max(4, (((o.end || 3) - (o.start || 0)) / dur) * 100);
    const sel = VE.selected && VE.selected.kind === 'overlay' && VE.selected.id === o.id;
    const lbl = o.type === 'text' ? `T: ${o.text}` : (o.type === 'pip' ? 'PIP' : o.text || 'Sticker');
    return `<div class="ve-clip-block overlay ${sel ? 'selected' : ''}" style="left:${lPct}%;width:${wPct}%;" onclick="event.stopPropagation();veSelect('overlay','${esc(o.id)}')">${esc(lbl)}</div>`;
  }).join('');

  aLane.innerHTML = VE.proj.audios.map((a) => {
    const lPct = ((a.start || 0) / dur) * 100;
    const wPct = Math.max(5, ((a.duration || 3) / dur) * 100);
    const sel = VE.selected && VE.selected.kind === 'audio' && VE.selected.id === a.id;
    return `<div class="ve-clip-block audio ${sel ? 'selected' : ''}" style="left:${lPct}%;width:${wPct}%;" onclick="event.stopPropagation();veSelect('audio','${esc(a.id)}')">${a.muted ? '🔇' : '🎵'} ${esc(a.name)}</div>`;
  }).join('');
}
window.veRenderTimeline = veRenderTimeline;

function veSelect(kind, id) {
  VE.selected = { kind, id };
  veRenderTimeline();
  if (VE.activeTool) veOpenTool(VE.activeTool);
}

function veSeekTimeline(ev) {
  const tl = document.getElementById('veTrackVideo');
  if (!tl) return;
  const rect = tl.getBoundingClientRect();
  const pct = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  VE.playhead = pct * veTotalDuration();
  veRenderFrame();
}

/* ---- PLAYBACK + WEB AUDIO MIXER ---- */
function veEnsureAudioCtx() {
  if (!VE.audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    VE.audioCtx = new AC();
  }
  if (VE.audioCtx.state === 'suspended') VE.audioCtx.resume().catch(() => {});
  return VE.audioCtx;
}

function veStopAudioPlayback() {
  for (const src of VE.audioNodes) {
    try { src.stop(); } catch (_) {}
    try { src.disconnect(); } catch (_) {}
  }
  VE.audioNodes = [];
}

async function veScheduleAudioPlayback(startAt, destNode = null) {
  veStopAudioPlayback();
  const ctx = veEnsureAudioCtx();
  const target = destNode || ctx.destination;
  const now = ctx.currentTime;

  for (const a of VE.proj.audios) {
    if (a.muted || !a.blob) continue;
    const end = (a.start || 0) + (a.duration || 0);
    if (end <= startAt) continue;
    try {
      const buf = await a.blob.arrayBuffer();
      const decoded = await ctx.decodeAudioData(buf.slice(0));
      const src = ctx.createBufferSource();
      src.buffer = decoded;

      // Apply voice effects (Deep, Chipmunk, Echo, Radio)
      let tail = src;
      if (a.fx === 'deep') src.playbackRate.value = 0.78;
      else if (a.fx === 'chipmunk') src.playbackRate.value = 1.42;
      else if (a.fx === 'radio') {
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass'; bp.frequency.value = 1400; bp.Q.value = 1.6;
        tail.connect(bp); tail = bp;
      }

      const gain = ctx.createGain();
      const vol = a.volume ?? 1;
      const offset = Math.max(0, startAt - (a.start || 0));
      const delay = Math.max(0, (a.start || 0) - startAt);
      gain.gain.setValueAtTime(a.fadeIn ? 0.01 : vol, now + delay);
      if (a.fadeIn) gain.gain.linearRampToValueAtTime(vol, now + delay + 0.6);
      if (a.fadeOut && decoded.duration > 0.8) {
        const fadeAt = now + delay + Math.max(0.2, decoded.duration - offset - 0.6);
        gain.gain.setValueAtTime(vol, fadeAt);
        gain.gain.linearRampToValueAtTime(0.01, now + delay + Math.max(0.3, decoded.duration - offset));
      }
      tail.connect(gain);
      gain.connect(target);

      if (a.fx === 'echo') {
        const dly = ctx.createDelay(1.0);
        dly.delayTime.value = 0.24;
        const fb = ctx.createGain();
        fb.gain.value = 0.35;
        gain.connect(dly); dly.connect(fb); fb.connect(dly); dly.connect(target);
      }

      src.start(now + delay, offset);
      VE.audioNodes.push(src);
    } catch (_) {}
  }
}

function veTogglePlay() {
  if (VE.playing) { vePause(); return; }
  if (!VE.proj.clips.length && !VE.proj.audios.length) return toast('Add media first');
  const dur = veTotalDuration();
  if (VE.playhead >= dur - 0.05) VE.playhead = 0;
  VE.playing = true;
  VE.lastTs = performance.now();
  document.getElementById('vePlayBtn').textContent = '⏸';
  veScheduleAudioPlayback(VE.playhead);

  const tick = (now) => {
    if (!VE.playing) return;
    const dt = (now - VE.lastTs) / 1000;
    VE.lastTs = now;
    VE.playhead += dt;
    if (VE.playhead >= veTotalDuration()) {
      VE.playhead = veTotalDuration();
      veRenderFrame();
      vePause();
      return;
    }
    veRenderFrame();
    VE.rafId = requestAnimationFrame(tick);
  };
  VE.rafId = requestAnimationFrame(tick);
}

function vePause() {
  VE.playing = false;
  if (VE.rafId) { cancelAnimationFrame(VE.rafId); VE.rafId = null; }
  veStopAudioPlayback();
  const btn = document.getElementById('vePlayBtn');
  if (btn) btn.textContent = '▶';
}

/* ---- CLIP ACTIONS ---- */
function veGetSelectedClip() {
  if (VE.selected && VE.selected.kind === 'clip') {
    return VE.proj.clips.find((c) => c.id === VE.selected.id) || null;
  }
  return VE.proj.clips[0] || null;
}

function veSplitAtPlayhead() {
  const info = veGetActiveClipAt(VE.playhead);
  if (!info || info.localT < 0.25 || info.clipDur - info.localT < 0.25) {
    return toast('Move playhead inside a clip to split', 'error');
  }
  vePushUndo();
  const c = info.clip;
  const origDur = c.duration;
  const leftDur = info.localT * (c.speed || 1);
  const rightDur = Math.max(0.25, origDur - leftDur);
  c.duration = leftDur;
  const clone = {
    ...c,
    id: `c_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    duration: rightDur,
    startOffset: (c.startOffset || 0) + (c.type === 'video' ? leftDur : 0),
  };
  if (VE.mediaCache.has(c.id)) VE.mediaCache.set(clone.id, VE.mediaCache.get(c.id));
  VE.proj.clips.splice(info.index + 1, 0, clone);
  VE.selected = { kind: 'clip', id: clone.id };
  veRenderTimeline();
  veRenderFrame();
  toast('Clip split at playhead', 'success');
}

function veDuplicateSelected() {
  if (!VE.selected) return toast('Select a clip first');
  vePushUndo();
  if (VE.selected.kind === 'clip') {
    const idx = VE.proj.clips.findIndex((c) => c.id === VE.selected.id);
    if (idx < 0) return;
    const orig = VE.proj.clips[idx];
    const dup = { ...orig, id: `c_${Date.now()}` };
    if (VE.mediaCache.has(orig.id)) VE.mediaCache.set(dup.id, VE.mediaCache.get(orig.id));
    VE.proj.clips.splice(idx + 1, 0, dup);
    VE.selected = { kind: 'clip', id: dup.id };
  } else if (VE.selected.kind === 'overlay') {
    const orig = VE.proj.overlays.find((o) => o.id === VE.selected.id);
    if (!orig) return;
    const dup = { ...orig, id: `o_${Date.now()}`, start: orig.end, end: orig.end + (orig.end - orig.start) };
    VE.proj.overlays.push(dup);
    VE.selected = { kind: 'overlay', id: dup.id };
  }
  veRenderTimeline();
  veRenderFrame();
  toast('Duplicated');
}

function veDeleteSelected() {
  if (!VE.selected) return toast('Select an item to delete');
  vePushUndo();
  if (VE.selected.kind === 'clip') VE.proj.clips = VE.proj.clips.filter((c) => c.id !== VE.selected.id);
  if (VE.selected.kind === 'overlay') VE.proj.overlays = VE.proj.overlays.filter((o) => o.id !== VE.selected.id);
  if (VE.selected.kind === 'audio') VE.proj.audios = VE.proj.audios.filter((a) => a.id !== VE.selected.id);
  VE.selected = null;
  veRenderTimeline();
  veRenderFrame();
  toast('Deleted');
}

function veReplaceSelected() {
  if (!veGetSelectedClip()) return toast('Select a video/photo clip first');
  document.getElementById('veReplaceInput').click();
}
async function veOnReplacePicked(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  const c = veGetSelectedClip();
  if (!file || !c) return;
  vePushUndo();
  const isVid = (file.type || '').startsWith('video/');
  c.type = isVid ? 'video' : 'image';
  c.blob = file;
  c.name = file.name.replace(/\.[^.]+$/, '').slice(0, 28);
  VE.mediaCache.delete(c.id);
  const el = isVid ? await veLoadVideoEl(c.id, file) : await veLoadImageEl(c.id, file);
  c.thumbUrl = veMakeThumbDataUrl(el);
  if (isVid && isFinite(el.duration) && el.duration > 0.2) c.duration = el.duration;
  veRenderTimeline();
  veRenderFrame();
  toast('Clip replaced', 'success');
}

function veFreezeFrame() {
  const c = document.getElementById('veCanvas');
  if (!c || !VE.proj.clips.length) return toast('Add a clip first');
  c.toBlob(async (blob) => {
    if (!blob) return;
    vePushUndo();
    const id = `c_${Date.now()}`;
    const img = await veLoadImageEl(id, blob);
    VE.proj.clips.push({
      id, type: 'image', name: 'Freeze 3s', blob, thumbUrl: veMakeThumbDataUrl(img),
      duration: 3.0, startOffset: 0, speed: 1, ease: 'linear', reverse: false,
      animation: 'none', transition: 'cut', rotate: 0, flipH: false, flipV: false,
      opacity: 1, mask: 'none', cropScale: 1, cropX: 0, cropY: 0, muted: false,
    });
    VE.selected = { kind: 'clip', id };
    veRenderTimeline();
    veRenderFrame();
    toast('Freeze frame added (3s)', 'success');
  }, 'image/png');
}

function veCaptureFrame() {
  const c = document.getElementById('veCanvas');
  if (!c) return;
  const a = document.createElement('a');
  a.href = c.toDataURL('image/png');
  a.download = `kaushik-frame-${Date.now()}.png`;
  a.click();
  toast('Frame captured as PNG', 'success');
}

function veToggleReverse() {
  const c = veGetSelectedClip();
  if (!c) return toast('Select a clip first');
  vePushUndo();
  c.reverse = !c.reverse;
  toast(`Reverse: ${c.reverse ? 'ON' : 'OFF'}`);
  veRenderFrame();
}

/* ---- PIP, STICKERS, TEXT, AUDIO ---- */
async function veOnPipPicked(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  vePushUndo();
  const id = `o_${Date.now()}`;
  const isVid = (file.type || '').startsWith('video/');
  if (isVid) await veLoadVideoEl(id, file); else await veLoadImageEl(id, file);
  VE.proj.overlays.push({
    id, type: 'pip', blob: file, mediaType: isVid ? 'video' : 'image',
    start: VE.playhead, end: Math.min(veTotalDuration(), VE.playhead + 4),
    x: 0.72, y: 0.25, scale: 1, opacity: 1, animation: 'pop',
  });
  VE.selected = { kind: 'overlay', id };
  veRenderTimeline(); veRenderFrame();
  toast('PIP overlay added', 'success');
}

function veAddEmojiSticker(emoji) {
  vePushUndo();
  const id = `o_${Date.now()}`;
  VE.proj.overlays.push({
    id, type: 'sticker', text: emoji,
    start: VE.playhead, end: Math.max(VE.playhead + 3, Math.min(veTotalDuration(), VE.playhead + 4)),
    x: 0.5, y: 0.45, scale: 1, opacity: 1, animation: 'pop',
  });
  VE.selected = { kind: 'overlay', id };
  veRenderTimeline(); veRenderFrame();
}

async function veOnStickerImagePicked(inp) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  vePushUndo();
  const id = `o_${Date.now()}`;
  await veLoadImageEl(id, file);
  VE.proj.overlays.push({
    id, type: 'sticker', blob: file, mediaType: 'image',
    start: VE.playhead, end: Math.max(VE.playhead + 3, Math.min(veTotalDuration(), VE.playhead + 4)),
    x: 0.5, y: 0.45, scale: 1, opacity: 1, animation: 'pop',
  });
  VE.selected = { kind: 'overlay', id };
  veRenderTimeline(); veRenderFrame();
  toast('PNG Sticker added', 'success');
}

async function veOnAudioFilePicked(inp, type) {
  const file = inp.files && inp.files[0];
  inp.value = '';
  if (!file) return;
  const dur = await _probeBlobDuration(file) || 5.0;
  vePushUndo();
  const id = `a_${Date.now()}`;
  VE.proj.audios.push({
    id, type, name: file.name.replace(/\.[^.]+$/, '').slice(0, 22),
    blob: file, duration: dur, start: VE.playhead, volume: 1, muted: false, fadeIn: false, fadeOut: false, fx: 'normal',
  });
  VE.selected = { kind: 'audio', id };
  veRenderTimeline();
  toast(`Added ${type}: ${file.name}`, 'success');
}

function veAddBuiltInSfx(kind) {
  const ctx = veEnsureAudioCtx();
  const sr = 24000;
  const len = kind === 'boom' ? 0.9 : (kind === 'riser' ? 1.2 : 0.45);
  const samples = Math.floor(sr * len);
  const buf = new Int16Array(samples);
  for (let i = 0; i < samples; i++) {
    const t = i / sr;
    const env = kind === 'riser' ? (t / len) : Math.exp(-t * 5.5);
    let s = 0;
    if (kind === 'pop') s = Math.sin(2 * Math.PI * (650 - t * 900) * t);
    else if (kind === 'ding') s = Math.sin(2 * Math.PI * 1046 * t) + 0.5 * Math.sin(2 * Math.PI * 1568 * t);
    else if (kind === 'boom') s = Math.sin(2 * Math.PI * (120 - t * 75) * t);
    else if (kind === 'whoosh') s = (Math.random() * 2 - 1) * Math.sin(Math.PI * t / len);
    else s = Math.sin(2 * Math.PI * (200 + t * 1400) * t);
    buf[i] = Math.max(-32767, Math.min(32767, Math.round(s * env * 18000)));
  }
  const wav = veEncodePcmWav(buf, sr);
  const id = `a_${Date.now()}`;
  vePushUndo();
  VE.proj.audios.push({
    id, type: 'sfx', name: `SFX: ${kind}`, blob: wav, duration: len,
    start: VE.playhead, volume: 0.9, muted: false, fadeIn: false, fadeOut: false, fx: 'normal',
  });
  veRenderTimeline();
  toast(`Added SFX: ${kind}`, 'success');
}

function veEncodePcmWav(samples, sr) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); writeStr(8, 'WAVE');
  writeStr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, sr, true); view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) view.setInt16(44 + i * 2, samples[i], true);
  return new Blob([buffer], { type: 'audio/wav' });
}

async function veToggleMicRecord() {
  if (VE.micRecording && VE.micRec) {
    VE.micRec.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    VE.micChunks = [];
    VE.micRec = new MediaRecorder(stream);
    VE.micRecording = true;
    const startAt = VE.playhead;
    VE.micRec.ondataavailable = (e) => { if (e.data.size > 0) VE.micChunks.push(e.data); };
    VE.micRec.onstop = async () => {
      stream.getTracks().forEach((tr) => tr.stop());
      VE.micRecording = false;
      const blob = new Blob(VE.micChunks, { type: 'audio/webm' });
      const dur = await _probeBlobDuration(blob) || 3.0;
      vePushUndo();
      VE.proj.audios.push({
        id: `a_${Date.now()}`, type: 'voice', name: 'Mic Voiceover',
        blob, duration: dur, start: startAt, volume: 1, muted: false, fadeIn: false, fadeOut: false, fx: 'normal',
      });
      veRenderTimeline();
      toast('Mic voiceover added to timeline', 'success');
      if (VE.activeTool === 'audio') veOpenTool('audio');
    };
    VE.micRec.start();
    toast('Recording voiceover... tap Record again to stop');
    if (VE.activeTool === 'audio') veOpenTool('audio');
  } catch (_) {
    toast('Microphone permission denied', 'error');
  }
}

async function veAddAiSpeechFromInput() {
  const txt = (document.getElementById('veAiSpeechText').value || '').trim();
  if (!txt) return toast('Enter text to speak', 'error');
  toast('Generating AI voiceover for timeline...');
  const clip = await generateVoiceover(txt, txt.slice(0, 26), { skipPlayer: true });
  if (!clip) return;
  vePushUndo();
  VE.proj.audios.push({
    id: `a_${Date.now()}`, type: 'ai', name: `${clip.voiceName}`,
    blob: clip.audioBlob, duration: clip.duration || 3.0, start: VE.playhead,
    volume: 1, muted: false, fadeIn: false, fadeOut: false, fx: 'normal',
  });
  veRenderTimeline();
  toast(`Added ${clip.voiceName} speech to timeline`, 'success');
}

/* ---- CONTEXTUAL BOTTOM TOOL DRAWER ---- */
function veCloseTool() {
  VE.activeTool = '';
  document.getElementById('veToolDrawer').style.display = 'none';
  document.querySelectorAll('.ve-tbtn').forEach((b) => b.classList.remove('active'));
}

function veOpenTool(name) {
  VE.activeTool = name;
  const d = document.getElementById('veToolDrawer');
  d.style.display = 'block';
  const c = veGetSelectedClip();
  const ov = VE.selected && VE.selected.kind === 'overlay' ? VE.proj.overlays.find((o) => o.id === VE.selected.id) : null;
  const au = VE.selected && VE.selected.kind === 'audio' ? VE.proj.audios.find((a) => a.id === VE.selected.id) : VE.proj.audios[0];

  const head = (title) => `<h4><span>${title}</span><button class="icon-btn" style="width:24px;height:24px;font-size:13px;" onclick="veCloseTool()">✕</button></h4>`;

  if (name === 'canvas') {
    d.innerHTML = head('Canvas Ratio, Zoom & Background') +
      `<div class="chip-row">${Object.keys(VE_ASPECTS).map((a) => `<button class="chip ${VE.proj.aspect === a ? 'active' : ''}" onclick="vePushUndo();VE.proj.aspect='${a}';veEnsureCanvasSize();veRenderFrame();veOpenTool('canvas')">${a.toUpperCase()}</button>`).join('')}</div>` +
      `<div class="grid-2" style="gap:10px;align-items:center;">
        <div class="slider-field"><div class="slider-top"><span>Zoom</span><strong>${VE.proj.zoom.toFixed(2)}x</strong></div><input class="m3-range" type="range" min="0.5" max="3" step="0.05" value="${VE.proj.zoom}" oninput="VE.proj.zoom=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="row-wrap">
          <button class="chip ${VE.proj.bgMode === 'blur' ? 'active' : ''}" onclick="VE.proj.bgMode='blur';veRenderFrame();veOpenTool('canvas')">Blur BG</button>
          <button class="chip ${VE.proj.bgMode === 'solid' ? 'active' : ''}" onclick="VE.proj.bgMode='solid';veRenderFrame();veOpenTool('canvas')">Solid</button>
          <input type="color" value="${VE.proj.bgColor}" oninput="VE.proj.bgMode='solid';VE.proj.bgColor=this.value;veRenderFrame()" />
          <button class="chip ${VE.proj.bgMode === 'gradient' ? 'active' : ''}" onclick="VE.proj.bgMode='gradient';VE.proj.bgGradIdx=(VE.proj.bgGradIdx+1)%${VE_GRADIENTS.length};veRenderFrame();veOpenTool('canvas')">Gradient</button>
        </div>
      </div>`;
  } else if (name === 'pip') {
    d.innerHTML = head('Picture-in-Picture Overlay') +
      `<button class="btn btn-primary btn-xs" onclick="document.getElementById('vePipInput').click()">+ Upload PIP Photo / Video</button>`;
  } else if (name === 'sticker') {
    d.innerHTML = head('Stickers & Emoji') +
      `<div class="row-wrap" style="margin-bottom:8px;"><button class="btn btn-outline btn-xs" onclick="document.getElementById('veStickerFileInput').click()">+ Upload PNG</button></div>` +
      `<div class="row-wrap">${VE_STICKERS.map((s) => `<button class="chip" style="font-size:18px;padding:4px 8px;" onclick="veAddEmojiSticker('${s}')">${s}</button>`).join('')}</div>`;
  } else if (name === 'text') {
    const txt = ov && ov.type === 'text' ? ov.text : 'Apna Caption Yahan';
    const col = ov && ov.color ? ov.color : '#FFFFFF';
    const anim = ov && ov.animation ? ov.animation : 'pop';
    d.innerHTML = head('Text / Captions (Hindi, Hinglish, English)') +
      `<div class="grid-2" style="gap:8px;margin-bottom:8px;">
        <input id="veTextVal" class="input" style="padding:7px 9px;font-size:13px;" value="${esc(txt)}" />
        <div class="row-wrap">
          <input id="veTextColor" type="color" value="${col}" title="Text color" />
          <select id="veTextAnim" class="select" style="flex:1;padding:6px 8px;font-size:12px;">
            ${['pop', 'fade', 'slide_up', 'slide_left', 'typewriter', 'none'].map((a) => `<option value="${a}" ${a === anim ? 'selected' : ''}>${a}</option>`).join('')}
          </select>
        </div>
      </div>
      <div class="row-wrap">
        <button class="btn btn-primary btn-xs" onclick="veSaveTextOverlay(true)">+ Add Text</button>
        ${ov && ov.type === 'text' ? `<button class="btn btn-tonal btn-xs" onclick="veSaveTextOverlay(false)">Update Selected</button>` : ''}
        <select id="veTextBg" class="select" style="width:auto;padding:5px 8px;font-size:11.5px;">
          <option value="#111111CC">Dark Box</option><option value="#1A73E8DD">Blue Box</option><option value="transparent">No Box</option>
        </select>
      </div>`;
  } else if (name === 'filter') {
    const f = VE.proj.filter;
    d.innerHTML = head('Filters & Adjustments') +
      `<div class="chip-row">${Object.keys(VE_FILTER_PRESETS).map((k) => `<button class="chip" onclick="vePushUndo();VE.proj.filter={...VE_FILTER_PRESETS['${k}']};veRenderFrame();veOpenTool('filter')">${k}</button>`).join('')}</div>` +
      `<div class="grid-3" style="gap:8px;">
        <div class="slider-field"><div class="slider-top"><span>Bright</span></div><input class="m3-range" type="range" min="0.4" max="1.6" step="0.05" value="${f.brightness}" oninput="VE.proj.filter.brightness=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Contrast</span></div><input class="m3-range" type="range" min="0.5" max="1.8" step="0.05" value="${f.contrast}" oninput="VE.proj.filter.contrast=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Saturate</span></div><input class="m3-range" type="range" min="0" max="2" step="0.05" value="${f.saturation}" oninput="VE.proj.filter.saturation=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Blur</span></div><input class="m3-range" type="range" min="0" max="12" step="0.5" value="${f.blur}" oninput="VE.proj.filter.blur=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>B&amp;W</span></div><input class="m3-range" type="range" min="0" max="1" step="0.1" value="${f.grayscale}" oninput="VE.proj.filter.grayscale=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Sepia</span></div><input class="m3-range" type="range" min="0" max="1" step="0.1" value="${f.sepia}" oninput="VE.proj.filter.sepia=parseFloat(this.value);veRenderFrame()" /></div>
      </div>`;
  } else if (name === 'effect') {
    d.innerHTML = head('Visual Effects') +
      `<div class="chip-row">${['none', 'vignette', 'flash', 'shake', 'zoom_pulse'].map((ef) => `<button class="chip ${VE.proj.effect === ef ? 'active' : ''}" onclick="vePushUndo();VE.proj.effect='${ef}';veRenderFrame();veOpenTool('effect')">${ef}</button>`).join('')}</div>`;
  } else if (name === 'animate' && c) {
    d.innerHTML = head('Clip Animation') +
      `<div class="chip-row">${['none', 'zoom_in', 'zoom_out', 'pan_left', 'pan_right', 'fade_in', 'fade_out'].map((a) => `<button class="chip ${c.animation === a ? 'active' : ''}" onclick="vePushUndo();veGetSelectedClip().animation='${a}';veRenderFrame();veOpenTool('animate')">${a}</button>`).join('')}</div>`;
  } else if (name === 'transition' && c) {
    d.innerHTML = head('Clip Transition') +
      `<div class="chip-row">${['cut', 'crossfade', 'slide'].map((tr) => `<button class="chip ${c.transition === tr ? 'active' : ''}" onclick="vePushUndo();veGetSelectedClip().transition='${tr}';veRenderFrame();veOpenTool('transition')">${tr}</button>`).join('')}</div>`;
  } else if (name === 'duration' && c) {
    d.innerHTML = head('Clip Duration') +
      `<div class="slider-field"><div class="slider-top"><span>Duration</span><strong>${c.duration.toFixed(1)}s</strong></div><input class="m3-range" type="range" min="0.5" max="15" step="0.5" value="${c.duration}" oninput="veGetSelectedClip().duration=parseFloat(this.value);veRenderTimeline();veRenderFrame()" /></div>`;
  } else if (name === 'crop' && c) {
    d.innerHTML = head('Crop & Position') +
      `<div class="grid-3" style="gap:8px;">
        <div class="slider-field"><div class="slider-top"><span>Scale</span></div><input class="m3-range" type="range" min="0.6" max="2.5" step="0.05" value="${c.cropScale || 1}" oninput="veGetSelectedClip().cropScale=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Offset X</span></div><input class="m3-range" type="range" min="-250" max="250" step="5" value="${c.cropX || 0}" oninput="veGetSelectedClip().cropX=parseFloat(this.value);veRenderFrame()" /></div>
        <div class="slider-field"><div class="slider-top"><span>Offset Y</span></div><input class="m3-range" type="range" min="-250" max="250" step="5" value="${c.cropY || 0}" oninput="veGetSelectedClip().cropY=parseFloat(this.value);veRenderFrame()" /></div>
      </div>`;
  } else if (name === 'transform' && c) {
    d.innerHTML = head('Rotate & Flip') +
      `<div class="row-wrap">
        <button class="btn btn-outline btn-xs" onclick="vePushUndo();const x=veGetSelectedClip();x.rotate=((x.rotate||0)+90)%360;veRenderFrame()">↻ Rotate 90°</button>
        <button class="btn btn-outline btn-xs" onclick="vePushUndo();const x=veGetSelectedClip();x.flipH=!x.flipH;veRenderFrame()">⇄ Flip H</button>
        <button class="btn btn-outline btn-xs" onclick="vePushUndo();const x=veGetSelectedClip();x.flipV=!x.flipV;veRenderFrame()">⇅ Flip V</button>
      </div>`;
  } else if (name === 'opacity' && c) {
    d.innerHTML = head('Clip Opacity') +
      `<input class="m3-range" type="range" min="0.1" max="1" step="0.05" value="${c.opacity ?? 1}" oninput="veGetSelectedClip().opacity=parseFloat(this.value);veRenderFrame()" />`;
  } else if (name === 'mask' && c) {
    d.innerHTML = head('Clip Mask') +
      `<div class="chip-row">${['none', 'circle', 'rounded', 'split'].map((m) => `<button class="chip ${c.mask === m ? 'active' : ''}" onclick="vePushUndo();veGetSelectedClip().mask='${m}';veRenderFrame();veOpenTool('mask')">${m}</button>`).join('')}</div>`;
  } else if (name === 'speed' && c) {
    d.innerHTML = head('Speed & Curve') +
      `<div class="grid-2" style="gap:8px;align-items:center;">
        <div class="slider-field"><div class="slider-top"><span>Speed</span><strong>${(c.speed || 1).toFixed(2)}x</strong></div><input class="m3-range" type="range" min="0.5" max="2.0" step="0.1" value="${c.speed || 1}" oninput="veGetSelectedClip().speed=parseFloat(this.value);veRenderTimeline();veRenderFrame()" /></div>
        <select class="select" style="padding:6px 8px;font-size:12px;" onchange="veGetSelectedClip().ease=this.value">
          ${['linear', 'ease_in', 'ease_out', 'ease_in_out'].map((e) => `<option value="${e}" ${c.ease === e ? 'selected' : ''}>${e}</option>`).join('')}
        </select>
      </div>`;
  } else if (name === 'audio') {
    d.innerHTML = head('Audio, SFX, Record & AI Speech') +
      `<div class="row-wrap" style="margin-bottom:8px;">
        <button class="btn btn-outline btn-xs" onclick="document.getElementById('veMusicInput').click()">🎵 Music</button>
        <button class="btn btn-outline btn-xs" onclick="document.getElementById('veSfxInput').click()">💥 Upload SFX</button>
        <button class="btn ${VE.micRecording ? 'btn-danger-outline' : 'btn-outline'} btn-xs" onclick="veToggleMicRecord()">${VE.micRecording ? '■ Stop Rec' : '🎤 Record'}</button>
        ${['pop', 'ding', 'whoosh', 'boom', 'riser'].map((s) => `<button class="chip" style="padding:3px 8px;font-size:11px;" onclick="veAddBuiltInSfx('${s}')">${s}</button>`).join('')}
      </div>
      <div class="row-wrap" style="margin-bottom:8px;flex-wrap:nowrap;">
        <input id="veAiSpeechText" class="input" style="flex:1;padding:6px 9px;font-size:12px;" placeholder="1-click AI voiceover straight onto timeline..." />
        <button class="btn btn-primary btn-xs" onclick="veAddAiSpeechFromInput()">AI Speech</button>
      </div>
      ${au ? `<div class="grid-3" style="gap:8px;align-items:center;">
        <div class="slider-field"><div class="slider-top"><span>Volume</span></div><input class="m3-range" type="range" min="0" max="1.5" step="0.05" value="${au.volume ?? 1}" oninput="VE.proj.audios.find(x=>x.id==='${au.id}').volume=parseFloat(this.value)" /></div>
        <select class="select" style="padding:5px 7px;font-size:11.5px;" onchange="VE.proj.audios.find(x=>x.id==='${au.id}').fx=this.value">
          ${['normal', 'deep', 'chipmunk', 'echo', 'radio'].map((fx) => `<option value="${fx}" ${au.fx === fx ? 'selected' : ''}>Voice: ${fx}</option>`).join('')}
        </select>
        <div class="row-wrap">
          <label style="font-size:11px;"><input type="checkbox" ${au.muted ? 'checked' : ''} onchange="VE.proj.audios.find(x=>x.id==='${au.id}').muted=this.checked;veRenderTimeline()" /> Mute</label>
          <label style="font-size:11px;"><input type="checkbox" ${au.fadeIn ? 'checked' : ''} onchange="VE.proj.audios.find(x=>x.id==='${au.id}').fadeIn=this.checked" /> Fade In</label>
          <label style="font-size:11px;"><input type="checkbox" ${au.fadeOut ? 'checked' : ''} onchange="VE.proj.audios.find(x=>x.id==='${au.id}').fadeOut=this.checked" /> Fade Out</label>
        </div>
      </div>` : `<div style="font-size:11.5px;color:var(--text-muted);">Add Music, SFX, Record, or AI Speech to adjust volume, fades &amp; voice FX.</div>`}`;
  } else {
    d.innerHTML = head('Select a clip') + `<div style="font-size:12px;color:var(--text-muted);">Add a photo or video first to use this tool.</div>`;
  }
}

function veSaveTextOverlay(isNew) {
  const txt = (document.getElementById('veTextVal').value || '').trim();
  if (!txt) return;
  const color = document.getElementById('veTextColor').value || '#FFFFFF';
  const animation = document.getElementById('veTextAnim').value || 'pop';
  const bg = document.getElementById('veTextBg').value || '#111111CC';
  vePushUndo();
  if (!isNew && VE.selected && VE.selected.kind === 'overlay') {
    const ov = VE.proj.overlays.find((o) => o.id === VE.selected.id);
    if (ov) Object.assign(ov, { text: txt, color, animation, bg });
  } else {
    const id = `o_${Date.now()}`;
    VE.proj.overlays.push({
      id, type: 'text', text: txt, color, animation, bg, outline: true,
      start: VE.playhead, end: Math.max(VE.playhead + 3, Math.min(veTotalDuration(), VE.playhead + 4)),
      x: 0.5, y: 0.78, scale: 1, opacity: 1,
    });
    VE.selected = { kind: 'overlay', id };
  }
  veRenderTimeline(); veRenderFrame();
  toast(isNew ? 'Text caption added' : 'Text updated', 'success');
}

/* ---- AI MAGIC EDIT COPILOT ---- */
function veRunAiPreset(preset) {
  document.getElementById('veAiPromptInput').value = preset;
  veRunAiMagic(preset);
}

async function veRunAiMagic(presetArg = '') {
  const btn = document.getElementById('veAiApplyBtn');
  const instruction = (document.getElementById('veAiPromptInput').value || presetArg || 'Viral Shorts Auto-Edit').trim();
  const scriptText = (document.getElementById('veAiScriptInput').value || document.getElementById('voiceScriptInput').value || '').trim();
  btn.disabled = true;
  btn.textContent = '...';
  toast('✨ Creating AI edit plan...');
  try {
    const r = await apiFetch('/api/editor/ai-plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        clips: VE.proj.clips.map((c) => ({ type: c.type, duration: c.duration, name: c.name })),
        total_duration: veTotalDuration(),
        audio_duration: VE.proj.audios.reduce((acc, a) => Math.max(acc, (a.start || 0) + (a.duration || 0)), 0),
        script_text: scriptText,
        aspect_ratio: VE.proj.aspect,
        preset: presetArg,
        instruction,
        model: STATE.settings.model || 'auto',
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || 'AI edit failed');
    veApplyAiPlan(d.plan);
    toast(d.plan.summary || 'AI Magic Edit applied!', 'success');
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Apply AI';
  }
}

function veApplyAiPlan(plan) {
  if (!plan) return;
  vePushUndo();
  if (plan.aspect_ratio && VE_ASPECTS[plan.aspect_ratio]) {
    VE.proj.aspect = plan.aspect_ratio;
  }
  if (plan.filter && typeof plan.filter === 'object') {
    const base = VE_FILTER_PRESETS[plan.filter.preset] || VE_FILTER_PRESETS.none;
    VE.proj.filter = {
      brightness: plan.filter.brightness ?? base.brightness,
      contrast: plan.filter.contrast ?? base.contrast,
      saturation: plan.filter.saturation ?? base.saturation,
      blur: plan.filter.blur ?? 0,
      grayscale: plan.filter.grayscale ?? base.grayscale,
      sepia: plan.filter.sepia ?? base.sepia,
    };
  }
  if (plan.effect) VE.proj.effect = plan.effect;
  if (Array.isArray(plan.clip_updates)) {
    for (const u of plan.clip_updates) {
      const c = VE.proj.clips[u.index];
      if (!c) continue;
      if (u.animation) c.animation = u.animation;
      if (u.transition) c.transition = u.transition;
      if (u.duration && c.type === 'image') c.duration = Math.max(0.8, Number(u.duration));
    }
  }
  if (Array.isArray(plan.captions) && plan.captions.length) {
    VE.proj.overlays = VE.proj.overlays.filter((o) => o.type !== 'text');
    for (const cap of plan.captions) {
      if (!cap || !cap.text) continue;
      VE.proj.overlays.push({
        id: `o_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
        type: 'text',
        text: String(cap.text),
        start: Math.max(0, Number(cap.start) || 0),
        end: Math.max(0.5, Number(cap.end) || 2.5),
        animation: cap.animation || 'pop',
        color: cap.color || '#FFFFFF',
        bg: cap.bg || '#111111CC',
        outline: true,
        x: 0.5,
        y: Number(cap.y) || 0.78,
        scale: 1,
        opacity: 1,
      });
    }
  }
  veEnsureCanvasSize();
  veRenderTimeline();
  veRenderFrame();
}

/* ---- CLIENT-SIDE EXPORT (MEDIA RECORDER) ---- */
function veOpenExportModal() {
  if (!VE.proj.clips.length) return toast('Add at least one photo or video clip to export', 'error');
  document.getElementById('veExportProgressWrap').style.display = 'none';
  document.getElementById('veStartExportBtn').disabled = false;
  document.getElementById('veExportModal').classList.add('open');
}
function veCloseExportModal() {
  if (VE.exporting) return;
  document.getElementById('veExportModal').classList.remove('open');
}

async function veStartExport() {
  if (VE.exporting) return;
  if (!window.MediaRecorder) return toast('MediaRecorder not supported in this browser', 'error');
  vePause();
  VE.exporting = true;
  const btn = document.getElementById('veStartExportBtn');
  const pw = document.getElementById('veExportProgressWrap');
  const st = document.getElementById('veExportStatus');
  const fill = document.getElementById('veExportFill');
  btn.disabled = true; pw.style.display = 'block';

  try {
    const c = document.getElementById('veCanvas');
    const fps = 30;
    const stream = c.captureStream(fps);
    const ctx = veEnsureAudioCtx();
    const dest = ctx.createMediaStreamDestination();
    dest.stream.getAudioTracks().forEach((tr) => stream.addTrack(tr));

    const mimeChoices = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus', 'video/webm', 'video/mp4'];
    const mimeType = mimeChoices.find((m) => MediaRecorder.isTypeSupported(m)) || '';
    const rec = new MediaRecorder(stream, mimeType ? { mimeType, videoBitsPerSecond: document.getElementById('veExportRes').value === '1080' ? 6000000 : 3500000 } : undefined);
    const chunks = [];
    rec.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };

    const totalDur = veTotalDuration();
    VE.playhead = 0;
    await veScheduleAudioPlayback(0, dest);
    rec.start();

    await new Promise((resolve) => {
      const t0 = performance.now();
      const step = (now) => {
        const elapsed = (now - t0) / 1000;
        VE.playhead = Math.min(totalDur, elapsed);
        veRenderFrame();
        const pct = Math.min(100, Math.round((elapsed / totalDur) * 100));
        st.textContent = `Exporting... ${pct}% (${VE.playhead.toFixed(1)}s / ${totalDur.toFixed(1)}s)`;
        fill.style.width = `${pct}%`;
        if (elapsed >= totalDur) {
          resolve();
          return;
        }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });

    const outBlob = await new Promise((resolve) => {
      rec.onstop = () => resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
      rec.stop();
    });
    veStopAudioPlayback();

    const ext = (mimeType || '').includes('mp4') ? 'mp4' : 'webm';
    const url = URL.createObjectURL(outBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(VE.proj.title || 'kaushik-video').replace(/[^a-z0-9_-]+/gi, '_')}.${ext}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast('Video exported!', 'success');
  } catch (e) {
    toast('Export failed: ' + e.message, 'error');
  } finally {
    VE.exporting = false;
    btn.disabled = false;
    veCloseExportModal();
  }
}

/* ---- CANVAS PINCH-TO-ZOOM & DRAG PAN ---- */
document.addEventListener('DOMContentLoaded', () => {
  const c = document.getElementById('veCanvas');
  if (!c) return;
  c.addEventListener('pointerdown', (e) => {
    VE.draggingCanvas = true;
    VE.dragX0 = e.clientX; VE.dragY0 = e.clientY;
    VE.panX0 = VE.proj.panX || 0; VE.panY0 = VE.proj.panY || 0;
  });
  window.addEventListener('pointermove', (e) => {
    if (!VE.draggingCanvas) return;
    VE.proj.panX = VE.panX0 + (e.clientX - VE.dragX0);
    VE.proj.panY = VE.panY0 + (e.clientY - VE.dragY0);
    veRenderFrame();
  });
  window.addEventListener('pointerup', () => { VE.draggingCanvas = false; });

  c.addEventListener('touchstart', (e) => {
    if (e.touches.length === 2) {
      VE.draggingCanvas = false;
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      VE.pinchDist0 = Math.hypot(dx, dy);
      VE.pinchZoom0 = VE.proj.zoom || 1;
    }
  }, { passive: true });
  c.addEventListener('touchmove', (e) => {
    if (e.touches.length === 2 && VE.pinchDist0 > 10) {
      const dx = e.touches[0].clientX - e.touches[1].clientX;
      const dy = e.touches[0].clientY - e.touches[1].clientY;
      VE.proj.zoom = Math.max(0.5, Math.min(3.0, VE.pinchZoom0 * (Math.hypot(dx, dy) / VE.pinchDist0)));
      veRenderFrame();
    }
  }, { passive: true });
  veRenderFrame();
});
