import { fittedSize, sizeText, messageText, viewerSize, comparisonGeometry } from './image-utils.mjs?v=0.2.1';

const $ = id => document.getElementById(id);
const state = { source: null, result: null, busy: false, scale: 4, creativity: 4,
  compare: true, split: 50, view: 'fill', center: [.5, .5], size: [0, 0],
  clock: null, started: 0, processing: false, phase: -1 };
const asset = '/studio-assets/examples/';
const examples = [
  { slug: 'apple-blossoms', name: 'Botanical print', scale: 4, size: [244, 206] },
  { slug: 'tokyo-at-night', name: 'Tokyo at night', scale: 4, size: [384, 288] },
  { slug: 'soft-portrait', name: 'Soft portrait', scale: 2, size: [320, 420] },
  { slug: 'manhattan-1932', name: 'Manhattan, 1932', scale: 2, size: [480, 320] },
  { slug: 'restore-jpeg', name: 'JPEG repair', scale: 1, size: [512, 512] },
];
const phaseLabels = { submitted: 'Submitting request…', queued: 'Waiting in queue…',
  preparing: 'Preparing image…', waiting_gpu: 'Waiting for GPU…',
  processing: 'Enhancing image…', finalizing: 'Preparing PNG files…', loading: 'Opening result…', ready: 'Image ready.' };
const phaseNumbers = { submitted: 0, queued: 0, preparing: 1, waiting_gpu: 2, processing: 3, finalizing: 4, loading: 4, ready: 5 };
const phaseButtons = ['Submitting…', 'Preparing…', 'Waiting…', 'Enhancing…', 'Finishing…'];

function elapsedText() { return `${Math.floor((performance.now() - state.started) / 1000)}s elapsed`; }
function resetProgress() {
  state.phase = -1; state.processing = false;
  $('processing').hidden = true; $('elapsed').textContent = '';
}
function progress(phase, failed = false, detail = null) {
  const index = phaseNumbers[phase] ?? state.phase;
  if (index < state.phase) return;
  state.phase = index;
  const label = failed ? 'Processing stopped.' : (detail || phaseLabels[phase]);
  $('processing').hidden = false;
  $('processing-label').textContent = label;
  $('processing-elapsed').textContent = elapsedText();
  document.querySelectorAll('.processing-steps li').forEach((step, i) => {
    const value = i < index || index === 5 && !failed ? 'done' : i === index ? (failed ? 'failed' : 'active') : 'pending';
    step.dataset.state = value;
    step.setAttribute('aria-label', `${step.textContent.trim()}: ${value === 'done' ? 'complete' : value}`);
    if (i === index) step.setAttribute('aria-current', 'step'); else step.removeAttribute('aria-current');
  });
  if (!failed && index < 5) $('run').textContent = phase === 'queued' ? 'Waiting…' : phaseButtons[index];
  if (!failed) status(label);
  $('framing-hint').hidden = true;
}

function status(text = '', error = false) {
  $('status').textContent = text;
  $('status').setAttribute('role', error ? 'alert' : 'status');
  $('feedback').dataset.error = String(error);
  $('feedback').hidden = !text;
}
function busy(on) {
  state.busy = on;
  for (const id of ['run', 'upload', 'clear', 'empty-upload', 'scales', 'creativity', 'reset-creativity']) $(id).disabled = on;
  document.querySelectorAll('[data-open-examples],.example').forEach(button => button.disabled = on);
  $('activity').hidden = !on || state.processing;
  $('feedback').classList.toggle('is-processing', on && state.processing);
  $('run').setAttribute('aria-busy', String(on));
  if (on) {
    state.started = performance.now();
    $('elapsed').textContent = '';
    clearInterval(state.clock);
    state.clock = setInterval(() => {
      $('elapsed').textContent = elapsedText();
      if (state.processing) $('processing-elapsed').textContent = elapsedText();
    }, 1000);
  } else {
    clearInterval(state.clock); state.clock = null;
    $('elapsed').textContent = state.phase >= 0 ? elapsedText() : '';
  }
}
function fit() {
  if (!state.size[0]) return;
  const view = $('scroller'), frame = $('frame');
  const [width, height] = viewerSize(state.size, [view.clientWidth, view.clientHeight], state.view);
  frame.style.width = `${width}px`; frame.style.height = `${height}px`;
  view.scrollLeft = frame.offsetLeft + width * state.center[0] - view.clientWidth / 2;
  view.scrollTop = frame.offsetTop + height * state.center[1] - view.clientHeight / 2;
  positionComparison();
  $('framing-hint').hidden = state.view !== 'fill' || state.processing || !state.source;
}
function setView(mode) {
  state.view = mode;
  $('scroller').dataset.mode = mode;
  for (const id of ['fill', 'fit', 'actual']) $(id).setAttribute('aria-pressed', String(id === mode));
  fit();
}
function positionComparison() {
  if (!state.size[0]) return;
  const bounds = $('scroller').getBoundingClientRect();
  const view = { left: bounds.left, top: bounds.top, width: $('scroller').clientWidth, height: $('scroller').clientHeight };
  const rect = comparisonGeometry($('frame').getBoundingClientRect(), view, state.split);
  const overlay = $('comparison-overlay');
  for (const key of ['left', 'top', 'width', 'height']) overlay.style[key] = `${rect[key]}px`;
  overlay.style.setProperty('--split', `${state.split}%`);
  $('before-layer').style.clipPath = state.result && state.compare ? `inset(0 ${100 - rect.clip}% 0 0)` : 'none';
}
function comparison() {
  const paired = !!state.result && state.compare;
  $('after').hidden = !state.result;
  $('before-layer').hidden = !!state.result && !paired;
  $('comparison-overlay').hidden = !paired;
  $('comparison').value = state.split;
  for (const id of ['divider', 'original-label', 'enhanced-label']) $(id).hidden = !paired;
  $('compare').disabled = !state.result;
  $('compare').setAttribute('aria-pressed', String(paired));
  $('comparison').setAttribute('aria-valuetext', `${Math.round(state.split)}% original, ${100 - Math.round(state.split)}% enhanced`);
  $('original-label').title = state.result?.scale === 1 ? 'Input image' : 'Input enlarged using bicubic interpolation';
  $('before').alt = !state.result || state.result.scale === 1 ? 'Original image' : 'Original image enlarged for comparison';
  $('enhanced-label').textContent = state.result ? `Enhanced ×${state.result.scale}` : 'Enhanced';
  positionComparison();
}
function settings() {
  $('creativity-value').textContent = state.creativity;
  $('creativity-output').textContent = state.creativity;
  $('creativity').value = state.creativity;
  document.querySelectorAll('input[name=scale]').forEach(input => input.checked = Number(input.value) === state.scale);
  const changed = state.result && (state.result.scale !== state.scale || state.result.creativity !== state.creativity);
  if (!state.processing) $('run').textContent = state.scale === 1 ? 'Enhance' : `Upscale ×${state.scale}`;
  if (!state.source) return;
  const input = state.source.size;
  const fitted = fittedSize(...input, state.scale);
  const output = fitted.map(value => value * state.scale);
  $('dimensions').textContent = `${changed ? 'Next: ' : ''}${sizeText(input)} → ${sizeText(output)}`;
  const resized = fitted.some((value, i) => value !== input[i]);
  $('dimensions').title = resized ? `Input will be resized to ${sizeText(fitted)} px to fit the 8192 px output limit.` : 'Input dimensions → output dimensions in pixels';
  if (!state.busy) {
    if (resized) status(`Input will be resized to ${sizeText(fitted)} px. Output is limited to 8192 px on its longest side.`);
    else if (changed) status('Settings changed. Run again to apply them; the previous result is still available.');
    else if (state.result?.example) status(state.result.scale === 1 ? 'Saved example · no processing.' : 'Saved example · no processing. Original enlarged for comparison.');
    else if (state.result) status(state.result.scale === 1 ? 'Ready to download.' : 'Ready to download. Original enlarged for comparison.');
    else status('Ready to enhance.');
  }
}
function reveal() {
  $('empty').hidden = true; $('scroller').hidden = false; $('toolbar').hidden = false;
  $('clear').hidden = false; $('upload-label').textContent = state.source?.example ? 'Upload image' : 'Replace image';
  comparison(); settings(); fit();
}
async function decode(url) {
  const image = new Image(); image.src = url;
  await image.decode();
  if (!image.naturalWidth || !image.naturalHeight) throw new Error('This image could not be opened. Try a PNG, JPEG or WebP file.');
  return image;
}
function safeUrl(url) {
  const parsed = new URL(url, location.origin);
  if (parsed.origin !== location.origin) throw new Error('The server returned an unexpected file URL.');
  return parsed.href;
}
function setDownload(result) {
  const link = $('download');
  link.hidden = !result;
  if (!result) { link.removeAttribute('href'); return; }
  link.href = safeUrl(result.image_url);
  const stem = state.source.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '-').slice(0, 80) || 'image';
  link.download = `${stem}-x${result.scale}-c${result.creativity}.png`;
  link.title = `Download ×${result.scale}, Creativity ${result.creativity} · PNG`;
}
async function applyResult(result) {
  if (!result?.image_url || !result?.baseline_url) throw new Error('No image was returned. Please try again.');
  const previewUrl = result.preview_url || result.image_url;
  // Decode both preview files before replacing the previous valid result or declaring success.
  const [after, before] = await Promise.all([decode(safeUrl(previewUrl)), decode(safeUrl(result.baseline_url))]);
  if (after.naturalWidth !== before.naturalWidth || after.naturalHeight !== before.naturalHeight) throw new Error('The comparison images do not have matching dimensions.');
  $('after').src = after.src; $('before').src = before.src;
  state.result = result; state.size = [after.naturalWidth, after.naturalHeight];
  state.compare = true; state.split = 50;
  setDownload(result); reveal(); setView(state.view);
}
async function accept(file) {
  if (!file || state.busy) return;
  if (file.type && !file.type.startsWith('image/')) { status('Choose an image file.', true); return; }
  resetProgress();
  busy(true); status('Opening image…');
  const url = URL.createObjectURL(file);
  try {
    const source = await decode(url);
    status('Uploading image…');
    const form = new FormData();
    form.append('file', file, file.name || 'image');
    const response = await fetch('/api/upload', { method: 'POST', body: form });
    const uploaded = await response.json().catch(() => ({}));
    const path = uploaded.path;
    if (!response.ok || !path) throw new Error(uploaded.detail || uploaded.error || 'The image could not be uploaded. Please try again.');
    if (state.source?.objectUrl) URL.revokeObjectURL(state.source.objectUrl);
    state.source = { path, name: file.name, size: [source.naturalWidth, source.naturalHeight], objectUrl: url };
    state.result = null; state.size = state.source.size; state.compare = false;
    $('before').src = url; $('after').removeAttribute('src');
    state.center = [.5, .5];
    setDownload(null); reveal(); setView(state.view);
    busy(false); settings();
  } catch (error) {
    URL.revokeObjectURL(url); busy(false); status(messageText(error), true);
  }
}
async function run() {
  if (state.busy || !state.source) return;
  const request = { source: state.source.path, scale: state.scale, creativity: state.creativity };
  resetProgress(); state.processing = true;
  busy(true); closeCreativity(); progress('submitted');
  let finalResult = null;
  try {
    const response = await fetch('/api/enhance_stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || 'Processing failed.');
    }
    if (!response.body) throw new Error('Streaming is not supported by this browser.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const handleChunk = chunk => {
      for (const line of chunk.split('\n')) {
        if (!line.startsWith('data:')) continue;
        const raw = line.slice(5).trim();
        if (!raw) continue;
        const payload = JSON.parse(raw);
        if (!payload || typeof payload !== 'object') continue;
        if (payload.phase === 'error') throw new Error(payload.message || 'Processing failed.');
        if (payload.phase === 'ready') finalResult = payload;
        else if (phaseLabels[payload.phase]) progress(payload.phase, false, payload.detail);
      }
    };
    while (true) {
      const { value, done } = await reader.read();
      buffer = (buffer + decoder.decode(value || new Uint8Array(), { stream: !done })).replace(/\r\n/g, '\n');
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        handleChunk(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 2);
      }
      if (done) {
        if (buffer.trim()) handleChunk(buffer);
        break;
      }
    }
    if (!finalResult) throw new Error('Processing ended without a result. Please try again.');
    progress('loading');
    await applyResult(finalResult);
    progress('ready'); state.processing = false;
    busy(false); settings(); $('processing').hidden = true; fit();
  } catch (error) {
    progress(null, true); state.processing = false;
    busy(false); settings(); status(messageText(error), true);
  }
}
async function selectExample(example) {
  if (state.busy) return;
  resetProgress();
  $('examples-dialog').close(); busy(true); status('Opening saved example…');
  const previous = { source: state.source, scale: state.scale, creativity: state.creativity };
  try {
    const input = `${asset}${example.slug}.jpg`;
    const result = { image_url: `${asset}${example.slug}-result.png`, baseline_url: example.scale === 1 ? input : `${asset}${example.slug}-bicubic.png`,
      scale: example.scale, creativity: 4, example: true };
    // Load before switching source so a failed preview cannot lose the previous image.
    await Promise.all([decode(result.image_url), decode(result.baseline_url)]);
    state.source = { path: `example:${example.slug}`, name: `${example.slug}.jpg`, size: example.size, example: true };
    state.scale = example.scale; state.creativity = 4;
    state.center = [.5, .5];
    await applyResult(result);
    if (previous.source?.objectUrl) URL.revokeObjectURL(previous.source.objectUrl);
    busy(false); settings();
  } catch (error) {
    Object.assign(state, previous); busy(false); status(messageText(error), true);
  }
}
function clear() {
  if (state.busy) return;
  resetProgress();
  if (state.source?.objectUrl) URL.revokeObjectURL(state.source.objectUrl);
  state.source = null; state.result = null; state.size = [0, 0]; state.scale = 4; state.creativity = 4;
  $('before').removeAttribute('src'); $('after').removeAttribute('src');
  $('empty').hidden = false; $('scroller').hidden = true; $('comparison-overlay').hidden = true;
  $('framing-hint').hidden = true; $('toolbar').hidden = true; $('clear').hidden = true;
  $('upload-label').textContent = 'Upload image';
  state.center = [.5, .5];
  setDownload(null); closeCreativity(); setView('fill'); settings(); status('');
}
function closeCreativity() { $('creativity-panel').hidden = true; $('creativity-toggle').setAttribute('aria-expanded', 'false'); }
$('creativity-toggle').onclick = () => { const open = $('creativity-panel').hidden; $('creativity-panel').hidden = !open; $('creativity-toggle').setAttribute('aria-expanded', String(open)); };
$('creativity').oninput = event => { state.creativity = Number(event.target.value); settings(); };
$('reset-creativity').onclick = () => { state.creativity = 4; settings(); };
document.addEventListener('pointerdown', event => { if (!event.target.closest('.creativity-wrap')) closeCreativity(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape') closeCreativity(); });
document.querySelectorAll('input[name=scale]').forEach(input => input.onchange = () => { state.scale = Number(input.value); settings(); });
$('upload').onclick = $('empty-upload').onclick = () => $('file').click();
$('file').onchange = event => { const file = event.target.files[0]; event.target.value = ''; accept(file); };
$('clear').onclick = clear; $('run').onclick = run;
for (const id of ['fill', 'fit', 'actual']) $(id).onclick = () => setView(id);
$('compare').onclick = () => { state.compare = !state.compare; comparison(); };
new ResizeObserver(fit).observe($('scroller'));
$('scroller').addEventListener('scroll', () => {
  if (!state.size[0]) return;
  const view = $('scroller'), frame = $('frame');
  state.center = [(view.scrollLeft + view.clientWidth / 2 - frame.offsetLeft) / frame.offsetWidth,
    (view.scrollTop + view.clientHeight / 2 - frame.offsetTop) / frame.offsetHeight];
  positionComparison();
}, { passive: true });

// A 44px handle hit target; keyboard uses the native range control.
let dragging = false;
function compareAt(event) {
  const box = $('comparison-overlay').getBoundingClientRect();
  state.split = Math.max(0, Math.min(100, (event.clientX - box.left) / box.width * 100)); comparison();
}
$('comparison').addEventListener('pointerdown', event => { dragging = true; event.target.focus(); event.target.setPointerCapture(event.pointerId); event.preventDefault(); compareAt(event); });
$('comparison').addEventListener('pointermove', event => { if (dragging) compareAt(event); });
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) $('comparison').addEventListener(name, () => { dragging = false; });
$('comparison').oninput = event => { if (!dragging) { state.split = Number(event.target.value); comparison(); } };
let pan = null;
$('scroller').addEventListener('pointerdown', event => {
  if (state.view === 'fit' || event.pointerType !== 'mouse') return;
  pan = { x: event.clientX, y: event.clientY, left: $('scroller').scrollLeft, top: $('scroller').scrollTop };
  $('scroller').focus(); $('scroller').setPointerCapture(event.pointerId); $('scroller').classList.add('panning'); event.preventDefault();
});
$('scroller').addEventListener('pointermove', event => { if (pan) { $('scroller').scrollLeft = pan.left + pan.x - event.clientX; $('scroller').scrollTop = pan.top + pan.y - event.clientY; } });
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) $('scroller').addEventListener(name, () => { pan = null; $('scroller').classList.remove('panning'); });

let dragDepth = 0;
document.addEventListener('dragenter', event => { if (event.dataTransfer?.types.includes('Files') && !state.busy) { event.preventDefault(); dragDepth++; $('drop-target').hidden = false; } });
document.addEventListener('dragover', event => { if (event.dataTransfer?.types.includes('Files')) event.preventDefault(); });
document.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop-target').hidden = true; } });
document.addEventListener('drop', event => { event.preventDefault(); dragDepth = 0; $('drop-target').hidden = true; accept(event.dataTransfer?.files[0]); });
document.addEventListener('paste', event => { const file = [...(event.clipboardData?.files || [])].find(item => item.type.startsWith('image/')); if (file) { event.preventDefault(); accept(file); } });

for (const example of examples) {
  const button = document.createElement('button'); button.className = 'example'; button.type = 'button';
  const img = document.createElement('img'); img.src = `${asset}${example.slug}.jpg`; img.alt = ''; img.loading = 'lazy';
  const label = document.createElement('span'); label.textContent = `${example.name} · ×${example.scale}`;
  button.append(img, label); button.onclick = () => selectExample(example); $('examples-list').append(button);
}
document.querySelectorAll('[data-open-examples]').forEach(button => button.onclick = () => $('examples-dialog').showModal());
$('about').onclick = () => $('about-dialog').showModal();
document.querySelectorAll('[data-close]').forEach(button => button.onclick = () => button.closest('dialog').close());
window.addEventListener('pagehide', () => { clearInterval(state.clock); });
async function init() {
  let examplesAvailable = false;
  try {
    const response = await fetch('/health');
    if (response.ok) {
      const info = await response.json();
      examplesAvailable = !!info.examples_available;
    }
  } catch {}
  if (!examplesAvailable) {
    document.querySelectorAll('[data-open-examples]').forEach(el => { el.hidden = true; });
    return;
  }
  if (!new URLSearchParams(location.search).has('empty')) selectExample(examples[0]);
}
init();

