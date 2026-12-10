// Har quti bo'yicha inson qarorini va qo'lda chizilgan missed qutilarni lokal APIga saqlaydi.
'use strict';
const element = id => document.getElementById(id);
let data, index = 0, reviews = [], missed = [], dirty = false, revision = 0;
let originalImage, loadVersion = 0, dragStart = null, saving = false;
const canvas = element('original');
const annotated = element('annotated');
function message(text, error = false) {
  element('status').textContent = text;
  element('status').className = error ? 'error' : '';
}
function markDirty() { dirty = true; message('Unsaved review'); }
function coordinate(event) {
  const rect = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
    Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height))];
}
// Ko'k qutilar native model koordinatalarida chiziladi; avtomatik kichraytirish yo'q.
function draw(draft = null) {
  if (!originalImage) return;
  const row = data.images[index];
  const context = canvas.getContext('2d');
  context.drawImage(originalImage, 0, 0);
  context.strokeStyle = '#a2ff4a'; context.lineWidth = 5;
  for (const box of [...missed, ...(draft ? [draft] : [])]) context.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  const scale = annotated.width / Math.max(annotated.clientWidth, 1);
  const fontSize = Math.max(34, Math.round(14 * scale));
  const margin = Math.max(60, Math.ceil(fontSize * 1.35));
  if (annotated.height !== row.height + margin) annotated.height = row.height + margin;
  const target = annotated.getContext('2d');
  target.fillStyle = 'white'; target.fillRect(0, 0, annotated.width, annotated.height);
  target.drawImage(originalImage, 0, margin);
  row.detections.forEach((box, id) => {
    if (box.confidence < Number(element('threshold').value)) return;
    const [x1, y1, x2, y2] = box.xyxy;
    target.strokeStyle = '#00BFFF'; target.lineWidth = Math.max(6, 2.5 * scale);
    target.strokeRect(x1, y1 + margin, x2 - x1, y2 - y1);
    const text = `#${id + 1} SMOKE ${Math.round(box.confidence * 100)}%`;
    target.font = `bold ${fontSize}px system-ui`; target.lineWidth = Math.max(5, 1.25 * scale);
    const x = Math.max(0, Math.min(x1, annotated.width - target.measureText(text).width - 4));
    target.strokeStyle = '#102c3b'; target.strokeText(text, x, y1 + margin - 12);
    target.fillStyle = '#00BFFF'; target.fillText(text, x, y1 + margin - 12);
  });
}
function renderMissed() {
  element('missed').replaceChildren();
  missed.forEach((box, id) => {
    const container = document.createElement('div'); container.className = 'missed-box';
    const text = document.createElement('span'); text.textContent = `Missed ${id + 1}: ${box.map(Math.round).join(', ')} `;
    const remove = document.createElement('button'); remove.textContent = 'Remove';
    remove.onclick = () => { missed.splice(id, 1); markDirty(); renderMissed(); draw(); };
    container.append(text, remove); element('missed').append(container);
  });
}
function renderReviews() {
  element('detections').replaceChildren();
  data.images[index].detections.forEach((box, id) => {
    const container = document.createElement('div'); container.className = 'detection';
    const title = document.createElement('strong'); title.textContent = `Box ${id + 1} · ${Math.round(box.confidence * 100)}% · [${box.xyxy.map(Math.round).join(', ')}]`;
    container.append(title, document.createElement('br'));
    for (const [key, options] of [['decision', [['', 'Choose decision'], ['true_smoke', 'True Smoke'], ['false_positive', 'False Positive'], ['uncertain', 'Uncertain']]],
      ['category', [['', 'Choose category'], ...data.categories.map(value => [value, value])]]]) {
      const label = document.createElement('label'); label.textContent = `${key} for box ${id + 1}`;
      const select = document.createElement('select');
      for (const [value, text] of options) select.add(new Option(text, value));
      select.value = reviews[id][key]; select.onchange = () => { reviews[id][key] = select.value; markDirty(); };
      label.append(select); container.append(label);
    }
    element('detections').append(container);
  });
  if (!reviews.length) element('detections').textContent = 'No model proposals. Check the original and add any missed smoke.';
}
async function show(nextIndex) {
  if (saving) return;
  if (dirty && !confirm('Discard unsaved review changes?')) { element('imageSelect').value = index; return; }
  index = nextIndex; dirty = false; dragStart = null; originalImage = null;
  const version = ++loadVersion;
  const row = data.images[index]; const saved = data.labels[row.file];
  reviews = row.detections.map((_, id) => ({id, decision: saved?.reviews[id]?.decision || '', category: saved?.reviews[id]?.category || ''}));
  missed = (saved?.missed_boxes || []).map(box => [...box]); revision = saved?.revision || 0;
  element('checked').checked = saved?.image_checked || false;
  element('imageSelect').value = index; element('previous').disabled = index === 0; element('next').disabled = index === data.images.length - 1;
  element('progress').textContent = `${Object.values(data.labels).filter(label => label.status === 'confirmed').length}/${data.images.length} confirmed`;
  canvas.width = row.width; canvas.height = row.height; annotated.width = row.width; annotated.height = row.height + 60;
  renderReviews(); renderMissed(); message(saved ? `Saved: ${saved.status} · ${saved.reviewer}` : 'Unreviewed — nothing is labeled automatically');
  const image = new Image();
  image.onload = () => { if (version === loadVersion) { originalImage = image; draw(); } };
  image.onerror = () => message('Image could not be loaded', true);
  image.src = `/images/${index}/original`;
}
function addBox(box) {
  if (box[2] - box[0] < 2 || box[3] - box[1] < 2) return message('Draw a box at least 2 pixels wide and high', true);
  const row = data.images[index];
  if (box.some(value => !Number.isFinite(value)) || box[0] < 0 || box[1] < 0 || box[2] > row.width || box[3] > row.height) return message('Box must be inside the original image', true);
  missed.push(box); markDirty(); renderMissed(); draw();
}
canvas.onpointerdown = event => { if (!originalImage || saving) return; dragStart = coordinate(event); canvas.setPointerCapture(event.pointerId); };
canvas.onpointermove = event => { if (dragStart) { const end = coordinate(event); draw([Math.min(dragStart[0], end[0]), Math.min(dragStart[1], end[1]), Math.max(dragStart[0], end[0]), Math.max(dragStart[1], end[1])]); } };
canvas.onpointerup = event => { if (!dragStart) return; const end = coordinate(event), start = dragStart; dragStart = null; addBox([Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])]); };
canvas.onpointercancel = () => { dragStart = null; draw(); };
element('boxForm').onsubmit = event => { event.preventDefault(); addBox(['x1', 'y1', 'x2', 'y2'].map(id => Number(element(id).value))); };
element('checked').onchange = markDirty;
element('reviewer').oninput = markDirty;
element('previous').onclick = () => show(index - 1); element('next').onclick = () => show(index + 1);
element('imageSelect').onchange = event => show(Number(event.target.value)); element('threshold').onchange = () => draw();
element('save').onclick = async () => {
  saving = true;
  document.querySelectorAll('button,input,select').forEach(control => { control.disabled = true; });
  try {
    const response = await fetch('/api/labels', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({file:data.images[index].file, reviewer:element('reviewer').value, revision, reviews, missed_boxes:missed, image_checked:element('checked').checked})});
    const result = await response.json(); if (!response.ok) throw Error(result.error);
    data.labels[result.file] = result; revision = result.revision; dirty = false;
    message(`Saved locally: ${result.status}. Production settings unchanged.`);
    element('progress').textContent = `${Object.values(data.labels).filter(label => label.status === 'confirmed').length}/${data.images.length} confirmed`;
  } catch (error) { message(error.message, true); } finally {
    saving = false;
    document.querySelectorAll('button,input,select').forEach(control => { control.disabled = false; });
    element('previous').disabled = index === 0;
    element('next').disabled = index === data.images.length - 1;
  }
};
window.addEventListener('beforeunload', event => { if (dirty) { event.preventDefault(); event.returnValue = ''; } });
window.addEventListener('resize', () => draw());
async function start() {
  const response = await fetch('/api/data'); if (!response.ok) throw Error('Could not load review data'); data = await response.json();
  data.images.forEach((row, id) => element('imageSelect').add(new Option(row.file, id)));
  const table = document.createElement('table');
  const header = table.insertRow(); for (const name of ['Confidence', 'Proposal boxes', 'Images with proposals']) { const th = document.createElement('th'); th.textContent = name; header.append(th); }
  for (const item of data.thresholds) { const row = table.insertRow(); for (const value of [item.threshold.toFixed(2), item.boxes, `${item.images}/${data.images.length}`]) row.insertCell().textContent = value; }
  element('comparison').append(table); await show(0);
}
start().catch(error => message(error.message, true));
