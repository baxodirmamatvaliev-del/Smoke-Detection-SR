// Provisional qutilarni tahrirlaydi; inson tasdig'isiz hech bir label eksportga o'tmaydi.
'use strict';
const el = id => document.getElementById(id);
let data, index = 0, boxes = [], selected = -1, revision = 0, dirty = false, busy = false;
let loaded = null, generation = 0, startPoint = null, pointerMoved = false;
let draftTimer, draftFlight = null, editVersion = 0;
const canvas = el('canvas');
const row = () => data.images[index];
function status(text, error = false) { el('status').textContent = text; el('status').className = error ? 'error' : ''; }
function changed() {
  dirty = true; editVersion++; status('Saving draft soon — approval remains manual');
  clearTimeout(draftTimer);
  draftTimer = setTimeout(() => flushDraft().catch(error => status(`Draft not saved: ${error.message}`, true)), 700);
}
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
    Math.max(0, Math.min(row().height, (event.clientY - rect.top) * canvas.width / rect.width - margin()))];
}
function scale() { return canvas.width / Math.max(canvas.clientWidth, 1); }
function margin() { return Math.max(60, Math.ceil(18 * scale())); }
// Qutilar #00BFFF; label o'lchami ekran kengligiga moslashadi, koordinatalar originalda qoladi.
function draw(draft = null) {
  if (!loaded) return;
  const padding = margin();
  if (canvas.height !== row().height + padding) canvas.height = row().height + padding;
  const context = canvas.getContext('2d');
  context.fillStyle = 'white'; context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(loaded, 0, padding);
  [...boxes, ...(draft ? [{xyxy:draft, approved:false}] : [])].forEach((box, id) => {
    const [x1,y1,x2,y2] = box.xyxy;
    context.strokeStyle = '#00BFFF'; context.lineWidth = Math.max(4, (id === selected ? 4 : 2.5) * scale());
    context.strokeRect(x1, y1 + padding, x2 - x1, y2 - y1);
    context.font = `bold ${Math.max(30, 14 * scale())}px system-ui`;
    const label = `#${id + 1} SMOKE · ${box.approved ? 'approved' : 'provisional'}`;
    const x = Math.max(0, Math.min(x1, canvas.width - context.measureText(label).width - 3));
    context.strokeStyle = '#153044'; context.lineWidth = Math.max(4, scale());
    context.strokeText(label, x, y1 + padding - 10);
    context.fillStyle = '#00BFFF'; context.fillText(label, x, y1 + padding - 10);
  });
}
function renderBoxes() {
  el('boxes').replaceChildren();
  boxes.forEach((box, id) => {
    const container = document.createElement('div'); container.className = 'box' + (selected === id ? ' selected' : '');
    const select = document.createElement('button'); select.textContent = `Select #${id + 1}`;
    select.onclick = () => { selected = id; renderBoxes(); draw(); }; container.append(select);
    ['x1','y1','x2','y2'].forEach((name, coordinate) => {
      const label = document.createElement('label'); label.textContent = `${name} box ${id + 1}`;
      const input = document.createElement('input'); input.type = 'number'; input.step = 'any'; input.min = 0;
      input.max = coordinate % 2 ? row().height : row().width; input.value = Math.round(box.xyxy[coordinate] * 100) / 100;
      input.oninput = () => {
        box.xyxy[coordinate] = Number(input.value); box.approved = false; selected = id;
        const approval = container.querySelector('input[type=checkbox]');
        if (approval) approval.checked = false;
        document.querySelectorAll('.box').forEach((node, index) => node.classList.toggle('selected', index === id));
        changed(); draw();
      };
      label.append(input); container.append(label);
    });
    const label = document.createElement('label'); label.textContent = `Approved box ${id + 1}`;
    const check = document.createElement('input'); check.type = 'checkbox'; check.checked = box.approved;
    check.onchange = () => { box.approved = check.checked; changed(); draw(); }; label.append(check); container.append(label);
    const remove = document.createElement('button'); remove.textContent = `Delete box ${id + 1}`;
    remove.onclick = () => { boxes.splice(id,1); selected = -1; changed(); renderBoxes(); draw(); }; container.append(remove);
    el('boxes').append(container);
  });
  if (!boxes.length) el('boxes').textContent = 'No boxes. Inspect the image for missed smoke before approving a negative.';
}
async function show(next) {
  if (busy) return;
  try { while (dirty || draftFlight) await flushDraft(); }
  catch (error) { el('imageSelect').value = index; return status(`Fix draft before navigating: ${error.message}`, true); }
  index = next; dirty = false; loaded = null; selected = -1; startPoint = null;
  const version = ++generation, image = row(), saved = data.labels[image.file];
  if (saved?.reviewer && !el('reviewer').value) el('reviewer').value = saved.reviewer;
  boxes = saved ? saved.boxes.map(box => ({xyxy:[...box.xyxy], approved:box.approved})) : image.provisional_boxes.map(box => ({xyxy:[...box.xyxy], approved:false}));
  revision = saved?.revision || 0;
  el('state').value = saved?.image_state || ''; el('checked').checked = saved?.image_checked || false;
  el('imageSelect').value = index;
  el('groupChecked').checked = data.group_reviews[image.leakage_group]?.confirmed || false;
  document.querySelectorAll('#attributes input').forEach(control => { control.checked = (saved?.attributes || []).includes(control.value); });
  el('previous').disabled = index === 0; el('next').disabled = index === data.images.length - 1;
  el('progress').textContent = `${Object.values(data.labels).filter(label => label.status === 'approved').length}/${data.images.length} approved`;
  el('hints').textContent = `Unconfirmed sample hints: ${image.candidate_tags.join(', ')} · camera: ${image.camera_hint} · event: ${image.event_hint}`;
  el('groupInfo').textContent = `Group ${image.leakage_group} · near-duplicate component ${image.near_duplicate_group}. Group identities are conservative automatic hints.`;
  canvas.width = image.width; canvas.height = image.height + 60;
  el('fullsize').href = `/images/${index}`;
  renderBoxes(); status(saved ? `Saved ${saved.status} · ${saved.reviewer}` : 'Unreviewed. Model boxes are not confirmed labels.');
  const original = new Image(); original.onload = () => { if (generation === version) { loaded = original; draw(); } };
  original.onerror = () => status('Image could not load', true); original.src = `/images/${index}`; el('original').src = original.src;
}
function addBox(coordinates) {
  const [x1,y1,x2,y2] = coordinates;
  if (x2 - x1 < 2 || y2 - y1 < 2) return status('Box must be at least 2 pixels wide and high', true);
  if (el('mode').value === 'redraw') {
    if (selected < 0) return status('Select a box to redraw', true);
    boxes[selected] = {xyxy:coordinates, approved:false};
  } else { boxes.push({xyxy:coordinates, approved:false}); selected = boxes.length - 1; }
  changed(); renderBoxes(); draw();
}
canvas.onpointerdown = event => { if (busy || !loaded) return; startPoint = point(event); pointerMoved = false; canvas.setPointerCapture(event.pointerId); };
canvas.onpointermove = event => { if (!startPoint) return; const end = point(event); pointerMoved = Math.hypot(end[0]-startPoint[0],end[1]-startPoint[1]) > 3; if (pointerMoved) draw([Math.min(startPoint[0],end[0]),Math.min(startPoint[1],end[1]),Math.max(startPoint[0],end[0]),Math.max(startPoint[1],end[1])]); };
canvas.onpointerup = event => {
  if (!startPoint) return;
  const end = point(event), start = startPoint; startPoint = null;
  if (!pointerMoved) { selected = boxes.findIndex(box => end[0]>=box.xyxy[0] && end[0]<=box.xyxy[2] && end[1]>=box.xyxy[1] && end[1]<=box.xyxy[3]); renderBoxes(); draw(); return; }
  addBox([Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.max(start[0],end[0]),Math.max(start[1],end[1])]);
};
canvas.onpointercancel = () => { startPoint = null; draw(); };
// API yozuvi vaqtida navigatsiya o'chiriladi; saqlanmagan o'zgarishlar yo'qolmaydi.
async function post(route, value) {
  const response = await fetch(route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
  const result = await response.json(); if (!response.ok) throw Error(result.error); return result;
}
function submission() {
  return {file:row().file, revision, reviewer:el('reviewer').value, image_state:el('state').value,
    image_checked:el('checked').checked, boxes:boxes.map(box => ({xyxy:[...box.xyxy],approved:box.approved})),
    attributes:[...document.querySelectorAll('#attributes input:checked')].map(control=>control.value)};
}
// Autosave faqat draft yaratadi; oldin approved rasm tahrirlansa uning approvali bekor bo'ladi.
async function flushDraft() {
  clearTimeout(draftTimer);
  if (draftFlight) await draftFlight;
  if (!dirty) return;
  const version=editVersion, value=submission(), filename=value.file;
  draftFlight=post('/api/draft',value).then(record=>{
    data.labels[filename]=record; revision=record.revision;
    el('progress').textContent=`${Object.values(data.labels).filter(label=>label.status==='approved').length}/${data.images.length} approved`;
    if(editVersion===version){dirty=false;status('Draft autosaved locally — not approved');}
  });
  try { await draftFlight; } finally { draftFlight=null; }
  if(dirty) draftTimer=setTimeout(()=>flushDraft().catch(error=>status(error.message,true)),700);
}
async function action(callback) {
  busy = true; document.querySelectorAll('button,input,select').forEach(control => { control.disabled = true; });
  try { while(dirty || draftFlight) await flushDraft(); await callback(); } catch(error) { status(error.message,true); }
  finally { busy = false; document.querySelectorAll('button,input,select').forEach(control => { control.disabled = false; }); el('previous').disabled = index===0; el('next').disabled=index===data.images.length-1; }
}
el('save').onclick = () => action(async () => {
  const record = await post('/api/labels',submission());
  data.labels[record.file]=record; revision=record.revision; dirty=false; status(`Saved locally: ${record.status}`);
  el('progress').textContent=`${Object.values(data.labels).filter(label=>label.status==='approved').length}/${data.images.length} approved`;
});
el('export').onclick = () => action(async () => { const result=await post('/api/export',{}); status(`Exported ${result.images} approved images: ${result.directory}. Train/val/test: ${result.split_counts.train}/${result.split_counts.val}/${result.split_counts.test}`); });
el('assign').onclick = () => action(async () => { const group=row().leakage_group; data.group_reviews=await post('/api/groups',{group,confirmed:el('groupChecked').checked,reviewer:el('reviewer').value}); status('Group verification saved. Automatic export targets 70/20/10 using whole groups.'); });
el('approveAll').onclick=()=>{boxes.forEach(box=>{box.approved=true;});changed();renderBoxes();draw();};
el('add').onclick=()=>{boxes.push({xyxy:[0,0,Math.min(100,row().width),Math.min(100,row().height)],approved:false});selected=boxes.length-1;changed();renderBoxes();draw();};
el('previous').onclick=()=>show(index-1);el('next').onclick=()=>show(index+1);el('imageSelect').onchange=event=>show(Number(event.target.value));
el('state').onchange=changed;el('checked').onchange=changed;el('reviewer').oninput=changed;
window.addEventListener('resize',()=>draw());window.addEventListener('beforeunload',event=>{if(dirty){event.preventDefault();event.returnValue='';}});
fetch('/api/data').then(async response=>{
  if(!response.ok)throw Error('Could not load dataset');data=await response.json();
  if (data.training_candidates) {
    document.body.classList.add('training-candidates');
    el('export').hidden = true;
    el('groupInfo').parentElement.hidden = true;
  }
  data.images.forEach((image,id)=>el('imageSelect').add(new Option(image.file,id)));
  for(const name of ['clear','faint','distant','small','floor','person','equipment','reflection','lights','fire_without_smoke','other']){
    const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.value=name;check.onchange=changed;label.append(check,document.createTextNode(name));el('attributes').append(label);
  }
  await show(0);
}).catch(error=>status(error.message,true));
