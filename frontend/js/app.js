import { Viewer } from './viewer.js';

const $ = id => document.getElementById(id);
const api = {
  async get(p){ return this._j(await fetch(p)); },
  async post(p, body){
    return this._j(await fetch(p, {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: body===undefined ? undefined : JSON.stringify(body)}));
  },
  async upload(p, file, extra={}){
    const fd = new FormData(); fd.append('file', file);
    for(const [k,v] of Object.entries(extra)) fd.append(k,v);
    return this._j(await fetch(p, {method:'POST', body:fd}));
  },
  async _j(r){
    const t = await r.text();
    let d; try{ d = JSON.parse(t); }catch{ d = {detail:t}; }
    if(!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
    return d;
  }
};

const S = { project:null, summary:null, plan:null, preview:null, photos:[] };
const viewer = new Viewer($('viewport'));

// --- helpers ---------------------------------------------------------------
let toastTimer;
function toast(msg, kind=''){
  const t = $('toast'); t.textContent = msg; t.className = 'show ' + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>{ t.className=''; }, kind==='err' ? 7000 : 3500);
}
function busy(on){ $('busy').classList.toggle('show', on); }
async function guard(fn){
  busy(true);
  try{ return await fn(); }
  catch(e){ toast(e.message, 'err'); console.error(e); }
  finally{ busy(false); }
}
const fmt = n => (Math.round(n*100)/100).toFixed(2);

// --- project ---------------------------------------------------------------
async function refreshProjects(select){
  const d = await api.get('/api/projects');
  const sel = $('projectSel');
  sel.innerHTML = d.projects.map(p=>`<option>${p.name}</option>`).join('')
    || '<option value="">(no projects)</option>';
  if(select) sel.value = select;
  if(sel.value) await loadProject(sel.value);
}

async function loadProject(name){
  S.project = name;
  S.summary = await api.get(`/api/projects/${encodeURIComponent(name)}`);
  renderProject();
  if(S.summary.head){ await loadMesh(); await runValidation(); }
  else { viewer.clearMesh(); setHud(null); $('explain').textContent =
    'Import a mesh (top bar) or add a scan and reconstruct it.'; }
}

function renderProject(){
  const s = S.summary; if(!s) return;
  $('headPill').textContent = s.head ? `head ${s.head}` : 'no revision';
  $('undoBtn').disabled = !s.can_undo;
  $('redoBtn').disabled = !s.can_redo;
  $('projInfo').innerHTML = `
    <div class="kv"><span>units</span><span>${s.units}</span></div>
    <div class="kv"><span>revisions</span><span>${s.revisions.length}</span></div>
    <div class="kv"><span>calibrated</span><span>${s.calibrated ? 'yes' : 'NO'}</span></div>
    <div class="kv"><span>source</span><span>${s.source_mesh || '-'}</span></div>`;
  S.photos = s.photos || [];
  $('photoList').innerHTML = S.photos.map(p=>
    `<img src="/api/projects/${encodeURIComponent(S.project)}/photos/${encodeURIComponent(p.file)}"
          title="${p.file}" data-f="${p.file}">`).join('');
  $('scanList').innerHTML = (s.scans||[]).length
    ? s.scans.map(x=>`<label class="item small"><input type="radio" name="scanpick"
        value="${x.file}" style="width:auto"> <span class="lbl">${x.file}</span>
        <span class="t">${(x.size_bytes/1e6).toFixed(1)} MB</span></label>`).join('')
    : '<span class="muted">none</span>';
  $('revisions').innerHTML = s.revisions.slice().reverse().map(r=>`
    <div class="item ${r.is_head?'head':''}" data-rev="${r.id}">
      <span class="id">${r.id}</span>
      <span class="lbl" title="${r.prompt||r.label}">${r.label}</span>
      <span class="t">${r.created.split(' ')[1]}</span>
    </div>`).join('') || '<span class="muted">none</span>';
}

async function loadMesh(rev){
  const q = rev ? `?revision=${rev}` : '';
  const m = await api.get(`/api/projects/${encodeURIComponent(S.project)}/mesh${q}`);
  viewer.setMesh(m); viewer.fit(); setHud(m); updateSelInfo();
  return m;
}

function setHud(m){
  if(!m){ $('hudSize').textContent='–'; $('hudFaces').textContent='–';
          $('hudVol').textContent='–'; $('hudWt').textContent='–'; return; }
  $('hudSize').textContent = m.extents.map(fmt).join(' × ');
  $('hudFaces').textContent = m.face_count.toLocaleString();
  $('hudVol').textContent = m.volume_mm3 ? `${fmt(m.volume_mm3/1000)} cm³` : 'n/a';
  $('hudWt').textContent = m.is_watertight ? 'yes' : 'NO';
}

function updateSelInfo(){
  const n = viewer.selected.size;
  $('hudSel').textContent = n.toLocaleString();
  $('selInfo').innerHTML = n
    ? `<b>${n.toLocaleString()}</b> faces selected of
       ${viewer.faceCount.toLocaleString()}.`
    : 'Nothing selected. Whole-model operations still work.';
}
viewer.onSelectionChange = updateSelInfo;

// --- planning --------------------------------------------------------------
async function planEdit(){
  const prompt = $('prompt').value.trim();
  if(!prompt) return toast('Type an instruction first.');
  if(!S.summary?.head) return toast('No geometry loaded.');
  await guard(async ()=>{
    const d = await api.post(
      `/api/projects/${encodeURIComponent(S.project)}/plan`, {
        prompt, face_indices: viewer.selectionArray,
        label: $('selLabel').value.trim() || null,
        prefer: $('prefer').value, preview: true });
    S.plan = d.plan; S.preview = d.preview;
    renderPlan(d);
    if(d.preview){ viewer.setGhost(d.preview); $('ghostBtn').classList.add('on'); }
    $('applyBtn').disabled = false; $('rejectBtn').disabled = false;
  });
}

function renderPlan(d){
  const p = d.plan;
  const isRules = p.planner === 'rules';
  const pill = $('plannerPill');
  pill.textContent = p.planner;
  pill.className = 'pill ' + (isRules ? 'rules' : 'model');
  pill.title = isRules
    ? 'Produced by the deterministic rule planner, not a model.'
    : 'Produced by the configured local model.';
  $('planbox').classList.remove('muted');
  // d.steps carries the parameters the engine actually used (defaults and
  // irrelevant fields already stripped), so show that rather than the raw
  // schema object - the plan on screen is exactly what runs.
  const shown = d.steps
    ? d.steps.map(s=>({operation:s.operation, target:s.target,
                       parameters:s.parameters}))
    : p.operations.map(o=>({operation:o.operation, target:o.target.kind,
        parameters:Object.fromEntries(
          Object.entries(o.parameters).filter(([,v])=>v!==null&&v!==undefined))}));
  $('planbox').textContent = JSON.stringify(shown, null, 2);
  if(p.warnings?.length){
    $('planbox').textContent += '\n\n// ' + p.warnings.join('\n// ');
  }
  $('explain').innerHTML = (d.explain||[]).map(l=>{
    const i = l.indexOf(':');
    return i>0 ? `<span class="k">${l.slice(0,i)}:</span>${l.slice(i+1)}`
               : l;
  }).join('\n');
  if(d.validation) renderValidation(d.validation, '(preview)');
}

async function applyEdit(){
  if(!S.plan) return;
  await guard(async ()=>{
    const d = await api.post(
      `/api/projects/${encodeURIComponent(S.project)}/apply`, {
        plan: S.plan, face_indices: viewer.selectionArray,
        label: $('selLabel').value.trim() || null });
    S.summary = d.summary; renderProject();
    viewer.clearGhost();
    viewer.setMesh(d.mesh); setHud(d.mesh); updateSelInfo();
    renderValidation(d.validation);
    $('explain').innerHTML = (d.explain||[]).join('\n');
    S.plan = null; $('applyBtn').disabled = true; $('rejectBtn').disabled = true;
    toast(`Committed ${d.revision}`, 'ok');
  });
}

function rejectEdit(){
  S.plan = null; S.preview = null; viewer.clearGhost();
  $('applyBtn').disabled = true; $('rejectBtn').disabled = true;
  $('planbox').textContent = 'Plan rejected.'; $('planbox').classList.add('muted');
  toast('Plan discarded; geometry unchanged.');
}

// --- validation ------------------------------------------------------------
async function runValidation(){
  if(!S.summary?.head) return;
  const v = await api.get(`/api/projects/${encodeURIComponent(S.project)}/validate`);
  renderValidation(v);
}

function renderValidation(v, suffix=''){
  const head = `<div style="padding:6px 8px;border-bottom:1px solid var(--line)">
      <b style="color:${v.printable?'var(--ok)':'var(--err)'}">
        ${v.printable?'PRINTABLE':'NOT PRINTABLE'}</b> ${suffix}
      <span class="muted">— ${v.error_count} errors, ${v.warning_count} warnings</span>
      <div class="muted small">${v.dimensions_mm.map(fmt).join(' × ')} mm</div>
    </div>`;
  $('validation').classList.remove('muted');
  $('validation').innerHTML = head + v.findings.map(f=>
    `<div class="finding"><span class="badge ${f.severity}">${f.severity}</span>
     <span>${f.message}${f.repair_hint?` <span class="muted">(${f.repair_hint})</span>`:''}</span></div>`
  ).join('');
}

// --- wiring ----------------------------------------------------------------
$('projectSel').onchange = e => guard(()=>loadProject(e.target.value));
$('newProject').onclick = () => guard(async ()=>{
  const name = prompt('Project name:'); if(!name) return;
  await api.post('/api/projects', {name});
  await refreshProjects(name); toast(`Created ${name}`, 'ok');
});
$('importBtn').onclick = ()=> $('importFile').click();
$('importFile').onchange = e => { if(e.target.files[0]) importMesh(e.target.files[0]); };

async function importMesh(file){
  if(!S.project) return toast('Create a project first.');
  await guard(async ()=>{
    const d = await api.upload(
      `/api/projects/${encodeURIComponent(S.project)}/import`, file);
    S.summary = d.summary; renderProject();
    await loadMesh(); await runValidation();
    $('explain').textContent = d.notes.join('\n');
    toast(`Imported as ${d.revision}`, 'ok');
  });
}

$('addPhoto').onclick = ()=> $('photoFile').click();
$('photoFile').onchange = e => guard(async ()=>{
  for(const f of e.target.files)
    await api.upload(`/api/projects/${encodeURIComponent(S.project)}/photos`, f);
  await loadProject(S.project); toast('Photos added', 'ok');
});
$('addScan').onclick = ()=> $('scanFile').click();
$('scanFile').onchange = e => guard(async ()=>{
  const f = e.target.files[0]; if(!f) return;
  await api.upload(`/api/projects/${encodeURIComponent(S.project)}/scan`, f);
  await loadProject(S.project); toast('Scan asset added', 'ok');
});

$('reconBtn').onclick = ()=> guard(async ()=>{
  const pick = document.querySelector('input[name=scanpick]:checked');
  if(!pick) return toast('Select a scan asset first.');
  const d = await api.post(
    `/api/projects/${encodeURIComponent(S.project)}/reconstruct`, {
      backend: $('reconBackend').value, file: pick.value,
      assume_units: $('reconUnits').value });
  S.summary = d.summary; renderProject();
  viewer.setMesh(d.mesh); viewer.fit(); setHud(d.mesh);
  $('explain').textContent = d.notes.join('\n');
  await runValidation();
  toast(`Reconstructed as ${d.revision}`, 'ok');
});

// --- generation (GENERATIVE - distinct from reconstruction) ---------------
$('genBtn').onclick = ()=> guard(async ()=>{
  if(!S.project) return toast('Create a project first.');
  const fd = new FormData();
  let n = 0;
  for(const [id,name] of [['gFront','front'],['gBack','back'],['gLeft','left'],['gRight','right']]){
    const f = $(id).files[0]; if(f){ fd.append(name, f); n++; }
  }
  if(!n) return toast('Add at least one view (front is the most useful).');
  if($('gPreset').value === 'high' && n > 1)
    return toast('High (Hunyuan3D-2.1) is single-image: supply only the Front view, or pick a multi-view preset.', 'err');
  fd.append('preset', $('gPreset').value); fd.append('seed', $('gSeed').value);
  $('genStatus').textContent = `Generating from ${n} view(s), ${$('gPreset').value} preset… (+17 s model load on first run)`;
  const d = await api._j(await fetch(`/api/projects/${encodeURIComponent(S.project)}/generate`,
                                     {method:'POST', body:fd}));
  S.summary = d.summary; renderProject();
  viewer.setMesh(d.mesh); viewer.fit(); setHud(d.mesh);
  renderValidation(d.validation || await api.get(`/api/projects/${encodeURIComponent(S.project)}/validate`));
  $('explain').innerHTML = d.notes.map(l => l.startsWith('GENERATIVE') || /inferred|invented|not metric|Validate/.test(l)
      ? `<span style="color:var(--warn)">${l}</span>` : l).join('\n');
  $('genStatus').textContent = `${d.revision}: ${d.metrics.faces.toLocaleString()} faces in ${d.metrics.generate_s}s, ${d.metrics.vram_peak_mb} MB VRAM. Scale is NOT metric — calibrate next.`;
  toast(`Generated ${d.revision} (generative — calibrate before use)`, 'ok');
});

$('undoBtn').onclick = ()=> guard(async ()=>{
  const d = await api.post(`/api/projects/${encodeURIComponent(S.project)}/undo`);
  S.summary = d.summary; renderProject(); viewer.clearGhost();
  viewer.setMesh(d.mesh); setHud(d.mesh); updateSelInfo();
  await runValidation(); toast(`Back to ${d.head}`);
});
$('redoBtn').onclick = ()=> guard(async ()=>{
  const d = await api.post(`/api/projects/${encodeURIComponent(S.project)}/redo`);
  S.summary = d.summary; renderProject(); viewer.clearGhost();
  viewer.setMesh(d.mesh); setHud(d.mesh); updateSelInfo();
  await runValidation(); toast(`Forward to ${d.head}`);
});
$('revisions').onclick = e => {
  const it = e.target.closest('[data-rev]'); if(!it) return;
  guard(async ()=>{
    const rid = it.dataset.rev;
    if(rid === S.summary.head) return;
    if(!confirm(`Restore ${rid}? This appends a new revision; nothing is lost.`))
      return;
    const d = await api.post(
      `/api/projects/${encodeURIComponent(S.project)}/restore/${rid}`);
    S.summary = d.summary; renderProject();
    viewer.setMesh(d.mesh); setHud(d.mesh);
    await runValidation(); toast(`Restored ${rid} as ${d.revision}`, 'ok');
  });
};

$('planBtn').onclick = planEdit;
$('applyBtn').onclick = applyEdit;
$('rejectBtn').onclick = rejectEdit;
$('prompt').addEventListener('keydown', e=>{
  if(e.key==='Enter' && (e.ctrlKey||e.metaKey)) planEdit();
});
$('valBtn').onclick = ()=> guard(runValidation);

$('exportBtn').onclick = ()=> guard(async ()=>{
  const d = await api.post(
    `/api/projects/${encodeURIComponent(S.project)}/export`, {
      format: $('expFmt').value, repair: $('expRepair').checked,
      allow_errors: $('expForce').checked });
  $('expOut').innerHTML =
    `<a href="${d.download}" download style="color:var(--accent)">${d.file}</a>
     <span class="muted">(${(d.bytes/1024).toFixed(1)} KB)</span>`;
  toast(`Exported ${d.file}`, 'ok');
});

// view toggles
$('fitBtn').onclick = ()=> viewer.resetCamera();
const toggle = (id, fn) => $(id).onclick = e => {
  const on = !e.currentTarget.classList.contains('on');
  e.currentTarget.classList.toggle('on', on); fn(on);
};
toggle('wireBtn', on=> viewer.setWireframe(on));
toggle('shadeBtn', on=> viewer.setShaded(on));
toggle('gridBtn', on=> viewer.setGridVisible(on));
toggle('ghostBtn', on=> viewer.setGhostVisible(on));
toggle('hideBtn', on=> viewer.setMeshVisible(!on));

// selection modes
const modes = {mOrbit:'orbit', mBrush:'brush', mRect:'rect', mMeasure:'measure'};
for(const [id, m] of Object.entries(modes)){
  $(id).onclick = ()=>{
    Object.keys(modes).forEach(k=> $(k).classList.toggle('on', k===id));
    viewer.setMode(m);
    if(m==='measure') viewer.clearMeasure();
  };
}
$('brushR').oninput = e => {
  viewer.brushRadius = parseFloat(e.target.value);
  $('brushRV').textContent = e.target.value;
};
$('selAll').onclick = ()=> viewer.selectAll();
$('selInv').onclick = ()=> viewer.invertSelection();
$('selNone').onclick = ()=> viewer.clearSelection();

// measurement -> calibration
let measured = null;
viewer.onMeasure = (a,b,dist)=>{
  measured = {a,b,dist};
  $('measureOut').textContent = `picked distance: ${dist.toFixed(4)} model units`;
  $('measureOut').classList.remove('muted');
  $('calibBtn').disabled = false;
};
$('calibBtn').onclick = ()=> guard(async ()=>{
  const real = parseFloat($('realDist').value);
  if(!measured || !real) return toast('Pick two points and enter a distance.');
  const d = await api.post(
    `/api/projects/${encodeURIComponent(S.project)}/calibrate`, {
      point_a: measured.a, point_b: measured.b,
      real_distance: real, unit: $('realUnit').value });
  S.summary = d.summary; renderProject();
  viewer.setMesh(d.mesh); viewer.fit(); setHud(d.mesh);
  viewer.clearMeasure(); measured = null; $('calibBtn').disabled = true;
  $('explain').textContent = d.notes.join('\n');
  await runValidation();
  toast(`Calibrated ×${d.factor.toFixed(5)} as ${d.revision}`, 'ok');
});

$('diagBtn').onclick = ()=> window.open('/api/diagnostics/text', '_blank');

// keyboard
document.addEventListener('keydown', e=>{
  if(e.target.matches('input,textarea,select')) return;
  if((e.ctrlKey||e.metaKey) && e.key.toLowerCase()==='z'){
    e.preventDefault();
    (e.shiftKey ? $('redoBtn') : $('undoBtn')).click(); return;
  }
  const map = {b:'mBrush', r:'mRect', m:'mMeasure', o:'mOrbit',
               f:'fitBtn', w:'wireBtn'};
  if(map[e.key.toLowerCase()]) $(map[e.key.toLowerCase()]).click();
  if(e.key === 'Escape') viewer.clearSelection();
});

// drag & drop
const center = $('center'), dragEl = $('drag');
let dragDepth = 0;
center.addEventListener('dragenter', e=>{ e.preventDefault(); if(++dragDepth===1) dragEl.classList.add('show'); });
center.addEventListener('dragover', e=> e.preventDefault());
center.addEventListener('dragleave', ()=>{ if(--dragDepth<=0){ dragDepth=0; dragEl.classList.remove('show'); } });
center.addEventListener('drop', e=>{
  e.preventDefault(); dragDepth=0; dragEl.classList.remove('show');
  const f = e.dataTransfer.files[0]; if(!f || !S.project) return;
  const ext = '.' + f.name.split('.').pop().toLowerCase();
  if(['.stl','.obj','.ply','.glb','.gltf','.off','.3mf'].includes(ext)) importMesh(f);
  else if(f.type.startsWith('image/')) guard(async ()=>{
    await api.upload(`/api/projects/${encodeURIComponent(S.project)}/photos`, f);
    await loadProject(S.project); toast('Photo added','ok'); });
  else guard(async ()=>{
    await api.upload(`/api/projects/${encodeURIComponent(S.project)}/scan`, f);
    await loadProject(S.project); toast('Scan asset added','ok'); });
});

// --- boot ------------------------------------------------------------------
(async function boot(){
  try{
    const prov = await api.get('/api/providers');
    // the Reconstruct dropdown lists RECONSTRUCTION backends only; generation
    // has its own panel so the two are never confused
    $('reconBackend').innerHTML = prov.reconstruction
      .filter(b => b.kind === 'reconstruction')
      .map(b => `<option value="${b.name}" ${b.available?'':'disabled'}>
        ${b.name}${b.available?'':' (not installed)'}</option>`).join('');
    const gen = prov.reconstruction.find(b => b.name === 'hunyuan3d_2mv');
    if(gen && !gen.available){
      $('genBtn').disabled = true;
      $('genStatus').textContent = 'Not installed: ' + gen.detail;
    }
    const planner = prov.ai.find(p=>p.kind==='planner');
    if(planner && !planner.available)
      toast(`Planner model unavailable: ${planner.detail}. Rules-only mode still works.`, 'err');
  }catch(e){ toast('Backend unreachable: '+e.message, 'err'); }
  await refreshProjects();
  viewer.setMode('orbit');
})();
