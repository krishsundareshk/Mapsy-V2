const elk = new ELK();
let selectedFile = null;
let currentDoc = null;
let keptSections = [];
let currentSecIdx = 0;
let tx = 40, ty = 40, scale = 1, graphBounds = { w: 800, h: 600 };

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const measureW = lbl => Math.min(260, Math.max(125, lbl.length * 7.6 + 32));
const applyTransform = () => document.getElementById('viewport').setAttribute('transform', `translate(${tx},${ty}) scale(${scale})`);

function zoomBy(f) { scale = Math.max(0.25, Math.min(2.5, scale * f)); applyTransform(); }
function fitView() {
  const wrap = document.getElementById('canvasWrap').getBoundingClientRect();
  scale = Math.min(1.1, Math.min((wrap.width - 80) / Math.max(graphBounds.w, 1), (wrap.height - 80) / Math.max(graphBounds.h, 1)));
  tx = (wrap.width - graphBounds.w * scale) / 2;
  ty = (wrap.height - graphBounds.h * scale) / 2;
  applyTransform();
}

function showHome() {
  document.getElementById('studioView').style.display = 'none';
  document.getElementById('homeView').style.display = 'flex';
  loadLibrary();
}
function showStudio() {
  document.getElementById('homeView').style.display = 'none';
  document.getElementById('studioView').style.display = 'flex';
}

const dropZone = document.getElementById('dropZone');
const pdfInput = document.getElementById('pdfFile');
function setPickedFile(f) {
  if (!f || !f.name.toLowerCase().endsWith('.pdf')) return alert('Please select a .pdf file.');
  selectedFile = f;
  document.getElementById('fileLabel').textContent = f.name;
}
pdfInput.addEventListener('change', e => { if (e.target.files[0]) setPickedFile(e.target.files[0]); });
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) setPickedFile(e.dataTransfer.files[0]);
});

document.getElementById('genBtn').addEventListener('click', async () => {
  if (!selectedFile) return alert('Drop or choose a PDF file first.');
  const btn = document.getElementById('genBtn');
  const pw = document.getElementById('progressWrap');
  const pm = document.getElementById('progressMsg');
  const steps = ['st1', 'st2', 'st3', 'st4'].map(id => document.getElementById(id));
  btn.disabled = true;
  pw.style.display = 'block';
  steps.forEach(s => s.className = 'step');

  let curStep = 0;
  const msgs = [
    'Parsing PDF into clean paragraphs…',
    'Routing document & detecting sections…',
    'Building Concept-Graph & embeddings…',
    'Generating grounded edge explanations (1 LLM call)…'
  ];
  const advance = () => {
    if (curStep > 0) steps[curStep - 1].className = 'step done';
    if (curStep < steps.length) {
      steps[curStep].className = 'step active';
      pm.textContent = msgs[curStep];
      curStep++;
    }
  };
  advance();
  const timer = setInterval(() => { if (curStep < steps.length) advance(); }, 4500);

  try {
    const fd = new FormData();
    fd.append('file', selectedFile);
    fd.append('model', document.getElementById('modelSelect').value);
    const res = await fetch('/api/generate', { method: 'POST', body: fd });
    const json = await res.json();
    if (!res.ok) throw new Error(json.detail || 'Generation failed');
    clearInterval(timer);
    steps.forEach(s => s.className = 'step done');
    pm.textContent = `Complete! Opening ${json.document.file_name}…`;
    setTimeout(() => { pw.style.display = 'none'; openDocument(json.document); }, 450);
  } catch (err) {
    clearInterval(timer);
    pm.textContent = 'Error: ' + err.message;
  } finally {
    btn.disabled = false;
  }
});

async function loadLibrary() {
  const res = await fetch('/api/documents');
  const docs = await res.json();
  document.getElementById('libCount').textContent = `${docs.length} document${docs.length === 1 ? '' : 's'}`;
  const grid = document.getElementById('libGrid');
  if (!docs.length) {
    grid.innerHTML = '<div class="empty-lib">No mind maps yet. Drop any PDF above to create your first interactive mind map.</div>';
    return;
  }
  grid.innerHTML = '';
  docs.forEach(d => {
    const card = document.createElement('div');
    card.className = 'doc-card';
    const r = d.route || {};
    const dt = (d.created_at || '').slice(0, 10);
    card.innerHTML = `
      <div class="doc-card-top">
        <span class="doc-badge">${esc(r.doc_case || 'document')}</span>
        <button class="del-btn" title="Delete document">×</button>
      </div>
      <div class="doc-title">${esc(d.file_name)}</div>
      <div class="doc-meta">
        <span>${d.section_count} sections</span><span>·</span>
        <span>${d.node_count} nodes</span><span>·</span>
        <span>${d.edge_count} edges</span>
      </div>
      <div class="doc-meta" style="font-size:11px;">
        <span>${esc(r.router || 'kev-0.8b')}</span>
        <span style="margin-left:auto;">${esc(dt)}</span>
      </div>`;
    card.querySelector('.del-btn').onclick = async e => {
      e.stopPropagation();
      if (!confirm(`Delete "${d.file_name}" from library?`)) return;
      await fetch(`/api/documents/${d.id}`, { method: 'DELETE' });
      loadLibrary();
    };
    card.onclick = async () => {
      const r2 = await fetch(`/api/documents/${d.id}`);
      if (r2.ok) openDocument(await r2.json());
    };
    grid.appendChild(card);
  });
}

function openDocument(doc) {
  currentDoc = doc;
  keptSections = (doc.sections || []).filter(s => !s.is_boilerplate && (s.nodes || []).length > 0);
  document.getElementById('studioDocTitle').textContent = doc.file_name;
  document.getElementById('studioCaseBadge').textContent = (doc.route && doc.route.doc_case) || 'document';
  document.getElementById('secCount').textContent = String(keptSections.length);
  document.getElementById('nodeSearch').value = '';

  const list = document.getElementById('sectionList');
  list.innerHTML = '';
  keptSections.forEach((s, i) => {
    const b = document.createElement('button');
    b.className = 'sec-btn' + (i === 0 ? ' active' : '');
    b.innerHTML = `<span class="stitle">${i + 1}. ${esc(s.title)}</span><span class="smeta">pp. ${s.page_range[0]}–${s.page_range[1]} · ${s.nodes.length} nodes · ${s.edges.length} edges</span>`;
    b.onclick = () => selectSection(i);
    list.appendChild(b);
  });
  showStudio();
  if (keptSections.length) selectSection(0);
}

function selectSection(idx, highlightNodeId = null) {
  currentSecIdx = idx;
  document.querySelectorAll('.sec-btn').forEach((el, i) => el.classList.toggle('active', i === idx));
  const sec = keptSections[idx];
  document.getElementById('globalRoleText').textContent = sec.global_role || `Section ${idx + 1} of ${keptSections.length}`;

  const nav = document.getElementById('navButtons');
  nav.innerHTML = '';
  if (idx > 0) {
    const pb = document.createElement('button');
    pb.textContent = `← ${keptSections[idx - 1].title}`;
    pb.onclick = () => selectSection(idx - 1);
    nav.appendChild(pb);
  }
  if (idx + 1 < keptSections.length) {
    const nb = document.createElement('button');
    nb.textContent = `${keptSections[idx + 1].title} →`;
    nb.onclick = () => selectSection(idx + 1);
    nav.appendChild(nb);
  }
  renderSection(sec, highlightNodeId);
}

function renderCitations(ids) {
  if (!ids || !ids.length) return '<div class="muted" style="margin-top:8px;">No cited paragraphs.</div>';
  const paras = currentDoc.paragraphs || {};
  return ids.map(id => {
    const p = paras[id];
    return `<div class="cite"><strong>${esc(id)}</strong>${p ? ` (p.${p.page}): ${esc(p.text.slice(0, 280))}` : ': (not found)'}</div>`;
  }).join('');
}

async function renderSection(sec, highlightNodeId = null) {
  const vp = document.getElementById('viewport');
  vp.innerHTML = '';
  const nodeMap = Object.fromEntries(sec.nodes.map(n => [n.id, n]));
  const xlinksByNode = {};
  (currentDoc.cross_links || []).forEach(xl => {
    (xlinksByNode[xl.source_node_id] = xlinksByNode[xl.source_node_id] || []).push(xl);
  });

  const elkGraph = {
    id: 'root',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': 'RIGHT',
      'elk.spacing.nodeNode': '34',
      'elk.layered.spacing.nodeNodeBetweenLayers': '120',
      'elk.edgeRouting': 'SPLINES'
    },
    children: sec.nodes.map(n => ({ id: n.id, width: measureW(n.label), height: 44 })),
    edges: sec.edges.map((e, i) => ({ id: `e${i}`, sources: [e.source], targets: [e.target] }))
  };
  const laid = await elk.layout(elkGraph);
  graphBounds = { w: laid.width || 800, h: laid.height || 600 };
  const pos = Object.fromEntries(laid.children.map(c => [c.id, c]));
  const NS = 'http://www.w3.org/2000/svg';

  sec.edges.forEach(e => {
    const s = pos[e.source], t = pos[e.target];
    if (!s || !t) return;
    const x1 = s.x + s.width, y1 = s.y + s.height / 2;
    const x2 = t.x, y2 = t.y + t.height / 2;
    const cx = (x1 + x2) / 2;
    const path = document.createElementNS(NS, 'path');
    path.setAttribute('d', `M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}`);
    path.setAttribute('class', 'edge-path');
    const showEdge = () => {
      document.querySelectorAll('.edge-path, .node-rect').forEach(el => el.classList.remove('selected'));
      path.classList.add('selected');
      document.getElementById('inspectorBody').innerHTML = `
        <div class="card">
          <span class="tag tag-red">EDGE · ${esc(e.relation)}</span>
          <div><strong>${esc(nodeMap[e.source]?.label || e.source)}</strong> → <strong>${esc(nodeMap[e.target]?.label || e.target)}</strong></div>
          <p style="margin-top:8px;">${esc(e.explanation || 'No explanation.')}</p>
          ${renderCitations(e.cited_paragraph_ids)}
        </div>`;
    };
    path.onclick = showEdge;
    vp.appendChild(path);

    const lw = Math.max(54, e.relation.length * 6.5 + 14);
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    const bg = document.createElementNS(NS, 'rect');
    bg.setAttribute('x', mx - lw / 2); bg.setAttribute('y', my - 10);
    bg.setAttribute('width', lw); bg.setAttribute('height', 20);
    bg.setAttribute('class', 'edge-label-bg');
    bg.onclick = showEdge;
    vp.appendChild(bg);

    const txt = document.createElementNS(NS, 'text');
    txt.setAttribute('x', mx); txt.setAttribute('y', my);
    txt.setAttribute('class', 'edge-label-txt');
    txt.textContent = e.relation;
    vp.appendChild(txt);
  });

  sec.nodes.forEach(n => {
    const c = pos[n.id];
    if (!c) return;
    const g = document.createElementNS(NS, 'g');
    const rect = document.createElementNS(NS, 'rect');
    rect.setAttribute('x', c.x); rect.setAttribute('y', c.y);
    rect.setAttribute('width', c.width); rect.setAttribute('height', c.height);
    rect.setAttribute('data-label', n.label.toLowerCase());
    rect.setAttribute('class', `node-rect node-d${Math.min(n.depth, 2)}` + (highlightNodeId === n.id ? ' selected' : ''));
    const xlinks = xlinksByNode[n.id] || [];
    const showNode = () => {
      document.querySelectorAll('.edge-path, .node-rect').forEach(el => el.classList.remove('selected'));
      rect.classList.add('selected');
      const xhtml = xlinks.length ? (
        '<div style="margin-top:10px;"><span class="tag tag-red">RELATED GLOBALLY</span>' +
        xlinks.map(xl => `<button class="xlink-btn" data-sec="${esc(xl.target_section_id)}" data-node="${esc(xl.target_node_id)}"><strong>${esc(xl.target_label)}</strong><div class="muted">in ${esc(xl.target_section_title)} (sim ${xl.similarity}) ↗</div></button>`).join('') +
        '</div>'
      ) : '';
      const body = document.getElementById('inspectorBody');
      body.innerHTML = `
        <div class="card">
          <span class="tag tag-blue">NODE · depth ${n.depth}</span>
          <div><strong>${esc(n.label)}</strong></div>
          ${xhtml}
          ${renderCitations(n.cited_paragraph_ids)}
        </div>`;
      body.querySelectorAll('.xlink-btn').forEach(btn => {
        btn.onclick = () => {
          const targetIdx = keptSections.findIndex(s => s.section_id === btn.dataset.sec);
          if (targetIdx >= 0) selectSection(targetIdx, btn.dataset.node);
        };
      });
    };
    rect.onclick = showNode;
    if (highlightNodeId === n.id) showNode();

    const txt = document.createElementNS(NS, 'text');
    txt.setAttribute('x', c.x + c.width / 2); txt.setAttribute('y', c.y + c.height / 2);
    txt.setAttribute('class', 'node-text');
    txt.textContent = n.label.length > 32 ? n.label.slice(0, 30) + '…' : n.label;
    g.appendChild(rect); g.appendChild(txt);
    if (xlinks.length) {
      const b = document.createElementNS(NS, 'text');
      b.setAttribute('x', c.x + c.width - 8); b.setAttribute('y', c.y + 12);
      b.setAttribute('text-anchor', 'end');
      b.setAttribute('class', 'xlink-badge');
      b.textContent = `↗${xlinks.length}`;
      g.appendChild(b);
    }
    vp.appendChild(g);
  });
  fitView();
}

document.getElementById('nodeSearch').addEventListener('input', e => {
  const q = e.target.value.trim().toLowerCase();
  document.querySelectorAll('.node-rect').forEach(r => {
    const lbl = r.getAttribute('data-label') || '';
    r.classList.toggle('dimmed', Boolean(q) && !lbl.includes(q));
  });
});

const wrap = document.getElementById('canvasWrap');
let dragging = false, sx = 0, sy = 0;
wrap.onmousedown = e => { dragging = true; sx = e.clientX - tx; sy = e.clientY - ty; };
window.onmouseup = () => { dragging = false; };
window.onmousemove = e => { if (!dragging) return; tx = e.clientX - sx; ty = e.clientY - sy; applyTransform(); };
wrap.onwheel = e => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.1 : 0.9); };

loadLibrary();

const sendBeat = () => fetch('/api/heartbeat', { method: 'POST', keepalive: true }).catch(() => {});
sendBeat();
setInterval(sendBeat, 5000);
window.addEventListener('pagehide', () => navigator.sendBeacon('/api/shutdown'));
