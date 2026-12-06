"""Deterministic HTML mind map renderer reading strictly from SQLite graph DB (ELKjs + interactive SVG)."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from mapsy.graph_db import DEFAULT_GRAPH_DB, connect_graph_db, load_document_graph


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48] or "section"


_SECTION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MAPSY — __TITLE__</title>
  <script src="https://cdn.jsdelivr.net/npm/elkjs@0.9.3/lib/elk.bundled.js"></script>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Inter', system-ui, -apple-system, sans-serif; background: #000000; color: #f4f4f5; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
    header { display: flex; align-items: center; gap: 14px; padding: 12px 20px; background: #09090b; border-bottom: 1px solid #232329; }
    header a { color: #38bdf8; text-decoration: none; font-size: 13px; font-weight: 600; }
    header h1 { font-size: 16px; font-weight: 700; color: #ffffff; }
    .pill { background: #121215; border: 1px solid #232329; color: #a1a1aa; padding: 3px 9px; border-radius: 999px; font-size: 11px; }
    .global-bar { display: flex; align-items: center; gap: 12px; padding: 8px 20px; background: #050508; border-bottom: 1px solid #232329; font-size: 12.5px; color: #d4d4d8; }
    .global-bar .g-tag { background: #1e1b4b; border: 1px solid #4338ca; color: #c7d2fe; padding: 2px 8px; border-radius: 4px; font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; white-space: nowrap; }
    .global-bar .nav { margin-left: auto; display: flex; gap: 8px; white-space: nowrap; }
    .global-bar .nav a { color: #38bdf8; text-decoration: none; font-size: 12px; background: #121215; padding: 3px 9px; border-radius: 6px; border: 1px solid #232329; }
    .global-bar .nav a:hover { border-color: #38bdf8; }
    .xlink-badge { fill: #f59e0b; font-size: 10px; font-weight: 700; pointer-events: none; }
    .xlink-item { display: block; text-decoration: none; color: #f4f4f5; background: #050507; border: 1px solid #232329; border-left: 3px solid #f59e0b; padding: 7px 10px; margin-top: 6px; border-radius: 5px; font-size: 12px; }
    .xlink-item:hover { border-color: #38bdf8; }
    .controls { margin-left: auto; display: flex; gap: 8px; }
    button { background: #121215; color: #f4f4f5; border: 1px solid #232329; border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
    button:hover { border-color: #38bdf8; color: #38bdf8; }
    main { flex: 1; display: flex; overflow: hidden; position: relative; }
    #canvasWrap { flex: 1; position: relative; overflow: hidden; cursor: grab; background-color: #000000; background-image: radial-gradient(circle at 1px 1px, #1c1c22 1px, transparent 0); background-size: 24px 24px; }
    #canvasWrap:active { cursor: grabbing; }
    svg { width: 100%; height: 100%; }
    .node-rect { rx: 10; ry: 10; stroke-width: 1.5; cursor: pointer; transition: filter 0.15s; }
    .node-rect:hover { filter: brightness(1.22); }
    .node-d0 { fill: #312e81; stroke: #818cf8; }
    .node-d1 { fill: #082f49; stroke: #38bdf8; }
    .node-d2 { fill: #141418; stroke: #52525b; }
    .node-text { fill: #fafafa; font-size: 12px; font-weight: 600; pointer-events: none; text-anchor: middle; dominant-baseline: central; }
    .edge-path { fill: none; stroke: #3f3f46; stroke-width: 2; cursor: pointer; transition: stroke 0.15s, stroke-width 0.15s; }
    .edge-path:hover, .edge-path.selected { stroke: #facc15; stroke-width: 3.2; }
    .edge-label-bg { fill: #09090b; stroke: #27272a; stroke-width: 1; rx: 4; cursor: pointer; }
    .edge-label-txt { fill: #a1a1aa; font-size: 10px; font-weight: 600; text-anchor: middle; dominant-baseline: central; pointer-events: none; }
    #drawer { width: 350px; background: #09090b; border-left: 1px solid #232329; padding: 16px; overflow-y: auto; }
    #drawer h2 { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #71717a; margin-bottom: 12px; }
    .card { background: #121215; border: 1px solid #232329; border-radius: 10px; padding: 12px; margin-bottom: 12px; font-size: 13px; line-height: 1.55; }
    .tag { display: inline-block; background: #0c4a6e; color: #bae6fd; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-bottom: 8px; }
    .cite { background: #050507; border-left: 3px solid #38bdf8; padding: 8px 10px; margin-top: 8px; border-radius: 4px; font-size: 12px; color: #d4d4d8; }
    .muted { color: #8b8b96; font-size: 12px; }
  </style>
</head>
<body>
  <header>
    <a href="index.html">← All Sections</a>
    <h1>__TITLE__</h1>
    <span class="pill">__DOC__ · pp. __PAGES__</span>
    <span class="pill">__COUNTS__</span>
    <div class="controls">
      <button onclick="zoomBy(1.2)">Zoom +</button>
      <button onclick="zoomBy(0.8)">Zoom −</button>
      <button onclick="fitView()">Fit</button>
    </div>
  </header>
  <div class="global-bar">
    <span class="g-tag">Global Context</span>
    <span>__GLOBAL_ROLE__</span>
    <div class="nav">__NAV_LINKS__</div>
  </div>
  <main>
    <div id="canvasWrap"><svg id="svg"><g id="viewport"></g></svg></div>
    <aside id="drawer">
      <h2>Inspector</h2>
      <div id="inspector" class="muted">Click any <strong>edge</strong> or <strong>node</strong> to inspect its relationship explanation and cited source paragraphs.</div>
    </aside>
  </main>
  <script>
    const DATA = __PAYLOAD__;
    const elk = new ELK();
    let tx = 40, ty = 40, scale = 1, graphBounds = { w: 800, h: 600 };

    function measureWidth(lbl) { return Math.min(260, Math.max(120, lbl.length * 7.6 + 30)); }
    function esc(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
    function applyTransform() { document.getElementById('viewport').setAttribute('transform', `translate(${tx},${ty}) scale(${scale})`); }
    function zoomBy(f) { scale = Math.max(0.25, Math.min(2.5, scale * f)); applyTransform(); }
    function fitView() {
      const wrap = document.getElementById('canvasWrap').getBoundingClientRect();
      scale = Math.min(1.1, Math.min((wrap.width - 80) / Math.max(graphBounds.w, 1), (wrap.height - 80) / Math.max(graphBounds.h, 1)));
      tx = (wrap.width - graphBounds.w * scale) / 2;
      ty = (wrap.height - graphBounds.h * scale) / 2;
      applyTransform();
    }

    function renderCitations(ids) {
      if (!ids || !ids.length) return '<div class="muted" style="margin-top:8px;">No cited paragraphs.</div>';
      return ids.map(id => {
        const p = DATA.paragraphs[id];
        return `<div class="cite"><strong>${esc(id)}</strong>${p ? ` (p.${p.page}): ${esc(p.text.slice(0, 280))}` : ': (not found)'}</div>`;
      }).join('');
    }

    async function render() {
      const nodeMap = Object.fromEntries(DATA.nodes.map(n => [n.id, n]));
      const elkGraph = {
        id: 'root',
        layoutOptions: {
          'elk.algorithm': 'layered',
          'elk.direction': 'RIGHT',
          'elk.spacing.nodeNode': '32',
          'elk.layered.spacing.nodeNodeBetweenLayers': '110',
          'elk.edgeRouting': 'SPLINES'
        },
        children: DATA.nodes.map(n => ({ id: n.id, width: measureWidth(n.label), height: 42 })),
        edges: DATA.edges.map((e, i) => ({ id: `e${i}`, sources: [e.source], targets: [e.target] }))
      };
      const laid = await elk.layout(elkGraph);
      graphBounds = { w: laid.width || 800, h: laid.height || 600 };
      const pos = Object.fromEntries(laid.children.map(c => [c.id, c]));
      const vp = document.getElementById('viewport');
      const NS = 'http://www.w3.org/2000/svg';

      // Edges first
      DATA.edges.forEach((e, i) => {
        const s = pos[e.source], t = pos[e.target];
        if (!s || !t) return;
        const x1 = s.x + s.width, y1 = s.y + s.height / 2;
        const x2 = t.x, y2 = t.y + t.height / 2;
        const cx = (x1 + x2) / 2;
        const path = document.createElementNS(NS, 'path');
        path.setAttribute('d', `M ${x1} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x2} ${y2}`);
        path.setAttribute('class', 'edge-path');
        const showEdge = () => {
          document.querySelectorAll('.edge-path').forEach(el => el.classList.remove('selected'));
          path.classList.add('selected');
          document.getElementById('inspector').innerHTML = `
            <div class="card">
              <span class="tag">EDGE · ${esc(e.relation)}</span>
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

      // Nodes on top
      DATA.nodes.forEach(n => {
        const c = pos[n.id];
        if (!c) return;
        const g = document.createElementNS(NS, 'g');
        const rect = document.createElementNS(NS, 'rect');
        rect.setAttribute('x', c.x); rect.setAttribute('y', c.y);
        rect.setAttribute('width', c.width); rect.setAttribute('height', c.height);
        rect.setAttribute('class', `node-rect node-d${Math.min(n.depth, 2)}`);
        const xlinks = (DATA.cross_links || {})[n.id] || [];
        rect.onclick = () => {
          const xhtml = xlinks.length ? (
            '<div style="margin-top:10px;"><span class="tag" style="background:#b45309;">RELATED GLOBALLY</span>' +
            xlinks.map(xl => `<a class="xlink-item" href="${esc(xl.href)}"><strong>${esc(xl.target_label)}</strong><div class="muted">in ${esc(xl.target_section_title)} (sim ${xl.similarity}) ↗</div></a>`).join('') +
            '</div>'
          ) : '';
          document.getElementById('inspector').innerHTML = `
            <div class="card">
              <span class="tag">NODE · depth ${n.depth}</span>
              <div><strong>${esc(n.label)}</strong></div>
              ${xhtml}
              ${renderCitations(n.cited_paragraph_ids)}
            </div>`;
        };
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

    // Pan & wheel zoom
    const wrap = document.getElementById('canvasWrap');
    let dragging = false, sx = 0, sy = 0;
    wrap.onmousedown = e => { dragging = true; sx = e.clientX - tx; sy = e.clientY - ty; };
    window.onmouseup = () => { dragging = false; };
    window.onmousemove = e => { if (!dragging) return; tx = e.clientX - sx; ty = e.clientY - sy; applyTransform(); };
    wrap.onwheel = e => { e.preventDefault(); zoomBy(e.deltaY < 0 ? 1.1 : 0.9); };

    render();
  </script>
</body>
</html>
"""


def render_document_html_pages(
    doc_id: int,
    out_dir: str | Path,
    db_path: str | Path = DEFAULT_GRAPH_DB,
) -> list[Path]:
    """Read a document from SQLite graph DB and render one standalone HTML page per section + index.html."""
    with connect_graph_db(db_path) as conn:
        doc = load_document_graph(conn, doc_id)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    cards_html: list[str] = []

    kept_sections = [s for s in doc["sections"] if not s["is_boilerplate"] and s["nodes"]]
    sid_to_fname = {s["section_id"]: f"{i:02d}_{_slug(s['title'])}.html" for i, s in enumerate(kept_sections, 1)}

    # Index cross-links by source_node_id with resolved target href
    xlinks_by_node: dict[str, list[dict[str, Any]]] = {}
    for xl in doc.get("cross_links") or []:
        href = sid_to_fname.get(xl["target_section_id"])
        if not href:
            continue
        xlinks_by_node.setdefault(xl["source_node_id"], []).append({
            "target_section_title": xl["target_section_title"],
            "target_label": xl["target_label"],
            "similarity": xl["similarity"],
            "href": href,
        })

    for idx, sec in enumerate(kept_sections):
        kept_idx = idx + 1
        fname = sid_to_fname[sec["section_id"]]
        fpath = out / fname

        nav_parts = []
        if idx > 0:
            prev_s = kept_sections[idx - 1]
            nav_parts.append(f'<a href="{sid_to_fname[prev_s["section_id"]]}">← {html.escape(prev_s["title"])}</a>')
        if idx + 1 < len(kept_sections):
            next_s = kept_sections[idx + 1]
            nav_parts.append(f'<a href="{sid_to_fname[next_s["section_id"]]}">{html.escape(next_s["title"])} →</a>')

        cited_ids = {cid for n in sec["nodes"] for cid in n["cited_paragraph_ids"]} | {
            cid for e in sec["edges"] for cid in e["cited_paragraph_ids"]
        }
        sec_xlinks = {n["id"]: xlinks_by_node[n["id"]] for n in sec["nodes"] if n["id"] in xlinks_by_node}
        payload = {
            "nodes": sec["nodes"],
            "edges": sec["edges"],
            "cross_links": sec_xlinks,
            "paragraphs": {cid: doc["paragraphs"][cid] for cid in cited_ids if cid in doc["paragraphs"]},
        }
        page_html = (
            _SECTION_HTML
            .replace("__TITLE__", html.escape(sec["title"]))
            .replace("__DOC__", html.escape(doc["file_name"]))
            .replace("__PAGES__", f"{sec['page_range'][0]}–{sec['page_range'][1]}")
            .replace("__COUNTS__", f"{len(sec['nodes'])} nodes · {len(sec['edges'])} edges")
            .replace("__GLOBAL_ROLE__", html.escape(sec.get("global_role") or f"Section {kept_idx} of {len(kept_sections)}"))
            .replace("__NAV_LINKS__", "".join(nav_parts))
            .replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
        )
        fpath.write_text(page_html, encoding="utf-8")
        written.append(fpath)
        cards_html.append(
            f'<a class="card" href="{fname}"><h3>{kept_idx}. {html.escape(sec["title"])}</h3>'
            f'<div class="meta">Pages {sec["page_range"][0]}–{sec["page_range"][1]} · {len(sec["nodes"])} nodes · {len(sec["edges"])} edges</div>'
            f'<div class="meta" style="margin-top:6px;color:#cbd5e1;">{html.escape(sec.get("global_role") or "")}</div></a>'
        )

    index_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>MAPSY — {html.escape(doc['title'])}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; padding: 32px; max-width: 960px; margin: 0 auto; }}
  h1 {{ color: #38bdf8; margin-bottom: 6px; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }}
  .card {{ display: block; text-decoration: none; color: inherit; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  .card:hover {{ border-color: #38bdf8; }}
  .card h3 {{ font-size: 15px; margin-bottom: 6px; color: #f8fafc; }}
  .meta {{ font-size: 12px; color: #94a3b8; }}
</style></head>
<body>
  <h1>{html.escape(doc['title'])}</h1>
  <div class="sub">{html.escape(doc['file_name'])} · Router: {html.escape(str(doc['route'].get('router', 'kev-0.8b')))} · Case: {html.escape(str(doc['route'].get('doc_case')))} · Strategy: {html.escape(str(doc['route'].get('topic_strategy')))}</div>
  <div class="grid">{''.join(cards_html)}</div>
</body></html>"""
    idx_path = out / "index.html"
    idx_path.write_text(index_html, encoding="utf-8")
    written.insert(0, idx_path)
    return written
