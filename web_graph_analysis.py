#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Web phân tích đồ thị Wikipedia Talk: load toàn bộ edges_filtered.csv, visualize mạng,
thống kê mạng (hướng/vô hướng, bậc), các độ đo trung tâm và chỉ số đồ thị, bảng từng user,
sắp xếp và biểu đồ cho từng độ đo.

Chạy:
    python web_graph_analysis.py --host 127.0.0.1 --port 5001
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import networkx as nx
from flask import Flask, render_template_string, request

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EDGES_CSV = BASE_DIR / "edges_filtered.csv"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

STATE: Dict[str, Any] | None = None


def _safe_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None


def load_edges(csv_path: Path) -> Tuple[List[Tuple[str, str, str, str]], List[str], Dict[Tuple[str, str], int]]:
    edges: List[Tuple[str, str, str, str]] = []
    nodes_set = set()
    pair_w: Dict[Tuple[str, str], int] = defaultdict(int)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = str(row.get("u", row.get("\ufeffu", "")) or "").strip()
            v = str(row.get("v", "") or "").strip()
            t = str(row.get("t", "") or "").strip()
            revid = str(row.get("revid", "") or "").strip()
            if not u or not v:
                continue
            edges.append((u, v, t, revid))
            nodes_set.add(u)
            nodes_set.add(v)
            pair_w[(u, v)] += 1
    nodes = sorted(nodes_set)
    return edges, nodes, dict(pair_w)


def build_graphs(edges: List[Tuple[str, str, str, str]], pair_w: Dict[Tuple[str, str], int]):
    G = nx.DiGraph()
    # add nodes from edges
    for u, v, _, _ in edges:
        if not G.has_node(u):
            G.add_node(u)
        if not G.has_node(v):
            G.add_node(v)
    for (u, v), w in pair_w.items():
        G.add_edge(u, v, weight=int(w))
    return G


def compute_global(G: nx.DiGraph, pair_w: Dict[Tuple[str, str], int]) -> Dict[str, Any]:
    n = G.number_of_nodes()
    m_dir = G.number_of_edges()
    total_interactions = sum(pair_w.values())

    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    density_dir = float(nx.density(G)) if n > 1 else 0.0

    # degree stats
    def stats(vals):
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0}
        arr = np.array(vals, dtype=float)
        return {"min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean())}

    global_info = {
        "num_nodes": n,
        "num_directed_edges": m_dir,
        "total_interactions": int(total_interactions),
        "is_directed": True,
        "is_multigraph_collapsed": True,
        "density_directed": density_dir,
        "avg_in_degree": float(np.mean(list(in_deg.values()))) if in_deg else 0.0,
        "avg_out_degree": float(np.mean(list(out_deg.values()))) if out_deg else 0.0,
        "max_in_degree": int(max(in_deg.values())) if in_deg else 0,
        "max_out_degree": int(max(out_deg.values())) if out_deg else 0,
        "in_degree_stats": stats(list(in_deg.values())),
        "out_degree_stats": stats(list(out_deg.values())),
    }
    node_community: Dict[str, int] = {}
    return global_info, node_community
def compute_centralities(G: nx.DiGraph) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    notes: Dict[str, str] = {}
    nodes = list(G.nodes())

    # Degree (directed)
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    deg_total_dir = {v: in_deg.get(v, 0) + out_deg.get(v, 0) for v in nodes}

    # Degree centrality (normalized) on directed graph
    try:
        in_deg_cent = nx.in_degree_centrality(G)
        out_deg_cent = nx.out_degree_centrality(G)
    except Exception:
        in_deg_cent = {v: 0.0 for v in nodes}
        out_deg_cent = {v: 0.0 for v in nodes}

    # Closeness (directed)
    try:
        closeness = nx.closeness_centrality(G)
        notes["closeness"] = "Closeness centrality tính trên đồ thị có hướng G."
    except Exception as e:
        closeness = {v: 0.0 for v in nodes}
        notes["closeness"] = f"Lỗi closeness: {e}"

    # Harmonic centrality (directed)
    try:
        harmonic = nx.harmonic_centrality(G)
        notes["harmonic"] = "Harmonic centrality tính trên đồ thị có hướng G (phù hợp đồ thị không liên thông mạnh)."
    except Exception as e:
        harmonic = {v: 0.0 for v in nodes}
        notes["harmonic"] = f"Lỗi harmonic: {e}"

    # Betweenness (directed)
    try:
        betweenness = nx.betweenness_centrality(G, normalized=True)
        notes["betweenness"] = "Betweenness centrality tính trên đồ thị có hướng G (chuẩn hoá)."
    except Exception as e:
        betweenness = {v: 0.0 for v in nodes}
        notes["betweenness"] = f"Lỗi betweenness: {e}"

    # Eigenvector (directed)
    eigenvector: Dict[str, float] = {v: 0.0 for v in nodes}
    try:
        eigenvector = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
        notes["eigenvector"] = "Eigenvector centrality tính trên đồ thị có hướng G (có trọng số)."
    except Exception:
        try:
            eigenvector = nx.eigenvector_centrality_numpy(G, weight="weight")
            notes["eigenvector"] = "Eigenvector centrality (numpy) tính trên đồ thị có hướng G (có trọng số)."
        except Exception as e:
            eigenvector = {v: 0.0 for v in nodes}
            notes["eigenvector"] = f"Lỗi eigenvector (có hướng): {e}"

    # Katz (directed)
    katz: Dict[str, float] = {v: 0.0 for v in nodes}
    try:
        katz = nx.katz_centrality_numpy(G, weight="weight")
        notes["katz"] = "Katz centrality (numpy) tính trên đồ thị có hướng G (có trọng số)."
    except Exception:
        try:
            katz = nx.katz_centrality(G, alpha=0.001, beta=1.0, max_iter=2000, weight="weight")
            notes["katz"] = "Katz centrality (power iteration) tính trên đồ thị có hướng G (alpha=0.001)."
        except Exception as e:
            katz = {v: 0.0 for v in nodes}
            notes["katz"] = f"Lỗi katz: {e}"

    # PageRank (directed)
    try:
        pagerank = nx.pagerank(G, weight="weight")
        notes["pagerank"] = "PageRank tính trên đồ thị có hướng G (có trọng số)."
    except Exception as e:
        pagerank = {v: 0.0 for v in nodes}
        notes["pagerank"] = f"Lỗi pagerank: {e}"

    # HITS (directed)
    try:
        hubs, authorities = nx.hits(G, max_iter=1000, normalized=True)
        notes["hits"] = "HITS (hub/authority) tính trên đồ thị có hướng G."
    except Exception as e:
        hubs = {v: 0.0 for v in nodes}
        authorities = {v: 0.0 for v in nodes}
        notes["hits"] = f"Lỗi HITS: {e}"

    # assemble per-node (directed measures only)
    per: Dict[str, Dict[str, Any]] = {}
    for v in nodes:
        per[v] = {
            "user": v,
            "in_degree": int(in_deg.get(v, 0)),
            "out_degree": int(out_deg.get(v, 0)),
            "total_degree": int(deg_total_dir.get(v, 0)),
            "in_degree_centrality": _safe_float(in_deg_cent.get(v, 0.0)),
            "out_degree_centrality": _safe_float(out_deg_cent.get(v, 0.0)),
            "closeness": _safe_float(closeness.get(v, 0.0)),
            "harmonic": _safe_float(harmonic.get(v, 0.0)),
            "betweenness": _safe_float(betweenness.get(v, 0.0)),
            "eigenvector": _safe_float(eigenvector.get(v, 0.0)),
            "katz": _safe_float(katz.get(v, 0.0)),
            "pagerank": _safe_float(pagerank.get(v, 0.0)),
            "hub": _safe_float(hubs.get(v, 0.0)),
            "authority": _safe_float(authorities.get(v, 0.0)),
        }
    return per, notes
def build_graph_payload(G: nx.DiGraph, per: Dict[str, Dict[str, Any]], interactions: List[Tuple[str, str, str, str]]):
    # Node payload with attributes for client-side filtering/visualization (directed)
    nodes_payload = []
    for v in G.nodes():
        p = per.get(v, {})
        td = int(p.get("total_degree", 0) or 0)
        nodes_payload.append({
            "id": v,
            "label": v,
            "value": td,
            "in_degree": int(p.get("in_degree", 0) or 0),
            "out_degree": int(p.get("out_degree", 0) or 0),
            "total_degree": td,
            "pagerank": float(p.get("pagerank", 0.0) or 0.0),
            "betweenness": float(p.get("betweenness", 0.0) or 0.0),
            "title": (
                f"{v}\nIn: {p.get('in_degree',0)} | Out: {p.get('out_degree',0)} | Tổng: {td}\n"
                f"PageRank: {p.get('pagerank',0):.6g} | Betweenness: {p.get('betweenness',0):.6g}"
            ),
        })

    # Raw interactions with timestamps for time filtering in the browser
    import datetime as _dt
    raw_edges = []
    ts_vals = []
    for u, v, t, revid in interactions:
        ts_ms = None
        t_str = str(t)
        try:
            # handle ISO timestamps like 2026-10-20T05:25:56+00:00 / Z
            t_norm = t_str.replace("Z", "+00:00")
            ts_ms = int(_dt.datetime.fromisoformat(t_norm).timestamp() * 1000)
        except Exception:
            ts_ms = None
        raw_edges.append({"from": u, "to": v, "t": t_str, "ts": ts_ms, "revid": str(revid)})
        if ts_ms is not None:
            ts_vals.append(ts_ms)

    time_min_ms = min(ts_vals) if ts_vals else None
    time_max_ms = max(ts_vals) if ts_vals else None

    return {
        "nodes": nodes_payload,
        "raw_edges": raw_edges,
        "time_min_ms": time_min_ms,
        "time_max_ms": time_max_ms,
        "total_interactions": len(interactions),
    }


METRIC_DEFS = [
    ("in_degree", "Degree (In)", "Bậc vào (in-degree) trên đồ thị có hướng."),
    ("out_degree", "Degree (Out)", "Bậc ra (out-degree) trên đồ thị có hướng."),
    ("total_degree", "Degree (Tổng)", "Tổng bậc có hướng = in + out."),
    ("closeness", "Closeness", "Closeness centrality trên đồ thị có hướng."),
    ("harmonic", "Harmonic", "Harmonic centrality trên đồ thị có hướng."),
    ("betweenness", "Betweenness", "Betweenness centrality trên đồ thị có hướng."),
    ("eigenvector", "Eigenvector", "Eigenvector centrality trên đồ thị có hướng."),
    ("katz", "Katz", "Katz centrality trên đồ thị có hướng."),
    ("pagerank", "PageRank", "PageRank trên đồ thị có hướng."),
    ("hub", "HITS (Hub)", "Điểm Hub của HITS trên đồ thị có hướng."),
    ("authority", "HITS (Authority)", "Điểm Authority của HITS trên đồ thị có hướng."),
]


def chart_data(per: Dict[str, Dict[str, Any]], key: str, topn: int = 20):
    rows = []
    for user, p in per.items():
        val = p.get(key)
        if val is None:
            continue
        try:
            fv = float(val)
            if math.isnan(fv) or math.isinf(fv):
                continue
            rows.append((user, fv))
        except Exception:
            continue
    rows.sort(key=lambda x: x[1], reverse=True)
    top = rows[:topn]
    vals = [v for _, v in rows]
    # histogram bins
    hist_labels = []
    hist_counts = []
    if vals:
        arr = np.array(vals, dtype=float)
        bins = min(20, max(5, int(math.sqrt(len(arr)))))
        counts, edges = np.histogram(arr, bins=bins)
        for i in range(len(counts)):
            hist_labels.append(f"{edges[i]:.3g}–{edges[i+1]:.3g}")
            hist_counts.append(int(counts[i]))
    return {
        "top_labels": [u for u, _ in top],
        "top_values": [v for _, v in top],
        "hist_labels": hist_labels,
        "hist_counts": hist_counts,
        "count": len(vals),
    }


def build_state(csv_path: Path) -> Dict[str, Any]:
    edges, nodes, pair_w = load_edges(csv_path)
    G = build_graphs(edges, pair_w)
    global_info, node_community = compute_global(G, pair_w)
    per, notes = compute_centralities(G)
    users = list(per.values())
    # default sort by pagerank desc
    users.sort(key=lambda x: (x.get("pagerank") or 0.0), reverse=True)
    graph_payload = build_graph_payload(G, per, edges)
    charts = {key: chart_data(per, key, topn=20) for key, _, _ in METRIC_DEFS}
    return {
        "csv_path": str(csv_path),
        "global": global_info,
        "notes": notes,
        "users": users,
        "per": per,
        "metric_defs": METRIC_DEFS,
        "charts": charts,
        "graph": graph_payload,
    }


def get_state(csv_path: Path) -> Dict[str, Any]:
    global STATE
    if STATE is None or STATE.get("csv_path") != str(csv_path):
        STATE = build_state(csv_path)
    return STATE


TEMPLATE = r"""
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Phân tích đồ thị Wikipedia Talk</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    :root { --bg:#ffffff; --card:#fff; --text:#14213d; --muted:#5c677d; --line:#d9e2ec; --accent:#1565c0; --accent2:#00897b; }
    *{box-sizing:border-box}
    body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--text)}
    .wrap{max-width:1400px;margin:0 auto;padding:20px}
    h1{margin:0 0 6px;font-size:28px}
    h2{margin:0 0 10px;font-size:19px}
    h3{margin:12px 0 8px;font-size:16px}
    p{color:var(--muted);line-height:1.5}
    .grid{display:grid;gap:14px}
    .g4{grid-template-columns:repeat(4,minmax(0,1fr))}
    .g3{grid-template-columns:repeat(3,minmax(0,1fr))}
    .g2{grid-template-columns:repeat(2,minmax(0,1fr))}
    .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;box-shadow:0 8px 24px rgba(20,33,61,.05)}
    .stat{padding:10px;border:1px solid var(--line);border-radius:10px;background:#fbfdff}
    .stat .k{font-size:12px;color:var(--muted)}
    .stat .v{font-size:20px;font-weight:700;margin-top:4px}
    .badge{display:inline-block;padding:4px 10px;border-radius:999px;background:#eaf3ff;color:#0d47a1;font-size:12px;margin:2px 6px 2px 0}
    .mono{font-family:Consolas,monospace}
    #network{height:620px;border:1px solid var(--line);border-radius:12px;background:#fff}
    table{width:100%;border-collapse:collapse;font-size:13px}
    th,td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
    th{position:sticky;top:0;background:#f8fbff;cursor:pointer;user-select:none}
    tr:hover td{background:#f7fbff}
    .table-wrap{max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:12px}
    input,select,button{padding:9px 10px;border-radius:10px;border:1px solid var(--line);font-size:14px}
    button{background:var(--accent);color:#fff;border:none;cursor:pointer;font-weight:600}
    button.alt{background:#455a64}
    .controls{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;align-items:end;margin-bottom:10px}
    .chart-box{height:260px}
    .small{font-size:12px;color:var(--muted)}
    .metric-card canvas{max-height:260px}
    .pill{display:inline-block;padding:2px 8px;border-radius:999px;background:#e8f5e9;color:#1b5e20;font-size:12px}
    .err{color:#b71c1c}
    .top-nav{display:flex;gap:10px;align-items:center;justify-content:space-between;margin-bottom:12px;flex-wrap:wrap;padding:10px 12px;border:1px solid var(--line);border-radius:12px;background:#f8fbff}
    .top-nav a{display:inline-block;padding:8px 12px;border-radius:10px;border:1px solid var(--line);background:#eef6ff;color:#0d47a1;text-decoration:none;font-weight:600}
    .top-nav a:hover{background:#e3f2fd}
    .tab-bar{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0;position:sticky;top:0;z-index:20;background:rgba(255,255,255,.96);backdrop-filter:saturate(140%) blur(4px);padding:10px 0;border-bottom:1px solid var(--line)}
    .tab-btn{padding:10px 14px;border-radius:10px;border:1px solid var(--line);background:#f7fbff;color:#234;cursor:pointer;font-weight:600}
    .tab-btn.active{background:var(--accent);color:#fff;border-color:var(--accent)}
    .tab-panel{display:none}
    .tab-panel.active{display:block}
    @media (max-width:1000px){.g4,.g3,.g2,.controls{grid-template-columns:1fr} #network{height:420px}}
  </style>
</head>
<body>
<div class="wrap">
  <div class="top-nav">
    <a href="http://127.0.0.1:5000/" target="_blank" rel="noopener">Mở Dự đoán liên kết</a>
    <span class="small">Liên kết nhanh sang trang dự đoán liên kết (Wikipedia Talk)</span>
  </div>
  <h1>Phân tích & Trực quan hóa đồ thị Wikipedia Talk</h1>
  <p>
    Dữ liệu: <span class="mono">{{ csv_path }}</span>. Nguồn tương tác dạng <code>u → v</code> tại thời điểm <code>t</code> (revid).
    Đồ thị gốc là <b>có hướng</b> (directed temporal network) và được gộp các tương tác lặp (u→v) thành trọng số cạnh.
  </p>

    <div class="card" style="margin-bottom:14px">
    <div class="grid g4">
      <div class="stat"><div class="k">Nodes (tất cả user)</div><div class="v">{{ g.num_nodes }}</div></div>
      <div class="stat"><div class="k">Cạnh có hướng (unique u→v)</div><div class="v">{{ g.num_directed_edges }}</div></div>
      <div class="stat"><div class="k">Tổng tương tác (dòng)</div><div class="v">{{ g.total_interactions }}</div></div>
      <div class="stat"><div class="k">Mật độ (có hướng)</div><div class="v">{{ '%.6g'|format(g.density_directed) }}</div></div>
    </div>
  </div>


  <div class="tab-bar" id="tabBar">
    <button type="button" class="tab-btn active" data-tab="overview" onclick="showTab('overview')">1. Thông tin mạng</button>
    <button type="button" class="tab-btn" data-tab="graph" onclick="showTab('graph')">2. Trực quan hóa đồ thị</button>
    <button type="button" class="tab-btn" data-tab="global" onclick="showTab('global')">3. Chỉ số toàn cục</button>
    <button type="button" class="tab-btn" data-tab="users" onclick="showTab('users')">4. Bảng độ đo user</button>
    <button type="button" class="tab-btn" data-tab="charts" onclick="showTab('charts')">5. Biểu đồ độ đo</button>
  </div>

  <div class="tab-panel active" id="tab-overview" data-tab-panel="overview">
  <div class="card" style="margin-bottom:14px">
    <h2>1) Thông tin mạng (Network)</h2>
    <p>
      <span class="badge">Có hướng: Có (u → v)</span>
      <span class="badge">Mạng thời gian (temporal): có thời gian t cho mỗi tương tác</span>
      <span class="badge">Gộp tương tác lặp theo trọng số: Có</span>
    </p>
    <div class="grid g2">
      <div>
        <h3>Bậc (Degree, có hướng)</h3>
        <ul>
          <li>In-degree TB: <b>{{ '%.4f'|format(g.avg_in_degree) }}</b> (max {{ g.max_in_degree }})</li>
          <li>Out-degree TB: <b>{{ '%.4f'|format(g.avg_out_degree) }}</b> (max {{ g.max_out_degree }})</li>
        </ul>
      </div>
      <div>
        <h3>Mật độ (có hướng)</h3>
        <ul>
          <li>Density (có hướng): <b>{{ '%.6g'|format(g.density_directed) }}</b></li>
          <li>Nodes: <b>{{ g.num_nodes }}</b> — Cạnh có hướng: <b>{{ g.num_directed_edges }}</b> — Tương tác: <b>{{ g.total_interactions }}</b></li>
        </ul>
      </div>
    </div>
  
  </div>

  </div>

  <div class="tab-panel" id="tab-graph" data-tab-panel="graph">
  <div class="card" style="margin-bottom:14px">
    <h2>2) Trực quan hóa đồ thị (node & cạnh) — lọc theo thời gian & điều kiện</h2>
    <p>Hiển thị đồ thị tương tác <b>có hướng</b> (u → v) theo thời gian từ <span class="mono">{{ csv_path }}</span>. Kéo/thả, zoom; màu node theo cộng đồng. Có thể chọn khoảng thời gian và lọc để xem mạng tương ứng.</p>

    <div class="controls" style="grid-template-columns:repeat(4,minmax(0,1fr)); margin-bottom:8px">
      <div>
        <label>Từ thời gian (trong dữ liệu)</label><br/>
        <select id="timeStartIdx" onchange="updateTimeLabels()" style="width:100%"></select>
        <div class="small"><span id="timeFromLabel">-</span></div>
      </div>
      <div>
        <label>Đến thời gian (trong dữ liệu)</label><br/>
        <select id="timeEndIdx" onchange="updateTimeLabels()" style="width:100%"></select>
        <div class="small"><span id="timeToLabel">-</span></div>
      </div>
      <div>
        <label>Tìm / focus user</label><br/>
        <input id="graphSearch" type="text" placeholder="nhập tên user (chứa)..." style="width:100%" />
      </div>
      <div>
        <label>Bậc tổng tối thiểu (toàn mạng, in+out)</label><br/>
        <input id="minDegree" type="number" min="0" value="0" style="width:100%" />
      </div>
      <div>
        <label>Trọng số cạnh tối thiểu (trong khoảng thời gian)</label><br/>
        <input id="minEdgeWeight" type="number" min="1" value="1" style="width:100%" />
      </div>
      <div>
        <label>Tối đa node hiển thị</label><br/>
        <input id="maxNodes" type="number" min="1" value="300" style="width:100%" />
      </div>
    </div>
<div style="margin-bottom:8px; display:flex; gap:8px; flex-wrap:wrap; align-items:center">
      <label class="small"><input type="checkbox" id="showLabels" checked /> Hiện nhãn</label>
      <label class="small"><input type="checkbox" id="focusOnly" /> Chỉ hiện user khớp tìm kiếm & lân cận</label>
      <button type="button" onclick="applyGraphFilters()">Áp dụng lọc</button>
      <button type="button" class="alt" onclick="resetGraphFilters()">Toàn bộ thời gian / Reset</button>
      <button type="button" class="alt" onclick="togglePhysics()" id="physBtn">Tắt physics</button>
      <button type="button" class="alt" onclick="fitNetwork()">Fit</button>
    </div>
    <p class="small">
      <span class="badge">Khoảng thời gian dữ liệu</span> <span id="timeBoundsLabel"></span>
      &nbsp; <span class="badge">Đang chọn</span> <span id="timeSelectionLabel"></span>
      &nbsp; <span class="badge">Đang hiển thị</span> <span id="graphStats">-</span>
      <br/><span class="small">Thời gian lọc theo đúng các mốc tương tác có trong bộ dữ liệu (chọn mốc rồi bấm "Áp dụng lọc"). Mạng hiển thị có hướng (u → v). Mẹo: thu hẹp thời gian/bậc hoặc giảm "Tối đa node" để xem rõ hơn.</span>
    </p>
    <div id="network"></div>
  </div>

  </div>

  <div class="tab-panel" id="tab-global" data-tab-panel="global">
  <div class="card" style="margin-bottom:14px">
    <h2>3) Chỉ số toàn cục & ghi chú tính toán (có hướng)</h2>
    <div class="grid g2">
      <div>
        <table>
          <tr><th>Chỉ số</th><th>Giá trị</th></tr>
          <tr><td>Nodes</td><td>{{ g.num_nodes }}</td></tr>
          <tr><td>Cạnh có hướng (unique u→v)</td><td>{{ g.num_directed_edges }}</td></tr>
          <tr><td>Tổng tương tác</td><td>{{ g.total_interactions }}</td></tr>
          <tr><td>Density (có hướng)</td><td>{{ '%.8g'|format(g.density_directed) }}</td></tr>
          <tr><td>In-degree trung bình</td><td>{{ '%.8g'|format(g.avg_in_degree) }}</td></tr>
          <tr><td>Out-degree trung bình</td><td>{{ '%.8g'|format(g.avg_out_degree) }}</td></tr>
          <tr><td>In-degree lớn nhất</td><td>{{ g.max_in_degree }}</td></tr>
          <tr><td>Out-degree lớn nhất</td><td>{{ g.max_out_degree }}</td></tr>
        </table>
      </div>
      <div>
        <h3>Ghi chú theo độ đo (có hướng)</h3>
        <ul class="small">
          {% for k,v in notes.items() %}
          <li><b>{{ k }}</b>: {{ v }}</li>
          {% endfor %}
        </ul>
        <p class="small">Đã bỏ các chỉ số/độ đo vô hướng theo yêu cầu (bài toán mạng có hướng).</p>
      </div>
    </div>
  </div>

  </div>

  <div class="tab-panel" id="tab-users" data-tab-panel="users">
  <div class="card" style="margin-bottom:14px">
  <h2>4) Bảng độ đo theo từng user (sắp xếp được)</h2>
    <div class="controls">
      <div>
        <label>Tìm user</label><br/>
        <input id="userSearch" type="text" placeholder="tên user..." oninput="renderUserTable()" style="width:100%" />
      </div>
      <div>
        <label>Sắp xếp theo</label><br/>
        <select id="sortKey" onchange="renderUserTable()" style="width:100%"></select>
      </div>
      <div>
        <label>Thứ tự</label><br/>
        <select id="sortDir" onchange="renderUserTable()" style="width:100%">
          <option value="desc">Giảm dần</option>
          <option value="asc">Tăng dần</option>
        </select>
      </div>
      <div>
        <label>Hiển thị tối đa</label><br/>
        <input id="rowLimit" type="text" value="100" oninput="renderUserTable()" style="width:100%" />
      </div>
      <div>
        <button type="button" onclick="resetUserTable()" style="width:100%">Reset</button>
      </div>
    </div>
    <p class="small">Bấm vào tiêu đề cột để sắp xếp nhanh. Giá trị rỗng = không xác định/không áp dụng.</p>
    <div class="table-wrap">
      <table id="userTable">
        <thead><tr id="userHead"></tr></thead>
        <tbody id="userBody"></tbody>
      </table>
    </div>
    <p class="small">Đang hiển thị: <span id="userShown">0</span> / {{ g.num_nodes }} user</p>
  </div>
  </div>
  </div>

  <div class="tab-panel" id="tab-charts" data-tab-panel="charts">
  <div class="card">
    <h2>5) Biểu đồ từng độ đo</h2>
    <p>Mỗi độ đo có biểu đồ Top user và phân bố (histogram). Có thể chọn độ đo để xem.</p>
    <div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px">
      <select id="metricSelect" onchange="renderMetricChart()"></select>
      <span id="metricDesc" class="small"></span>
    </div>
    <div class="grid g2">
      <div>
        <h3>Top 20 user</h3>
        <div class="chart-box"><canvas id="topChart"></canvas></div>
      </div>
      <div>
        <h3>Phân bố (histogram)</h3>
        <div class="chart-box"><canvas id="histChart"></canvas></div>
      </div>
    </div>
    <h3 style="margin-top:14px">Bảng xếp hạng theo độ đo đã chọn</h3>
    <div class="table-wrap" style="max-height:360px">
      <table>
        <thead><tr><th>#</th><th>User</th><th>Giá trị</th></tr></thead>
        <tbody id="metricRankBody"></tbody>
      </table>
    </div>
  </div>

  </div>


</div>

<script>
const GRAPH = {{ graph_json|safe }};
const USERS = {{ users_json|safe }};
const METRICS = {{ metrics_json|safe }};
const CHARTS = {{ charts_json|safe }};

const columns = [
  {key:'user', label:'User', type:'str'},
  {key:'in_degree', label:'In-degree', type:'num'},
  {key:'out_degree', label:'Out-degree', type:'num'},
  {key:'total_degree', label:'Degree (Tổng)', type:'num'},
  {key:'closeness', label:'Closeness', type:'num'},
  {key:'harmonic', label:'Harmonic', type:'num'},
  {key:'betweenness', label:'Betweenness', type:'num'},
  {key:'eigenvector', label:'Eigenvector', type:'num'},
  {key:'katz', label:'Katz', type:'num'},
  {key:'pagerank', label:'PageRank', type:'num'},
  {key:'hub', label:'HITS Hub', type:'num'},
  {key:'authority', label:'HITS Authority', type:'num'},
];

let sortState = {key:'pagerank', dir:'desc'};
let network = null, physicsOn = true, nodesDS = null, edgesDS = null;
let topChartObj = null, histChartObj = null;
const RAW_EDGES = GRAPH.raw_edges || [];
const TIME_EVENTS = RAW_EDGES.slice().filter(e => e.ts != null).sort((a,b)=>a.ts-b.ts);
const NODE_META = {};
(GRAPH.nodes || []).forEach(n => { NODE_META[n.id] = n; });

function fmt(v){
  if(v === null || v === undefined || v === '' || Number.isNaN(v)) return '';
  if(typeof v === 'number'){
    if(Number.isInteger(v)) return String(v);
    return (Math.abs(v) >= 0.001 && Math.abs(v) < 10000) ? v.toFixed(6).replace(/0+$/,'').replace(/\.$/,'') : v.toExponential(4);
  }
  return String(v);
}

function updateTimeLabels(){
  const sEl = document.getElementById('timeStartIdx');
  const eEl = document.getElementById('timeEndIdx');
  let s = parseInt(sEl.value||'0',10), e = parseInt(eEl.value||'0',10);
  const max = TIME_EVENTS.length ? TIME_EVENTS.length - 1 : 0;
  if(s < 0) s = 0; if(e < 0) e = 0; if(s > max) s = max; if(e > max) e = max;
  if(s > e){ // keep range valid
    if(document.activeElement === sEl) e = s; else s = e;
    sEl.value = s; eEl.value = e;
  }
  if(TIME_EVENTS.length){
    const t1 = TIME_EVENTS[s].t, t2 = TIME_EVENTS[e].t;
    document.getElementById('timeFromLabel').textContent = t1;
    document.getElementById('timeToLabel').textContent = t2;
    document.getElementById('timeSelectionLabel').textContent = t1 + '  →  ' + t2 + '  (' + (e - s + 1) + ' mốc sự kiện trong khoảng chỉ số dữ liệu)';
  } else {
    document.getElementById('timeFromLabel').textContent = '';
    document.getElementById('timeToLabel').textContent = '';
    document.getElementById('timeSelectionLabel').textContent = 'N/A';
  }
}

function initControls(){
  const sk = document.getElementById('sortKey');
  columns.forEach(c=>{ const o=document.createElement('option'); o.value=c.key; o.textContent=c.label; sk.appendChild(o); });
  sk.value = 'pagerank';
  const ms = document.getElementById('metricSelect');
  METRICS.forEach(m=>{ const o=document.createElement('option'); o.value=m[0]; o.textContent=m[1]; o.dataset.desc=m[2]; ms.appendChild(o); });
  ms.value = 'pagerank';
  renderHead();

  // graph/time controls
  // community filter removed (directed-only)

  const sEl = document.getElementById('timeStartIdx');
  const eEl = document.getElementById('timeEndIdx');
  if(TIME_EVENTS.length){
    const fragS = document.createDocumentFragment();
    const fragE = document.createDocumentFragment();
    for(let i=0;i<TIME_EVENTS.length;i++){
      const t = TIME_EVENTS[i].t;
      const o1=document.createElement('option'); o1.value=String(i); o1.textContent=(i+1)+'. '+t; fragS.appendChild(o1);
      const o2=document.createElement('option'); o2.value=String(i); o2.textContent=(i+1)+'. '+t; fragE.appendChild(o2);
    }
    sEl.appendChild(fragS); eEl.appendChild(fragE);
    sEl.value = '0';
    eEl.value = String(TIME_EVENTS.length - 1);
    document.getElementById('timeBoundsLabel').textContent = TIME_EVENTS[0].t + '  →  ' + TIME_EVENTS[TIME_EVENTS.length-1].t + '  (' + TIME_EVENTS.length + ' tương tác có thời gian)';
  } else {
    const o1=document.createElement('option'); o1.value='0'; o1.textContent='N/A'; sEl.appendChild(o1);
    const o2=document.createElement('option'); o2.value='0'; o2.textContent='N/A'; eEl.appendChild(o2);
    document.getElementById('timeBoundsLabel').textContent = 'N/A';
  }
  updateTimeLabels();
}

function renderHead(){
  const tr = document.getElementById('userHead');
  tr.innerHTML = columns.map(c=>`<th onclick="setSort('${c.key}')">${c.label}${sortState.key===c.key ? (sortState.dir==='desc'?' ▼':' ▲'):''}</th>`).join('');
}

function setSort(key){
  if(sortState.key===key){ sortState.dir = (sortState.dir==='desc'?'asc':'desc'); }
  else { sortState.key = key; sortState.dir = (key==='user'?'asc':'desc'); }
  document.getElementById('sortKey').value = sortState.key;
  document.getElementById('sortDir').value = sortState.dir;
  renderHead(); renderUserTable();
}

function getLimit(){
  const raw = (document.getElementById('rowLimit').value||'100').trim().toLowerCase();
  if(raw==='all' || raw==='*') return Infinity;
  const n = parseInt(raw,10); return isNaN(n)||n<=0 ? 100 : n;
}

function cmp(a,b,key,dir){
  const va=a[key], vb=b[key];
  const na = (va===null||va===undefined||va==='');
  const nb = (vb===null||vb===undefined||vb==='');
  if(na && nb) return 0; if(na) return 1; if(nb) return -1;
  let r=0;
  if(typeof va==='string' || typeof vb==='string') r = String(va).localeCompare(String(vb));
  else r = (va<vb?-1:(va>vb?1:0));
  return dir==='asc'? r : -r;
}

function renderUserTable(){
  const q = (document.getElementById('userSearch').value||'').toLowerCase().trim();
  sortState.key = document.getElementById('sortKey').value;
  sortState.dir = document.getElementById('sortDir').value;
  renderHead();
  let rows = USERS.filter(u => !q || String(u.user).toLowerCase().includes(q));
  rows.sort((a,b)=>cmp(a,b,sortState.key,sortState.dir));
  const lim = getLimit();
  const shown = rows.slice(0, isFinite(lim)?lim:rows.length);
  document.getElementById('userBody').innerHTML = shown.map(u=>`<tr>${columns.map(c=>`<td>${fmt(u[c.key])}</td>`).join('')}</tr>`).join('');
  document.getElementById('userShown').textContent = shown.length;
}

function resetUserTable(){
  document.getElementById('userSearch').value='';
  document.getElementById('rowLimit').value='100';
  sortState={key:'pagerank',dir:'desc'};
  document.getElementById('sortKey').value='pagerank';
  document.getElementById('sortDir').value='desc';
  renderHead(); renderUserTable();
}

function renderMetricChart(){
  chartsRendered = true;
  const key = document.getElementById('metricSelect').value;
  const def = METRICS.find(m=>m[0]===key);
  document.getElementById('metricDesc').textContent = def? def[2] : '';
  const cd = CHARTS[key] || {top_labels:[], top_values:[], hist_labels:[], hist_counts:[]};
  if(topChartObj) topChartObj.destroy();
  if(histChartObj) histChartObj.destroy();
  const ctx1 = document.getElementById('topChart').getContext('2d');
  topChartObj = new Chart(ctx1, {type:'bar', data:{labels:cd.top_labels, datasets:[{label:def?def[1]:key, data:cd.top_values, backgroundColor:'#1565c0'}]}, options:{responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}}, scales:{x:{ticks:{maxRotation:60,minRotation:30}}}}});
  const ctx2 = document.getElementById('histChart').getContext('2d');
  histChartObj = new Chart(ctx2, {type:'bar', data:{labels:cd.hist_labels, datasets:[{label:'Số user', data:cd.hist_counts, backgroundColor:'#00897b'}]}, options:{responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}}, scales:{x:{ticks:{maxRotation:45,minRotation:20}}}}});
  // ranking table for selected metric
  const sorted = USERS.filter(u=>u[key]!==null && u[key]!==undefined && u[key]!=='').slice().sort((a,b)=>(b[key]-a[key]));
  document.getElementById('metricRankBody').innerHTML = sorted.slice(0,200).map((u,i)=>`<tr><td>${i+1}</td><td>${u.user}</td><td>${fmt(u[key])}</td></tr>`).join('');
}

function buildFilteredGraph(){
  let fromMs = null, toMs = null;
  if(TIME_EVENTS.length){
    let s = parseInt(document.getElementById('timeStartIdx').value||'0',10);
    let e = parseInt(document.getElementById('timeEndIdx').value||'0',10);
    const max = TIME_EVENTS.length - 1;
    if(s < 0) s = 0; if(e < 0) e = 0; if(s > max) s = max; if(e > max) e = max;
    if(s > e){ const tmp=s; s=e; e=tmp; }
    fromMs = TIME_EVENTS[s].ts;
    toMs = TIME_EVENTS[e].ts;
  }
  const search = (document.getElementById('graphSearch').value||'').toLowerCase().trim();
  const minDeg = parseInt(document.getElementById('minDegree').value||'0',10) || 0;
  const minW = parseInt(document.getElementById('minEdgeWeight').value||'1',10) || 1;
  const maxNodes = Math.max(1, parseInt(document.getElementById('maxNodes').value||'300',10) || 300);
  const showLabels = document.getElementById('showLabels').checked;
  const focusOnly = document.getElementById('focusOnly').checked;

  // 1) filter interactions by selected dataset time window
  let inter = RAW_EDGES;
  if(fromMs!=null || toMs!=null){
    inter = RAW_EDGES.filter(e=>{
      if(e.ts==null) return false;
      if(fromMs!=null && e.ts < fromMs) return false;
      if(toMs!=null && e.ts > toMs) return false;
      return true;
    });
  }

  // 2) aggregate to edge weights in window
  const pairCount = new Map();
  const pairFirst = new Map();
  const pairLast = new Map();
  inter.forEach(e=>{
    const key = e.from+'|||'+e.to;
    pairCount.set(key, (pairCount.get(key)||0)+1);
    if(e.ts!=null){
      if(!pairFirst.has(key) || e.ts < pairFirst.get(key)) pairFirst.set(key, e.ts);
      if(!pairLast.has(key) || e.ts > pairLast.get(key)) pairLast.set(key, e.ts);
    }
  });

  // 3) build candidate edges passing min weight
  let aggEdges = [];
  pairCount.forEach((w,key)=>{
    if(w < minW) return;
    const parts = key.split('|||');
    aggEdges.push({from: parts[0], to: parts[1], value: w, first: pairFirst.get(key), last: pairLast.get(key)});
  });

  // 4) candidate nodes from node filters (directed degree on full network)
  let allowed = new Set();
  (GRAPH.nodes||[]).forEach(n=>{
    if((n.total_degree||0) < minDeg) return;
    allowed.add(n.id);
  });

  // 5) degree within filtered window (for sizing/selection)
  const winDeg = new Map();
  aggEdges.forEach(e=>{
    if(!allowed.has(e.from) || !allowed.has(e.to)) return;
    winDeg.set(e.from, (winDeg.get(e.from)||0)+e.value);
    winDeg.set(e.to, (winDeg.get(e.to)||0)+e.value);
  });

  // 6) choose nodes to display (respect focus/search and maxNodes)
  let nodeIds = Array.from(winDeg.keys());
  if(search){
    const matched = new Set(nodeIds.filter(id => id.toLowerCase().includes(search)));
    if(focusOnly){
      // keep matched + neighbors in current filtered edges
      const keep = new Set(matched);
      aggEdges.forEach(e=>{ if(matched.has(e.from) || matched.has(e.to)){ keep.add(e.from); keep.add(e.to); } });
      nodeIds = nodeIds.filter(id => keep.has(id));
    } else {
      // prioritize matched
      nodeIds.sort((a,b)=> (matched.has(b)-matched.has(a)) || (winDeg.get(b)-winDeg.get(a)) || a.localeCompare(b));
    }
  }
  if(!search || !focusOnly){
    nodeIds.sort((a,b)=> (winDeg.get(b)-winDeg.get(a)) || ((NODE_META[b]?.total_degree||0)-(NODE_META[a]?.total_degree||0)) || a.localeCompare(b));
  }
  nodeIds = nodeIds.slice(0, maxNodes);
  const showSet = new Set(nodeIds);

  const visEdges = [];
  aggEdges.forEach(e=>{
    if(!showSet.has(e.from) || !showSet.has(e.to)) return;
    const t1 = e.first!=null ? new Date(e.first).toLocaleString() : '';
    const t2 = e.last!=null ? new Date(e.last).toLocaleString() : '';
    visEdges.push({
      from: e.from, to: e.to, value: e.value,
      arrows: 'to',
      title: e.from + ' → ' + e.to + ' | tương tác (lọc): ' + e.value + (t1? ('\nTừ: '+t1+'\nĐến: '+t2):'')
    });
  });

  const colors = ['#1565c0','#2e7d32','#ef6c00','#6a1b9a','#00838f','#c62828','#558b2f','#ad1457','#283593','#4e342e','#00695c','#f9a825'];
  const visNodes = nodeIds.map((id, idx)=>{
    const n = NODE_META[id] || {id:id,label:id,in_degree:0,out_degree:0,total_degree:0};
    const wd = winDeg.get(id)||0;
    const label = showLabels ? id : '';
    return {
      id: id,
      label: label,
      value: Math.max(1, wd),
      title: id + '\nBậc toàn mạng (in/out/tổng): ' + (n.in_degree||0) + '/' + (n.out_degree||0) + '/' + (n.total_degree||0) + '\nTương tác trong khoảng lọc: ' + wd,
      color: colors[idx % colors.length]
    };
  });

  return {nodes: visNodes, edges: visEdges, stats: {interactions: inter.length, aggEdges: visEdges.length, nodes: visNodes.length, windowPairs: aggEdges.filter(e=>allowed.has(e.from)&&allowed.has(e.to)).length}};
}

function renderNetwork(){
  graphRendered = true;
  const result = buildFilteredGraph();
  const container = document.getElementById('network');
  if(!network){
    nodesDS = new vis.DataSet(result.nodes);
    edgesDS = new vis.DataSet(result.edges);
    network = new vis.Network(container, {nodes:nodesDS, edges:edgesDS}, {
      physics: {enabled:true, stabilization:{iterations:150}, barnesHut:{gravitationalConstant:-3000, springLength:120, springConstant:0.01}},
      nodes: {shape:'dot', scaling:{min:4,max:30}, font:{size:12}},
      edges: {smooth:{type:'dynamic'}, scaling:{min:1,max:8}, color:{color:'#90a4ae'}},
      interaction: {hover:true, tooltipDelay:100, hideEdgesOnDrag:true}
    });
    network.once('stabilizationIterationsDone', function(){ network.setOptions({physics:{enabled:false}}); physicsOn=false; document.getElementById('physBtn').textContent='Bật physics'; });
  } else {
    nodesDS.clear(); edgesDS.clear();
    nodesDS.add(result.nodes); edgesDS.add(result.edges);
  }
  document.getElementById('graphStats').textContent = result.stats.nodes + ' node, ' + result.stats.aggEdges + ' cạnh (gộp), từ ' + result.stats.interactions + ' tương tác trong khoảng thời gian lọc';
}

function applyGraphFilters(){ updateTimeLabels(); renderNetwork(); }
function resetGraphFilters(){
  if(TIME_EVENTS.length){
    document.getElementById('timeStartIdx').value = '0';
    document.getElementById('timeEndIdx').value = String(TIME_EVENTS.length - 1);
  }
  document.getElementById('graphSearch').value='';
  document.getElementById('minDegree').value='0';
  document.getElementById('minEdgeWeight').value='1';
  document.getElementById('maxNodes').value='300';
  document.getElementById('showLabels').checked=true;
  document.getElementById('focusOnly').checked=false;
  updateTimeLabels();
  renderNetwork();
}
function togglePhysics(){ if(!network) return; physicsOn=!physicsOn; network.setOptions({physics:{enabled:physicsOn}}); document.getElementById('physBtn').textContent = physicsOn? 'Tắt physics':'Bật physics'; }
function fitNetwork(){ if(network) network.fit({animation:true}); }

let graphRendered = false;
let chartsRendered = false;

function showTab(name){
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.dataset.tabPanel === name));
  if(name === 'users'){
    renderUserTable();
  } else if(name === 'graph'){
    if(!graphRendered){ renderNetwork(); graphRendered = true; }
    if(network){
      setTimeout(()=>{ try{ network.redraw(); network.fit(); }catch(e){} }, 50);
    }
  } else if(name === 'charts'){
    if(!chartsRendered){ renderMetricChart(); chartsRendered = true; }
    else {
      if(topChartObj) try{ topChartObj.resize(); }catch(e){}
      if(histChartObj) try{ histChartObj.resize(); }catch(e){}
    }
  }
}

initControls();
renderUserTable();
// Render components for the initially active tab (overview by default)
const initialTab = (document.querySelector('.tab-btn.active') || {}).dataset?.tab || 'overview';
if(initialTab === 'graph'){ renderNetwork(); graphRendered = true; }
if(initialTab === 'charts'){ renderMetricChart(); chartsRendered = true; }
</script>
</body>
</html>
"""


@app.route("/")
def index():
    csv_path = Path(request.args.get("csv", str(DEFAULT_EDGES_CSV)))
    try:
        state = get_state(csv_path)
        return render_template_string(
            TEMPLATE,
            csv_path=state["csv_path"],
            g=state["global"],
            notes=state["notes"],
            graph_json=json.dumps(state["graph"], ensure_ascii=False),
            users_json=json.dumps(state["users"], ensure_ascii=False),
            metrics_json=json.dumps(state["metric_defs"], ensure_ascii=False),
            charts_json=json.dumps(state["charts"], ensure_ascii=False),
        )
    except Exception as e:
        tb = traceback.format_exc()
        return render_template_string(
            """<!doctype html><html><body style='font-family:Segoe UI,Arial;padding:20px'>
            <h2>Lỗi khi tải/phân tích dữ liệu</h2>
            <pre>{{err}}</pre><h3>Traceback</h3><pre>{{tb}}</pre></body></html>""",
            err=str(e), tb=tb,
        ), 500


def main():
    parser = argparse.ArgumentParser(description="Web phân tích đồ thị & độ đo Wikipedia Talk")
    parser.add_argument("--csv", type=Path, default=DEFAULT_EDGES_CSV, help="Đường dẫn edges_filtered.csv")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"Precomputing graph metrics from: {args.csv}")
    state = get_state(args.csv.resolve())
    print(f"Loaded {state['global']['num_nodes']} nodes, {state['global']['num_directed_edges']} directed edges")
    print(f"Starting web app at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()