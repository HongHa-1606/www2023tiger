#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trang web du doan lien ket (Wikipedia Talk) - 1 trang, khong lap.
- Load tat ca node tu file goc edges_filtered.csv.
- Bam chon node lam nguon u (hoac dich v) va/hoac dung bo loc.
- Hien thi bang tong hop tat ca node + diem/xac suat du doan lien ket (u -> v) khi da chon u.
- Su dung model/checkpoint & artifacts co san tu dong (khong nap thu cong).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from flask import Flask, render_template_string, request

import demo_link_prediction_wiki_talk as demo

DEFAULT_ARTIFACTS_DIR = demo.DEFAULT_ARTIFACTS_DIR
DEFAULT_ORIGINAL_CSV = Path(__file__).resolve().parent / "edges_filtered.csv"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
logger = logging.getLogger(__name__)


@dataclass
class WebState:
    paths: demo.DemoPaths
    config: Dict[str, Any]
    node2id: Dict[str, int]
    id2node: Dict[int, str]
    events: np.ndarray
    predictor: Any
    original_nodes: List[Dict[str, Any]]
    original_csv_path: Path
    engine_name: str
    engine_detail: str
    tiger_context: Optional[Dict[str, Any]] = None


state_lock = threading.Lock()
web_state: Optional[WebState] = None


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def read_interactions(csv_path: Path) -> np.ndarray:
    srcs, dsts, tss = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            srcs.append(int(float(row["u"])))
            dsts.append(int(float(row["i"])))
            tss.append(float(row["ts"]))
    if not srcs:
        return np.zeros((0, 3), dtype=float)
    return np.column_stack([
        np.asarray(srcs, dtype=np.int64),
        np.asarray(dsts, dtype=np.int64),
        np.asarray(tss, dtype=float),
    ])


class HistoryPredictor:
    def __init__(self, events: np.ndarray, num_nodes: int):
        self.events = events
        self.num_nodes = int(num_nodes)
        self.src = events[:, 0].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
        self.dst = events[:, 1].astype(np.int64) if len(events) else np.array([], dtype=np.int64)
        self.ts = events[:, 2].astype(float) if len(events) else np.array([], dtype=float)
        self.max_ts = float(self.ts.max()) if len(self.ts) else 0.0
        self.min_ts = float(self.ts.min()) if len(self.ts) else 0.0
        self._build_global_stats()

    def _build_global_stats(self) -> None:
        self.edge_count: Dict[Tuple[int, int], int] = defaultdict(int)
        self.edge_last_ts: Dict[Tuple[int, int], float] = {}
        self.src_count: Dict[int, int] = defaultdict(int)
        self.dst_pop: Dict[int, int] = defaultdict(int)
        for s, d, t in zip(self.src.tolist(), self.dst.tolist(), self.ts.tolist()):
            key = (int(s), int(d))
            self.edge_count[key] += 1
            self.edge_last_ts[key] = float(t)
            self.src_count[int(s)] += 1
            self.dst_pop[int(d)] += 1
        self.max_edge_count = max(self.edge_count.values()) if self.edge_count else 1
        self.max_dst_pop = max(self.dst_pop.values()) if self.dst_pop else 1
        self.max_src_count = max(self.src_count.values()) if self.src_count else 1
        self.seen_nodes = set(int(x) for x in self.src.tolist()) | set(int(x) for x in self.dst.tolist())

    def all_nodes(self) -> List[int]:
        return list(range(1, self.num_nodes + 1))

    def resolve_query_time(self, time_arg: str) -> float:
        ta = str(time_arg or "latest").strip().lower()
        if ta in ("", "latest", "all", "max"):
            return self.max_ts + 1.0
        try:
            return float(time_arg)
        except Exception:
            raise ValueError("Thời điểm phải là 'latest' hoặc một số timestamp.")

    def score_pairs_global(self, s: int, dsts: Sequence[int], t: float) -> np.ndarray:
        scores = np.zeros(len(dsts), dtype=float)
        s = int(s); t = float(t)
        denom_t = max(1.0, float(t - self.min_ts + 1.0))
        src_cnt = int(self.src_count.get(s, 0))
        sc = math.log1p(src_cnt) / math.log1p(max(1, self.max_src_count))
        for i, d in enumerate(dsts):
            d = int(d)
            key = (s, d)
            cnt = int(self.edge_count.get(key, 0))
            last_ts = self.edge_last_ts.get(key, -1.0)
            if last_ts >= 0:
                dt = max(0.0, t - float(last_ts))
                rec = math.exp(-dt / max(1.0, denom_t * 0.15))
            else:
                rec = 0.0
            dst_cnt = int(self.dst_pop.get(d, 0))
            dc = math.log1p(dst_cnt) / math.log1p(max(1, self.max_dst_pop))
            c = math.log1p(cnt)
            cmax = math.log1p(max(1, self.max_edge_count))
            logit = -2.2 + 3.8 * (c / cmax) + 2.2 * rec + 0.6 * sc + 0.8 * dc
            scores[i] = sigmoid(logit)
        return scores


def load_original_nodes(edges_csv_path: Path, node2id: Dict[str, int]) -> List[Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    if edges_csv_path.exists():
        with edges_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                u = str(row.get("u", row.get("\ufeffu", "")) or "").strip()
                v = str(row.get("v", "") or "").strip()
                for name, role in ((u, "out"), (v, "in")):
                    if not name:
                        continue
                    if name not in stats:
                        stats[name] = {"name": name, "out": 0, "in": 0}
                    stats[name][role] += 1
    for name in node2id.keys():
        if name not in stats:
            stats[name] = {"name": name, "out": 0, "in": 0}
    nodes = []
    for name, s in stats.items():
        internal_id = node2id.get(name)
        if internal_id is None:
            continue
        total = int(s["out"]) + int(s["in"])
        nodes.append({
            "id": int(internal_id),
            "name": name,
            "out": int(s["out"]),
            "in": int(s["in"]),
            "total": total,
        })
    nodes.sort(key=lambda x: (-x["total"], x["name"].lower()))
    return nodes


def can_run_tiger_model() -> Tuple[bool, str]:
    try:
        __import__("torch")
        __import__("torch_scatter")
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def try_build_tiger_engine(paths: demo.DemoPaths, config: Dict[str, Any]):
    ok, reason = can_run_tiger_model()
    if not ok:
        return None, reason
    try:
        args = argparse.Namespace(
            artifacts_dir=paths.artifacts_dir,
            saved_models_dir=paths.saved_models_dir,
            model_path=None, seed=None, device="cpu", split="test",
            batch_size=None, history_split="all", command="info",
        )
        ctx = demo.build_and_load(args, paths)
        ms = ctx["ms"]
        cfg = ctx["config"]
        model = ctx["model"]
        full_graph = ctx["graphs"][1]
        collator = demo.make_eval_collator(
            full_graph, int(cfg.get("n_neighbors", 10)), int(cfg.get("n_layers", 1)),
            str(cfg.get("restarter", "seq")), int(cfg.get("hist_len", 40)),
        )
        model.reset(); model.graph = full_graph
        replay_data = demo.get_replay_data(ctx, "all")
        demo.replay_events(model, collator, replay_data, ctx["device"], ctx["bs"], desc="AutoReplay(all)", ms=ms)
        return ctx, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def build_web_state() -> WebState:
    args = argparse.Namespace(
        artifacts_dir=DEFAULT_ARTIFACTS_DIR, saved_models_dir=None,
        model_path=None, seed=None, device="auto", command="info",
    )
    paths = demo.resolve_paths(args)
    demo.ensure_artifacts(paths)
    config = demo.load_json(paths.config_path)
    node2id, id2node = demo.load_mappings(paths)
    events_csv = paths.artifacts_dir / f"ml_{config.get('dataset', 'wiki_talk')}.csv"
    events = read_interactions(events_csv)
    predictor = HistoryPredictor(events, int(config.get("num_nodes", 1368)))

    original_csv_path = DEFAULT_ORIGINAL_CSV if DEFAULT_ORIGINAL_CSV.exists() else (paths.artifacts_dir / "edges_filtered.csv")
    original_nodes = load_original_nodes(original_csv_path, node2id)

    engine_name = "fallback"
    engine_detail = "Dang dung heuristic fallback tu du lieu artifacts."
    tiger_context = None
    ctx, err = try_build_tiger_engine(paths, config)
    if ctx is not None:
        ckpt_name = Path(ctx["ckpt_path"]).name
        engine_name = "tiger"
        engine_detail = f"Su dung checkpoint TIGER co san: {ckpt_name}."
        tiger_context = ctx
    elif err and "torch_scatter" in str(err):
        engine_detail = "Thieu torch_scatter; dang dung heuristic fallback tu artifacts, khong chay checkpoint TIGER."
    elif err:
        engine_detail = f"Khong khoi tao duoc TIGER ({err}); dang dung heuristic fallback tu artifacts."

    return WebState(paths=paths, config=config, node2id=node2id, id2node=id2node,
                    events=events, predictor=predictor, original_nodes=original_nodes,
                    original_csv_path=original_csv_path, engine_name=engine_name,
                    engine_detail=engine_detail, tiger_context=tiger_context)


def get_web_state() -> WebState:
    global web_state
    if web_state is None:
        web_state = build_web_state()
    return web_state


def parse_node_token(token: str, node2id: Dict[str, int], id2node: Dict[int, str]) -> int:
    return demo.parse_user_token(token, node2id, id2node)


def score_candidates(ws: WebState, src: int, candidates: List[int], t: float) -> Tuple[np.ndarray, str]:
    if ws.engine_name == "tiger" and ws.tiger_context is not None:
        try:
            ctx = ws.tiger_context
            ms = ctx["ms"]
            cfg = ctx["config"]
            scores = demo.score_pairs(
                ctx["model"], ctx["graphs"][1],
                int(cfg.get("n_neighbors", 10)), int(cfg.get("n_layers", 1)),
                str(cfg.get("restarter", "seq")), int(cfg.get("hist_len", 40)),
                ctx["device"], src, candidates, t,
                batch_size=max(64, ctx.get("bs", 64)), ms=ms,
            )
            return scores, f"TIGER ({Path(ctx['ckpt_path']).name})"
        except Exception as exc:
            logger.exception("TIGER scoring failed; using artifacts-based fallback.")
            label = f"Artifacts fallback (TIGER error: {type(exc).__name__})"
            return ws.predictor.score_pairs_global(src, candidates, t), label
    return ws.predictor.score_pairs_global(src, candidates, t), "Artifacts heuristic fallback"


TEMPLATE = r"""
<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Dự đoán liên kết - Wikipedia Talk</title>
  <style>
    
:root {
    --bg: #f5f8fc;
    --card: #ffffff;
    --muted: #64748b;
    --text: #1e293b;
    --accent: #3b82f6;
    --ok: #16a34a;
    --warn: #d97706;
    --err: #dc2626;
    --border: #e2e8f0;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: "Segoe UI", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
}

.wrap {
    max-width: 1400px;
    margin: 0 auto;
    padding: 22px;
}

h1 {
    margin: 0 0 8px;
    font-size: 27px;
    font-weight: 700;
    color: #1e40af;
}

h2 {
    margin: 0 0 14px;
    font-size: 19px;
    color: #1e3a8a;
}

p {
    margin: 7px 0;
    color: var(--muted);
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    margin-top: 16px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.row {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    align-items: end;
}

.row > div {
    flex: 1;
    min-width: 150px;
}

label {
    display: block;
    margin: 7px 0 5px;
    color: #334155;
    font-size: 14px;
    font-weight: 600;
}

input,
select,
button {
    width: 100%;
    padding: 10px 12px;
    border-radius: 9px;
    border: 1px solid #cbd5e1;
    background: #ffffff;
    color: #1e293b;
    font-size: 14px;
    outline: none;
    transition: all 0.2s ease;
}

input:focus,
select:focus {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.12);
}

input::placeholder {
    color: #94a3b8;
}

button {
    background: #3b82f6;
    color: #ffffff;
    border: 1px solid #2563eb;
    cursor: pointer;
    font-weight: 600;
}

button:hover {
    background: #2563eb;
    transform: translateY(-1px);
}

.btn-sm {
    padding: 6px 10px;
    font-size: 12px;
    width: auto;
    margin: 2px;
}

.btn-alt {
    background: #64748b;
    border-color: #475569;
    color: #ffffff;
}

.btn-alt:hover {
    background: #475569;
}

.small {
    font-size: 13px;
    color: #64748b;
}

.err {
    color: #dc2626;
}

.warn {
    color: #d97706;
}

/* Bảng dữ liệu */
table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    background: #ffffff;
}

th,
td {
    border-bottom: 1px solid #e2e8f0;
    padding: 11px 10px;
    text-align: left;
    vertical-align: middle;
}

th {
    color: #1e40af;
    background: #eff6ff;
    position: sticky;
    top: 0;
    z-index: 2;
    font-weight: 700;
    white-space: nowrap;
}

tr:nth-child(even) td {
    background: #f8fafc;
}

tr:hover td {
    background: #eaf3ff;
}

.table-wrap {
    max-height: 72vh;
    overflow: auto;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    background: #ffffff;
}

/* Nhãn thống kê */
.badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 7px;
    background: #eff6ff;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 600;
    margin: 3px;
}

code {
    background: #eff6ff;
    border: 1px solid #dbeafe;
    border-radius: 5px;
    padding: 2px 6px;
    color: #1d4ed8;
}

.kpi {
    font-size: 22px;
    font-weight: 700;
    color: #15803d;
    background: #f0fdf4;
    padding: 14px;
    border-radius: 9px;
}

.actions {
    white-space: nowrap;
}

/* Thanh cuộn */
.table-wrap::-webkit-scrollbar {
    width: 9px;
    height: 9px;
}

.table-wrap::-webkit-scrollbar-thumb {
    background: #cbd5e1;
    border-radius: 10px;
}

.table-wrap::-webkit-scrollbar-thumb:hover {
    background: #94a3b8;
}

/* Responsive */
@media (max-width: 768px) {
    .wrap {
        padding: 10px;
    }

    h1 {
        font-size: 21px;
    }

    .card {
        padding: 12px;
    }

    .table-wrap {
        max-height: 65vh;
    }
}

    .top-nav { display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap; }
    .top-nav a { display:inline-block; padding:8px 12px; border-radius:8px; border:1px solid var(--border); background:#eef4fb; color:#0d47a1; text-decoration:none; font-weight:600; }
    .top-nav a:hover { background:#e3edf9; }

  </style>
</head>
<body>
  <div class="wrap">
    <div class="top-nav">
      <a href="http://127.0.0.1:5001/" target="_blank" rel="noopener">Mở Phân tích đồ thị</a>
      <span class="small">Liên kết nhanh sang trang phân tích/trực quan hóa đồ thị</span>
    </div>
    <h1>Dự đoán liên kết (Temporal Link Prediction) - Wikipedia Talk</h1>
    <p>Load toàn bộ node từ file gốc <code>{{ original_csv_name }}</code>. Bấm chọn node hoặc dùng bộ lọc để đặt <code>u</code>/<code>v</code> và dự đoán liên kết. <span class="small">({{ engine_detail }})</span></p>

    {% if error %}
      <div class="card"><b class="err">Lỗi:</b> <span class="err">{{ error }}</span></div>
    {% endif %}

    <div class="card">
      <h2>Chọn node & bộ lọc dự đoán</h2>
      <form id="predictForm" method="get" action="/">
        <div class="row">
          <div>
            <label>Nguồn u (chọn từ bảng hoặc nhập)</label>
            <input id="srcInput" name="src" value="{{ form.src }}" placeholder="ID hoặc tên..." />
          </div>
          <div>
            <label>Đích v (tùy chọn, để xem cặp cụ thể)</label>
            <input id="dstInput" name="dst" value="{{ form.dst }}" placeholder="ID hoặc tên..." />
          </div>
          <div>
            <label>Thời điểm t</label>
            <input name="time" value="{{ form.time }}" placeholder="latest hoặc timestamp" />
          </div>
          <div style="min-width:140px; flex:0 0 160px;">
            <label>&nbsp;</label>
            <button type="submit">Dự đoán liên kết</button>
          </div>
        </div>
        <div class="row" style="margin-top:6px;">
          <div>
            <label>Tìm node (ID/tên)</label>
            <input id="nodeSearch" placeholder="Lọc trong bảng node..." oninput="renderTable()" />
          </div>
          <div>
            <label>Tổng tương tác tối thiểu</label>
            <input id="nodeMinTotal" type="number" min="0" value="0" oninput="renderTable()" />
          </div>
          <div>
            <label>Loại đích đã liên kết với u</label>
            <select name="exclude_seen_dst" id="excludeSeenDst" onchange="renderTable()">
              <option value="0" {% if form.exclude_seen_dst=='0' %}selected{% endif %}>Không</option>
              <option value="1" {% if form.exclude_seen_dst=='1' %}selected{% endif %}>Có</option>
            </select>
          </div>
          <div>
            <label>Xác suất tối thiểu (khi đã chọn u)</label>
            <input id="minProb" name="min_prob" value="{{ form.min_prob }}" placeholder="vd: 0.5" oninput="renderTable()" />
          </div>
        </div>
        <div class="row" style="margin-top:6px;">
          <div>
            <label>Sắp xếp</label>
            <select id="sortMode" onchange="renderTable()">
              <option value="prob_desc" {% if form.src %}selected{% endif %}>Xác suất giảm dần</option>
              <option value="total_desc" {% if not form.src %}selected{% endif %}>Tổng tương tác giảm dần</option>
              <option value="name_asc">Tên A→Z</option>
              <option value="id_asc">ID tăng dần</option>
              <option value="out_desc">Out giảm dần</option>
              <option value="in_desc">In giảm dần</option>
            </select>
          </div>
          <div>
            <label>Hiển thị tối đa</label>
            <input id="limitInput" name="limit" value="{{ form.limit }}" placeholder="all" oninput="renderTable()" />
          </div>
          <div>
            <label>&nbsp;</label>
            <button type="button" class="btn-alt" onclick="clearSelection()">Bỏ chọn u/v</button>
          </div>
        </div>
      </form>
    </div>

    {% if pair_result %}
    <div class="card">
      <h2>Kết quả cặp (u, v)</h2>
      <p class="kpi">P(u={{ pair_result.src }}, v={{ pair_result.dst }}, t={{ pair_result.t }}) = {{ '%.6f'|format(pair_result.prob) }}</p>
      <p class="small">{{ pair_result.src_name }} → {{ pair_result.dst_name }} | {{ pair_result.engine }}</p>
    </div>
    {% endif %}

    <div class="card">
      <h2>Toàn bộ node (từ edges_filtered.csv) & kết quả dự đoán</h2>
      <p>
        <span class="badge">Tổng node</span> {{ total_nodes }}
        {% if src_id is not none %}
          <span class="badge">Nguồn u</span> {{ src_label }}
          <span class="badge">t</span> {{ query_t }}
          <span class="badge">Hiển thị</span> <span id="shownCount">0</span>
          <span class="badge">Engine</span> {{ used_engine }}
        {% else %}
          <span class="badge">Trạng thái</span> Chưa chọn u (bấm "Chọn u" để dự đoán toàn bộ liên kết từ node đó)
          <span class="badge">Hiển thị</span> <span id="shownCount">0</span>
        {% endif %}
      </p>
      <p class="small">Bảng dưới hiển thị toàn bộ node từ file gốc. Khi chọn <code>u</code>, mỗi dòng (node <code>v</code>) sẽ có rank/xác suất liên kết <code>u→v</code> để lọc và so sánh.</p>
      <div class="table-wrap">
        <table id="mainTable">
          <thead id="tableHead"></thead>
          <tbody id="tableBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const NODES = {{ nodes_json|safe }};
    const SCORES = {{ scores_json|safe }}; // {id: prob} or null
    const RANKS = {{ ranks_json|safe }};   // {id: rank} or null
    const SEEN_DST = {{ seen_dst_json|safe }}; // {id: true} or null
    const SRC_ID = {{ src_id_json|safe }};

    function esc(s){ return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
    function pickSrc(v){ document.getElementById('srcInput').value = v; }
    function pickDst(v){ document.getElementById('dstInput').value = v; }
    function predictFor(v){ document.getElementById('srcInput').value = v; document.getElementById('predictForm').submit(); }
    function clearSelection(){ document.getElementById('srcInput').value=''; document.getElementById('dstInput').value=''; document.getElementById('predictForm').submit(); }

    function getLimit(){
      const raw = (document.getElementById('limitInput').value||'all').trim().toLowerCase();
      if(raw===''||raw==='all'||raw==='*') return Infinity;
      const n = parseInt(raw,10); return isNaN(n)?Infinity:Math.max(1,n);
    }

    function renderTable(){
      const q = (document.getElementById('nodeSearch').value||'').toLowerCase().trim();
      const minTotal = parseInt(document.getElementById('nodeMinTotal').value||'0',10) || 0;
      const minProbRaw = (document.getElementById('minProb').value||'').trim();
      const minProb = minProbRaw==='' ? null : parseFloat(minProbRaw);
      const excludeSeen = document.getElementById('excludeSeenDst').value === '1';
      const sortMode = document.getElementById('sortMode').value;
      const limit = getLimit();

      let rows = NODES.filter(n => {
        if(n.total < minTotal) return false;
        if(q && !(String(n.id).includes(q) || n.name.toLowerCase().includes(q))) return false;
        if(SRC_ID !== null){
          if(n.id === SRC_ID) return false;
          if(excludeSeen && SEEN_DST && SEEN_DST[String(n.id)]) return false;
          if(minProb !== null && SCORES){
            const p = SCORES[String(n.id)];
            if(p === undefined || p < minProb) return false;
          }
        }
        return true;
      });

      rows.sort((a,b)=>{
        if(sortMode==='name_asc') return a.name.localeCompare(b.name);
        if(sortMode==='id_asc') return a.id-b.id;
        if(sortMode==='out_desc') return b.out-a.out || b.total-a.total;
        if(sortMode==='in_desc') return b.in-a.in || b.total-a.total;
        if(sortMode==='prob_desc' && SCORES){
          const pa = SCORES[String(a.id)] ?? -1, pb = SCORES[String(b.id)] ?? -1;
          if(pb!==pa) return pb-pa;
        }
        return b.total-a.total || a.name.localeCompare(b.name);
      });

      const shown = rows.slice(0, isFinite(limit)?limit:rows.length);
      const thead = document.getElementById('tableHead');
      const tbody = document.getElementById('tableBody');

      if(SRC_ID !== null && SCORES){
        thead.innerHTML = `<tr><th>Rank</th><th>ID</th><th>Tên</th><th>Out</th><th>In</th><th>Tổng</th><th>Xác suất u→v</th><th>Đã liên kết với u</th><th>Chọn</th></tr>`;
        tbody.innerHTML = shown.map(n=>{
          const p = SCORES[String(n.id)];
          const r = RANKS ? RANKS[String(n.id)] : '';
          const seen = SEEN_DST && SEEN_DST[String(n.id)] ? 'Có' : 'Không';
          const ptxt = (p===undefined)?'':Number(p).toFixed(6);
          return `<tr>
            <td>${r ?? ''}</td><td>${n.id}</td><td>${esc(n.name)}</td><td>${n.out}</td><td>${n.in}</td><td>${n.total}</td>
            <td>${ptxt}</td><td>${seen}</td>
            <td class="actions">
              <button type="button" class="btn-sm" onclick="pickDst('${n.id}')">Chọn v</button>
              <button type="button" class="btn-sm btn-alt" onclick="predictFor('${n.id}')">Dự đoán (u)</button>
            </td>
          </tr>`;
        }).join('');
      } else {
        thead.innerHTML = `<tr><th>ID</th><th>Tên</th><th>Out</th><th>In</th><th>Tổng</th><th>Chọn</th></tr>`;
        tbody.innerHTML = shown.map(n=>`<tr>
          <td>${n.id}</td><td>${esc(n.name)}</td><td>${n.out}</td><td>${n.in}</td><td>${n.total}</td>
          <td class="actions">
            <button type="button" class="btn-sm" onclick="predictFor('${n.id}')">Dự đoán (u)</button>
            <button type="button" class="btn-sm btn-alt" onclick="pickSrc('${n.id}')">Chọn u</button>
            <button type="button" class="btn-sm btn-alt" onclick="pickDst('${n.id}')">Chọn v</button>
          </td>
        </tr>`).join('');
      }
      document.getElementById('shownCount').textContent = shown.length;
    }
    renderTable();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    ws = get_web_state()
    form = {
        "src": (request.args.get("src") or "").strip(),
        "dst": (request.args.get("dst") or "").strip(),
        "time": (request.args.get("time") or "latest").strip(),
        "exclude_seen_dst": request.args.get("exclude_seen_dst") or "0",
        "min_prob": (request.args.get("min_prob") or "").strip(),
        "limit": (request.args.get("limit") or "all").strip(),
    }
    nodes_json = json.dumps(ws.original_nodes, ensure_ascii=False)
    common = dict(
        engine_detail=ws.engine_detail,
        original_csv_name=ws.original_csv_path.name,
        total_nodes=len(ws.original_nodes),
        nodes_json=nodes_json,
        scores_json="null",
        ranks_json="null",
        seen_dst_json="null",
        src_id_json="null",
        form=form,
        error="",
        pair_result=None,
        src_id=None,
        src_label="",
        query_t="",
        used_engine="",
    )
    if not form["src"]:
        return render_template_string(TEMPLATE, **common)
    try:
        src = parse_node_token(form["src"], ws.node2id, ws.id2node)
        t = ws.predictor.resolve_query_time(form["time"])
        exclude_seen_dst = form["exclude_seen_dst"] == "1"

        candidates = [n for n in ws.predictor.all_nodes() if n != src]
        scores, used_engine = score_candidates(ws, src, candidates, t)
        # ranks by prob desc
        order = np.argsort(-scores)
        rank_map: Dict[str, int] = {}
        score_map: Dict[str, float] = {}
        for r, idx in enumerate(order, start=1):
            d = int(candidates[int(idx)])
            rank_map[str(d)] = r
            score_map[str(d)] = float(scores[int(idx)])

        seen_dst_set = set(int(d) for d in ws.predictor.dst[ws.predictor.src == src].tolist()) if len(ws.predictor.src) else set()
        seen_dst_map = {str(d): True for d in seen_dst_set}

        pair_result = None
        if form["dst"]:
            try:
                dst_id = parse_node_token(form["dst"], ws.node2id, ws.id2node)
                pair_scores, pair_engine = score_candidates(ws, src, [dst_id], t)
                pair_result = {
                    "src": src, "dst": dst_id, "t": t,
                    "prob": float(pair_scores[0]),
                    "src_name": ws.id2node.get(src, "<unknown>"),
                    "dst_name": ws.id2node.get(dst_id, "<unknown>"),
                    "engine": pair_engine,
                }
            except Exception:
                pair_result = None

        common.update(
            scores_json=json.dumps(score_map),
            ranks_json=json.dumps(rank_map),
            seen_dst_json=json.dumps(seen_dst_map),
            src_id_json=json.dumps(src),
            pair_result=pair_result,
            src_id=src,
            src_label=demo.format_node(src, ws.id2node),
            query_t=t,
            used_engine=used_engine,
        )
        # note: exclude_seen_dst handled client-side for instant filtering
        return render_template_string(TEMPLATE, **common)
    except Exception as e:
        common["error"] = f"{type(e).__name__}: {e}"
        return render_template_string(TEMPLATE, **common)


def main():
    parser = argparse.ArgumentParser(description="Web du doan lien ket (load node tu edges_filtered.csv, 1 trang, khong lap)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--original-csv", type=Path, default=None, help="Duong dan edges_filtered.csv goc")
    args = parser.parse_args()
    global DEFAULT_ORIGINAL_CSV
    if args.original_csv is not None:
        DEFAULT_ORIGINAL_CSV = args.original_csv.resolve()
    ws = get_web_state()
    def _safe(s):
        try:
            return str(s).encode("ascii", "replace").decode("ascii")
        except Exception:
            return str(s)
    print(f"Starting web app at http://{args.host}:{args.port}")
    print(f"Original CSV: {ws.original_csv_path}")
    print(f"Artifacts: {ws.paths.artifacts_dir}")
    print(f"Saved models: {ws.paths.saved_models_dir}")
    print(f"Nodes loaded: {len(ws.original_nodes)}")
    print(f"Engine: {ws.engine_name} - {_safe(ws.engine_detail)}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)


if __name__ == "__main__":
    main()
