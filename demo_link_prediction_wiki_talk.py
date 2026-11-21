#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ung dung minh hoa day du cho bai toan du doan lien ket (temporal link prediction)
tren du lieu Wikipedia Talk bang mo hinh TIGER.

Muc tieu demo:
- Tai cau truc du lieu/artifacts da chuan bi (ml_wiki_talk.*, node2id/id2node, config, metrics).
- Khoi tao dung kien truc TIGER va nap checkpoint da huan luyen.
- Minh hoa danh gia tren tap validation/test/inductive (AP, AUC) theo co che cua repo.
- Minh hoa suy luan dong thoi gian: phat lai su kien theo thu tu thoi gian, tinh xac suat
  cho canh that o tap test, va goi y Top-K nguoi dung co kha nang duoc lien ket trong tuong lai.
- Sao luu/xuat checkpoint mo hinh vao thu muc saved_models duoc chi dinh (mac dinh la
  wiki_talk_tiger_artifacts/artifacts/saved_models theo yeu cau).

Vi du:
  python demo_link_prediction_wiki_talk.py info
  python demo_link_prediction_wiki_talk.py metrics
  python demo_link_prediction_wiki_talk.py evaluate --split test
  python demo_link_prediction_wiki_talk.py recommend --user 494 --topk 10
  python demo_link_prediction_wiki_talk.py recommend --user "101Reliablescan" --topk 10
  python demo_link_prediction_wiki_talk.py predict-pair --src 494 --dst 1162 --time latest
  python demo_link_prediction_wiki_talk.py stream-test --max-events 20
  python demo_link_prediction_wiki_talk.py save-model --out-dir wiki_talk_tiger_artifacts/artifacts/saved_models
  python demo_link_prediction_wiki_talk.py demo
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Dam bao import duoc cac module cua repo khi chay tu thu muc bat ky.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "wiki_talk_tiger_artifacts" / "artifacts"
DEFAULT_DATASET = "wiki_talk"


def _lazy_import_model_stack():
    """Import cac phu thuoc nang (torch/tiger/init_utils) chi khi can suy luan/danh gia."""
    import numpy as np  # type: ignore
    import torch  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    from init_utils import init_data, init_model  # type: ignore
    from tiger.data.data_loader import GraphCollator, InteractionData  # type: ignore
    from tiger.data.graph import Graph  # type: ignore
    from tiger.eval_utils import eval_edge_prediction  # type: ignore
    from train_utils import seed_all  # type: ignore

    return {
        "np": np,
        "torch": torch,
        "DataLoader": DataLoader,
        "init_data": init_data,
        "init_model": init_model,
        "GraphCollator": GraphCollator,
        "InteractionData": InteractionData,
        "Graph": Graph,
        "eval_edge_prediction": eval_edge_prediction,
        "seed_all": seed_all,
    }


@dataclass
class DemoPaths:
    artifacts_dir: Path
    saved_models_dir: Path
    runtime_root: Path
    config_path: Path
    node2id_path: Path
    id2node_path: Path
    metrics_summary_path: Path
    metrics_by_seed_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demo day du du doan lien ket thoi gian voi TIGER tren Wikipedia Talk",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="demo",
        choices=[
            "demo",
            "info",
            "metrics",
            "evaluate",
            "predict-pair",
            "recommend",
            "stream-test",
            "save-model",
            "list-checkpoints",
        ],
        help="Che do chay demo",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR,
                        help="Thu muc chua artifacts (config, mapping, ml_wiki_talk.*, metrics, ...)")
    parser.add_argument("--saved-models-dir", type=Path, default=None,
                        help="Thu muc chua/luu checkpoint .pth (mac dinh: <artifacts-dir>/saved_models)")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Duong dan truc tiep den checkpoint .pth")
    parser.add_argument("--seed", type=int, default=None,
                        help="Chon checkpoint theo seed (vd: 11,22,33,44,55) neu co nhieu model")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Thiet bi suy luan")
    parser.add_argument("--split", type=str, default="test",
                        choices=["val", "test", "ind_val", "ind_test", "all"],
                        help="Tap du lieu dung cho evaluate")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size khi danh gia/stream (mac dinh lay tu config)")
    parser.add_argument("--src", type=str, default=None,
                        help="Nguon (user id noi bo hoac ten goc trong node2id) cho predict-pair/recommend")
    parser.add_argument("--dst", type=str, default=None,
                        help="Dich cho predict-pair")
    parser.add_argument("--time", type=str, default="latest",
                        help="Thoi diem tinh diem: 'latest' hoac gia tri so timestamp")
    parser.add_argument("--topk", type=int, default=10, help="So luong goi y Top-K")
    parser.add_argument("--max-events", type=int, default=20,
                        help="So su kien toi da in ra trong stream-test")
    parser.add_argument("--history-split", type=str, default="test",
                        choices=["train", "val", "test", "all"],
                        help="Phan su kien duoc phat lai truoc khi goi y/predict (streaming state)")
    parser.add_argument("--candidate-pool", type=str, default="all",
                        choices=["all", "seen"],
                        help="Tap ung vien cho recommend: all=toan bo node, seen=node da xuat hien den moc replay")
    parser.add_argument("--exclude-seen-dst", action="store_true",
                        help="Loai bo cac dich ma src da tung tac dong trong lich su replay")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Thu muc dich de save-model (mac dinh: --saved-models-dir)")
    parser.add_argument("--out-name", type=str, default=None,
                        help="Ten file .pth khi save-model (mac dinh giu nguyen ten checkpoint dang nap)")
    parser.add_argument("--no-save-copy", action="store_true",
                        help="Khong tu dong copy checkpoint vao saved-models-dir khi nap (chi anh huong che do save-model)")
    return parser.parse_args()


def get_device(choice: str):
    ms = _lazy_import_model_stack()
    torch = ms["torch"]
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Yeu cau CUDA nhung torch.cuda khong kha dung.")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_paths(args: argparse.Namespace) -> DemoPaths:
    artifacts_dir = args.artifacts_dir.resolve()
    saved_models_dir = (
        args.saved_models_dir.resolve()
        if args.saved_models_dir is not None
        else artifacts_dir / "saved_models"
    )
    runtime_root = artifacts_dir / ".demo_runtime"
    return DemoPaths(
        artifacts_dir=artifacts_dir,
        saved_models_dir=saved_models_dir,
        runtime_root=runtime_root,
        config_path=artifacts_dir / "config.json",
        node2id_path=artifacts_dir / "node2id.json",
        id2node_path=artifacts_dir / "id2node.json",
        metrics_summary_path=artifacts_dir / "metrics_summary.csv",
        metrics_by_seed_path=artifacts_dir / "metrics_by_seed.csv",
    )


def ensure_artifacts(paths: DemoPaths) -> None:
    required = [
        paths.artifacts_dir,
        paths.config_path,
        paths.node2id_path,
        paths.id2node_path,
        paths.artifacts_dir / f"ml_{DEFAULT_DATASET}.csv",
        paths.artifacts_dir / f"ml_{DEFAULT_DATASET}.npy",
        paths.artifacts_dir / f"ml_{DEFAULT_DATASET}_node.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Thieu artifacts can thiet cho demo:\n- " + "\n- ".join(missing)
        )
    paths.saved_models_dir.mkdir(parents=True, exist_ok=True)


def ensure_jodie_layout(paths: DemoPaths, dataset: str = DEFAULT_DATASET) -> Path:
    """Tao bo cuc root/data/ml_<dataset>.* de tuong thich load_jodie_data(root=...)."""
    data_dir = paths.runtime_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".csv", ".npy", "_node.npy"):
        src = paths.artifacts_dir / f"ml_{dataset}{ext}"
        dst = data_dir / f"ml_{dataset}{ext}"
        if not src.exists():
            raise FileNotFoundError(f"Khong tim thay file du lieu: {src}")
        # Copy neu chua co hoac kich thuoc/mtime khac (dam bao dung du lieu artifact).
        need_copy = True
        if dst.exists():
            try:
                s1, s2 = src.stat(), dst.stat()
                need_copy = not (s1.st_size == s2.st_size and int(s1.st_mtime) == int(s2.st_mtime))
            except OSError:
                need_copy = True
        if need_copy:
            shutil.copy2(src, dst)
    return paths.runtime_root


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_mappings(paths: DemoPaths) -> Tuple[Dict[str, int], Dict[int, str]]:
    node2id_raw = load_json(paths.node2id_path)
    node2id = {str(k): int(v) for k, v in node2id_raw.items()}
    id2node_raw = load_json(paths.id2node_path)
    id2node: Dict[int, str] = {}
    for k, v in id2node_raw.items():
        try:
            ik = int(k)
        except Exception:
            ik = int(v) if str(k) == str(v) else int(k)
        id2node[ik] = str(v)
    # Dam bao day du tu node2id neu id2node thieu/khac format
    for name, idx in node2id.items():
        id2node.setdefault(idx, name)
    return node2id, id2node


def list_checkpoints(saved_models_dir: Path) -> List[Path]:
    if not saved_models_dir.exists():
        return []
    return sorted(saved_models_dir.glob("*.pth"))


def select_checkpoint(paths: DemoPaths, model_path: Optional[Path], seed: Optional[int]) -> Path:
    if model_path is not None:
        p = model_path.resolve()
        if not p.exists():
            raise FileNotFoundError(f"Khong tim thay model: {p}")
        return p
    ckpts = list_checkpoints(paths.saved_models_dir)
    if not ckpts:
        raise FileNotFoundError(
            f"Khong tim thay checkpoint .pth trong: {paths.saved_models_dir}"
        )
    if seed is not None:
        token = f"seed{seed}"
        matched = [p for p in ckpts if token in p.name]
        if not matched:
            raise FileNotFoundError(
                f"Khong tim thay checkpoint cho seed={seed} trong {paths.saved_models_dir}. "
                f"Cac file co san: {[p.name for p in ckpts]}"
            )
        return matched[0]
    # Mac dinh uu tien seed11 neu co, neu khong lay file dau tien.
    for p in ckpts:
        if "seed11" in p.name:
            return p
    return ckpts[0]


def maybe_save_checkpoint_copy(src_ckpt: Path, target_dir: Path, out_name: Optional[str] = None) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    name = out_name or src_ckpt.name
    if not name.endswith(".pth"):
        name += ".pth"
    dst = target_dir / name
    src_resolved = src_ckpt.resolve()
    dst_resolved = dst.resolve()
    if src_resolved != dst_resolved:
        shutil.copy2(src_resolved, dst_resolved)
    return dst


def build_and_load(args: argparse.Namespace, paths: DemoPaths):
    ms = _lazy_import_model_stack()
    seed_all = ms["seed_all"]
    init_data = ms["init_data"]
    init_model = ms["init_model"]
    torch = ms["torch"]

    ensure_artifacts(paths)
    config = load_json(paths.config_path)
    node2id, id2node = load_mappings(paths)
    ckpt_path = select_checkpoint(paths, args.model_path, args.seed)

    device = get_device(args.device)
    runtime_root = ensure_jodie_layout(paths, DEFAULT_DATASET)

    # Tham so theo config/artifacts; co fallback hop ly theo mac dinh TIGER wiki_talk.
    dataset = config.get("dataset", DEFAULT_DATASET)
    n_layers = int(config.get("n_layers", 1))
    n_neighbors = int(config.get("n_neighbors", 10))
    n_heads = int(config.get("n_heads", 2))
    hist_len = int(config.get("hist_len", 40))
    restarter_type = str(config.get("restarter", "seq"))
    restart_prob = float(config.get("restart_prob", 0.0))
    dropout = float(config.get("dropout", 0.1))
    strategy = str(config.get("strategy", "recent_edges"))
    hit_type = str(config.get("hit_type", "bin"))
    msg_src = str(config.get("msg_src", "left"))
    upd_src = str(config.get("upd_src", "right"))
    upd_fn = str(config.get("upd_fn", "gru"))
    tsfm_fn = str(config.get("tsfm_fn", "id"))
    dim = config.get("feature_dim", None)
    dim = int(dim) if dim is not None else None
    bs = int(args.batch_size or config.get("batch_size", 64))
    # Seed dung cho data init (loader data_seed co dinh 2020 ben trong repo).
    init_seed = int(args.seed or (config.get("seeds", [0])[0] if config.get("seeds") else 0))
    seed_all(init_seed)

    basic_data, graphs, dls = init_data(
        dataset,
        str(runtime_root),
        seed=init_seed,
        rank=None,
        world_size=None,
        num_workers=0,
        bs=bs,
        warmup_steps=0,
        subset=1.0,
        strategy=strategy,
        n_layers=n_layers,
        n_neighbors=n_neighbors,
        restarter_type=restarter_type,
        hist_len=hist_len,
    )
    (
        nfeats, efeats, full_data, train_data, val_data, test_data,
        inductive_val_data, inductive_test_data,
    ) = basic_data
    train_graph, full_graph = graphs

    model = init_model(
        nfeats, efeats, train_graph, full_graph, full_data, device,
        feature_as_buffer=(device.type == "cuda"),
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_neighbors=n_neighbors,
        hit_type=hit_type,
        dropout=dropout,
        restarter_type=restarter_type,
        hist_len=hist_len,
        msg_src=msg_src,
        upd_src=upd_src,
        msg_tsfm_type=tsfm_fn,
        mem_update_type=upd_fn,
    )

    state = torch.load(str(ckpt_path), map_location=device)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    model.graph = full_graph
    model.reset()

    context = {
        "ms": ms,
        "config": config,
        "node2id": node2id,
        "id2node": id2node,
        "ckpt_path": ckpt_path,
        "device": device,
        "runtime_root": runtime_root,
        "basic_data": basic_data,
        "graphs": graphs,
        "dls": dls,
        "model": model,
        "bs": bs,
        "restart_mode": (restart_prob > 0),
    }
    return context


def print_header(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def cmd_info(args: argparse.Namespace, paths: DemoPaths) -> None:
    ensure_artifacts(paths)
    config = load_json(paths.config_path)
    node2id, _ = load_mappings(paths)
    ckpts = list_checkpoints(paths.saved_models_dir)

    print_header("THONG TIN DE TAI / ARTIFACTS / MO HINH")
    print(f"De tai: Du doan lien ket thoi gian (Temporal Link Prediction) tren Wikipedia Talk")
    print(f"Mo ta nhiem vu: du doan kha nang user u se chinh sua trang Talk cua user v tai tuong lai.")
    print(f"Artifacts dir: {paths.artifacts_dir}")
    print(f"Saved models dir (luu model tai day): {paths.saved_models_dir}")
    print(f"So checkpoint .pth hien co: {len(ckpts)}")
    for p in ckpts:
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  - {p.name} ({size_mb:.2f} MB)")

    print("\n[Cau hinh mo hinh/du lieu]")
    keys = [
        "dataset", "num_nodes", "num_events", "feature_dim", "model", "restarter",
        "restart_prob", "hist_len", "n_neighbors", "n_layers", "n_heads",
        "batch_size", "learning_rate", "epochs", "patience", "seeds", "split",
    ]
    for k in keys:
        if k in config:
            print(f"  - {k}: {config[k]}")

    print("\n[Anh xa node]")
    print(f"  - Tong so node trong node2id: {len(node2id)}")
    sample_items = list(node2id.items())[:5]
    print(f"  - Vi du mapping (name -> id): {sample_items}")

    print("\n[Ghi chu phuong phap]")
    print("  - Du lieu su dung dinh dang JODIE/TGN (ml_wiki_talk.csv/npy/node.npy).")
    print("  - Chia train/val/test theo moc thoi gian 70%/85% va co tap inductive theo repo TIGER.")
    print("  - Suy luan la qua trinh dong thoi gian: can cap nhat trang thai bo nho theo thu tu su kien.")


def _print_csv_table(path: Path, title: str) -> None:
    if not path.exists():
        print(f"Khong tim thay {path.name}")
        return
    print(f"\n[{path.name}]")
    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(path)
        print(df.to_string(index=False))
        return
    except Exception:
        pass
    # Fallback khong can pandas
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))
    if not reader:
        print("(file rong)")
        return
    widths = [max(len(row[i]) if i < len(row) else 0 for row in reader) for i in range(len(reader[0]))]
    for r, row in enumerate(reader):
        line = "  ".join((row[i] if i < len(row) else "").ljust(widths[i]) for i in range(len(widths)))
        print(line)
        if r == 0:
            print("  ".join("-" * w for w in widths))


def cmd_metrics(args: argparse.Namespace, paths: DemoPaths) -> None:
    ensure_artifacts(paths)
    print_header("KET QUA HUAN LUYEN / DANH GIA DA LUU")
    _print_csv_table(paths.metrics_summary_path, "metrics_summary")
    _print_csv_table(paths.metrics_by_seed_path, "metrics_by_seed")


def split_dataloader(context: dict, split: str):
    _, _, val_dl, ind_val_dl, test_dl, ind_test_dl, _, _ = context["dls"]
    mapping = {
        "val": ("Validation (transductive)", val_dl),
        "test": ("Test (transductive)", test_dl),
        "ind_val": ("Validation (inductive)", ind_val_dl),
        "ind_test": ("Test (inductive)", ind_test_dl),
    }
    if split not in mapping:
        raise ValueError(f"Split khong hop le: {split}")
    return mapping[split]


def cmd_evaluate(args: argparse.Namespace, paths: DemoPaths, context: Optional[dict] = None) -> None:
    context = context or build_and_load(args, paths)
    ms = context["ms"]
    torch = ms["torch"]
    eval_edge_prediction = ms["eval_edge_prediction"]
    model = context["model"]
    device = context["device"]
    restart_mode = bool(context.get("restart_mode", False))

    splits = ["val", "test", "ind_val", "ind_test"] if args.split == "all" else [args.split]
    print_header("DANH GIA MO HINH (REPO EVALUATION: AP/AUC)")
    print(f"Checkpoint: {context['ckpt_path'].name}")
    print(f"Device: {device}")
    print(f"Restart mode: {restart_mode}")

    # Danh gia theo dung ham eval_edge_prediction cua repo (can reset/replay tuy tung che do).
    with torch.no_grad():
        for sp in splits:
            name, dl = split_dataloader(context, sp)
            model.eval()
            model.reset()
            model.graph = context["graphs"][1]  # full_graph
            if restart_mode:
                model.msg_store.clear()
                # demo nay khong dung warmup_steps (mac dinh 0 trong artifacts)
                uptodate_nodes = set()
            else:
                uptodate_nodes = set()
            ap, auc = eval_edge_prediction(
                model, dl, device, restart_mode=restart_mode, uptodate_nodes=uptodate_nodes
            )
            print(f"- {name:28s} | AP: {ap:.4f} | AUC: {auc:.4f}")


def parse_user_token(token: str, node2id: Dict[str, int], id2node: Dict[int, str]) -> int:
    token = str(token).strip()
    # Uu tien parse id noi bo neu la so
    if token.lstrip("-").isdigit():
        idx = int(token)
        if idx in id2node:
            return idx
        raise ValueError(f"ID noi bo {idx} khong ton tai trong id2node.")
    # Tra cuu theo ten goc
    if token in node2id:
        return int(node2id[token])
    # Thu tim khong phan biet hoa thuong (co the ton tai trung lap; bao ro)
    lowered = token.lower()
    matches = [name for name in node2id.keys() if name.lower() == lowered]
    if len(matches) == 1:
        return int(node2id[matches[0]])
    if len(matches) > 1:
        raise ValueError(f"Ten '{token}' khop nhieu node: {matches[:5]}...")
    raise ValueError(
        f"Khong tim thay user '{token}'. Hay truyen ID noi bo (1..N) hoac dung ten trong node2id.json."
    )


def format_node(idx: int, id2node: Dict[int, str]) -> str:
    name = id2node.get(int(idx), "<unknown>")
    return f"{idx} ({name})"


def collate_single_batch(collator, rows: Sequence[Tuple[int, int, int, float, int, int]]):
    batch = collator(list(rows))
    src_ids, dst_ids, neg_dst_ids, ts, eids, labels, comp_graph = batch
    return src_ids, dst_ids, neg_dst_ids, ts, eids, labels, comp_graph


def replay_events(
    model,
    collator,
    interaction_data,
    device,
    batch_size: int,
    desc: str = "Replay events",
    ms: Optional[dict] = None,
) -> Dict[int, set]:
    """Phat lai su kien theo thu tu thoi gian de cap nhat bo nho/trang thai mo hinh."""
    ms = ms or _lazy_import_model_stack()
    torch = ms["torch"]
    DataLoader = ms["DataLoader"]
    model.eval()
    model.graph = collator.graph
    dl = DataLoader(interaction_data, batch_size=batch_size, shuffle=False, collate_fn=collator)
    seen_outgoing: Dict[int, set] = {}
    total = 0
    with torch.no_grad():
        for src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph in dl:
            src_np = src_ids.numpy()
            dst_np = dst_ids.numpy()
            for s, d in zip(src_np.tolist(), dst_np.tolist()):
                seen_outgoing.setdefault(int(s), set()).add(int(d))
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)
            # contrast_learning se tinh diem va cap nhat bo nho/store su kien (phuc vu suy luan dong).
            _ = model.contrast_learning(src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph)
            total += len(src_np)
    print(f"[{desc}] Da replay {total} su kien.")
    return seen_outgoing


def make_eval_collator(full_graph, n_neighbors: int, n_layers: int, restarter: str, hist_len: int):
    ms = _lazy_import_model_stack()
    GraphCollator = ms["GraphCollator"]
    return GraphCollator(full_graph, n_neighbors, n_layers, restarter=restarter, hist_len=hist_len)


def get_replay_data(context: dict, history_split: str):
    ms = context.get("ms") or _lazy_import_model_stack()
    np = ms["np"]
    InteractionData = ms["InteractionData"]
    (_, _, full_data, train_data, val_data, test_data, _, _) = context["basic_data"]
    if history_split == "train":
        return train_data
    if history_split == "val":
        # Replay den het validation: train + val
        src = np.concatenate([train_data.src, val_data.src])
        dst = np.concatenate([train_data.dst, val_data.dst])
        ts = np.concatenate([train_data.ts, val_data.ts])
        eids = np.concatenate([train_data.eids, val_data.eids])
        labels = np.concatenate([train_data.labels, val_data.labels])
        return InteractionData(src, dst, ts, eids, labels, seed=0, eval=True)
    if history_split == "test":
        # Replay den het test (toan bo lich su co san) de suy luan "tuong lai gan"
        return full_data
    if history_split == "all":
        return full_data
    raise ValueError(history_split)


def resolve_time_arg(time_arg: str, replay_data) -> float:
    if str(time_arg).lower() == "latest":
        # Su dung moc sau su kien cuoi cung mot chut de truy van tuong lai.
        ts_arr = getattr(replay_data, "ts", None)
        if ts_arr is None or len(ts_arr) == 0:
            last_ts = 0.0
        else:
            try:
                last_ts = float(ts_arr.max())
            except Exception:
                last_ts = float(max(ts_arr))
        return last_ts + 1.0
    try:
        return float(time_arg)
    except Exception as e:
        raise ValueError("--time phai la 'latest' hoac mot so (timestamp).") from e


def score_pairs(
    model,
    full_graph,
    n_neighbors: int,
    n_layers: int,
    restarter: str,
    hist_len: int,
    device,
    src: int,
    dsts: Sequence[int],
    query_ts: float,
    batch_size: int = 256,
    ms: Optional[dict] = None,
):
    """Tinh diem pos_score cho cac cap (src, dst_i, query_ts). Model state can duoc replay truoc."""
    ms = ms or _lazy_import_model_stack()
    np = ms["np"]
    torch = ms["torch"]
    collator = make_eval_collator(full_graph, n_neighbors, n_layers, restarter, hist_len)
    model.eval()
    model.graph = full_graph
    # Dam bao flush message neu co pending (an toan cho truy van doc lap).
    if hasattr(model, "flush_msg"):
        model.flush_msg()

    dst_arr = np.asarray(list(dsts), dtype=np.int64)
    scores = np.empty(len(dst_arr), dtype=np.float32)
    # Chon negative dummy hop le (khac dst khi co the) de collator/hit-data on dinh.
    all_nodes = np.arange(1, getattr(full_graph, "num_node", int(dst_arr.max()) + 1))
    rng = np.random.default_rng(0)

    with torch.no_grad():
        start = 0
        while start < len(dst_arr):
            chunk = dst_arr[start:start + batch_size]
            b = len(chunk)
            src_ids = np.full(b, int(src), dtype=np.int64)
            neg_dst_ids = np.empty(b, dtype=np.int64)
            for i, d in enumerate(chunk.tolist()):
                neg = int(rng.choice(all_nodes))
                if neg == d and len(all_nodes) > 1:
                    neg = int(all_nodes[(neg % len(all_nodes)) + 0]) if neg < len(all_nodes) else 1
                    if neg == d:
                        neg = 1 if d != 1 else 2
                neg_dst_ids[i] = neg
            ts_arr = np.full(b, float(query_ts), dtype=np.float32)
            eids = np.zeros(b, dtype=np.int64)
            labels = np.zeros(b, dtype=np.int64)
            rows = list(zip(src_ids.tolist(), chunk.tolist(), neg_dst_ids.tolist(),
                            ts_arr.tolist(), eids.tolist(), labels.tolist()))
            batch = collator(rows)
            b_src, b_dst, b_neg, b_ts, b_eids, _, comp_graph = batch
            b_src = b_src.long().to(device)
            b_dst = b_dst.long().to(device)
            b_neg = b_neg.long().to(device)
            b_ts = b_ts.float().to(device)
            b_eids = b_eids.long().to(device)
            comp_graph.to(device)

            # Luu/khong lam ban trang thai truy van: contrast_learning cap nhat memory/store.
            # Ta snapshot de nhieu batch truy van khong lam troi trang thai baseline sau replay.
            mem_state = model.save_memory_state() if hasattr(model, "save_memory_state") else None
            _, _, pos_scores, _, _, _ = model.contrast_learning(
                b_src, b_dst, b_neg, b_ts, b_eids, comp_graph
            )
            if mem_state is not None:
                model.load_memory_state(mem_state)
            probs = torch.sigmoid(pos_scores.detach()).cpu().numpy().astype(np.float32)
            scores[start:start + b] = probs
            start += b
    return scores


def cmd_predict_pair(args: argparse.Namespace, paths: DemoPaths) -> None:
    if args.src is None or args.dst is None:
        raise ValueError("predict-pair yeu cau --src va --dst")
    context = build_and_load(args, paths)
    ms = context["ms"]
    cfg = context["config"]
    model = context["model"]
    device = context["device"]
    node2id, id2node = context["node2id"], context["id2node"]
    src = parse_user_token(args.src, node2id, id2node)
    dst = parse_user_token(args.dst, node2id, id2node)

    # Replay theo lich su de co trang thai bo nho hop ly truoc thoi diem truy van.
    replay_data = get_replay_data(context, args.history_split)
    query_ts = resolve_time_arg(args.time, replay_data)
    full_graph = context["graphs"][1]
    eval_collator = make_eval_collator(
        full_graph,
        int(cfg.get("n_neighbors", 10)),
        int(cfg.get("n_layers", 1)),
        str(cfg.get("restarter", "seq")),
        int(cfg.get("hist_len", 40)),
    )
    model.reset()
    model.graph = full_graph
    replay_events(model, eval_collator, replay_data, device, context["bs"], desc=f"Replay({args.history_split})", ms=ms)

    scores = score_pairs(
        model, full_graph,
        int(cfg.get("n_neighbors", 10)), int(cfg.get("n_layers", 1)),
        str(cfg.get("restarter", "seq")), int(cfg.get("hist_len", 40)),
        device, src, [dst], query_ts, batch_size=1, ms=ms,
    )
    prob = float(scores[0])

    print_header("DU DOAN XAC SUAT LIEN KET (MOT CAP)")
    print(f"Checkpoint: {context['ckpt_path'].name}")
    print(f"Nguon (u): {format_node(src, id2node)}")
    print(f"Dich  (v): {format_node(dst, id2node)}")
    print(f"Thoi diem truy van t: {query_ts} ({args.time})")
    print(f"Lich su replay: {args.history_split} ({len(replay_data)} su kien)")
    print(f"Xac suat du doan co lien ket (sigmoid score): {prob:.6f}")
    print("Dien giai: diem cang cao -> mo hinh cang tin tuong se xuat hien tuong tac u -> v tai/gan thoi diem t.")


def cmd_recommend(args: argparse.Namespace, paths: DemoPaths) -> None:
    if args.src is None:
        raise ValueError("recommend yeu cau --src")
    context = build_and_load(args, paths)
    ms = context["ms"]
    np = ms["np"]
    cfg = context["config"]
    model = context["model"]
    device = context["device"]
    node2id, id2node = context["node2id"], context["id2node"]
    src = parse_user_token(args.src, node2id, id2node)

    replay_data = get_replay_data(context, args.history_split)
    query_ts = resolve_time_arg(args.time, replay_data)
    full_graph = context["graphs"][1]
    eval_collator = make_eval_collator(
        full_graph,
        int(cfg.get("n_neighbors", 10)),
        int(cfg.get("n_layers", 1)),
        str(cfg.get("restarter", "seq")),
        int(cfg.get("hist_len", 40)),
    )
    model.reset()
    model.graph = full_graph
    seen_outgoing = replay_events(
        model, eval_collator, replay_data, device, context["bs"], desc=f"Replay({args.history_split})", ms=ms
    )

    num_nodes = int(cfg.get("num_nodes", getattr(full_graph, "num_node", 0)))
    if args.candidate_pool == "all":
        candidates = [i for i in range(1, num_nodes + 1) if i != src]
    else:
        seen_nodes = set()
        for s, ds in seen_outgoing.items():
            seen_nodes.add(s)
            seen_nodes.update(ds)
        candidates = [i for i in sorted(seen_nodes) if i != src]
        if not candidates:
            candidates = [i for i in range(1, num_nodes + 1) if i != src]

    if args.exclude_seen_dst:
        prev = seen_outgoing.get(src, set())
        candidates = [i for i in candidates if i not in prev]
        if not candidates:
            print("Khong con ung vien sau khi loai bo dich da thay; fallback ve tap ung vien ban dau.")
            candidates = [i for i in range(1, num_nodes + 1) if i != src]

    scores = score_pairs(
        model, full_graph,
        int(cfg.get("n_neighbors", 10)), int(cfg.get("n_layers", 1)),
        str(cfg.get("restarter", "seq")), int(cfg.get("hist_len", 40)),
        device, src, candidates, query_ts, batch_size=max(64, context["bs"]), ms=ms,
    )
    order = np.argsort(-scores)
    topk = min(max(1, args.topk), len(order))

    print_header("GOI Y TOP-K LIEN KET TUONG LAI (RECOMMENDATION)")
    print(f"Checkpoint: {context['ckpt_path'].name}")
    print(f"Nguon (u): {format_node(src, id2node)}")
    print(f"Thoi diem truy van t: {query_ts} ({args.time})")
    print(f"Lich su replay: {args.history_split} ({len(replay_data)} su kien)")
    print(f"So ung vien duoc cham diem: {len(candidates)} | candidate_pool={args.candidate_pool} | exclude_seen_dst={args.exclude_seen_dst}")
    print("\nTop-K dich (v) co xac suat cao nhat:")
    print(f"{'Rank':>4}  {'Dst ID':>6}  {'Prob':>10}  User")
    print("-" * 78)
    for r in range(topk):
        idx = int(order[r])
        dst = int(candidates[idx])
        prob = float(scores[idx])
        print(f"{r+1:>4}  {dst:>6}  {prob:>10.6f}  {id2node.get(dst, '<unknown>')}")

    print("\nLuu y: day la goi y dua tren trang thai dong thoi gian sau khi replay lich su;")
    print("ket qua phu thuoc moc thoi gian truy van va pham vi ung vien.")


def cmd_stream_test(args: argparse.Namespace, paths: DemoPaths) -> None:
    context = build_and_load(args, paths)
    ms = context["ms"]
    np = ms["np"]
    torch = ms["torch"]
    InteractionData = ms["InteractionData"]
    DataLoader = ms["DataLoader"]
    cfg = context["config"]
    model = context["model"]
    device = context["device"]
    id2node = context["id2node"]
    (_, _, full_data, train_data, val_data, test_data, _, _) = context["basic_data"]
    full_graph = context["graphs"][1]

    # Replay train+val, sau do stream tren test va in xac suat canh that (pos) vs negative mau.
    collator = make_eval_collator(
        full_graph,
        int(cfg.get("n_neighbors", 10)),
        int(cfg.get("n_layers", 1)),
        str(cfg.get("restarter", "seq")),
        int(cfg.get("hist_len", 40)),
    )
    model.reset()
    model.graph = full_graph

    pre_data_src = np.concatenate([train_data.src, val_data.src])
    pre_data_dst = np.concatenate([train_data.dst, val_data.dst])
    pre_data_ts = np.concatenate([train_data.ts, val_data.ts])
    pre_data_eids = np.concatenate([train_data.eids, val_data.eids])
    pre_data_labels = np.concatenate([train_data.labels, val_data.labels])
    pre_data = InteractionData(pre_data_src, pre_data_dst, pre_data_ts, pre_data_eids, pre_data_labels, seed=0, eval=True)
    replay_events(model, collator, pre_data, device, context["bs"], desc="Replay(train+val)", ms=ms)

    test_dl = DataLoader(test_data, batch_size=1, shuffle=False, collate_fn=collator)
    print_header("STREAM DU DOAN TREN TAP TEST (VI DU CHI TIET)")
    print(f"Checkpoint: {context['ckpt_path'].name}")
    print("Moi dong: canh that (u,v,t), xac suat du doan cho canh that va canh am mau ngau nhien.")
    print(f"{'Idx':>4}  {'t':>12}  {'u -> v':<28}  {'P(pos)':>10}  {'P(neg)':>10}  Neg dst")
    print("-" * 100)

    shown = 0
    idx = 0
    with torch.no_grad():
        for src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph in test_dl:
            s = int(src_ids.item())
            d = int(dst_ids.item())
            n = int(neg_dst_ids.item())
            tval = float(ts.item())
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts_t = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)
            _, _, pos_scores, neg_scores, _, _ = model.contrast_learning(
                src_ids, dst_ids, neg_dst_ids, ts_t, eids, comp_graph
            )
            p_pos = float(torch.sigmoid(pos_scores)[0].detach().cpu().item())
            p_neg = float(torch.sigmoid(neg_scores)[0].detach().cpu().item())
            if shown < args.max_events:
                uv = f"{s}->{d}"
                print(f"{idx:>4}  {tval:>12.1f}  {uv:<28}  {p_pos:>10.6f}  {p_neg:>10.6f}  {format_node(n, id2node)}")
                shown += 1
            idx += 1
            if shown >= args.max_events:
                break
    print(f"\nDa hien thi {shown} / {len(test_data)} su kien test (stream dung thu tu thoi gian).")


def cmd_save_model(args: argparse.Namespace, paths: DemoPaths, context: Optional[dict] = None) -> None:
    # Luu/copy checkpoint vao thu muc dich (mac dinh: saved_models duoc chi dinh).
    # Neu context da co (da nap mo hinh) thi tai su dung, tranh nap lai.
    if context is not None and "ckpt_path" in context:
        src_ckpt = Path(context["ckpt_path"]).resolve()
    else:
        ensure_artifacts(paths)
        src_ckpt = select_checkpoint(paths, args.model_path, args.seed)
    out_dir = (args.out_dir.resolve() if args.out_dir is not None else paths.saved_models_dir.resolve())
    dst = maybe_save_checkpoint_copy(src_ckpt, out_dir, args.out_name)

    print_header("LUU / XUAT CHECKPOINT MO HINH")
    print(f"Checkpoint nguon: {src_ckpt}")
    print(f"Thu muc dich: {out_dir}")
    print(f"File da luu: {dst}")
    if dst.exists():
        print(f"Kich thuoc: {dst.stat().st_size / (1024*1024):.2f} MB")
    print("Yeu cau 'save model o day' duoc dap ung bang viec luu/copy checkpoint vao thu muc chi dinh.")


def cmd_list_checkpoints(args: argparse.Namespace, paths: DemoPaths) -> None:
    ensure_artifacts(paths)
    ckpts = list_checkpoints(paths.saved_models_dir)
    print_header("DANH SACH CHECKPOINT")
    print(f"Thu muc: {paths.saved_models_dir}")
    if not ckpts:
        print("(khong co file .pth)")
        return
    for p in ckpts:
        print(f"- {p.name}  |  {p.stat().st_size/(1024*1024):.2f} MB  |  {time.ctime(p.stat().st_mtime)}")


def cmd_demo(args: argparse.Namespace, paths: DemoPaths) -> None:
    print_header("DEMO TONG QUAN: DU DOAN LIEN KET THOI GIAN VOI TIGER (WIKIPEDIA TALK)")
    cmd_info(args, paths)
    cmd_metrics(args, paths)
    cmd_list_checkpoints(args, paths)

    # Nap 1 lan de minh hoa evaluate nhanh + recommend mau (neu co checkpoint va data hop le).
    context = None
    try:
        context = build_and_load(args, paths)
    except Exception as e:
        print(f"\n[Canh bao] Khong the nap mo hinh/dependencies day du de chay suy luan: {e}")
        print("Ban van co the xem info/metrics/list-checkpoints. Hay cai dat torch, pandas, sklearn, tqdm,... va thu lai.")
        return

    # Danh gia nhanh tren tap test (mac dinh) de minh hoa.
    try:
        eval_args = argparse.Namespace(**vars(args))
        eval_args.split = "test"
        cmd_evaluate(eval_args, paths, context=context)
    except Exception as e:
        print(f"\n[Canh bao] Loi khi evaluate: {e}")

    # Goi y Top-K mau cho mot node nguon pho bien (lay node xuat hien nhieu hoac node dau tien trong mapping).
    try:
        _, _, full_data, *_ = context["basic_data"]
        # Chon src co nhieu tuong tac xuat phat nhat de demo truc quan.
        values, counts = context["ms"]["np"].unique(full_data.src, return_counts=True)
        demo_src = int(values[counts.argmax()]) if len(values) else 1
        rec_args = argparse.Namespace(**vars(args))
        rec_args.src = str(demo_src)
        rec_args.topk = min(10, args.topk)
        rec_args.history_split = "all"
        rec_args.time = "latest"
        rec_args.candidate_pool = "all"
        rec_args.exclude_seen_dst = False
        cmd_recommend(rec_args, paths)
    except Exception as e:
        print(f"\n[Canh bao] Loi khi recommend mau: {e}")

    # Dam bao luu/copy model vao thu muc saved_models chi dinh.
    try:
        save_args = argparse.Namespace(**vars(args))
        save_args.out_dir = paths.saved_models_dir
        save_args.out_name = context["ckpt_path"].name
        cmd_save_model(save_args, paths, context=context)
    except Exception as e:
        print(f"\n[Canh bao] Loi khi save-model: {e}")

    print_header("HUONG DAN MO RONG")
    print("- predict-pair: python demo_link_prediction_wiki_talk.py predict-pair --src <id|name> --dst <id|name> --time latest")
    print("- recommend:    python demo_link_prediction_wiki_talk.py recommend --src <id|name> --topk 10 --history-split all")
    print("- stream-test:  python demo_link_prediction_wiki_talk.py stream-test --max-events 30")
    print("- evaluate all: python demo_link_prediction_wiki_talk.py evaluate --split all")
    print("- save-model:   python demo_link_prediction_wiki_talk.py save-model --out-dir wiki_talk_tiger_artifacts/artifacts/saved_models")


def main() -> int:
    args = parse_args()
    paths = resolve_paths(args)
    try:
        if args.command == "info":
            cmd_info(args, paths)
        elif args.command == "metrics":
            cmd_metrics(args, paths)
        elif args.command == "list-checkpoints":
            cmd_list_checkpoints(args, paths)
        elif args.command == "evaluate":
            cmd_evaluate(args, paths)
        elif args.command == "predict-pair":
            cmd_predict_pair(args, paths)
        elif args.command == "recommend":
            cmd_recommend(args, paths)
        elif args.command == "stream-test":
            cmd_stream_test(args, paths)
        elif args.command == "save-model":
            cmd_save_model(args, paths)
        elif args.command == "demo":
            cmd_demo(args, paths)
        else:
            raise ValueError(f"Lenh khong ho tro: {args.command}")
        return 0
    except KeyboardInterrupt:
        print("\nDa dung boi nguoi dung.")
        return 130
    except Exception as e:
        print(f"\n[LOI] {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
