from collections import defaultdict
from typing import Optional, Tuple
import warnings
import math
import tqdm
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score

from .model.basic_modules import MLP
from .model.tiger import TIGER
from .utils import BackgroundThreadGenerator


def eval_edge_prediction(model: TIGER, dl: DataLoader, 
                         device: torch.device,
                         restart_mode: bool,
                         uptodate_nodes: Optional[set]=None,
                         mean_over_n_samples: int=200):
    model.eval()
    it = BackgroundThreadGenerator(dl)
    val_ap = []
    val_auc = []
    pos_all_preds = []
    neg_all_preds = []
    uptodate_nodes = set() if uptodate_nodes is None else uptodate_nodes
    with torch.no_grad():
        it = tqdm.tqdm(it, total=len(dl), ncols=50)
        for src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph in it:
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)

            if restart_mode:  # lazy restart
                involved_nodes = comp_graph.np_computation_graph_nodes
                restart_nodes = set(involved_nodes) - set(uptodate_nodes)
                r_nids = torch.tensor(list(restart_nodes)).long().to(device)
                model.restart(r_nids, torch.full((len(r_nids),), ts.min().item()).to(device))
                uptodate_nodes.update(restart_nodes)

            _1, _2, pos_scores, neg_scores, *_ = model.contrast_learning(
                src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph)

            pos_all_preds.append(pos_scores.sigmoid().cpu().numpy())
            neg_all_preds.append(neg_scores.sigmoid().cpu().numpy())

    pos_all_preds = np.concatenate(pos_all_preds)
    neg_all_preds = np.concatenate(neg_all_preds)
    n = math.ceil(len(pos_all_preds) / mean_over_n_samples)
    for i in range(n):
        l = i * mean_over_n_samples
        r = min((i+1) * mean_over_n_samples, len(pos_all_preds))
        bs = r - l
        pred_score = np.concatenate([pos_all_preds[l:r], neg_all_preds[l:r]])
        true_label = np.concatenate([np.ones(bs), np.zeros(bs)])
        valid_mask = np.isfinite(pred_score)
        # TODO: unreproducible bug: pred_score are all nan
        if not np.all(valid_mask):
            warnings.warn(f'Encounter invalid values: {pred_score[~valid_mask]}')
            pred_score = pred_score[valid_mask]
            true_label = true_label[valid_mask]

        val_ap.append(average_precision_score(true_label, pred_score))
        val_auc.append(roc_auc_score(true_label, pred_score))
    return np.mean(val_ap), np.mean(val_auc)


def eval_edge_ranking(model: TIGER, dl: DataLoader, device: torch.device,
                      full_data, train_data, restart_mode: bool, *,
                      uptodate_nodes: Optional[set]=None,
                      candidate_count: int=100, seed: int=0):
    """Evaluate temporal ranking with unseen and historical negative candidates."""
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")

    test_data = dl.dataset
    test_order = np.argsort(test_data.eids, kind="stable")
    if len(test_order) == 0:
        return []

    full_order = np.argsort(full_data.eids, kind="stable")
    full_src = np.asarray(full_data.src)[full_order]
    full_dst = np.asarray(full_data.dst)[full_order]
    full_eids = np.asarray(full_data.eids)[full_order]
    test_eids = np.asarray(test_data.eids)[test_order]

    all_targets = defaultdict(set)
    first_eid = {}
    for src, dst, eid in zip(full_src, full_dst, full_eids):
        src, dst, eid = int(src), int(dst), int(eid)
        all_targets[src].add(dst)
        first_eid.setdefault((src, dst), eid)

    train_nodes = set(map(int, train_data.src)) | set(map(int, train_data.dst))
    active_nodes = set()
    historical_targets = defaultdict(set)
    test_start_eid = int(test_eids[0])
    for src, dst in zip(full_src[full_eids < test_start_eid],
                         full_dst[full_eids < test_start_eid]):
        src, dst = int(src), int(dst)
        active_nodes.update((src, dst))
        historical_targets[src].add(dst)

    rng = np.random.default_rng(seed)
    uptodate_nodes = set() if uptodate_nodes is None else set(uptodate_nodes)
    negative_types = ("temporal_unseen", "historical")
    scored_events = {name: [] for name in negative_types}
    pending_rows = []
    pending_events = []

    def flush_pending():
        if not pending_rows:
            return
        src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph = dl.collate_fn(pending_rows)
        src_ids = src_ids.long().to(device)
        dst_ids = dst_ids.long().to(device)
        neg_dst_ids = neg_dst_ids.long().to(device)
        ts = ts.float().to(device)
        eids = eids.long().to(device)
        comp_graph.to(device)

        if restart_mode:
            involved_nodes = comp_graph.np_computation_graph_nodes
            restart_nodes = set(involved_nodes) - uptodate_nodes
            if restart_nodes:
                r_nids = torch.tensor(list(restart_nodes)).long().to(device)
                model.restart(
                    r_nids, torch.full((len(r_nids),), ts.min().item(), device=device)
                )
                uptodate_nodes.update(restart_nodes)

        _, _, pos_scores, neg_scores, *_ = model.contrast_learning(
            src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph
        )
        pos_scores = pos_scores.detach().cpu().numpy()
        neg_scores = neg_scores.detach().cpu().numpy()

        for start, end, metadata in pending_events:
            positive_score = float(pos_scores[start])
            candidate_scores = neg_scores[start:end].astype(float)
            if not np.isfinite(positive_score) or not np.isfinite(candidate_scores).all():
                warnings.warn(
                    f"Skipping non-finite ranking scores for event {metadata['eid']}"
                )
                continue
            for negative_type in negative_types:
                candidates = metadata["candidates"][negative_type]
                if candidates:
                    count = len(candidates)
                    scores = candidate_scores[
                        metadata["offsets"][negative_type]:
                        metadata["offsets"][negative_type] + count
                    ]
                    scored_events[negative_type].append({
                        "positive": positive_score,
                        "negatives": scores,
                        "is_new": metadata["is_new"],
                        "transductive": metadata["transductive"],
                    })
        pending_rows.clear()
        pending_events.clear()

    model.eval()
    with torch.no_grad():
        progress = tqdm.tqdm(test_order, total=len(test_order), ncols=60)
        for index in progress:
            src = int(test_data.src[index])
            dst = int(test_data.dst[index])
            ts = float(test_data.ts[index])
            eid = int(test_data.eids[index])
            label = int(test_data.labels[index])

            unseen_pool = active_nodes - {src} - all_targets[src]
            historical_pool = historical_targets[src] - {dst, src}
            candidates = {}
            for negative_type, pool in (
                ("temporal_unseen", unseen_pool),
                ("historical", historical_pool),
            ):
                ordered_pool = np.asarray(sorted(pool), dtype=np.int64)
                n_sample = min(candidate_count, len(ordered_pool))
                if n_sample:
                    candidates[negative_type] = rng.choice(
                        ordered_pool, size=n_sample, replace=False
                    ).tolist()
                else:
                    candidates[negative_type] = []

            all_candidates = (
                candidates["temporal_unseen"] + candidates["historical"]
            )
            if not all_candidates:
                fallback_pool = sorted(active_nodes - {src, dst})
                if not fallback_pool:
                    fallback_pool = sorted(
                        (set(map(int, full_src)) | set(map(int, full_dst))) - {src, dst}
                    )
                if not fallback_pool:
                    raise ValueError(f"No candidate node available for test event {eid}")
                all_candidates = [fallback_pool[0]]
                candidates["fallback"] = all_candidates

            offsets = {
                "temporal_unseen": 0,
                "historical": len(candidates["temporal_unseen"]),
            }
            start = len(pending_rows)
            for neg_dst in all_candidates:
                pending_rows.append((src, dst, int(neg_dst), ts, eid, label))
            end = len(pending_rows)
            pending_events.append((start, end, {
                "eid": eid,
                "is_new": first_eid[(src, dst)] == eid,
                "transductive": src in train_nodes and dst in train_nodes,
                "candidates": candidates,
                "offsets": offsets,
            }))

            active_nodes.update((src, dst))
            historical_targets[src].add(dst)
            flush_pending()

    scopes = {
        "Test-all": lambda event: True,
        "Test-new": lambda event: event["is_new"],
        "Transductive": lambda event: event["transductive"],
        "Inductive": lambda event: not event["transductive"],
        "Test-new × transductive": lambda event:
            event["is_new"] and event["transductive"],
        "Test-new × inductive": lambda event:
            event["is_new"] and not event["transductive"],
    }
    results = []
    for negative_type, events in scored_events.items():
        for scope, include_event in scopes.items():
            selected = [event for event in events if include_event(event)]
            labels = []
            scores = []
            reciprocal_ranks = []
            hits = {1: [], 10: [], 50: []}
            candidate_total = 0
            for event in selected:
                negative_scores = event["negatives"]
                if len(negative_scores) == 0:
                    continue
                positive_score = event["positive"]
                greater = int(np.sum(negative_scores > positive_score))
                tied = int(np.isclose(
                    negative_scores, positive_score, rtol=1e-6, atol=1e-8
                ).sum())
                rank = 1.0 + greater + 0.5 * tied
                reciprocal_ranks.append(1.0 / rank)
                for k in hits:
                    hits[k].append(float(rank <= k))
                labels.extend([1] + [0] * len(negative_scores))
                scores.extend([positive_score] + negative_scores.tolist())
                candidate_total += len(negative_scores)

            if reciprocal_ranks:
                ap = float(average_precision_score(labels, scores))
                auc = float(roc_auc_score(labels, scores))
                mrr = float(np.mean(reciprocal_ranks))
                hit_values = {k: float(np.mean(values)) for k, values in hits.items()}
            else:
                ap = auc = mrr = None
                hit_values = {k: None for k in hits}
            results.append({
                "negative_type": negative_type,
                "scope": scope,
                "events": len(reciprocal_ranks),
                "negative_candidates": candidate_total,
                "mean_negatives_per_event": (
                    candidate_total / len(reciprocal_ranks) if reciprocal_ranks else 0.0
                ),
                "ap": ap,
                "auc": auc,
                "mrr": mrr,
                "hits_at_1": hit_values[1],
                "hits_at_10": hit_values[10],
                "hits_at_50": hit_values[50],
            })
    return results


@torch.no_grad()
def eval_node_classification(encoder: TIGER, decoder: MLP, dl: DataLoader, 
                             device: torch.device
    ) -> float:
    preds = []
    trues = []
    it = BackgroundThreadGenerator(dl)
    it = tqdm.tqdm(it, total=len(dl), ncols=50)
    encoder.eval()
    decoder.eval()
    for src_ids, dst_ids, neg_dst_ids, ts, eids, labels, comp_graph in it:
        bs = len(src_ids)
        src_ids = src_ids.long().to(device)
        dst_ids = dst_ids.long().to(device)
        neg_dst_ids = neg_dst_ids.long().to(device)
        ts = ts.float().to(device)
        eids = eids.long().to(device)
        # labels = labels.float().to(device)
        comp_graph.to(device)

        _, h, *_ = encoder.contrast_learning(src_ids, dst_ids, neg_dst_ids, 
                                             ts, eids, comp_graph)
        scores = decoder(h[:bs])
        preds.append(scores.sigmoid().cpu().numpy())
        trues.append(labels.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    eval_auc = roc_auc_score(trues, preds)
    return eval_auc


def warmup(model: TIGER, dl: DataLoader, device: torch.device,
           uptodate_nodes: Optional[set]=None):
    """
    Only valid in restart mode.
    """
    model.eval()
    it = BackgroundThreadGenerator(dl)
    uptodate_nodes = set() if uptodate_nodes is None else uptodate_nodes
    with torch.no_grad():
        it = tqdm.tqdm(it, total=len(dl), ncols=50)
        for src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph in it:
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)

            # lazy restart
            involved_nodes = comp_graph.np_computation_graph_nodes
            restart_nodes = set(involved_nodes) - set(uptodate_nodes)
            r_nids = torch.tensor(list(restart_nodes)).long().to(device)
            model.restart(r_nids, torch.full((len(r_nids),), ts.min().item()).to(device))
            uptodate_nodes.update(restart_nodes)

            model.contrast_learning(src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph)

    return uptodate_nodes


@torch.no_grad()
def encode_trajectory(model: TIGER, dl: DataLoader, device: torch.device, 
                      agg: str, use_src: bool=True, use_dst: bool=True):
    node_reprs = np.zeros((model.n_nodes, model.nfeat_dim))
    node_counts = np.zeros(model.n_nodes)
    
    model.eval()
    model.reset()
    it = BackgroundThreadGenerator(dl)
    it = tqdm.tqdm(it, total=len(dl), ncols=50)
    for src_ids, dst_ids, neg_dst_ids, ts, eids, labels, comp_graph in it:
        bs = len(src_ids)
        np_src_ids = src_ids.numpy()
        np_dst_ids = dst_ids.numpy()

        src_ids = src_ids.long().to(device)
        dst_ids = dst_ids.long().to(device)
        neg_dst_ids = neg_dst_ids.long().to(device)
        ts = ts.float().to(device)
        eids = eids.long().to(device)
        labels = labels.long().to(device)
        comp_graph.to(device)

        _, h,  *_ = model.contrast_learning(
            src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph
        )
        h = h.cpu().numpy()
        
        if use_src:
            for i, node in enumerate(np_src_ids):
                if agg == 'last':
                    node_reprs[node] = h[i]
                elif agg == 'max':
                    node_reprs[node] = np.maximum(node_reprs[node], h[i])
                else:
                    node_reprs[node] += h[i]
                node_counts[node] += 1
        if use_dst:
            for j, node in enumerate(np_dst_ids):
                i = j + bs
                if agg == 'last':
                    node_reprs[node] = h[i]
                elif agg == 'max':
                    node_reprs[node] = np.maximum(node_reprs[node], h[i])
                else:
                    node_reprs[node] = h[i]
                node_counts[node] += 1
        
    if agg == 'mean':
        node_reprs /= (node_counts[:, None] + 1e-7)
        
    return node_reprs
