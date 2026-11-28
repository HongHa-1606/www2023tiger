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
from .temporal_protocol import timestamp_batch_indices
from .utils import BackgroundThreadGenerator


def _protocol_history_batches(data, batch_size):
    yield from timestamp_batch_indices(data.ts, data.eids, batch_size)


def _clone_memory_state(state):
    return tuple(component.clone() for component in state)


def _protocol_rows(data, indices, negative_by_event):
    rows = []
    for index in indices:
        event_id = int(data.eids[index])
        negative_dst = negative_by_event.get(event_id)
        if negative_dst is None:
            negative_dst = int(data.neg_dst[index])
        rows.append((
            int(data.src[index]),
            int(data.dst[index]),
            int(negative_dst),
            float(data.ts[index]),
            event_id,
            int(data.labels[index]),
        ))
    return rows


def _restart_batch(model, computation_graph, ts, device, restart_mode, uptodate_nodes):
    if not restart_mode:
        return
    involved_nodes = computation_graph.np_computation_graph_nodes
    restart_nodes = set(involved_nodes) - uptodate_nodes
    if restart_nodes:
        restart_ids = torch.tensor(list(restart_nodes)).long().to(device)
        model.restart(
            restart_ids, torch.full((len(restart_ids),), ts.min().item(), device=device)
        )
        uptodate_nodes.update(restart_nodes)


def _eval_protocol_binary(model, dl, device, restart_mode, uptodate_nodes):
    target_data = dl.dataset
    history_data = getattr(target_data, "protocol_history_data", target_data)
    target_eids = set(map(int, target_data.eids))
    negative_rows = getattr(target_data, "protocol_negatives", None)
    if negative_rows is None:
        raise ValueError("Dataset is missing fixed temporal negative samples.")
    random_negatives = negative_rows[
        (negative_rows["mode"] == "random")
        & (negative_rows["candidate_index"] == 0)
    ]
    negative_by_event = {
        int(row.event_id): int(row.negative_dst)
        for row in random_negatives.itertuples(index=False)
    }
    positive_scores = []
    negative_scores = []
    uptodate_nodes = set() if uptodate_nodes is None else uptodate_nodes
    model.eval()

    with torch.no_grad():
        batch_size = (
            getattr(target_data, "protocol_batch_size", None)
            or dl.batch_size
            or 64
        )
        for indices in _protocol_history_batches(history_data, batch_size):
            rows = _protocol_rows(history_data, indices, negative_by_event)
            batch = dl.collate_fn(rows)
            src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph = batch
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)
            _restart_batch(
                model, comp_graph, ts, device, restart_mode, uptodate_nodes
            )
            _, _, pos, neg, *_ = model.contrast_learning(
                src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph
            )
            for index, positive, negative in zip(
                indices, pos.detach().cpu().numpy(), neg.detach().cpu().numpy()
            ):
                if int(history_data.eids[index]) in target_eids:
                    positive_scores.append(float(positive))
                    negative_scores.append(float(negative))

    if not positive_scores:
        raise ValueError("No validation/test events have fixed random negatives.")
    scores = np.concatenate([positive_scores, negative_scores])
    labels = np.concatenate([
        np.ones(len(positive_scores)), np.zeros(len(negative_scores))
    ])
    valid = np.isfinite(scores)
    if not valid.all():
        warnings.warn(f"Skipping {int((~valid).sum())} non-finite protocol scores.")
        scores = scores[valid]
        labels = labels[valid]
    if len(np.unique(labels)) != 2:
        raise ValueError("Protocol evaluation requires both positive and negative scores.")
    seed = int(getattr(target_data, "protocol_seed", 42))
    split = str(getattr(target_data, "protocol_split", "validation"))
    split_offset = 0 if split == "validation" else 1
    shuffled_labels = np.random.default_rng(seed + split_offset).permutation(labels)
    target_data.protocol_shuffled_auc = float(
        roc_auc_score(shuffled_labels, scores)
    )
    return average_precision_score(labels, scores), roc_auc_score(labels, scores)


def eval_edge_prediction(model: TIGER, dl: DataLoader, 
                         device: torch.device,
                         restart_mode: bool,
                         uptodate_nodes: Optional[set]=None,
                         mean_over_n_samples: int=200):
    if hasattr(dl.dataset, "protocol_negatives"):
        return _eval_protocol_binary(
            model, dl, device, restart_mode, uptodate_nodes
        )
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


def _eval_protocol_ranking(model, dl, device, restart_mode, uptodate_nodes):
    target_data = dl.dataset
    history_data = getattr(target_data, "protocol_history_data", target_data)
    negative_rows = getattr(target_data, "protocol_negatives", None)
    if negative_rows is None:
        raise ValueError("Dataset is missing fixed temporal negative samples.")
    target_eids = set(map(int, target_data.eids))
    candidates_by_event = defaultdict(lambda: defaultdict(list))
    for row in negative_rows.itertuples(index=False):
        candidates_by_event[int(row.event_id)][str(row.mode)].append(
            (int(row.candidate_index), int(row.negative_dst))
        )
    for modes in candidates_by_event.values():
        for mode in modes:
            modes[mode].sort()

    scored = {"random": {}, "hard": {}}
    uptodate_nodes = set() if uptodate_nodes is None else uptodate_nodes
    model.eval()

    with torch.no_grad():
        batch_size = (
            getattr(target_data, "protocol_batch_size", None)
            or dl.batch_size
            or 64
        )
        for indices in _protocol_history_batches(history_data, batch_size):
            batch_candidates = []
            candidate_metadata = []
            commit_negatives = {}
            for index in indices:
                event_id = int(history_data.eids[index])
                event_candidates = candidates_by_event.get(event_id, {})
                available = []
                for mode in ("random", "hard"):
                    values = event_candidates.get(mode, [])
                    if values:
                        available.extend(
                            (mode, candidate_index, negative_dst)
                            for candidate_index, negative_dst in values
                        )
                if available:
                    commit_negatives[event_id] = available[0][2]
                    for mode, candidate_index, negative_dst in available:
                        batch_candidates.append((
                            int(history_data.src[index]),
                            int(history_data.dst[index]),
                            negative_dst,
                            float(history_data.ts[index]),
                            event_id,
                            int(history_data.labels[index]),
                        ))
                        candidate_metadata.append(
                            (event_id, mode, candidate_index)
                        )
                else:
                    commit_negatives[event_id] = int(history_data.neg_dst[index])

            commit_rows = _protocol_rows(
                history_data, indices, commit_negatives
            )
            candidate_batches = []
            for start in range(0, len(batch_candidates), 1024):
                end = min(start + 1024, len(batch_candidates))
                candidate_batches.append((
                    dl.collate_fn(batch_candidates[start:end]),
                    candidate_metadata[start:end],
                ))
            commit_batch = dl.collate_fn(commit_rows)
            involved_nodes = set()
            for candidate_batch, _ in candidate_batches:
                involved_nodes.update(
                    candidate_batch[-1].np_computation_graph_nodes
                )
            involved_nodes.update(commit_batch[-1].np_computation_graph_nodes)
            if restart_mode:
                restart_nodes = involved_nodes - uptodate_nodes
                if restart_nodes:
                    restart_ids = torch.tensor(list(restart_nodes)).long().to(device)
                    model.restart(
                        restart_ids,
                        torch.full(
                            (len(restart_ids),),
                            min(row[3] for row in commit_rows),
                            device=device,
                        ),
                    )
                    uptodate_nodes.update(restart_nodes)
            batch_memory_state = model.save_memory_state()

            for candidate_batch, metadata_rows in candidate_batches:
                model.load_memory_state(_clone_memory_state(batch_memory_state))
                csrc, cdst, cneg, cts, ceids, _, cgraph = candidate_batch
                csrc = csrc.long().to(device)
                cdst = cdst.long().to(device)
                cneg = cneg.long().to(device)
                cts = cts.float().to(device)
                ceids = ceids.long().to(device)
                cgraph.to(device)
                _, _, pos, neg, *_ = model.contrast_learning(
                    csrc, cdst, cneg, cts, ceids, cgraph
                )
                pos_values = pos.detach().cpu().numpy()
                neg_values = neg.detach().cpu().numpy()
                for metadata, positive, negative in zip(
                    metadata_rows, pos_values, neg_values
                ):
                    event_id, mode, candidate_index = metadata
                    if event_id not in target_eids:
                        continue
                    result = scored[mode].setdefault(
                        event_id, {"positive": float(positive), "negatives": []}
                    )
                    result["negatives"].append((candidate_index, float(negative)))

            model.load_memory_state(_clone_memory_state(batch_memory_state))
            src_ids, dst_ids, neg_dst_ids, ts, eids, _, comp_graph = commit_batch
            src_ids = src_ids.long().to(device)
            dst_ids = dst_ids.long().to(device)
            neg_dst_ids = neg_dst_ids.long().to(device)
            ts = ts.float().to(device)
            eids = eids.long().to(device)
            comp_graph.to(device)
            model.contrast_learning(
                src_ids, dst_ids, neg_dst_ids, ts, eids, comp_graph
            )

    metadata = getattr(history_data, "protocol_metadata", None)

    def event_metadata(event_id):
        if metadata is None or event_id not in metadata.index:
            return {"is_new": False, "transductive": False, "hidden": False}
        row = metadata.loc[event_id]
        return {
            "is_new": bool(row.get("is_new", False)),
            "transductive": bool(row.get("is_transductive", False)),
            "hidden": bool(row.get("is_inductive_hidden", False)),
        }

    scopes = {
        "Test-all": lambda m: True,
        "Test-new": lambda m: m["is_new"],
        "Transductive": lambda m: m["transductive"],
        "Inductive-hidden": lambda m: m["hidden"],
        "Other-unseen": lambda m: not m["transductive"] and not m["hidden"],
        "Test-new x transductive": lambda m: m["is_new"] and m["transductive"],
        "Test-new x inductive-hidden": lambda m: m["is_new"] and m["hidden"],
        "Test-new x other-unseen": lambda m:
            m["is_new"] and not m["transductive"] and not m["hidden"],
    }
    results = []
    for mode, events in scored.items():
        for scope, include in scopes.items():
            labels = []
            scores = []
            reciprocal_ranks = []
            hits = {1: [], 10: [], 50: []}
            total_negatives = 0
            event_count = 0
            for event_id, prediction in events.items():
                if not include(event_metadata(event_id)):
                    continue
                ordered = sorted(prediction["negatives"])
                negative_scores = np.asarray(
                    [score for _, score in ordered], dtype=np.float64
                )
                if mode == "random":
                    ap_negatives = negative_scores[:1]
                else:
                    ap_negatives = negative_scores
                if not len(negative_scores):
                    continue
                positive_score = prediction["positive"]
                if not np.isfinite(positive_score) or not np.isfinite(
                    negative_scores
                ).all():
                    warnings.warn(
                        f"Skipping non-finite protocol scores for event {event_id}."
                    )
                    continue
                rank_greater = int(np.sum(negative_scores > positive_score))
                rank_tied = int(np.isclose(
                    negative_scores, positive_score, rtol=1e-6, atol=1e-8
                ).sum())
                rank = 1.0 + rank_greater + 0.5 * rank_tied
                reciprocal_ranks.append(1.0 / rank)
                for k in hits:
                    hits[k].append(float(rank <= k))
                labels.extend([1] + [0] * len(ap_negatives))
                scores.extend([positive_score] + ap_negatives.tolist())
                total_negatives += len(negative_scores)
                event_count += 1

            if event_count:
                auc = float(roc_auc_score(labels, scores))
                ap = float(average_precision_score(labels, scores))
                mrr = float(np.mean(reciprocal_ranks))
                hit_values = {k: float(np.mean(values)) for k, values in hits.items()}
            else:
                auc = ap = mrr = None
                hit_values = {k: None for k in hits}
            results.append({
                "split": getattr(target_data, "protocol_split", "unknown"),
                "negative_type": mode,
                "scope": scope,
                "events": event_count,
                "negative_candidates": total_negatives,
                "mean_negatives_per_event": (
                    total_negatives / event_count if event_count else 0.0
                ),
                "ap": ap,
                "auc": auc,
                "mrr": mrr,
                "hits_at_1": hit_values[1],
                "hits_at_10": hit_values[10],
                "hits_at_50": hit_values[50],
            })
    return results


def eval_edge_ranking(model: TIGER, dl: DataLoader, device: torch.device,
                      full_data, train_data, restart_mode: bool, *,
                      uptodate_nodes: Optional[set]=None,
                      candidate_count: int=100, seed: int=0):
    """Evaluate rankings from stored negatives while replaying causal history."""
    if hasattr(dl.dataset, "protocol_negatives"):
        return _eval_protocol_ranking(
            model, dl, device, restart_mode, uptodate_nodes
        )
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
