from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd


PROTOCOL_SEEDS = (42, 43, 44, 45, 46)
EVAL_NEGATIVE_COLUMNS = (
    "split",
    "event_id",
    "ts",
    "src",
    "dst",
    "mode",
    "negative_type",
    "candidate_index",
    "negative_dst",
)


def timestamp_batch_indices(ts, event_ids, batch_size: int):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    ts = np.asarray(ts)
    event_ids = np.asarray(event_ids)
    if len(ts) != len(event_ids):
        raise ValueError("ts and event_ids must have equal lengths.")
    order = np.lexsort((event_ids, ts))
    timestamps = ts[order]
    batches: List[int] = []
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or timestamps[end] != timestamps[start]:
            timestamp_group = order[start:end]
            if batches and len(batches) + len(timestamp_group) > batch_size:
                yield np.asarray(batches, dtype=np.int64)
                batches = []
            batches.extend(timestamp_group.tolist())
            if len(batches) >= batch_size:
                yield np.asarray(batches, dtype=np.int64)
                batches = []
            start = end
    if batches:
        yield np.asarray(batches, dtype=np.int64)


def build_temporal_split(
    events: pd.DataFrame,
    *,
    train_quantile: float = 0.70,
    validation_quantile: float = 0.85,
    hidden_fraction: float = 0.10,
    hidden_seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    required = {"u", "i", "ts"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing event columns: {sorted(missing)}")
    if not 0.0 < train_quantile < validation_quantile < 1.0:
        raise ValueError("Require 0 < train_quantile < validation_quantile < 1.")
    if not 0.0 < hidden_fraction < 1.0:
        raise ValueError("hidden_fraction must be between 0 and 1.")

    frame = events.copy()
    id_column = "idx" if "idx" in frame.columns else (
        "eid" if "eid" in frame.columns else None
    )
    if id_column is None:
        frame["event_id"] = np.arange(len(frame), dtype=np.int64)
        id_column = "event_id"
    sort_columns = ["ts"]
    if "revid" in frame.columns:
        sort_columns.append("revid")
    elif id_column != "event_id":
        sort_columns.append(id_column)
    frame = frame.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    if frame[id_column].duplicated().any():
        raise ValueError(f"{id_column} must uniquely identify events.")
    if frame.empty:
        raise ValueError("Cannot split an empty event table.")

    ts = frame["ts"].to_numpy(dtype=np.float64)
    if not np.isfinite(ts).all():
        raise ValueError("Event timestamps must all be finite.")
    q70, q85 = np.quantile(ts, [train_quantile, validation_quantile])
    train_time = ts <= q70
    validation_time = (ts > q70) & (ts <= q85)
    test_time = ts > q85

    src = frame["u"].to_numpy(dtype=np.int64)
    dst = frame["i"].to_numpy(dtype=np.int64)
    all_nodes = np.unique(np.concatenate([src, dst]))
    train_nodes_before_holdout = set(src[train_time]) | set(dst[train_time])
    future_only_nodes = np.asarray(
        sorted(set(map(int, all_nodes)) - train_nodes_before_holdout),
        dtype=np.int64,
    )
    requested_hidden_count = int(round(hidden_fraction * len(all_nodes)))
    hidden_count = min(requested_hidden_count, len(future_only_nodes))
    rng = np.random.default_rng(hidden_seed)
    hidden_nodes = (
        np.sort(rng.choice(future_only_nodes, size=hidden_count, replace=False))
        if hidden_count
        else np.asarray([], dtype=np.int64)
    )
    hidden_set = set(map(int, hidden_nodes))
    touches_hidden = np.fromiter(
        (int(u) in hidden_set or int(v) in hidden_set for u, v in zip(src, dst)),
        dtype=bool,
        count=len(frame),
    )
    train_mask = train_time & ~touches_hidden
    removed_train_events = int(np.sum(train_time & touches_hidden))
    train_nodes = set(src[train_mask]) | set(dst[train_mask])
    if train_nodes & hidden_set:
        raise AssertionError("A held-out node remains in the training events.")

    split = np.full(len(frame), "test", dtype=object)
    split[train_time] = "train"
    split[validation_time] = "validation"
    split[train_time & touches_hidden] = "excluded_hidden_train"

    first_timestamp: Dict[Tuple[int, int], float] = {}
    for u, v, timestamp in zip(src, dst, ts):
        first_timestamp.setdefault((int(u), int(v)), float(timestamp))
    is_new = np.fromiter(
        (float(timestamp) == first_timestamp[(int(u), int(v))]
         for u, v, timestamp in zip(src, dst, ts)),
        dtype=bool,
        count=len(frame),
    )
    is_transductive = np.fromiter(
        (int(u) in train_nodes and int(v) in train_nodes for u, v in zip(src, dst)),
        dtype=bool,
        count=len(frame),
    )
    is_inductive_hidden = touches_hidden

    metadata = pd.DataFrame({
        "event_id": frame[id_column].to_numpy(),
        "ts": ts,
        "split": split,
        "is_new": is_new,
        "is_transductive": is_transductive,
        "is_inductive_hidden": is_inductive_hidden,
        "is_other_unseen": ~(is_transductive | is_inductive_hidden),
    })
    config: Dict[str, object] = {
        "train_quantile": train_quantile,
        "validation_quantile": validation_quantile,
        "q70": float(q70),
        "q85": float(q85),
        "hidden_fraction_of_all_nodes": hidden_fraction,
        "hidden_seed": int(hidden_seed),
        "num_nodes": int(len(all_nodes)),
        "future_only_nodes": int(len(future_only_nodes)),
        "hidden_nodes": hidden_nodes.astype(int).tolist(),
        "removed_train_events": removed_train_events,
        "event_id_column": id_column,
    }
    return metadata, config


def _sample(pool: Sequence[int], count: int, rng: np.random.Generator) -> List[int]:
    if count <= 0 or len(pool) == 0:
        return []
    take = min(count, len(pool))
    return rng.choice(np.asarray(pool, dtype=np.int64), size=take, replace=False).astype(
        int
    ).tolist()


def generate_evaluation_negatives(
    events: pd.DataFrame,
    split_metadata: pd.DataFrame,
    *,
    seed: int,
    random_rank_count: int = 100,
    hard_historical_count: int = 10,
    hard_inductive_count: int = 10,
    evaluation_batch_size: int = 64,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    required = {"u", "i", "ts"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Missing event columns: {sorted(missing)}")
    if "event_id" not in split_metadata or "split" not in split_metadata:
        raise ValueError("split_metadata must contain event_id and split.")
    if random_rank_count < 1:
        raise ValueError("random_rank_count must be positive.")
    if evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive.")
    hard_total = hard_historical_count + hard_inductive_count
    if hard_total < 1:
        raise ValueError("At least one hard negative is required.")

    frame = events.copy()
    id_column = "idx" if "idx" in frame.columns else (
        "eid" if "eid" in frame.columns else "event_id"
    )
    if id_column not in frame.columns:
        frame["event_id"] = np.arange(len(frame), dtype=np.int64)
        id_column = "event_id"
    sort_columns = ["ts"]
    if "revid" in frame.columns:
        sort_columns.append("revid")
    else:
        sort_columns.append(id_column)
    frame = frame.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    split_by_id = split_metadata.set_index("event_id")["split"].to_dict()
    ids = frame[id_column].to_numpy()
    frame["split"] = [split_by_id.get(event_id, "excluded") for event_id in ids]
    all_nodes = np.asarray(sorted(
        set(map(int, frame["u"].to_numpy())) |
        set(map(int, frame["i"].to_numpy()))
    ), dtype=np.int64)
    history: Dict[int, set] = defaultdict(set)
    rng = np.random.default_rng(seed)
    rows: List[tuple] = []
    summary_rows: List[dict] = []
    dropped_hard: Dict[str, int] = defaultdict(int)
    total_eval: Dict[str, int] = defaultdict(int)
    complete_random: Dict[str, int] = defaultdict(int)
    complete_hard: Dict[str, int] = defaultdict(int)
    event_batch: Dict[int, int] = {}
    batch_targets: Dict[int, Dict[int, set]] = {}
    next_batch_id = 0
    for split_name in ("validation", "test"):
        split_frame = frame[frame["split"] == split_name]
        for batch_indices in timestamp_batch_indices(
            split_frame["ts"].to_numpy(),
            split_frame[id_column].to_numpy(),
            evaluation_batch_size,
        ):
            batch_id = next_batch_id
            next_batch_id += 1
            targets: Dict[int, set] = defaultdict(set)
            for event in split_frame.iloc[batch_indices].itertuples(index=False):
                event_id = int(getattr(event, id_column))
                event_batch[event_id] = batch_id
                targets[int(event.u)].add(int(event.i))
            batch_targets[batch_id] = targets

    for timestamp, batch in frame.groupby("ts", sort=True):
        batch_rows = list(batch.itertuples(index=False))

        for event in batch_rows:
            split_name = str(event.split)
            if split_name not in {"validation", "test"}:
                continue
            event_id = getattr(event, id_column)
            src = int(event.u)
            dst = int(event.i)
            total_eval[split_name] += 1
            current_batch_targets = batch_targets[event_batch[int(event_id)]]
            forbidden = current_batch_targets[src] | {src}
            forbidden_array = np.fromiter(forbidden, dtype=np.int64)
            random_pool = all_nodes[~np.isin(all_nodes, forbidden_array)]
            random_candidates = _sample(random_pool, random_rank_count, rng)
            if len(random_candidates) == random_rank_count:
                complete_random[split_name] += 1
                for candidate_index, negative_dst in enumerate(random_candidates):
                    rows.append((
                        split_name, event_id, float(timestamp), src, dst,
                        "random", "random", candidate_index, negative_dst,
                    ))

            historical_pool = sorted(history[src] - forbidden)
            historical_candidates = _sample(
                historical_pool, hard_historical_count, rng
            )
            inductive_exclusions = np.fromiter(
                history[src] | forbidden, dtype=np.int64
            )
            inductive_pool = all_nodes[
                ~np.isin(all_nodes, inductive_exclusions)
            ]
            inductive_candidates = _sample(
                inductive_pool, hard_inductive_count, rng
            )
            hard_candidates: List[Tuple[int, str]] = [
                (node, "historical") for node in historical_candidates
            ] + [(node, "inductive") for node in inductive_candidates]

            needed = hard_total - len(hard_candidates)
            if needed > 0:
                already_selected = set(historical_candidates) | set(inductive_candidates)
                extra_inductive = [
                    node for node in inductive_pool if node not in already_selected
                ]
                extra = _sample(extra_inductive, needed, rng)
                hard_candidates.extend((node, "inductive") for node in extra)

            if len(hard_candidates) == hard_total:
                complete_hard[split_name] += 1
                for candidate_index, (negative_dst, negative_type) in enumerate(
                    hard_candidates
                ):
                    rows.append((
                        split_name, event_id, float(timestamp), src, dst,
                        "hard", negative_type, candidate_index, negative_dst,
                    ))
            else:
                dropped_hard[split_name] += 1

        for event in batch_rows:
            history[int(event.u)].add(int(event.i))

    negatives = pd.DataFrame(rows, columns=EVAL_NEGATIVE_COLUMNS)
    for split_name in ("validation", "test"):
        total = total_eval[split_name]
        summary_rows.append({
            "seed": int(seed),
            "split": split_name,
            "events": total,
            "random_rank_events": complete_random[split_name],
            "hard_events": complete_hard[split_name],
            "hard_dropped_events": dropped_hard[split_name],
            "hard_drop_fraction": (
                dropped_hard[split_name] / total if total else 0.0
            ),
        })
    return negatives, pd.DataFrame(summary_rows)


def save_protocol_artifacts(
    events: pd.DataFrame,
    output_dir: Path,
    *,
    seeds: Iterable[int] = PROTOCOL_SEEDS,
    evaluation_batch_size: int = 64,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata, config = build_temporal_split(events)
    config["evaluation_batch_size"] = int(evaluation_batch_size)
    metadata.to_csv(output_dir / "temporal_split_metadata.csv.gz", index=False)
    with (output_dir / "temporal_protocol.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    summaries = []
    for seed in seeds:
        negatives, summary = generate_evaluation_negatives(
            events,
            metadata,
            seed=int(seed),
            evaluation_batch_size=evaluation_batch_size,
        )
        negatives.to_csv(
            output_dir / f"evaluation_negatives_seed{int(seed)}.csv.gz",
            index=False,
            compression="gzip",
        )
        summaries.append(summary)
    summary_df = pd.concat(summaries, ignore_index=True)
    summary_df.to_csv(output_dir / "negative_sampling_summary.csv", index=False)
    return metadata, summary_df


def validate_negative_samples(
    events: pd.DataFrame,
    split_metadata: pd.DataFrame,
    negatives: pd.DataFrame,
    *,
    evaluation_batch_size: int = 64,
) -> Dict[str, int]:
    if "event_id" not in split_metadata:
        raise ValueError("split_metadata must contain event_id.")
    if "event_id" not in negatives:
        raise ValueError("negatives must contain event_id.")
    event_id_column = "idx" if "idx" in events.columns else (
        "eid" if "eid" in events.columns else "event_id"
    )
    known_event_ids = set(split_metadata["event_id"])
    unknown_event_ids = set(negatives["event_id"]) - known_event_ids
    if unknown_event_ids:
        raise ValueError(
            f"Negative samples reference unknown events: {len(unknown_event_ids)}."
        )
    if evaluation_batch_size < 1:
        raise ValueError("evaluation_batch_size must be positive.")
    invalid_self_or_positive = 0
    invalid_same_batch_positive = 0
    invalid_history_class = 0

    history: Dict[int, set] = defaultdict(set)
    negatives_by_event: Dict[int, List[object]] = defaultdict(list)
    for row in negatives.itertuples(index=False):
        negatives_by_event[int(row.event_id)].append(row)
    ordered = events.sort_values(
        ["ts", "revid" if "revid" in events.columns else event_id_column],
        kind="mergesort",
    ).copy()
    ordered["split"] = ordered[event_id_column].map(
        split_metadata.set_index("event_id")["split"]
    )
    event_batch_targets: Dict[int, Dict[int, set]] = {}
    for split_name in ("validation", "test"):
        split_frame = ordered[ordered["split"] == split_name]
        for batch_indices in timestamp_batch_indices(
            split_frame["ts"].to_numpy(),
            split_frame[event_id_column].to_numpy(),
            evaluation_batch_size,
        ):
            targets: Dict[int, set] = defaultdict(set)
            batch = split_frame.iloc[batch_indices]
            for event in batch.itertuples(index=False):
                targets[int(event.u)].add(int(event.i))
            for event_id in batch[event_id_column]:
                event_batch_targets[int(event_id)] = targets

    for _, batch in ordered.groupby("ts", sort=True):
        for event_id in batch[event_id_column]:
            for row in negatives_by_event.get(int(event_id), ()):
                if row.negative_dst in (row.src, row.dst):
                    invalid_self_or_positive += 1
                positive_targets = event_batch_targets.get(
                    int(event_id), {}
                ).get(int(row.src), set())
                if row.negative_dst in positive_targets:
                    invalid_same_batch_positive += 1
                prior = row.negative_dst in history[int(row.src)]
                if row.negative_type == "historical" and not prior:
                    invalid_history_class += 1
                if row.negative_type == "inductive" and prior:
                    invalid_history_class += 1
        for event in batch.itertuples(index=False):
            history[int(event.u)].add(int(event.i))

    hard_counts = negatives[negatives["mode"] == "hard"].groupby(
        ["split", "event_id"]
    ).size()
    bad_hard_counts = int((hard_counts != 20).sum())
    return {
        "invalid_self_or_positive": invalid_self_or_positive,
        "invalid_same_batch_positive": invalid_same_batch_positive,
        "invalid_history_class": invalid_history_class,
        "bad_hard_event_counts": bad_hard_counts,
        "events_with_hard_negatives": int(len(hard_counts)),
    }
