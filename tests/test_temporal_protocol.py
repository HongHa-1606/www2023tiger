import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tiger.eval_utils import _protocol_history_batches
from tiger.temporal_protocol import (
    build_temporal_split,
    generate_evaluation_negatives,
    validate_negative_samples,
)


class TemporalProtocolTests(unittest.TestCase):
    def test_evaluation_batches_keep_timestamp_groups_together(self):
        events = SimpleNamespace(
            ts=np.asarray([1, 1, 2, 3, 3, 3]),
            eids=np.asarray([1, 2, 3, 4, 5, 6]),
        )

        batches = list(_protocol_history_batches(events, batch_size=3))

        self.assertEqual([batch.tolist() for batch in batches], [[0, 1, 2], [3, 4, 5]])

    def test_equal_timestamps_stay_in_one_split(self):
        events = pd.DataFrame({
            "u": [0] * 10,
            "i": list(range(1, 11)),
            "ts": list(range(1, 7)) + [7, 7, 8, 9],
            "revid": list(range(10)),
            "idx": list(range(10)),
        })

        metadata, config = build_temporal_split(events)

        self.assertEqual(config["q70"], 7.0)
        self.assertAlmostEqual(config["q85"], 7.65)
        self.assertEqual(
            metadata.loc[metadata["ts"] == 7, "split"].nunique(), 1
        )
        self.assertFalse(
            metadata.loc[metadata["split"] == "train", "ts"].max()
            > config["q70"]
        )

    def test_hard_negatives_obey_batch_and_history_rules(self):
        rows = []
        event_id = 0
        for dst in range(1, 11):
            rows.append((event_id, 0, dst, float(dst)))
            event_id += 1
        for dst in range(21, 30):
            rows.append((event_id, 20, dst, 1.0))
            event_id += 1
        rows.extend([
            (event_id, 0, 11, 20.0),
            (event_id + 1, 0, 12, 20.0),
            (event_id + 2, 0, 13, 30.0),
        ])
        events = pd.DataFrame(rows, columns=["idx", "u", "i", "ts"])
        metadata = pd.DataFrame({
            "event_id": events["idx"],
            "split": [
                "validation" if timestamp == 20.0
                else "test" if timestamp == 30.0
                else "train"
                for timestamp in events["ts"]
            ],
        })

        negatives, summary = generate_evaluation_negatives(
            events, metadata, seed=42
        )
        validation = negatives[
            (negatives["split"] == "validation")
            & (negatives["mode"] == "hard")
        ]
        per_event = validation.groupby("event_id")["negative_type"].value_counts()
        self.assertEqual(len(validation.groupby("event_id")), 2)
        self.assertTrue(all(
            per_event.loc[event_id, "historical"] == 10
            and per_event.loc[event_id, "inductive"] == 10
            for event_id in events.loc[events["ts"] == 20.0, "idx"]
        ))
        checks = validate_negative_samples(events, metadata, negatives)
        self.assertEqual(checks["invalid_self_or_positive"], 0)
        self.assertEqual(checks["invalid_same_batch_positive"], 0)
        self.assertEqual(checks["invalid_history_class"], 0)
        self.assertEqual(checks["bad_hard_event_counts"], 0)
        self.assertEqual(summary["hard_dropped_events"].sum(), 0)

    def test_negatives_exclude_positives_later_in_the_same_eval_batch(self):
        events = pd.DataFrame({
            "idx": list(range(13)),
            "u": [0] * 10 + [0, 0, 0],
            "i": list(range(1, 11)) + [11, 12, 1],
            "ts": list(range(1, 11)) + [20, 21, 30],
        })
        metadata = pd.DataFrame({
            "event_id": events["idx"],
            "split": ["train"] * 10 + ["validation", "validation", "test"],
        })

        same_batch, same_batch_summary = generate_evaluation_negatives(
            events,
            metadata,
            seed=42,
            random_rank_count=1,
            hard_historical_count=0,
            hard_inductive_count=1,
            evaluation_batch_size=64,
        )
        split_batch, _ = generate_evaluation_negatives(
            events,
            metadata,
            seed=42,
            random_rank_count=1,
            hard_historical_count=0,
            hard_inductive_count=1,
            evaluation_batch_size=1,
        )

        same_batch_first = same_batch[
            (same_batch["event_id"] == 10) & (same_batch["mode"] == "hard")
        ]
        split_batch_first = split_batch[
            (split_batch["event_id"] == 10) & (split_batch["mode"] == "hard")
        ]
        self.assertTrue(same_batch_first.empty)
        self.assertEqual(split_batch_first["negative_dst"].tolist(), [12])
        self.assertEqual(
            int(same_batch_summary.loc[
                same_batch_summary["split"] == "validation",
                "hard_dropped_events",
            ].iloc[0]),
            2,
        )


if __name__ == "__main__":
    unittest.main()
