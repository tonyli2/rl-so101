"""Source-family splitting must survive four appearance copies per trajectory."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from learning.assemble_visual_dataset import normalize_metadata_locations
from learning.export_visual_dataset import make_plan


class VisualExportTests(unittest.TestCase):
    def test_native_merge_metadata_points_to_actual_shards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "meta/episodes/chunk-000/file-000.parquet"
            path.parent.mkdir(parents=True)
            frame = pd.DataFrame(
                {
                    "episode_index": [0, 1, 2],
                    "meta/episodes/chunk_index": [0, 0, 0],
                    "meta/episodes/file_index": [0, 2, 7],
                    "stats/action/mean": [[1.0], [2.0], [3.0]],
                }
            )
            frame.to_parquet(path, index=False)
            normalize_metadata_locations(root)
            result = pd.read_parquet(path)
            self.assertEqual(result["meta/episodes/file_index"].tolist(), [0, 0, 0])
            self.assertEqual(result["episode_index"].tolist(), [0, 1, 2])
            self.assertEqual(
                [list(x) for x in result["stats/action/mean"]], [[1.0], [2.0], [3.0]]
            )

    def episodes(self):
        return [{"episode_index": i, "episode_uuid": f"{i:032x}"} for i in range(50)]

    def test_grouped_split_matches_native_last_ten_percent(self):
        rows = make_plan(self.episodes())
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({r["episode_uuid"] for r in rows}), 200)
        self.assertTrue(all(r["split"] == "train" for r in rows[:180]))
        self.assertTrue(all(r["split"] == "eval" for r in rows[180:]))
        train = {r["source_episode_uuid"] for r in rows[:180]}
        evaluation = {r["source_episode_uuid"] for r in rows[180:]}
        self.assertEqual(len(train), 45)
        self.assertEqual(len(evaluation), 5)
        self.assertTrue(train.isdisjoint(evaluation))
        for family in train | evaluation:
            self.assertEqual(
                sorted(
                    r["variant"] for r in rows if r["source_episode_uuid"] == family
                ),
                [0, 1, 2, 3],
            )

    def test_plan_is_repeatable_and_seed_changes_heldout_families(self):
        a = make_plan(self.episodes())
        self.assertEqual(a, make_plan(self.episodes()))
        self.assertNotEqual(a, make_plan(self.episodes(), seed=42))

    def test_rejects_degenerate_split(self):
        with self.assertRaises(ValueError):
            make_plan(self.episodes()[:5])
