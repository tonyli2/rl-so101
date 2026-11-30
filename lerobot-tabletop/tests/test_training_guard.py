"""Reject quarantined data after native CLI/config resolution, before training."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import train_act


class TrainingGuardTests(unittest.TestCase):
    def test_resolved_quarantine_root_is_rejected_before_native_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "QUARANTINED.json").write_text("{}")
            config = SimpleNamespace(dataset=SimpleNamespace(root=str(root)))
            with patch.object(train_act, "train") as native:
                with self.assertRaisesRegex(SystemExit, "quarantined"):
                    train_act.guarded_train.__wrapped__(config)
                native.assert_not_called()

    def test_retained_root_delegates_the_same_resolved_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = SimpleNamespace(dataset=SimpleNamespace(root=temporary))
            with patch.object(train_act, "train") as native:
                train_act.guarded_train.__wrapped__(config)
                native.assert_called_once_with(config)

    def test_historical_backup_is_not_accidentally_used_for_training(self):
        config = SimpleNamespace(
            dataset=SimpleNamespace(root="/tmp/dataset-backups/original")
        )
        with patch.object(train_act, "train") as native:
            with self.assertRaisesRegex(SystemExit, "Historical"):
                train_act.guarded_train.__wrapped__(config)
            native.assert_not_called()


class VisualSplitGuardTests(unittest.TestCase):
    def test_preserved_original_order_uses_manifest_split_permutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            order = [0, 2, 3, 1]
            (root / "export.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "eval_episodes": 1,
                        "total_episodes": 4,
                        "native_episode_order": order,
                    }
                )
            )
            config = SimpleNamespace(
                dataset=SimpleNamespace(
                    root=str(root / "all"),
                    eval_split=0.25,
                    episodes=None,
                )
            )
            with patch.object(train_act, "train") as native:
                train_act.guarded_train.__wrapped__(config)
                self.assertEqual(config.dataset.episodes, order)
                train_act.guarded_train.__wrapped__(config)
                self.assertEqual(native.call_count, 2)

    def test_visual_combined_requires_the_frozen_grouped_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "export.json").write_text(
                json.dumps(
                    {"status": "complete", "eval_episodes": 20, "total_episodes": 200}
                )
            )
            for fraction, subset in ((0.0, None), (0.1, [0, 1, 2])):
                config = SimpleNamespace(
                    dataset=SimpleNamespace(
                        root=str(root / "all"), eval_split=fraction, episodes=subset
                    )
                )
                with patch.object(train_act, "train") as native:
                    with self.assertRaisesRegex(SystemExit, "source-family"):
                        train_act.guarded_train.__wrapped__(config)
                    native.assert_not_called()
            config = SimpleNamespace(
                dataset=SimpleNamespace(
                    root=str(root / "all"), eval_split=0.1, episodes=None
                )
            )
            with patch.object(train_act, "train") as native:
                train_act.guarded_train.__wrapped__(config)
                native.assert_called_once_with(config)

    def test_validation_root_and_incomplete_export_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for status, path, message in (
                ("complete", root / "splits/eval", "held out"),
                ("running", root / "all", "incomplete"),
            ):
                (root / "export.json").write_text(
                    json.dumps(
                        {"status": status, "eval_episodes": 20, "total_episodes": 200}
                    )
                )
                config = SimpleNamespace(
                    dataset=SimpleNamespace(
                        root=str(path), eval_split=0.1, episodes=None
                    )
                )
                with patch.object(train_act, "train") as native:
                    with self.assertRaisesRegex(SystemExit, message):
                        train_act.guarded_train.__wrapped__(config)
                    native.assert_not_called()
