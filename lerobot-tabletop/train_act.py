"""Native LeRobot training with local task registration and quarantine protection."""

import json
import os
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

from learning.tabletop import TabletopConfig  # noqa: E402,F401
from lerobot.configs import parser  # noqa: E402
from lerobot.configs.train import TrainPipelineConfig  # noqa: E402
from lerobot.scripts.lerobot_train import train  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402


@parser.wrap()
def guarded_train(cfg: TrainPipelineConfig):
    """Check the resolved root, including configs and resumed configurations."""
    if cfg.dataset.root:
        root = Path(cfg.dataset.root).expanduser().resolve()
        if (root / "QUARANTINED.json").exists():
            raise SystemExit(
                "Refusing to train on quarantined collision demonstrations"
            )
        export_path = root.parent / "export.json"
        if root.parent.name == "splits":
            export_path = root.parent.parent / "export.json"
        if export_path.is_file():
            export = json.loads(export_path.read_text())
            if export.get("status") != "complete":
                raise SystemExit("Visual dataset export is incomplete")
            if root.name == "eval":
                raise SystemExit(
                    "Validation episodes are held out; do not train on splits/eval"
                )
            if root.name == "all":
                expected = export["eval_episodes"] / export["total_episodes"]
                if (
                    bool(getattr(cfg.dataset, "exclude_episodes", None))
                    or abs(cfg.dataset.eval_split - expected) > 1e-12
                    or (
                        cfg.dataset.episodes is not None
                        and cfg.dataset.episodes != export.get("native_episode_order")
                    )
                ):
                    raise SystemExit(
                        f"Use --dataset.eval_split={expected} and no episode subset to preserve the frozen source-family split"
                    )
                if export.get("native_episode_order"):
                    cfg.dataset.episodes = export["native_episode_order"]
            elif root.name == "train" and cfg.dataset.eval_split != 0:
                raise SystemExit(
                    "Use the all dataset with its frozen split; splits/train alone requires eval_split=0"
                )
        if root.parent.name == "dataset-backups":
            raise SystemExit(
                "Historical dataset backups are for reproduction, not training"
            )
    return train(cfg)


if __name__ == "__main__":
    register_third_party_plugins()
    guarded_train()
