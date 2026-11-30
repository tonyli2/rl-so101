"""Shared Modal runtime and explicit source list for student training."""

import json
import os
from pathlib import Path

import modal

TABLETOP = Path(__file__).resolve().parents[1]
LEROBOT = Path(
    os.environ.get("SO101_LEROBOT_SOURCE", Path.home() / "code/lebrobot/src/lerobot")
).expanduser()
STORE = Path("/so101-store")
WORK = Path("/opt/so101-student")
REFERENCE = TABLETOP / "recordings/sim-bootstrap-1/sim_archive"
volume = modal.Volume.from_name("so101-act")

runtime_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx0", "libglvnd0")
    .uv_pip_install("mujoco==3.17.0", "gymnasium==1.4.0", "Pillow")
    .env(
        {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
        }
    )
    .uv_pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "numpy>=2,<2.3",
        "einops",
        "draccus>=0.11.6,<0.12",
        "huggingface-hub>=1.31,<3",
        "safetensors",
        "termcolor",
        "requests",
        "accelerate",
    )
    .uv_pip_install("opencv-python-headless>=4.9,<4.14")
    .uv_pip_install(
        "datasets==5.1.0",
        "pandas==2.3.3",
        "pyarrow==26.0.1",
        "av==15.1.0",
        "jsonlines==4.0.0",
        "trackio[gpu]==0.45.1",
    )
    .add_local_dir(
        LEROBOT,
        "/opt/lerobot-src/lerobot",
        copy=True,
        ignore=["**/__pycache__/**", "**/*.pyc", "**/*.md"],
    )
    .env(
        {
            "PYTHONPATH": "/opt/lerobot-src",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
)


PPO_CODE = (
    "train_student_ppo.py",
    "collect_student_teacher.py",
    "evaluate_student.py",
    "evaluate_suite.py",
    "env.py",
    "learning/student_actions.py",
    "learning/student_policy.py",
    "learning/student_ppo.py",
    "learning/student_critic_targets.py",
    "learning/placement.py",
    "learning/student_scene.py",
    "learning/robustness.py",
    "learning/reachability.py",
    "learning/tabletop.py",
    "learning/visual_test_suite.py",
    "mounts/__init__.py",
    "mounts/environment.py",
    "mounts/enclosure.py",
    "recording/__init__.py",
    "recording/archive.py",
    "recording/layout.py",
    "recording/replay.py",
    "recording/schema.py",
    "recording/self_collision.py",
    "recording/visual_randomization.py",
)


def student_ppo_image(*extra_code, environment=None):
    settings = {"LP_NUM_THREADS": "1", **(environment or {})}
    image = (
        runtime_image.apt_install("libegl-mesa0", "libgl1-mesa-dri")
        .uv_pip_install("matplotlib", "cloudpickle")
        # Retain the Gymnasium version used by the visual evaluator.
        .uv_pip_install("stable-baselines3==2.7.1", extra_options="--no-deps")
        .env(settings)
    )
    for name in (*PPO_CODE, *extra_code):
        image = image.add_local_file(TABLETOP / name, str(WORK / name))
    return image


def add_reference_archive(image, destination):
    """Bundle the fixed-layout reference once per scene, with its episode states."""
    episodes = sorted((REFERENCE / "episodes").glob("*.json"))
    if not episodes:
        raise FileNotFoundError(f"No reference episodes in {REFERENCE}")
    scenes = set()
    paths = []
    for episode in episodes:
        scenes.add(json.loads(episode.read_text())["scene_id"])
        paths.extend((episode, episode.with_suffix(".npz")))
    for scene in sorted(scenes):
        paths.extend(
            REFERENCE / "scenes" / scene / name for name in ("model.mjb", "scene.json")
        )
    for path in paths:
        image = image.add_local_file(
            path, str(destination / path.relative_to(REFERENCE))
        )
    return image
