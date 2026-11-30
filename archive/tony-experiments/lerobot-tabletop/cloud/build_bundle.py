"""Bundle current code, frozen ACT, training starts and development scenarios.

No demonstration videos, credentials, final-test cases, or old experiment outputs.
Run with the local lerobot interpreter to locate the exact installed dependencies.
"""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import lerobot
import stable_baselines3

REPO = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument(
    "--output", type=Path, default=REPO / "outputs/cloud/pac-act-so101.tar.gz"
)
args = p.parse_args()
files = {}


def add(path, name=None):
    path = Path(path)
    if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
        return
    name = name or str(path.relative_to(REPO))
    if name.startswith("/") or ".." in Path(name).parts:
        raise ValueError("Unsafe archive path")
    files[name] = path


source = REPO / "lerobot-tabletop"
for name in ("env.py", "train_act_ppo.py", "train_pac_act.py"):
    add(source / name)
for directory in ("learning", "recording", "mounts", "cloud"):
    for path in (source / directory).rglob("*"):
        if path.suffix in (".py", ".json"):
            add(path)

bundle = REPO / "outputs/residual-ppo/physical-v1-60k"
manifest = json.loads((bundle / "manifest.json").read_text())
for name in ("manifest.json", "model.mjb", "training.npz"):
    add(bundle / name)
checkpoint = Path(manifest["checkpoint"])
for path in checkpoint.iterdir():
    if path.name != "train_config.json":
        add(path)
reference = Path(manifest["reference"])
for path in (reference / "sim_archive").rglob("*"):
    if path.suffix in (".json", ".npz", ".mjb"):
        add(path)
validation = source / "recordings/sim-varying-1-visual-v1/evaluation/validation"
for name in ("manifest.json", "states.npz", "model.mjb"):
    add(validation / name)

lerobot_root = Path(lerobot.__file__).resolve().parents[2]
for path in (lerobot_root / "src").rglob("*"):
    if path.is_file():
        add(path, "vendor/lerobot/" + str(path.relative_to(lerobot_root)))
for name in ("pyproject.toml", "setup.py", "README.md", "LICENSE"):
    add(lerobot_root / name, "vendor/lerobot/" + name)
sb3 = Path(stable_baselines3.__file__).resolve().parent
for path in sb3.rglob("*"):
    if path.is_file():
        add(path, "vendor/sb3/stable_baselines3/" + str(path.relative_to(sb3)))
for path in (REPO / "third_party/stable-baselines3").iterdir():
    add(path, "vendor/sb3/" + path.name)

info = dict(
    schema=1,
    original_root=str(REPO),
    checkpoint=str(checkpoint.relative_to(REPO)),
    bundle=str(bundle.relative_to(REPO)),
    reference=str(reference.relative_to(REPO)),
    validation=str(validation.relative_to(REPO)),
    lerobot_commit=subprocess.check_output(
        ["git", "-C", str(lerobot_root), "rev-parse", "HEAD"], text=True
    ).strip(),
    files={
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in sorted(files.items())
    },
    scope="RL start-state bundle and development validation only; final test and full demonstration videos excluded",
)
args.output.parent.mkdir(parents=True, exist_ok=True)
# LeRobot ships symlinked docs whose targets are outside its src tree.
with tarfile.open(args.output, "w:gz", compresslevel=3, dereference=True) as archive:
    for name, path in sorted(files.items()):
        archive.add(path, arcname="enph576/" + name, recursive=False)
    payload = (json.dumps(info, indent=2) + "\n").encode()
    item = tarfile.TarInfo("enph576/cloud-bundle.json")
    item.size = len(payload)
    archive.addfile(item, io.BytesIO(payload))
digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
args.output.with_suffix(args.output.suffix + ".sha256").write_text(digest + "\n")
print(
    json.dumps(
        dict(
            path=str(args.output),
            bytes=args.output.stat().st_size,
            files=len(files),
            sha256=digest,
        ),
        indent=2,
    )
)
