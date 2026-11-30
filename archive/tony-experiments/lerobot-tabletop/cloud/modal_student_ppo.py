"""Run the 200k student PPO pilot on the existing Modal workspace and volume."""

import json
import subprocess
import sys
from pathlib import Path

import modal
from cloud.student_runtime import (
    STORE,
    TABLETOP,
    WORK,
    add_reference_archive,
    student_ppo_image,
    volume,
)

APP_NAME = "so101-student-ppo-pilot"
RUN_NAME = "student-ppo-absolute-200k-from-bc200k"
INPUT = Path("/opt/so101-ppo-input")
LOCAL = TABLETOP.parent / "outputs/student/teacher-40k"
VALIDATION = (
    TABLETOP / "recordings/sim-varying-1-visual-overhead-refit/evaluation/validation"
)

app = modal.App(APP_NAME)
image = student_ppo_image()

for source, directory, names in (
    (
        LOCAL / "actor-mixed-500k",
        "actor",
        ("actor-200000.pt", "config.json", "normalization.json"),
    ),
    (LOCAL / "critic", "critic", ("critic.pt", "config.json")),
    (
        LOCAL / "training-scene",
        "training",
        ("model.mjb", "manifest.json", "training.npz"),
    ),
    (VALIDATION, "validation", ("model.mjb", "manifest.json", "states.npz")),
):
    for name in names:
        image = image.add_local_file(source / name, str(INPUT / directory / name))

image = add_reference_archive(image, INPUT / "reference/sim_archive")


@app.function(
    image=image,
    gpu=["L4", "A10"],
    cpu=10,
    memory=28672,
    timeout=21600,
    volumes={str(STORE): volume},
    scaledown_window=2,
)
def pilot(run_name=RUN_NAME):
    if not run_name.startswith("student-ppo-") or Path(run_name).name != run_name:
        raise ValueError("Expected a student-ppo-* run name")
    output = STORE / "runs" / run_name
    if output.exists():
        raise FileExistsError(output)
    try:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(WORK / "train_student_ppo.py"),
                "--bundle",
                str(INPUT / "training"),
                "--reference",
                str(INPUT / "reference"),
                "--actor-root",
                str(INPUT / "actor"),
                "--critic-root",
                str(INPUT / "critic"),
                "--suite",
                str(INPUT / "validation"),
                "--output",
                str(output),
                "--checkpoints",
                "50000",
                "100000",
                "200000",
            ],
            cwd=WORK,
            check=True,
        )
    finally:
        volume.commit()
    return json.loads((output / "status.json").read_text())


@app.local_entrypoint()
def main(run_name: str = RUN_NAME):
    call = pilot.spawn(run_name)
    print(f"PPO call {call.object_id} → so101-act:/runs/{run_name}", flush=True)
    print(json.dumps(call.get(), indent=2), flush=True)
