"""Run human-only actor BC and the initial privileged critic on Modal."""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from cloud.student_runtime import STORE, TABLETOP, WORK, runtime_image, volume

TARGETS = TABLETOP.parent / "outputs/student/human-only/human-critic-targets.npz"
RUN = STORE / "runs/student-bc-human-10k"
DATA = STORE / "datasets/visual-overhead-refit"
app = modal.App("so101-student-human")

image = (
    runtime_image.add_local_file(
        TABLETOP / "learning/student_policy.py",
        str(WORK / "learning/student_policy.py"),
    )
    .add_local_file(
        TABLETOP / "learning/student_actions.py",
        str(WORK / "learning/student_actions.py"),
    )
    .add_local_file(TABLETOP / "train_student_bc.py", str(WORK / "train_student_bc.py"))
    .add_local_file(
        TABLETOP / "train_student_critic.py", str(WORK / "train_student_critic.py")
    )
)


@app.function(
    image=image,
    gpu=["L4", "A10"],
    cpu=4,
    memory=12288,
    timeout=7200,
    volumes={str(STORE): volume},
    scaledown_window=2,
)
def actor(steps, initialize_from_10k=False):
    run = (
        STORE / "runs" / f"student-bc-human-{steps // 1000}k-from-10k"
        if initialize_from_10k
        else RUN
    )
    output = run / "actor"
    if output.exists():
        raise FileExistsError(output)
    warm_start = []
    if initialize_from_10k:
        checkpoint = RUN / "actor" / "actor-010000.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        warm_start = ["--initialize-from", str(checkpoint)]
    with tempfile.TemporaryDirectory(prefix="so101-student-") as staging:
        local = Path(staging) / "bundle"
        started = time.monotonic()
        shutil.copytree(DATA, local)
        print(f"Copied native dataset in {time.monotonic() - started:.1f}s", flush=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(WORK / "train_student_bc.py"),
                    "--bundle",
                    str(local),
                    "--output",
                    str(output),
                    "--steps",
                    str(steps),
                    *warm_start,
                ],
                check=True,
            )
        finally:
            volume.commit()


@app.function(
    image=image.add_local_file(TARGETS, str(WORK / "human-critic-targets.npz")),
    cpu=2,
    memory=4096,
    timeout=600,
    volumes={str(STORE): volume},
    scaledown_window=2,
)
def critic():
    try:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(WORK / "train_student_critic.py"),
                "--targets",
                str(WORK / "human-critic-targets.npz"),
                "--output",
                str(RUN / "critic"),
            ],
            check=True,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    steps: int = 10_000, actor_only: bool = False, initialize_from_10k: bool = False
):
    if initialize_from_10k and (steps <= 10_000 or steps % 1000 or not actor_only):
        raise ValueError(
            "The 10k warm start requires --actor-only and a total above 10k in increments of 1000"
        )
    critic_job = None if actor_only else critic.spawn()
    actor_job = actor.spawn(steps, initialize_from_10k)
    print(f"ACTOR {actor_job.object_id}", flush=True)
    if critic_job is not None:
        print(f"CRITIC {critic_job.object_id}", flush=True)
        critic_job.get()
    actor_job.get()
