"""Run relative-action student BC, checkpoint selection, and PPO sequentially."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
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

RUN_NAME = "student-relative-idle-bc30k-ppo1500k"
INPUT = Path("/opt/so101-relative-input")
LOCAL = TABLETOP.parent / "outputs/student"
WRIST = LOCAL / "wrist-refit-bc-v2"
TEACHER = LOCAL / "teacher-40k"
PACK = STORE / "datasets/student-wrist-bc-rgb-v1"
BC_CHECKPOINTS = (10_000, 20_000, 30_000)
PPO_CHECKPOINTS = (100_000, 200_000, 500_000, 800_000, 1_000_000, 1_300_000, 1_500_000)

app = modal.App("so101-student-relative-overnight")
image = student_ppo_image(
    "train_student_bc.py",
    "learning/student_bc_v2.py",
    environment={"TORCH_HOME": str(INPUT / "torch"), "TQDM_DISABLE": "1"},
)

for source, directory, names in (
    (WRIST / "curation-contact-guard", "curation", ("selection.npz", "selection.json")),
    (TEACHER / "critic", "critic", ("critic.pt", "config.json")),
    (
        WRIST / "training-scene",
        "training",
        ("model.mjb", "manifest.json", "training.npz"),
    ),
    (
        WRIST / "evaluation/validation",
        "validation",
        ("model.mjb", "manifest.json", "states.npz"),
    ),
    (
        TABLETOP / "recordings/sim-varying-1-visual-overhead-refit",
        "human",
        ("export.json",),
    ),
    (TEACHER / "export", "teacher", ("export.json",)),
    (
        Path.home() / ".cache/torch/hub/checkpoints",
        "torch/hub/checkpoints",
        ("resnet18-f37072fd.pth",),
    ),
):
    for name in names:
        image = image.add_local_file(source / name, str(INPUT / directory / name))

image = add_reference_archive(image, INPUT / "reference/sim_archive")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def process_stage(run, phase, script, arguments):
    log_path = run / f"{phase}.log"
    with log_path.open("wb") as log:
        command = [sys.executable, "-u", str(WORK / script), *map(str, arguments)]
        with subprocess.Popen(
            command, cwd=WORK, stdout=log, stderr=subprocess.STDOUT
        ) as child:
            try:
                while True:
                    try:
                        code = child.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        volume.commit()
                        print(
                            f"{phase} active; saved progress to so101-act", flush=True
                        )
                        continue
                    if code != 0:
                        with log_path.open("rb") as stream:
                            stream.seek(max(0, log_path.stat().st_size - 3000))
                            print(stream.read().decode(errors="replace"), flush=True)
                        raise subprocess.CalledProcessError(code, command)
                    break
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                raise
    volume.commit()


def checkpoint_metrics(validation, suite_cases, suite_sha):
    report = json.loads((validation / "summary.json").read_text())
    execution = json.loads((validation / "execution.json").read_text())
    if (
        report["completed_cases"] != 20
        or execution["case_ids"] != suite_cases
        or execution["suite_sha256"] != suite_sha
        or {path.stem for path in validation.glob("*.npz")} != set(suite_cases)
    ):
        raise ValueError(f"Incomplete matched validation rollout results: {validation}")
    cases = [
        json.loads((validation / f"{case}.json").read_text()) for case in suite_cases
    ]
    clean = [row for row in cases if row["first_contact"] is None]
    stats = {
        **report["all_primary"],
        **report["progress"],
        "clean_lifts": sum(
            row["progress"]["first_lift_tick"] is not None for row in clean
        ),
        "clean_grasps": sum(
            row["progress"]["first_grasp_tick"] is not None for row in clean
        ),
        "nominal": report["nominal"],
        "randomized": report["randomized"],
    }
    return stats


def rank(item):
    step, row = item
    return (
        row["collision_free_successes"],
        row["task_successes"],
        row["clean_lifts"],
        row["clean_grasps"],
        -row["cases_with_self_contact"],
        -row["median_closest_gripperframe_to_initial_cube_mm"],
        -step,
    )


@app.function(
    image=image,
    gpu=["L4", "A10"],
    cpu=10,
    memory=32768,
    timeout=43_200,
    volumes={str(STORE): volume},
    scaledown_window=2,
)
def pipeline(run_name=RUN_NAME):
    if not run_name.startswith("student-relative-") or Path(run_name).name != run_name:
        raise ValueError("Expected a student-relative-* run name")
    run = STORE / "runs" / run_name
    run.mkdir(parents=True, exist_ok=False)
    status = {
        "phase": "staging",
        "started_unix": time.time(),
        "bc_checkpoints": BC_CHECKPOINTS,
        "ppo_checkpoints": PPO_CHECKPOINTS,
    }
    status_path = run / "status.json"

    def stage(phase, **fields):
        status.update(phase=phase, updated_unix=time.time(), **fields)
        write_json(status_path, status)
        volume.commit()
        print(json.dumps(status), flush=True)

    suite = INPUT / "validation"
    suite_bytes = (suite / "manifest.json").read_bytes()
    suite_cases = [row["id"] for row in json.loads(suite_bytes)["cases"]]
    suite_sha = hashlib.sha256(suite_bytes).hexdigest()
    if len(suite_cases) != 20:
        raise ValueError("Expected exactly 20 wrist-refit validation cases")
    base = PACK if (PACK / "manifest.json").is_file() else PACK / "rgb"
    bc, ppo = run / "bc", run / "ppo"
    try:
        stage("staging")
        with tempfile.TemporaryDirectory(prefix="so101-relative-") as temp:
            local_pack = Path(temp) / "rgb"
            shutil.copytree(base, local_pack)
            stage("bc")
            process_stage(
                run,
                "bc",
                "train_student_bc.py",
                (
                    "--bundle",
                    INPUT / "human",
                    "--teacher-root",
                    INPUT / "teacher",
                    "--bc-v2-data",
                    local_pack,
                    "--relative-selection",
                    INPUT / "curation/selection.npz",
                    "--output",
                    bc,
                    "--steps",
                    BC_CHECKPOINTS[-1],
                    "--batch-size",
                    256,
                    "--save-steps",
                    *BC_CHECKPOINTS,
                    "--rollout-suite",
                    suite,
                ),
            )
        if not json.loads((bc / "first-update.json").read_text())[
            "round_trip_verified"
        ]:
            raise ValueError("BC relative action check did not complete")
        bc_results = {
            step: checkpoint_metrics(
                bc / f"validation-{step:06d}", suite_cases, suite_sha
            )
            for step in BC_CHECKPOINTS
        }
        selected, stats = max(bc_results.items(), key=rank)
        checkpoint = bc / f"actor-{selected:06d}.pt"
        write_json(
            run / "selection.json",
            {
                "selected_bc_updates": selected,
                "selected_actor_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
                "order": [
                    "collision-free placements",
                    "placements",
                    "clean lifts",
                    "clean grasps",
                    "fewer self-contacts",
                    "closer to cube",
                    "earlier checkpoint",
                ],
                "results": bc_results,
            },
        )
        stage("ppo", selected_bc_updates=selected, selected_bc_validation=stats)
        process_stage(
            run,
            "ppo",
            "train_student_ppo.py",
            (
                "--bundle",
                INPUT / "training",
                "--reference",
                INPUT / "reference",
                "--actor-checkpoint",
                checkpoint,
                "--critic-root",
                INPUT / "critic",
                "--suite",
                suite,
                "--output",
                ppo,
                "--checkpoints",
                *PPO_CHECKPOINTS,
            ),
        )
        progress = json.loads((ppo / "status.json").read_text())
        if (
            progress["phase"] != "complete"
            or progress["transitions"] != PPO_CHECKPOINTS[-1]
            or tuple(row["transitions"] for row in progress["checks"])
            != PPO_CHECKPOINTS
        ):
            raise ValueError(f"PPO ended before the requested schedule: {progress}")
        results = {
            step: checkpoint_metrics(
                ppo / f"validation-{step:06d}", suite_cases, suite_sha
            )
            for step in PPO_CHECKPOINTS
        }
        write_json(
            run / "results.json",
            {"bc": bc_results, "selected_bc_updates": selected, "ppo": results},
        )
        stage("complete", transitions=progress["transitions"])
        return status
    except BaseException as error:
        stage("failed", error=str(error))
        raise


@app.local_entrypoint()
def main(run_name: str = RUN_NAME):
    call = pipeline.spawn(run_name)
    print(f"Modal call {call.object_id} -> so101-act:/runs/{run_name}", flush=True)
    print(json.dumps(call.get(), indent=2), flush=True)
