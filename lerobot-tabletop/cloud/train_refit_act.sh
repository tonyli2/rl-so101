#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  printf 'Usage: bash %s CORRECTED_DATASET_BUNDLE OUTPUT_DIR [TRAIN_OVERRIDES...]\n' "$0" >&2
  exit 2
fi

bundle=$(realpath -- "$1")
output=$(realpath -m -- "$2")
shift 2
python=${LEROBOT_PYTHON:-python}
tabletop=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

"$python" - "$bundle" <<'PY'
import json
import sys
from pathlib import Path

bundle = Path(sys.argv[1])
export = json.loads((bundle / "export.json").read_text())
validation = json.loads((bundle / "evaluation/validation/manifest.json").read_text())
if (
    export["status"] != "complete"
    or export["total_episodes"] != 200
    or export["eval_episodes"] != 20
    or not export.get("handoff_check", {}).get("native_act_grouped_split_verified")
    or not validation.get("overhead_camera_refit")
):
    raise SystemExit("Expected a verified overhead-refit export and rollout validation suite")
PY

cd -- "$tabletop"
"$python" -m learning.preload_videos --dataset "$bundle/all"
exec "$python" train_act.py \
  --dataset.repo_id=local/sim-varying-1-visual-overhead-refit \
  --dataset.root="$bundle/all" \
  --dataset.video_backend=pyav \
  --dataset.eval_split=0.1 \
  --output_dir="$output" \
  --policy.type=act \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.push_to_hub=false \
  --policy.chunk_size=100 \
  --policy.n_action_steps=1 \
  --policy.temporal_ensemble_coeff=0.01 \
  --accelerator.mixed_precision=fp16 \
  --seed=1000 \
  --tf32=true \
  --batch_size=12 \
  --num_workers=2 \
  --prefetch_factor=1 \
  --persistent_workers=true \
  --dataloader_multiprocessing_context=spawn \
  --steps=100000 \
  --eval_steps=5000 \
  --env_eval_freq=0 \
  --save_freq=10000 \
  --log_freq=100 \
  --trackio.enable=true \
  --trackio.disable_artifact=true \
  --trackio.project=enph576-act \
  --trackio.run_name="$(basename -- "$output")" \
  "$@"
