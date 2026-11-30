"""Read-only Colab GPU probe, optionally checking MuJoCo headless rendering."""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

import torch

p = argparse.ArgumentParser()
p.add_argument("--render", action="store_true")
args = p.parse_args()
report = dict(python=sys.version, platform=platform.platform())
result = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ],
    capture_output=True,
    text=True,
    check=False,
)
report["nvidia_smi"] = result.stdout.strip() or result.stderr.strip()
report.update(
    torch=torch.__version__,
    cuda_runtime=torch.version.cuda,
    cuda_available=torch.cuda.is_available(),
)
if torch.cuda.is_available():
    value = torch.randn(256, 256, device="cuda")
    product = value @ value.T
    torch.cuda.synchronize()
    report["cuda_compute_pass"] = bool(torch.isfinite(product).all())
    report["gpu"] = torch.cuda.get_device_name(0)
for package in ("torchvision", "numpy", "mujoco", "stable-baselines3", "lerobot"):
    try:
        report[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        report[package] = None
if args.render:
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <light pos="0 0 2"/><geom type="plane" size="1 1 .1" rgba="1 1 1 1"/>
      <body pos="0 0 .1"><geom type="box" size=".1 .1 .1" rgba="1 0 0 1"/></body>
      <camera name="probe" pos="0 -1 1" xyaxes="1 0 0 0 1 1"/>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 240, 320) as renderer:
        renderer.update_scene(data, camera="probe")
        frame = renderer.render()
    report["egl_render_pass"] = bool(frame.shape == (240, 320, 3) and np.ptp(frame) > 0)
print(json.dumps(report, indent=2))
