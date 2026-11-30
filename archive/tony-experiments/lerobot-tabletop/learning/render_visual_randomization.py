"""Slide-ready controlled comparisons of archive-based visual randomization."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
from mounts.enclosure import update_paper_scene
from PIL import Image, ImageDraw, ImageFont
from recording.archive import load_episode_archive, restore_state
from recording.visual_randomization import (
    AXES,
    apply_profile,
    augment_image,
    sample_profile,
)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG = "#101b2b"
MUTED = "#aec0d5"
WHITE = "#f5f8fd"
ACCENT = "#63ddbd"
TITLES = {
    "material_gloss": "Surface gloss",
    "surface_tone": "Material color & tone",
    "light_direction": "Lighting direction",
    "light_intensity": "Lighting intensity",
    "light_color": "Lighting color",
    "combined": "All appearance variations together",
    "camera_noise": "Camera noise",
    "camera_blur": "Camera blur",
    "camera_exposure": "Exposure & white balance",
}


def label(draw, xy, value, size=36, color=WHITE, bold=False):
    draw.text(
        xy, value, fill=color, font=ImageFont.truetype(BOLD if bold else FONT, size)
    )


def header(axis):
    page = Image.new("RGB", (3840, 2160), BG)
    d = ImageDraw.Draw(page)
    label(d, (80, 40), "VISUAL DOMAIN RANDOMIZATION", 34, ACCENT, True)
    label(d, (80, 94), TITLES[axis], 76, bold=True)
    label(
        d,
        (80, 190),
        "One recorded pose. Original appearance + three reproducible randomized variants.",
        34,
        MUTED,
    )
    return page


def caption(axis, p):
    if p["variant"] == 0:
        return "Unmodified recorded scene"
    if axis == "material_gloss":
        v = p[axis]
        return f"PLA specular {v['plastic_specular']:.2f} | shininess {v['plastic_shininess']:.2f}"
    if axis == "surface_tone":
        v = p[axis]
        return (
            f"Bin grey {v['bin_grey']:.2f} | black {v['arm_black']:.2f} | red stays red"
        )
    if axis == "light_direction":
        v = p[axis]
        angle = np.rad2deg(np.arctan(np.hypot(v["tilt_x"], v["tilt_y"])))
        return f"Overhead direction tilted {angle:.0f} degrees from vertical"
    if axis == "light_intensity":
        return f"Direct light {p[axis]['scale']:.2f}x | ambient {p[axis]['ambient_scale']:.2f}x"
    if axis == "light_color":
        return "Light RGB gains: " + ", ".join(f"{x:.2f}" for x in p[axis]["rgb_gain"])
    if axis == "combined":
        return "Gloss + material tones + lighting + camera effects"
    q = p["camera_effects"]
    if axis == "camera_noise":
        return f"Gaussian noise sigma {q['noise_sigma_255']:.1f} / 255"
    if axis == "camera_blur":
        return f"Gaussian blur radius {q['blur_radius_px']:.2f} px"
    return f"Exposure {q['exposure']:.2f}x + camera channel gains"


def physics_digest(model):
    h = hashlib.sha256()
    for name in (
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "geom_size",
        "geom_pos",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "cam_pos",
        "cam_quat",
        "cam_intrinsic",
    ):
        h.update(np.asarray(getattr(model, name)).tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=120)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, arrays, model = load_episode_archive(args.dataset, args.episode)
    data = mujoco.MjData(model)
    restore_state(model, data, arrays["states"][args.frame])
    state0 = data.qpos.copy()
    digest = physics_digest(model)
    fields = (
        "mat_rgba",
        "mat_specular",
        "mat_shininess",
        "mat_reflectance",
        "geom_rgba",
        "light_dir",
        "light_diffuse",
        "light_specular",
    )
    baseline = {name: getattr(model, name).copy() for name in fields}
    headlight = {
        name: getattr(model.vis.headlight, name).copy()
        for name in ("diffuse", "ambient")
    }
    profiles = [sample_profile(args.episode, i) for i in range(4)]
    (args.output / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    scene_renderer = mujoco.Renderer(model, 560, 1280)
    sensor_renderer = mujoco.Renderer(model, 480, 640)
    cube = data.xpos[model.body("red_cube").id]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = cube + np.array([0.005, -0.020, 0.025])
    cam.distance = 0.25
    cam.azimuth = 20
    cam.elevation = -50

    def reset():
        for name, value in baseline.items():
            getattr(model, name)[:] = value
        for name, value in headlight.items():
            getattr(model.vis.headlight, name)[:] = value

    def render(p, axis, sensor=None):
        reset()
        selected = AXES if axis == "combined" else (axis,)
        apply_profile(model, p, selected)
        mujoco.mj_forward(model, data)
        renderer = sensor_renderer if sensor else scene_renderer
        update_paper_scene(renderer, model, data, sensor or cam, inspection=False)
        image = renderer.render().copy()
        if axis == "combined":
            image = augment_image(image, p, 0, args.frame)
        elif axis.startswith("camera_"):
            effects = {
                "camera_noise": ("noise",),
                "camera_blur": ("blur",),
                "camera_exposure": ("exposure", "white_balance"),
            }[axis]
            image = augment_image(
                image, p, 0 if sensor == "overhead" else 1, args.frame, effects
            )
        assert physics_digest(model) == digest
        assert np.array_equal(state0, data.qpos)
        return Image.fromarray(image)

    slides = []
    try:
        for axis in (*AXES[:5], "combined"):
            page = header(axis)
            d = ImageDraw.Draw(page)
            for i, p in enumerate(profiles):
                x = 80 + (i % 2) * 1860
                y = 300 + (i // 2) * 890
                d.rounded_rectangle(
                    (x, y, x + 1800, y + 850), radius=18, fill="#1c2b40"
                )
                label(
                    d,
                    (x + 22, y + 14),
                    "ORIGINAL" if i == 0 else f"VARIANT {i}",
                    34,
                    ACCENT if i == 0 else WHITE,
                    True,
                )
                pic = render(p, axis)
                pic.save(args.output / f"{axis}_variant{i}.png")
                page.paste(
                    pic.resize((1760, 770), Image.Resampling.LANCZOS), (x + 20, y + 66)
                )
                # Caption overlays a dark strip without altering the archived render.
                d.rectangle((x + 20, y + 778, x + 1780, y + 836), fill="#172336")
                label(d, (x + 36, y + 790), caption(axis, p), 28, MUTED)
            label(
                d,
                (80, 2095),
                "Only the named factor changes. Geometry, motion and actions remain identical."
                if axis != "combined"
                else "Combined render profiles. No physics changes; curtains remain opaque.",
                30,
                MUTED,
            )
            path = args.output / f"{axis}_comparison.png"
            page.save(path)
            slides.append(path)
            print("SAVED", path, flush=True)
        for axis in ("camera_noise", "camera_blur", "camera_exposure"):
            page = header(axis)
            d = ImageDraw.Draw(page)
            for i, p in enumerate(profiles):
                x = 80 + i * 930
                label(
                    d,
                    (x, 288),
                    "ORIGINAL" if i == 0 else f"VARIANT {i}",
                    32,
                    ACCENT if i == 0 else WHITE,
                    True,
                )
                label(d, (x, 340), caption(axis, p), 21, MUTED)
                for row, sensor in enumerate(("overhead", "wrist_cam")):
                    y = 420 + row * 810
                    pic = render(p, axis, sensor)
                    pic.save(args.output / f"{axis}_{sensor}_variant{i}.png")
                    page.paste(pic.resize((880, 660), Image.Resampling.LANCZOS), (x, y))
                    label(
                        d,
                        (x, y + 674),
                        "OVERHEAD" if row == 0 else "WRIST",
                        27,
                        MUTED,
                        True,
                    )
                    # Identical enlarged image patch makes subtle sensor effects visible.
                    crop = pic.crop((260, 190, 340, 270)).resize(
                        (240, 240), Image.Resampling.NEAREST
                    )
                    page.paste(crop, (x + 620, y + 410))
                    d.rectangle(
                        (x + 619, y + 409, x + 860, y + 650), outline=ACCENT, width=3
                    )
                    label(d, (x + 620, y + 374), "3x pixel detail", 20, ACCENT)
            label(
                d,
                (80, 2095),
                "Native overhead/wrist views. Insets enlarge the same pixels; geometry and lighting are unchanged.",
                29,
                MUTED,
            )
            path = args.output / f"{axis}_comparison.png"
            page.save(path)
            slides.append(path)
            print("SAVED", path, flush=True)
        # Contact sheet for choosing which comparison to put in a presentation.
        sheet = Image.new("RGB", (1920, 1080), BG)
        for i, path in enumerate(slides):
            thumb = Image.open(path).resize((640, 360), Image.Resampling.LANCZOS)
            sheet.paste(thumb, ((i % 3) * 640, (i // 3) * 360))
        sheet.save(args.output / "all_axes_contact_sheet.png")
        metadata = {
            "source_dataset": str(args.dataset.resolve()),
            "source_episode_uuid": manifest["episode_uuid"],
            "source_episode_index": args.episode,
            "source_frame": args.frame,
            "physics_digest": digest,
            "state_and_physics_unchanged": True,
            "profiles": "profiles.json",
            "scope": "Comparison renders only; full training export is handled separately by learning.export_visual_dataset.",
            "slides": [p.name for p in slides],
            "inspection_camera": {
                "azimuth": 20,
                "elevation": -50,
                "distance": 0.25,
                "lookat": cam.lookat.tolist(),
            },
            "notes": [
                "Curtains opaque in every render",
                "No camera extrinsic perturbations",
                "No texture randomization in this version",
                "Original is rendered from the unmodified archived scene; MP4 compression differences are excluded",
            ],
        }
        (args.output / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        for path in slides:
            with Image.open(path) as im:
                assert im.size == (3840, 2160)
    finally:
        scene_renderer.close()
        sensor_renderer.close()


if __name__ == "__main__":
    main()
