"""Deterministic appearance-only profiles, reusable for archive re-rendering."""

import colorsys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

AXES = (
    "material_gloss",
    "surface_tone",
    "light_direction",
    "light_intensity",
    "light_color",
    "camera_effects",
)


def sample_profile(episode_index, variant, seed=20261124):
    """One stable appearance per episode; variants 1–3 supplement nominal 0."""
    if variant not in (0, 1, 2, 3):
        raise ValueError("Expected nominal variant 0 or randomized variant 1–3")
    rng = np.random.default_rng(np.random.SeedSequence([seed, episode_index, variant]))
    return {
        "version": 1,
        "seed": seed,
        "episode_index": episode_index,
        "variant": variant,
        "material_gloss": {
            "plastic_specular": float(rng.uniform(0.05, 0.65)),
            "plastic_shininess": float(rng.uniform(0.08, 0.75)),
            "arm_specular": float(rng.uniform(0.18, 0.75)),
            "paper_specular": float(rng.uniform(0, 0.07)),
            "paper_shininess": float(rng.uniform(0.02, 0.16)),
        },
        "surface_tone": {
            "red_hue_shift": float(rng.uniform(-0.015, 0.015)),
            "red_saturation_scale": float(rng.uniform(0.85, 1.12)),
            "red_value_scale": float(rng.uniform(0.8, 1.05)),
            "bin_grey": float(rng.uniform(0.34, 0.65)),
            "paper_white": float(rng.uniform(0.84, 0.99)),
            "paper_warmth": float(rng.uniform(-0.035, 0.035)),
            "arm_black": float(rng.uniform(0.055, 0.16)),
        },
        "light_direction": {
            "tilt_x": float(rng.uniform(-0.65, 0.65)),
            "tilt_y": float(rng.uniform(-0.65, 0.65)),
        },
        "light_intensity": {
            "scale": float(rng.uniform(0.6, 1.4)),
            "ambient_scale": float(rng.uniform(0.7, 1.25)),
        },
        "light_color": {
            "rgb_gain": rng.uniform([0.82, 0.91, 0.82], [1.1, 1.03, 1.1]).tolist()
        },
        "camera_effects": {
            "exposure": float(rng.uniform(0.82, 1.18)),
            "channel_gain": rng.uniform(0.95, 1.05, 3).tolist(),
            "noise_sigma_255": float(rng.uniform(1.5, 5)),
            "blur_radius_px": float(rng.uniform(0.15, 0.65)),
        },
    }


def apply_profile(model, profile, axes=AXES):
    """Apply to a freshly loaded archived model; never change physical parameters."""
    if profile["variant"] == 0:
        return
    axes = set(axes)

    def mid(name):
        return mujoco_id(model, "material", name)

    cube, box, paper, arm, mount = [
        mid(n)
        for n in (
            "red_pla",
            "box",
            "paper",
            "sts3215_03a_v1_material",
            "printed_mount_black",
        )
    ]
    if "material_gloss" in axes:
        p = profile["material_gloss"]
        for i in (cube, box):
            model.mat_specular[i] = p["plastic_specular"]
            model.mat_shininess[i] = p["plastic_shininess"]
        for i in (arm, mount):
            model.mat_specular[i] = p["arm_specular"]
            model.mat_shininess[i] = p["plastic_shininess"]
        model.mat_specular[paper] = p["paper_specular"]
        model.mat_shininess[paper] = p["paper_shininess"]
    if "surface_tone" in axes:
        p = profile["surface_tone"]
        h, s, v = colorsys.rgb_to_hsv(*model.mat_rgba[cube, :3])
        model.mat_rgba[cube, :3] = colorsys.hsv_to_rgb(
            (h + p["red_hue_shift"]) % 1,
            min(1, s * p["red_saturation_scale"]),
            min(1, v * p["red_value_scale"]),
        )
        model.mat_rgba[box, :3] = p["bin_grey"]
        model.mat_rgba[paper, :3] = np.clip(
            np.array(
                [
                    p["paper_white"] + p["paper_warmth"],
                    p["paper_white"],
                    p["paper_white"] - p["paper_warmth"],
                ]
            ),
            0,
            1,
        )
        for i in (arm, mount):
            model.mat_rgba[i, :3] = p["arm_black"]
        # Explicit geom RGBA overrides paper material color on table and curtains.
        for g in range(model.ngeom):
            name = model.geom(g).name or ""
            if name == "table" or name.startswith("paper_curtain_"):
                # MuJoCo's default geom RGBA is a sentinel: it inherits the
                # material. Changing that 0.5 sentinel would accidentally make
                # the white table half as bright and override the material.
                if np.array_equal(model.geom_rgba[g], [0.5, 0.5, 0.5, 1.0]):
                    continue
                # Curtains explicitly override RGBA; change RGB only, keeping
                # the original inspection alpha and opaque-sensor convention.
                model.geom_rgba[g, :3] = model.mat_rgba[paper, :3]
    if "light_direction" in axes:
        p = profile["light_direction"]
        direction = np.array([p["tilt_x"], p["tilt_y"], -1.0])
        model.light_dir[0] = direction / np.linalg.norm(direction)
    if "light_intensity" in axes:
        p = profile["light_intensity"]
        model.light_diffuse[:] *= p["scale"]
        model.light_specular[:] *= p["scale"]
        model.vis.headlight.diffuse[:] *= p["scale"]
        model.vis.headlight.ambient[:] *= p["ambient_scale"]
    if "light_color" in axes:
        gain = np.array(profile["light_color"]["rgb_gain"])
        model.light_diffuse[:] *= gain
        model.light_specular[:] *= gain
        model.vis.headlight.diffuse[:] *= gain


def mujoco_id(model, kind, name):
    return getattr(model, kind)(name).id


def augment_image(
    image,
    profile,
    camera_index=0,
    frame_index=0,
    effects=("exposure", "white_balance", "blur", "noise"),
):
    if profile["variant"] == 0:
        return image.copy()
    p = profile["camera_effects"]
    image = Image.fromarray(image)
    if "exposure" in effects:
        image = ImageEnhance.Brightness(image).enhance(p["exposure"])
    if "blur" in effects:
        image = image.filter(ImageFilter.GaussianBlur(p["blur_radius_px"]))
    pixels = np.asarray(image, dtype=np.float32).copy()
    if "white_balance" in effects:
        pixels *= np.array(p["channel_gain"], dtype=np.float32)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                profile["seed"],
                profile["episode_index"],
                profile["variant"],
                camera_index,
                frame_index,
            ]
        )
    )
    if "noise" in effects:
        pixels += rng.normal(0, p["noise_sigma_255"], pixels.shape)
    return np.clip(pixels, 0, 255).astype(np.uint8)
