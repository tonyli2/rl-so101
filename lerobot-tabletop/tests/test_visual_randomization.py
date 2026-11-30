"""Appearance profiles cannot change motion, geometry, opacity, or camera pose."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from recording.visual_randomization import apply_profile, augment_image, sample_profile

XML = """<mujoco><asset>
<material name="red_pla" rgba=".95 .15 .12 1"/>
<material name="box" rgba=".5 .5 .5 1"/>
<material name="paper" rgba=".96 .96 .96 1"/>
<material name="sts3215_03a_v1_material" rgba=".1 .1 .1 1"/>
<material name="printed_mount_black" rgba=".1 .1 .1 1"/>
</asset><worldbody><light pos="0 0 2"/>
<geom name="table" size="1 1 .01" type="box" material="paper"/>
<geom name="paper_curtain_left" size=".01 1 1" type="box" pos="1 0 1" material="paper" rgba="1 1 1 .15"/>
<body pos="0 0 .1"><freejoint/><geom size=".015 .015 .015" type="box" material="red_pla" mass=".01021"/></body>
<camera name="overhead" pos="0 0 1"/>
</worldbody></mujoco>"""


class VisualRandomizationTests(unittest.TestCase):
    def test_profiles_are_reproducible_and_episode_specific(self):
        self.assertEqual(sample_profile(0, 1), sample_profile(0, 1))
        self.assertNotEqual(sample_profile(0, 1), sample_profile(1, 1))
        with self.assertRaises(ValueError):
            sample_profile(0, 4)

    def test_all_visual_changes_preserve_physics_and_alpha(self):
        model = mujoco.MjModel.from_xml_string(XML)
        names = (
            "body_mass",
            "body_inertia",
            "body_pos",
            "geom_size",
            "geom_friction",
            "geom_contype",
            "geom_conaffinity",
            "cam_pos",
            "cam_quat",
        )
        before = {n: getattr(model, n).copy() for n in names}
        alpha = model.geom_rgba[:, 3].copy()
        apply_profile(model, sample_profile(0, 3))
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(model, name), value)
        np.testing.assert_array_equal(model.geom_rgba[:, 3], alpha)

    def test_isolated_gloss_does_not_change_color_or_lighting(self):
        model = mujoco.MjModel.from_xml_string(XML)
        colors, lights = model.mat_rgba.copy(), model.light_diffuse.copy()
        apply_profile(model, sample_profile(0, 1), ("material_gloss",))
        np.testing.assert_array_equal(model.mat_rgba, colors)
        np.testing.assert_array_equal(model.light_diffuse, lights)

    def test_white_table_inherits_paper_without_half_brightness_override(self):
        model = mujoco.MjModel.from_xml_string(XML)
        original = model.geom("table").rgba.copy()
        profile = sample_profile(0, 1)
        apply_profile(model, profile, ("surface_tone",))
        np.testing.assert_array_equal(model.geom("table").rgba, original)
        np.testing.assert_allclose(
            model.geom("paper_curtain_left").rgba[:3], model.material("paper").rgba[:3]
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        scene = mujoco.MjvScene(model, maxgeom=100)
        mujoco.mjv_updateScene(
            model,
            data,
            mujoco.MjvOption(),
            None,
            mujoco.MjvCamera(),
            mujoco.mjtCatBit.mjCAT_ALL,
            scene,
        )
        table = next(
            g
            for g in scene.geoms[: scene.ngeom]
            if g.objtype == mujoco.mjtObj.mjOBJ_GEOM
            and g.objid == model.geom("table").id
        )
        np.testing.assert_allclose(table.rgba[:3], model.material("paper").rgba[:3])
        self.assertGreater(float(table.rgba[:3].min()), 0.8)

    def test_noise_is_deterministic_but_varies_between_frames(self):
        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        nominal = augment_image(image, sample_profile(0, 0))
        np.testing.assert_array_equal(nominal, image)
        p = sample_profile(0, 1)
        a = augment_image(image, p, frame_index=0, effects=("noise",))
        b = augment_image(image, p, frame_index=0, effects=("noise",))
        c = augment_image(image, p, frame_index=1, effects=("noise",))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.dtype, np.uint8)


class ParallelAugmentationTests(unittest.TestCase):
    def test_ordered_parallel_augmentation_matches_sequential_pixels(self):
        image = np.full((64, 64, 3), 128, dtype=np.uint8)
        profile = sample_profile(3, 2)
        expected = [augment_image(image, profile, frame_index=i) for i in range(12)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(augment_image, image, profile, frame_index=i)
                for i in range(12)
            ]
            actual = [f.result() for f in futures]
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(a, b)
