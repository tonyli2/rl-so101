"""Task-reward event tests: no repeated bonus or collision shortcut rewards."""

import unittest

from learning.pac_act_task import PlacementMilestones


class MilestoneTests(unittest.TestCase):
    def test_grasp_drop_regrasp_cannot_farm_bonuses(self):
        r = PlacementMilestones()
        rewards = [
            r.tick(grasped=g, lifted=False, above_bin=False)["milestone_reward"]
            for g in (True, False, True, False, True)
        ]
        self.assertEqual(rewards, [2, 0, 0, 0, 0])

    def test_full_sequence_and_release_success(self):
        r = PlacementMilestones()
        rewards = [
            r.tick(grasped=True, lifted=lifted, above_bin=above)["milestone_reward"]
            for lifted, above in (
                (False, False),
                (True, False),
                (True, True),
                (True, True),
            )
        ]
        self.assertEqual(rewards, [2, 4, 8, 0])
        end = r.tick(grasped=False, lifted=False, above_bin=False, success=True)
        self.assertEqual(end["task_reward"], 12)
        self.assertTrue(r.done)
        with self.assertRaises(RuntimeError):
            r.tick(grasped=False, lifted=False, above_bin=False, success=True)

    def test_collision_overrides_simultaneous_success_and_stage(self):
        r = PlacementMilestones()
        end = r.tick(
            grasped=True, lifted=True, above_bin=True, success=True, invalid=True
        )
        self.assertEqual(end["task_reward"], -12)
        self.assertEqual(end["milestone_reward"], 0)

    def test_hover_is_not_paid_repeatedly(self):
        r = PlacementMilestones()
        first = r.tick(grasped=True, lifted=True, above_bin=True)
        self.assertEqual(first["milestone_reward"], 14)
        for _ in range(100):
            tick = r.tick(grasped=True, lifted=True, above_bin=True)
            self.assertEqual(tick["milestone_reward"], 0)
            self.assertGreater(tick["time_penalty"], 0)

    def test_reset_clears_event_history(self):
        r = PlacementMilestones()
        r.tick(grasped=True, lifted=False, above_bin=False, invalid=True)
        r.reset()
        self.assertEqual(
            r.tick(grasped=True, lifted=False, above_bin=False)["milestone_reward"], 2
        )


if __name__ == "__main__":
    unittest.main()
