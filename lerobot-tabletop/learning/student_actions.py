"""Action units shared by student BC, evaluation, and PPO."""

ABSOLUTE = "absolute applied joint target"
RELATIVE = "relative to measured joints"


def relative_command(action, measured, scale, low, high):
    """Map bounded normalized deltas to safe arm degrees and gripper percent."""
    delta = action.clip(-1, 1) * scale
    return (measured + delta).clip(low, high)
