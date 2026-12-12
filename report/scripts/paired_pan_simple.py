import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.linewidth": 0.6})

# Mean pan action over the 24 paired cases (v5 400k). - = toward the robot's left = toward the cube.
sim = [("unchanged", -0.20, "base"), ("+ darker table", -0.13, "one"),
       ("+ real cube colour", -0.16, "one"), ("+ all real-like changes", -0.01, "both")]
real = [("unchanged", 0.08, "base"), ("+ white table", -0.03, "one"),
        ("+ sim cube colour", -0.03, "one"), ("+ both", -0.15, "both")]
colour = {"base": "#4A5568", "one": "#A0AEC0", "both": "#C05621"}

gap = 0.6
ys_sim = [7 + gap - i for i in range(4)]       # top group
ys_real = [3 - i for i in range(4)]            # bottom group
fig, ax = plt.subplots(figsize=(3.4, 1.5))
ax.axvspan(-0.25, 0, color="#E6F4EA", zorder=0)
ax.axhline(3.5 + gap / 2, color="#CBD5E0", lw=0.5, zorder=1)
for ys, group in ((ys_sim, sim), (ys_real, real)):
    for yi, (label, v, kind) in zip(ys, group):
        ax.barh(yi, v, color=colour[kind], height=0.74, zorder=2)
        ax.text(v + (0.005 if v >= 0 else -0.005), yi, f"{v:+.2f}".replace("-", "−"),
                va="center", ha="left" if v >= 0 else "right", fontsize=6.5, zorder=3)
ax.text(0.125, ys_sim[1], "Sim images", ha="right", va="center", fontweight="bold")
ax.text(0.125, ys_real[2], "Real images", ha="right", va="center", fontweight="bold")
ax.set_yticks(ys_sim + ys_real)
ax.set_yticklabels([r[0] for r in sim] + [r[0] for r in real])
ax.tick_params(axis="y", length=0, pad=2)
ax.axvline(0, color="black", lw=0.7, zorder=3)
ax.set_xlim(-0.25, 0.13)
ax.set_xticks([-0.2, -0.1, 0, 0.1])
ax.set_ylim(-0.6, ys_sim[0] + 0.9)
ax.set_xlabel("mean pan action at grasp (24 scenes)", labelpad=1)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.text(-0.125, ys_sim[0] + 0.55, "turns toward cube (correct)", ha="center", va="bottom",
        fontsize=6.5, color="#276749", style="italic")
ax.text(0.065, ys_sim[0] + 0.55, "wrong way", ha="center", va="bottom",
        fontsize=6.5, color="#9B2C2C", style="italic")
fig.tight_layout(pad=0.2)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
