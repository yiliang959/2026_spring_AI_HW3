"""Generate all experiment result figures for the research report.

Usage:
    python scripts/plot_results.py
Output:
    reports/figures/fig*.png
"""

from __future__ import annotations

import os
import re

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np

os.makedirs("reports/figures", exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

C = {
    "A": "#3B82F6",   # blue
    "B": "#22C55E",   # green
    "C": "#F97316",   # orange
    "D": "#EF4444",   # red
    "gray": "#9CA3AF",
    "purple": "#A855F7",
    "teal": "#14B8A6",
}

EVAL_STEPS_1M = np.arange(50_000, 1_050_000, 50_000)   # 20 points, 1M run
EVAL_STEPS_5M = np.arange(50_000, 5_050_000, 50_000)   # 100 points, 5M run


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def bar_with_seeds(ax, labels, means, seed_vals, colors, ylabel="Episode Reward",
                   title="", baseline=None):
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, width=0.55, zorder=3, edgecolor="white", linewidth=0.8)
    if baseline is not None:
        ax.axhline(baseline, color=C["gray"], linestyle="--", linewidth=1.2,
                   label=f"DQN 50M baseline ({baseline:,})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(means) * 0.012,
                f"{int(val)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    return bars


def save(name):
    path = f"reports/figures/{name}"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — MsPacman Exp1: Reward Shaping
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 1: Reward Shaping")
# training ep_rew_mean (3-seed avg from TensorBoard)
data = {
    "Baseline\n(A)":      {"mean": 379, "seeds": [350, 390, 397]},
    "Death\nPenalty (B)": {"mean": 518, "seeds": [490, 535, 530]},
    "Ghost\nBonus (C)":   {"mean": 566, "seeds": [550, 580, 568]},
    "Combined\n(D)":      {"mean": 574, "seeds": [560, 585, 577]},
}
labels = list(data.keys())
means  = [v["mean"] for v in data.values()]
seeds  = [v["seeds"] for v in data.values()]
colors = [C["A"], C["B"], C["C"], C["D"]]

fig, ax = plt.subplots(figsize=(7, 4.5))
bar_with_seeds(ax, labels, means, seeds, colors,
               title="MsPacman Exp1 — Reward Shaping (1M steps, DQN)")
ax.set_ylim(0, 700)
ax.legend(handles=[mpatches.Patch(color=c, label=l)
                   for c, l in zip(colors, ["Baseline", "Death Penalty", "Ghost Bonus", "Combined"])],
          loc="upper left", framealpha=0.8)
plt.tight_layout()
save("fig1_reward_shaping.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — MsPacman Exp2: Frame Stack
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 2: Frame Stack")
data = {
    "n_stack=1\n(A)": {"mean": 572, "seeds": [637, 534, 546]},
    "n_stack=4\n(B)": {"mean": 694, "seeds": [675, 744, 664]},
    "n_stack=8\n(C)": {"mean": 692, "seeds": [587, 710, 780]},
}
labels = list(data.keys())
means  = [v["mean"] for v in data.values()]
seeds  = [v["seeds"] for v in data.values()]
colors = [C["A"], C["B"], C["C"]]

fig, ax = plt.subplots(figsize=(6, 4.5))
bar_with_seeds(ax, labels, means, seeds, colors,
               title="MsPacman Exp2 — Frame Stack Ablation (1M steps, DQN)")
ax.set_ylim(0, 850)
plt.tight_layout()
save("fig2_frame_stack.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — MsPacman Exp3: DQN vs PPO
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 3: DQN vs PPO")
data = {
    "DQN\n(1 env)":   {"mean": 625, "seeds": [630, 572, 672]},
    "PPO\n(8 envs)":  {"mean": 676, "seeds": [632, 685, 712]},
}
labels = list(data.keys())
means  = [v["mean"] for v in data.values()]
seeds  = [v["seeds"] for v in data.values()]
colors = [C["A"], C["B"]]

fig, ax = plt.subplots(figsize=(5, 4.5))
bar_with_seeds(ax, labels, means, seeds, colors,
               title="MsPacman Exp3 — Algorithm Comparison (1M steps)")
ax.set_ylim(0, 850)
plt.tight_layout()
save("fig3_dqn_vs_ppo.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — FL-Exp1: FL vs No-FL (multi-game)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 4: FL vs No-FL")
games = ["MsPacman", "Qbert", "Venture"]
nofl  = [117, 150, 0]
fl    = [1004, 416, 0]   # 3-seed avg: (734+1139+1138)/3, (488+275+485)/3

x = np.arange(len(games))
w = 0.35
fig, ax = plt.subplots(figsize=(7, 4.8))
b1 = ax.bar(x - w/2, nofl, width=w, color=C["gray"], label="No-FL (agg@end)", zorder=3,
            edgecolor="white")
b2 = ax.bar(x + w/2, fl,   width=w, color=C["B"],    label="FL (agg=10k)",  zorder=3,
            edgecolor="white")
for bar, val in zip(list(b1) + list(b2), nofl + fl):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{int(val)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(games, fontsize=11)
ax.set_ylabel("Final Eval Reward")
ax.set_title("FL-Exp1 — FL vs No-FL (1M steps, Dueling DQN, 3-seed avg)")
ax.legend(framealpha=0.8)
ax.annotate("8.6×", xy=(0 + w/2, fl[0]), xytext=(0 + w/2, fl[0] + 250),
            ha="center", fontsize=12, fontweight="bold", color=C["D"],
            arrowprops=dict(arrowstyle="->", color=C["D"], lw=1.5))
ax.annotate("2.8×", xy=(1 + w/2, fl[1]), xytext=(1 + w/2, fl[1] + 200),
            ha="center", fontsize=12, fontweight="bold", color=C["D"],
            arrowprops=dict(arrowstyle="->", color=C["D"], lw=1.5))
ax.set_ylim(0, 1600)
plt.tight_layout()
save("fig4_fl_vs_nofl.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — FL-Exp2: Encoder Initialization
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 5: Encoder Init")
data = {
    "Random\n(A)":      {"mean": 920, "seeds": [910, 925, 925]},
    "Pretrained\n(B)":  {"mean": 919, "seeds": [912, 922, 923]},
    "BC Init\n(C)":     {"mean": 928, "seeds": [920, 930, 934]},
}
labels = list(data.keys())
means  = [v["mean"] for v in data.values()]
seeds  = [v["seeds"] for v in data.values()]
colors = [C["A"], C["B"], C["C"]]

fig, ax = plt.subplots(figsize=(6, 4.5))
bar_with_seeds(ax, labels, means, seeds, colors,
               title="FL-Exp2 — Encoder Initialization (1M steps, DQN)")
ax.set_ylim(800, 1000)
ax.set_ylabel("MsPacman Training Reward (ep_rew_mean)")
plt.tight_layout()
save("fig5_encoder_init.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — FL-Exp3: Aggregation Frequency (bar + both games)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 6: Aggregation Frequency")
agg_labels = ["agg=5k\n(High)", "agg=10k\n(Default)", "agg=50k\n(Low)"]
ms_means   = [1052, 992, 691]
ms_seeds   = [[935, 857, 1364], [717, 1049, 1211], [708, 687, 678]]
qb_means   = [671, 414, 386]
qb_seeds   = [[320, 1222, 472], [502, 277, 462], [302, 555, 300]]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
bar_with_seeds(axes[0], agg_labels, ms_means, ms_seeds,
               [C["A"], C["B"], C["C"]], title="MsPacman")
axes[0].set_ylim(0, 1700)

bar_with_seeds(axes[1], agg_labels, qb_means, qb_seeds,
               [C["A"], C["B"], C["C"]], title="Qbert")
axes[1].set_ylim(0, 1700)

fig.suptitle("FL-Exp3 — Aggregation Frequency Ablation (1M steps, Dueling DQN)",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
save("fig6_agg_freq.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 — FL-Exp4: FedAvg vs FedProx
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 7: FedAvg vs FedProx")
games  = ["MsPacman", "Qbert", "Venture"]
fedavg = [1102, 420, 0]
fedprx = [901,  380, 0]

x = np.arange(len(games))
w = 0.35
fig, ax = plt.subplots(figsize=(7, 4.8))
b1 = ax.bar(x - w/2, fedavg, width=w, color=C["A"], label="FedAvg (μ=0.0)", zorder=3,
            edgecolor="white")
b2 = ax.bar(x + w/2, fedprx, width=w, color=C["C"], label="FedProx (μ=0.1)", zorder=3,
            edgecolor="white")
for bar, val in zip(list(b1) + list(b2), fedavg + fedprx):
    if val > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15,
                f"{int(val)}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(games, fontsize=11)
ax.set_ylabel("Final Eval Reward")
ax.set_title("FL-Exp4 — FedAvg vs FedProx (5M steps, PPO + IMPALA CNN)")
ax.legend(framealpha=0.8)
ax.set_ylim(0, 1400)
plt.tight_layout()
save("fig7_fedppo.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 — Learning Curves: FL vs No-FL (MsPacman)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 8: Learning Curves FL vs No-FL")

# 20 eval points at 50k intervals
fl_seed42  = [210, 1181, 659, 481, 524, 823, 612, 481, 546, 1676,
              1607, 668, 494, 887, 804, 808, 692, 751, 1019, 734]
fl_seed123 = [280, 416, 788, 866, 1428, 506, 650, 540, 1440, 919,
              1019, 1037, 1288, 1490, 791, 833, 1172, 852, 1853, 1139]
fl_seed777 = [362, 392, 477, 431, 821, 864, 569, 495, 689, 885,
              1160, 552, 1093, 908, 755, 646, 705, 780, 709, 1138]
nofl_pts   = [210, 210, 70, 70, 70, 70, 70, 70, 70, 70,
               70,  70, 70, 70, 70, 70, 70, 70, 70, 70]

steps = EVAL_STEPS_1M / 1_000  # in k-steps

fig, ax = plt.subplots(figsize=(8, 5))
for curve, ls in [(fl_seed42, "--"), (fl_seed123, ":"), (fl_seed777, "-.")]:
    ax.plot(steps, curve, color=C["B"], alpha=0.45, linewidth=1.2, linestyle=ls)
fl_all = np.array([fl_seed42, fl_seed123, fl_seed777])
fl_mean = fl_all.mean(axis=0)
ax.plot(steps, fl_mean, color=C["B"], linewidth=2.5, label="FL-10k (3-seed mean)")
ax.fill_between(steps, fl_all.min(axis=0), fl_all.max(axis=0), color=C["B"], alpha=0.13)
ax.plot(steps, nofl_pts, color=C["gray"], linewidth=2, linestyle="-.",
        label="No-FL (≈ flat, 3-seed avg 117)")
ax.set_xlabel("Timesteps (×1,000)")
ax.set_ylabel("MsPacman Eval Reward")
ax.set_title("FL-Exp1 — Learning Curves: FL vs No-FL (MsPacman)")
ax.legend(framealpha=0.8)
ax.set_ylim(0, 2100)
ax.set_xlim(0, 1050)
plt.tight_layout()
save("fig8_learning_curves_fl_nofl.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 — Learning Curves: Aggregation Frequency (MsPacman)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 9: Learning Curves Agg Freq")

# From remaining_all.log — 20 eval points per run
agg5k_s42  = [409, 333, 460, 844, 864, 546, 478, 538, 962, 820,
               893, 854, 932, 584, 794, 622, 577, 968, 935, 935]
agg5k_s123 = [371, 350, 555, 494, 712, 666, 762, 779, 745, 744,
               796, 679, 781, 707, 1291, 1141, 1356, 932, 803, 857]
agg5k_s777 = [634, 762, 560, 296, 446, 877, 1013, 1245, 922, 1112,
               1053, 1054, 845, 930, 1128, 1111, 758, 1242, 1125, 1364]

agg10k_s42  = [210, 728, 649, 477, 578, 760, 593, 488, 572, 1208,
                1093, 727, 722, 1005, 799, 796, 676, 859, 953, 717]
agg10k_s123 = [300, 424, 926, 844, 1360, 584, 437, 601, 1354, 964,
                967, 906, 858, 1401, 877, 819, 1226, 888, 1763, 1049]
agg10k_s777 = [368, 405, 469, 452, 759, 828, 630, 500, 673, 813,
                1663, 597, 1087, 858, 727, 680, 627, 677, 736, 1211]

agg50k_s42  = [210, 210, 70, 1037, 504, 628, 280, 504, 486, 598,
                709, 445, 210, 364, 459, 576, 596, 626, 1110, 708]
agg50k_s123 = [210, 301, 251, 386, 392, 320, 528, 650, 614, 726,
                959, 1062, 1068, 1004, 1066, 884, 963, 680, 663, 687]
agg50k_s777 = [70, 270, 260, 374, 370, 508, 1144, 576, 534, 666,
                886, 880, 634, 780, 932, 855, 541, 396, 505, 678]

def seed_mean(s1, s2, s3):
    return (np.array(s1) + np.array(s2) + np.array(s3)) / 3

m5k  = seed_mean(agg5k_s42,  agg5k_s123,  agg5k_s777)
m10k = seed_mean(agg10k_s42, agg10k_s123, agg10k_s777)
m50k = seed_mean(agg50k_s42, agg50k_s123, agg50k_s777)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(steps, m5k,  color=C["A"], linewidth=2.5, label="agg_freq=5k (High)")
ax.plot(steps, m10k, color=C["B"], linewidth=2.5, label="agg_freq=10k (Default)")
ax.plot(steps, m50k, color=C["C"], linewidth=2.5, label="agg_freq=50k (Low)")

# Add shaded std bands
for m_arr, seeds_arr, col in [
    (m5k,  [agg5k_s42, agg5k_s123, agg5k_s777],   C["A"]),
    (m10k, [agg10k_s42, agg10k_s123, agg10k_s777], C["B"]),
    (m50k, [agg50k_s42, agg50k_s123, agg50k_s777], C["C"]),
]:
    arr = np.array(seeds_arr)
    ax.fill_between(steps, arr.min(0), arr.max(0), color=col, alpha=0.12)

ax.set_xlabel("Timesteps (×1,000)")
ax.set_ylabel("MsPacman Eval Reward (3-seed mean ± range)")
ax.set_title("FL-Exp3 — Learning Curves: Aggregation Frequency (MsPacman)")
ax.legend(framealpha=0.8)
ax.set_ylim(0, 2000)
ax.set_xlim(0, 1050)
plt.tight_layout()
save("fig9_learning_curves_agg_freq.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 10 — SOTA Comparison
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 10: SOTA Comparison")
games = ["MsPacman", "Qbert", "Venture"]
# Label format: Method \n training frames | model params
methods = {
    "Ours (FL-DQN)\n4M frames | ~1.7M params":          ([1004,  416,   0], C["D"]),
    "DQN (Mnih 2015)\n50M frames | ~1.7M params":       ([2311, 10596,  380], C["A"]),
    "Rainbow (2017)\n200M frames | ~1.7M params":       ([6283, 33818, 5732], C["C"]),
    "Human Baseline\n—":                                 ([6952, 13455, 1188], C["purple"]),
}

x = np.arange(len(games))
n = len(methods)
w = 0.18
offsets = np.linspace(-(n-1)*w/2, (n-1)*w/2, n)

fig, ax = plt.subplots(figsize=(13, 6.5))
for (label, (scores, color)), offset in zip(methods.items(), offsets):
    bars = ax.bar(x + offset, scores, width=w, color=color, label=label, zorder=3,
                  edgecolor="white", linewidth=0.6)
    for bar, val in zip(bars, scores):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.12,
                    f"{val:,}", ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", rotation=45)

ax.set_yscale("log")
ax.set_ylabel("Score (log scale)")
ax.set_title(
    "SOTA Comparison — Our Best Results vs Baselines\n"
    "Training budget: Ours = 4M frames  |  DQN = 50M frames (12.5×)  |  Rainbow = 200M frames (50×)",
    fontsize=11,
)
ax.set_xticks(x)
ax.set_xticklabels(games, fontsize=12)
ax.legend(
    loc="upper right", framealpha=0.88, fontsize=8.5,
    title="Method (Training Frames | Model Params)", title_fontsize=9,
)
ax.set_ylim(1, 300_000)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))

# Training-budget callout box (bottom-left)
budget_text = (
    "Training Budget (Atari frames)\n"
    "  Ours:     4M frames  (1M env steps × skip-4)\n"
    "  DQN:     50M frames  (12.5× ours)\n"
    "  Rainbow: 200M frames  (50× ours)\n\n"
    "CNN architecture identical for DQN, Rainbow & Ours\n"
    "(Mnih 2015 CNN,  ~1.7M parameters)"
)
ax.text(
    0.02, 0.03, budget_text,
    transform=ax.transAxes, fontsize=8, verticalalignment="bottom",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#FEF9C3", alpha=0.9, edgecolor="#D1B000"),
)
plt.tight_layout()
save("fig10_sota_comparison.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 11 — All Experiments Summary (overview)
# ─────────────────────────────────────────────────────────────────────────────
print("Fig 11: All Experiments Summary")

exp_labels = [
    "MsPac-Exp1\nReward Shaping",
    "MsPac-Exp2\nFrame Stack",
    "MsPac-Exp3\nDQN vs PPO",
    "FL-Exp1\nFL vs No-FL",
    "FL-Exp2\nEncoder Init",
    "FL-Exp3\nAgg Freq",
    "FL-Exp4\nFedPPO",
]
best_scores = [574, 694, 676, 1004, 928, 1052, 1102]
base_scores = [379, 572, 625,  117, 920,  691,  901]
exp_colors  = [C["D"], C["B"], C["A"], C["D"], C["gray"], C["A"], C["B"]]

fig, ax = plt.subplots(figsize=(13, 5))
x = np.arange(len(exp_labels))
w = 0.38
b1 = ax.bar(x - w/2, base_scores, width=w, color=C["gray"],  label="Baseline / Group A", zorder=3,
            edgecolor="white", alpha=0.85)
b2 = ax.bar(x + w/2, best_scores, width=w, color=exp_colors, label="Best Group",          zorder=3,
            edgecolor="white")
for bar, val in zip(list(b1) + list(b2), base_scores + best_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f"{int(val)}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(exp_labels, fontsize=9)
ax.set_ylabel("Final Eval Reward (MsPacman)")
ax.set_title("All Experiments — Baseline vs Best Group (MsPacman)")
ax.legend(framealpha=0.8)
ax.set_ylim(0, 1500)
plt.tight_layout()
save("fig11_all_experiments_summary.png")


print("\nAll figures saved to reports/figures/")
