"""Generate 300-DPI NSF Quantum+X Supplemental Figures from ibm_kingston Results."""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# --- FIGURE 1: 9-Bus Gate Overhead & Frustrated-Loop Energy Comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

# Panel A: Total Native Gate Count (9-Bus Radial & Frustrated Loop)
models = ["9-Bus Radial\n(p=3)", "Frustrated-Loop\nCongestion Grid"]
ss_gates = [1297, 1300]
xy4_gates = [3510, 6780]
x = np.arange(len(models))
w = 0.34

b1 = ax1.bar(x - w/2, ss_gates, w, label="SS-QAOA (Chiral Echo)", color="#0f62fe")
b2 = ax1.bar(x + w/2, xy4_gates, w, label="XY4 Dynamical Decoupling", color="#8d8d8d")
ax1.set_ylabel("Total Compiled Native Gates")
ax1.set_title("A. Native Gate Count on ibm_kingston")
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.set_ylim(0, 7800)
ax1.legend(frameon=False, loc="upper left")
for bar in b1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 140, f"{int(bar.get_height()):,}", ha="center", fontweight="bold", color="#0f62fe")
for bar in b2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 140, f"{int(bar.get_height()):,}", ha="center", color="#525252")

# Panel B: Frustrated-Loop Grid Minimum Energy Found (Lower is Better)
solvers = ["Greedy\nLocal Search", "Exact / HiGHS\nMILP", "SS-QAOA\n(ibm_kingston)"]
energies = [-6.16, -8.26, -8.26]
colors = ["#da1e28", "#393939", "#0f62fe"]
bars = ax2.bar(solvers, energies, width=0.48, color=colors)
ax2.axhline(-8.26, color="#393939", linestyle="--", linewidth=0.9, alpha=0.6)
ax2.set_ylabel("Grid Dispatch Ising Energy E(z)")
ax2.set_title("B. Frustrated-Loop Optimum Recovery")
ax2.set_ylim(-9.8, 0)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.55, f"{bar.get_height():.2f}", ha="center", fontweight="bold", color="white")

plt.tight_layout()
plt.savefig("figure1_grid_qaoa_benchmarks.png", dpi=300)
plt.close()

# --- FIGURE 2: 15Q Meta-Lambda Ablation & 21Q Mirror Scaling ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

# Panel A: 15-Qubit Inter-Triad Meta-Lambda Divergence
variants = ["Unmitigated\nDrift", "Chiral Twist\n(θ = π/2)", "Triple Attractor\n(T = πφ/3)"]
meta_vals = [0.0958, 0.0409, 0.0383]
c_bars = ["#8d8d8d", "#4589ff", "#0f62fe"]
b_meta = ax1.bar(variants, meta_vals, width=0.48, color=c_bars)
ax1.set_ylabel("Inter-Triad Divergence (Meta-λ)")
ax1.set_title("A. 15-Qubit Chiral Phase Ablation")
ax1.set_ylim(0, 0.115)
for bar in b_meta:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0025, f"{bar.get_height():.4f}", ha="center", fontweight="bold")

# Panel B: 21-Qubit Corner-to-Corner Exact State Recovery vs Depth
depths = ["d=4\n(80 CZ)", "d=8\n(160 CZ)", "d=12\n(240 CZ)"]
ss_rec = [0.5713, 0.4622, 0.3354]
raw_rec = [0.5339, 0.3926, 0.3337]
xy4_rec = [0.5535, 0.3916, 0.3223]
xd = np.arange(len(depths))

ax2.plot(xd, ss_rec, marker="o", linewidth=2.2, color="#0f62fe", label="SS-QAOA (T = πφ/3)")
ax2.plot(xd, xy4_rec, marker="s", linewidth=1.8, linestyle="--", color="#6f6f6f", label="XY4 DD")
ax2.plot(xd, raw_rec, marker="^", linewidth=1.8, linestyle=":", color="#da1e28", label="Raw Execution")
ax2.set_ylabel("Exact 21-Qubit State Recovery")
ax2.set_title("B. 21-Qubit (7-Triad) Mirror Scaling")
ax2.set_xticks(xd)
ax2.set_xticklabels(depths)
ax2.set_ylim(0.25, 0.65)
ax2.legend(frameon=False, loc="upper right")

plt.tight_layout()
plt.savefig("figure2_scaling_and_ablation.png", dpi=300)
plt.close()
print("Saved figure1_grid_qaoa_benchmarks.png and figure2_scaling_and_ablation.png")
