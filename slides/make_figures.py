import json
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("slides/figures", exist_ok=True)

with open("slides/results_data.json", "r") as f:
    data = json.load(f)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

NAVY = "#1B365D"
STEEL = "#2C5F8A"
CRIMSON = "#C0392B"
TEAL = "#16A085"

# 1. Q1: P(0, T) and f(0, T)
q1 = data["q1"]
T = np.array(q1["T"])
P_mc = np.array(q1["P_mc"])
P_ex = np.array(q1["P_exact"])
f_mc = np.array(q1["f_mc"])
f_ex = np.array(q1["f_exact"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

ax1.plot(T, P_ex, "-", color=NAVY, lw=2.0, label="Reference (RK4 + analytical var.)")
ax1.plot(T, P_mc, "o", color=CRIMSON, ms=5.0, mfc="none", mew=1.4, label="GPU Monte Carlo ($n=2^{18}$)")
ax1.set_title(r"Zero-Coupon Bond Price $P(0, T)$")
ax1.set_xlabel(r"Maturity $T$")
ax1.set_ylabel(r"$P(0, T)$")
ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

ax2.plot(T, f_ex * 100, "-", color=NAVY, lw=2.0, label="Reference")
ax2.plot(T, f_mc * 100, "o", color=STEEL, ms=5.0, mfc="none", mew=1.4, label="GPU Monte Carlo")
ax2.set_title(r"Instantaneous Forward Rate $f(0, T)$")
ax2.set_xlabel(r"Maturity $T$")
ax2.set_ylabel(r"$f(0, T)$ (\%)")
ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

plt.tight_layout()
plt.savefig("slides/figures/fig_q1_curves.pdf", bbox_inches="tight")
plt.close()

# 2. Q2.a: Recover theta(T)
q2a = data["q2a"]
theta_rec = np.array(q2a["theta_rec"])
theta_ex = np.array(q2a["theta_exact"])
Tu = np.array(q2a["Tu"])
theta_rec_u = np.array(q2a["theta_rec_u"])

fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(T, theta_ex * 100, "-", color=NAVY, lw=2.2, label=r"Exact $\theta(T)$ (eq. 7)")
ax.plot(Tu[1:-1], theta_rec_u[1:-1] * 100, "--", color=TEAL, lw=1.6, label=r"GPU kernel (unit test, $M_u=200$)")
ax.plot(T[1:-1], theta_rec[1:-1] * 100, "o", color=CRIMSON, ms=5.5, label=r"GPU kernel (MC input, $M=20$)")
ax.axvline(5.0, color="gray", ls=":", lw=1.1, label=r"Kink at $T = 5$")
ax.set_title(r"Piecewise Linear Recovery of $\theta(T)$ via Eq. (10)")
ax.set_xlabel(r"Maturity $T$")
ax.set_ylabel(r"$\theta(T)$ ($\times 10^{-2}$)")
ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

plt.tight_layout()
plt.savefig("slides/figures/fig_q2a_theta.pdf", bbox_inches="tight")
plt.close()

# 3. Q2.b: ZBC convergence vs number of paths n
q2b = data["q2b"]
n_arr = np.array(q2b["n"])
zbc_arr = np.array(q2b["zbc"])
ci_arr = np.array(q2b["ci"])

fig, ax = plt.subplots(figsize=(6.0, 3.7))
ax.errorbar(n_arr, zbc_arr, yerr=ci_arr, fmt="o-", color=NAVY, ecolor=CRIMSON,
            elinewidth=1.6, capsize=4, ms=6, lw=1.8, label=r"$\widehat{\mathrm{ZBC}}(5, 10, e^{-0.1}) \pm 95\%$ CI")
ax.axhline(zbc_arr[-1], color=STEEL, ls="--", lw=1.2, alpha=0.8, label=f"Converged value ({zbc_arr[-1]:.6f})")
ax.set_xscale("log", base=2)
ax.set_xticks(n_arr)
ax.set_xticklabels([r"$2^{12}$", r"$2^{14}$", r"$2^{16}$", r"$2^{18}$"])
ax.set_title(r"Monte Carlo Convergence of $\mathrm{ZBC}(5, 10, e^{-0.1})$")
ax.set_xlabel(r"Number of Monte Carlo Paths $n$")
ax.set_ylabel(r"Option Price $\mathrm{ZBC}$")
ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

plt.tight_layout()
plt.savefig("slides/figures/fig_q2b_convergence.pdf", bbox_inches="tight")
plt.close()

# 4. Q3: Pathwise MC sensitivity vs finite differences
q3 = data["q3"]
sens_mc = q3["sens_mc"]
sens_ci = q3["sens_ci"]
eps_arr = np.array(q3["eps"])
fd_arr = np.array(q3["fd"])

fig, ax = plt.subplots(figsize=(6.0, 3.7))
ax.axhspan(sens_mc - sens_ci, sens_mc + sens_ci, color=STEEL, alpha=0.18, label=r"MC Pathwise 95% CI")
ax.axhline(sens_mc, color=NAVY, lw=2.0, label=f"MC Pathwise ({sens_mc:.6f})")
ax.plot(eps_arr, fd_arr, "s-", color=CRIMSON, ms=6, lw=1.6, label=r"Central Finite Diff. ($\sigma \pm \varepsilon$)")
ax.set_xscale("log")
ax.set_title(r"Sensitivity $\partial_\sigma \mathrm{ZBC}(5, 10, e^{-0.1})$ at $\sigma = 0.1$")
ax.set_xlabel(r"Step Size $\varepsilon$ (log scale)")
ax.set_ylabel(r"$\partial_\sigma \mathrm{ZBC}$")
ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")

plt.tight_layout()
plt.savefig("slides/figures/fig_q3_sensitivity.pdf", bbox_inches="tight")
plt.close()

print("Generated 4 figures successfully.")
