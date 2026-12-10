"""Figures and the comparison table of Section 5 (from results/ of experiments.py).

Usage: python make_figures.py
Output: figures/*.pdf and the values of the comparison table (printed).
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import JUMPS, P_NOMINAL, run_sim

HERE = Path(__file__).parent
RES = HERE / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

COL = {"GABONST-K": "#257de0", "AC-proj": "#f47230", "GABONST-0": "#00b894"}
LS = {"GABONST-K": "-", "AC-proj": "--", "GABONST-0": "-."}
MK = {"GABONST-K": "o", "AC-proj": "s", "GABONST-0": "^"}
ORDER = ["GABONST-K", "AC-proj", "GABONST-0"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
    "axes.edgecolor": "#555555", "axes.labelcolor": "#222222",
    "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "legend.frameon": False, "lines.linewidth": 1.2,
})


def load_traces(tag="nominal"):
    z = np.load(RES / f"{tag}_traces.npz")
    return z, list(z["keys"])


def idx_of(keys, method, run=None):
    pre = f"{method}|" if run is None else f"{method}|{run}|{P_NOMINAL}"
    return [i for i, k in enumerate(keys) if k.startswith(pre)]


def fig_runs_gabonst_k():
    """Estimates a5 (a) and a6 (b) of GABONST-K in all 50 runs."""
    z, keys = load_traces()
    t = z["t"]
    idx = idx_of(keys, "GABONST-K")
    a = z[f"a56_{idx[0]}"]
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for c, lab in enumerate("ab"):
        for n, i in enumerate(idx):
            ax[c].plot(t, z[f"a56hat_{i}"][:, c], color=cmap(n / len(idx)), lw=0.6, alpha=0.8)
        ax[c].plot(t, a[:, c], color="#222222", lw=1.0, ls="--", label=f"true $a_{5 + c}$")
        ax[c].set_xlabel("$t$ [s]")
        ax[c].set_ylabel(rf"$\hat{{a}}_{5 + c}$")
        ax[c].set_xlim(0, 25)
        ax[c].legend(loc="lower right")
        ax[c].text(-0.16, 1.02, f"{lab})", transform=ax[c].transAxes)
    ax[1].yaxis.set_tick_params(labelleft=True)
    fig.tight_layout()
    fig.savefig(FIG / "a56_runs_gabonstK.pdf")
    plt.close(fig)


def fig_fitness():
    """Fitness J* of the best individual of GABONST-K in all 50 runs."""
    z, keys = load_traces()
    t = z["t"]
    J = np.stack([z[f"J_{i}"] for i in idx_of(keys, "GABONST-K")])
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 2.4))
    for n in range(J.shape[0]):
        ax.plot(t, J[n], color=cmap(n / J.shape[0]), lw=0.6, alpha=0.8)
    ax.plot(t, J.mean(axis=0), color="#222222", lw=1.0, ls="--", label="mean over runs")
    for tj in JUMPS[:-1]:
        ax.axvline(tj, color="#888888", lw=0.6, ls=":")
    ax.set_xlabel("$t$ [s]")
    ax.set_ylabel(r"$J^{*}$")
    ax.set_xlim(0, 25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fitness_runs_gabonstK.pdf")
    plt.close(fig)


def fig_estimates(run=0):
    """Estimate a5 (a) and filtered error s1 (b) of the three methods in one run."""
    z, keys = load_traces()
    t = z["t"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    true_drawn = False
    for m in ORDER:
        i = idx_of(keys, m, run)[0]
        ah, s, a = z[f"a56hat_{i}"], z[f"s_{i}"], z[f"a56_{i}"]
        if not true_drawn:
            ax[0].plot(t, a[:, 0], color="#222222", lw=1.0, ls=":", label="true $a_5$")
            true_drawn = True
        ax[0].plot(t, ah[:, 0], color=COL[m], ls=LS[m], label=m)
        ax[1].plot(t, s[:, 0], color=COL[m], ls=LS[m], label=m)
    ax[0].set_xlabel("$t$ [s]"); ax[0].set_ylabel(r"$\hat{a}_5$")
    ax[1].set_xlabel("$t$ [s]"); ax[1].set_ylabel(r"$s_1$ [rad/s]")
    ax[0].set_ylim(3.9, 6.0)
    for a_, lab in zip(ax, "ab"):
        a_.set_xlim(0, 25)
        a_.text(-0.16, 1.02, f"{lab})", transform=a_.transAxes)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "estimates_comparison.pdf")
    plt.close(fig)


def fig_sensitivity():
    """Mean RMSE of s (a) and std of the estimate (b) versus the adaptation gain P h."""
    summ = json.load(open(RES / "sweep_summary.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for m in ORDER:
        d = sorted([x for x in summ if x["method"] == m], key=lambda x: x["P"])
        P = [x["P"] for x in d]
        ax[0].errorbar(P, [x["rmse_s_mean"] for x in d], yerr=[x["rmse_s_std"] for x in d],
                       color=COL[m], ls=LS[m], marker=MK[m], ms=4, capsize=2, label=m)
        ax[1].plot(P, [x["std_par_mean"] for x in d], color=COL[m], ls=LS[m],
                   marker=MK[m], ms=4, label=m)
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xlabel(r"adaptation gain $Ph$")
    ax[1].set_yscale("log")
    ax[0].set_ylabel(r"mean RMSE of $\mathbf{s}$")
    ax[1].set_ylabel(r"std of $\hat{a}$ (constant $a$)")
    for a_, lab in zip(ax, "ab"):
        a_.text(-0.16, 1.02, f"{lab})", transform=a_.transAxes)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "gain_sensitivity.pdf")
    plt.close(fig)


def fig_best_run_signals():
    """Control signals and s for the GABONST-K run with the smallest RMSE of s (re-simulated)."""
    rows = [r for r in csv.DictReader(open(RES / "nominal.csv")) if r["method"] == "GABONST-K"]
    run = int(min(rows, key=lambda r: float(r["rmse_s"]))["run"])
    o = run_sim("GABONST-K", run, P_NOMINAL)
    t = o["t"]
    sig = [("u", r"$\mathbf{u}$ [Nm]"), ("uKs", r"$\mathbf{K}\mathbf{s}$ [Nm]"),
           ("us", r"$\mathbf{u}_s$ [Nm]"), ("s", r"$\mathbf{s}$ [rad/s]")]
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for a_, (k, lab), let in zip(ax.flat, sig, "abcd"):
        a_.plot(t, o[k][:, 0], color=COL["GABONST-K"], lw=0.8, label="wheel 1")
        a_.plot(t, o[k][:, 1], color=COL["AC-proj"], lw=0.8, ls="--", label="wheel 2")
        a_.set_ylabel(lab)
        a_.set_xlim(0, 25)
        a_.text(-0.16, 1.02, f"{let})", transform=a_.transAxes)
    ax[1, 0].set_ylim(-1, 1)
    for a_ in ax[1]:
        a_.set_xlabel("$t$ [s]")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "best_run_signals_gabonstK.pdf")
    plt.close(fig)
    return run, float(np.abs(o["s"]).max())


def table():
    """Values of the comparison table: mean (std) over 50 runs."""
    summ = {d["method"]: d for d in json.load(open(RES / "nominal_summary.json"))}
    print(f"{'Method':10s} {'RMSE_s':>16s} {'RMSE_a':>16s} {'sigma_a':>16s} {'t_est [ms]':>10s}")
    for m in ["GABONST-K", "GABONST-0", "AC-proj"]:
        d = summ[m]
        print(f"{m:10s}" + "".join(f" {d[k + '_mean']:8.3f} ({d[k + '_std']:.3f})"
                                    for k in ("rmse_s", "rmse_par", "std_par"))
              + f" {d['t_est_ms_mean']:10.3f}")


if __name__ == "__main__":
    table()
    fig_runs_gabonst_k()
    fig_fitness()
    fig_estimates()
    fig_sensitivity()
    run, smax = fig_best_run_signals()
    print(f"best GABONST-K run: {run}, max|s| = {smax:.3f}")
    print("figures written to", FIG)
