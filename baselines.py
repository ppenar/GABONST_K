"""Section 5.3: effective step of GABONST-K and rate-limited / normalised baselines.

Stages:
    step      GABONST-K (runs 50..69, P h in {0.2, 1.5, 10, 1000}) with the estimate
              recorded at every sampling instant: effective step (Table "Effective
              step") and the limits Delta_max of AC-sat and AC-sat-s (results/deltas.json).
    sweep     AC-sat, AC-sat-s, AC-nlms, AC-ng on the gain grid of experiments.py,
              runs 50..69 (the same runs as the gain sweep of experiments.py).
    nominal   the same methods at the nominal gain P h = gamma = mu = 1.5, runs 0..49
              (the same runs as the comparison table of experiments.py).
    stab      AC-proj on a dense grid P h in [2, 8], runs 50..69 (stability limit of the
              explicit law).

Usage:
    python baselines.py all          # all stages in the order above
    python baselines.py <stage>      # one stage; sweep/nominal need results/deltas.json

The limits Delta_max are determined from the GABONST-K runs 50..69 (stage step)
before any baseline is simulated, i.e. they are not tuned to the tracking results.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import experiments as E
from gabonst_mrk import Params, ACSat, ACNorm, simulate

RES = E.RES
RUNS_SWEEP = range(50, 70)
RUNS_NOM = range(50)
P_STEP = [0.2, 1.5, 10.0, 1000.0]
P_STAB = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0]
TOL = 0.05                    # "chase" phase: |a_k - a_hat_{k-1}| > TOL * a_k
BASELINES = ["AC-sat", "AC-sat-s", "AC-nlms", "AC-ng"]


# ----------------------------------------------------------------------------
# Running the simulations
# ----------------------------------------------------------------------------
def make(method: str, p: Params, r: int, P: float, deltas: dict | None):
    if method == "AC-sat":
        return ACSat(p, P, deltas["vbar"])
    if method == "AC-sat-s":
        return ACSat(p, P, deltas["vbar_hi"], deltas["vbar_lo"])
    if method == "AC-nlms":
        return ACNorm(p, "nlms", P)
    if method == "AC-ng":
        return ACNorm(p, "ng", P, vbar=deltas["vbar"])
    return E.make_estimator(method, p, r, P)       # GABONST-K, GABONST-0, AC-proj


def run_one(args):
    method, r, P, deltas, full = args
    p = Params(enc_cpr=E.ENC_CPR)
    est = make(method, p, r, P, deltas)
    o = simulate(p, est, meas_rng=np.random.default_rng(20_000 + r))
    m = E.metrics(o)
    m.update(method=method, run=r, P=P)
    if isinstance(est, ACSat):
        m["sat_frac"] = est.n_sat / est.n          # fraction of saturated updates
    tr = dict(t=o["t"], ah=o["a56hat"][:, 0], a=o["a56"][:, 0], s_meas=o["s_meas"]) if full else None
    return m, tr


def pool_map(jobs):
    with Pool(min(os.cpu_count() or 1, len(jobs))) as pool:
        return pool.map(run_one, jobs, chunksize=1)


def save(rows, tag):
    """results/<tag>.csv (one row per run) and results/<tag>_summary.json."""
    RES.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(k for m in rows for k in m))
    with open(RES / f"{tag}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    summ = E.summarize(rows)
    for d in summ:
        v = [m["sat_frac"] for m in rows if m["method"] == d["method"] and m["P"] == d["P"] and "sat_frac" in m]
        if v:
            d["sat_frac_mean"] = float(np.mean(v))
    json.dump(summ, open(RES / f"{tag}_summary.json", "w"), indent=1)
    E.report(summ)
    return summ


# ----------------------------------------------------------------------------
# Effective step of GABONST-K
# ----------------------------------------------------------------------------
def step_stats(tr):
    """Steps of the estimate and their progress towards the true value.

    chase: the robot moves (t in [2, 19] s) and |a_k - a_hat_{k-1}| > TOL a_k;
    hi:    ||s|| > 0.1 (measured s seen by the GA at step k).
    """
    t, ah, a, s = tr["t"], tr["ah"], tr["a"], tr["s_meas"]
    da = np.diff(ah)                         # a_hat_k - a_hat_{k-1}
    tk = t[1:]
    err_prev = a[1:] - ah[:-1]               # a_k - a_hat_{k-1}
    move = (tk >= E.EXC[0]) & (tk <= E.EXC[1])
    chase = (np.abs(err_prev) > TOL * a[1:]) & move
    hi = np.linalg.norm(s[1:], axis=1) > 0.1
    prog = np.sign(err_prev) * da            # progress towards the true value
    return da, prog, chase, hi


def step():
    jobs = [("GABONST-K", r, P, None, True) for P in P_STEP for r in RUNS_SWEEP]
    res = pool_map(jobs)
    acc = {P: dict(abs=[], prog=[], prog_hi=[], prog_lo=[]) for P in P_STEP}
    for m, tr in res:
        da, prog, c, hi = step_stats(tr)
        a_ = acc[m["P"]]
        a_["abs"].append(np.abs(da[c]))
        a_["prog"].append(prog[c])
        a_["prog_hi"].append(prog[c & hi])
        a_["prog_lo"].append(prog[c & ~hi])
    table = {}
    for P, a_ in acc.items():
        x = {k: np.concatenate(v) for k, v in a_.items()}
        table[str(P)] = dict(median_abs_step=float(np.median(x["abs"])),
                             vbar=float(x["prog"].mean()),
                             vbar_hi=float(x["prog_hi"].mean()) if x["prog_hi"].size else float("nan"),
                             vbar_lo=float(x["prog_lo"].mean()) if x["prog_lo"].size else float("nan"),
                             n_chase_steps=int(x["prog"].size))
    json.dump(dict(table=table, metrics=[m for m, _ in res]), open(RES / "step.json", "w"), indent=1)
    d = table[str(E.P_NOMINAL)]
    deltas = dict(vbar=d["vbar"], vbar_hi=d["vbar_hi"], vbar_lo=d["vbar_lo"])
    json.dump(deltas, open(RES / "deltas.json", "w"), indent=1)
    print(f"{'Ph':>7s} {'median|da|':>11s} {'vbar':>8s} {'vbar,hi':>8s} {'vbar,lo':>8s}")
    for P, d in table.items():
        print(f"{float(P):7.1f} {d['median_abs_step']:11.4f} {d['vbar']:8.4f} {d['vbar_hi']:8.4f} {d['vbar_lo']:8.4f}")
    print("Delta_max:", deltas)
    return deltas


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("all", "step", "sweep", "nominal", "stab"):
        sys.exit(__doc__)
    if what in ("all", "step"):
        step()
    if what in ("all", "sweep", "nominal"):
        D = json.load(open(RES / "deltas.json"))
    if what in ("all", "sweep"):
        save([m for m, _ in pool_map([(mth, r, P, D, False) for mth in BASELINES
                                      for P in E.P_GRID for r in RUNS_SWEEP])], "baselines_sweep")
    if what in ("all", "nominal"):
        save([m for m, _ in pool_map([(mth, r, E.P_NOMINAL, D, False) for mth in BASELINES
                                      for r in RUNS_NOM])], "baselines_nominal")
    if what in ("all", "stab"):
        save([m for m, _ in pool_map([("AC-proj", r, P, None, False) for P in P_STAB
                                      for r in RUNS_SWEEP])], "stab")
