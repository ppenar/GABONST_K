"""Numerical experiments of Section 5.

Methods:
    GABONST-K  knowledge-based GABONST,
    GABONST-0  GABONST with constant parameters (no knowledge-based rules),
    AC-proj    explicit discrete adaptation law projected onto the parameter box.
All runs use encoder measurements (8000 counts per revolution).

Common random numbers: run r uses, for every method, the same initial
population (column r of data/initPop100.mat), the same GA random stream
(seed 10000 + r) and the same encoder phase (seed 20000 + r).

Usage:
    python experiments.py nominal   # 50 runs (r = 0..49), P h = 1.5   -> Table, Figs.
    python experiments.py sweep     # gain sweep, runs r = 50..69      -> gain_sensitivity
Results are written to results/. The rate-limited and normalised baselines of
Section 5.3 are in baselines.py.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io as sio

from gabonst_mrk import Params, GABONST, ACProj, simulate

HERE = Path(__file__).parent
RES = HERE / "results"
INIT = sio.loadmat(HERE / "data" / "initPop100.mat")["initGApop100"][:, 0, :]  # 16 x 100

ENC_CPR = 8000
JUMPS = [5.0, 8.0, 12.0, 15.0, 19.0]  # parameter changes; 19 s = end of the excited interval
EXC = (2.0, 19.0)                    # robot in motion, tanh(alpha_dot) != 0

METHODS = ["GABONST-K", "GABONST-0", "AC-proj"]
P_NOMINAL = 1.5
P_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]


def make_estimator(method: str, p: Params, r: int, P: float):
    rng = np.random.default_rng(10_000 + r)
    if method == "GABONST-K":
        p.P_GA = P
        return GABONST(p, INIT[:, r], rng, knowledge=True)
    if method == "GABONST-0":
        p.P_GA = P
        return GABONST(p, INIT[:, r], rng, knowledge=False)
    if method == "AC-proj":
        return ACProj(p, P)
    raise ValueError(method)


def run_sim(method: str, r: int, P: float) -> dict:
    p = Params(enc_cpr=ENC_CPR)
    return simulate(p, make_estimator(method, p, r, P), meas_rng=np.random.default_rng(20_000 + r))


def metrics(o: dict) -> dict:
    """Quality indicators of one run (mean over both wheels)."""
    t = o["t"]
    a, ah = o["a56"], o["a56hat"]
    err = ah - a
    m = {}
    m["rmse_s"] = float(np.sqrt(np.mean(np.sum(o["s"] ** 2, axis=1)) / 2))   # t in [0, 25] s
    m["max_s"] = float(np.abs(o["s"]).max())
    m["us_active"] = float(np.mean(np.any(o["us"] != 0, axis=1)))
    w = (t >= EXC[0]) & (t <= EXC[1])
    m["rmse_par"] = float(np.sqrt(np.mean(err[w] ** 2)))                      # t in [2, 19] s
    # std of the estimate in the last second before each parameter change and before t = 19 s
    sd = []
    for j1 in JUMPS[1:]:
        wi = (t >= j1 - 1.0) & (t < j1)
        sd.append(np.mean(np.std(ah[wi], axis=0)))
    m["std_par"] = float(np.mean(sd))
    m["t_est_ms"] = 1e3 * o["t_est_per_step"]
    return m


def run_one(args):
    method, r, P = args
    o = run_sim(method, r, P)
    m = metrics(o)
    m.update(method=method, run=r, P=P)
    sl = slice(None, None, 5)  # traces stored every 0.05 s
    trace = dict(a56hat=o["a56hat"][sl].astype(np.float32), s=o["s"][sl].astype(np.float32),
                 a56=o["a56"][sl].astype(np.float32), J=o["maxFit"][sl].astype(np.float32))
    return m, trace


def run_all(jobs, tag):
    RES.mkdir(exist_ok=True)
    with Pool(min(os.cpu_count() or 1, len(jobs))) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    rows = [m for m, _ in res]
    with open(RES / f"{tag}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(RES / f"{tag}_traces.npz",
                        keys=np.array([f"{m['method']}|{m['run']}|{m['P']}" for m in rows]),
                        **{f"{k}_{i}": tr[k] for i, (_, tr) in enumerate(res) for k in tr},
                        t=np.arange(0, 25.0001, 0.05))
    return rows


def summarize(rows, by=("method", "P")):
    g = defaultdict(list)
    for m in rows:
        g[tuple(m[k] for k in by)].append(m)
    keys = ["rmse_s", "rmse_par", "std_par", "max_s", "us_active", "t_est_ms"]
    out = []
    for kk, ms in sorted(g.items()):
        d = dict(zip(by, kk))
        d["n"] = len(ms)
        for k in keys:
            v = np.array([m[k] for m in ms], float)
            d[k + "_mean"] = float(v.mean())
            d[k + "_std"] = float(v.std())
        out.append(d)
    return out


def report(summ):
    for d in summ:
        print(f"{d['method']:10s} Ph={d['P']:7.2f}  RMSE_s={d['rmse_s_mean']:.4f} ({d['rmse_s_std']:.4f})  "
              f"RMSE_a={d['rmse_par_mean']:.4f} ({d['rmse_par_std']:.4f})  "
              f"std_a={d['std_par_mean']:.4f} ({d['std_par_std']:.4f})  "
              f"max|s|={d['max_s_mean']:.3f}  t_est={d['t_est_ms_mean']:.3f} ms")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "nominal":
        rows = run_all([(m, r, P_NOMINAL) for m in METHODS for r in range(50)], "nominal")
    elif what == "sweep":
        rows = run_all([(m, r, P) for m in METHODS for P in P_GRID for r in range(50, 70)], "sweep")
    else:
        sys.exit(__doc__)
    summ = summarize(rows)
    json.dump(summ, open(RES / f"{what}_summary.json", "w"), indent=1)
    report(summ)
