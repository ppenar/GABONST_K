# GABONST: knowledge-based genetic algorithm in adaptive control of a wheeled robot

Python code and data for the numerical experiments of

> P. Penar, P. Gierlak, *A Genetic Algorithm Incorporating Knowledge and Natural Selection
> Theory In Adaptive Control of a Wheeled Robot*, AI (MDPI), 2026 (under review).

The code simulates adaptive tracking control of a two-wheeled mobile robot along a Lame
curve. The motion-resistance parameters $a_5 = a_6$ change stepwise during the motion and
are estimated on-line. The compared adaptation methods are:

| Method      | Description | Section |
|-------------|-------------|---------|
| `GABONST-K` | genetic algorithm based on natural selection theory, with knowledge-based rules that adjust the selection, crossover and mutation parameters to the filtered tracking error $\mathbf{s}$ | 5.1–5.3 |
| `GABONST-0` | the same algorithm with constant parameters (no knowledge-based rules) | 5.1–5.3 |
| `AC-proj`   | conventional adaptive control: explicit discrete adaptation law, projected onto the admissible set $\mathcal{A}$ | 5.1–5.3 |
| `AC-sat`    | explicit law with the increment saturated at a constant $\Delta_{\max}$ equal to the effective step of GABONST-K | 5.3 |
| `AC-sat-s`  | as `AC-sat`, with $\Delta_{\max}$ depending on $\Vert\mathbf{s}\Vert$ (threshold 0.1, as in the knowledge-based rules) | 5.3 |
| `AC-nlms`   | regressor-normalised explicit law, gain $\gamma$ | 5.3 |
| `AC-ng`     | gradient-normalised explicit law, dimensionless gain $\mu$ | 5.3 |

GABONST estimates one common value $\hat a_5 = \hat a_6$, so `AC-sat`, `AC-sat-s`,
`AC-nlms` and `AC-ng` are subject to the same constraint. All runs use simulated
incremental encoders (8000 counts per revolution).

## Repository contents

```
gabonst_mrk.py      model: trajectory, controller, robot, encoder, GABONST and the explicit
                    laws (AC-proj, AC-sat, AC-sat-s, AC-nlms, AC-ng), simulate()
experiments.py      GABONST-K, GABONST-0, AC-proj: 50-run comparison (nominal)
                    and adaptation-gain sweep (sweep)
baselines.py        Section 5.3: effective step of GABONST-K, rate-limited and normalised
                    laws, stability range of the explicit law
make_figures.py     figures of Section 5 and the values of its tables
data/initPop100.mat initial GA populations (16 individuals x 100 runs)
results/            results used in the paper (CSV, JSON summaries, time histories in NPZ)
figures/            figures of Section 5 (PDF)
```

## Installation

Tested with Python 3.12 on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
python experiments.py nominal   # 3 methods x 50 runs, P h = 1.5               (~12 s on 24 cores)
python experiments.py sweep     # 3 methods x 15 gains x 20 runs               (~70 s on 24 cores)
python baselines.py all         # effective step, 4 baselines, stability range (~70 s on 24 cores)
python make_figures.py          # figures/*.pdf and the table values
```

`baselines.py` can also be run stage by stage (`step`, `sweep`, `nominal`, `stab`); the
`step` stage must come first, because it writes the limits $\Delta_{\max}$ used by the
other stages to `results/deltas.json`. These limits are determined from the GABONST-K runs
50–69 before any baseline is simulated, so they are not tuned to the tracking results.

One simulation (25 s of robot motion, $h = 0.01$ s) takes about 2 s on one core; the
experiments run in parallel on all available cores.

| Output | Paper |
|--------|-------|
| `figures/a56_runs_gabonstK.pdf`         | estimates of $a_5$, $a_6$ by GABONST-K in 50 runs |
| `figures/fitness_runs_gabonstK.pdf`     | fitness $J^*$ of the best individual in 50 runs |
| `figures/estimates_comparison.pdf`      | estimate $\hat a_5$ and error $s_1$ of GABONST-K, GABONST-0 and AC-proj (run 0) |
| `figures/best_run_signals_gabonstK.pdf` | control signals of the best GABONST-K run |
| `figures/gain_sensitivity.pdf`          | RMSE of $\mathbf{s}$ and std of $\hat a$ versus the adaptation gain $\mathbf{P}h$ |
| tables printed by `make_figures.py`     | comparison of the adaptation methods; effective step of GABONST-K; comparison with the rate-limited and normalised laws; stability range of AC-proj |

| File in `results/` | Written by | Content |
|--------------------|------------|---------|
| `nominal*`           | `experiments.py nominal` | runs 0–49, $\mathbf{P}h = 1.5$ |
| `sweep*`             | `experiments.py sweep`   | runs 50–69, $\mathbf{P}h \in [0.05, 1000]$ |
| `step.json`, `deltas.json` | `baselines.py step` | effective step of GABONST-K, $\Delta_{\max}$ |
| `baselines_sweep*`   | `baselines.py sweep`     | AC-sat, AC-sat-s, AC-nlms, AC-ng, runs 50–69, gain grid as above |
| `baselines_nominal*` | `baselines.py nominal`   | the same methods, runs 0–49, $\mathbf{P}h = \gamma = \mu = 1.5$ |
| `stab*`              | `baselines.py stab`      | AC-proj, runs 50–69, $\mathbf{P}h \in [2, 8]$ |

### Expected values

Comparison of the adaptation methods (mean over 50 runs, std in brackets where it is not
negligible):

| Method    | RMSE of $s$   | RMSE of $\tilde a$ | $\sigma_{\hat a}$ | $t_{est}$ [ms] |
|-----------|---------------|--------------------|-------------------|----------------|
| GABONST-K | 0.040 (0.004) | 0.153 (0.016)      | 0.010 (0.002)     | ≈0.5–0.6       |
| GABONST-0 | 0.112 (0.006) | 0.412 (0.020)      | 0.027 (0.012)     | ≈0.5–0.6       |
| AC-proj   | 0.015         | 0.086              | 0.050             | ≈0.007         |

Effective step of the GABONST-K estimate per sampling period $h$ (runs 50–69):

| $\mathbf{P}h$ | median $\vert\hat a_k - \hat a_{k-1}\vert$ | $\bar v$ | $\bar v$, $\Vert\mathbf{s}\Vert > 0.1$ | $\bar v$, $\Vert\mathbf{s}\Vert \le 0.1$ |
|------|--------|--------|--------|--------|
| 0.2  | 0.0159 | 0.0157 | 0.0184 | 0.0019 |
| 1.5  | 0.0146 | 0.0189 | 0.0238 | 0.0021 |
| 10   | 0.0150 | 0.0347 | 0.0394 | 0.0198 |
| 1000 | 0.0140 | 0.0890 | 0.0677 | 0.1356 |

$\bar v$ is the mean progress of the estimate towards the true value,
$\operatorname{sign}(a_k - \hat a_{k-1})(\hat a_k - \hat a_{k-1})$, over the steps in which
the robot moves and $\vert a_k - \hat a_{k-1}\vert > 0.05\,a_k$. AC-sat uses
$\Delta_{\max} = \bar v = 0.0189$; AC-sat-s uses 0.0238 for $\Vert\mathbf{s}\Vert > 0.1$
and 0.0021 otherwise.

Comparison with the rate-limited and normalised laws at the nominal gain
($\mathbf{P}h = \gamma = \mu = 1.5$, runs 0–49):

| Method    | RMSE of $s$   | RMSE of $\tilde a$ | $\sigma_{\hat a}$ | $t_{est}$ [ms] |
|-----------|---------------|--------------------|-------------------|----------------|
| GABONST-K | 0.040 (0.004) | 0.153 (0.016)      | 0.010 (0.002)     | ≈0.5–0.6       |
| AC-sat    | 0.041 (0.001) | 0.158 (0.003)      | 0.032 (0.002)     | ≈0.02          |
| AC-sat-s  | 0.038         | 0.146 (0.001)      | 0.011 (0.002)     | ≈0.02          |
| AC-nlms   | 0.019         | 0.084              | 0.023             | ≈0.02          |
| AC-ng     | 0.041         | 0.156              | 0.012             | ≈0.02          |
| AC-proj   | 0.015         | 0.086              | 0.050             | ≈0.007         |

The simulations are deterministic: with the same library versions the results agree with
the files in `results/` exactly. Only the computation time $t_{est}$ depends on the machine.

### Indicators

* RMSE of $\mathbf{s}$: filtered tracking error over $t \in [0, 25]$ s;
* RMSE of $\tilde a = \hat a - a$: over $t \in [2, 19]$ s, i.e. while the robot moves
  (the parameters are not identifiable when the wheels do not rotate);
* $\sigma_{\hat a}$: standard deviation of $\hat a$ in the last second before each parameter
  change and before $t = 19$ s (intervals of constant parameters), averaged;
* $t_{est}$: mean computation time of one estimator update (one core).

All indicators are averaged over both wheels.

### Common random numbers

Run `r` uses, for every method, the same initial population (column `r` of
`data/initPop100.mat`), the same random stream of the genetic algorithm
(`numpy.random.default_rng(10000 + r)`) and the same encoder phase
(`default_rng(20000 + r)`). Differences between the methods are therefore not caused by
different random draws. The comparisons at the nominal gain use runs 0–49; the gain sweeps,
the effective step and the stability range use the disjoint runs 50–69.

## Using the model

```python
import numpy as np
from gabonst_mrk import Params, GABONST, ACProj, ACSat, ACNorm, simulate

p = Params(enc_cpr=8000)                     # enc_cpr=None -> ideal measurements
init = p.clip_lo + (p.clip_hi - p.clip_lo) * np.random.default_rng(0).random(p.n_ind)
est = GABONST(p, init, np.random.default_rng(1), knowledge=True)
out = simulate(p, est, meas_rng=np.random.default_rng(2))
print(out["a56hat"][-1], np.sqrt(np.mean(out["s"] ** 2)))

# baselines: ACProj(p, P), ACSat(p, P, d_max), ACSat(p, P, d_hi, d_lo),
#            ACNorm(p, "nlms", gamma), ACNorm(p, "ng", mu, vbar=d_max)
```

All model, controller and GABONST parameters (including the thresholds and values of the
knowledge-based rules) are fields of `Params`. The admissible set is
$\mathcal{A} = [2.3001, 6.3001]^2$ (`Params.clip_lo`, `Params.clip_hi`): it bounds the
initial population, the clipping of the individuals and the projection of the explicit
laws, and new individuals of GABONST (step 4(b)(iv)(B) of the procedure) are drawn
uniformly from it.

## Use of generative AI

The Python implementation (simulation model, experiment and plotting scripts) was
developed with the assistance of Claude Code (Anthropic, model Claude Opus 5.5). The authors
verified the code and take full responsibility for it.

## Citation

If you use this code, please cite the paper above (the full reference will be added after
publication).

## License

MIT, see [LICENSE](LICENSE).
