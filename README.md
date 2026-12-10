# GABONST: knowledge-based genetic algorithm in adaptive control of a wheeled robot

Python code and data for the numerical experiments of

> P. Penar, P. Gierlak, *A Genetic Algorithm Incorporating Knowledge and Natural Selection
> Theory In Adaptive Control of a Wheeled Robot*, AI (MDPI), 2026 (under review).

The code simulates adaptive tracking control of a two-wheeled mobile robot along a Lame
curve. The motion-resistance parameters $a_5 = a_6$ change stepwise during the motion and
are estimated on-line by one of three methods:

| Method      | Description |
|-------------|-------------|
| `GABONST-K` | genetic algorithm based on natural selection theory, with knowledge-based rules that adjust the selection, crossover and mutation parameters to the filtered tracking error $\mathbf{s}$ |
| `GABONST-0` | the same algorithm with constant parameters (no knowledge-based rules) |
| `AC-proj`   | conventional adaptive control: explicit discrete adaptation law, projected onto the parameter box |

All runs use simulated incremental encoders (8000 counts per revolution).

## Repository contents

```
gabonst_mrk.py      model: trajectory, controller, robot, encoder, GABONST, AC-proj, simulate()
experiments.py      50-run comparison (nominal) and adaptation-gain sweep (sweep)
make_figures.py     figures of Section 5 and the values of the comparison table
data/initPopMRK100.mat  initial GA populations (16 individuals x 100 runs)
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
python experiments.py nominal   # 3 methods x 50 runs, P h = 1.5   (~12 s on 24 cores)
python experiments.py sweep     # 3 methods x 15 gains x 20 runs   (~70 s on 24 cores)
python make_figures.py          # figures/*.pdf and the table values
```

One simulation (25 s of robot motion, $h = 0.01$ s) takes about 2 s on one core; the
experiments run in parallel on all available cores.

| Output | Paper |
|--------|-------|
| `figures/a56_runs_gabonstK.pdf`        | estimates of $a_5$, $a_6$ by GABONST-K in 50 runs |
| `figures/fitness_runs_gabonstK.pdf`    | fitness $J^*$ of the best individual in 50 runs |
| `figures/estimates_comparison.pdf`     | estimate $\hat a_5$ and error $s_1$ of the three methods (run 0) |
| `figures/gain_sensitivity.pdf`         | RMSE of $\mathbf{s}$ and std of $\hat a$ versus the adaptation gain $Ph$ |
| `figures/best_run_signals_gabonstK.pdf` | control signals of the best GABONST-K run |
| table printed by `make_figures.py`     | comparison of the adaptation methods (mean and std over 50 runs) |

Expected table (mean over 50 runs, std in brackets):

| Method    | RMSE of $s$   | RMSE of $\tilde a$ | $\sigma_{\hat a}$ | $t_{est}$ [ms] |
|-----------|---------------|--------------------|-------------------|----------------|
| GABONST-K | 0.042 (0.003) | 0.159 (0.011)      | 0.011 (0.002)     | ≈0.5–0.6       |
| GABONST-0 | 0.112 (0.007) | 0.413 (0.024)      | 0.024 (0.001)     | ≈0.5–0.6       |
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
`data/initPopMRK100.mat`), the same random stream of the genetic algorithm
(`numpy.random.default_rng(10000 + r)`) and the same encoder phase
(`default_rng(20000 + r)`). Differences between the methods are therefore not caused by
different random draws. The nominal comparison uses runs 0–49 and the gain sweep runs 50–69.

## Using the model

```python
import numpy as np
from gabonst_mrk import Params, GABONST, ACProj, simulate

p = Params(enc_cpr=8000)                     # enc_cpr=None -> ideal measurements
init = np.full(p.n_ind, p.a56) + np.random.default_rng(0).uniform(-2, 2, p.n_ind)
est = GABONST(p, init, np.random.default_rng(1), knowledge=True)
out = simulate(p, est, meas_rng=np.random.default_rng(2))
print(out["a56hat"][-1], np.sqrt(np.mean(out["s"] ** 2)))
```

All model, controller and GABONST parameters (including the thresholds and values of the
knowledge-based rules) are fields of `Params`.

## Relation to the MATLAB/Simulink model

The original experiments were carried out in MATLAB/Simulink. This Python implementation
reproduces that model (fixed-step RK4, zero-order hold of the estimate, backward-difference
desired acceleration). It was verified against the Simulink model: the continuous part of
the closed loop agrees to about $3\cdot10^{-14}$, and with identical random numbers the
genetic algorithm produces bit-identical populations over the first 113 steps. After that,
the runs diverge because of ties in the fitness threshold decided by the last bit of
floating-point results. For this reason, the paper compares statistics over many runs
rather than single runs.

## Use of generative AI

The Python implementation (port of the Simulink model, experiment and plotting scripts) was
developed with the assistance of Claude Code (Anthropic, model Claude Opus 5.5). The authors
verified the code against the original Simulink model and take full responsibility for it.

## Citation

If you use this code, please cite the paper above (the full reference will be added after
publication).

## License

MIT, see [LICENSE](LICENSE).
