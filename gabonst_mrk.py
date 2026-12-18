"""Adaptive tracking control of a two-wheeled mobile robot with parameter
estimation by the knowledge-based genetic algorithm GABONST.

Simulation model used in Section 5 ("Numerical experiments") of
P. Penar, P. Gierlak, "A Genetic Algorithm Incorporating Knowledge and Natural
Selection Theory In Adaptive Control of a Wheeled Robot".

The model is a Python implementation of the authors' MATLAB/Simulink model:

* fixed-step RK4 (ode4) with step h; the desired trajectory, the controller and
  the robot are continuous-time and are also evaluated at the intermediate RK4
  stages;
* the desired wheel accelerations are obtained by a backward difference over
  the last major step (as in the Simulink Derivative block);
* the estimator (GABONST or one of the explicit adaptation laws) runs once per step h
  and its estimate is held constant over the step (zero-order hold);
* GABONST performs ``n_iter`` = 3 iterations per step; the estimate is the best
  individual of the population evaluated in the last iteration;
* only the motion-resistance parameters a5 = a6 are estimated; the other
  parameters of the dynamic model are known;
* optionally, the controller and the estimator use wheel angles measured by
  incremental encoders (``Params.enc_cpr``), with wheel velocities obtained by
  a backward difference.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    # geometry and desired trajectory (Lame curve)
    l1: float = 0.163
    l3: float = 0.2
    r: float = 0.0825
    tk: float = 25.0       # simulation time [s]
    h: float = 0.01        # sampling period [s]
    b1: float = 3.0        # velocity profile v_A(t): start of motion
    b2: float = 18.0       # velocity profile v_A(t): end of motion
    vStar: float = 0.4
    c: float = 4.0
    a_L: float = 2.0
    b_L: float = 1.0
    L: int = 5
    xH0: float = 3.0
    yH0: float = 3.16
    # dynamic model of the robot
    a1: float = 0.0691
    a2: float = 0.0511
    a3: float = 0.0291
    a4: float = 0.0014
    a56: float = 4.3001    # nominal value of a5 = a6
    cF: float = 1.0
    percent: float = 30.0  # size of the step changes of a5, a6 [%]
    # controller
    lam: float = 2.0       # Lambda
    K: float = 3.0
    Theta: float = 1.1     # threshold of the supervisory control
    F: float = 6.0         # bound F_bar
    eta: float = 0.3
    # GABONST
    Q_GA: float = 12.0
    c_GA: float = 0.7
    P_GA: float = 1.5      # adaptation gain P*h
    n_ind: int = 16
    k_best: int = 8
    n_iter: int = 3
    clip_lo: float = 4.3001 - 2
    clip_hi: float = 4.3001 + 2
    # knowledge-based rules (Table of GABONST parameters in the paper)
    s_thr: float = 0.1
    eta_cross_hi: float = 140.0
    eta_cross_lo: float = 4.0
    sigma1_hi: float = 0.05
    sigma1_lo: float = 0.01
    pm1_hi: float = 0.4
    pm1_lo: float = 0.2
    sigma2_hi: float = 0.65
    sigma2_lo: float = 0.1
    pm2_hi: float = 0.6
    pm2_lo: float = 0.2
    # measurement: None = ideal; otherwise encoder counts per revolution
    enc_cpr: int | None = None

    @property
    def M(self):
        a1, a2, a3 = self.a1, self.a2, self.a3
        return np.array([[a1 + a2 + a3, a1 - a2], [a1 - a2, a1 + a2 + a3]])


# ----------------------------------------------------------------------------
# Desired trajectory and true parameters
# ----------------------------------------------------------------------------
def v_A(p: Params, t: float) -> float:
    """Desired velocity of point A (smooth start and stop)."""
    return p.vStar * (1.0 / (1.0 + np.exp(-p.c * (t - p.b1))) - 1.0 / (1.0 + np.exp(-p.c * (t - p.b2))))


def lame_rhs(p: Params, xH, yH, beta, vA):
    """Right-hand side of the desired motion along the Lame curve:
    returns dx_H/dt, dy_H/dt, dbeta/dt and the desired wheel velocities."""
    L2 = 2 * p.L
    X = (xH / p.a_L) ** L2
    Yb = (yH / p.b_L) ** L2
    den = xH * np.cos(beta) * Yb - yH * np.sin(beta) * X
    xHp = (vA * xH * Yb) / den
    yHp = -(vA * yH * X) / den
    num = vA * yH * np.cos(beta) * X + vA * xH * np.sin(beta) * Yb
    betap = -num / (p.l3 * den)
    corr = (vA * (p.l1 * yH * np.cos(beta) * X + p.l1 * xH * np.sin(beta) * Yb)) / (p.l3 * p.r * den)
    a1p = vA / p.r - corr
    a2p = vA / p.r + corr
    return xHp, yHp, betap, np.array([a1p, a2p])


def a56_true(p: Params, t: float) -> np.ndarray:
    """True motion-resistance parameters a5 = a6 (piecewise constant)."""
    a, pc = p.a56, p.percent
    v = a
    if 5 < t < 8:
        v = a + (pc / 100) * a
    if 8 <= t < 12:
        v = a + ((pc / 1.5) / 100) * a
    if 12 <= t < 15:
        v = a + ((pc / 1.2) / 100) * a
    if t >= 15:
        v = a + ((pc / 2) / 100) * a
    return np.array([v, v])


# ----------------------------------------------------------------------------
# Closed loop (continuous part)
# ----------------------------------------------------------------------------
# state: [xH, yH, beta_d, qd1, qd2, q1, q2, qp1, qp2]
def _signals(p: Params, t, x, deriv_mem, a_hat, meas=None):
    """All algebraic signals at time t for state x. The controller and the
    estimator see the measurement (q, qp); the robot uses the true state."""
    xH, yH, bet = x[0], x[1], x[2]
    qd, q_true, qp_true = x[3:5], x[5:7], x[7:9]
    if meas is None:
        q, qp = q_true, qp_true
    else:
        q, qp = meas.quant(q_true), meas.qp_held
    vA = v_A(p, t)
    xHp, yHp, betap, qpd = lame_rhs(p, xH, yH, bet, vA)
    # desired acceleration: backward difference over the last major step
    t_last, u_last = deriv_mem
    qppd = np.zeros(2) if t_last is None or t == t_last else (qpd - u_last) / (t - t_last)
    lam = p.lam
    e = qd - q
    ep = qpd - qp
    s = ep + lam * e
    # adaptive control term: Y_c (known part) + W * a_hat
    v = qpd + lam * e
    vp = qppd + lam * ep
    a1, a2, a3, a4 = p.a1, p.a2, p.a3, p.a4
    Yc1 = (vp[0] + vp[1]) * a1 + (vp[0] - vp[1]) * a2 + vp[0] * a3 + 2 * (qp[1] - qp[0]) * v[1] * a4
    Yc2 = (vp[0] + vp[1]) * a1 + (-vp[0] + vp[1]) * a2 + vp[1] * a3 - 2 * (qp[1] - qp[0]) * v[0] * a4
    W = np.tanh(p.cF * qp)
    uGA = np.array([Yc1, Yc2]) + W * a_hat
    # supervisory control
    us = np.zeros(2)
    for i in range(2):
        if not abs(s[i]) < p.Theta:
            us[i] = (p.F + abs(uGA[i]) + p.eta) * np.sign(s[i])
    u = uGA + p.K * s + us
    # robot dynamics
    a56 = a56_true(p, t)
    d = qp_true[1] - qp_true[0]
    C = np.array([[0.0, 2 * p.a4 * d], [-2 * p.a4 * d, 0.0]])
    Fv = a56 * np.tanh(p.cF * qp_true)
    qpp = np.linalg.solve(p.M, np.eye(2)) @ (u - C @ qp_true - Fv)
    dx = np.concatenate(([xHp, yHp, betap], qpd, qp_true, qpp))
    e_true = qd - q_true
    s_true = (qpd - qp_true) + lam * e_true
    sig = dict(qd=qd.copy(), qpd=qpd, qppd=qppd, q=q_true.copy(), qp=qp_true.copy(), e=e_true,
               ep=ep, s=s_true, s_meas=s, qp_meas=np.array(qp, float),
               uGA=uGA, uKs=p.K * s, us=us, u=u, a56=a56)
    return dx, sig


# ----------------------------------------------------------------------------
# GABONST
# ----------------------------------------------------------------------------
def matlab_quantile(x: np.ndarray, pq: float) -> float:
    """Quantile with the same definition (and floating-point order of
    operations) as MATLAB's quantile() in generated code."""
    xs = np.sort(x)
    nj = len(xs)
    p100 = 100.0 * pq
    r = (p100 / 100.0) * float(nj)
    i = int(np.floor(r + 0.5))
    if i < 1:
        return xs[0]
    if i >= nj:
        return xs[nj - 1]
    r = r - i
    return (0.5 - r) * xs[i - 1] + (0.5 + r) * xs[i]


class GABONST:
    """Genetic algorithm based on natural selection theory.

    ``knowledge=True``  -> GABONST-K: the operator parameters depend on the
    filtered tracking error s (knowledge-based rules).
    ``knowledge=False`` -> GABONST-0: constant parameters (the values of the
    rules for small errors, ||s|| <= s_thr) and p_best = 0.8.
    """

    def __init__(self, p: Params, init_pop_col: np.ndarray, rng: np.random.Generator, knowledge: bool = True):
        self.p, self.rng, self.use_knowledge = p, rng, knowledge
        self.pop = np.zeros((p.n_ind, 3))   # columns: a5, a6, fitness
        self.pop[:, 0] = init_pop_col
        self.pop[:, 1] = init_pop_col

    def knowledge(self, s):
        p = self.p
        if not self.use_knowledge:
            return dict(pbest=0.8, etaCross=p.eta_cross_hi, sigma1=p.sigma1_lo, pm1=p.pm1_lo,
                        sigma2=p.sigma2_lo, pm2=p.pm2_lo)
        ns = float(np.linalg.norm(s))
        hi = ns > p.s_thr
        return dict(
            pbest=0.8 - 0.1 * ns,
            etaCross=p.eta_cross_lo if hi else p.eta_cross_hi,
            sigma1=p.sigma1_hi if hi else p.sigma1_lo,
            pm1=p.pm1_hi if hi else p.pm1_lo,
            sigma2=p.sigma2_hi if hi else p.sigma2_lo,
            pm2=p.pm2_hi if hi else p.pm2_lo,
        )

    def _fit(self, prev, a):
        """Fitness J = c / (c + E^T Q E), E = (a_hat_{k-1} + P h W s) - a."""
        E = prev - a
        q = self.p.Q_GA
        JGw = (E[0] * q + E[1] * 0.0) * E[0] + (E[0] * 0.0 + E[1] * q) * E[1]
        return self.p.c_GA / (self.p.c_GA + JGw)

    def iteration(self, qp, s, a_hat_km1):
        p, R = self.p, self.rng
        kn = self.knowledge(s)
        n = p.n_ind
        pop = self.pop
        W = np.tanh(p.cF * qp)
        prev = a_hat_km1 + p.P_GA * W * s
        fit = np.array([self._fit(prev, pop[i, :2]) for i in range(n)])
        popFit = pop.copy()
        popFit[:, 2] = fit
        newPop = popFit.copy()
        fbest = matlab_quantile(fit, 1 - kn["pbest"])
        bestPop = popFit[np.argsort(-fit, kind="stable")[: p.k_best]]
        for i in range(n):
            if fit[i] >= fbest:
                # (a) fit individuals: additive uniform mutation
                sz = (R.random() - 0.5) * kn["sigma1"] * (R.random() < kn["pm1"])
                newPop[i, :2] = pop[i, :2] + sz
            else:
                # (b) natural selection: SBX crossover with one of the k_best individuals ...
                best = bestPop[R.integers(p.k_best)]
                u = R.random()
                ec = kn["etaCross"]
                beta = (2 * u) ** (1 / (ec + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (ec + 1))
                pc = 0.5 * ((1 + beta) * best[:2] + (1 - beta) * pop[i, :2])
                if self._fit(prev, pc) >= fbest:
                    newPop[i, :2] = pc
                else:
                    # ... otherwise mutation ...
                    sz2 = (R.random() - 0.5) * kn["sigma2"] * (R.random() < kn["pm2"])
                    pm = pop[i, :2] + sz2
                    if self._fit(prev, pm) >= fbest:
                        newPop[i, :2] = pm
                    else:
                        # ... otherwise a new random individual drawn uniformly from the
                        # admissible set A = [clip_lo, clip_hi] (one common value for a5 = a6)
                        newPop[i, :2] = p.clip_lo + (p.clip_hi - p.clip_lo) * R.random()
            newPop[i, :2] = np.clip(newPop[i, :2], p.clip_lo, p.clip_hi)
        self.pop = newPop
        j = int(np.argmax(fit))
        return popFit[j, :2].copy(), float(fit[j])

    def step(self, qp, s, a_hat_km1):
        """One sampling period: n_iter GA iterations. Returns (a_hat, J*)."""
        for _ in range(self.p.n_iter):
            a_hat, maxfit = self.iteration(qp, s, a_hat_km1)
        return a_hat, maxfit


class ACProj:
    """Conventional adaptive control: explicit discrete adaptation law
    a_hat_k = a_hat_{k-1} + P h W s, projected onto the same box as in GABONST."""

    def __init__(self, p: Params, P: float | None = None):
        self.p = p
        self.P = p.P_GA if P is None else P

    def step(self, qp, s, a_hat_km1):
        p = self.p
        a = a_hat_km1 + self.P * np.tanh(p.cF * qp) * s
        return np.clip(a, p.clip_lo, p.clip_hi), np.nan


# ----------------------------------------------------------------------------
# Rate-limited and normalised explicit laws (Section 5.3)
# ----------------------------------------------------------------------------
# GABONST estimates one common value a5 = a6, so these baselines are subject to
# the same constraint. With Q = q I, the minimiser of the adaptation criterion on
# the line a5 = a6 is the mean of the two components of the explicit law:
#     g_k = mean_i( tanh(cF * qp_i) * s_i ),   d_k = P h g_k.
def _g(p: Params, qp, s):
    W = np.tanh(p.cF * qp)
    return W, float(np.mean(W * s))


class ACSat:
    """Increment-saturated explicit law (AC-sat, AC-sat-s):
        a_hat_k = Pi_A( a_hat_{k-1} + sat(P h g_k, Delta_max) ).

    ``delta_lo is None``  -> AC-sat:   constant limit Delta_max = delta_hi;
    otherwise             -> AC-sat-s: Delta_max = delta_hi for ||s|| > s_thr
                                       and delta_lo for ||s|| <= s_thr
                                       (threshold of the knowledge-based rules).
    """

    def __init__(self, p: Params, P: float, delta_hi: float, delta_lo: float | None = None):
        self.p, self.P = p, P
        self.dhi = delta_hi
        self.dlo = delta_hi if delta_lo is None else delta_lo
        self.n = 0        # number of updates
        self.n_sat = 0    # number of saturated updates

    def step(self, qp, s, a_hat_km1):
        p = self.p
        d = self.P * _g(p, qp, s)[1]
        dm = self.dhi if np.linalg.norm(s) > p.s_thr else self.dlo
        self.n += 1
        if abs(d) > dm:
            self.n_sat += 1
            d = float(np.sign(d) * dm)
        a = float(np.mean(a_hat_km1)) + d
        return np.clip(np.array([a, a]), p.clip_lo, p.clip_hi), np.nan


class ACNorm:
    """Normalised explicit laws.

    ``mode="nlms"`` (AC-nlms, regressor normalisation, gain gamma):
        a_hat_k = Pi_A( a_hat_{k-1} + gamma g_k / (1 + ||Y_k||^2) ),
        ||Y_k||^2 = sum_i tanh^2(cF * qp_i);
    ``mode="ng"`` (AC-ng, gradient normalisation, dimensionless gain mu):
        a_hat_k = Pi_A( a_hat_{k-1} + mu vbar g_k / (eps + |g_k|) ),
        vbar = effective step of GABONST-K, eps = 0.1.
    """

    def __init__(self, p: Params, mode: str, gain: float, vbar: float | None = None, eps: float = 0.1):
        if mode not in ("nlms", "ng"):
            raise ValueError(mode)
        self.p, self.mode, self.gain, self.vbar, self.eps = p, mode, gain, vbar, eps

    def step(self, qp, s, a_hat_km1):
        p = self.p
        W, g = _g(p, qp, s)
        if self.mode == "nlms":
            d = self.gain * g / (1.0 + float(W @ W))
        else:
            d = self.gain * self.vbar * g / (self.eps + abs(g))
        a = float(np.mean(a_hat_km1)) + d
        return np.clip(np.array([a, a]), p.clip_lo, p.clip_hi), np.nan


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
class Encoder:
    """Incremental encoder: angle quantised to 2*pi/cpr (random phase);
    velocity from a backward difference at t_k, held over the step h."""

    def __init__(self, cpr: int, h: float, rng: np.random.Generator):
        self.delta = 2 * np.pi / cpr
        self.h = h
        self.phase = rng.random(2) * self.delta
        self.q_prev = None
        self.qp_held = np.zeros(2)

    def quant(self, q):
        return self.delta * np.floor((q + self.phase) / self.delta)

    def sample(self, q_true):
        qm = self.quant(q_true)
        self.qp_held = np.zeros(2) if self.q_prev is None else (qm - self.q_prev) / self.h
        self.q_prev = qm


def simulate(p: Params, estimator, meas_rng: np.random.Generator | None = None) -> dict:
    """Closed-loop simulation over [0, p.tk].

    ``estimator``: object with method step(qp, s, a_hat_{k-1}) -> (a_hat, J*),
    e.g. GABONST or ACProj. If ``p.enc_cpr`` is set, the controller and the
    estimator use encoder measurements (``meas_rng`` sets the encoder phase).
    Returns a dict of time histories (rows: t_k = k h) and the mean
    computation time of one estimator update (``t_est_per_step``, seconds).
    """
    h = p.h
    N = int(round(p.tk / p.h))
    x = np.array([p.xH0, p.yH0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    meas = Encoder(p.enc_cpr, h, meas_rng or np.random.default_rng(0)) if p.enc_cpr else None
    a_hat_km1 = np.array([p.a56, p.a56])
    deriv = (None, None)
    keys = ("q", "qp", "qd", "qpd", "qppd", "s", "s_meas", "qp_meas", "e", "a56hat", "a56", "uGA", "uKs", "us", "u")
    out = {k: np.zeros((N + 1, 2)) for k in keys}
    out["maxFit"] = np.zeros(N + 1)
    out["t"] = np.arange(N + 1) * h
    t_est = 0.0
    for k in range(N + 1):
        t = k * h
        if meas is not None:
            meas.sample(x[5:7])
        # major step: the estimator gets qp and s at t_k
        _, sig0 = _signals(p, t, x, deriv, a_hat_km1, meas)
        t0 = time.perf_counter()
        a_hat, mf = estimator.step(sig0["qp_meas"], sig0["s_meas"], a_hat_km1)
        t_est += time.perf_counter() - t0
        k1, sig = _signals(p, t, x, deriv, a_hat, meas)
        for key in keys:
            if key in sig:
                out[key][k] = sig[key]
        out["a56hat"][k] = a_hat
        out["maxFit"][k] = mf
        if k == N:
            break
        a_hat_km1 = a_hat
        deriv = (t, sig["qpd"])
        # RK4 (ode4)
        k2, _ = _signals(p, t + h / 2, x + h / 2 * k1, deriv, a_hat, meas)
        k3, _ = _signals(p, t + h / 2, x + h / 2 * k2, deriv, a_hat, meas)
        k4, _ = _signals(p, t + h, x + h * k3, deriv, a_hat, meas)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out["t_est_per_step"] = t_est / (N + 1)
    return out
