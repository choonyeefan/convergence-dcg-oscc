"""
Critical slowing down as a measurable surrogate for the L1 loop gain beta.

Track: early-warning / relaxation-time analysis on the reduced ODE of the
Hippo-YAP three-pillar convergence model (Acharya et al.).

    dx/dt = f(x) = D + beta * x^n/(K^n + x^n) - gamma * x      (n=4, K=0.45, gamma=1)

x is the L1 (TAZ-TEAD4-SOX2) activity, D the convergent biophysical drive,
beta the L1 loop gain.  Baseline semantics are imported from
convergence_model (cm.ode_rhs / cm.ode_jac / cm.steady_states) and are NEVER
modified here; everything below is new analysis built on top.

All results are computed, none hardcoded.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar

import convergence_model as cm

N = 4
K = 0.45
GAMMA = 1.0


# ---------------------------------------------------------------- ODE helpers
def h(x, n=N, k=K):
    """Hill activation term."""
    return x ** n / (k ** n + x ** n)


def dh(x, n=N, k=K):
    """d/dx of the Hill term."""
    return n * k ** n * x ** (n - 1) / (k ** n + x ** n) ** 2


def f(x, D, beta):
    return cm.ode_rhs(x, D, beta, n=N, K=K, gamma=GAMMA)


def fprime(x, D, beta):
    """d f / dx  == dominant (only) eigenvalue of the 1-D Jacobian."""
    return cm.ode_jac(x, D, beta, n=N, K=K, gamma=GAMMA)


def stable_states(D, beta):
    """Stable steady states, sorted ascending."""
    return sorted(x for x, st in cm.steady_states(D, beta, n=N, K=K, gamma=GAMMA) if st)


def all_states(D, beta):
    return sorted(cm.steady_states(D, beta, n=N, K=K, gamma=GAMMA))


# ------------------------------------------------------- cusp and fold points
def dh_max():
    """max_x dh/dx and the x at which it occurs (analytic check done numerically)."""
    r = minimize_scalar(lambda x: -dh(x), bracket=(1e-6, K, 5 * K))
    return float(-r.fun), float(r.x)


def beta_star():
    """Critical loop gain: gamma / max_x h'(x).  Bistability requires beta > beta*."""
    m, _ = dh_max()
    return GAMMA / m


def folds(beta):
    """
    Saddle-node (fold) points for a given beta.

    Returns (D_on, x_on, D_off, x_off) or None if beta <= beta*.
    D_on  = upper threshold: the LOW (differentiated) branch is annihilated
            when the drive D rises through D_on.
    D_off = lower threshold: the HIGH (CSC) branch is annihilated when D falls
            through D_off.  Hysteresis width = D_on - D_off.
    """
    bs = beta_star()
    if beta <= bs * (1 + 1e-12):
        return None
    m, xm = dh_max()
    # beta*dh(x) - gamma = 0 has two roots, one either side of xm
    g = lambda x: beta * dh(x) - GAMMA
    x_on = brentq(g, 1e-9, xm, xtol=1e-14, rtol=1e-15)
    x_off = brentq(g, xm, 50 * K, xtol=1e-14, rtol=1e-15)
    D_on = GAMMA * x_on - beta * h(x_on)
    D_off = GAMMA * x_off - beta * h(x_off)
    return float(D_on), float(x_on), float(D_off), float(x_off)


# ------------------------------------------------- branch continuation in D
def low_branch(beta, D_grid):
    """
    Follow the branch that is continuously connected to D=0 (the low /
    differentiated branch) as D increases.  Returns arrays (x, lam) with NaN
    once the branch no longer exists.
    """
    xs = np.full(len(D_grid), np.nan)
    lams = np.full(len(D_grid), np.nan)
    fd = folds(beta)
    D_on = fd[0] if fd else np.inf
    for i, D in enumerate(D_grid):
        st = stable_states(D, beta)
        if not st:
            continue
        if D <= D_on:
            xs[i] = st[0]
        else:
            xs[i] = st[-1]  # only the high branch survives
        lams[i] = fprime(xs[i], D, beta)
    return xs, lams


def lambda_min_low(beta, n_grid=4001, refine=True):
    """
    The smallest |eigenvalue| (slowest recovery rate) attainable on the LOW
    branch over a full titration of the drive D.  This is the experimentally
    accessible summary statistic: measure recovery rate at several drive
    levels, take the minimum.

    For beta > beta* it is 0 (a genuine fold exists).  For beta < beta* it is
    strictly positive, and its value calibrates beta.
    """
    fd = folds(beta)
    if fd is not None:
        return 0.0, fd[0], fd[1]
    # no fold: minimise -f'(x) along the (single-valued) branch
    # parametrise by x instead of D: D(x) = gamma x - beta h(x), monotone here
    obj = lambda x: GAMMA - beta * dh(x)
    r = minimize_scalar(obj, bracket=(1e-6, K, 5 * K))
    x_opt = float(r.x)
    lam_min = float(obj(x_opt))
    D_opt = GAMMA * x_opt - beta * h(x_opt)
    return lam_min, float(D_opt), x_opt


# -------------------------------------------- inverse problem: beta from data
def beta_from_x_and_rate(x_obs, rate_obs, k=K):
    """
    Exact inversion when BOTH the steady-state level x and the recovery rate
    (rate = -lambda > 0) are measured:
        f'(x) = beta h'(x) - gamma = -rate   =>  beta = (gamma - rate)/h'(x)
    """
    return (GAMMA - rate_obs) / dh(x_obs, k=k)


def D_from_x_and_beta(x_obs, beta):
    return GAMMA * x_obs - beta * h(x_obs)


def iso_rate_locus(rate, beta_grid):
    """
    For a single measured recovery rate (no x measurement), the compatible
    (D, beta) pairs on the low branch.  Demonstrates the confound.
    """
    out = []
    for b in beta_grid:
        # find x on the low branch with gamma - b*dh(x) = rate
        g = lambda x: (GAMMA - b * dh(x)) - rate
        m, xm = dh_max()
        try:
            x = brentq(g, 1e-9, xm, xtol=1e-14)
        except ValueError:
            out.append((np.nan, b))
            continue
        out.append((GAMMA * x - b * h(x), b))
    return np.array(out)


# --------------------------------- in-silico perturbation-recovery experiment
def recovery_experiment(D, beta, dx=0.05, sigma_obs=0.01, n_pts=12, t_max=None,
                        n_rep=200, rng=None):
    """
    Simulate a live-cell perturbation-recovery assay: displace x by -dx from
    its stable steady state, sample the deterministic relaxation at n_pts
    equally spaced times with additive Gaussian read-out noise sigma_obs, then
    fit a single exponential by linear regression on log-deviation.

    Returns dict with true rate, fitted rates, and the coefficient of
    variation of the estimate.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    st = stable_states(D, beta)
    if not st:
        return None
    x0 = st[0]
    lam = fprime(x0, D, beta)
    rate_true = -lam
    if t_max is None:
        t_max = 3.0 / max(rate_true, 1e-3)
    t = np.linspace(t_max / n_pts, t_max, n_pts)

    # exact deterministic relaxation by integration (not linearised)
    dt = 1e-4
    n_steps = int(np.ceil(t_max / dt))
    xs_traj = np.empty(n_steps + 1)
    xx = x0 - dx
    xs_traj[0] = xx
    for i in range(n_steps):
        xx = xx + dt * f(xx, D, beta)
        xs_traj[i + 1] = xx
    tt = np.arange(n_steps + 1) * dt
    dev_true = np.interp(t, tt, x0 - xs_traj)  # positive, decaying

    from scipy.optimize import curve_fit
    model = lambda tt, A, rate, off: A * np.exp(-rate * tt) + off

    fits = np.full(n_rep, np.nan)
    for r in range(n_rep):
        obs = dev_true + rng.normal(0, sigma_obs, size=n_pts)
        try:
            p, _ = curve_fit(model, t, obs, p0=[dx, rate_true, 0.0],
                             bounds=([0, 1e-4, -1], [10 * dx, 50, 1]),
                             maxfev=20000)
            fits[r] = p[1]
        except Exception:
            continue
    fits = fits[np.isfinite(fits)]
    return dict(x_ss=x0, rate_true=rate_true, rate_hat=fits,
                bias=float(np.median(fits) / rate_true - 1),
                cv=float(np.std(fits) / np.mean(fits)))


def probe_point(D, beta):
    """Steady state and recovery rate on the low branch at drive D."""
    st = stable_states(D, beta)
    if not st:
        return None
    x = st[0]
    return x, -fprime(x, D, beta)


def min_rate_titration(beta, dD):
    """
    Route B: slowest recovery rate an experimenter finds when titrating the
    drive in steps of dD and taking the minimum.  Demonstrates that this
    statistic is NOT monotone in beta and therefore cannot separate locked
    from reversible circuits at coarse titration.
    """
    fd = folds(beta)
    if fd is None:
        return GAMMA - beta * dh_max()[0]
    D = fd[0] - dD
    st = stable_states(D, beta)
    return -fprime(st[0], D, beta)


def decide_locked(beta_true, D_probe, cv_rate, cv_x, k_err=0.0,
                  n_mc=20000, seed=7):
    """
    Route A decision analysis.  At a single drive D_probe the experimenter
    measures the steady-state L1 level x and the post-perturbation recovery
    rate, each with multiplicative CV, and inverts
        beta_hat = (gamma - rate) / h'(x; K*(1+k_err)).
    Returns the distribution of beta_hat and the probability of correctly
    calling locked (beta > beta*) vs reversible (beta < beta*).
    """
    rng = np.random.default_rng(seed)
    pp = probe_point(D_probe, beta_true)
    if pp is None:
        return None
    x0, rate0 = pp
    x_s = x0 * (1 + rng.normal(0, cv_x, n_mc))
    r_s = rate0 * (1 + rng.normal(0, cv_rate, n_mc))
    b_hat = beta_from_x_and_rate(np.clip(x_s, 1e-6, None),
                                 np.clip(r_s, 0.0, None),
                                 k=K * (1 + k_err))
    bs = beta_star()
    correct = np.mean((b_hat > bs) == (beta_true > bs))
    return dict(beta_true=beta_true, D_probe=D_probe, x=x0, rate=rate0,
                cv_rate=cv_rate, cv_x=cv_x, k_err=k_err,
                beta_med=float(np.nanmedian(b_hat)),
                beta_p05=float(np.nanpercentile(b_hat, 5)),
                beta_p95=float(np.nanpercentile(b_hat, 95)),
                cv_beta=float(np.nanstd(b_hat) / abs(np.nanmean(b_hat))),
                p_correct=float(correct))


def classify_locked(beta_true, cv_rate, cv_x, n_mc=4000, rng=None, k_err=0.0):
    """
    Monte-Carlo decision analysis.  An experimenter measures, at the drive
    level that minimises the recovery rate, both the steady state x and the
    recovery rate, each with the given multiplicative CV, and infers beta.
    k_err = fractional misspecification of the Hill threshold K.

    Returns the fraction of experiments that correctly call
    locked (beta > beta*) vs reversible (beta < beta*).
    """
    rng = np.random.default_rng(1) if rng is None else rng
    bs = beta_star()
    fd = folds(beta_true)
    if fd is None:
        lam_min, D_opt, x_opt = lambda_min_low(beta_true)
        rate_true = lam_min
    else:
        # locked circuit: the accessible minimum is set by how finely the drive
        # can be titrated; use the rate one titration step (dD) below the fold
        D_opt = fd[0] * (1 - 0.02)
        x_opt = stable_states(D_opt, beta_true)[0]
        rate_true = -fprime(x_opt, D_opt, beta_true)
    rate_s = rate_true * (1 + rng.normal(0, cv_rate, n_mc))
    x_s = x_opt * (1 + rng.normal(0, cv_x, n_mc))
    k_used = K * (1 + k_err)
    beta_hat = beta_from_x_and_rate(np.clip(x_s, 1e-6, None),
                                    np.clip(rate_s, 0, None), k=k_used)
    called_locked = beta_hat > bs
    truth_locked = beta_true > bs
    return dict(beta_true=beta_true, rate_true=rate_true, x_true=x_opt,
                D_opt=D_opt, beta_hat_med=float(np.nanmedian(beta_hat)),
                beta_hat_iqr=float(np.nanpercentile(beta_hat, 75) -
                                   np.nanpercentile(beta_hat, 25)),
                correct=float(np.mean(called_locked == truth_locked)))


# --------------------------------------------------- stochastic early warning
def ramp_sde(beta, D0, D1, T, sigma, seed, dt=2e-4, noise="additive"):
    """
    Euler-Maruyama integration of
        dx = f(x; D(t), beta) dt + sigma * g(x) dW,
    with D ramped linearly from D0 to D1 over [0, T].
    noise = 'additive' (g=1) or 'multiplicative' (g=x).
    Returns (t, x, D).
    """
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    D = D0 + (D1 - D0) * t / T
    x = np.empty(n + 1)
    st = stable_states(D0, beta)
    x[0] = st[0]
    sq = np.sqrt(dt)
    dW = rng.normal(0.0, sq, size=n)
    for i in range(n):
        xi = x[i]
        g = xi if noise == "multiplicative" else 1.0
        xn = xi + dt * f(xi, D[i], beta) + sigma * g * dW[i]
        x[i + 1] = max(xn, 0.0)
    return t, x, D


def ramp_sde_ensemble(beta, D0, D1, T, sigma, seeds, dt=5e-4, noise="additive"):
    """
    Vectorised Euler-Maruyama: integrate one independent replicate per seed
    simultaneously.  Identical scheme to ramp_sde; each replicate draws its
    Wiener increments from its own default_rng(seed), so results are
    reproducible per seed.  Returns (t, X[n_seed, n_step+1], D).
    """
    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    D = D0 + (D1 - D0) * t / T
    ns = len(seeds)
    dW = np.empty((ns, n))
    sq = np.sqrt(dt)
    for j, s in enumerate(seeds):
        dW[j] = np.random.default_rng(s).normal(0.0, sq, size=n)
    st = stable_states(D0, beta)
    X = np.empty((ns, n + 1))
    X[:, 0] = st[0]
    xi = np.full(ns, st[0])
    mult = (noise == "multiplicative")
    for i in range(n):
        g = xi if mult else 1.0
        xi = xi + dt * f(xi, D[i], beta) + sigma * g * dW[:, i]
        np.maximum(xi, 0.0, out=xi)
        X[:, i + 1] = xi
    return t, X, D


def rolling_indicators(t, x, win_t, step_t, dt, sample_dt=None):
    """
    Rolling variance and lag-1 autocorrelation of the residual after removing a
    within-window linear trend (standard detrending for early-warning
    statistics).

    sample_dt sets the OBSERVATION cadence: the trajectory is first decimated to
    that interval, so lag-1 autocorrelation is the lag-1 AC of the imaging time
    series an experimenter would actually record.  Left at None the integration
    step is used, which drives AC1 to ~1 by construction and makes it
    uninformative.

    Returns (centres_index_in_original_series, var, ac1).
    """
    if sample_dt is not None and sample_dt > dt:
        k = int(round(sample_dt / dt))
        idx_map = np.arange(0, len(x), k)
        x = x[idx_map]
        dt = k * dt
    else:
        idx_map = np.arange(len(x))
    w = int(round(win_t / dt))
    s = int(round(step_t / dt))
    idx, var, ac1 = [], [], []
    for start in range(0, len(x) - w, s):
        seg = x[start:start + w]
        tt = np.arange(w)
        A = np.vstack([tt, np.ones(w)]).T
        coef, *_ = np.linalg.lstsq(A, seg, rcond=None)
        res = seg - A @ coef
        v = float(np.var(res))
        if v <= 0:
            continue
        a = float(np.corrcoef(res[:-1], res[1:])[0, 1])
        idx.append(idx_map[min(start + w // 2, len(idx_map) - 1)])
        var.append(v)
        ac1.append(a)
    return np.array(idx), np.array(var), np.array(ac1)


def kendall_tau(y):
    """Kendall rank correlation of y against its index (trend statistic)."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 3:
        return np.nan
    s = 0
    for i in range(n - 1):
        s += np.sum(np.sign(y[i + 1:] - y[i]))
    return float(2 * s / (n * (n - 1)))


def transition_index(x, beta, D, thresh=None):
    """First index at which x exceeds the midpoint between the two branches."""
    if thresh is None:
        fd = folds(beta)
        if fd is None:
            return None
        x_on = fd[1]
        hi = stable_states(fd[0], beta)
        hi = hi[-1] if hi else x_on * 3
        thresh = 0.5 * (x_on + hi)
    above = np.nonzero(x > thresh)[0]
    return int(above[0]) if len(above) else None


def early_warning_ensemble(beta, sigma, seeds, D_pad=0.06, T=400.0, dt=5e-4,
                           win_t=20.0, step_t=2.0, noise="additive", n_sig=2.0,
                           D_span=0.20, D_floor=0.02, keep_series=False,
                           sample_dt=0.25):
    """
    Ensemble version of early_warning_run: one vectorised integration, then
    per-replicate rolling indicators, trend statistics and detection.
    """
    fd = folds(beta)
    if fd is not None:
        D_on = fd[0]
        D0, D1 = max(D_on - D_span, D_floor), D_on + D_pad
    else:
        _, D_slow, _ = lambda_min_low(beta)
        D_on = float("nan")
        D0, D1 = max(D_slow - D_span, D_floor), D_slow + D_pad
    t, X, D = ramp_sde_ensemble(beta, D0, D1, T, sigma, seeds, dt=dt, noise=noise)
    out, series = [], []
    for j, s in enumerate(seeds):
        x = X[j]
        idx, var, ac1 = rolling_indicators(t, x, win_t, step_t, dt,
                                           sample_dt=sample_dt)
        nb = max(3, int(0.3 * len(var)))
        v_thr = var[:nb].mean() + n_sig * var[:nb].std()
        a_thr = ac1[:nb].mean() + n_sig * ac1[:nb].std()
        hit = np.nonzero((var > v_thr) & (ac1 > a_thr))[0]
        hit = hit[hit >= nb]
        det = int(idx[hit[0]]) if len(hit) else None
        tr = transition_index(x, beta, D)
        rec = dict(beta=beta, sigma=sigma, seed=s, noise=noise,
                   D0=D0, D1=D1, D_on=D_on,
                   tau_var=kendall_tau(var), tau_ac1=kendall_tau(ac1),
                   detect_t=t[det] if det is not None else np.nan,
                   detect_D=D[det] if det is not None else np.nan,
                   transition_t=t[tr] if tr is not None else np.nan,
                   transition_D=D[tr] if tr is not None else np.nan,
                   detected=det is not None, transitioned=tr is not None)
        rec["lead_time"] = (rec["transition_t"] - rec["detect_t"]
                            if (det is not None and tr is not None) else np.nan)
        rec["lead_D"] = (rec["transition_D"] - rec["detect_D"]
                         if (det is not None and tr is not None) else np.nan)
        rec["dist_to_fold_at_detect"] = (D_on - rec["detect_D"]
                                         if det is not None else np.nan)
        out.append(rec)
        if keep_series:
            series.append((t, x, D, idx, var, ac1, v_thr, a_thr, det, tr))
    return (out, series) if keep_series else out


def early_warning_run(beta, sigma, seed, D_pad=0.06, T=400.0, dt=2e-4,
                      win_t=20.0, step_t=2.0, noise="additive", n_sig=2.0,
                      D_span=0.20, D_floor=0.02, sample_dt=0.25):
    """
    One replicate early-warning experiment: ramp the drive from well below the
    fold to just past it, compute rolling variance and lag-1 AC, and detect the
    first window in which BOTH exceed baseline mean + n_sig*SD (baseline = the
    first 30 % of windows).  Report the lead time before the actual transition
    and the drive-distance to the fold at detection.
    """
    fd = folds(beta)
    if fd is not None:
        D_on = fd[0]
        D0, D1 = max(D_on - D_span, D_floor), D_on + D_pad
    else:
        # reversible circuit control: same drive span around the slowest point
        _, D_slow, _ = lambda_min_low(beta)
        D_on = np.nan
        D0, D1 = max(D_slow - D_span, D_floor), D_slow + D_pad
    t, x, D = ramp_sde(beta, D0, D1, T, sigma, seed, dt=dt, noise=noise)
    idx, var, ac1 = rolling_indicators(t, x, win_t, step_t, dt,
                                       sample_dt=sample_dt)
    nb = max(3, int(0.3 * len(var)))
    v_thr = var[:nb].mean() + n_sig * var[:nb].std()
    a_thr = ac1[:nb].mean() + n_sig * ac1[:nb].std()
    hit = np.nonzero((var > v_thr) & (ac1 > a_thr))[0]
    hit = hit[hit >= nb]
    det = int(idx[hit[0]]) if len(hit) else None
    tr = transition_index(x, beta, D)
    out = dict(beta=beta, sigma=sigma, seed=seed, noise=noise,
               D0=D0, D1=D1, D_on=D_on,
               tau_var=kendall_tau(var), tau_ac1=kendall_tau(ac1),
               detect_t=t[det] if det else np.nan,
               detect_D=D[det] if det else np.nan,
               transition_t=t[tr] if tr else np.nan,
               transition_D=D[tr] if tr else np.nan)
    out["lead_time"] = (out["transition_t"] - out["detect_t"]) if (det and tr) else np.nan
    out["lead_D"] = (out["transition_D"] - out["detect_D"]) if (det and tr) else np.nan
    out["dist_to_fold_at_detect"] = (D_on - out["detect_D"]) if det else np.nan
    out["detected"] = det is not None
    out["transitioned"] = tr is not None
    out["_series"] = (t, x, D, idx, var, ac1, v_thr, a_thr, det, tr)
    return out
