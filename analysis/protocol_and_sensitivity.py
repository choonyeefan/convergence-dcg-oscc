"""
Re-derivations behind the revised Table 3, Table M4 and the critical-slowing-down
section.

Produces:

    therapy_sets_cessation.csv    all four monotherapies and all six pairs under
                            cessation (Table 3)
    basin_partition_by_scenario.csv   multi-seed basin partition for every exposure
                            scenario (Table M4, protocol behind Table 1)
    loop_gain_inversion_sensitivity.csv     sensitivity of the loop-gain inversion at the probe
                            steady state, against the value quoted in the text
    probe_drive_bistable_window.csv    whether the probe drive D = 0.22 lies inside the
                            bistable window at each loop gain examined

This module imports the validated baseline (convergence_model.py) and the
early-warning module (early_warning.py) and modifies neither.

Two notes on why these tables exist.

The therapy table lists all six pairs because two of them are not durably
curative -- TEAD inhibition + GJIC restoration, and Vmem hyperpolarisation +
Piezo inhibition -- and an earlier table listing only three pairs concealed
both.

The sensitivity table exists because the quantity |dbeta/drate| = 1/h'(x*) is
evaluated at the probe steady state x*, not at the maximum of h'. The value
1/max h' = 0.4225 coincides numerically with beta* only because gamma = 1, and
is the minimum the sensitivity can take, attained solely at x* = 0.3961.

CAUTION for anyone extending this: early_warning.folds(beta) returns a 4-tuple
(D_on, x_on, D_off, x_off), not two D values. `folds_D` below re-derives the two
fold drives directly from the tangency condition beta * h'(x) = gamma and is
validated against a direct count of stable steady states.
"""

import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

# make the sibling model modules importable regardless of working directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)) or os.getcwd())

import convergence_model as cm
import early_warning as ew

D_PROBE = 0.22
BETAS = [0.38, 0.40, 0.43, 0.44, 0.46, 0.60]


def therapy_sets(n_init=4000, n_seeds=8, path="therapy_sets_cessation.csv"):
    """Durable reversal under cessation for every monotherapy and every pair."""
    res = []
    for k in (1, 2):
        for combo in itertools.combinations(cm.INTERVENTIONS, k):
            v = [100 * cm.treat_then_release(list(combo), cessation=True,
                                             n_init=n_init, seed=sd)[1].get("DIFF", 0)
                 for sd in range(n_seeds)]
            res.append(dict(set=" + ".join(c.split()[0] for c in combo), k=k,
                            DIFF=round(float(np.mean(v)), 1), sd=round(float(np.std(v)), 2)))
    TH = pd.DataFrame(res).sort_values(["k", "DIFF"], ascending=[True, False])
    if path:
        TH.to_csv(path, index=False)
    return TH


def table1_basins(n_init=4000, n_seeds=8, path="basin_partition_by_scenario.csv"):
    """Multi-seed basin partition per exposure scenario, with seed s.d."""
    rows = []
    for name, (s, a, f) in cm.SCENARIOS.items():
        per = []
        for sd in range(n_seeds):
            b = cm.Model(s, a, f).basins(n_init, seed=sd)
            tot = sum(b.values())
            agg = {}
            for st, c in b.items():
                agg[cm.phenotype(st)] = agg.get(cm.phenotype(st), 0) + c / tot
            per.append((100 * agg.get("DIFF", 0), 100 * agg.get("CSC", 0)))
        rows.append(dict(scenario=name,
                         DIFF=round(float(np.mean([p[0] for p in per])), 1),
                         DIFF_sd=round(float(np.std([p[0] for p in per])), 2),
                         CSC=round(float(np.mean([p[1] for p in per])), 1),
                         CSC_sd=round(float(np.std([p[1] for p in per])), 2)))
    T1 = pd.DataFrame(rows)
    if path:
        T1.to_csv(path, index=False)
    return T1


def _h_max():
    xs = np.linspace(1e-9, 3, 400000)
    dh = ew.dh(xs)
    return float(np.max(dh)), float(xs[int(np.argmax(dh))])


def sensitivity(D=D_PROBE, betas=BETAS, path="loop_gain_inversion_sensitivity.csv"):
    """|dbeta/drate| = 1/h'(x*) at the probe steady state, against the quoted value."""
    hmax, _ = _h_max()
    claimed = round(1.0 / hmax, 4)
    fD = lambda x, b: D + b * float(ew.h(np.array([x]))[0]) - ew.GAMMA * x
    tab = []
    for b in betas:
        grid = np.linspace(1e-9, 3, 60000)[::60]
        vals = np.array([fD(x, b) for x in grid])
        sign = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
        xstar = brentq(fD, grid[sign[0]], grid[sign[0] + 1], args=(b,))
        hp = float(ew.dh(np.array([xstar]))[0])
        tab.append(dict(beta=b, x_star=round(xstar, 4), h_prime_xstar=round(hp, 4),
                        true_sens=round(1 / hp, 4), claimed=claimed,
                        factor=round((1 / hp) / claimed, 2)))
    S = pd.DataFrame(tab)
    if path:
        S.to_csv(path, index=False)
    return S


def folds_D(b):
    """The two fold drives from the tangency condition beta * h'(x) = gamma."""
    xs = np.linspace(1e-9, 3, 400000)
    gap = b * ew.dh(xs) - ew.GAMMA
    cr = np.where(np.sign(gap[:-1]) != np.sign(gap[1:]))[0]
    if len(cr) < 2:
        return None
    xf = [brentq(lambda x: b * float(ew.dh(np.array([x]))[0]) - ew.GAMMA, xs[i], xs[i + 1])
          for i in cr[:2]]
    Ds = sorted(ew.GAMMA * x - b * float(ew.h(np.array([x]))[0]) for x in xf)
    return Ds[0], Ds[1]


def n_stable(D, b, grid=200000):
    """Direct count of stable steady states, used to validate folds_D."""
    xs = np.linspace(0, 3, grid)
    v = D + b * ew.h(xs) - ew.GAMMA * xs
    sc = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    roots = [brentq(lambda x: D + b * float(ew.h(np.array([x]))[0]) - ew.GAMMA * x, xs[i], xs[i + 1])
             for i in sc]
    return sum(1 for r in roots if float(ew.dh(np.array([r]))[0]) * b - ew.GAMMA < 0)


def probe_window(D=D_PROBE, betas=BETAS, path="probe_drive_bistable_window.csv"):
    """Does the probe drive lie inside the bistable window at each loop gain?"""
    rows = []
    for b in betas:
        fl = folds_D(b)
        ns = n_stable(D, b)
        if fl is None:
            rows.append(dict(beta=b, D_off=None, D_on=None, stable_at_probe=ns,
                             status="monostable (beta < beta*): single state, no low branch to probe"))
        else:
            inw = fl[0] <= D <= fl[1]
            rows.append(dict(beta=b, D_off=round(fl[0], 4), D_on=round(fl[1], 4),
                             stable_at_probe=ns,
                             status=("probe inside bistable window" if inw
                                     else f"D={D} {'above D_on' if D > fl[1] else 'below D_off'}: no low branch")))
    P = pd.DataFrame(rows)
    if path:
        P.to_csv(path, index=False)
    return P


def parity_check():
    """Checks against values published in the manuscript."""
    ok = True
    hmax, xmax = _h_max()
    b_star = ew.GAMMA / hmax
    for label, got, want, tol in [
        ("beta* = gamma / max h'", b_star, 0.4225, 5e-4),
        ("x* at max h'", xmax, 0.3961, 1e-3),
        ("D_off at beta = 0.60", folds_D(0.60)[0], 0.1351, 1e-3),
        ("D_on  at beta = 0.60", folds_D(0.60)[1], 0.2018, 1e-3),
    ]:
        good = abs(got - want) < tol
        ok &= good
        print(f"  {label:26s} got {got:8.4f}  expected {want:8.4f}  {'ok' if good else 'MISMATCH'}")
    # folds_D must agree with a direct stable-state count
    good = n_stable(0.15, 0.60) == 2 and n_stable(0.25, 0.60) == 1
    ok &= good
    print(f"  {'folds vs direct count':26s} {'ok' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        print("parity check against published values:")
        sys.exit(0 if parity_check() else 1)
    for name, fn in [("therapy sets", therapy_sets), ("Table 1 basins", table1_basins),
                     ("sensitivity", sensitivity), ("probe window", probe_window)]:
        print(f"\n{name} ...")
        print(fn().to_string(index=False))
