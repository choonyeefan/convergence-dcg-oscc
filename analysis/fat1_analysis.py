"""
FAT1-stratified therapy analysis for the Hippo-YAP convergence model.

Produces the two tables behind Figure 7 and the FAT1 results section:

    fat1_stratified_therapy.csv   all 15 intervention sets x {FAT1 intact,
                                  FAT1 loss} x {cessation, continued exposure}
    fat1_bypass_localisation.csv  the same comparison with each candidate
                                  bypass edge into LATS deleted

This module imports the validated baseline (convergence_model.py) and does not
modify it. The single structural extension is `ttr_edgeko`, which reproduces
`convergence_model.treat_then_release` while additionally applying an edge
deletion to the baseline, treated and release models alike; it is written this
way because the baseline helper exposes no edge-knockout argument.

Parity check: with no bypass deleted and FAT1 intact, the cessation arm must
reproduce the published monotherapy values of Table 3 (TEAD inhibition ~60 per
cent, GJIC restoration ~30 per cent, Vmem hyperpolarisation and Piezo
inhibition 0 per cent, all synergistic combinations 100 per cent). Run
`python fat1_analysis.py --check` to test this at reduced sampling.

Sampling as published: 20,000 release trajectories and five seeds for the
stratified comparison, 8,000 and three seeds for the bypass localisation.
Maximum seed s.d. in the published run was 0.35 percentage points, so
differences below about 0.5 points are sampling noise.
"""

import itertools
import os
import sys

import numpy as np
import pandas as pd

# make the sibling model modules importable regardless of working directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)) or os.getcwd())

import convergence_model as cm

AGENTS = list(cm.INTERVENTIONS)
COMBOS = [c for k in (1, 2, 3, 4) for c in itertools.combinations(AGENTS, k)]

# published sampling
SEEDS_STRAT = [1, 2, 3, 4, 5]
NINIT_STRAT = 20000
SEEDS_BYPASS = (1, 2, 3)
NINIT_BYPASS = 8000

KEY_COMBOS = [
    ("TEAD inhibition",),
    ("GJIC restoration",),
    ("GJIC restoration", "Vmem hyperpolarisation"),
    ("TEAD inhibition", "Vmem hyperpolarisation"),
]
BYPASS = {
    "none": frozenset(),
    "-GJIC->LATS": frozenset({"GJIC->LATS"}),
    "-NF2->LATS": frozenset({"NF2->LATS"}),
    "-both": frozenset({"GJIC->LATS", "NF2->LATS"}),
}


def ttr_edgeko(names, exposure, cessation=True, edge_ko=frozenset(),
               n_init=NINIT_BYPASS, seed=1):
    """treat_then_release with an additional STRUCTURAL edge deletion applied to
    the baseline, treated and release models alike."""
    rng = np.random.default_rng(seed)
    stiff, are, fat1 = exposure
    base = cm.Model(stiff, are, fat1, ko=set(edge_ko))
    start = base.run_async(tuple(int(b) for b in rng.integers(0, 2, cm.N)), rng)
    if cm.phenotype(start) != "CSC":
        fps = [f for f in base.fixed_points() if cm.phenotype(f) == "CSC"]
        if not fps:
            return None, None
        start = fps[0]
    ko, clamp = cm.combine(names)
    tm = cm.Model(stiff, are, fat1, ko=set(ko) | set(edge_ko), clamp=clamp)
    rel_inputs = (0, 0, fat1) if cessation else (stiff, are, fat1)
    rm = cm.Model(*rel_inputs, ko=set(edge_ko))
    tr, rl = {}, {}
    for _ in range(n_init):
        t = tm.run_async(start, rng)
        rl_s = rm.run_async(t, rng)
        tr[cm.phenotype(t)] = tr.get(cm.phenotype(t), 0) + 1 / n_init
        rl[cm.phenotype(rl_s)] = rl.get(cm.phenotype(rl_s), 0) + 1 / n_init
    return tr, rl


def stratified_therapy(n_init=NINIT_STRAT, seeds=SEEDS_STRAT, path="fat1_stratified_therapy.csv"):
    """All 15 intervention sets under betel-quid exposure, FAT1 intact vs lost."""
    rows = []
    for combo in COMBOS:
        for fat1, flab in [(1, "FAT1 intact"), (0, "FAT1 loss")]:
            for cess in (True, False):
                tr, rl = [], []
                for sd in seeds:
                    t, r = cm.treat_then_release(list(combo), exposure=(1, 1, fat1),
                                                 cessation=cess, n_init=n_init, seed=sd)
                    tr.append(100 * t.get("DIFF", 0))
                    rl.append(100 * r.get("DIFF", 0))
                rows.append(dict(agents=" + ".join(combo), n_agents=len(combo), fat1=flab,
                                 cessation=cess, treated_DIFF=np.mean(tr),
                                 released_DIFF=np.mean(rl), released_sd=np.std(rl)))
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False)
    return df


def bypass_localisation(n_init=NINIT_BYPASS, seeds=SEEDS_BYPASS, path="fat1_bypass_localisation.csv"):
    """Delete each candidate bypass edge into LATS and repeat the comparison."""
    out = []
    for blab, bko in BYPASS.items():
        for combo in KEY_COMBOS:
            for fat1, flab in [(1, "intact"), (0, "loss")]:
                v = []
                for sd in seeds:
                    _, r = ttr_edgeko(list(combo), (1, 1, fat1), True, bko, n_init, sd)
                    v.append(100 * (r or {}).get("DIFF", 0))
                out.append(dict(bypass=blab, agents=" + ".join(combo), fat1=flab, DIFF=np.mean(v)))
    bp = (pd.DataFrame(out)
            .pivot_table(index=["bypass", "agents"], columns="fat1", values="DIFF")
            .reset_index())
    bp["delta"] = bp["loss"] - bp["intact"]
    if path:
        bp.to_csv(path, index=False)
    return bp


def parity_check(n_init=2000, seeds=(1, 2)):
    """Reduced-sampling check that the FAT1-intact cessation arm reproduces Table 3."""
    expect = {"TEAD inhibition": 60.0, "GJIC restoration": 30.5,
              "Vmem hyperpolarisation": 0.0, "Piezo inhibition": 0.0}
    ok = True
    for agent, target in expect.items():
        v = [100 * cm.treat_then_release([agent], exposure=(1, 1, 1), cessation=True,
                                         n_init=n_init, seed=sd)[1].get("DIFF", 0)
             for sd in seeds]
        got = float(np.mean(v))
        good = abs(got - target) < 3.0
        ok &= good
        print(f"  {agent:26s} got {got:5.1f}  expected ~{target:5.1f}  {'ok' if good else 'MISMATCH'}")
    combo = ["TEAD inhibition", "Vmem hyperpolarisation"]
    got = float(np.mean([100 * cm.treat_then_release(combo, exposure=(1, 1, 1), cessation=True,
                                                     n_init=n_init, seed=sd)[1].get("DIFF", 0)
                         for sd in seeds]))
    good = got > 99.0
    ok &= good
    print(f"  {'TEAD + Vmem':26s} got {got:5.1f}  expected  100.0  {'ok' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        print("parity check against Table 3 (reduced sampling):")
        sys.exit(0 if parity_check() else 1)
    print("stratified therapy ...")
    print(stratified_therapy().to_string(index=False))
    print("\nbypass localisation ...")
    print(bypass_localisation().to_string(index=False, float_format=lambda v: f"{v:6.1f}"))
