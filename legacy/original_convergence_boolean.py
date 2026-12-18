"""
Boolean engine for the OSCC Hippo-YAP three-pillar convergence DCG.

Purpose: instantiate the directed cyclic graph from Acharya et al. as a discrete
dynamical system, enumerate its attractors, demonstrate the normal->disease
bifurcation (mono- vs bi-stability), and rank regulatory edges by how necessary
each is to the CSC attractor. The edge ranking is the input to the Section 7.1
experimental prioritisation.

Dynamic nodes (10):
  VMEM  Vmem depolarisation        GJIC  intact membrane Cx43 / coupling
  SRC   c-Src/EGFR activity        CAMK  CaMKII (homeostatic Ca-wave arm)
  NF2   NF2/WWC1 Hippo activators  MST   MST1/2
  LATS  LATS1/2                    YAP   nuclear YAP/TAZ (convergence node)
  TEAD  TAZ-TEAD4                  SOX2  SOX2

Inputs (fixed per scenario): STIFF, ARE (arecoline/ROS), FAT1 (1 = intact).
Derived: PIEZO = STIFF.

Edge signs follow the manuscript. Update is synchronous; fixed points and cyclic
attractors are both reported. CSC phenotype := YAP and SOX2; differentiated := not YAP.
"""

from itertools import product

NODES = ["VMEM", "GJIC", "SRC", "CAMK", "NF2", "MST", "LATS", "YAP", "TEAD", "SOX2"]
IDX = {n: i for i, n in enumerate(NODES)}

# All toggleable regulatory edges (the core LATS-|YAP inhibition is definitional, never cut)
EDGES = [
    "GJIC-|VMEM",   # GJIC buffers depolarisation (H/L3)
    "ARE->VMEM",    # arecoline/ROS depolarises
    "YAP->SRC",     # YAP activates c-Src (L2)
    "SRC-|GJIC",    # Src closes Cx43 (L2)
    "VMEM-|GJIC",   # depolarisation impairs Cx43 gating (L3)
    "GJIC->CAMK",   # intact coupling enables protective Ca-wave/CaMKII
    "SOX2-|NF2",    # SOX2 represses NF2/WWC1 (L1)
    "VMEM-|MST",    # depolarisation lowers MST (FAT1-gated, H1)
    "CAMK->MST",    # CaMKII activates MST (L2)
    "NF2->MST",     # NF2/WWC1 activate MST
    "MST->LATS",    # core Hippo cascade
    "NF2->LATS",    # Kibra/PTPN14 arm
    "GJIC->LATS",   # Cx43-ZO-1/PTPN14 scaffold (5.4)
    "PIEZO-|LATS",  # Piezo/RhoA inhibits LATS, voltage-gated (only when depolarised)
    "YAP->TEAD",
    "TEAD->SOX2",
]

def step(s, STIFF, ARE, FAT1, disabled=frozenset()):
    """One synchronous update. `disabled` is a set of edge labels to knock out."""
    def on(e):  # is edge active?
        return e not in disabled
    VMEM, GJIC, SRC, CAMK, NF2, MST, LATS, YAP, TEAD, SOX2 = s
    PIEZO = STIFF

    are_term  = (ARE == 1) if on("ARE->VMEM") else False
    gjic_buf  = (GJIC == 0) if on("GJIC-|VMEM") else False
    n_VMEM = 1 if (are_term or gjic_buf) else 0

    notSRC  = (SRC == 0) if on("SRC-|GJIC") else True
    notVMEM = (VMEM == 0) if on("VMEM-|GJIC") else True
    n_GJIC = 1 if (notSRC and notVMEM) else 0

    n_SRC  = (1 if YAP == 1 else 0) if on("YAP->SRC") else 0
    n_CAMK = (1 if GJIC == 1 else 0) if on("GJIC->CAMK") else 0
    n_NF2  = (1 if SOX2 == 0 else 0) if on("SOX2-|NF2") else 1  # baseline on if not repressed

    vmem_mst = (VMEM == 0) if on("VMEM-|MST") else True
    camk_act = (CAMK == 1) if on("CAMK->MST") else False
    nf2_actM = (NF2 == 1) if on("NF2->MST") else False
    n_MST = 1 if (FAT1 == 1 and vmem_mst and (camk_act or nf2_actM)) else 0

    mst_actL  = (MST == 1) if on("MST->LATS") else False
    nf2_actL  = (NF2 == 1) if on("NF2->LATS") else False
    gjic_actL = (GJIC == 1) if on("GJIC->LATS") else False
    not_piezo = (not (PIEZO == 1 and VMEM == 1)) if on("PIEZO-|LATS") else True
    n_LATS = 1 if ((mst_actL or nf2_actL or gjic_actL) and not_piezo) else 0

    n_YAP  = 1 if LATS == 0 else 0                       # core inhibition, always on
    n_TEAD = (1 if YAP == 1 else 0) if on("YAP->TEAD") else 0
    n_SOX2 = (1 if TEAD == 1 else 0) if on("TEAD->SOX2") else 0

    return (n_VMEM, n_GJIC, n_SRC, n_CAMK, n_NF2, n_MST, n_LATS, n_YAP, n_TEAD, n_SOX2)

def attractors(STIFF, ARE, FAT1, disabled=frozenset()):
    """Enumerate synchronous attractors and their basin sizes over all 2^10 states."""
    succ = {}
    states = [tuple(b) for b in product([0, 1], repeat=len(NODES))]
    for s in states:
        succ[s] = step(s, STIFF, ARE, FAT1, disabled)
    # find attractor (cycle) reached from each state
    basin = {}      # attractor-key -> count
    members = {}    # attractor-key -> tuple of states in the cycle
    cache = {}      # state -> attractor-key
    for s0 in states:
        path = []
        seen = {}
        s = s0
        while s not in cache and s not in seen:
            seen[s] = len(path)
            path.append(s)
            s = succ[s]
        if s in cache:
            key = cache[s]
        else:
            # found a new cycle starting where we re-met `s`
            start = seen[s]
            cycle = tuple(sorted(path[start:]))
            key = cycle
            members[key] = cycle
        for st in path:
            cache[st] = key
        basin[key] = basin.get(key, 0)
    # recount basins
    basin = {}
    for s0 in states:
        basin[cache[s0]] = basin.get(cache[s0], 0) + 1
    return members, basin

def classify(attr_key):
    """Label an attractor by the YAP/SOX2 state of its (first) point."""
    pt = attr_key[0]
    yap, sox2 = pt[IDX["YAP"]], pt[IDX["SOX2"]]
    kind = "cyclic" if len(attr_key) > 1 else "fixed"
    if len(attr_key) > 1:
        return f"{kind}(len{len(attr_key)})"
    if yap == 1 and sox2 == 1:
        return "CSC"
    if yap == 0:
        return "DIFF"
    return "intermediate"

SCEN = [
    ("Normal",              0, 0, 1),
    ("FAT1 loss",           0, 0, 0),
    ("Arecoline only",      0, 1, 1),
    ("OSF stiffness only",  1, 0, 1),
    ("Betel quid (full)",   1, 1, 1),
    ("Betel quid + FAT1lo", 1, 1, 0),
]

import random

def fixed_points(STIFF, ARE, FAT1, disabled=frozenset()):
    """Exact fixed points (update-scheme independent)."""
    fps = []
    for s in product([0, 1], repeat=len(NODES)):
        if step(s, STIFF, ARE, FAT1, disabled) == s:
            fps.append(s)
    return fps

def async_basins(STIFF, ARE, FAT1, disabled=frozenset(), n=4000, budget=400, seed=0):
    """Estimate basins under random-asynchronous update (removes sync cycles)."""
    rng = random.Random(seed)
    fps = set(fixed_points(STIFF, ARE, FAT1, disabled))
    tally = {}
    unresolved = 0
    for _ in range(n):
        s = tuple(rng.randint(0, 1) for _ in NODES)
        for _ in range(budget):
            if s in fps:
                break
            tgt = step(s, STIFF, ARE, FAT1, disabled)
            diff = [i for i in range(len(NODES)) if tgt[i] != s[i]]
            if not diff:
                break
            i = rng.choice(diff)
            s = s[:i] + (tgt[i],) + s[i+1:]
        if s in fps:
            tally[classify((s,))] = tally.get(classify((s,)), 0) + 1
        else:
            unresolved += 1
    return tally, unresolved, fps

def scenario_report():
    print("=" * 72)
    print("SCENARIO BIFURCATION  (asynchronous basins, % of 4000 random inits)")
    print("=" * 72)
    for name, st, ar, fa in SCEN:
        tally, unresolved, fps = async_basins(st, ar, fa)
        total = sum(tally.values()) + unresolved
        labs = sorted(tally.items(), key=lambda x: -x[1])
        summary = ", ".join(f"{lab} {100*c/total:.0f}%" for lab, c in labs)
        if unresolved:
            summary += f", unresolved {100*unresolved/total:.0f}%"
        verdict = "MONOSTABLE" if len(tally) <= 1 else "BISTABLE"
        print(f"  {name:22s} -> {verdict:10s} | {summary}")
    print()

def edge_ranking():
    """KO each edge under NORMAL conditions. CSC/DIFF existence is exact (fixed points);
    DIFF basin uses asynchronous estimation. Edges whose KO abolishes the CSC fixed
    point are load-bearing for the disease state (highest-value targets/tests)."""
    base_fps = {classify((s,)) for s in fixed_points(0, 0, 1)}
    print("=" * 72)
    print("LOAD-BEARING EDGE ANALYSIS  (single edge KO, Normal conditions)")
    print(f"  baseline fixed points: {sorted(base_fps)}")
    print("=" * 72)
    rows = []
    for e in EDGES:
        d = frozenset({e})
        fps = {classify((s,)) for s in fixed_points(0, 0, 1, disabled=d)}
        tally, unresolved, _ = async_basins(0, 0, 1, disabled=d, n=2000, seed=1)
        tot = sum(tally.values()) + unresolved
        diff_pct = 100 * tally.get("DIFF", 0) / tot if tot else 0
        csc = "CSC" in fps
        diff = "DIFF" in fps
        if not csc and diff:
            cat, eff = 0, "** ABOLISHES CSC fixed point (collapses disease state)"
        elif csc and not diff:
            cat, eff = 3, "abolishes DIFF (locks CSC)"
        elif not csc and not diff:
            cat, eff = 1, "no classical fixed point"
        else:
            cat, eff = 2, f"both persist; DIFF basin {diff_pct:.0f}%"
        rows.append((cat, diff_pct, e, eff))
    rows.sort(key=lambda r: (r[0], -r[1]))
    for cat, dp, e, eff in rows:
        print(f"  {e:14s} {eff}")
    print()

if __name__ == "__main__":
    scenario_report()
    edge_ranking()
