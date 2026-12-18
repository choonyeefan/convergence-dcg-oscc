"""
convergence_model.py — baseline Boolean + ODE instantiation of the Hippo-YAP
three-pillar convergence DCG.

Faithful reimplementation of the model specified in Tables M1/M2 of
Acharya et al. (computational companion). Ten dynamic nodes, three exogenous
inputs (STIFF, ARE, FAT1); Piezo1 activity is driven by stiffness and its
inhibitory arm on LATS is gated by Vmem.

All downstream extensions (multi-strike timing, critical slowing down,
EMT arm, GJIC-coupled lattice) import from this module so that every analysis
shares identical baseline logic.
"""
import itertools
import numpy as np

# ---------------------------------------------------------------- node order
NODES = ["Vmem", "GJIC", "Src", "CaMKII", "NF2", "MST", "LATS", "YAP", "TEAD", "SOX2"]
IDX = {n: i for i, n in enumerate(NODES)}
N = len(NODES)

# Regulatory edges, keyed by name, used for single-edge knockout experiments.
# Each edge is (source, target); disabling an edge clamps the source's
# contribution to that target's rule to its non-regulating value.
EDGES = [
    ("ARE->Vmem",      "ARE",    "Vmem"),
    ("GJIC-|Vmem",     "GJIC",   "Vmem"),
    ("Src-|GJIC",      "Src",    "GJIC"),     # Src->Cx43 closure
    ("Vmem-|GJIC",     "Vmem",   "GJIC"),
    ("YAP->Src",       "YAP",    "Src"),
    ("GJIC->CaMKII",   "GJIC",   "CaMKII"),
    ("SOX2-|NF2",      "SOX2",   "NF2"),
    ("FAT1->MST",      "FAT1",   "MST"),
    ("Vmem-|MST",      "Vmem",   "MST"),
    ("CaMKII->MST",    "CaMKII", "MST"),
    ("NF2->MST",       "NF2",    "MST"),
    ("MST->LATS",      "MST",    "LATS"),
    ("NF2->LATS",      "NF2",    "LATS"),
    ("GJIC->LATS",     "GJIC",   "LATS"),
    ("Piezo-|LATS",    "Piezo",  "LATS"),
    ("LATS-|YAP",      "LATS",   "YAP"),
    ("YAP->TEAD",      "YAP",    "TEAD"),
    ("TEAD->SOX2",     "TEAD",   "SOX2"),
]
EDGE_NAMES = [e[0] for e in EDGES]

SCENARIOS = {
    # name: (STIFF, ARE, FAT1)
    "Normal":                (0, 0, 1),
    "FAT1 loss":             (0, 0, 0),
    "Arecoline only":        (0, 1, 1),
    "OSF stiffness only":    (1, 0, 1),
    "Betel quid (full)":     (1, 1, 1),
    "Betel quid + FAT1 loss":(1, 1, 0),
}


class Model:
    """Boolean instantiation with optional edge knockouts and node clamps.

    Parameters
    ----------
    stiff, are, fat1 : int
        Exogenous inputs. Piezo := stiff.
    ko : set[str]
        Names of regulatory edges to disable.
    clamp : dict[str, int]
        Nodes held fixed at a value (therapy interventions).
    """

    def __init__(self, stiff=0, are=0, fat1=1, ko=(), clamp=None):
        self.stiff, self.are, self.fat1 = int(stiff), int(are), int(fat1)
        self.piezo = int(stiff)
        self.ko = set(ko)
        self.clamp = dict(clamp or {})

    # --- edge-aware accessors: return the value a source contributes to a
    # --- target, or the identity value for that rule if the edge is knocked out
    def _v(self, edge, value, identity):
        return identity if edge in self.ko else value

    def rule(self, state, node):
        """Value node would take given current state."""
        if node in self.clamp:
            return self.clamp[node]
        s = state
        Vmem, GJIC, Src, CaMKII = s[0], s[1], s[2], s[3]
        NF2, MST, LATS, YAP = s[4], s[5], s[6], s[7]
        TEAD, SOX2 = s[8], s[9]

        if node == "Vmem":
            # ARE or GJIC (buffering) loss depolarises
            a = self._v("ARE->Vmem", self.are, 0)
            g = self._v("GJIC-|Vmem", GJIC, 1)
            return int(bool(a) or not bool(g))
        if node == "Src":
            return self._v("YAP->Src", YAP, 0)
        if node == "GJIC":
            sr = self._v("Src-|GJIC", Src, 0)
            vm = self._v("Vmem-|GJIC", Vmem, 0)
            return int((not sr) and (not vm))
        if node == "CaMKII":
            return self._v("GJIC->CaMKII", GJIC, 0)
        if node == "NF2":
            sx = self._v("SOX2-|NF2", SOX2, 0)
            return int(not sx)
        if node == "MST":
            f = self._v("FAT1->MST", self.fat1, 1)
            vm = self._v("Vmem-|MST", Vmem, 0)
            ca = self._v("CaMKII->MST", CaMKII, 0)
            nf = self._v("NF2->MST", NF2, 0)
            return int(bool(f) and (not bool(vm)) and (bool(ca) or bool(nf)))
        if node == "LATS":
            m = self._v("MST->LATS", MST, 0)
            nf = self._v("NF2->LATS", NF2, 0)
            g = self._v("GJIC->LATS", GJIC, 0)
            pz = self._v("Piezo-|LATS", self.piezo, 0)
            act = bool(m) or bool(nf) or bool(g)
            inh = bool(pz) and bool(Vmem)
            return int(act and not inh)
        if node == "YAP":
            la = self._v("LATS-|YAP", LATS, 0)
            return int(not la)
        if node == "TEAD":
            return self._v("YAP->TEAD", YAP, 0)
        if node == "SOX2":
            return self._v("TEAD->SOX2", TEAD, 0)
        raise KeyError(node)

    def step_sync(self, state):
        return tuple(self.rule(state, n) for n in NODES)

    # ---------------------------------------------------------- fixed points
    def fixed_points(self):
        """Exact enumeration over the full 2^10 state space."""
        fps = []
        for bits in itertools.product((0, 1), repeat=N):
            if self.step_sync(bits) == bits:
                fps.append(bits)
        return fps

    # -------------------------------------------------------------- dynamics
    def run_async(self, state, rng, max_steps=4000):
        """Random-asynchronous update to a fixed point (or step cap).

        Termination is an exact fixed-point test: at each iteration the set of
        nodes whose value would change is computed, and one is chosen at
        random to update. When that set is empty the state is a genuine fixed
        point. (A probabilistic 'no change in k random picks' rule can halt
        short of a fixed point and leaves spurious residual attractors in
        monostable regimes.)
        """
        s = list(state)
        for _ in range(max_steps):
            t = tuple(s)
            changing = [i for i in range(N) if self.rule(t, NODES[i]) != s[i]]
            if not changing:
                return t
            i = changing[rng.integers(len(changing))]
            s[i] = self.rule(t, NODES[i])
        return tuple(s)

    def basins(self, n_init=4000, seed=0):
        """Asynchronous basin partition over random initial states."""
        rng = np.random.default_rng(seed)
        counts = {}
        for _ in range(n_init):
            init = tuple(int(b) for b in rng.integers(0, 2, N))
            att = self.run_async(init, rng)
            counts[att] = counts.get(att, 0) + 1
        return counts


# ------------------------------------------------------------- phenotype call
def phenotype(state):
    """CSC := YAP and SOX2; DIFF := not YAP; else intermediate."""
    yap, sox2 = state[IDX["YAP"]], state[IDX["SOX2"]]
    if yap and sox2:
        return "CSC"
    if not yap:
        return "DIFF"
    return "INT"


def classify(counts):
    """Collapse an attractor->count dict into phenotype fractions."""
    tot = sum(counts.values())
    out = {}
    for st, c in counts.items():
        out[phenotype(st)] = out.get(phenotype(st), 0) + c / tot
    return out


# ------------------------------------------------------------------- therapy
# Interventions mapped to drug classes, per Methods 2.3.
INTERVENTIONS = {
    "TEAD inhibition":      dict(ko={"YAP->TEAD"}),
    "GJIC restoration":     dict(clamp={"GJIC": 1}),
    "Vmem hyperpolarisation": dict(clamp={"Vmem": 0}),
    "Piezo inhibition":     dict(ko={"Piezo-|LATS"}),
}


def combine(names):
    ko, clamp = set(), {}
    for nm in names:
        spec = INTERVENTIONS[nm]
        ko |= set(spec.get("ko", ()))
        clamp.update(spec.get("clamp", {}))
    return ko, clamp


def treat_then_release(names, exposure=(1, 1, 1), cessation=False,
                       n_init=4000, seed=1):
    """Start from the exposed CSC attractor, treat, release, follow to a
    fixed point under continued exposure or cessation.

    Returns (treated_phenotypes, released_phenotypes).
    """
    rng = np.random.default_rng(seed)
    stiff, are, fat1 = exposure

    # exposed baseline attractor (start state)
    base = Model(stiff, are, fat1)
    start = base.run_async(tuple(int(b) for b in rng.integers(0, 2, N)), rng)
    if phenotype(start) != "CSC":
        # betel-quid exposure is monostable CSC; enforce it
        fps = [f for f in base.fixed_points() if phenotype(f) == "CSC"]
        start = fps[0]

    ko, clamp = combine(names)
    treated_model = Model(stiff, are, fat1, ko=ko, clamp=clamp)

    treated, released = {}, {}
    rel_inputs = (0, 0, fat1) if cessation else (stiff, are, fat1)
    rel_model = Model(*rel_inputs)
    for _ in range(n_init):
        t = treated_model.run_async(start, rng)
        treated[phenotype(t)] = treated.get(phenotype(t), 0) + 1 / n_init
        # release: therapy removed, network free to relax from treated state
        r = rel_model.run_async(t, rng)
        released[phenotype(r)] = released.get(phenotype(r), 0) + 1 / n_init
    return treated, released


# ----------------------------------------------------------------- ODE motif
def ode_rhs(x, D, beta, n=4, K=0.45, gamma=1.0):
    """dx/dt = D + beta * x^n/(K^n + x^n) - gamma*x"""
    return D + beta * x ** n / (K ** n + x ** n) - gamma * x


def ode_jac(x, D, beta, n=4, K=0.45, gamma=1.0):
    """d/dx of the RHS — the eigenvalue of the 1-D system."""
    num = beta * n * K ** n * x ** (n - 1)
    den = (K ** n + x ** n) ** 2
    return num / den - gamma


def steady_states(D, beta, n=4, K=0.45, gamma=1.0, grid=4001, xmax=None):
    """All roots of the RHS on [0, xmax], with stability flags."""
    if xmax is None:
        xmax = (D + beta) / gamma * 1.05 + 0.1
    xs = np.linspace(0, xmax, grid)
    f = ode_rhs(xs, D, beta, n, K, gamma)
    # vectorised bracket detection, then vectorised bisection on all brackets
    sign_change = np.nonzero(f[:-1] * f[1:] < 0)[0]
    lo, hi = xs[sign_change].copy(), xs[sign_change + 1].copy()
    flo = ode_rhs(lo, D, beta, n, K, gamma)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fmid = ode_rhs(mid, D, beta, n, K, gamma)
        left = flo * fmid <= 0
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
        flo = np.where(left, flo, fmid)
    roots = list(0.5 * (lo + hi))
    roots += [xs[i] for i in np.nonzero(f == 0.0)[0]]
    roots.sort()
    return [(float(r), bool(ode_jac(r, D, beta, n, K, gamma) < 0)) for r in roots]
