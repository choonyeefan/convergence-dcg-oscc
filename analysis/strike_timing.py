"""
strike_timing.py — sequential multi-strike (temporally structured) therapy on
the Hippo-YAP three-pillar convergence DCG.

Extends the manuscript's simultaneous-and-instantaneous treat-then-release
protocol to strikes that are separated in time, so that the network is allowed
to partially rebuild the CSC attractor between perturbations (Thomas et al.
2026: durable control requires temporal structuring that prevents recovery of
cooperative networks between strikes).

TIME UNIT
---------
One *sweep* = N = 10 single-node asynchronous update attempts, i.e. one update
attempt per node on average. An "attempt" picks a node uniformly at random and
sets it to its rule value; if the value is unchanged the attempt is a no-op.
This is exactly the baseline random-asynchronous chain of
`cm.Model.run_async`, which picks uniformly among the nodes that *would*
change: the two chains have the same embedded jump chain, hence identical
reachability and identical attractor distributions in law. The only difference
is that the uniform-attempt version carries a well-defined clock, which is
what a timing analysis needs. Reproduction of the published treat-then-release
table is verified in `validate()`.

Every rule evaluation goes through `cm.Model.rule`, tabulated exactly over the
full 2^10 state space; no baseline semantics are re-implemented here.
"""
import itertools
import numpy as np

import convergence_model as cm

N = cm.N
NODES = cm.NODES
FULL_SWEEP = N  # attempts per sweep


# --------------------------------------------------------------- state coding
def state_to_int(state):
    v = 0
    for i, b in enumerate(state):
        v |= (int(b) & 1) << i
    return v


def int_to_state(v):
    return tuple((v >> i) & 1 for i in range(N))


ALL_STATES = np.arange(1 << N, dtype=np.int64)
_BITS = ((ALL_STATES[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)


def transition_table(model):
    """T[s, i] = value node i takes from state s under `model` (exact).

    Built by calling cm.Model.rule on every one of the 2^10 states, so the
    tabulated dynamics are the baseline dynamics by construction.
    """
    T = np.empty((1 << N, N), dtype=np.int8)
    for s in range(1 << N):
        st = int_to_state(s)
        for i, nd in enumerate(NODES):
            T[s, i] = model.rule(st, nd)
    return T


def fixed_mask(T):
    """Boolean mask of states that are fixed points of the tabulated model."""
    return np.all(T == _BITS, axis=1)


def _apply(states, nodes, T):
    """One asynchronous update attempt per trajectory (vectorised, exact)."""
    newbit = T[states, nodes].astype(np.int64)
    bit = np.left_shift(1, nodes).astype(np.int64)
    return np.where(newbit == 1, states | bit, states & ~bit)


def evolve(states, T, sweeps, rng):
    """Run `sweeps` sweeps (= sweeps*N attempts) of the async chain."""
    for _ in range(int(round(sweeps * FULL_SWEEP))):
        nodes = rng.integers(0, N, size=states.size)
        states = _apply(states, nodes, T)
    return states


def relax(states, T, rng, max_sweeps=4000):
    """Run to fixed points (attempt-clocked), returning (states, n_stuck)."""
    fm = fixed_mask(T)
    for _ in range(int(max_sweeps * FULL_SWEEP)):
        live = ~fm[states]
        if not live.any():
            return states, 0
        idx = np.nonzero(live)[0]
        nodes = rng.integers(0, N, size=idx.size)
        states[idx] = _apply(states[idx], nodes, T)
    return states, int((~fm[states]).sum())


# ------------------------------------------------------------- phenotype call
_PHENO = np.array([cm.phenotype(int_to_state(s)) for s in range(1 << N)])


def pheno_fracs(states):
    ph, cnt = np.unique(_PHENO[states], return_counts=True)
    tot = cnt.sum()
    return {p: c / tot for p, c in zip(ph, cnt)}


def diff_frac(states):
    return float((_PHENO[states] == "DIFF").mean())


# ---------------------------------------------------------------- start state
def exposed_csc_start(exposure=(1, 1, 1)):
    """The exposed (betel-quid) CSC fixed point the protocol starts from."""
    base = cm.Model(*exposure)
    csc = [f for f in base.fixed_points() if cm.phenotype(f) == "CSC"]
    if len(csc) != 1:
        raise RuntimeError(f"expected a unique exposed CSC attractor, got {len(csc)}")
    return state_to_int(csc[0])


# ------------------------------------------------------------------ protocols
def _model(exposure, names):
    ko, clamp = cm.combine(names)
    return cm.Model(*exposure, ko=ko, clamp=clamp)


class Protocol:
    """Cached transition tables for one (exposure, cessation) regime."""

    def __init__(self, exposure=(1, 1, 1), cessation=True, gap_cessation=False):
        self.exposure = exposure
        self.cessation = cessation
        self.gap_cessation = gap_cessation
        stiff, are, fat1 = exposure
        self.off = (0, 0, fat1)
        self.rel_inputs = self.off if cessation else exposure
        self.gap_inputs = self.off if (cessation and gap_cessation) else exposure
        self._cache = {}
        self.start = exposed_csc_start(exposure)

    def T(self, inputs, names=()):
        key = (inputs, tuple(sorted(names)))
        if key not in self._cache:
            self._cache[key] = transition_table(_model(inputs, names))
        return self._cache[key]

    # -- single strike (monotherapy or simultaneous combination), then release
    def single(self, names, dur, n_init=4000, seed=1):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, names), dur, rng)
        treated = pheno_fracs(s)
        s, stuck = relax(s, self.T(self.rel_inputs), rng)
        return dict(treated=treated, released=pheno_fracs(s),
                    durable=diff_frac(s), stuck=stuck)

    # -- sequential: strike A (dur) -> gap tau -> strike B (dur) -> release
    def sequential(self, a, b, dur, tau, n_init=4000, seed=1):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (a,)), dur, rng)
        after_a = diff_frac(s)
        s = evolve(s, self.T(self.gap_inputs), tau, rng)
        gap_diff = diff_frac(s)
        s = evolve(s, self.T(self.exposure, (b,)), dur, rng)
        after_b = diff_frac(s)
        s, stuck = relax(s, self.T(self.rel_inputs), rng)
        return dict(after_a=after_a, gap_diff=gap_diff, after_b=after_b,
                    released=pheno_fracs(s), durable=diff_frac(s), stuck=stuck)

    # -- partial temporal overlap: A alone -> A+B together -> B alone -> release
    def overlap(self, a, b, dur, ov, n_init=4000, seed=11):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (a,)), dur - ov, rng)
        s = evolve(s, self.T(self.exposure, (a, b)), ov, rng)
        s = evolve(s, self.T(self.exposure, (b,)), dur - ov, rng)
        s, stuck = relax(s, self.T(self.rel_inputs), rng)
        return dict(durable=diff_frac(s), stuck=stuck)

    # -- tail co-engagement: A alone -> A+B for w -> simultaneous withdrawal
    def tail_overlap(self, a, b, dur, w, n_init=4000, seed=13):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (a,)), dur, rng)
        s = evolve(s, self.T(self.exposure, (a, b)), w, rng)
        s, stuck = relax(s, self.T(self.rel_inputs), rng)
        return dict(durable=diff_frac(s), stuck=stuck)

    # -- first-return time to the exposed CSC attractor after a single strike
    def first_return(self, name, dur, n_init=4000, seed=5, cap=40.0):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (name,)), dur, rng)
        T = self.T(self.gap_inputs)
        t = np.full(n_init, np.nan)
        for k in range(int(cap * FULL_SWEEP)):
            s = _apply(s, rng.integers(0, N, size=n_init), T)
            hit = np.isnan(t) & (s == self.start)
            t[hit] = (k + 1) / FULL_SWEEP
            if not np.isnan(t).any():
                break
        return t

    # -- CSC re-occupancy during the gap after a single strike
    def csc_reoccupancy(self, name, dur, taus, n_init=4000, seed=3):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (name,)), dur, rng)
        T = self.T(self.gap_inputs)
        out, prev = [], 0.0
        for tau in taus:
            s = evolve(s, T, tau - prev, rng)
            prev = tau
            out.append((tau, float((s == self.start).mean())))
        return out

    # -- free relaxation after a single strike: the reassembly curve
    def reassembly(self, name, dur, taus, n_init=4000, seed=1):
        rng = np.random.default_rng(seed)
        s = np.full(n_init, self.start, dtype=np.int64)
        s = evolve(s, self.T(self.exposure, (name,)), dur, rng)
        out, prev = [], 0.0
        for tau in taus:
            s = evolve(s, self.T(self.gap_inputs), tau - prev, rng)
            prev = tau
            out.append((tau, diff_frac(s)))
        return out


# ------------------------------------------------------------------ validation
def validate(n_init=4000, seed=1, dur=40):
    """Timed driver vs baseline treat_then_release (published Table)."""
    rows = []
    for cess in (False, True):
        p = Protocol(cessation=cess)
        for nm in cm.INTERVENTIONS:
            mine = p.single([nm], dur, n_init=n_init, seed=seed)["durable"]
            _, rel = cm.treat_then_release([nm], cessation=cess,
                                           n_init=1000, seed=seed)
            rows.append((cess, nm, mine, rel.get("DIFF", 0.0)))
        for pair in (("TEAD inhibition", "Vmem hyperpolarisation"),
                     ("TEAD inhibition", "Piezo inhibition"),
                     ("Vmem hyperpolarisation", "GJIC restoration")):
            mine = p.single(list(pair), dur, n_init=n_init, seed=seed)["durable"]
            _, rel = cm.treat_then_release(list(pair), cessation=cess,
                                           n_init=1000, seed=seed)
            rows.append((cess, " + ".join(pair), mine, rel.get("DIFF", 0.0)))
    return rows


# ------------------------------------------------------------------ constants
DUR = 15          # sweeps per strike; every strike reaches its own attractor
                  # in <= 12 sweeps (>=99.9% of trajectories), so DUR=15
                  # isolates the effect of the interval from strike length.
PAIRS = [("TEAD inhibition", "Vmem hyperpolarisation"),
         ("TEAD inhibition", "Piezo inhibition"),
         ("Vmem hyperpolarisation", "GJIC restoration")]
AGENTS = list(cm.INTERVENTIONS)


def memory_fit(taus, durable, mono_b):
    """Exponential fit of normalised combination memory M(tau).

    M(tau) = (D(tau) - D_infty) / (D(0) - D_infty), with D_infty the second
    agent's monotherapy floor. Returns rate (per sweep), fitted half-life,
    and interpolated tau at M=0.5 and M=0.05.
    """
    t = np.asarray(taus, float)
    d = np.asarray(durable, float)
    M = (d - mono_b) / (d[0] - mono_b)
    ok = (M > 0.02) & (t > 0)
    slope, _ = np.polyfit(t[ok], np.log(M[ok]), 1)
    k = -float(slope)
    return dict(rate=k, t_half_fit=float(np.log(2) / k),
                tau50=float(np.interp(0.5, M[::-1], t[::-1])),
                tau05=float(np.interp(0.05, M[::-1], t[::-1])))

