"""
gjic_lattice.py — GJIC-coupled multicellular lattice extension of the
validated single-cell Hippo-YAP three-pillar Boolean model.

Motivation
----------
The review accompanying Acharya et al. asserts, in prose only, that intact
gap-junctional intercellular communication (GJIC) provides *collective
bioelectric error-correction*: a cell drifting into an aberrant depolarised
Vmem state is pulled back by its junction-competent neighbours, and when GJIC
fragments, local clusters sustain aberrant states independently of
tissue-level cues. The single-cell model of the manuscript has no formal
counterpart for this claim. This module supplies one.

Every cell runs the *unmodified* single-cell rule set imported from
`convergence_model` (checked node-by-node in `check_rule_parity`). Two of the
ten nodes are given an explicit non-cell-autonomous ("junctional") arm; both
arms vanish identically at coupling strength c = 0, so the lattice reduces
exactly to 900 independent copies of the published model.

Coupling rule (graded transjunctional conductance)
--------------------------------------------------
Moore (8-cell) neighbourhood, periodic boundaries. Let cell i have
cell-autonomous rule values rule_V(i), rule_G(i) from convergence_model, and
let g_i = #{j in N(i) : GJIC_j = 1} be its count of junction-competent
apposed neighbours.

1. Vmem arm (electrotonic equalisation). Gap junctions are ohmic, so a
   coupled cell's membrane potential relaxes toward that of the syncytium it
   belongs to. Current flow requires open channels on BOTH sides, so the arm
   is gated on the focal cell's own junctions being intact (no junction, no
   coupling) and on it having at least one junction-competent neighbour:

       eligible_V(i)  = (GJIC_i = 1) and (g_i >= 1)
       v_neigh(i)     = mean Vmem over {j in N(i) : GJIC_j = 1}
       drive_V(i)     = (1 - c) * rule_V(i) + c * v_neigh(i)
       Vmem_i         <- 1 if drive_V(i) > 0.5 else 0      (if eligible)
                      <- rule_V(i)                          (otherwise)

2. GJIC arm (partner-dependence of junctional plaques). A gap junction is a
   pairwise structure: a hemichannel is only stabilised at a membrane where
   the apposed cell also presents connexin. Junctional status is therefore
   partly set by the neighbourhood in both directions - a junction-closed
   cell abutting an open field can re-nucleate plaques, and a cell with no
   competent partner cannot maintain junctions however low its own Src
   activity:

       drive_G(i) = (1 - c) * rule_G(i) + c * (g_i / 8)
       GJIC_i     <- 1 if drive_G(i) > 0.5 else 0

c interpolates between two limits with no free parameters: c = 0 is the
published cell-autonomous model, c = 1 is pure neighbourhood-majority voting
on the two junctional nodes. All eight remaining nodes are cell-autonomous at
every c.

Why graded rather than stochastic override
------------------------------------------
A rule of the form "with probability c, use the neighbourhood majority"
(`mode="stochastic"`) leaves the set of lattice fixed points independent of c:
for any c > 0 the override eventually fires, so c rescales relaxation rate
only and the long-time attractor is the same as at c = 1. The graded form
above makes c a genuine bifurcation parameter, and is the discrete limit of
ohmic transjunctional current. Both are implemented; `mode="stochastic"` is
retained only to demonstrate that degeneracy.

Update scheme
-------------
Per-cell random-asynchronous, vectorised across cells. At each micro-step,
every cell independently identifies the set of its nodes whose value would
change and flips one of them chosen uniformly at random; cells already at a
local fixed point do nothing. Within any single cell this is *exactly* the
scheme of `convergence_model.Model.run_async` (random changing node, exact
fixed-point termination), so at c = 0 the lattice is 900 statistically
independent replicates of the published model and reproduces its basin
partition. Relaxation halts when no cell has a changing node.
"""
import numpy as np

import convergence_model as cm

NODES = cm.NODES
IDX = cm.IDX
NN = len(NODES)

_ROLLS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
K_NEIGH = len(_ROLLS)


def _nsum(a):
    """Sum of a field over the periodic Moore-8 neighbourhood."""
    out = np.zeros(a.shape, dtype=np.int16 if np.issubdtype(a.dtype, np.integer)
                   else np.float64)
    for dx, dy in _ROLLS:
        out += np.roll(np.roll(a, dx, axis=0), dy, axis=1)
    return out


class Lattice:
    """L x L lattice of the validated single-cell model, GJIC-coupled.

    Parameters
    ----------
    L : int              lattice side (periodic)
    c : float            junctional coupling strength in [0, 1]
    stiff, are, fat1     exogenous inputs, uniform across the tissue
    clamp : dict         nodes held fixed tissue-wide (therapy)
    ko : set             regulatory edges disabled tissue-wide
    mode : str           "graded" (default) or "stochastic"
    """

    def __init__(self, L=30, c=0.0, stiff=0, are=0, fat1=1,
                 clamp=None, ko=(), mode="graded"):
        self.L = int(L)
        self.c = float(c)
        self.stiff, self.are, self.fat1 = int(stiff), int(are), int(fat1)
        self.piezo = int(stiff)
        self.clamp = dict(clamp or {})
        self.ko = set(ko)
        self.mode = mode
        self.S = np.zeros((self.L, self.L, NN), dtype=np.int8)

    # ------------------------------------------------------------ edge gating
    def _v(self, edge, value, identity):
        return identity if edge in self.ko else value

    # ------------------------------------------------------------ rule fields
    def _autonomous(self, node):
        """Cell-autonomous target field for `node`, identical to
        convergence_model.Model.rule evaluated cellwise."""
        S = self.S
        Vmem = S[..., 0]; GJIC = S[..., 1]; Src = S[..., 2]; CaMKII = S[..., 3]
        NF2 = S[..., 4]; MST = S[..., 5]; LATS = S[..., 6]; YAP = S[..., 7]
        TEAD = S[..., 8]; SOX2 = S[..., 9]
        one = np.ones_like(Vmem)

        if node == "Vmem":
            a = self._v("ARE->Vmem", self.are * one, 0 * one)
            g = self._v("GJIC-|Vmem", GJIC, one)
            return ((a != 0) | (g == 0)).astype(np.int8)
        if node == "Src":
            return self._v("YAP->Src", YAP, 0 * one).astype(np.int8)
        if node == "GJIC":
            sr = self._v("Src-|GJIC", Src, 0 * one)
            vm = self._v("Vmem-|GJIC", Vmem, 0 * one)
            return ((sr == 0) & (vm == 0)).astype(np.int8)
        if node == "CaMKII":
            return self._v("GJIC->CaMKII", GJIC, 0 * one).astype(np.int8)
        if node == "NF2":
            sx = self._v("SOX2-|NF2", SOX2, 0 * one)
            return (sx == 0).astype(np.int8)
        if node == "MST":
            f = self._v("FAT1->MST", self.fat1 * one, one)
            vm = self._v("Vmem-|MST", Vmem, 0 * one)
            ca = self._v("CaMKII->MST", CaMKII, 0 * one)
            nf = self._v("NF2->MST", NF2, 0 * one)
            return ((f != 0) & (vm == 0) & ((ca != 0) | (nf != 0))).astype(np.int8)
        if node == "LATS":
            m = self._v("MST->LATS", MST, 0 * one)
            nf = self._v("NF2->LATS", NF2, 0 * one)
            g = self._v("GJIC->LATS", GJIC, 0 * one)
            pz = self._v("Piezo-|LATS", self.piezo * one, 0 * one)
            act = (m != 0) | (nf != 0) | (g != 0)
            inh = (pz != 0) & (Vmem != 0)
            return (act & ~inh).astype(np.int8)
        if node == "YAP":
            la = self._v("LATS-|YAP", LATS, 0 * one)
            return (la == 0).astype(np.int8)
        if node == "TEAD":
            return self._v("YAP->TEAD", YAP, 0 * one).astype(np.int8)
        if node == "SOX2":
            return self._v("TEAD->SOX2", TEAD, 0 * one).astype(np.int8)
        raise KeyError(node)

    def _junctional(self, node, rng=None):
        """Target field for `node` including the junctional arm."""
        rule = self._autonomous(node)
        c = self.c
        if c <= 0.0 or node not in ("Vmem", "GJIC"):
            return rule
        GJIC = self.S[..., 1]
        g = _nsum(GJIC).astype(np.float64)

        if node == "GJIC":
            frac = g / K_NEIGH
            if self.mode == "graded":
                drive = (1.0 - c) * rule + c * frac
                return (drive > 0.5).astype(np.int8)
            maj = (frac > 0.5).astype(np.int8)
            hit = rng.random(rule.shape) < c
            return np.where(hit, maj, rule).astype(np.int8)

        # node == "Vmem": electrotonic arm, gated on own junctions being open
        Vmem = self.S[..., 0]
        vsum = _nsum((Vmem * GJIC).astype(np.int16)).astype(np.float64)
        elig = (GJIC == 1) & (g >= 1)
        vneigh = np.divide(vsum, g, out=np.zeros_like(vsum), where=g > 0)
        if self.mode == "graded":
            drive = (1.0 - c) * rule + c * vneigh
            coupled = (drive > 0.5).astype(np.int8)
        else:
            maj = (vneigh > 0.5).astype(np.int8)
            hit = rng.random(rule.shape) < c
            coupled = np.where(hit, maj, rule).astype(np.int8)
        return np.where(elig, coupled, rule).astype(np.int8)

    def targets(self, rng=None):
        """All ten target fields, stacked (L, L, 10)."""
        out = np.empty_like(self.S)
        for i, n in enumerate(NODES):
            if n in self.clamp:
                out[..., i] = self.clamp[n]
            else:
                out[..., i] = self._junctional(n, rng)
        return out

    # -------------------------------------------------------------- dynamics
    def run(self, rng, max_micro=3000):
        """Per-cell random-asynchronous relaxation to a lattice fixed point.

        Each micro-step: compute all ten target fields, and in every cell
        that has at least one changing node, flip one such node chosen
        uniformly at random. Returns the number of micro-steps taken;
        equality with `max_micro` flags non-convergence.
        """
        for step in range(1, max_micro + 1):
            T = self.targets(rng)
            chg = (T != self.S)                      # (L, L, 10)
            k = chg.sum(axis=2)
            if not k.any():
                return step - 1
            # uniform choice among each cell's changing nodes
            r = rng.random(self.S.shape) * chg       # zero for non-changing
            pick = np.argmax(r, axis=2)              # (L, L)
            act = k > 0
            ii, jj = np.nonzero(act)
            nn = pick[ii, jj]
            self.S[ii, jj, nn] = T[ii, jj, nn]
        return max_micro

    # ---------------------------------------------------- initial conditions
    def seed_random(self, rng):
        """Every node of every cell independent Bernoulli(1/2)."""
        self.S = rng.integers(0, 2, (self.L, self.L, NN)).astype(np.int8)
        return self

    def seed_mixture(self, p_csc, rng, csc_state=None, diff_state=None):
        """Fraction p_csc of cells at the CSC attractor, rest at DIFF,
        randomly placed (well-mixed)."""
        csc = np.array(csc_state if csc_state is not None else CSC_STATE, np.int8)
        dif = np.array(diff_state if diff_state is not None else DIFF_STATE, np.int8)
        mask = rng.random((self.L, self.L)) < p_csc
        self.S = np.where(mask[..., None], csc, dif).astype(np.int8)
        return self

    def seed_block(self, side, rng=None, csc_state=None, diff_state=None):
        """A single compact side x side CSC block in an otherwise DIFF tissue."""
        csc = np.array(csc_state if csc_state is not None else CSC_STATE, np.int8)
        dif = np.array(diff_state if diff_state is not None else DIFF_STATE, np.int8)
        self.S = np.tile(dif, (self.L, self.L, 1)).astype(np.int8)
        if side > 0:
            o = (self.L - side) // 2
            self.S[o:o + side, o:o + side, :] = csc
        return self

    # ---------------------------------------------------------- observables
    def phenotype_field(self):
        """0 = DIFF, 1 = CSC, 2 = intermediate."""
        yap = self.S[..., IDX["YAP"]]
        sox2 = self.S[..., IDX["SOX2"]]
        out = np.full(yap.shape, 2, dtype=np.int8)
        out[yap == 0] = 0
        out[(yap == 1) & (sox2 == 1)] = 1
        return out

    def csc_field(self):
        return (self.phenotype_field() == 1).astype(np.int8)


# ------------------------------------------------- canonical attractor states
def _canonical_states():
    """The fixed points of the published model under normal inputs, obtained
    by exact enumeration - nothing hardcoded.

    Enumeration returns three: two DIFF states and one CSC state (asynchronous
    basins 0.284 / 0.395 / 0.321, i.e. 68 pct DIFF vs 32 pct CSC, reproducing
    the published bistable partition). The two DIFF states differ in their
    junctional/bioelectric configuration:

      DIFF_HEALTHY  Vmem=0, GJIC=1  - polarised, junction-competent epithelium
      DIFF_DEPOL    Vmem=1, GJIC=0  - depolarised and junction-isolated, yet
                                      still YAP-off (LATS held on by NF2)

    DIFF_HEALTHY is the reference normal tissue state for the lattice, because
    it is the only attractor that presents open junctions and can therefore
    participate in a syncytium at all. DIFF_DEPOL is the aberrant-Vmem state
    that the review claims neighbours should correct, and is used as such.
    """
    fps = cm.Model(0, 0, 1).fixed_points()
    diff = [f for f in fps if cm.phenotype(f) == "DIFF"]
    csc = [f for f in fps if cm.phenotype(f) == "CSC"]
    assert len(csc) == 1 and len(diff) == 2, (len(diff), len(csc))
    healthy = [f for f in diff if f[IDX["Vmem"]] == 0 and f[IDX["GJIC"]] == 1]
    depol = [f for f in diff if not (f[IDX["Vmem"]] == 0 and f[IDX["GJIC"]] == 1)]
    assert len(healthy) == 1 and len(depol) == 1
    return healthy[0], depol[0], csc[0]


DIFF_STATE, DIFF_DEPOL_STATE, CSC_STATE = _canonical_states()


# --------------------------------------------------------------- spatial stats
def morans_i(z):
    """Global Moran's I with binary periodic Moore-8 weights.

    Returns NaN for a homogeneous field (zero variance), where the statistic
    is undefined.
    """
    z = z.astype(np.float64)
    n = z.size
    zc = z - z.mean()
    denom = (zc ** 2).sum()
    if denom <= 0:
        return np.nan
    num = float((zc * _nsum(zc)).sum())
    W = K_NEIGH * n
    return (n / W) * num / denom


def clusters(field):
    """Connected components of the 1-cells of `field` under periodic
    4-connectivity. Returns a list of component sizes."""
    L0, L1 = field.shape
    lab = -np.ones((L0, L1), dtype=np.int64)
    sizes = []
    cid = 0
    for i in range(L0):
        for j in range(L1):
            if field[i, j] != 1 or lab[i, j] >= 0:
                continue
            stack = [(i, j)]
            lab[i, j] = cid
            sz = 0
            while stack:
                a, b = stack.pop()
                sz += 1
                for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    p, q = (a + da) % L0, (b + db) % L1
                    if field[p, q] == 1 and lab[p, q] < 0:
                        lab[p, q] = cid
                        stack.append((p, q))
            sizes.append(sz)
            cid += 1
    return sizes


def cluster_stats(field):
    sz = clusters(field)
    if not sz:
        return dict(n_clusters=0, mean_cluster=0.0, max_cluster=0)
    return dict(n_clusters=len(sz), mean_cluster=float(np.mean(sz)),
                max_cluster=int(max(sz)))


# ---------------------------------------------------------------- validation
def check_rule_parity(n_states=2000, seed=7):
    """Assert the vectorised cell-autonomous rules reproduce
    convergence_model.Model.rule exactly, over random states and all
    input scenarios."""
    rng = np.random.default_rng(seed)
    bad = 0
    for (st, ar, fa) in cm.SCENARIOS.values():
        m = cm.Model(st, ar, fa)
        lat = Lattice(L=1, c=0.0, stiff=st, are=ar, fat1=fa)
        for _ in range(n_states // len(cm.SCENARIOS)):
            s = tuple(int(b) for b in rng.integers(0, 2, NN))
            lat.S = np.array(s, np.int8).reshape(1, 1, NN)
            tgt = lat.targets(rng)[0, 0, :]
            ref = m.step_sync(s)
            if tuple(int(x) for x in tgt) != tuple(ref):
                bad += 1
    return bad
