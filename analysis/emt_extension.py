"""
emt_extension.py — EMT arm and subclone structure for the Hippo-YAP
three-pillar convergence DCG.

Motivation (Su et al. 2025, J Dent Sci 20:2283-2291): microfluidic single-cell
isolation of 5-FU-pulsed SCC25 yielded THREE clonally stable, morphologically
distinct subclones (Holoclone / Meroclone / Paraclone) from one genotype, in
addition to the parental bulk. Holoclone and Paraclone are OCT4/SOX2-high,
ABCB1/ABCG2-high, E-cadherin-low, Vimentin/Twist-high; Meroclone is
intermediate in stemness with only a modest efflux change.

This module EXTENDS the validated baseline (convergence_model.py) without
altering it: three new dynamic nodes (TWIST, CDH1, OCT4) and six new edges,
switchable so that every claim can be attributed to a specific edge set.

    Variant A  "EMT"          : TWIST/CDH1 module + CDH1->GJIC        (12 nodes)
    Variant B  "EMT+OCT4"     : A + OCT4-SOX2 autoregulatory loop     (13 nodes)
    Variant C  "EMT+OCT4+T2S" : B + candidate TWIST->OCT4 edge        (13 nodes)

EDGE PROVENANCE — every new edge is flagged. None of them is validated in
oral epithelium in the sense the manuscript uses for the baseline edges; the
fourth loop L4 and the fifth loop L5 are STRUCTURAL PREDICTIONS.
"""
import itertools
import numpy as np
import convergence_model as cm

BASE = cm.NODES                                   # 10 validated nodes
EMT_NODES = ["TWIST", "CDH1"]
STEM_NODES = ["OCT4"]


def node_list(variant="EMT+OCT4"):
    if variant == "EMT":
        return list(BASE) + EMT_NODES
    return list(BASE) + EMT_NODES + STEM_NODES


# ---------------------------------------------------------------- new edges
# (name, source, target, loop, status, provenance)
NEW_EDGES = [
    ("TEAD->TWIST",  "TEAD",  "TWIST", "L4",
     "prediction (mechanism documented outside oral epithelium)",
     "YAP/TEAD transcriptional induction of TWIST1; motivated by elevated "
     "Twist in Su 2025 Holoclone/Paraclone."),
    ("CaMKII-|TWIST", "CaMKII", "TWIST", "L4",
     "PREDICTION (novel in this network)",
     "Gap-junction/Cx43-dependent Ca2+-CaMKII signalling restrains the EMT "
     "program; this is the edge that couples the EMT arm to the GJIC pillar."),
    ("TWIST->TWIST", "TWIST", "TWIST", "L4a",
     "prediction (canonical EMT-toggle motif)",
     "Self-sustaining arm of the TWIST/CDH1 double-negative switch: once "
     "junctional E-cadherin is lost, released beta-catenin/Wnt signalling "
     "maintains TWIST independently of TEAD. Gated by CDH1 (see CDH1-|TWIST)."),
    ("CDH1-|TWIST",  "CDH1",  "TWIST", "L4a",
     "prediction (canonical EMT-toggle motif)",
     "E-cadherin sequestration of beta-catenin restrains TWIST; closes the "
     "TWIST-CDH1 mutual-antagonism toggle."),
    ("TWIST-|CDH1",  "TWIST", "CDH1",  "L4/L4a",
     "well documented (E-box repression), unvalidated in this network",
     "TWIST1 represses CDH1 at the E-box; motivated by reduced E-cadherin in "
     "Su 2025 Holoclone/Paraclone."),
    ("CDH1->GJIC",   "CDH1",  "GJIC",  "L4",
     "PREDICTION (novel in this network)",
     "Adherens-junction E-cadherin is required for Cx43 gap-junction plaque "
     "assembly and stability; this edge closes the candidate fourth positive "
     "loop L4 back into the bioelectric/GJIC pillars."),
    ("SOX2->OCT4",   "SOX2",  "OCT4",  "L5",
     "well documented (stem-cell core circuit), unvalidated in this network",
     "SOX2-OCT4 co-expression; Su 2025 measures OCT4 and SOX2 together."),
    ("OCT4->SOX2",   "OCT4",  "SOX2",  "L5",
     "well documented (SRR2 autoregulation), unvalidated in this network",
     "OCT4-SOX2 heterodimer autoregulation at the SOX2 SRR2 enhancer; closes "
     "the fifth positive loop L5 and gives the stemness module memory that is "
     "independent of YAP-TEAD drive."),
    ("TWIST->OCT4",  "TWIST", "OCT4",  "L6?",
     "CANDIDATE / falsification test only (variant C)",
     "Tested because Su 2025 reports the Paraclone as OCT4/SOX2-HIGH, which "
     "variants A/B do not reproduce. Included only to ask whether such an "
     "edge is compatible with a stable mesenchymal stemness-high attractor."),
]
NEW_EDGE_NAMES = [e[0] for e in NEW_EDGES]


def edge_names(variant="EMT+OCT4"):
    keep = {"EMT": {"L4", "L4a", "L4/L4a"},
            "EMT+OCT4": {"L4", "L4a", "L4/L4a", "L5"},
            "EMT+OCT4+T2S": {"L4", "L4a", "L4/L4a", "L5", "L6?"}}[variant]
    new = [e[0] for e in NEW_EDGES if e[3] in keep]
    return list(cm.EDGE_NAMES) + new


class ExtModel(cm.Model):
    """Extended Boolean model. Baseline rules are inherited unchanged except
    for GJIC (gains the CDH1 requirement) and SOX2 (gains the OCT4 arm)."""

    def __init__(self, stiff=0, are=0, fat1=1, ko=(), clamp=None,
                 variant="EMT+OCT4"):
        super().__init__(stiff, are, fat1, ko=ko, clamp=clamp)
        self.variant = variant
        self.nodes = node_list(variant)
        self.n = len(self.nodes)
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.has_oct4 = "OCT4" in self.idx
        self.t2s = (variant == "EMT+OCT4+T2S")

    # ------------------------------------------------------------ rules
    def rule(self, state, node):
        if node in self.clamp:
            return self.clamp[node]
        g = lambda n: state[self.idx[n]] if n in self.idx else 0

        if node == "TWIST":
            tead = self._v("TEAD->TWIST", g("TEAD"), 0)
            cam = self._v("CaMKII-|TWIST", g("CaMKII"), 0)
            slf = self._v("TWIST->TWIST", g("TWIST"), 0)
            cdh = self._v("CDH1-|TWIST", g("CDH1"), 0)
            return int((bool(tead) and not bool(cam)) or
                       (bool(slf) and not bool(cdh)))
        if node == "CDH1":
            tw = self._v("TWIST-|CDH1", g("TWIST"), 0)
            return int(not bool(tw))
        if node == "OCT4":
            sx = self._v("SOX2->OCT4", g("SOX2"), 0)
            tw = self._v("TWIST->OCT4", g("TWIST"), 0) if self.t2s else 0
            return int(bool(sx) or bool(tw))
        if node == "GJIC":
            sr = self._v("Src-|GJIC", g("Src"), 0)
            vm = self._v("Vmem-|GJIC", g("Vmem"), 0)
            cd = self._v("CDH1->GJIC", g("CDH1"), 1)
            return int((not sr) and (not vm) and bool(cd))
        if node == "SOX2":
            td = self._v("TEAD->SOX2", g("TEAD"), 0)
            oc = self._v("OCT4->SOX2", g("OCT4"), 0) if self.has_oct4 else 0
            return int(bool(td) or bool(oc))
        # all remaining baseline nodes: inherit verbatim
        return super().rule(tuple(state[:len(BASE)]), node)

    # ------------------------------------------- dynamics over n nodes
    def step_sync(self, state):
        return tuple(self.rule(state, n) for n in self.nodes)

    def fixed_points(self):
        return [b for b in itertools.product((0, 1), repeat=self.n)
                if self.step_sync(b) == b]

    def run_async(self, state, rng, max_steps=8000):
        s = list(state)
        for _ in range(max_steps):
            t = tuple(s)
            ch = [i for i in range(self.n) if self.rule(t, self.nodes[i]) != s[i]]
            if not ch:
                return t
            i = ch[rng.integers(len(ch))]
            s[i] = self.rule(t, self.nodes[i])
        return tuple(s)

    def basins(self, n_init=4000, seed=0):
        rng = np.random.default_rng(seed)
        counts = {}
        for _ in range(n_init):
            init = tuple(int(b) for b in rng.integers(0, 2, self.n))
            a = self.run_async(init, rng)
            counts[a] = counts.get(a, 0) + 1
        return counts


# ----------------------------------------------------- phenotype readouts
def readouts(state, nodes):
    """Marker indices comparable to the panels Su 2025 measured."""
    i = {n: k for k, n in enumerate(nodes)}
    v = lambda n: state[i[n]] if n in i else 0
    stem_core = v("YAP") and v("TEAD")                     # self-renewal drive
    stem_mark = v("SOX2") or v("OCT4")                     # OCT4/SOX2 panel
    emt = v("TWIST") and not v("CDH1")                     # Vim/Twist up, E-cad down
    sr = np.mean([v("YAP"), v("TEAD"), v("SOX2"), v("OCT4") if "OCT4" in i else v("SOX2")])
    em = np.mean([v("TWIST"), 1 - v("CDH1")])
    ef = np.mean([v("SOX2"), v("OCT4") if "OCT4" in i else v("SOX2"), v("TWIST")])
    return dict(stem_core=int(bool(stem_core)), stem_mark=int(bool(stem_mark)),
                emt=int(bool(emt)), self_renewal_index=float(sr),
                emt_index=float(em), efflux_index=float(ef),
                Vmem_depol=v("Vmem"), GJIC=v("GJIC"), CDH1=v("CDH1"),
                TWIST=v("TWIST"))


def clone_type(state, nodes):
    """Map an attractor to a colony type isolable by Su's microfluidic assay.

    Four classes are distinguishable on the marker panel Su measured
    (OCT4/SOX2, ABCB1/ABCG2, E-cadherin, Vimentin/Twist, migration).
    """
    r = readouts(state, nodes)
    if r["stem_core"] and r["emt"]:
        return "Holoclone"
    if r["stem_core"] and not r["emt"]:
        return "Holoclone-E"          # epithelial stem state (not observed)
    if r["emt"]:
        return "Paraclone"
    if r["stem_mark"]:
        return "Meroclone"
    return "Abortive"


CLONE_ORDER = ["Holoclone", "Meroclone", "Paraclone", "Abortive", "Holoclone-E"]

# Mapping rationale (Su et al. 2025):
#   Holoclone  = YAP/TEAD-driven self-renewal core ON *and* mesenchymal
#                (TWIST on, CDH1 off) -> compact, OCT4/SOX2-high, ABC-high,
#                E-cadherin-low, Vimentin/Twist-high, most invasive.
#   Meroclone  = self-renewal core OFF but stemness markers (SOX2/OCT4)
#                latched ON by the L5 autoregulatory loop, epithelial,
#                GJIC intact -> "intermediate stemness, modest efflux change".
#   Paraclone  = mesenchymal (TWIST on, CDH1 off) with the self-renewal core
#                OFF -> loose/flattened, highly migratory, low proliferative
#                self-renewal drive.
#   Abortive   = non-stem, epithelial, junction-competent; the parental-like
#                colony that fails to propagate.


def compose(counts, nodes):
    """attractor->count dict  ->  clone-type frequency dict."""
    tot = sum(counts.values())
    out = {}
    for st, c in counts.items():
        k = clone_type(st, nodes)
        out[k] = out.get(k, 0.0) + c / tot
    return out


def shannon(freqs, base=2.0):
    """Compositional Shannon entropy (bits) of a clone-type distribution."""
    p = np.array([v for v in freqs.values() if v > 0], dtype=float)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(base))


# --------------------------------------------------- existence-criticality
def critical_edges(scenario="Normal", variant="EMT+OCT4", target=None):
    """Edges whose single deletion abolishes the EXISTENCE of a given
    attractor class under `scenario`. `target` is a clone_type label; if None,
    returns a dict over every class present in the intact network."""
    inp = cm.SCENARIOS[scenario]
    intact = ExtModel(*inp, variant=variant)
    present = set(clone_type(f, intact.nodes) for f in intact.fixed_points())
    res = {c: [] for c in present}
    for e in edge_names(variant):
        m = ExtModel(*inp, ko={e}, variant=variant)
        got = set(clone_type(f, m.nodes) for f in m.fixed_points())
        for c in present:
            if c not in got:
                res[c].append(e)
    return res if target is None else res[target]
