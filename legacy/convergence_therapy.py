"""
Combination-therapy reversal + transient-release hysteresis analysis.
Builds on convergence_boolean.py. Maps interventions to manuscript drug classes:
  TEAD_inhib    verteporfin / CA3 / IK-930 / VT3989   -> block YAP->TEAD transcription
  GJIC_restore  danegaptide / rotigaptide             -> clamp GJIC on
  Vmem_hyperpol Kv openers (retigabine / minoxidil)   -> clamp VMEM off (hyperpolarise)
  Piezo_inhib   Dooku1                                 -> disable Piezo-|LATS arm
  (mTOR_inhib: downstream output node, not in core loop -> cannot move attractor.)
Regimes: R = continued betel quid; P = exposure cessation at release.
"""
import random
from itertools import product
from convergence_boolean import step, NODES, IDX, classify, fixed_points

def step_full(s, STIFF, ARE, FAT1, iv):
    ns = list(step(s, STIFF, ARE, FAT1, disabled=frozenset(iv.get("edges_off", set()))))
    for n, v in iv.get("clamps", {}).items():
        ns[IDX[n]] = v
    return tuple(ns)

def fixed_points_iv(STIFF, ARE, FAT1, iv):
    return [s for s in product([0, 1], repeat=len(NODES))
            if step_full(s, STIFF, ARE, FAT1, iv) == s]

def async_to_fp(start, STIFF, ARE, FAT1, iv, rng, budget=800):
    fps = set(fixed_points_iv(STIFF, ARE, FAT1, iv))
    s = start
    for _ in range(budget):
        if s in fps:
            return s
        tgt = step_full(s, STIFF, ARE, FAT1, iv)
        diff = [i for i in range(len(NODES)) if tgt[i] != s[i]]
        if not diff:
            return s
        i = rng.choice(diff)
        s = s[:i] + (tgt[i],) + s[i+1:]
    return None

def merge(*ivs):
    e, c = set(), {}
    for iv in ivs:
        e |= set(iv.get("edges_off", set()))
        c.update(iv.get("clamps", {}))
    return {"edges_off": e, "clamps": c}

IV = {
    "TEAD_inhib":    {"edges_off": {"YAP->TEAD"}},
    "GJIC_restore":  {"clamps": {"GJIC": 1}},
    "Vmem_hyperpol": {"clamps": {"VMEM": 0}},
    "Piezo_inhib":   {"edges_off": {"PIEZO-|LATS"}},
}
COMBOS = {
    "TEAD+Vmem":      merge(IV["TEAD_inhib"], IV["Vmem_hyperpol"]),
    "TEAD+GJIC":      merge(IV["TEAD_inhib"], IV["GJIC_restore"]),
    "TEAD+Piezo":     merge(IV["TEAD_inhib"], IV["Piezo_inhib"]),
    "Vmem+GJIC":      merge(IV["Vmem_hyperpol"], IV["GJIC_restore"]),
    "TEAD+Vmem+GJIC": merge(IV["TEAD_inhib"], IV["Vmem_hyperpol"], IV["GJIC_restore"]),
    "ALL four":       merge(*IV.values()),
}
ALL = {**IV, **COMBOS}
BQ = (1, 1, 1)
NORMAL = (0, 0, 1)

def csc_start():
    fps = fixed_points(*BQ)
    csc = [s for s in fps if classify((s,)) == "CSC"]
    return csc[0]

def while_treated_landscape():
    start = csc_start()
    print("=" * 74)
    print("A.  WHILE-TREATED STATE under continued betel quid")
    print("=" * 74)
    rng = random.Random(7)
    for name, iv in ALL.items():
        fps = {classify((s,)) for s in fixed_points_iv(*BQ, iv)}
        treated = async_to_fp(start, *BQ, iv, rng)
        tlab = classify((treated,)) if treated else "unresolved"
        print(f"  {name:16s} treated state = {tlab:13s} | DIFF fixed pt while treated: {'DIFF' in fps}")
    print()

def treat_then_release(post_inputs, label, n=300):
    start = csc_start()
    print("=" * 74)
    print(label)
    print("=" * 74)
    for name, iv in ALL.items():
        rng = random.Random(0)
        treated = async_to_fp(start, *BQ, iv, rng)
        if treated is None:
            print(f"  {name:16s} treatment did not settle"); continue
        out = {}
        for k in range(n):
            r = random.Random(1000 + k)
            fp = async_to_fp(treated, *post_inputs, {}, r)
            lab = classify((fp,)) if fp else "unresolved"
            out[lab] = out.get(lab, 0) + 1
        tot = sum(out.values())
        diff_pct = 100 * out.get("DIFF", 0) / tot
        durable = "DURABLE reversal" if diff_pct >= 95 else ("partial" if diff_pct >= 5 else "RECURS (no durable effect)")
        summary = ", ".join(f"{l} {100*c/tot:.0f}%" for l, c in sorted(out.items(), key=lambda x: -x[1]))
        print(f"  {name:16s} -> {durable:26s} | {summary}")
    print()

if __name__ == "__main__":
    while_treated_landscape()
    treat_then_release(BQ,     "B.  TREAT -> RELEASE under CONTINUED betel quid (post-withdrawal recurrence)")
    treat_then_release(NORMAL, "C.  TREAT -> RELEASE with betel-quid CESSATION at release")
