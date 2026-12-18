import sys, os, time
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import gjic_lattice as gl

L = 30
CS = np.round(np.arange(0.0, 1.0001, 0.025), 4)
PS = [0.05, 0.10, 0.20, 0.30, 0.50]
REPS = 12
rows = []
t0 = time.time()

def obs(lat, steps, **meta):
    ph = lat.phenotype_field(); f = (ph == 1).astype(np.int8)
    d = dict(csc_frac=float((ph == 1).mean()), diff_frac=float((ph == 0).mean()),
             int_frac=float((ph == 2).mean()), gjic_frac=float(lat.S[..., gl.IDX["GJIC"]].mean()),
             vmem_frac=float(lat.S[..., gl.IDX["Vmem"]].mean()),
             morans_i=float(gl.morans_i(f)), steps=int(steps))
    d.update(gl.cluster_stats(f)); d.update(meta); return d

# ---- A: well-mixed seed, normal inputs
for p in PS:
    for c in CS:
        for r in range(REPS):
            rng = np.random.default_rng(hash((round(c,4), p, r)) % 2**31)
            lat = gl.Lattice(L=L, c=c).seed_mixture(p, rng)
            f0 = lat.csc_field()
            st = lat.run(rng)
            rows.append(obs(lat, st, expt="mixed", c=c, p_csc=p, rep=r,
                            csc_frac_init=float(f0.mean()),
                            morans_i_init=float(gl.morans_i(f0))))
print("A done %.0fs" % (time.time()-t0), flush=True)

# ---- B: compact block seed, normal inputs (percolation in seed size)
for side in range(1, 13):
    for c in CS:
        for r in range(6):
            rng = np.random.default_rng(hash(("blk", side, round(c,4), r)) % 2**31)
            lat = gl.Lattice(L=L, c=c).seed_block(side)
            st = lat.run(rng)
            rows.append(obs(lat, st, expt="block", c=c, p_csc=side*side/(L*L),
                            seed_side=side, seed_n=side*side, rep=r,
                            csc_frac_init=side*side/(L*L), morans_i_init=np.nan))
print("B done %.0fs" % (time.time()-t0), flush=True)

# ---- C: betel-quid exposure (single-cell monostable CSC), 5 pct CSC seed
for c in CS:
    for r in range(8):
        rng = np.random.default_rng(hash(("bq", round(c,4), r)) % 2**31)
        lat = gl.Lattice(L=L, c=c, stiff=1, are=1, fat1=1).seed_mixture(0.05, rng)
        st = lat.run(rng)
        rows.append(obs(lat, st, expt="betel", c=c, p_csc=0.05, rep=r,
                        csc_frac_init=0.05, morans_i_init=np.nan))
print("C done %.0fs" % (time.time()-t0), flush=True)

df = pd.DataFrame(rows)
df.to_csv("lattice_sweep.csv", index=False)
print(df.shape, df.expt.value_counts().to_dict())
