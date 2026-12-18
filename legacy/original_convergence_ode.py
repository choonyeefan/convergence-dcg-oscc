"""
Minimal Hill ODE for the L1 core loop, collapsed to a self-activating switch:
    dx/dt = D + beta * x^n/(K^n + x^n) - gamma * x
  x=nuclear YAP/SOX2 module; D=convergent biophysical drive; beta=L1 loop gain.
Therapy: biophysical agents lower D; TEAD inhibitors lower beta. Units illustrative.
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

n, K, gamma = 4, 0.45, 1.0
def f(x, D, beta):      return D + beta * x**n/(K**n + x**n) - gamma*x
def fprime(x, beta):    return beta*n*K**n*x**(n-1)/(K**n + x**n)**2 - gamma

def steady_states(D, beta, xmax=2.0, grid=2500):
    xs = np.linspace(0, xmax, grid); v = f(xs, D, beta)
    idx = np.where(v[:-1]*v[1:] < 0)[0]; roots = []
    for i in idx:
        a, b = xs[i], xs[i+1]
        for _ in range(45):
            m = 0.5*(a+b)
            if f(a,D,beta)*f(m,D,beta) <= 0: b = m
            else: a = m
        roots.append(0.5*(a+b))
    return [(r, fprime(r,beta) < 0) for r in roots]

def fold_points(beta, Dlo=-0.4, Dhi=1.2, steps=240):
    bist = [D for D in np.linspace(Dlo,Dhi,steps)
            if sum(1 for _,st in steady_states(D,beta) if st) >= 2]
    return (min(bist), max(bist)) if bist else None

fig, (axA, axB) = plt.subplots(1, 2, figsize=(12,5))

# Panel A
Ds = np.linspace(-0.35, 1.1, 320)
colors = {0.6:"#2b8a86", 0.9:"#c77d00", 1.35:"#c0392b"}
labels = {0.6:"low gain (beta=0.6)", 0.9:"medium (beta=0.9)", 1.35:"high (beta=1.35)"}
for beta, col in colors.items():
    sx,sD,ux,uD = [],[],[],[]
    for D in Ds:
        for x,st in steady_states(D,beta):
            (sx if st else ux).append(x); (sD if st else uD).append(D)
    axA.scatter(sD,sx,s=3,color=col,label=labels[beta])
    axA.scatter(uD,ux,s=3,color=col,alpha=0.25)
fp = fold_points(1.35)
if fp:
    axA.axvspan(fp[0],fp[1],color="#c0392b",alpha=0.07)
    for D,t in [(fp[0],"D_off\n(reverse)"),(fp[1],"D_on\n(tip in)")]:
        axA.axvline(D,color="#c0392b",ls=":",lw=1); axA.text(D,1.8,t,color="#c0392b",fontsize=8,va="top")
    axA.annotate("",xy=(fp[1],1.45),xytext=(fp[1],0.12),arrowprops=dict(arrowstyle="->",color="#c0392b",lw=1.4))
    axA.annotate("",xy=(fp[0],0.08),xytext=(fp[0],1.4),arrowprops=dict(arrowstyle="->",color="#444",lw=1.4))
axA.set_xlabel("convergent biophysical drive  D\n(Vmem depol + GJIC loss + stiffness)")
axA.set_ylabel("nuclear YAP / SOX2 activity  x")
axA.set_title("A. Bistability is gain-dependent\n(solid = stable, faint = unstable)")
axA.legend(loc="upper left", fontsize=8, markerscale=3)

# Panel B
betas = np.linspace(0.3, 1.8, 46); widths=[]; bcrit=None
for b in betas:
    fpb = fold_points(b); w = (fpb[1]-fpb[0]) if fpb and fpb[1]-fpb[0]>1e-3 else 0.0
    widths.append(w)
    if bcrit is None and w>0: bcrit=b
axB.plot(betas,widths,color="#6c3bb0",lw=2.5); axB.fill_between(betas,widths,color="#6c3bb0",alpha=0.12)
if bcrit:
    axB.axvline(bcrit,color="#888",ls="--",lw=1)
    axB.text(bcrit+0.03,max(widths)*0.82,"beta*  (cusp)\nbelow: reversible",fontsize=8,color="#555")
    axB.annotate("TEAD inhibition\nlowers beta",xy=(bcrit,0.02),xytext=(bcrit+0.4,max(widths)*0.35),
                 fontsize=9,color="#c0392b",arrowprops=dict(arrowstyle="->",color="#c0392b"))
axB.set_xlabel("L1 loop gain  beta  (SOX2-TEAD-NF2/WWC1 feedback)")
axB.set_ylabel("hysteresis width  (D_on - D_off)")
axB.set_title("B. Loop gain sets how locked the state is\n(width = irreversibility)")

plt.tight_layout(); plt.savefig("convergence_hysteresis.png", dpi=150, bbox_inches="tight")
print("Fold points by loop gain:")
for b in [0.6,0.9,1.35]:
    fpb = fold_points(b)
    print(f"  beta={b:<5} " + (f"D_off={fpb[0]:+.3f} D_on={fpb[1]:+.3f} width={fpb[1]-fpb[0]:.3f}" if fpb else "monostable"))
print(f"  critical gain beta* ~ {bcrit:.2f}")
print("  saved: convergence_hysteresis.png")
