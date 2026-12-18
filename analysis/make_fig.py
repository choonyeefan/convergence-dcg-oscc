import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import gjic_lattice as gl
# apply_figure_style / panel_letter come from the figure-style kernel plugin,
# which is loaded into the session kernel by skill('figure-style').
apply_figure_style(sizes=(8, 7, 6))
full = pd.read_csv("lattice_sweep.csv")
mixed = full[full.expt == "mixed"]
blk = full[full.expt == "block"]
dens = full[full.expt == "density"]
bqf = full[full.expt == "betel_fine"]
snaps = np.load("snaps.npy")

CSC_C = "#B23A48"       # focal: cancer-stem-like state
DIFF_C = "#DCDCDC"
INT_C = "#7F7F7F"
GREY = "#9A9A9A"
BLU = "#2C6E9B"
CS_SNAP = (0.30, 0.60, 0.90)

fig = plt.figure(figsize=(7.2, 6.9))
gs = fig.add_gridspec(3, 6, height_ratios=[0.86, 1.0, 1.0],
                      hspace=0.50, wspace=1.30,
                      left=0.095, right=0.975, top=0.945, bottom=0.072)

# ---------------- A: spatial snapshots -------------------------------------
cmap = ListedColormap([DIFF_C, CSC_C, INT_C])
axes_a = []
for k, c in enumerate(CS_SNAP):
    ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
    fin = snaps[2 * k + 1]
    ax.imshow(fin, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6); s.set_color(GREY)
    frac = (fin == 1).mean()
    ax.set_title(f"c = {c:.2f}\nCSC {frac*100:.0f}%", pad=3)
    axes_a.append(ax)
axes_a[0].set_ylabel("30 × 30 tissue", labelpad=2)
panel_letter(axes_a[0], "a")
axes_a[1].legend(handles=[Patch(fc=CSC_C, ec="none", label="CSC"),
                          Patch(fc=DIFF_C, ec=GREY, lw=0.4, label="differentiated")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=2,
                 frameon=False, handlelength=1.0, handleheight=0.8,
                 columnspacing=1.1, borderpad=0.0)

# ---------------- B: CSC fraction vs coupling ------------------------------
axB = fig.add_subplot(gs[1, 0:3])
ps = sorted(mixed.p_csc.unique())
shades = plt.cm.Reds(np.linspace(0.35, 0.92, len(ps)))
LBLX = {0.05: 0.275, 0.10: 0.125, 0.20: 0.275, 0.30: 0.125, 0.50: 0.275}
for p, col in zip(ps, shades):
    g = mixed[mixed.p_csc == p].groupby("c").csc_frac.agg(["mean", "sem"])
    axB.plot(g.index, g["mean"], "-", color=col, lw=1.4, marker="o", ms=2.4,
             mec="none", zorder=3)
    axB.fill_between(g.index, g["mean"] - g["sem"], g["mean"] + g["sem"],
                     color=col, alpha=0.22, lw=0, zorder=2)
    xa = LBLX[p]
    dy = -4.2 if p == 0.05 else 3.4
    va = "top" if p == 0.05 else "bottom"
    axB.annotate(f"{p*100:.0f}%", (xa, g["mean"].loc[xa]),
                 xytext=(0, dy), textcoords="offset points",
                 ha="center", va=va, color=col, fontsize=6)
axB.axvline(0.5, color=BLU, lw=1.0, ls="--", zorder=1)
axB.annotate("$c^{*}$ = 0.50\nno cell correctable at lower $c$",
             (0.5, 0.545), xytext=(4, 0), textcoords="offset points",
             color=BLU, fontsize=6, ha="left", va="center")
axB.set_xlabel("junctional coupling strength, $c$")
axB.yaxis.labelpad = 9
axB.set_ylabel("final CSC fraction")
axB.set_title("Coupling clears CSC cells only above $c^{*}$", pad=4)
axB.set_xlim(-0.03, 1.03); axB.set_ylim(-0.035, 0.60)
axB.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
axB.axvspan(-0.03, 0.5, color=BLU, alpha=0.05, lw=0, zorder=0)
panel_letter(axB, "b")

# ---------------- C: Moran's I --------------------------------------------
axC = fig.add_subplot(gs[1, 3:6])
g20 = mixed[mixed.p_csc == 0.20].groupby("c").agg(
    I=("morans_i", "mean"), Isem=("morans_i", "sem"),
    I0=("morans_i_init", "mean"), csc=("csc_frac", "mean"),
    mc=("mean_cluster", "mean"))
axC.axhline(0, color=GREY, lw=0.6, zorder=1)
axC.plot(g20.index, g20.I0, "-", color=GREY, lw=1.0, zorder=2)
axC.plot(g20.index, g20.I, "-", color=CSC_C, lw=1.6, marker="o", ms=2.6,
         mec="none", zorder=4)
axC.fill_between(g20.index, g20.I - g20.Isem, g20.I + g20.Isem,
                 color=CSC_C, alpha=0.22, lw=0, zorder=3)
axC.axvline(0.5, color=BLU, lw=1.0, ls="--", zorder=1)
imax = g20.I.idxmax()
axC.annotate(f"peak $I$ = {g20.I.max():.2f}", (imax, g20.I.max()),
             xytext=(0, 7), textcoords="offset points", fontsize=6,
             color=CSC_C, ha="center", va="bottom",
             arrowprops=dict(arrowstyle="-", color=CSC_C, lw=0.6,
                             shrinkA=0, shrinkB=2))
axC.annotate("initial field (well-mixed)", (0.26, g20.I0.loc[0.25]),
             xytext=(0, 7), textcoords="offset points", fontsize=6,
             color=GREY, ha="center", va="bottom")
axC.annotate("survivors are\nclustered", (0.60, g20.I.loc[0.60]),
             xytext=(0.70, 0.135), textcoords="data", fontsize=6, color=CSC_C,
             ha="left", va="center",
             arrowprops=dict(arrowstyle="-", color=CSC_C, lw=0.6,
                             shrinkA=0, shrinkB=2))
axC.set_xlabel("junctional coupling strength, $c$")
axC.yaxis.labelpad = 9
axC.set_ylabel("Moran's $I$, CSC field")
axC.set_title("Clearance is spatially selective", pad=4)
axC.set_xlim(-0.03, 1.03); axC.set_ylim(-0.075, 0.53)
axC.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
panel_letter(axC, "c")

# ---------------- D: seed-size / cluster survival -------------------------
axD = fig.add_subplot(gs[2, 0:3])
pv = blk.pivot_table(index="seed_n", columns="c", values="csc_frac",
                     aggfunc="mean") * 900
sides = sorted(blk.seed_side.unique())
n2side = {s * s: s for s in sides}
for cc, col, mk in [(0.40, GREY, "s"), (0.80, "#E08A3C", "^"), (1.00, BLU, "o")]:
    y = pv[cc].values
    axD.plot(pv.index, y, "-", color=col, lw=1.3, marker=mk, ms=3.2,
             mec="none", zorder=3, label=f"$c$ = {cc:.2f}")
axD.plot([1, 144], [1, 144], ls=":", color=GREY, lw=0.8, zorder=1)
axD.annotate("seed fully retained", (36, 36), xytext=(-3, 7),
             textcoords="offset points", fontsize=6, color=GREY, ha="right")
axD.annotate("isolated cells corrected", (5.5, 0), xytext=(0, 9),
             textcoords="offset points", fontsize=6, color=BLU, ha="left",
             va="bottom",
             arrowprops=dict(arrowstyle="-", color=BLU, lw=0.6,
                             shrinkA=0, shrinkB=2))
axD.set_xlabel("compact CSC seed size (cells)")
axD.set_ylabel("surviving CSC cells", labelpad=9)
axD.set_ylim(-0.35, 400)
axD.set_title("Clusters shield their own interior", pad=4)
axD.set_xscale("log"); axD.set_yscale("symlog", linthresh=1)
axD.set_xticks([1, 4, 16, 36, 64, 144])
axD.set_xticklabels(["1", "4", "16", "36", "64", "144"])
axD.set_yticks([0, 1, 10, 100]); axD.set_yticklabels(["0", "1", "10", "100"])
axD.yaxis.set_minor_locator(mpl.ticker.NullLocator())
axD.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axD.legend(frameon=False, loc="lower right", handlelength=1.4,
           borderpad=0.0, labelspacing=0.25)
panel_letter(axD, "d")

# ---------------- E: betel-quid rescue -----------------------------------
axE = fig.add_subplot(gs[2, 3:6])
gb = bqf.groupby("c").csc_frac.apply(lambda v: (v > 0.99).mean())
axE.plot(gb.index, gb.values, "-", color=CSC_C, lw=1.6, marker="o", ms=3.0,
         mec="none", zorder=3)
axE.axvline(0.80, color=BLU, lw=1.0, ls="--", zorder=1)
axE.annotate("full tissue takeover", (0.635, 1.0), xytext=(3, -11),
             textcoords="offset points", fontsize=6, color=CSC_C, ha="left")
axE.annotate("complete clearance\nfrom $c$ = 0.80", (0.805, 0.0),
             xytext=(0.995, 0.42), textcoords="data", fontsize=6, color=BLU,
             ha="right", va="center",
             arrowprops=dict(arrowstyle="-", color=BLU, lw=0.6,
                             shrinkA=0, shrinkB=2))
axE.set_xlabel("junctional coupling strength, $c$")
axE.set_ylabel("P(CSC fixation)", labelpad=9)
axE.set_title("Coupling overrides monostable betel-quid drive", pad=4)
axE.set_xlim(0.575, 1.025); axE.set_ylim(-0.07, 1.12)
axE.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
panel_letter(axE, "e")

fig.savefig("fig_gjic_lattice.png", dpi=300)

# ------------- 9.1 geometric verification --------------------------------
r = fig.canvas.get_renderer()
texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text)
         if t.get_text().strip() and t.get_visible()]
spines = [(s, s.get_window_extent(r)) for ax in fig.axes
          for s in ax.spines.values() if s.get_visible()]
tl = {ax: set(ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"))
      for ax in fig.axes}
ov = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(texts)
      for b, bb in texts[i + 1:] if ba.overlaps(bb)]
ov += [(t.get_text(), "spine:" + str(s.axes.get_title()[:14])) for t, bt in texts
       for s, bs in spines if bt.overlaps(bs) and t not in tl[s.axes]]
outside = [t.get_text() for t, bt in texts if not fig.bbox.containsx(bt.x0)
           or not fig.bbox.containsx(bt.x1) or not fig.bbox.containsy(bt.y0)
           or not fig.bbox.containsy(bt.y1)]
print("overlaps:", ov)
print("outside :", outside)
