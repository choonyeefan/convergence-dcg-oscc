# Convergence DCG model of Hippo-YAP in oral squamous cell carcinoma

Code, data tables and figure sources for:

> Acharya, S. K., Choon, Y. F. & Choon, Y. W. *A dynamical formalisation of the Hippo-YAP
> three-pillar convergence hypothesis narrows its structural claims and prioritises the
> experimental agenda in oral squamous cell carcinoma.* Submitted to *npj Systems Biology
> and Applications*.

The model is a directed cyclic graph of the three-pillar convergence hypothesis, instantiated
as a ten-node Boolean network with eighteen independently deletable regulatory edges and an
ODE reduction of the core transcriptional loop L1.

Archived release: Mendeley Data, [10.17632/ydnmjv3nmb.1](https://doi.org/10.17632/ydnmjv3nmb.1).

## Layout

```
analysis/   all modules and data tables, flat, so imports and output paths work unmodified
figures/    machine-readable figure sources
legacy/     the author's first-version modules, kept for provenance; NOT used for any published number
netlogo/    an independent NetLogo reimplementation of the junction-coupled lattice, with its
            validation record and BehaviorSpace outputs
```

## Running

```bash
pip install -r requirements.txt
cd analysis
./../verify.sh          # parity checks against the published values
```

Everything is pure Python with NumPy, pandas, SciPy and Matplotlib. No compiled extensions, no
network access, no data beyond what is in this repository.

## Modules

| file | what it does |
|---|---|
| `convergence_model.py` | the ten-node Boolean baseline and the L1 ODE reduction; every other module imports it without modifying it |
| `emt_extension.py` | the three-node EMT/stemness extension (Supplementary Note 1) |
| `strike_timing.py` | treat-then-release under inter-strike interval (Figure 4) |
| `gjic_lattice.py` | the 30x30 junction-coupled lattice (Figure 5) |
| `early_warning.py` | fold loci, hysteresis and critical slowing down (Figure 6) |
| `fat1_analysis.py` | FAT1 stratification and bypass-edge localisation (Figure 7) |
| `protocol_and_sensitivity.py` | therapy sets, basin protocol, loop-gain sensitivity, probe window |
| `run_sweep.py` | driver producing `lattice_sweep.csv` |
| `make_fig.py` | driver producing the Figure 5 panels from `lattice_sweep.csv` |

## The NetLogo reimplementation

`netlogo/JunctionalRescue.nlogox` (NetLogo 7.0.4) is an independent, agent-based reimplementation
of the junction-coupled lattice. It was written for the companion tissue-geometry analysis and is
included here because it bears directly on Figure 5: it shares no library, no random number stream
and not even the programming paradigm with `gjic_lattice.py`, so agreement between them is evidence
that the published threshold is not an artefact of the Python implementation.

`netlogo/NETLOGO_VALIDATION.md` is the validation record, run headless. In summary:

- The three canonical states — DIFF_HEALTHY, DIFF_DEPOL and CSC — are fixed points of the ten rules
  as transcribed into NetLogo. A mistranscribed rule would break at least one.
- **The critical coupling c\* = 0.50 on the Moore-8 lattice is reproduced.** The NetLogo tissue
  clears nothing at any c ≤ 0.5 and first clears at c = 0.525, the first grid point above 0.5.
- Across the threshold sweep the largest absolute difference between the two implementations is
  0.0088, with independent RNG streams and different replicate counts.

**Scope, stated honestly.** This is implementation replication, not empirical validation: it shows
the two codes compute the same thing, not that the lattice is a correct account of oral epithelium.
The manuscript's limitation stands — c\* = 0.50 follows from the chosen functional form rather than
from measurement.

Experiments `3-coupling-form` and `4-geometric-escape`, and the `tissues/` Delaunay inputs, back the
companion tissue-geometry analysis rather than any number in this manuscript. They are included so
the validation record can be re-run whole.

Re-running needs NetLogo 7.0.4; nothing else in this repository depends on it. Note that
BehaviorSpace re-seeds every run, so comparisons must be normalised by `seeded-fraction` —
comparing raw `csc-fraction` across c manufactures an apparent clearance below the threshold.

## Reproducibility, stated honestly

Two modules carry self-checks against the published values and both pass on a clean checkout:

```
protocol_and_sensitivity.py --check     beta* = 0.4225, x* = 0.3961, D_on/D_off at beta = 0.60
fat1_analysis.py --check                TEAD 60.1 / GJIC 31.1 / Vmem 0.0 / Piezo 0.0 per cent
```

**Tables that regenerate from code in this repository**

Six tables regenerate from a clean checkout and were checked **byte-identical** to the
copies shipped here on 18 December 2026 (Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18):

| table | produced by |
|---|---|
| `therapy_sets_cessation.csv` | `python protocol_and_sensitivity.py` |
| `basin_partition_by_scenario.csv` | `python protocol_and_sensitivity.py` |
| `loop_gain_inversion_sensitivity.csv` | `python protocol_and_sensitivity.py` |
| `probe_drive_bistable_window.csv` | `python protocol_and_sensitivity.py` |
| `fat1_stratified_therapy.csv` | `python fat1_analysis.py` |
| `fat1_bypass_localisation.csv` | `python fat1_analysis.py` |

`lattice_sweep.csv` regenerates with `python run_sweep.py`, subject to the seeding caveat below.

**Tables with no driver in this repository**

`strike_timing.csv`, `early_warning.csv`, `attractor_states.csv`,
`attractor_composition.csv`, `harper_regime_comparison.csv` were produced by analysis
sessions that called the library functions directly. The modules that compute them are
here and their public functions are documented, but the exact driver scripts are not, so
these five tables are supplied as results rather than as reproducible outputs. They are
used as inputs to the figures, not recomputed by them.

**A seeding caveat in `run_sweep.py`**

Experiment A (the well-mixed coupling sweep behind Figure 5b and 5c) seeds from
`hash((c, p, rep))`, a tuple of numbers, whose hash is stable across processes; it
reproduces exactly. Experiments B and C (the compact-block percolation of Figure 5d and the
betel-quid fixation of Figure 5e) seed from tuples whose first element is a string, and
Python randomises string hashing per process unless `PYTHONHASHSEED` is set. The published
values from those two blocks are therefore one realisation of a process-dependent seed:
re-running gives statistically equivalent but not bit-identical numbers. Set
`PYTHONHASHSEED=0` for determinism from here on. The qualitative results — a sharp
threshold rather than a graded loss, and fixation certain below a coupling value and zero
above another — do not depend on the seed.

## The Piezo1 arm

The baseline network routes the stiffness-activated Piezo1 arm onto LATS1/2 as an inhibition
gated by membrane potential (`Piezo-|LATS`). The directly demonstrated relation in oral
epithelium is Piezo1 to nuclear YAP; the LATS1/2 routing rests on evidence from a non-oral
carcinoma. Drawing the arm straight onto YAP instead is not inert: it removes a one-step
latency in the Hippo limb and raises the partial monotherapy percentages by roughly twenty
points. The routed form is the published one and is what this repository implements.

## Licence

Code under MIT, data tables and figure sources under CC BY 4.0. See `LICENSE`.
