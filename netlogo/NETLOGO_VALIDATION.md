# NetLogo model — validation record

`JunctionalRescue.nlogox`, NetLogo 7.0.4. Compile-checked and run headless before delivery.
Subsequently opened in the GUI and exercised from the Command Center; the block-seeded parity
test below was run that way.

## Self-check (experiment `0-self-check`)

Run headless, output verbatim:

    inputs: stiffness=false  arecoline=false  FAT1 intact=true
      DIFF_HEALTHY fixed point? true
      DIFF_DEPOL   fixed point? true
      CSC          fixed point? true
      PASS - rules reproduce the published attractors.

All three canonical states are fixed points of the ten rules **as transcribed into NetLogo**.
A mistranscribed rule would break at least one of them.

## Threshold validation against Python (experiment `1-validate-moore8`)

Moore-8 lattice, 20% well-mixed seed, 10 replicates per point. Python column is the
`results_aim2_sweep.csv` mean over 40 replicates.

| c | NetLogo | Python | difference |
| --- | --- | --- | --- |
| 0.000 | 0.1986 | 0.1986 | -0.0001 |
| 0.250 | 0.1983 | 0.1986 | -0.0003 |
| 0.475 | 0.2074 | 0.1986 | +0.0088 |
| 0.500 | 0.1996 | 0.1986 | +0.0009 |
| 0.525 | 0.1646 | 0.1654 | -0.0008 |
| 0.575 | 0.0646 | 0.0668 | -0.0022 |
| 0.650 | 0.0732 | 0.0668 | +0.0064 |
| 0.700 | 0.0096 | 0.0083 | +0.0013 |
| 0.800 | 0.0159 | 0.0151 | +0.0008 |
| 0.900 | 0.0000 | 0.0000 | +0.0000 |
| 1.000 | 0.0011 | 0.0003 | +0.0009 |

Largest absolute difference across the sweep: **0.0088**. The two use independent RNG
streams and different replicate counts, so this is sampling noise, not a discrepancy.

Normalised to each run's own seeded fraction, the NetLogo tissue clears **nothing** at any
c ≤ 0.5 (relative CSC min 1.0000, max 1.0000) and first clears at c = 0.525,
the first grid point above 0.5. **c\* = 0.50 is reproduced exactly in NetLogo.**

Note for anyone re-running: BehaviorSpace re-seeds every run, so the seeded fraction
fluctuates between parameter points. Always normalise by `seeded-fraction`; comparing raw
`csc-fraction` across c manufactures an apparent clearance below the threshold.

## Threshold across geometries (experiment `2-threshold-by-geometry`)

Four contact geometries, coupling from 0.4 to 0.9 in steps of 0.0125, 10 replicates per
point: 1,640 runs, all converged within the 3,000 micro-step limit. Python columns from
`results_aim2_curves.csv`, 40 replicates per point.

Each run is normalised by its own `seeded-fraction` before comparison, since BehaviorSpace
re-seeds every run; the seeded fraction across the 1,640 runs was 0.2004 (sd 0.0136) against
the nominal 0.20. Over the 164 matched grid points the largest absolute difference in
relative CSC remaining is 0.0489, and the mean difference is below 0.003 on every geometry,
with no consistent sign — replicate noise between 10 and 40 replicates, not a discrepancy.

Half-clearance coupling, the quantity the paper reports:

| geometry | NetLogo | Python |
| --- | --- | --- |
| Moore-8 lattice | 0.5703 | 0.5709 |
| triangular k=6 | 0.6058 | 0.6057 |
| delaunay_eta0.0 | 0.6027 | 0.6023 |
| delaunay_eta0.8 | 0.6043 | 0.6036 |

Agreement to within 0.0007 on all four, and the Python column reproduces
`results_aim2_thresholds.csv` as deposited. The ordering is also reproduced: the Moore-8
lattice clears at a lower coupling than the three degree-6 geometries, which sit together.

## Coupling form (experiment `3-coupling-form`)

Relative CSC remaining; onset = first c at which anything clears.

| geometry | junctional drive | onset c | relative CSC at c = 0.50 |
| --- | --- | --- | --- |
| Moore-8 lattice | fraction of perimeter | 0.5125 | 1.0000 |
| Moore-8 lattice | absolute conductance | 0.5125 | 1.0000 |
| delaunay_eta0.0 | fraction of perimeter | 0.5125 | 1.0000 |
| delaunay_eta0.0 | absolute conductance | 0.2750 | 0.8606 |

On the lattice the two forms give the same onset and agree within replicate noise, as they
must — on a regular graph they are the same operator. On the Delaunay contact graph absolute
conductance starts clearing at c = 0.2750 and has
already removed 14% of the seed before
c reaches 0.5, where the fractional form has removed none.

**Caveat on the identity claim.** NetLogo cannot run the two forms on the same RNG stream, so
this is agreement within noise (max |difference| across c on Moore-8:
0.0554).
The exact statement — 0 mismatched target entries between the two forms on a regular graph —
is proved on the Python side, not here.

## Geometric escape — block seeding (authoritative)

The nearest-m focus used by experiment `4-geometric-escape` is not a reproducible object on
either side, for reasons set out under *Withdrawn* below. Escape parity is therefore
established on **square blocks**, which have no ties and no dependence on how distance is
measured.

Set `geometry` = Moore-8 lattice, `junctional-drive` = fraction of perimeter,
`lattice-side` = 30, `seeding` = **compact block** and `block-side` = k, then **setup** and
**relax**. Python values from `gjic_lattice.Lattice.seed_block`, relaxed under
`numpy.random.default_rng(13)`.

`coupling-c` returns to its default of 0.6 whenever the model is reopened, and `setup` does
not touch the sliders, so set it before each batch. A 4x4 block returning 16 is the correct
answer at 0.6, not a failure.

| block | cells | NetLogo, c = 1.0 | Python, c = 1.0 | NetLogo, c = 0.6 | Python, c = 0.6 |
| --- | --- | --- | --- | --- | --- |
| 1x1 | 1 | 0 | 0 | 0 | 0 |
| 2x2 | 4 | 0 | 0 | 4 | 4 |
| 3x3 | 9 | 0 | 0 | 9 | 9 |
| 4x4 | 16 | **12** | **12** | 16 | 16 |
| 12x12 | 144 | 140 | 140 | - | 144 |

Exact agreement at every size, at both coupling strengths: cell counts, not means over
replicates. The c = 0.6 column is the more informative of the two, because the two
implementations agree on *which* blocks are fixed points and not merely on the cleared cases.
A 2x2 block is stable at c = 0.6 and clears at c = 1.0, as the coupling rule requires: a cell
in that block has 5 of 8 neighbours junction-competent, giving a GJIC drive of
0.4 x 0 + 0.6 x 0.625 = 0.375, below the 0.5 threshold, against 1.0 x 0.625 = 0.625 above it.

`src/parity_gate.py` test C reproduces the c = 1.0 column independently, through the
contact-graph implementation rather than the lattice one.

## Withdrawn: the nearest-m escape comparison

The table below was the original escape comparison. **It should not be relied on.** Both
columns are contaminated, by different defects, and their agreement at m = 16 was a
coincidence of the two.

*Python.* `contact_graph.seed_compact` applied the periodic minimum image only when `side`
was passed, and `aim3_percolation.py` passed it for the Delaunay geometries but not for the
lattices, so lattice foci centred near the coordinate-box edge were clipped by a boundary the
graph does not have. It also selected the nearest m cells with an unstable `np.argsort`, and
6 to 8 cells sit at exactly the cut distance for several m. Both are fixed; `results_aim3_escape.csv`
has been regenerated. The Delaunay columns are unchanged, those calls having already wrapped.

*NetLogo.* Two independent defects, both confirmed in the GUI. The world is declared
`minPxcor="-15" maxPxcor="15"` — 31 patches across, `world-width` reports 31 — while cells are
laid out on a 30-cell period, so `distance` wraps on the wrong period and every separation
crossing the seam is inflated by one. And `min-n-of` breaks ties at random: from a fixed
centre, five successive seedings of a 16-cell focus returned five different cell sets, 13
cells common to all and 3 drawn each time from 7 tied candidates.

Neither defect touches the rules, the coupling operator or the dynamics. The self-check, the
threshold validation and the coupling-form experiment above are unaffected, as is
`parity_gate.py`, which passes unaltered.

The `compact focus` mode has since been removed from the model. `JunctionalRescue.nlogox` now
offers `compact block` with a `block-side` slider, and experiment `4-geometric-escape` sweeps
that over the two regular lattices; `delaunay_eta0.0` was dropped from it, blocks being
undefined on an irregular graph, so escape there is a Python-side result. The model as
shipped reproduces the authoritative table: 12 of 16 retained at c = 1.0, block-side 4. The
previous model file is kept beside it as `JunctionalRescue_pre-block-seeding.nlogox`.

| focus size m | NetLogo Moore-8 | Python Moore-8 | NetLogo Delaunay | Python Delaunay |
| --- | --- | --- | --- | --- |

| focus size m | NetLogo Moore-8 | Python Moore-8 | NetLogo Delaunay | Python Delaunay |
| --- | --- | --- | --- | --- |
| 1 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 | 0.000 | 0.000 | 0.000 | 0.000 |
| 4 | 0.000 | 0.000 | 0.000 | 0.000 |
| 9 | 0.000 | 0.000 | 0.000 | 0.148 |
| 16 | 0.500 | 0.500 | 0.500 | 0.531 |
| 25 | 0.847 | 0.840 | 0.760 | 0.840 |
| 36 | 0.991 | 0.954 | 0.861 | 0.861 |
| 49 | 0.973 | 0.963 | 0.884 | 0.891 |
| 64 | 0.982 | 0.984 | 0.930 | 0.927 |
| 100 | 0.998 | 0.982 | 0.957 | 0.963 |
| 144 | 0.997 | 0.994 | 0.962 | 0.965 |
| 196 | 0.999 | 0.996 | 0.978 | 0.978 |

The gross behaviour in this table survives the correction — small foci cleared, large foci
retained, Delaunay graphs retaining less than the lattices at matched size — and the
corrected sweep moves the lattice entries only modestly, the largest change being m = 16 on
the square lattice from 0.500 to 0.625. What does not survive is the earlier reading of the
residual differences.

Those were attributed here to tie-breaking changing the focus *shape*, with the remark that
the sensitivity "is the effect under study, not an implementation difference". That reading
was wrong on the lattices. With distance measured on the torus and ties broken by cell index,
a given focus size yields one outcome: across 116 interior centres on the square lattice, a
16-cell focus retains 12 cells every time and a 25-cell focus 21 every time. The spread was
the defects, not the physics.

The m = 9 Delaunay disagreement is the exception and stands as described: those calls already
wrapped correctly, random positions produce no exact ties, and the variation there is genuine
inhomogeneity of the graph.

## How to run it

GUI: open `JunctionalRescue.nlogox` in NetLogo 7.0.4, keep `tissues/` beside it, press
**setup** then **relax**. **check attractors** writes the self-check to the output pane.

Headless:

    export JAVA_HOME=<conda env>/lib/jvm
    bash "NetLogo 7.0.4/netlogo-headless.sh" -Duser.home="$(pwd)/nlhome" \
         --model JunctionalRescue.nlogox --experiment 2-threshold-by-geometry \
         --table out.csv --threads 8

`-Duser.home` pointing at a writable directory is required; without it NetLogo fails trying
to create its extensions folder.

Block-seeded escape parity, reproducing the authoritative table above. With `seeding` set to
**compact block**, one size is simply:

    setup set coupling-c 1.0 relax show count cells with [is-csc?]

For the whole sweep in one line, paste this into the Command Center; it sets the coupling
itself, since `setup` does not touch the sliders:

    foreach [1 2 3 4 12] [ kk -> setup set coupling-c 1.0
      let o floor ((lattice-side - kk) / 2)
      ask cells [ set state diff-state ]
      ask cells with [ (cell-id mod lattice-side) >= o
                       and (cell-id mod lattice-side) < o + kk
                       and floor (cell-id / lattice-side) >= o
                       and floor (cell-id / lattice-side) < o + kk ]
        [ set state csc-state ]
      relax
      show (word kk "x" kk " -> " count cells with [is-csc?]) ]

`micro-steps` should be non-zero for every size. A zero there with the seed count returned
unchanged means `relax` found no cell wanting to move, which at c = 0.6 is the correct
answer for every block from 2x2 up and at c = 1.0 means the coupling did not take.
