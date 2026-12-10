# Demos

Worked examples of hallsim. Start with the walkthrough: it reproduces the
demonstration in the paper with three commands. The other demos are listed
after it.

Every command runs from the repository root after `make install`. Under
[uv](https://docs.astral.sh/uv/), put `uv run` in front of each command
instead.

## Walkthrough: the paper's demonstration

Three published models are composed into one system, simulated under
etoposide-induced senescence with and without rapamycin, and compared with
gene expression measured in human fibroblasts.

| | |
|---|---|
| Models | Dalle Pezze 2014 ([BIOMD0000000582](https://www.ebi.ac.uk/biomodels/BIOMD0000000582): mTOR signalling, DNA damage, senescence markers), Geva-Zatorsky 2006 ([BIOMD0000000157](https://www.ebi.ac.uk/biomodels/BIOMD0000000157): the p53–Mdm2 oscillator), Proctor 2007 ([BIOMD0000000105](https://www.ebi.ac.uk/biomodels/BIOMD0000000105): protein homeostasis) |
| Data | [GSE248823](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE248823): WI-38 fibroblasts on Affymetrix HTA 2.0 arrays, two replicates per condition. Etoposide for two days, sampled on days 0, 7 and 14; the same with rapamycin from day 2, sampled on days 7 and 14 |
| Composite | [`models/multi_hallmark.py`](models/multi_hallmark.py) |
| Script | [`multi_hallmark_calibrate.py`](multi_hallmark_calibrate.py) |

The dataset, the sample mapping and the calibration method are described in
[docs/calibration.md](../docs/calibration.md#the-demo-dataset--gse248823).

### 1. Download the data

```bash
simulate demo multi-hallmark fetch-data
```

Writes the series matrix and the platform annotation (about 185 MB) to
`data/FibroblastsDNA_dmg_Rapamycin/`, with their checksums beside them. This
step is optional: `run` does it on first use.

```bash
ls -lh data/FibroblastsDNA_dmg_Rapamycin/
```

### 2. Score the composite before any fitting

```bash
simulate demo multi-hallmark run
```

Takes about a minute. It builds the composite, simulates 14 days under each
condition, and compares the log2 fold change from day 0 of six reporter
genes with the measured one. One block is printed per condition and day:

```
DDIS_vs_ctrl@t7: sign agreement = 100.0% (6/6), Spearman r = +0.257
  observable                    gene        from         Δ_sim·sign      Δ_data  match
  dp14/CDKN1A                   CDKN1A      supplied        +0.8108     +0.5270  OK
  dp14/SA_beta_gal              GLB1        supplied        +1.2500     +0.0975  OK
  dp14/FoxO3a                   BNIP3       supplied        +0.0325     +0.1703  OK
  gz06/x                        DDB2        supplied        +0.3647     +0.2018  OK
  gz06/y0                       MDM2        supplied        +0.2547     +0.5904  OK
  p07/MisP                      HSPA1A      supplied        -0.1620     -0.2101  OK
```

`observable` is the model quantity read for each gene, `Δ_sim` and `Δ_data`
are the simulated and measured fold changes, and `match` says whether their
signs agree. `DDIS` is the etoposide condition and `RAPA` the etoposide plus
rapamycin condition; each is read against day 0.

The warnings printed first come from the checks every composite runs when it
is built. Here they report the feedback loop the three models form through
their coupling edges, and which reporter genes are read from a protein or
from a species with no annotation.

Results go to `outputs/multi_hallmark_calibrate/<timestamp>/`.

### 3. Calibrate, and score the held-out condition

```bash
simulate demo multi-hallmark calibrate
```

Takes about half an hour on a laptop CPU. It repeats step 2, then fits four
parameters by gradient descent through the ODE solve, for 150 steps, using
the etoposide condition only. The rapamycin condition is never seen by the
fit and is scored afterwards.

The run ends with a before-and-after table for each condition and day, and
the fitted values:

```
[HELD-OUT] RAPA_vs_ctrl
  day 7   gene       measured  model(oob)  model(cal)     |err|oob→cal
           CDKN1A       +0.156     +0.3529     +0.4586    0.196→0.302
           GLB1         +0.120     +0.9355     +0.3812    0.815→0.261
           BNIP3        -0.136     -0.2608     -0.2986    0.124→0.162
           DDB2         +0.086     +0.2529     +0.4154    0.167→0.329
           MDM2         +0.298     +0.1826     +0.2847    0.115→0.013
           HSPA1A       -0.061     -0.3865     -0.3879    0.325→0.327
           mean|err|                                      0.291→0.232    sign 100→100%  ρ +0.54→+0.54

fitted parameters (init → fit):
  sa_beta_gal_decay        0.15482 →        0.336
  CDKN1A_transcr          0.085218 →      0.13665
  mdm2_degradation             0.8 →      0.72075
  dna_repair               0.32572 →      0.26646
```

`model(oob)` is the composite at its published parameter values and
`model(cal)` after the fit.

### 4. What the run folder holds

| File | Content |
|---|---|
| `concordance_table.csv`, `.png` | Rank correlation and mean absolute error per condition and day, before and after the fit |
| `reporter_table.csv`, `.png` | Measured and simulated fold change for every gene, condition and day |
| `A_species_levels.png` | Levels of the six reporter species over 14 days in the calibrated composite: untreated, etoposide, and etoposide plus rapamycin |
| `B_reporter_fold_changes.png` | The same species as fold change from day 0, at published and at calibrated parameters, with the measured points |
| `reporter_concordance_oob.png`, `reporter_concordance_calibrated.png` | Simulated against measured fold change for each gene, condition and day, before and after the fit |
| `oob_concordance_table.png`, `oob_overview.png` | The step 2 result |
| `training_history.png` | Loss over the 150 steps |
| `graph.png` | The composite's topology: the three imported models, the coupling edges between them, and the drives that apply each condition |
| `summary.json`, `config.json` | Fitted values, loss, settings and data checksums of this run |
| `checkpoint.npz` | The fitted parameters, for `simulate demo multi-hallmark score` and `export` |

### 5. The same models, one workflow stage at a time

The demonstration builds its composite in code. Two stages of the workflow
can be run on its models directly.

Screen one model on its own:

```bash
simulate screen 157
```

```
[FLAG] 157
  3 species, 9 params, annot 67%, ‖f(y0)‖/‖y0‖ 1.32
  flags: set to exactly zero in the deposit: alpha_x — a term at zero was put there by someone, and a relative handle on one cannot move it; IC is not a rest state (‖f(y0)‖/‖y0‖ = 1.32) — most of the run is relaxation; tolerance-sensitive (0.373 peak-relative between rtol 1e-03 and 1e-07) — integrate at rtol <= 1e-07; on a limit cycle this is usually phase drift rather than an unstable trajectory
  biomodel_157: TOLERANCE-SENSITIVE                    max|y|=1.07  tol-rel-diff=0.373  [rtol 1e-03 vs 1e-07 disagree by 37%]
```

A flag is advice on how to use the model, not a rejection. The p53
oscillator runs; its trajectory depends on the solver tolerance, so it is
integrated at a tight one, and it does not start at rest.

Check what the three models share and whether they compose as deposited:

```bash
simulate composability 582 157 105
```

```
No store paths annotated as the same entity across composites (paths with an `is` annotation: biomodel_582 2 of 37, biomodel_157 0 of 3, biomodel_105 0 of 35).

Related, not the same entity: 1 identifier(s) shared under another qualifier.
  chebi:CHEBI:26523    biomodel_582: biomodel_582/m/ROS (is)  |  biomodel_105: biomodel_105/m/ROS (isVersionOf)

Validation: 1 error(s), 1 warning(s), 0 info

[ERROR  ] (units) Members disagree about how long one unit of t is, so they advance at different real-world rates on a shared clock -- 1 s/unit: biomodel_105.m; 3600 s/unit: biomodel_157.m; 86400 s/unit: biomodel_582.m. Put them on one clock with proc.reconciled_to(canonical_seconds). 1 of these did not declare a time unit and were assumed to be in seconds (biomodel_105.m), so the mismatch may be an undeclared unit rather than a real difference.
[WARNING] (scheduling) 2 imported members declare no timescale, so the Scheduler does not separate them by rate and solves them in one group. Their sources are written in different time units, a first estimate in seconds of how fast each moves -- biomodel_157.m timescale=3600, biomodel_582.m timescale=86400. Declare a timescale on each at import, these or measured ones, and members further apart than the grouping ratio are solved in groups of their own.
```

No species is annotated as the same entity in two of the models, so nothing
is merged: they are joined by coupling edges, each a stated mechanism, in
[`models/multi_hallmark.py`](models/multi_hallmark.py). The models also run
in seconds, hours and days, which is why the composite rescales each onto
days before joining them, and declares those three timescales so the
proteostasis model is solved in a group of its own.
