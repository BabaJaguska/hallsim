# Demos

Use examples of hallsim. 
The walkthrough reproduces the
demonstration in the paper that introduces the framework (Belic M, Furman D, 'An AI-ready compositional framework for mechanistic aging research and in silico intervention testing.', 2026).
Several other demos are listed
after it, and the last section connects an AI assistant to hallsim and shows
what it can do there.

Every command runs from the repository root after `make install` (or `pip install hallsim`). Under
[uv](https://docs.astral.sh/uv/), put `uv run` in front of each command
instead.

## Walkthrough: multi-hallmark demo composite

Three published models are composed into one system, simulated under
etoposide-induced senescence with and without rapamycin, and compared with
gene expression measured in human fibroblasts.

### The models

Each model is imported as SBML from its BioModels deposit.

- **Dalle Pezze et al. 2014**
  ([BIOMD0000000582](https://www.ebi.ac.uk/biomodels/BIOMD0000000582),
  *PLoS Comput Biol* 10:e1003728). Pathways to cellular senescence in
  irradiated human fibroblasts: DNA damage and its repair, signalling
  through mTORC1, AMPK, Akt and FoxO3a, mitochondrial function and ROS, and
  the senescence markers CDKN1A (p21) and SA-β-gal. Time is in days. In the
  composite it carries the DNA damage, the nutrient sensing and the
  senescence markers. Etoposide acts on its DNA damage rate and rapamycin
  on its mTORC1 phosphorylation rate.
- **Geva-Zatorsky et al. 2006**
  ([BIOMD0000000157](https://www.ebi.ac.uk/biomodels/BIOMD0000000157),
  *Mol Syst Biol* 2:2006.0033). The p53–Mdm2 negative feedback loop, whose
  pulses of p53 its authors fitted to single irradiated cells. Three
  species: p53, an Mdm2 precursor that stands for the transcript, and Mdm2.
  Time is in hours. The model describes damaged cells only: it has no
  damage input and pulses at its published parameters. In the composite,
  the coupling from DNA damage in the first model is what switches its
  pulses on.
- **Proctor et al. 2007**
  ([BIOMD0000000105](https://www.ebi.ac.uk/biomodels/BIOMD0000000105),
  *BMC Syst Biol* 1:17). The ubiquitin–proteasome system: native protein is
  misfolded by ROS, then refolded, ubiquitinated and degraded by the
  proteasome, or aggregated. Time is in seconds. In the composite it
  carries protein homeostasis.

The models are joined by four coupling edges, defined in
[`models/multi_hallmark.py`](models/multi_hallmark.py). Three state a
mechanism taken from the literature, and the fourth joins the ROS pools of
two models into one:

| From | To | Mechanism |
|---|---|---|
| DNA damage (Dalle Pezze) | p53 degradation (Geva-Zatorsky) | Damage stabilises p53, which starts the pulses |
| p53 (Geva-Zatorsky) | CDKN1A (Dalle Pezze) | p53 induces CDKN1A |
| ROS (Dalle Pezze) | ROS (Proctor) | One ROS pool, read by the misfolding rate |
| Active mTORC1 (Dalle Pezze) | Protein synthesis (Proctor) | mTORC1 drives protein synthesis |

### The data

[GSE248823](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE248823),
from Tighanimine et al. 2024 (*Nature Metabolism* 6:323–342). WI-38 human
fibroblasts were made senescent with etoposide at 20 µM for two days, after
which the drug was washed out. In the rapamycin condition, rapamycin at
20 nM was added at the washout on day 2 and kept in the medium until
harvest. Expression was measured on Affymetrix Human Transcriptome Array
2.0, with two replicates per condition and day. The series also holds
RAS-induced senescence, which the walkthrough does not use.

| Condition | Sampled on | Role in the walkthrough |
|---|---|---|
| Etoposide | days 0, 7 and 14 | Calibration |
| Etoposide + rapamycin | days 7 and 14 | Test |

Array values are log2 intensities. The two replicates are averaged and each
gene is expressed as its log2 fold change from day 0 of the etoposide
condition. Day 0 is the baseline for both conditions, because rapamycin is
not added until day 2. The composite is simulated under the same protocol
and read the same way, as fold change from its own day 0.

Six genes are compared, each with the model quantity that stands for it:

| Gene | Model quantity | Store path |
|---|---|---|
| CDKN1A | CDKN1A (p21) in Dalle Pezze | `dp14/CDKN1A` |
| GLB1 | SA-β-gal in Dalle Pezze | `dp14/SA_beta_gal` |
| BNIP3 | Active FoxO3a in Dalle Pezze, of which BNIP3 is a target | `dp14/FoxO3a` |
| DDB2 | Amplitude of the p53 pulses in Geva-Zatorsky; DDB2 is a p53 target | `gz06/x` |
| MDM2 | Amplitude of the Mdm2 precursor in Geva-Zatorsky | `gz06/y0` |
| HSPA1A | Misfolded protein in Proctor, the load HSP70 responds to | `p07/MisP` |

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
  observable                    gene          Δ_sim·sign      Δ_data  match
  dp14/CDKN1A                   CDKN1A           +0.8108     +0.5270  OK
  dp14/SA_beta_gal              GLB1             +1.2499     +0.0975  OK
  dp14/FoxO3a                   BNIP3            +0.0380     +0.1703  OK
  gz06/x                        DDB2             +0.3646     +0.2018  OK
  gz06/y0                       MDM2             +0.2534     +0.5904  OK
  p07/MisP                      HSPA1A           -0.1752     -0.2101  OK
```

The header names the condition and the day: `DDIS` is the etoposide
condition, `RAPA` the etoposide plus rapamycin condition, and `t7` is day 7.
`observable` is the model quantity read for each gene. `Δ_sim` is the log2
fold change of that quantity in the simulation, from day 0 to the day in
the header. `Δ_data` is the measured log2 fold change of the gene's
expression over the same interval. `match` is `OK` when the two have the
same sign, meaning the model moves the gene in the measured direction, up
or down.

The warnings printed first come from the checks every composite runs when it
is built. Here they report the feedback loop the three models form through
their coupling edges, and which reporter genes are read from a protein or
from a species with no annotation.

Results go to `outputs/multi_hallmark_calibrate/<timestamp>/`.

### 3. Calibrate, and score the held-out condition

```bash
simulate demo multi-hallmark calibrate
```

Takes about ten minutes on a laptop CPU. It repeats step 2, then fits four
parameters by gradient descent through the ODE solve, for 150 steps, using
the etoposide condition only. Three of the four are in Dalle Pezze
(SA-β-gal decay, CDKN1A transcription, DNA repair) and one is in
Geva-Zatorsky (Mdm2 degradation). Each starts at its published value, and
the loss is the mean squared difference between simulated and measured
fold change over the six genes on days 7 and 14, plus a small penalty that
keeps each parameter near its published value. The rapamycin condition is
never seen by the fit and is scored afterwards.

The run ends with a before-and-after table for each condition and day, and
the fitted values:

```
[HELD-OUT] RAPA_vs_ctrl
  day 7   gene       measured  model(oob)  model(cal)     |err|oob→cal
           CDKN1A       +0.156     +0.3528     +0.4438    0.196→0.287
           GLB1         +0.120     +0.9353     +0.3824    0.815→0.262
           BNIP3        -0.136     -0.2551     -0.2921    0.119→0.156
           DDB2         +0.086     +0.2523     +0.4032    0.166→0.317
           MDM2         +0.298     +0.1817     +0.2749    0.116→0.023
           HSPA1A       -0.061     -0.4005     -0.4019    0.339→0.341
           mean|err|                                      0.292→0.231    sign 100→100%  ρ +0.54→+0.54

fitted parameters (init → fit):
  sa_beta_gal_decay        0.15482 →      0.33598
  CDKN1A_transcr          0.085218 →      0.13705
  mdm2_degradation             0.8 →      0.71543
  dna_repair               0.32572 →       0.2748
```

`model(oob)` is the composite at its published parameter values and
`model(cal)` after the fit.

### 4. The results

Each run writes its results to a folder of its own,
`outputs/multi_hallmark_calibrate/<timestamp>/`:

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
simulate screen 582
```

```
[FLAG] 582
  37 species, 59 params, annot 65%, ‖f(y0)‖/‖y0‖ 1.59e+03
  flags: IC is not a rest state (‖f(y0)‖/‖y0‖ = 1.59e+03) — most of the run is relaxation; nothing in this composite reads biomodel_582/Nil, and they outgrow every state it does read, so their growth is by construction and is not counted as divergence — wire a reader before treating one as an output; not at rest: tau=0.000148
  biomodel_582: NOT-AT-REST                            max|y|=6.99e+05  tol-rel-diff=0.0264  [biomodel_582/Mitophagy moves 100% in 0.000148 vs a 0.025 save step (a time-dependent term is live at t=0, so this includes the stimulus)]
```

A flag is advice on how to use the model, not a rejection. The Dalle Pezze
model runs. Its published starting values are not a steady state, so a run
begins with the model settling, and the user decides whether to equilibrate
it first. `Nil` is the model's sink species, which only accumulates.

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

## Other demos

Each is one command. Times are from a laptop CPU; a first run also
compiles, which adds a few seconds.

| Command | What it shows | Models | Time | Output |
|---|---|---|---|---|
| `simulate demo compose` | Composition at its smallest: two processes written in Python write to one store path and are solved as one system | ROS production and antioxidant defence, defined in the demo | 3 s | The processes, the wiring and the ROS trajectory, printed |
| `simulate demo compose-kick` | A perturbation applied in the middle of a run, and the recovery from it | The same two processes and a kick of +5 µM ROS at t = 50 | 3 s | The ROS trajectory around the kick, printed |
| `simulate demo validate` | The checks every composite runs when it is built: units that differ on a shared path and are reconciled, a missing annotation, a feedback loop | Two toy processes that disagree in units | 1 s | The validation report, printed |
| `simulate demo multiscale` | Continuous, discrete and event processes in one run: two rates a hundredfold apart, an update every 20 s, and an alarm that fires when ROS passes a threshold | Toy processes defined in the demo | 3 s | A table of ROS, update count and alarm state over time, and the events fired |
| `simulate demo clamp` | Chronic against transient exposure: a species the model consumes is held at a setpoint by a clamp edge, and the clamp rate is swept against the offset it leaves | A ligand-uptake model defined in the demo | 5 s | `outputs/clamp_setpoint/clamp_setpoint.png` |
| `simulate demo stiffness` | How stiff each group of the walkthrough's composite is, and which solver class the scheduler therefore picks | The three models of the walkthrough | 4 s | One line per group: stiffness index and solver class |
| `simulate demo gz06-damage-scan` | Where to attach a coupling edge: three degradation rates of the p53 oscillator are scanned for a Hopf bifurcation, to find the one a DNA-damage signal crosses | Geva-Zatorsky 2006 ([BIOMD0000000157](https://www.ebi.ac.uk/biomodels/BIOMD0000000157)) | 45 s | One table and verdict per parameter, printed |
| `simulate demo proctor2007-ssa` | Stochastic simulation of an imported model at reaction level: six independent Gillespie runs of 24 hours | Proctor 2007 ([BIOMD0000000105](https://www.ebi.ac.uk/biomodels/BIOMD0000000105)) | 6 s | `outputs/proctor2007_ssa/trajectories.png` |
| `simulate demo hallmark-levers` | An interactive page with one slider per hallmark of aging: each move re-solves the walkthrough's composite and redraws it. Needs the `app` extra (`pip install -e ".[app]"`) | The three models of the walkthrough | starts in about 10 s | A page served at `http://127.0.0.1:8050` |

`simulate demo --help` lists the commands and `simulate demo <name> --help`
the options of each. The walkthrough's own command has further modes
(`score`, `sweep`, `export`), described by `simulate demo multi-hallmark
--help`.

## Using hallsim from an AI assistant

`hallsim mcp` starts a [Model Context Protocol](https://modelcontextprotocol.io)
server. It hands an assistant four things as tools it can call: the model
search, the data search, the per-model screen and the composability
analysis. No language model runs inside hallsim. The assistant is whichever
MCP client is connected, and the server only answers its tool calls.
Composing, calibrating and simulating take a live Python object and are done
in Python, which a coding assistant can also write and run.

### Install and connect

The server needs the `mcp` extra:

```bash
pip install "hallsim[mcp]"       # or, from a clone: pip install -e ".[mcp]"
```

**Claude Code.** Register the server once:

```bash
claude mcp add hallsim -- hallsim mcp
```

Claude Code then starts `hallsim mcp` itself at the beginning of a session
and talks to it over stdio. `claude mcp list` shows whether the server
connects, and `/mcp` inside a session lists its tools.

**Claude Desktop.** Add the server to `claude_desktop_config.json`
(`~/Library/Application Support/Claude/` on macOS, `%APPDATA%\Claude\` on
Windows) and restart the application:

```json
{
  "mcpServers": {
    "hallsim": {
      "command": "hallsim",
      "args": ["mcp"]
    }
  }
}
```

Claude Desktop does not read the shell's `PATH`, so give `command` the full
path that `which hallsim` prints.

**Any other MCP client.** Over stdio, the client launches `hallsim mcp` as a
subprocess; the block above is the usual way to say so. Over HTTP, start the
server yourself and point the client at its address:

```bash
hallsim mcp --http --port 8000
```

This serves the same tools at `http://127.0.0.1:8000/mcp`. In Claude Code
that is `claude mcp add --transport http hallsim http://127.0.0.1:8000/mcp`.

### The tools

| Tool | What it does | Network |
|---|---|---|
| `sources` | Lists the model and data repositories the searches can ask, and the ones asked by default | no |
| `find_models` | Searches BioModels for deposited models matching a query; on request also JWS Online, ModelDB, Physiome and Europe PMC supplements | yes |
| `census_models` | Searches the census of BioModels that ships with hallsim: each deposit with the first screening gate it did not clear and what would fix it | no |
| `species_roles` | For each deposit, says whether the species matching a pattern are produced, consumed, read or supplied as an input | yes |
| `screen_model` | Imports one deposit and runs the per-model screen on it, the check `simulate screen` runs | yes |
| `analyze_composability` | Says what two or more deposits share, the rewiring that would merge them, and what validation finds on them merged that way, as `simulate composability` does | yes |
| `find_data` | Searches the data repositories for datasets matching a query, each hit with its arms, control and timepoints | yes |
| `dataset_design` | Reads the design of one GEO series or GEO DataSet by accession | yes |
| `census_datasets` | Searches the shipped census of datasets a reader can open, each with its contrast and loader | no |
| `paper_datasets` | Lists what Europe PMC links to a paper: datasets, supplement, and BioModels deposits built from it | yes |

Every tool returns JSON. Each carries a description and an input schema that
the client reads when it connects, which is how an assistant knows when to
call it and with which arguments.

### A worked session

The session below retraces how the models and the dataset of the
walkthrough above could be found, one request at a time. Each step gives the
kind of request a user types, the tool the assistant calls for it, and the
result. The results were recorded by calling the tools from a script, so
they are what the server returns; which tool an assistant chooses for a
request, and how it words its reply, depends on the assistant. Results are
trimmed: `…` marks omitted fields and entries, and lists of hits are shown
as tables.

#### 1. What can be searched

> Which model and data repositories can you search?

The assistant calls `sources`:

```json
{
  "models": ["biomodels", "jws", "europepmc", "modeldb", "biosimulations", "physiome"],
  "models_default": ["biomodels"],
  "data": ["omicsdi", "geo", "geo-datasets", "expression-atlas", "petab", "zenodo",
           "pride", "metabolights", "metabolomics-workbench", "arrayexpress",
           "bioimages", "encode"],
  "data_default": ["omicsdi", "geo", "zenodo", "geo-datasets", "petab", "encode"]
}
```

#### 2. Find a model

> Find me a published model of cellular senescence with mitochondrial
> dysfunction.

The assistant calls `find_models`. Five hits come back, all from BioModels,
the repository searched by default. Asking for every repository adds JWS
Online, ModelDB, Physiome and Europe PMC supplements.

| source | id | name | curated |
|---|---|---|---|
| biomodels | BIOMD0000000582 | DallePezze2014 - Cellular senescene-induced mitochondrial dysfunction | true |
| biomodels | MODEL1608250000 | Cardiomyocyte Telomere Damage | false |
| biomodels | MODEL1608250001 | Cardiomyocyte Telomere Damage by ROS without Cell Division | false |
| biomodels | MODEL2312140001 | Sizek2023 - Mitochondrial Dysfunction-Associated Senescence (MiDAS) with cell cycle and apoptosis | false |
| biomodels | BIOMD0000000287 | Passos2010_DNAdamage_CellularSenescence | true |

#### 3. Screen the hits

> Screen those five models.

The assistant calls `screen_model` once per model:

| model | status | what the screen says |
|---|---|---|
| BIOMD0000000582 | flag | does not start at rest; its sink species grows by construction |
| MODEL1608250000 | flag | no ontology identifiers; no declared time unit; does not start at rest; tolerance-sensitive; still growing at the end of the run |
| MODEL1608250001 | flag | ten rates are zero in the deposit; no ontology identifiers; no declared time unit |
| MODEL2312140001 | reject | a Boolean model, with no rate laws to integrate |
| BIOMD0000000287 | flag | carries its own treatment protocol; no declared time unit |

A reject is a model that does not import or gives no usable trajectory. A
flag is advice on how to use one that does. The walkthrough uses the first
hit, BIOMD0000000582. Its flag says to decide whether to equilibrate the
model before applying a treatment.

#### 4. What the models produce

> In the two curated hits, what does each model do with DNA damage, ROS and
> mTORC1: produce them, consume them, or only read them?

The assistant calls `species_roles` on the two:

```json
[
  {"model_id": "BIOMD0000000582", "status": "match",
   "roles": [["DNA_damage", ["produces", "consumes", "reads"]],
             ["ROS", ["produces", "consumes", "reads"]],
             ["mTORC1", ["produces", "consumes", "reads"]],
             ["mTORC1_pS2448", ["produces", "consumes", "reads"]]],
   "n_species": 40, "n_reactions": 41, "note": ""},
  {"model_id": "BIOMD0000000287", "status": "match",
   "roles": [["ROS", ["produces", "consumes"]],
             ["basalROS", ["produces", "consumes"]]],
   "n_species": 23, "n_reactions": 37, "note": ""}
]
```

Dalle Pezze 2014 produces all three itself, and Passos 2010 carries only
ROS. A deposit that only read a quantity would be the downstream half of a
composite, and whatever produces that quantity the edge to attach.

#### 5. Check what the models share

> I want to join BIOMD0000000582 with the Geva-Zatorsky 2006 p53 oscillator
> (BIOMD0000000157) and the Proctor 2007 protein homeostasis model
> (BIOMD0000000105). What do the three share, and do they compose as
> deposited?

The assistant calls `analyze_composability` on the three deposits:

```json
{
  "models": {"BIOMD0000000582": "BIOMD0000000582", "BIOMD0000000157": "BIOMD0000000157",
             "BIOMD0000000105": "BIOMD0000000105"},
  "identified": {"BIOMD0000000582": [2, 37], "BIOMD0000000157": [0, 3],
                 "BIOMD0000000105": [0, 35]},
  "matches": [],
  "suggested_rewire": {},
  "related": [
    {"identifier": "chebi:CHEBI:26523",
     "paths_a": [["BIOMD0000000582/m/ROS", "is"]],
     "paths_b": [["BIOMD0000000105/m/ROS", "isVersionOf"]]}
  ],
  "errors": [
    "Members disagree about how long one unit of t is, so they advance at different real-world rates on a shared clock -- 1 s/unit: BIOMD0000000105.m; 3600 s/unit: BIOMD0000000157.m; 86400 s/unit: BIOMD0000000582.m. Put them on one clock with proc.reconciled_to(canonical_seconds). …"
  ],
  "warnings": [
    "2 imported members declare no timescale, so the Scheduler does not separate them by rate and solves them in one group. …"
  ]
}
```

`identified` gives, per model, the paths carrying an `is` annotation out of
all its paths: 2 of 37, 0 of 3 and 0 of 35. `matches` is empty: no species
is annotated as the same entity in two of the models, so there is nothing
to merge and `suggested_rewire` is empty. Both ROS pools carry the same ChEBI term under
different qualifiers, which is reported under `related` and never merged.
The error says the three models count time in seconds, hours and days. The
assistant now knows what the composite has to do: put the models on one
clock, and join them by coupling edges, each a stated mechanism.

#### 6. Find data

> Is there expression data in GEO on etoposide-induced senescence in human
> fibroblasts, ideally with rapamycin?

The assistant calls `find_data`. The request names GEO, so only GEO is
searched. A request that names no repository searches the default
repositories listed in step 1.

| source | accession | title | n_samples | platform | pubmed | design_summary |
|---|---|---|---|---|---|---|
| geo | GSE248824 | Glycerol-3-phosphate and Phosphoethanolamine homeostatic switch triggers senescence by rewiring lipid metabolism | 83 | GPL17586 | 38409325 | 17 arms, 6 timepoints h |
| geo | GSE248823 | Glycerol-3-phosphate and Phosphoethanolamine homeostatic switch triggers senescence by rewiring lipid metabolism II | 20 | GPL17586 | 38409325 | 4 arms, 3 timepoints d |

Both come from the same paper. The first is a SuperSeries that holds all
of the paper's experiments, and the second, GSE248823, is the one of them
with the rapamycin condition, which is the dataset the walkthrough uses.
Each hit also carries its sample titles, its summary and the design read
from them.

#### 7. Read the design

> What is the design of GSE248823: which arms, which control, which
> timepoints?

The assistant calls `dataset_design`:

```json
{
  "source": "geo",
  "accession": "GSE248823",
  "title": "Glycerol-3-phosphate and Phosphoethanolamine homeostatic switch triggers senescence by rewiring lipid metabolism II",
  "kind": "Expression profiling by array",
  "organism": "Homo sapiens",
  "n_samples": 20,
  "platform": "GPL17586",
  …
  "samples": ["WI38_RNA_PHARM_INHIB_RAS_D00_REP2", "WI38_RNA_PHARM_INHIB_RAS_D07_REP1", …],
  …
  "pubmed": "38409325",
  …
  "design": {
    "arms": ["ETOPOSIDE", "ETOPOSIDE RAPAMYCIN", "RAS", "RAS DMOG"],
    "control": null,
    "per_arm": [["ETOPOSIDE", [0.0, 7.0, 14.0]],
                ["ETOPOSIDE RAPAMYCIN", [7.0, 14.0]],
                ["RAS", [0.0, 4.0, 7.0]],
                ["RAS DMOG", [4.0, 7.0]]],
    "time_unit": "d",
    "n_titles": 20,
    "n_subjects": 0
  },
  "design_summary": "4 arms, 3 timepoints d"
}
```

The arms and days are read from the sample titles. The titles name no
control arm, so `control` is null: the baseline is day 0 of the etoposide
arm, which is what the walkthrough reads each condition against.

#### 8. Follow the papers

> What data and models does the Dalle Pezze 2014 paper itself deposit or
> cite?

The assistant calls `paper_datasets`:

```json
{
  "pubmed": "25166345",
  "pmcid": "PMC4159174",
  "has_data": true,
  "has_supplement": true,
  "datasets": [
    {"source": "supplement", "accession": "PMC4159174", "title": "supplementary files", …}
  ],
  "chemicals": [],
  "biomodels": ["BIOMD0000000582"]
}
```

This is the paper of the model, not of the GEO dataset, which comes from a
different study. From the answer the assistant reports that the model's
paper deposited no dataset in a public repository: the measurements the
model was built on are in the article's supplementary files. The one model
it deposited in BioModels is BIOMD0000000582, the model found in step 2.

#### From here on, Python

The session ends with the models chosen and screened, what they share, and
a dataset with a known design. Building the composite from them, calibrating it and
simulating it are Python: [`models/multi_hallmark.py`](models/multi_hallmark.py)
is that composite for these three models, and steps 2 and 3 of the
walkthrough run it. A coding assistant writes and runs that code in the
same session in which it called the tools.
