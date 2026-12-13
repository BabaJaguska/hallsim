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

`supply mcp` starts a [Model Context Protocol](https://modelcontextprotocol.io)
server. It hands an assistant four things as tools it can call: the model
search, the data search, the per-model screen and the composability
analysis. No language model runs inside hallsim. The assistant is whichever
MCP client is connected, and the server only answers its tool calls.
Composing, calibrating and simulating take a live Python object and are done
in Python, which a coding assistant can also write and run.

### Install and connect

The server needs the `mcp` extra. From the repository root:

```bash
pip install -e ".[mcp]"
```

**Claude Code.** Register the server once:

```bash
claude mcp add hallsim -- supply mcp
```

Claude Code then starts `supply mcp` itself at the beginning of a session
and talks to it over stdio. `claude mcp list` shows the registered servers.

**Claude Desktop.** Add the server to `claude_desktop_config.json`
(`~/Library/Application Support/Claude/` on macOS, `%APPDATA%\Claude\` on
Windows) and restart the application:

```json
{
  "mcpServers": {
    "hallsim": {
      "command": "supply",
      "args": ["mcp"]
    }
  }
}
```

Claude Desktop does not read the shell's `PATH`, so give `command` the full
path that `which supply` prints.

**Any other MCP client.** Over stdio, the client launches `supply mcp` as a
subprocess; the block above is the usual way to say so. Over HTTP, start the
server yourself and point the client at its address:

```bash
supply mcp --http --port 8000
```

This serves the same tools at `http://127.0.0.1:8000/mcp`. In Claude Code
that is `claude mcp add --transport http hallsim http://127.0.0.1:8000/mcp`.

To check the connection without an assistant, list the tools from Python:

```python
import asyncio
from fastmcp import Client

config = {"mcpServers": {"hallsim": {"command": "supply", "args": ["mcp"]}}}


async def main():
    async with Client(config) as client:
        for tool in await client.list_tools():
            print(tool.name)
        result = await client.call_tool("sources", {})
        print(result.data["data_default"])


asyncio.run(main())
```

```
find_models
find_data
dataset_design
paper_datasets
sources
species_roles
screen_model
analyze_composability
census_models
census_datasets
['omicsdi', 'geo', 'zenodo', 'geo-datasets', 'petab', 'encode']
```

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
kind of request a user types, the tool call it leads to, and the result. The
results were recorded by sending these calls from a scripted MCP client, so
they are what the server returns; which call an assistant chooses for a
request, and how it words its reply, depends on the assistant. Results are
trimmed: `…` marks omitted fields and entries, and lists of hits are shown
as tables.

#### 1. What can be searched

> Which model and data repositories can you search?

`sources` with no arguments:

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

> Find me a published model of the p53–Mdm2 oscillator.

```json
{"tool": "find_models", "arguments": {"query": "p53 Mdm2 oscillations", "limit": 10}}
```

Ten hits come back, all from BioModels, the repository asked by default.
`"sources": ["all"]` adds JWS Online, ModelDB, Physiome and Europe PMC
supplements, with `limit` applied to each repository.

| source | id | name | curated |
|---|---|---|---|
| biomodels | MODEL2005130001 | Ma2005-digital response of p53 to DNA damage-ATM Activation Module | false |
| biomodels | BIOMD0000000155 | Zatorsky2006_p53_Model6 | true |
| biomodels | BIOMD0000000154 | Zatorsky2006_p53_Model3 | true |
| biomodels | BIOMD0000000157 | Zatorsky2006_p53_Model4 | true |
| biomodels | BIOMD0000000156 | Zatorsky2006_p53_Model5 | true |
| biomodels | BIOMD0000000189 | Proctor2008 - p53/Mdm2 circuit - p53 stablisation by p14ARF | true |
| … | | | |

Geva-Zatorsky 2006 deposited six variants of the oscillator, which is why
the same paper fills most of the list.

#### 3. Choose among the variants, offline

> Which p53 models are in the census that ships with hallsim, and how far
> does each get through the screen?

```json
{"tool": "census_models", "arguments": {"pattern": "p53", "kind": "ode", "limit": 10}}
```

The answer names the snapshot (`"snapshot": "2026-09-28"`), counts every
match (`"n_matching": 23`) and returns the first ten rows. Three of the
Geva-Zatorsky variants among them:

| accession | name | stage | status | how |
|---|---|---|---|---|
| BIOMD0000000156 | Zatorsky2006_p53_Model5 | at_rest | flag | equilibrate before applying the experiment |
| BIOMD0000000157 | Zatorsky2006_p53_Model4 | at_rest | flag | integrate at the tolerance the screen names; equilibrate before applying the experiment |
| BIOMD0000000159 | Zatorsky2006_p53_Model1 | pass | pass | |

`stage` is the first gate a deposit did not clear and `how` says what would
clear it; `pass` is the best outcome. The walkthrough uses variant 4,
BIOMD0000000157.

#### 4. What the model does with p53

> In those hits, what does each model do with p53 and Mdm2: produce them,
> consume them, or only read them?

```json
{"tool": "species_roles",
 "arguments": {"model_ids": ["BIOMD0000000157", "BIOMD0000000154", "BIOMD0000000189"],
               "pattern": "p53|mdm2"}}
```

```json
[
  {"model_id": "BIOMD0000000157", "status": "match",
   "roles": [["Mdm2", ["produces", "consumes", "reads"]],
             ["p53", ["produces", "consumes", "reads"]],
             ["precursor Mdm2", ["produces", "consumes"]]],
   "n_species": 3, "n_reactions": 6, "note": ""},
  {"model_id": "BIOMD0000000154", "status": "match",
   "roles": [["Mdm2", ["produces", "consumes", "reads"]],
             ["p53", ["produces", "consumes", "reads"]]],
   "n_species": 2, "n_reactions": 5, "note": ""},
  {"model_id": "BIOMD0000000189", "status": "match",
   "roles": [["ARF_Mdm2", ["produces", "consumes"]],
             ["Mdm2", ["produces", "consumes"]],
             …
             ["p53", ["produces", "consumes"]],
             …],
   "n_species": 18, "n_reactions": 14, "note": ""}
]
```

`pattern` is a regular expression matched against species ids and names.
All three deposits produce p53 themselves. A deposit that only read a
quantity would be the downstream half of a composite, and whatever produces
that quantity the edge to attach.

#### 5. Screen the model on its own

> Screen the Geva-Zatorsky model on its own before I use it.

```json
{"tool": "screen_model", "arguments": {"model_id": "BIOMD0000000157"}}
```

```json
{
  "name": "BIOMD0000000157",
  "status": "flag",
  "escalate": true,
  "blockers": [],
  "flags": [
    "set to exactly zero in the deposit: alpha_x — a term at zero was put there by someone, and a relative handle on one cannot move it",
    "IC is not a rest state (‖f(y0)‖/‖y0‖ = 1.32) — most of the run is relaxation",
    "tolerance-sensitive (0.373 peak-relative between rtol 1e-03 and 1e-07) — integrate at rtol <= 1e-07; on a limit cycle this is usually phase drift rather than an unstable trajectory"
  ],
  "n_species": 3,
  "n_parameters": 9,
  "time_unit_declared": true,
  "annotation_coverage": 0.6666666666666666,
  "rest_residual": 1.318507314527128,
  "screen": "             m: TOLERANCE-SENSITIVE                    max|y|=1.07  tol-rel-diff=0.373  [rtol 1e-03 vs 1e-07 disagree by 37%]"
}
```

This is the verdict `simulate screen 157` prints in step 5 of the
walkthrough, as data. A flag is advice on how to use the model: integrate
it at a tight tolerance, and decide whether to equilibrate it first.

#### 6. Check what the models share

> I want to join it with the Dalle Pezze 2014 senescence model and the
> Proctor 2007 protein homeostasis model. What do the three share, and do
> they compose as deposited?

```json
{"tool": "analyze_composability",
 "arguments": {"models": ["BIOMD0000000582", "BIOMD0000000157", "BIOMD0000000105"]}}
```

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
is annotated
as the same entity in two of the models, so there is nothing to merge and
`suggested_rewire` is empty. Both ROS pools carry the same ChEBI term under
different qualifiers, which is reported under `related` and never merged.
The error says the three models count time in seconds, hours and days. The
assistant now knows what the composite has to do: put the models on one
clock, and join them by coupling edges, each a stated mechanism.

#### 7. Find data

> Is there expression data in GEO on etoposide-induced senescence in human
> fibroblasts, ideally with rapamycin?

```json
{"tool": "find_data",
 "arguments": {"query": "etoposide induced senescence fibroblasts rapamycin",
               "limit": 10, "organism": "Homo sapiens", "sources": ["geo"]}}
```

`sources` names the repositories to ask. Without it the default set from
step 1 is asked; `["geo"]` asks GEO for its series directly and `["all"]`
asks every repository.

| source | accession | title | n_samples | platform | pubmed | design_summary |
|---|---|---|---|---|---|---|
| geo | GSE248824 | Glycerol-3-phosphate and Phosphoethanolamine homeostatic switch triggers senescence by rewiring lipid metabolism | 83 | GPL17586 | 38409325 | 17 arms, 6 timepoints h |
| geo | GSE248823 | Glycerol-3-phosphate and Phosphoethanolamine homeostatic switch triggers senescence by rewiring lipid metabolism II | 20 | GPL17586 | 38409325 | 4 arms, 3 timepoints d |

Each hit also carries its sample titles, its summary and the design read
from them.

#### 8. Read the design

> What is the design of GSE248823: which arms, which control, which
> timepoints?

```json
{"tool": "dataset_design", "arguments": {"accession": "GSE248823"}}
```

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

#### 9. Check that a reader opens it

> Which etoposide time courses in the shipped census can a reader open?

```json
{"tool": "census_datasets",
 "arguments": {"pattern": "etoposide", "organism": "Homo sapiens", "contrast": "dynamics"}}
```

Seven rows match in the `2026-09-28` snapshot. Three of them:

| accession | n_samples | n_arms | n_timepoints | time_unit | contrast_kind | design_recovered | loader |
|---|---|---|---|---|---|---|---|
| GSE223762 | 54 | 17 | 3 | h | dynamics | True | counts-file |
| GSE248824 | 83 | 17 | 6 | h | dynamics | True | series-matrix |
| GSE248823 | 20 | 4 | 3 | d | dynamics | True | series-matrix |

`loader` names the reader that opens the deposit.

#### 10. Follow the papers

> What data and models does the Dalle Pezze 2014 paper itself deposit or
> cite?

```json
{"tool": "paper_datasets", "arguments": {"pubmed": "25166345"}}
```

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

#### From here on, Python

The session ends with three screened models, what they share, and a dataset
with a known design. Building the composite from them, calibrating it and
simulating it are Python: [`models/multi_hallmark.py`](models/multi_hallmark.py)
is that composite for these three models, and steps 2 and 3 of the
walkthrough run it. A coding assistant writes and runs that code in the
same session in which it called the tools.

### Wall times

Measured over repeated runs of the session above on a laptop, with the
public repositories answering live and the three models already downloaded
to the local cache. The first call that needs a deposit also downloads it.

| Call | Wall time |
|---|---|
| Start the server and connect over stdio | 1.3–2.0 s |
| `sources` | under 0.1 s |
| `find_models` (the query above) | 0.9–1.2 s |
| `census_models` | under 0.1 s |
| `species_roles` (three deposits) | 3.9–11.4 s |
| `screen_model` (BIOMD0000000157) | 1.0–2.3 s |
| `analyze_composability` (three models) | 0.2 s |
| `find_data` from GEO | 0.6–0.7 s |
| `dataset_design` | 0.6–0.8 s |
| `census_datasets` | 0.3–0.4 s |
| `paper_datasets` | 1.5–8.1 s |

The live searches vary with the repositories' response times. The screen
imports and solves a model, so a larger model takes longer than this
three-species one.
