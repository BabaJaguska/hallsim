# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## Environment

- Project venv is `.venv/`. Use `.venv/bin/python` for ad-hoc runs.
- Python >=3.11. Core stack: JAX + Equinox + Diffrax + Optax. Validation uses `pint` (units) and `networkx` (graph analysis). SBML import is native: `hallsim.sbml_core` compiles libsbml → sympy → JAX.
- `pyproject.toml` is the single source of truth for dependencies. No lockfiles — `make install` / `make install-dev` editable-install directly from pyproject.
- `cd` into the project before running scripts.
- Importing `hallsim` enables x64 and points XLA's persistent compilation cache at `~/.cache/hallsim/jax`. **Set `HALLSIM_COMPILATION_CACHE_DIR=off` before timing anything compile-related**, or the second measurement is a cache hit and the comparison is meaningless.

## Common commands

```bash
make install        # editable install of runtime deps
make install-dev    # dev deps + editable install

make test           # CI subset: not slow, not network, not demo
make test-all       # everything except network
.venv/bin/python -m pytest tests/unit/test_multiscale.py -v -k scheduler

make format         # black, line length 79
make lint           # flake8, ignores E501,E402,W504,W503,E226,E203
make check          # format --check + lint (what CI runs)

# Demos via the `simulate` entry point (hallsim.cli:simulate)
simulate demo compose | compose-kick | multiscale | validate-demo | info
simulate demo multi-hallmark run | calibrate | sweep
simulate demo stiffness
```

## Finding models and data

The README stays short on this; the detail lives here.

`supply find-models <query>` searches BioModels by default, which answers in
seconds; `--sources all` adds JWS Online, ModelDB, Physiome and Europe PMC
supplements from the same call and takes minutes, because reading a Europe
PMC hit downloads the paper's supplement (BioSimulations by name only: its
projects are BioModels deposits hosted again or archives no fetcher reads).
It lists
each hit by the role a quantity plays in its rate laws rather than by what it
mentions — `--species` takes a regex matched against species id and display
name, `--role` narrows to produces, consumes, reads or input. A deposit that
consumes or reads a quantity without producing it is the downstream half of a
composite, and the producer is an edge to attach; narrow to `--role produces`
only when the deposit itself must supply the quantity. `--expand N` or
`--seed PMID` (also on `find-papers`) follows papers one hop through the
citation graph — the seed's descendants and the data it was fitted to, which
no text query reaches. `--neighbours artefacts` (the default here) lists only
what passes the same screens; `--neighbours all` (the default on
`find-papers`) lists every paper reached, unread, and is how to learn what has
already been built on a model's paper **before** modelling from it. Importers: SBML, COPASI `.cps`, XPPAUT `.ode`, and
CellML `.cellml`, which is read through Myokit and written as SBML on the way
in, the same route `.cps` takes. `simulate screen MODEL --source REPO` triages
a hit from any repository the search lists (`intake.screen_model`: ModelDB's
XPPAUT files go through `xpp_import`, a re-hosted BioModels deposit is
screened as the original); a repository with no fetcher reports
`unscreenable`, which says nothing about the model.

Data readers cover GEO and GeneLab expression, MetaboLights and Metabolomics
Workbench metabolomics, and PRIDE proteomics, and every one returns a single
log2 fold-change contrast — that uniform shape is what lets a loss be written
once. A measurement reaches a model either by identity, for a ChEBI- or
UniProt-annotated species, or through `hallsim.gene_reporters` or a fitted
regulon head for a transcriptome; the two readout layers score separately, as
**Validation methodology** below sets out.

`supply find-data <query>` searches OmicsDI — one index over 29 repositories
— then GEO's series directly, whose own search returns series the index's
does not, plus what the index does not carry: Zenodo, GEO's curated DataSets,
the PEtab benchmark collection and ENCODE. `--source all` asks every
repository directly: Expression Atlas, ArrayExpress, PRIDE, MetaboLights,
Metabolomics Workbench, the BioImage Archive. A deposit several sources list
comes back once, as its original: `search.datasets.identity` follows a copy
to its original (`mirrors`) and an original to its copies (`copies`), and the
census report collapses rows by the same rule. Each hit's arms and timepoints come from its sample titles, or from
the design the source states. `--composite` keeps hits measuring something a
given composite carries; `--paper` lists a paper's own data. `simulate view
module:name` takes `--bake DIR` to write the levers page as a static site.

`supply census` and `supply census-data` regenerate the corpus tables;
both are multi-hour runs against live repositories. Dated snapshots ship under
`src/hallsim/reference/census/` so a deposit can be chosen offline — read that
folder's `PROVENANCE.md` first, and prefer these over a live search when the
question is "which deposits exist and what is wrong with them".
`hallsim.census_snapshots` reads them (`find_shipped_models`,
`find_shipped_datasets`). `hallsim mcp` serves the search plus `species_roles`,
`screen_model`, `analyze_composability`, `census_models` and
`census_datasets` to any MCP client; composing and simulating stay in
Python. `simulate composability MODEL MODEL ...` is the stage after the
screen: what any number of models share, the rewire that merges them, and
what validation finds on them merged that way
(`validation.check_composition`).

**Five traps in those tables, each of which has cost someone real time:**

- **`stage` names the first gate a deposit FAILED**, not a quality score. Read
  it with `how`, which says in words what would fix it.
- **`pass` is the best stage, not `clean`.** `pass` means nothing outstanding;
  `clean` cleared every gate and still carries a note in `how`.
- **A deposit reporting zero species is usually rule-based, not empty.** Its
  state lives in `rateRule`-driven parameters, so `n_species` is 0 while
  `n_states` is not. Never conclude a mechanism is absent from `n_species`.
- **A species need not carry a `name`.** Grep for `name="..."` and an id-only
  deposit reads as species-free. Parse the XML and fall back to `id`, and
  require the SBML namespace — a foreign namespace reuses the tag `species`.
- **`n_models` is not a per-dataset match score.** Only the `direct` route
  selects on the dataset's own identifiers; the rest select on what a deposit
  carries, so one value covers most rows. `n_shared_ids` is the per-dataset
  strength. Likewise a `contrast` is not a design you can set up today —
  `design_recovered` says whether the arms are actually known.

## Architecture invariants

The README has the overview. These are the load-bearing rules — break them and composition fails silently or at validation time.

**Store has path-like keys, no hierarchy.** Dict shape at API boundaries is `dict[str, jnp.ndarray]` with keys like `"cytoplasm/ROS"`. The `/` is convention, not nesting.

**Port roles encode write semantics** (validated in `Composite.__init__`):
- `EVOLVED` — additive. Multiple processes writing the same path get summed in the RHS.
- `EXCLUSIVE` — sole owner. A second writer raises in `validate_topology`.
- `INPUT` — read-only. No derivative contribution.
- `LATCHED` — written only by DISCRETE/EVENT processes; CONTINUOUS processes read it as constant within a macro step.
- `ASSIGNED` — algebraic output computed each step via `assign`, not integrated. Sole owner of its path.

**Topology lives outside processes.** Wiring is `{proc_name: {port_name: store_path}}` passed to `Composite`. Never put store paths inside Process classes.

**`composite.build_rhs(proc_names=None) -> (rhs_fn, keys)`.** Flat by design — operates on a 1-D array in `store_keys()` order so JAX traces a single array under JIT/grad. That order is a **natural sort** (digit runs compare numerically, so `node2` precedes `node10`). Align externally-built node-indexed arrays via `composite.store_index()`; re-deriving the order yourself misaligns silently. `proc_names=None` uses every CONTINUOUS process; an explicit list builds a partial RHS for operator splitting. State flows as a flat vector throughout; dict shape appears only at API boundaries and inside the per-process port view.

**Process kinds drive scheduler dispatch:**
- `CONTINUOUS` (default) — `derivative(t, state)`, solved by Diffrax.
- `DISCRETE` — `update(t, state)`, fired every `dt_step`.
- `EVENT` — `condition(t, state)` + `handler(t, state)`, fires on False→True at sync points.

The Scheduler is the only runner; there is no separate `Simulator`. Single-group continuous composites with no events/discrete/adaptive_dt/Strang take a fast path: one `dfx.diffeqsolve` over the whole `t_span`.

**Timescale auto-grouping.** `Composite.auto_groups(max_ratio=100.0)` clusters CONTINUOUS processes by `proc.timescale`. Set `timescale` on processes with very different rates so the Scheduler doesn't force a stiff integrator on all of them. An import declares none, and processes with none solve as one group; validation's `TimescaleAdvisor` then offers each source's time unit as the value to declare.

**Splitting / coupling are independent Scheduler knobs:**
- `splitting`: `"lie"` (default, O(dt)) vs `"strang"` (symmetric half-step, O(dt²)).
- `coupling_mode`: `"auto"` (default), `"frozen"`, or `"interpolated"`.
- `adaptive_dt=True`: PLL-inspired step control on coupling residual.
- Strang + interpolated are rejected in `Scheduler.__init__` — Strang's reverse pass needs an interpolant that has not been produced yet.

**Handles are immutable parameter modifiers.** `apply_handles(processes, {handle: severity}, registry)` returns a *new* dict; every call names its registry, and the library has no default one. The demos' hallmarks of aging are `demos.models.hallmarks.HALLMARK_REGISTRY`, mapped onto the demo models. Severity is differentiable end-to-end.

**Validation layer is on by default, warning-by-default.** `Composite(...)` runs UnitChecker / SemanticChecker / GraphAnalyzer / CouplingAuditor. Unit/ontology *conflicts* raise; everything else warns. Disable with `semantic_validation=False`; promote to errors with `semantic_validation={"strict": True}`.

## JAX invariants

These decide whether the framework is fast. Violating one is a performance bug, not a trade-off.

**Structure is static; values are traced.** A Process field that is a name, index map, or port default must be `eqx.field(static=True)`. A field that is a fitted parameter must be a traced array — `Process.__check_init__` coerces floats to arrays so a value change is data, not a recompile. Get this backwards and either `ports_schema()` breaks under trace, or every parameter value recompiles.

**A dimension you sweep belongs in a traced array, never in the topology.** Topology is static, so wiring a process to the thing being varied — the perturbed gene, the dosed species, the genotype — makes every arm a fresh treedef and a fresh compile. Give one process the whole panel and select with a traced vector instead; the topology is then identical across arms and `vmap` maps over them. Measured: 0 recompiles after the first arm, against one compile each. When the thing that varies is a *parameter per member of a population*, declare it with `Composite.with_member_params` and the batch lane maps the rows with the state: a panel gathered by a member index carried as a state costs 3× on the gradient at 2,000 members, and a latent carried as a state is read and exponentiated inside every stage instead of once. A trace measured per member is a `ProfileSource` with its `levels` declared the same way, never one INPUT path per sample: seven knots riding in the state cost 2.6× on the gradient at 2,000 members.

**A parameter sweep is that same batch lane, not a loop and not a calibration.** Trying N parameter combinations and trying N individuals are one operation: `Scheduler.sweep(composite, points, start=...)` runs the whole grid in one trace and one solve, with `sweep.grid` for the product, `sweep.points_from_variants` when a point is a setting (handle severities, a recoded ratio) rather than a value, and `SweepResult.final` to start a second stretch from each point's own end state. Never loop `run` over parameter values, and do not reach for `Calibrator` — a sweep against a fixed target has no descent in it, so the fitting machinery is answering a question nobody asked. Measured on a small smooth deposit, 11,904 points: 160.3 s as a loop against 4.2 s swept. The margin is the model's, not the framework's — batched members share one step controller, so on a stiff multi-group composite the same comparison is 1.3×; express it as a sweep anyway, because that is what it is.

**Tracing is not compilation.** The XLA compile cache is keyed *on the trace*, so an unjitted function reuses the compiled executable but must re-trace to look it up. "0 recompiles" is necessary, not sufficient — a re-traced `lax.scan` of N `diffeqsolve` bodies costs hundreds of ms per call with zero recompiles. Measure trace cost, not just `jax.log_compiles`.

**Nothing inside a compiled run raises.** A check that raises from compiled code — `eqx.error_if`, diffrax's argument checks on a traced `t0`/`t1`/`dt0`/`ts`, the linear-solve check in an implicit solver's tangent — is a host callback, and XLA's persistent cache stores no program that holds one, so every new process compiles that run again. A failure travels as data (the group's `RESULTS` code and `step_collapsed`) and is raised where the output leaves the program (`Scheduler._guard`); a third-party solve is traced under `hallsim.tracing.checks_as_nan`. `test_a_compiled_run_holds_no_host_callback` holds this for every lane; `scripts/benchmarking/first_run_cost.py` prints `not_in_cache` for a real composite.

**`_FlatRHS` is an `eqx.Module`, not a closure.** A closure inside `ODETerm` is a static leaf: a fresh one per `build_rhs` hashes differently and every solve misses the cache.

**Keep loop-invariant work out of the RHS.** Anything that doesn't depend on `t` or `y` belongs in `build_rhs`, not in `derivative`.

**A static layout is slices, never a constant-index gather or scatter.** XLA on a CPU keeps a gather with constant indices as a gather, and its transpose is a scatter-add, so both run on every stage of every member: in the flat RHS and the reduced wrap they were 16 ms of a 37.7 ms gradient at 2,000 members. Read columns as static slices (`_PortMap.runs`), assemble a single-writer derivative by concatenation, and keep the scatter-add for columns with several writers.

**Decide a static layout outside the trace, from numpy.** Under this JAX any closed-over array of more than 32 bytes (`jax_embedded_constants_max_bytes`) is a tracer inside a jitted core, and so is the result of any array op there, even on constants. A fact about structure — a group's own columns, whether the saves lie on the step grid — is computed in numpy at plan time (`Composite.evolved_columns`) and handed in as a Python value; read the numpy save grid before `SaveAt` wraps it, since that conversion is an array op too.

**A verdict is measured, never inherited from a pinned configuration.** A pinned solver keeps its choice on its own instance and writes nothing to the process-wide routing memory, which a routed Scheduler reads before it measures.

**Preserve JIT-ability everywhere.** Choose data types and design patterns accordingly.

## Where to add things

- **New reusable primitive** (coupling edge, clamp, event, integrator — no domain content): `src/hallsim/models/<name>.py`. Subclass `Process`, declare `ports_schema()`, implement `derivative` (or `update` / `condition`+`handler`).
- **New domain model** (a specific biology): `demos/models/<name>.py`, never `src/hallsim/`. Provide a `build_<name>_composite()` factory. **Do not take `eriq.py`, `multi_hallmark.py` or the vendored SBML papers as templates** — they are transient-response models of aging, the wrong shape for sustained-perturbation endpoint data, and every one of them is FLAG under `intake.screen_sbml`. They are worked examples of the framework's mechanics, not exemplars of good models.
- **The multi-hallmark demo is a test workload, never evidence.** It is the biggest composite on hand, so most defects were found against it — that is all it is for. It is known-broken as biology (P0.14: its control arm is not a control; a constant null beats its score, P1.6). Do not cite its concordance, its reporter signs, or any number derived from it as a claim about hallsim, and never give it a promotional name — it once had one, and that set exactly the expectation this bullet exists to prevent. When something needs demonstrating, demonstrate it on the framework capability itself.
- **Multiplicative coupling**: effects are summed via EVOLVED ports. For multiplicative coupling, route the modulating variable through a separate store path and read it via an `INPUT` port.
- **SBML model**: `hallsim.sbml_import.process_from_sbml(...)`; discover candidates with `hallsim.search.models.search_for_model`. Vendored SBML lives under `demos/models/sbml/<author><year>/` — it is data for the examples, not part of the package.
- **Perturbation handle**: `hallsim.handles` (`Handle`, `ParameterMapping`, `apply_handles`, `with_handles`). A registry that names specific models is domain content and lives with them: `demos/models/hallmarks.py`. `hallsim.hallmarks.HALLMARK_INTENTS` describes the hallmarks in ontology terms and `suggest_registry` proposes a registry for a composite; the proposal is reviewed into a file, never resolved at apply time.
- **Tests**: `tests/unit/test_composition.py` (Process/Port/Topology contracts), `test_multiscale.py` (Scheduler), `test_validation.py` (semantic layer), `test_models.py` (per-model regression), `test_performance.py` (JAX invariants above).

## Notes for editing

- Process subclasses are `eqx.Module` — fields are JAX-traced. New parameters must be declared as class attributes with type annotations or they won't survive `eqx`/JIT.
- Keep duplicated algebraic intermediates inside Processes (the ERiQ pattern). Sharing them via the store crosses module boundaries and breaks independent testability.
- `NeuralODE` ships with training infrastructure, not just a dynamics module — see `hallsim.models.neuralode`.
- Adding a demo means adding a `@simulate.command()` in `cli.py`.

## The stop rule

**If hand-rolling beats the framework, stop working and fix that.**

The moment you — or any subagent — find that writing it directly in JAX / Diffrax is faster, simpler, or easier than doing it through hallsim's proper architecture, that is not a shortcut to take and note. It is a halt condition. Abandon the task in flight, characterise the gap, and fix the framework. Then come back.

This holds whatever the task was, including throwaway probes and work for another project that merely uses hallsim. A hand-rolled path that outperforms the composed one is the single most informative signal this repo can produce about itself, and it is worthless if it is worked around instead of reported.

"Beats" is measured, not felt: fewer lines, less trace time, less compile time, less memory, less wall clock, or fewer concepts to hold. Any one of them counts. Record the comparison — both sides, same maths, same hardware — in `docs/diary.md`, and the defect in `docs/known-problems.md`.

The framework exists to be worth using. Every instance of this is evidence it currently is not, in that spot.

## Design principles

- The repo is about modularity, composability, JAX-based speedups and backprop. If something makes things slow, uncomposable, monolithic, or non-differentiable, we don't go that route.
- End-to-end differentiability is a must. A break in it is solved, never circumvented.
- **Performance is a first-class citizen.** JAX was the choice *because* of it. Correct-but-slow is not done: measure it, and if something got slower that is a bug. Compile and dispatch overhead count.
- **Generality must never be overhead — it must reduce for the trivial case.** A general solver on an easy problem has to cost what the easy problem costs: linear systems solve in one step, sparse couplings never materialise a dense Jacobian, a single-group composite skips orchestration. If a user is faster hand-rolling the reduced case, that is a defect in the general path, not their shortcut — see **The stop rule** above, which says what to do the moment you notice it. Composites are expected to be **large and programmatically generated** — hundreds to thousands of ports — so any per-port cost, per-port annotation, or *n*-forward-pass derivative is a scaling bug.
- Avoid wrappers that just rename another function.
- The framework must be easy for AI agents to use to compose many models into digital twins.
- The Scheduler is THE default handler of everything. Calling `dfx.diffeqsolve` directly and bypassing it is a mistake — if tempted, ask what would make the Scheduler appealing enough to use, then implement that.
- ZERO users today. Backwards compatibility is not a factor in any design decision.
- **No sunk-cost reasoning.** If a better-validated or more-composable component supersedes existing code, replace it. Drop without ceremony.
- **No locally-cheaper over architecturally-right.** When the design already names a tool (`Calibrator`, `Scheduler`) that fits the problem, use it — even when a quick adapter is less work. Cheap adapters around the wrong primitive compound across sessions. Warning sign: writing "this is a starting calibration, the real value should be learned by Calibrator later" — wire Calibrator now.
  - This applies to throwaway and diagnostic code too. Drive probes through the real API (`Scheduler.run`, `analyze_groups`, `numerical_check`) rather than re-deriving the mechanism inline. If a quick check can't be expressed through the API, that's a signal the API is missing something — add it there.
- **Am I patching, or fixing?** A patch makes the symptom go away and leaves the cause; a fix removes the cause and usually *deletes* code. If the change is a special case, a workaround, or a flag routing around a bug — stop, find what made it necessary, remove that instead.
- **Ask why the obstacle exists. Do not explain it away.** Whenever something blocks you — a capability that looks missing, a limitation that looks deliberate, a number that looks wrong — *why it is that way* is a claim, and it needs the same evidence as any other claim. Grep for the capability before concluding it is absent. Read the module that produces the behaviour, not one near it. Measure, if the obstacle is a number.
  - **An explanation is how you keep the obstacle.** A limitation you can justify is one you will design around instead of removing, and a plausible reason ends the investigation that would have dissolved it. So the order matters: find out, then explain.
  - An explanation assembled from reading is a *hypothesis*. It earns the word "because" only from the code that creates the limitation, or from a measurement. State it as a guess until then.
  - Cost of getting this wrong, measured: three successive confident explanations for why an imported SBML boundary species could not be a port — ownership conflict, deliberate vector layout, undocumented omission — when `SBMLProcess.with_input_driver` existed to do exactly that and one grep would have found it. Each explanation was reasonable, each was wrong, and each delayed the fix.
- Separation of concerns: no monoliths doing several jobs in one place.
- Vectorize. Python loops are looked down upon, even three-row ones. We are batch-native — don't skip the batch dimension.
- Logging, not printing.
- Parametrize figures and outputs; assume things change, hard-code nothing.
- Use framework defaults unless justified.
- If COPASI / Tellurium / AMICI solved a problem, borrow it. Don't reinvent.

## Code and documentation style

- **Minimal comments.** Comment only the genuinely non-obvious. The code should read for itself; variable names carry the explanation.
- **Docstrings are forward-facing.** Describe what the thing IS and how to USE it — not what it replaced or what mistakes led here. No "previously we did X" narratives. A 1–2 sentence "why this approach" is fine when it clarifies design intent.
- **Am I writing diary, or code?** Rationale, measurements, dead ends, and "we used to do X" belong in `docs/diary.md`. Code says what the thing IS plus the one line that stops someone re-breaking it.
- **Never cite a defect id from code.** No `P0.17` in a comment, docstring, test name or error message, anywhere under `src/`, `demos/` or `tests/`. The registry is prose and the reviews and diary cite it; a code comment states the reason in its own words. `tests/unit/test_known_problems.py` and a pre-commit hook enforce this.
- **Never leak the local environment into public-facing text.** No venv names (`.venv/bin/python`), no absolute paths, no machine-specific dirs — not in the README, demo docstrings (they surface in `--help`), docs/, or error messages. Public invocations use `simulate <command>` or plain `python demos/x.py`. The local venv belongs in this file and nowhere else.
- **The README is an overview, not usage documentation.** It answers two
  questions: what is this project, and how do I get started. A title, one
  claim, the few genuinely distinctive properties, a runnable quickstart, and
  pointers — nothing else. Never enumerate functions, flags, readers, sources
  or options there, and resist adding them as the project grows; that urge is
  the failure mode. Detail an agent needs goes in this file, detail a user
  needs goes in the owning page. A bullet that is a bold claim with nothing
  after it, or a section restating another in denser prose, gets cut rather
  than filled. No developer-only notes there either.
- **We have a click CLI — use it.** A capability worth showing a user gets a `simulate` command, and that is what the README quotes. Don't document `python demos/x.py` when the CLI covers it.

## Communication style

- "Honest" is a banned word. Prefacing a bad result with "an honest finding" does not rescue it — if it's bad, it's bad. Don't hunt for synonyms ("truthful") either.
- "Hand waving" (any form) is banned too: it gestures at rigour instead of having it. Don't announce that you are *not* hand waving, and don't accuse a result of it — either measure the thing and report the number, or say plainly what you did not check.
- When debugging, we debug together. Show the output graphs, tables, and figures the decisions rest on — not a scratchpad.
- Claude memory is not how to make agents behave a certain way. THE FRAMEWORK ITSELF is. Whatever can be built unambiguously into the framework should be. This file is for you, not a manual for everyone.

## Validation methodology

- **Three readout provenances, reported apart.** A correspondence in `hallsim.gene_reporters` is `derived` — an identity join of a species' annotation against the identifiers a dataset measures (`derive_readouts`), automatic and unfittable, so it is an instrument, and only an `is` annotation joins: a port keeps every annotation with its qualifier in `Port.annotations`, and one taken on with `accept=("isEncodedBy",)` comes back `supplied`; `supplied` — stated at the call site where no identifier exists, which is an assumption and is owed a reason; or `fitted` — a regulon head (TF activity → regulon → transcriptome), which is a model and needs priors, identifiability screening and a held-out split over **perturbations**. `ConcordanceResult.by_provenance` keeps them apart; never merge them into one number.
- **No reporter set ships, and none is to be added.** A list in the library becomes the list everyone scores against whatever their biology, and it primes every user to the handful of species that already exist. Where a species carries no identifier, the answer is the caller's judgement at the call site — never a curated table, an alias list, or a "starter" set in `src/`. Domain reporter lists live with the model that owns them, under `demos/`.
- **Calibration targets mechanism parameters and readout-head gains, never a derived or supplied correspondence.**
- **A fit is not a result until the identifiability report has run.**
  `hallsim.identifiability` is the Fisher-information screen over a
  `CalibrationProblem`: `identifiability_report` classifies every fitted
  parameter structural / practical / identifiable, lists the combinations
  the data see (`directions`) and those they do not (`tradeoffs`), and names
  the set to freeze; `structural_redundancy` is the collinearity pass on the
  composite alone, and `choose_fittable` picks the set the data can carry.
  `CalibrationProblem.fit` runs the report before and after; call it directly
  on an unfitted problem. Pass `sigma`, the measurement noise per readout:
  without it the noise is estimated from the residuals, and a report with no
  residual degrees of freedom is uncalibrated. It answers
  "which parameters does this data constrain", not "which of two candidate
  mechanisms is it" — there is no model-comparison surface yet.
- **An observable that is not one store path is a process, not arithmetic
  on the side.** A `Readout` reads a single path, so a total, a ratio or a
  share belongs in `models.observer` (`SumObserver`, `ShareObserver`) wired
  as an ASSIGNED path the fit and the figures both read.
  `gene_reporters.trajectory_readouts` then turns those paths into
  reporters for an arm with no reference.
- **Held-out splits are mandatory** for any reported concordance number. Same-data calibrate-and-evaluate is curve-fit, not concordance. Test on held-out data, not training data.
- **Constituents-first rule (always, no exceptions): before composing — and before debugging a composite — verify every constituent both *runs* and *tunes* on its own.** "Runs" = a successful solver result, bounded and tolerance-insensitive (`numerical_check`). "Tunes" = a forward-mode gradient of a summary w.r.t. one parameter is finite. A composite can only be as healthy as its parts; when one misbehaves, re-run this check first — if each part is fine, the bug is in the *composition* (coupling edge, shared tolerance, timescale grouping, reconciliation).
- Seek to understand why composites fail to converge rather than brute-forcing solvers.
- Don't pull models from memory/training. Get them from a source that can be cited and re-downloaded: BioModels, CellML/Physiome, JWS Online, ModelDB (XPP), or a paper's supplement. Record where it came from.
- Before composing an SBML model, screen it on its own (`numerical_check(single_process_composite(proc), t_end)`). `scripts/conformance.py` compares an import with libRoadRunner and COPASI during development; the engines are not a dependency and are installed by hand.
- Prefer models with a downloadable implementation over ones that exist only as printed equations — but transcribing equations from a paper is in scope, not a fallback.
- Remember to equilibrate — but check whether the source model envisions it. Read the original literature.

## Model intake protocol — read before trusting a composite

A composite is only as trustworthy as its parts, and the most dangerous failures are silent: a model that *looks* like it ran but produced numerical garbage. Screen each constituent **on its own** before importing, composing, or believing any output.

**The three failure modes:**

1. **Exploding** — unbounded growth / NaN / Inf. Usually *numerical, not biological*: an explicit solver at loose tolerance pumps energy into an oscillator until it diverges ("numerical anti-damping"). A published, curated oscillator that "blows up on its own" is almost always the solver.
2. **Vanishing** — every state collapses to ~0; the subsystem silently contributes nothing.
3. **Tolerance-sensitive** — the load-bearing check. Run at a loose and a tight tolerance. **If the trajectory changes materially, the result is solver-dependent and is not yet a result at the loose tolerance.** The action is to integrate at `NumericalReport.rtol_required`, not to discard the model: both runs finished and were finite, so the screen has measured a setting, not a defect. On an oscillator, read it twice — the measure is pointwise `max|y_loose - y_tight|`, so a limit cycle whose period shifts slightly accumulates phase until the two runs are half a period apart and the difference is the full amplitude on an otherwise identical orbit. Compare cycle averages or phase-aligned quantities before calling a cycling model solver-dependent.
4. **Not at rest** — the published initial condition is a fitted experimental starting point, not a steady state, so the run is mostly relaxation. `NumericalReport.rest_tau` is how long the fastest state takes to change by 100% of itself; below the save interval, the saved trajectory never contains the declared IC. Composition makes it worse — that transient is injected into every process downstream through the coupling edges. Advisory, because a stimulus at t=0 is *supposed* to move the state: the flag tells you to decide whether to equilibrate, not that the model is wrong. Canonical case: DallePezze 2014 reports τ = 13 s on `Mitophagy` against a 14-day horizon, and its IC is provably not a rest state of the model at all.

**How to screen — use the tooling, don't eyeball:**
- `hallsim.diagnostics.numerical_check(composite, t_end)` — one pass/flag `NumericalReport` per continuous member, each screened solo from the composite's start; a lone process goes in through `single_process_composite`; `assert all(r.ok for r in reports)` in a test.
- `demos/subsystem_diagnostics.py` — the visual version.

**Numerical screening is not scientific review.** A model can pass every check above and still be wrong: parameters invented rather than measured, a citation that does not say what it is cited for, a sign error, units that only appear consistent. Peer review is not a guarantee — assume nothing about an imported model because it was published.

`hallsim.intake.screen_sbml` / `screen_batch` is the cheap gate that runs first — SBML metadata plus one solve, no reviewer. It **rejects** only what will not import, has unsupported constructs, or produced no usable trajectory (`NumericalReport.blocking`, i.e. exploding). Everything else the screen finds is a **flag**: tolerance sensitivity with the tolerance to use, a state that left its domain, a vanishing trajectory, a non-finite gradient, a missing time unit, thin ontology coverage, or an IC that is not a rest state (`rest_residual` = ‖f(y₀)‖/‖y₀‖). Only `verdict.escalate` models are worth a reviewer's time.

Keep the reject list narrow on purpose. A screen finding that describes a run which *succeeded* is information about how to use the model, and folding it into the same boolean as "went to infinity" throws away both the model and the measurement that was just paid for. The tolerance check discarded the oscillators for oscillating until this was split.

**When the paper deposits its fitting data, run `intake.published_fit_chi2` first.** It answers "does this deposit still reproduce the fit its publication claims?", which is not the same question as "is this a good fit" — and it is what licenses every later finding. A deposit that reproduces its paper's χ² is the object the paper analysed, so a defect found afterwards belongs to the paper rather than to the deposition or to our import; a deposit that does not is a broken artefact and nothing found against it means anything. Keys may be a store path or a tuple of paths summed (a measured total over states the model keeps apart), with `scales` for deposited observable-scaling factors. `demos/dp14_published_fit.py` is the worked case: DallePezze 2014 returns **χ² 70.3706 over 127 points against a reported 70.4278 (0.08%)**, with the observable map read out of the SBML assignment rules rather than hand-listed. Most papers deposit no such data — that is a real limit on the check, and worth reporting as a finding about the field rather than hiding.

What survives triage then gets the review panel in `.claude/agents/`, run on the *individual* model before it joins any composite:
- **bench-scientist** — pulls the cited papers, checks they say what they are cited for, classifies every parameter measured / fitted / invented.
- **mathematician** — well-posedness, dimensional consistency, stiffness, identifiability.
- **physicist** — orders of magnitude, thermodynamic consistency, timescale separation.

Reports land in `docs/review-<model>-{wetlab,maths,physics}.md` (gitignored raw evidence); findings that matter are lifted into `docs/known-problems.md`. The panel definitions are tracked; their output is not. Skip the panel for a quick probe, never for a model whose numbers will be reported.

**Solver tolerance.** Scheduler default is `rtol=1e-6, atol=1e-9`, because oscillatory biology (p53–Mdm2, NF-κB, cell cycle, MAPK) needs accuracy-limited stepping. Do **not** loosen it for a speed-up without screening every oscillator first. Canonical case: Geva-Zatorsky 2006 p53 (BIOMD0000000157) is a clean bounded oscillator that *diverges to ~300× its amplitude and goes negative* at `rtol=1e-4`, and is bounded from `rtol=1e-5` down. Nothing changed but the tolerance.

**Time units.** Composed SBML models often declare different native time units (DallePezze 2014 = days, Geva-Zatorsky 2006 = hours, an unannotated model = seconds). `SBMLProcess` extracts `native_time_seconds` at import; `reconciled_to(canonical_seconds)` puts a model on the composite's clock via chain-rule rescaling. Compose without reconciling and the models run at different real-world speeds on a shared `t` — the result is meaningless. Screen for it.
