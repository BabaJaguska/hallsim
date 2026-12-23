# Known problems

Defects found by review, ordered by priority. Distinct from
[roadmap.md](roadmap.md), which is planned work — everything here is something
that is wrong now. Each entry carries the evidence that established it, so
nothing has to be re-argued.

**Open entries only.** A defect that is fixed moves to
[fixed-problems.md](fixed-problems.md) rather than being deleted, because the
reviews and the diary cite it and a citation has to resolve. Ids are unique
across both files and `tests/unit/test_known_problems.py` checks that, that
this file holds no closed entry, and that no code cites an id at all.

Evidence sources: the mitochondrial stress test (2026-08-18), the
multi-hallmark demo review (2026-08-19), and the DallePezze 2014 referee pass
(2026-08-25) — all by the review panel in `.claude/agents/` — plus two outside
models calibrated against GSE248823 by agents who did not have this list, and an
external systems-design review of the framework itself (2026-08-31) which read
this file first and reported against it. Findings confirmed by two independent
reviewers are marked ✓✓. The panel's raw reports are gitignored; what survived
review is here.

**On the multi-hallmark demo.** Several entries below are stated against it,
because it is the largest composite on hand and therefore the one that
exercises the most framework surface. That makes it a *test workload*, not a
result. It is known-broken as biology — P0.14: its control arm is not a
control, so its concordance number means nothing and a constant null beats it
(P1.6). Read every demo number here as a diagnostic of the framework path it
exercised. Nothing about hallsim's value depends on that model being right,
and no entry should be read as if it did.

## The standing criterion

**A user must never have to edit the framework to finish a task.** Every time
one does, that is a P0 regardless of how small the edit was, because the edit
does not survive their next pull and the next user repeats it. Instances so far:

| what forced it | status |
|---|---|
| `handle_sensitivity` would not take a `registry=`, so a model could not ship its own hallmark mappings | fixed |
| `_same_default` broke the trace, so a calibration loss could not run | fixed, and guarded by `tests/unit/test_trace_safety.py` |
| no public parameter setter (P0.9) | open |
| `steady_state` was intractable at 910 nodes × 300 conditions, so the inner solve was replaced by a hand-written linear solve (P3.10) | Newton Jacobian sparse and conservation exact for declared composites 2026-09-11; the dense factorisation is still open |
| semantic validation had to be switched off wholesale to compose 910 generated ports (P3.11) | cost fixed 2026-08-29 (SCC); annotation granularity open |

The guard for the second one is the pattern to repeat: reachability under trace
is a whole-call-graph property, so the test traces the public entry points and
lets the failure surface rather than trying to reason about it.

---

## P0 — produces a wrong answer with no warning

The framework returns a plausible number and nothing indicates it is wrong.

- [ ] **P0.136 — An adaptive solve can step over a short input written as a function of time, and reports success.** Found 2026-12-22 on a made-up glucose, insulin and capacity model fed three 25-minute Gaussian meals a day by a formula in `derivative`. Between meals nothing moves, the controller grows the step past the meal, and no stage lands inside it, so the error estimate sees nothing. Over 20 days the Kvaerno3 fallback took steps of up to 45 hours and missed 29 of 60 meals; over 10 years the default route ran out of its step budget on the first two rungs, fell back, and returned a remaining capacity of 0.191 against 0.1327 from an independent fixed-step RK4, with `ok=True`. It is not the fallback alone: a single process dosed once a day or once a week by a 5- or 25-minute Gaussian received 0%, 7.5%, 47.5% or 95% of the dose depending on solver and stiffness, every run `ok=True`, the explicit solver included. A one-group composite takes the fast path, one solve over the whole span, so `macro_dt` does not bound the step there. Splitting fast from slow helps only through that bound: 60-minute windows gave +0.000% at 1,000 days, 1-day windows +4.2%, 10-day windows -8.2%. Inputs that declare `discontinuity_times` (`PulseSource`, `ProfileSource`, `StepSource`) are safe: a weekly dose through `ProfileSource` arrived at 100.00% on all three solvers. Exposed: any process whose `derivative` or `assign` reads `t` without declaring its times, which includes every SBML and XPP import. A trial cap of the step at 60 minutes (`dtmax` on the controller) returned 0.13274847 at 10 years in 14 s and 100% of every dose except two 5-minute ones on Kvaerno3, which a 5-minute cap fixed. *Fix:* not settled. A cap tied to `macro_dt` costs steps on every import that merely mentions time and still misses an input shorter than the cap; the alternatives are a declared shortest feature on the process, or reading the periods and widths out of an import's symbolic form.

- [ ] **P0.133 — `HandleEffect.inert` is True both for a parameter name that does not exist and for a knob nothing reads, and the docstring tells you to assert on it.** Found 2026-12-20 by two round-6 hackathon entries independently, aiming a handle at an imported SBML parameter, and verified here. A `ParameterMapping(param_name="k02")` on an imported deposit needs `"parameters.k02"`; the bare name resolves to nothing, `_read_param` returns None, and `apply_handles` records `unmapped` and writes nothing. The printed report does distinguish the two cases — a name error prints `MAPPING MISSED: …(no such parameter on the process)` alongside `INERT: nothing was written and nothing changed`, while a dead knob prints `INERT: every write landed and nothing changed` through the `silent` property. **But the boolean does not**, and the boolean is the documented interface: `handles.py` tells the caller to `assert not effect.inert`, which fires identically for "you misspelled the parameter" and "this severity cannot change an answer". Those are opposite problems — the first is a typo in the registry, the second is a finding about the biology — and a caller acting on the assertion cannot tell them apart without parsing the report string. Both entries read their verdict as the second and spent time on the model before finding it was the first. *Fix:* keep `inert` as the measured fact — nothing moved — and leave the mapping miss a separate check rather than folding it into the same boolean, because one flag that means either is the defect being fixed. `unmapped` already carries the misses, so the change is to stop `inert` being the documented verdict: the assertion in `handle_effect`'s docstring becomes `assert not effect.inert and not effect.unmapped`, or one verdict property false for both that says which in `__str__`. Design settled 2026-12-22, not implemented; under an hour, but four call sites move with the property. `__str__` branches `silent` → `inert` → "reaches N states", so a handle that resolved nothing falls through to `reaches 0 states in 0 deposits` and needs its own branch. `inert_handles` filters on `effect.inert`, so a misspelled handle would drop out of the report that exists to catch dead registries; it returns both categories instead. `silent` is `wrote and inert`, so a handle with one landed mapping and one typo stops reporting as silent — that case gets quieter, not louder, and needs its own line. `tests/unit/test_handle_effect.py` encodes the present meaning at lines 95, 110, 142 and 312. Raising from `apply_handles` is not the route: a registry is written once and applied to several composites, so a mapping that misses on one of them is legitimate. `handle_effect` is scoped to one composite, so there a miss really is a bug and that is where the refusal belongs.

- [ ] **P0.134 — A coupling edge between a dimensionless quantity and a concentration carries the unit change inside its gain, where the unit checker cannot see it.** Found 2026-12-20 by a round-6 entry coupling a dimensionless oxidant term to a concentration-valued species, and confirmed from the source. `GainEdge` declares `units=""` on its ports and its `gain` is a bare float with no declared dimension, so an edge whose two ends genuinely differ in dimension must either declare mismatched port units — which the UnitChecker flags as a conflict and therefore raises — or declare both as dimensionless and let the gain silently absorb the conversion. Entrants take the second route, because the first stops the build. The result is a composite that passes unit validation while one number in it is doing undeclared dimensional work, which is exactly the class of error the unit layer exists to catch. *Fix:* give the gain a declared unit, so the edge's two port units and the gain's are checked as one dimensional statement rather than the gain being exempt from the check.

- [~] **P0.1 — Gradients through a cold stiffness cache are finite garbage.**
  *Correctness fixed 2026-08-19; one consistency gap open.* A traced state is
  now analysed at the composite's concrete initial state (no fallback needed —
  the cache signature already declares the verdict state-independent), and a
  traced composite degrades to the **implicit** solver rather than the explicit
  one. Multi-hallmark demo: max|g| 270591 cold = 270591 warmed, against 6.19×10²³⁶ before.
  **Still open:** `test_batched_matches_solo` — a batched run (traced →
  implicit, `Kvaerno5`) and a solo run (eager → measured, `Tsit5`) pick
  different solvers, so batched ≠ solo when the cache is cold; worst
  disagreement 1.14×10⁻⁴ against the test's `atol=1e-10`. Marked
  `xfail(strict=True)` on 2026-08-23 so the suite is green and the fix cannot
  land silently — it will XPASS and force the marker's removal. Closing it means
  resolving the verdict once at construction and carrying it as a static field,
  which also removes the 115 ms a fresh Scheduler pays and makes cross-process
  persistence a small extension.
  See the diary entry of 2026-08-19 (evening). Original report:
  `jax.jvp` through `Scheduler.run` returns −6.19×10²³⁶ for 22 of 52 states, all
  finite, no raise; `warm_up` first gives −4.9×10⁻³. Stiffness routing cannot
  read a Jacobian under trace, so it falls back to the explicit solver for every
  group and an explicit solver on a stiff system yields nonsense sensitivities.
  The framework prints a warning and continues.
  *Fix:* resolve the stiffness verdict at construction (structure plus a
  representative state are both known before anyone differentiates), or warm on
  first eager call, or raise on a cold trace. Not: expect users to remember
  `warm_up`.

- [ ] **P0.2 — Strang splitting does not attain second order.**
  *Contradicted 2026-09-05, see P0.47: observed order is **p = 2.33 then 2.07**
  over `dt` 0.5 -> 0.25 -> 0.125, and Strang is 105x more accurate than Lie at
  `dt = 0.125`. The earlier readings sampled steps at or above the fastest
  period, where no splitting scheme is asymptotic. Needs re-taking at steps
  small enough for the claim to be testable.*
  Re-measured
  2026-08-31 on a forced two-group split (DP14 slow / GZ06 + edges fast),
  against a 32×-refined Lie reference, four observables:

  | scheme | macro_dt 3.5 | 1.75 | 0.875 |
  |---|---|---|---|
  | Lie | **36.3%** | 18.3% | 9.4% |
  | Strang | **4.8%** | 2.1% | 1.4% |
  | Lie + interpolated | 36.3% | 18.3% | 9.4% |

  **This corrects the entry's previous headline.** It read "Strang's error is
  34× larger at the demo step" and "sign-wrong"; Strang is in fact **7.6×
  smaller** than Lie there and sign-correct on all four observables. What
  survives is the order deficit: observed order decays 1.16 → 0.63 against the
  2.0 Strang should attain. Lie is *worse* than previously recorded — 36% at
  `macro_dt=3.5`, not 17% — though it converges cleanly at O(dt¹) (ratios 1.98,
  1.96), so the scheme is fine and the 3.5-day step is not. CDKN1A is the
  casualty: 30.98 against a reference 22.73.

  The old numbers came from the three-group configuration containing NF-κB, so
  the discrepancy is unseparated between (a) NF-κB's 1.6 h oscillation breaking
  Strang specifically and (b) the P0.20 span-truncation fix repairing it — a
  wrong window count would break Strang's forward-then-reversed symmetry
  directly. Worth separating before designing around either.

  *Usable today:* Strang at `macro_dt=1.75` gives 2.1%, at 0.875 gives 1.4% —
  a defensible multi-group configuration without waiting for the fix.
  *Fix:* find why Strang loses its second order; add the order test
  `design-multiscale-scheduler.md:445` has called for since day one.

  **Measured on a clean split, 2026-09-12.** Every configuration above is
  confounded — by a reporter, by an oscillation, or by a coupling cycle, which
  P1.28 has since shown makes a single-sweep split first order whatever the
  scheme. Re-run on a *genuinely acyclic* two-group split, halving the macro
  step: **Strang attains order 1.00 ± 0.04, not 2.** So the deficit is not the
  cycle confound this entry has been hedging against since day one, and it is
  not a reporter artefact. Whatever costs Strang its second order is in the
  scheme as implemented. Scripts in
  `scratch/2026-09-12_stress/execution/`.

  **Third configuration, 2026-09-05** — the natural three-model split with
  Kallenberger in (DP14 slow / GZ06 + K14 + edges fast), six reporters, against
  a Lie@0.05 reference. The sign is **opposite** to the row above:

  | macro_dt | 3.5 | 1.0 | 0.5 | 0.25 | 0.1 | 0.05 |
  |---|---|---|---|---|---|---|
  | Lie | 9.95% | 1.86% | 1.14% | — | — | ref |
  | Strang | 72.0% | 29.1% | 8.8% | **17.5%** | 0.25% | 0.15% |

  Strang converges to the same limit, so it is not wrong — but it is 7× *worse*
  than Lie at the demo step and **non-monotone** (0.5 → 0.25 gets worse before
  0.1 recovers). Neither the forced-split row above nor this one is the whole
  story, and the difference between them is now the cleanest lead on the order
  deficit: same two-group shape, opposite verdict.

  **What separates them is P0.47.** This configuration's two groups are joined
  by a *cycle*, so both schemes are cutting a feedback loop and neither order
  of operations is defensible; the forced split above was chosen by hand and
  may not have been. Re-run this study on a composite whose groups are
  genuinely acyclic — P0.47's merge now guarantees `auto_groups` produces only
  such splits — before drawing an order conclusion from either row. That also
  retires the "NF-κB oscillation vs P0.20 span-truncation" ambiguity as the
  only candidate pair.

- [ ] **P0.3 — The fold-change reference is an acausal filter of the whole
  trajectory.** ✓✓ Summaries are forward–backward EMAs, so the value at index 0
  averages the future. `dp14/CDKN1A` raw y(0)=10, reference used **4176**
  (×418). p21 reports falling when the model has it rising; DDB2 reports −0.089
  where a matched-time rescore gives +0.37 against a measured +0.29.
  *Fix:* default `normalization="paired"` (already implemented —
  `calibration.py:1266`, uses the control arm at the same query times), and make
  summaries causal. Use one normalization rule everywhere.
  **Third instance, 2026-08-24, independent model and dataset.** An outside
  fibroblast composite calibrated on GSE248823 reports loss 105.8 → 9.86 while
  every held-out correlation is *negative*: Spearman −0.061 / −0.339 / −0.043 /
  −0.075, sign agreement 53–67%. A training loss falling 10× while the model
  ranks genes backwards is the diagnostic signature of this defect — the loss is
  reducible by matching the filter artefact. Nobody hunting a modelling problem
  would look at the normalizer, which is why the default has to change rather
  than be documented.

- [ ] **P0.9 — The supported parameter route exists only on
  `CalibrationProblem`, and is undiscoverable from anywhere else.**
  `with_overrides` (`calibration.py:1067`) is the correct answer and P0.5's fix
  routes users to it — but it is a method on the *calibration problem*. A user
  doing bifurcation analysis, an ablation sweep, or any bare `Scheduler.run`
  never touches a `CalibrationProblem`, finds nothing on `Process` or
  `Composite`, and invents a name: `replace_param`, `set_param`, then falls
  back to `eqx.tree_at`. Observed in an agent session after the P0.5 fix landed,
  which is the point — the fix guards the footgun for calibration callers and
  leaves everyone else where they were.
  *Fix:* a `Process.with_param(name, value)` / `Composite.with_params({...})`
  that `with_overrides` itself delegates to, so there is one implementation and
  it is reachable from the object the user already has. **Landed 2026-08-24**
  (`hallsim.process.write_param`); the entry stays open until `with_overrides`
  is confirmed delegating on every path.
  **Second instance, 2026-08-24, cost a whole analysis.** The outside model's
  sensitivity study covers "only SBML-based parameters; hand-written process
  parameters (SASP, Passos) could not be analyzed due to API differences" — so
  it excluded precisely the five processes that were the model's contribution.

- [ ] **P0.12 — Nothing enforces the tolerance prohibition the docs state.**
  `CLAUDE.md:160` says Geva-Zatorsky 2006 "diverges to ~300× its amplitude and
  goes negative at `rtol=1e-4`, and is bounded from `rtol=1e-5` down". A user
  may still pass `rtol=1e-4` to a composite containing that oscillator and gets
  no warning. Worse, the workaround is *attractive*: relaxing tolerance is the
  obvious response to a stage-convergence failure (see P0.11), so the prohibited
  setting is the one a stuck user reaches for.
  **Observed 2026-08-24.** The outside fibroblast model ran at `rtol=1e-4` with
  GZ06 in the composite and reported, as a *biological* finding, that "the GZ06
  p53 oscillator produces very large amplitude values that may need rescaling".
  That is the documented anti-damping, mis-read as biology, and it contaminates
  the dose-response, bifurcation and population figures the oscillator feeds.
  *Fix:* refuse — or warn loudly and record on the result — when `rtol` is
  looser than the screened bound for a composite whose constituents include a
  model flagged oscillatory. `screen_process` already measures tolerance
  sensitivity; the Scheduler should consult that verdict rather than leaving it
  in a prose document.

- [ ] **P0.10 — The default `macro_dt = 5.0` carries material splitting error,
  unwarned.** Lie splitting was measured at 17% error on the multi-hallmark demo at
  `macro_dt = 3.5`; the shipped default is larger still, and nothing reports it.
  `CalibrationProblem` defaults to it (`calibration.py:787`).
  *Fix:* report the splitting-error estimate at construction, or default to a
  step the order test justifies.

- [ ] **P0.11 — One parameter feeding two consumers makes every diagnosis of it
  ambiguous.** `atol` was the error controller's tolerance *and* the implicit
  stage's Newton tolerance, so "relax `atol`" fixed a convergence failure while
  silently degrading trajectory accuracy for every oscillator — and made the
  prohibited workaround the only one that appeared to work. Fixed for `atol`
  (`DEFAULT_NEWTON_ATOL`); the class is not audited. `rtol` still feeds both.
  *Fix:* audit every solver parameter for double duty and split each one.

- [ ] **P0.14 — The multi-hallmark demo's control arm is not a control.** ✓✓ DallePezze
  2014 is monostable: 512 leaf-preserving Newton seeds and 2001 projected seeds
  each find exactly **one** non-negative fixed point, stable at max Re λ
  = −0.0730/day, and 64 random ICs integrated 200 days all land on it (spread
  1.7×10⁻⁵). Deleting the irradiation route entirely leaves
  ‖y_dosed(400) − y_nodose(400)‖ = 1.8×10⁻⁵, and across six decades of dose the
  day-400 endpoint is identical to six significant figures. The undosed arm is
  *more* senescent at 14 d (γH2A.X ×9.03 vs ×8.28, SA-β-gal ×14.08 vs ×10.89):
  the mitochondrial arm is a positive feedback loop and CDKN1A is its only
  brake, so the dose acts as a brake on senescence. `ctrl` and `DDIS` therefore
  end at the same attractor and the fold-change contrast is mostly timing —
  the shape that lets a constant null beat the model on magnitude while the
  training loss falls. Reproduced independently on an outside fibroblast
  composite.
  Worse, the published initial condition is not a state of the model:
  ‖f(y₀)‖₂ = 67 593, and any rest state must satisfy
  `SA_beta_gal = 0.45287·ROS` and `DNA_damage = 0.36495·ROS`, so ROS = 10
  forces SA-β-gal 4.53 against the published 0.81. No parameterisation fixes
  it; the PottersWheel source marks all 23 ICs `fix`.
  *Mechanism located 2026-09-04* (critique §5.2): the loop is
  `Mito_mass_new → ψm(new) ⊣ AMPK_pT172 → Mitophagy ⊣ Mito_mass_new`, and
  cutting any one of its four links turns the young state's max Re λ from
  +0.1599 negative. ψm is produced ∝ mass and cleared first-order, so it *is*
  mass renamed, while the paper measures it as a TMRM/MTG ratio — an extensive
  variable fitted to an intensive assay and then read as the intensive gate on
  AMPK. Making the gate intensive moves the young state to −0.0099 and reverses
  the inverted dose–response (dosed/undosed SA-β-gal, day 14: 0.773 → 1.036),
  but the model stays monostable: `mitophagy_old` is 183× smaller than
  `mitophagy_new`, so damaged mitochondria are the pool the model clears least.
  *Fix:* a control arm needs a **parameter** change, not a withheld dose —
  `AMPK_T172_phos × 10` breaks the loop at its hinge and gives an unirradiated
  rest state (SA-β-gal 1.30, γH2A.X 1.05, ROS 2.88), the best any single
  constant achieves. Open question whether changing the model between arms is
  defensible. Until then no multi-hallmark demo concordance number means anything.

- [ ] **P0.43 — A driver and its consumer in different `auto_groups` buckets
  makes the consumer read a static default forever, while the driver's saved
  trajectory still shows the correct signal.** Filed 2026-09-04, and it is the
  most dangerous defect found this session because every diagnostic looks
  right.

  Measured on Kallenberger 2014 (BIOMD0000000524). Driving `CD95L` through
  `with_param_input` works exactly: a step at t=60 reproduces the time-shifted
  reference to 2.37e-06 with zero pre-step activity. Wiring the same step the
  obvious way instead — a `StepSource(timescale=None)` — puts source and
  consumer in different timescale buckets. The consumer then reads the
  ASSIGNED port's **static default** for the whole run: `p43(240) = 0` against
  a correct 27.172. **And the saved `stim/CD95L` trajectory still shows the
  step**, so plotting the input, checking the source fired, and inspecting the
  store all confirm a stimulus the model never received.

  The referee caught it only by holding an independent reference trajectory.
  Nothing about it is specific to this model: any composite whose forcing
  source lands in a different group from its target has it.

  *Fix:* a source wired to a consumer in another group is either an error or
  must force them into one group. At minimum `auto_groups` must report when a
  wiring edge crosses a bucket boundary — silently substituting a port default
  for a live signal is the exact shape of failure the validation layer exists
  to prevent. Related: `drive_step` raises `KeyError` on `CD95L` because it is
  an SBML *parameter* rather than a `w` input, so the working path
  (`with_param_input`) is not the one the helper leads you to.

- [ ] **P0.46 — An undriven imported constant keeps the deposit's own
  experimental dose, so an unwired control arm is silently a dosed one.**
  Filed 2026-09-05. A deposit's stored constants encode *the experiment the
  paper ran*, not a resting condition. Kallenberger 2014 ships `CD95L = 16.6`
  (500 ng/ml T4-CD95L) — a saturating death-ligand dose. Compose it without
  attaching a driver to `CD95L` and every arm runs fully ligated: measured, the
  equilibration pass reached `tBid/Bid₀ = 0.9961` before the challenge window
  opened, and the "unchallenged" control had already executed apoptosis. The
  demo hides it, because the arm still integrates, still stays bounded, and
  still returns a plausible number — the same signature as P0.36.

  This is not specific to ligands. Any constant a paper set to run its own
  experiment behaves this way, and the framework currently gives no signal:
  `with_param_input` reports nothing about the constants left undriven, and
  `screen_sbml` scores the deposit as-shipped, which is exactly the dosed state.

  *Fix:* triage should report which constants carry a nonzero value that the
  model's own dynamics never change — the deposit's encoded stimulus — and
  composing should say which of those went undriven. `native_input_exposure`
  already knows a constant's flat exposure (extended 2026-09-05); the missing
  piece is naming the set and surfacing it, not computing it.

- [ ] **P0.49 — `adaptive_dt=True` makes a cycle-split composite 6-20x less
  accurate, and costs more.** Filed 2026-09-05. It is documented as
  "PLL-inspired adaptive `macro_dt` sizing off the coupling residual", i.e.
  precisely the instrument for the P0.47 case. Measured on the two-group
  multi-hallmark split against the exact solve: **65.2% vs 10.0%** at
  `macro_dt=3.5` and **38.6% vs 2.0%** at 1.0, at 1.5x the wall clock
  (0.436 s vs 0.287 s).

  A knob that trades accuracy away *and* runs slower is not a trade-off.
  **The mechanism is in the design's own pseudocode**
  ([crossgen-suggestions.md](crossgen-suggestions.md) #3): the controller's
  `rho` is `||state_after_split - state_before_split|| / ||state||`, which
  measures how much the state **moved** over the window, not how much the split
  **erred**. A cycle's damage is a stale edge — one group reading a
  macro-step-old value — and that does not present as a large state
  displacement. So `rho` sits below `rho_min`, the lock detector reads
  "locked", and the step *grows* (`adaptive_dt_max` defaults to `macro_dt * 4`)
  in precisely the regime that needed it smaller.

  *Fix:* the residual has to be measured against a **re-solve** rather than
  against the window's own displacement — which is one waveform-relaxation
  sweep (P0.47 / suggestion #4), so the two fixes are the same work. Add a
  regression asserting `adaptive_dt` never loses accuracy against the same
  starting `macro_dt`. Until then it should not be recommended for composites
  where `cyclic_group_sets()` is non-empty.

- [ ] **P0.48 — The demo's whole post-fit report path is unreachable by any
  test, and had rotted into three independent crashes.** Filed 2026-09-05.
  Every one of these sits *after* the fit converges, so a `calibrate` run did
  100 steps, produced its concordance and its fitted parameters, and then
  exited 1 — reporting failure after doing all the work, three times in a row:

  1. `calibration_report.plot_history` does `lo, hi = ref.clamp`
     unconditionally, but `ParameterRef.clamp` is documented optional and
     defaults to `None`, and none of the demo's three refs declares one.
     `TypeError: cannot unpack non-iterable NoneType`.
  2. `multi_hallmark_figures` hard-codes `arms_order = ["DDIS_vs_ctrl",
     "RAPA_vs_ctrl", "RAS_vs_ctrl"]` in `fig_concordance` and the same three in
     `fig_temporal`, but the problem defines two (`ARMS`). `KeyError:
     'RAS_vs_ctrl'`. Directly against "parametrize figures, hard-code nothing".
  3. `fig_concordance` imports `_rows_by_gene` from
     `demos.multi_hallmark_calibrate`. The function is `rows_by_gene` and lives
     in `hallsim.calibration_report` — a stale import surviving a move.
     `ImportError`.

  All three fixed 2026-09-05 (unclamped params plot against their own travelled
  range, dashed; arm lists derive from `problem.data`; the import points at the
  real module). None was caused by the Kallenberger wiring — they surfaced
  because this is the first `calibrate` run to complete in this tree, the
  outputs directory having held only `run` artefacts.

  *The defect that matters is the absence, not the three bugs.* `test_cli.py`
  asserts the subcommands exist; nothing executes them. A path that only runs
  after a multi-minute fit will rot silently every time, and did.
  *Fix:* a fast smoke test — 2 fit steps, 1 reporter, tiny span — that runs
  `cmd_run` end to end including every figure, so the report path is exercised
  on every CI run rather than the next time someone waits out a fit.

- [ ] **P0.68 — BIOMD0000000105 (Proctor 2007, ubiquitin–proteasome) ships
  `k69 = 0`, against the paper's `1.0E-3 s^-1`.** Filed 2026-09-07. `k69`
  is the proteasome's degradation rate, so in the deposit no substrate is
  ever degraded: over 14 days every native protein misfolds (MisP 998 of
  1000), aggregates reach 5, free proteasome and free ubiquitin go to zero.
  With Table 2's value the model sits at the paper's homeostasis (free
  proteasome 84 of 100, MisP 5.9, ubiquitin 63). The demo imports it with
  `parameters={"k69": 1e-3}` and cites the table; the deposit itself is
  what `intake.screen_sbml` scores, so its `max|y| = 998` flag is this
  defect, not a numerical one. A deposit defect for BioModels to fix.

- [ ] **P0.60 — `coupling_source_verdict` counts the reverse leg of a
  reversible binding pair as production.** Filed 2026-09-06 (Proctor 2013 F11).

  A deposit that writes forward and reverse as separate reactions makes
  `AB -> A + B` a reaction whose *product* is `A`, so unbinding scores as
  synthesis. Proctor 2013's `IL1` and `OSM` returned `suitable` — produced and
  consumed, bounded turnover — while having **no synthesis reaction anywhere**;
  both are pure decaying input pools with no autocrine loop, which is the
  defining SASP feature. That verdict promoted the deposit to lead candidate
  and cost a full review. It is the check every candidate this session was
  cleared on.

  *Fix:* decide production by conservation, not reaction role. If a species'
  total across free and bound forms is conserved, its "production" is
  redistribution. `Process.stoichiometry()` and
  `steady_state.conservation_laws` already supply the moieties.

- [ ] **P0.61 — Reporter-panel rank is not in `screen_sbml`, so a model whose
  named readouts are one variable reaches a reviewer.** Filed 2026-09-06.

  Twice the deciding defect has been linearly dependent reporters, both times
  found by hand after hours of review:

  | deposit | degeneracy |
  |---|---|
  | Hui 2016 | `ADAMTS5 == 10*IL1`; ADAMTS5/IL1A/MMP13/MMP2 are one variable |
  | Proctor 2013 | `MMP1_mRNA == MMP3_mRNA`, `MMP13_mRNA == 0.1*MMP1_mRNA` (max abs dev 8.5e-14); panel rank **7 of 9**, pairwise r = 1.0000 |

  A constant ratio cancels in a fold change, so a degenerate pair has
  *identical* log2FC by construction. Proctor's benchmark spreads those three
  genes by 1.39 log2 **with a sign flip** — unrepresentable at any parameter
  values, so calibration cannot touch it.

  *Fix:* one solve plus an SVD of the reporter trajectories. Rank below panel
  size means the extra reporters are not independent evidence and scoring them
  double-counts. Would have rejected both deposits for one solve.

- [ ] **P0.57 — Triage cannot tell a deposit that was written for stochastic
  simulation, so it imports one as an ODE and silently deletes a mechanism.**
  Filed 2026-09-05, found independently by both reviewers on Hui 2016.

  A model deposited for Gillespie simulation is a different object from the
  same file read as a mean-field ODE, and nothing in `screen_sbml` notices.
  Hui 2016's published results are **population statistics over 500 stochastic
  runs** — every model-data comparison in the paper is a percentage of cells
  crossing a threshold. Run stochastically it reproduces the paper (200 COPASI
  Gillespie replicates: MMP-13-positive cells 13.0 ± 4.7% → 85.0 ± 4.9% against
  a measured 16.0 ± 8.3% → 80.0 ± 4.1%; 80.8% mean collagen loss against a
  stated 80.5%). Read as an ODE the same file returns 0%/100% step functions
  and is **9× wrong on `Smad1_P_Smad4`** — the species carrying the
  ALK1→Runx2→MMP-13 arm the paper credits with its MMP-13 bursts, and which is
  exactly zero at 80.6% of stochastic run-timepoints. Deterministic import
  deletes one of the paper's two mechanisms without a word.

  **The signature is declared and checkable**, verified across three deposits:

  | deposit | `substance` unitDefinition | `hasOnlySubstanceUnits` | ICs integral |
  |---|---|---|---|
  | Hui 2016 (560) | **`item`** | **True** | **65/65** |
  | DallePezze 2014 (582) | dimensionless | False | 36/40 |
  | Benary 2019 (794) | mole ×1e-9 | False | 1/17 |

  `item` is SBML for "count of things". A count-valued model with small integer
  initial amounts is a stochastic model; the ODE limit of 2 ROS and 30 Bcl-2
  molecules is not a limit anyone took.

  *Fix:* `screen_sbml` should resolve the `substance` unit and flag `item`
  (corroborated by `hasOnlySubstanceUnits` and integral ICs) as
  **stochastic-intent — mean-field import is a different model**. Integrality
  alone is not the rule: DP14 is 36/40 integral and is a concentration model.
  The same check is the admission gate for the stochastic lane, because a
  concentration model's rate law is not a propensity — see
  `docs/design-stochastic-lane.md` and P3.6.

  Two smaller items from the same review, reported but not independently
  verified here — see `docs/review-hui2016-wetlab.md`: `classify_ontology`
  returns PROTEIN for the model's three real mRNAs, one of which carries
  `bqbiol:encodes`, the qualifier that says otherwise; and
  `recommend_reporters` offers regulon candidates for genes the composite does
  not contain, and no identity mappings.

- [ ] **P0.56 — `screen_sbml` judges "not at rest" at `t_end=10` in units it
  does not know.** Filed 2026-09-05. `intake.py:188` defaults `t_end=10.0`, and
  the rest verdict is taken over that window — but the flag immediately above
  it in the same report is *"no declared time unit"*. On a model whose clock is
  seconds, 10 units is ten seconds, and nothing has moved yet.

  Measured on Hui 2016 (native seconds): `not_at_rest` reads **False at
  t_end=10** and **True at t_end=1.2096e6**, the horizon the model would
  actually be run over, with the same τ. The triage that passed it on rest is
  the one that does not know its clock.

  *Fix:* make the rest window relative to something the model asserts — its own
  slowest time constant, or the caller's horizon — and refuse to report a rest
  verdict at all when `native_time_source == "assumed"`, since the window is
  then uninterpretable. Same class as P0.40. **Measured corpus-wide 2026-09-28**: `t_end` is 10.0 on all 2,531 census rows, the 929 that declare a unit as well as the 1,602 that do not, so every screen column — `rest_residual`, `rest_tau`, exploding, vanishing, tolerance, tunes — is taken over a window that can be orders of magnitude shorter than the process the deposit describes. The muscle deposit MODEL1704110003 (seconds) records `rest_residual` 0.00214, which reads as settled against a threshold of 1.0, and is about 1292 over the seven-day horizon its biology occupies. Closing this wants the corpus re-screened with a clock-scaled horizon, which is a multi-hour rerun.

  **Quantified 2026-09-29, and the pass column is what it reaches.** Of the
  1,698 shipped rows carrying both `t_end` and `rest_tau`, 831 were screened
  for fewer than ten of their own quickest state's timescales, 542 for fewer
  than one, and **135 of those 542 report `stage == pass`** — a verdict of
  nothing outstanding on a run that ended before the fastest state had moved
  by its own magnitude. Note the direction: the `not_at_rest` advisory fires
  when τ is far *below* the horizon, so the case where the horizon is too short
  to see anything is unguarded, and `rest_tau` being the *quickest* state means
  this ratio understates the distance to the slow behaviour.

  A hackathon build made that concrete on MODEL2205250001 (Chedere2022 NAD
  biosynthesis, human liver), `stage == pass` with an empty `how`, screened at
  `t_end` 10.0 against its own `rest_tau` 28.2. Run out to 3e5 s its NAD
  settles at **0.35 µM against a measured hepatic 300–600 µM**, and started at
  500 µM it drains to 0.03 µM within 300 s. So a deposit three to four orders
  below the pool it is named for passes the screen, because the screen ends 4.5
  decades before the pool fills. The undershoot is the load-bearing part and it
  reproduces independently — the reviewing pass got 0.345 µM from the same
  deposit. **The entry's proposed mechanism for it does not:** it reported
  consumer capacity outrunning synthesis 160-fold, and re-running its own script
  prints non-consumer capacity at 200 µM/s and that ratio as 0, the 160 arriving
  only if a single enzyme step is read as the whole of synthesis. Why the pool
  collapses is therefore open; that it collapses, unflagged, at `stage == pass`
  is not.

- [ ] **P0.54 — The calibratable surface is scalar-only, so a per-source
  parameter cannot be fitted.** Filed 2026-09-05.
  `Process.calibratable_params` does `float(getattr(self, f.name))`, so a field
  marked `calibratable` must be a scalar. `HillEdge`'s `K` and `n` are
  per-source tuples, so neither can go on the surface however much a fit would
  want them.

  This is what forced the old `HillActivationEdge` / `HillSignalEdge` split:
  the signal edge was single-source, so its `K` could be a scalar and
  calibratable; the activation edge was multi-source, so its `K` had to be a
  tuple and was not. Two classes for one rate law, to work around a scalar
  assumption one layer down. Merging them into `HillEdge(mode=...)` (2026-09-05)
  makes the constraint explicit rather than removing it: `K` is now placed with
  `place_hill_gate` and never fitted.

  *Fix:* expand a tuple-valued calibratable field into one
  `CalibratableParam` per element (`K[0]`, `K[1]`, …), which also needs
  `read_param`/`write_param` to accept an index. Then a per-source threshold is
  fittable and the merge loses nothing.

- [ ] **P0.50 — The demo's frozen-parameter rationale is stale, and wrong on
  the parameters that matter.** Filed 2026-09-05. `multi_hallmark_calibrate`
  fits **3 of 89** available calibratable parameters, freezing the rest with the
  blanket comment "non-identifiable here (gain-degenerate / flat gradient)".
  Checked by scaling each x2 on the composite and measuring the scored log2
  fold-change:

  | frozen parameter | max Δ lfc | verdict |
  |---|---|---|
  | `gz06.alpha_y` (Mdm2 degradation) | 1.53e-01 | **wrong** — most identifiable param in the problem |
  | `dp14.mTORC1_S2448_phos_by_AA_n_Akt_pS473` | 1.66e-01 | **wrong** — comparable to the fitted set |
  | `dp14.CDKN1A_inactiv_by_Akt_pS473` | 2.36e-01 | never considered; largest of any checked |
  | `dp14.JNK_pT183_inactiv` | 1.11e-02 | weak, but the only knob on BNIP3's path |
  | `dp14.CDKN1B_inactiv_by_Akt_pS473` | 6.9e-09 | genuinely flat |
  | `dp14.IKKbeta_inactiv` | 1.1e-07 | genuinely flat |

  `alpha_y` unfrozen 2026-09-05 and it is now the **most identifiable parameter
  in the fit** — rel. sens 1.00, σ 0.55 decades, against `sa_beta_gal_decay`'s
  0.95 / 0.85 — with the Fisher condition number unchanged (21 → 25). Adding it
  moved fit-arm mean|err| 0.314 → 0.281 (D07) and 0.388 → 0.344 (D14), held-out
  ρ +0.49 → +0.60, and MDM2's own error 0.357 → 0.267.

  The consequence is that **reporters with no fitted parameter on their path
  cannot move**, and the fit is dominated by one pair: `sa_beta_gal_decay` →
  GLB1 carries sensitivity 1.559, 5x the next, so the optimizer spends its
  budget there and every other reporter drifts as a by-product. BNIP3's only
  knob is `CDKN1A_transcr` at 0.268; it moved 0.048 against 0.050 predicted by
  the linearization. Nothing is wrong with the optimizer — the fit is doing
  exactly what its sensitivities allow.

  **Screened properly 2026-09-05** over all 84 candidates (forcing sources
  excluded as `u(t)`): **33 are numerically flat**. Two more freeze rationales
  fell — `mTORC1_S2448_phos_by_AA_n_Akt_pS473` ("flat gradient") reduces the
  loss by 0.557, and GLB1's production constant, frozen because "the pair sets
  a level, which cancels in a fold change", is the **largest single loss
  reducer in the fit** (residual 1.95 → 0.88). A rate whose effect runs through
  ROS dynamics does not cancel the way a bare gain would.

  The screen also caught `dp14::Cell` ranking **first** — a compartment of
  size 1, which tops the ranking precisely because it scales every rate at
  once and is therefore maximally degenerate. Compartments are now excluded
  from `calibratable_params()` at import rather than by name-matching.

  **Selecting the top 5 by loss reduction overfits — measured, not argued.**

  | | out-of-box | 4-param set | 5-param screened |
  |---|---|---|---|
  | fit D07 | 0.376 | 0.281 | **0.245** |
  | fit D14 | 0.456 | **0.344** | 0.411 |
  | held-out D07 | 0.248 | **0.148** | 0.285 |
  | held-out D14 | 0.460 | **0.428** | 0.612 |

  The screened set beats the incumbent on the arm it was selected against and
  is **worse than not fitting at all** on both held-out timepoints. The
  identifiability verdict predicted it before the fit ran: 0 identifiable
  parameters against the incumbent's 2, everything prior-dominated at
  σ 1.06-2.86 decades. Gauss-Newton loss reduction optimises exactly the arm it
  is computed on; with 12 residuals and unconstrained directions, that is
  overfitting by construction.

  *Fix:* selection must be ranked by loss reduction **and** filtered by what
  the data constrains — neither alone. Reverted to the 4-param set. The
  remaining defect is the original one: the frozen set is still justified by
  comments rather than by numbers, and `sensitivity_jacobian` should be run as
  a screen whenever the composite changes shape, since it just did and three of
  the stated rationales were wrong. BNIP3 still has no well-constrained knob on
  its own axis (`JNK_pT183_inactiv`, its only candidate, measures 1.1e-02).

- [ ] **P0.45 — The p53 → CD95 edge cannot carry a measured induction, because
  GZ06's p53 has no DC signal to give.** Filed 2026-09-05. Wild-type p53 raises
  surface Fas 3–4× (Owen-Schaub 1995). Measured in the composite, days 7–14:
  GZ06's mean p53 is `0.3519` in ctrl and `0.3504` in DDIS — the ψ-cancellation
  the DDB2 reporter already documents — while only the amplitude separates
  (`0.346–0.357` vs `0.014–0.705`). Any edge driving a *level* out of it must
  therefore rectify the oscillation, and rectification is weak: mean Hill
  occupancy at the placed `K = 0.498` gives ctrl/DDIS folds of **0.98 (n=2),
  1.04 (n=3), 1.14 (n=4), 1.92 (n=7)**. `place_hill_gate` asks for n=7; p53
  binds DNA as a tetramer, so n=4 is the ceiling with a structural basis, and
  the edge ships at 1.15× against a measured 3–4×.

  The consequence is measurable downstream. Kallenberger's `CD95act` is cubic
  in `CD95`, so the deposit converts a real 12 → 42 receptor change into
  **19.5% → 82.8% of Bid cleaved (4.25×)** at the placed ligand dose. The
  composite's own arms differ by 17.33 → 19.91 in receptor and **38.7% → 43.8%
  in death fraction (1.13×)**. The apoptosis arm is not the limitation; it
  amplifies faithfully whatever it is handed.

  This is P0.14 seen from a new direction — the demo's ctrl arm carries a p53
  startup transient (peak 0.54) as large as the damaged arm's, so the control
  is pre-sensitised (`CD95 = 17.33`, not the deposit's 12) before any damage.
  Equilibrating fixes the *sign* (ctrl 17.33 < DDIS 19.91, inverted without it)
  but not the magnitude.

  *Not a defect in the edge*, and **not what the concordance scores.** The
  numbers above are between-arm ratios at one instant. `NORMALIZATION =
  "baseline"` divides each arm by its own day 0, so `Delta_sim` is a *within-arm*
  rise over time. Measured at `macro_dt = 0.5` (P0.47 — an earlier reading of
  this table at 3.5 carried ~10% splitting error and is superseded):

  | gene | ctrl@7 | DDIS@7 | DDIS-ctrl@7 |
  |---|---|---|---|
  | CDKN1A | 1.0441 | 0.7837 | **-0.2604** |
  | GLB1 | 1.5652 | 1.2613 | **-0.3039** |
  | BNIP3 | 0.1612 | 0.0451 | **-0.1161** |
  | MDM2 | 0.2384 | 0.2053 | **-0.0331** |
  | DDB2 | 0.1896 | 0.4018 | +0.2122 |
  | FAS | 0.1897 | 0.3835 | +0.1938 |

  **Only two of six reporters separate the arms in the right direction**, and
  one of them is the new FAS. All three DallePezze reporters separate them
  *backwards* — the control arm rises more than the damaged one — which is P0.14
  stated in the scored quantity rather than in prose. By D14 every reporter has
  collapsed to =0 or gone negative.

  Against data, FAS at D07 is `+0.3835` model vs `+0.510` measured (|err| 0.126,
  the smallest of the six at that timepoint). On the held-out RAPA arm the fit
  brings it to `+0.1819` vs `+0.164` measured — |err| **0.018**, the best of any
  gene in the run.

  So the p53 -> CD95 edge is weak in absolute receptor terms and simultaneously
  one of the better-behaved things in this composite. Both readings are true;
  quote the one that matches the quantity being discussed.

- [ ] **P0.34 — A zero-delay SBML event fires at `t = macro_dt`, so a
  scheduler knob silently sets the delivered dose.** Found 2026-09-04 on
  Kollarovic 2016 (BIOMD0000000632), whose irradiation event triggers on
  `time > 0`. The event cannot fire before the first sync point, so the model
  integrates undosed until `macro_dt` and the dose lands late by that much.
  Measured: **7.3% endpoint shift between `macro_dt` = 1 h and 6 h**, with no
  warning and no indication in the result that the answer depends on a knob
  that is nominally an accuracy setting.
  This is not specific to one model — an event triggering at `t > 0` is the
  standard SBML idiom for "deliver the insult at the start", and it became
  reachable for a whole class of models when zero-delay events started
  importing (P3.0).
  *Fix:* fire due events at `t0` before the first continuous step, or refuse to
  run when an event's trigger is already satisfied at `t0` and it has not been
  applied. Either way the delivered exposure must not be a function of
  `macro_dt`; `native_input_exposure` already exists to check that a driven
  dose matches its calibration, and the same comparison should guard events.
  Second instance, 2026-09-26, from an outside composite over Proctor 2008:
  its irradiation is a pair of time-triggered events 60 s apart (on at
  3,600 s, off at 3,660 s), and with a macro step longer than that the
  second transition falls inside one step and is never seen, so the dose
  stays on and damaged DNA grows without bound; the author disabled the
  protocol to get a run. *Fixed 2026-09-26 for time-triggered events*:
  `SBMLEvent.discontinuity_times` reports every time threshold in a
  trigger, a hair past it for a strict comparison, the plan collects them
  as it already did for forcing edges, and both the hybrid scan lane and
  the eager loop make them sync points, so an event fires at its time
  whatever the macro step and a pair inside one step are both seen;
  `test_a_time_triggered_event_fires_at_its_time_not_the_next_macro_step`.
  Still open for a trigger on state: it is evaluated at sync points only,
  and firing it where the state crosses needs the solver's root finding.

- [ ] **P0.33 — The leading eigenvalue can belong to a subsystem that is not
  the one under investigation, so `max Re λ` looks flat while a fold sits in
  another block.** Filed 2026-09-04 after it produced a false negative on a
  live decision. Sister defect to P0.16: there the masking came from
  conservation directions and was fixed by projecting onto the leaf; here it
  comes from **block-triangular structure** and the leaf projection does not
  touch it.

  Measured on Kollarovic 2016 (BIOMD0000000632). A one-way cascade
  `DNADamage → p53 → p21` feeds the cell-cycle block and reads nothing back:
  `‖J[damage, cycle]‖ = 0.000e+00` exactly. The whole system's leading
  eigenvalue is then **−0.014600467889**, which is `k4a` = **0.014600467889**
  to twelve digits — a pure cascade mode whose eigenvector sits on `p21` and
  `p53` (both 1.000) with 0.117 on `CycECdk2a`. The cell-cycle block's own
  leading eigenvalue is **−0.31317**, two orders faster and invisible in the
  reported number.

  Consequence: sweeping a parameter and reading `max Re λ` returned −0.0146 at
  every point, which was read as "no eigenvalue crosses zero, therefore no
  fold". The model is in fact bistable over `DDR ∈ (5.852, 12.624)` γH2AX
  foci, with a saddle carrying `max Re λ` **+1.67 to +23.4** between two stable
  branches. The reported number was correct at every point sampled and
  supported none of the conclusion drawn from it.

  **`codim1_scan` does not merely miss the fold — it reaches one and throws it
  away.** `critical_eigenvalue` returns the eigenvalue nearest the imaginary
  axis. With a block-triangular mode pinned at −0.0146, that mode is the
  nearest at *every* point on the sweep including the exact fold, so the guard
  at `bifurcation.py:426` (`abs(lam.real) > 1e-3`) fires and the fold is logged
  as "Newton failure, not a fold" and skipped. The folding mode at the saddle
  is **+26.3081 /h** and never reaches the test. The guard is right in
  principle — a Newton failure should not be reported as a bifurcation — and
  wrong here because it is applied to the wrong eigenvalue.

  Two failures compound, and both need addressing:
  1. **Nothing surfaces the decomposition.** `spectrum` returns eigenvalues; it
     does not say that the leading one belongs to a block that no state of
     interest feeds back into. A Jacobian in block-triangular form has an
     exactly decomposable spectrum, which is cheap to detect and cheap to
     report. `critical_eigenvalue` and the `codim1_scan` guard must be taken
     over the block that is actually folding, not over the whole spectrum.
  2. **A single-seed continuation sweep is not a bistability test, and reads
     like one.** Both branches of a hysteresis loop are stable, so `max Re λ` is
     negative on each; only the fold itself shows a crossing, and continuation
     from one start never leaves its branch. This is the same gap Phase 0 of
     [senescence-model-rebuild.md](senescence-model-rebuild.md) already names
     ("multi-seed sweep for hysteresis") — it now has a second instance and a
     measured cost, so it should be built rather than kept as a note.

  *Second instance, 2026-09-04 (Stucki 2005):* the Jacobian's `cascade` column
  is identically zero off-diagonal — exactly block-triangular — and
  `max Re λ = +0.009` with its eigenvector supported **entirely on `cascade`**,
  a state nothing reads back. The core's `max Re λ` is 0 in all three latch
  regimes. Attaching the eigenvector's support to the reported eigenvalue would
  have made this legible without any decomposition machinery, and is the
  cheapest half of the fix.

  *Fix:* (a) report the block decomposition alongside the spectrum — per-block
  leading eigenvalues, which states each block spans, and the leading
  eigenvector's support — so a masked mode is visible rather than inferred; (b) provide the multi-seed equilibrium sweep
  Phase 0 asks for, and make the single-seed path decline to answer "is this
  bistable?" rather than answering it wrongly. Until (b) exists, no
  no-hysteresis claim from a continuation sweep is admissible evidence.

- [ ] **P0.18 — `suggest_hill_gate` exists and no one runs it, so a coupling
  edge can be placed outside its driver's entire range.** ✓✓ `psi_bridge` gates
  GZ06's ψ on `dp14/DNA_damage` at `K = 52`, `n = 2`. Crossing the p53 Hopf
  (ψ_H = 0.685416) needs `DNA_damage > 57.557`. Measured maxima: **9.6 control,
  25.97 at the published DDIS dose, 48.8 at 2× dose** — ψ tops out at 0.4397,
  36% short, so `gz06/x` is constant to 1e-4 in every arm and DDB2's arm-to-arm
  log2FC is −0.0004. K also sits **4.28σ above the largest γH2A.X count in
  DP14's own calibration data** (34.17 ± 4.17 foci). Working range is
  **7 < K < 23.5**. `handle_sensitivity` already reports
  `DDB2 ← Genomic Instability: FLAT (dead in this regime)`; nothing runs it
  either.
  *Fixed 2026-08-30.* `Composite.hill_gates()` enumerates every gate
  structurally; `CalibrationProblem.check_hill_gates()` runs at the end of
  `__init__`, comparing each `K` against its driver's realised range and
  reporting the replacement from the *same* operating ranges (one solve, not
  two). It cannot live on `Composite`: the range is a trajectory, a trajectory
  needs a horizon, and a composite has none — the calibration problem is the
  first object with one honestly. Cost is one condition-set solve and only for
  composites that declare a gate, so the unit suite is unchanged.
  `psi_bridge` was reset to **K = 10.79**, inside the Hopf-crossing window
  `8.67 < K < 24.56` (ψ crosses at `x = 1.1069·K`). Out-of-the-box sign
  agreement **13/24 → 17/24**, gz06's two reporters **0/8 → 5/8**, DDIS@t7
  **4/6 → 6/6**; DDB2 now shows the p53 limit cycle days 3–9.
  *`critical=` landed 2026-08-30 (night).*
  `hill_edge.place_hill_gate_for_crossing(off, on, basal=, hi=, critical=)`
  solves for the driver level at which the *signal* reaches a named downstream
  value — `D* = K·(h/(1−h))^(1/n)` with `h = (critical−basal)/(hi−basal)` — and
  returns the `K` window straddling the conditions plus the `margin` to the
  nearer one. Reachable from the problem as
  `suggest_hill_gate(..., critical=, basal=, hi=)`, and refuses a `critical`
  outside the edge's own range. Works for `hi` above or below `basal`.
  It succeeds exactly where the 10/90 criterion cannot: a crossing needs only
  `off < on`, no separation, so it places a gate on the r = 1.26 driver that
  `place_hill_gate` rejects with "needs n = 19". `GZ06_DAMAGE_DRIVE_K` is now
  derived from it rather than a literal, and it re-derives the 12.5% control
  margin independently of the trajectory measurement.

  The check's own finding outlives the fix and belongs to P0.14: **`DNA_damage`
  ceilings at 9.59 undosed and averages 12.13 dosed** — separation `r = 1.26`,
  needing `n = 19` for a clean gate. No Hill gate on this driver can switch,
  because the model damages itself almost as hard as etoposide does.

  *Superseded 2026-08-30 (night).* The ψ edge is gone: ψ is the paper's ξ, a
  production-noise gain, and was never a damage variable. Damage now enters on
  `alpha_x` via `damage_bridge` (K = 6.22), chosen by scanning all three
  degradation channels for a Hopf — only `alpha_x`'s damage direction crosses
  one. See the 2026-08-30 (night) diary entry. The r = 1.26 finding above
  survives intact and still bounds the result: the admissible K window is
  5.53–7.00, so the control arm sits only 12% clear of the Hopf.

- [~] **P0.29 — `Scheduler`'s three caches are keyed on a signature that does
  not identify the composite, so a reused `Scheduler` returns another
  composite's answer.** Found 2026-08-31 (external systems review).
  *Both wrong-answer halves fixed 2026-09-01; the stateless-runner half is
  still open — see the end of this entry.*
  `_integrator_cache` / `_omega_cache` / `_core_cache` (`scheduler.py:460-464`)
  are process-lifetime dicts on a mutable `Scheduler`.
  `_integrator_signature` (`scheduler.py:1315-1322`) is
  `(group_name -> sorted(process_names), int(state.shape[-1]), float(macro_dt))`;
  `_continuous_core`'s signature (`scheduler.py:948-971`) adds
  coupling/splitting/t-span/solver-class-names/dtype/jump_ts. **Neither carries
  any identity of the composite** — not topology, not process classes, not
  parameter values — while the cached core closes over the *first* composite
  (`own = composite.evolved_indices(...)`, `scheduler.py:981`; scaled tolerances
  at `:985-987`) and is later invoked with the second.

  *Measured, two independent failures.* Same `Scheduler`, two composites
  differing only in one rate constant, signature identical
  `((('default', ('p',)),), 2, 1.0)`:

  ```
  k       fresh Scheduler/arm     one shared Scheduler    rel. diff
  1e0     -5.518204e-01           -5.518193e-01           2.0e-06
  1e3     -3.686172e-07           -3.677230e-07           2.4e-03
  1e5     -3.678876e-11           +1.419227e-09           4.0e+01
  1e6     -3.678810e-13           +2.955381e-10           8.0e+02
  ```

  The gradient **changes sign** at k ≥ 1e5; the stiff arm inherits the soft
  arm's `Tsit5` verdict and goes 32 steps → **362,761 steps, 78,238 rejected**,
  well inside `DEFAULT_MAX_STEPS` so nothing raises. Second failure, wrong
  dynamics outright: two composites both `{"p": <Process>}`, `n_vars=2`, group
  `"default"`, but A evolves `a/x` while B evolves `a/y` — identical signature.
  Run A then B on one `Scheduler` and B's state never moves
  (`a/x = 1.0, a/y = 1.0` against a correct `1.0 / 0.36787948959`), a flat
  plausible trajectory with no warning and `len(_core_cache) == 1`.

  **Worse than P0.1, which it is not.** P0.1 is the *cold* cache: it warns and
  degrades toward the implicit solver, i.e. toward correctness. This is the
  *hot but wrong* cache — no warning at all, degrading toward the explicit
  solver, the direction P0.1's own text calls "finite, plausible and wrong".
  `warm_up()` makes it worse: it pins the first composite's verdict.

  **Live in the repo, verified.** `diagnostics.py:914-935` — `handle_sensitivity`
  builds one `sched` and calls `sched.run` on a new `Composite` per severity
  vector (`_build(hm)` at `:917`), so every arm after the first inherits arm 0's
  verdict. That is the framework's own sensitivity screener.
  `calibration.py:1105-1112` — `self._scheduler` is deliberately persistent so
  the verdict is "resolved once and reused under tracing"; the unstated
  assumption is that the stiffness verdict is invariant over the whole parameter
  search space, and nothing checks it. `docs/architecture.md` (Population
  studies) tells users a sweep "is not a `y0` batch; build one composite per
  arm", which produces exactly the loop that triggers this.

  **Design decision, 2026-08-31: `Scheduler` is a stateless runner.** The
  composite is an argument to `run()`, not to `__init__`, and that is intended —
  so the fix is not "bind one composite at construction". Four things contradict
  it today: the three caches above, plus `self._jump_ts` (`scheduler.py:476,
  544`) assigned per `run()` on a shared object, which also makes `Scheduler`
  non-reentrant and not thread-safe and feeds `_continuous_core`'s signature;
  and `self._warned_save_res` (see P0.30).
  *Fix:* the derived artefacts move off the runner and become a value.
  `Scheduler` keeps policy only (tolerances, splitting, coupling mode, solver
  classes); a plan object built per `(composite, t_span, macro_dt)` carries the
  resolved integrators, the traced core and the jump times. A plan carries the
  composite it was built for, so there is no key to get wrong and the collision
  class closes by construction. `Composite` cannot host this — it is a frozen
  `eqx.Module` (`composite.py:342`) that round-trips through pytree
  flatten/unflatten. Cheaper interim, not the target: put a real composite
  fingerprint in both signatures —
  `(tuple(sorted(composite.store_keys())), tuple((n, type(p).__name__) for n, p
  in sorted(composite.processes.items())), sorted topology triples)` — which
  closes the wrong-dynamics failure but **not** the gradient one, since those two
  arms are structurally identical and differ only in traced values. A stiffness
  verdict is a function of parameter values and cannot be cached on structure at
  all.
  *Missing test, by construction:* every scheduler test in
  `tests/unit/test_multiscale.py` constructs a fresh `Scheduler()` per assertion,
  so the reuse contract is never exercised and no test can fail on it. Generic
  form: run each scheduler test twice on one instance, the second against a
  differently-wired composite of the same width, and assert equality with the
  fresh-instance results.

  **Fixed 2026-09-01 (both wrong-answer halves).** `Composite`
  gained `structural_fingerprint()` — store layout, process classes, wiring —
  and it is the first element of both cache signatures, which closes the
  wrong-dynamics collision. For the gradient half a structural key cannot
  work, so `_param_digest(composite)` hashes the concrete parameter leaves and
  keys the verdict on `(structure, values)`; it returns `None` when any leaf is
  a tracer, and that case falls back to `_eager_verdict[structure]`, the last
  verdict resolved from concrete parameters. That keeps calibration's
  warm-up-then-differentiate contract exactly as it was while giving each
  eager sweep arm its own measurement. Two regression tests in
  `tests/unit/test_multiscale.py`. Discrimination measured by neutralising
  `_param_digest`: the sweep then differs by **1.6e26** relative and flips sign
  on three of four arms; with it, the arms agree bit-for-bit.
  **Stateless-runner half landed 2026-09-01.** `RunPlan` is a frozen value
  carrying the resolved groups, coupling mode, per-group integrators,
  anti-aliased `save_dt`, discontinuity times, adjoint and traced core — plus
  the composite they were built for. `Scheduler.plan()` returns one and
  `run(plan, y0=...)` executes it; passing `t_span`/`save_dt`/`adjoint`
  alongside a plan raises rather than being silently ignored. `run(composite,
  ...)` is unchanged and now resolves through a **one-entry** memo instead of
  three growing dicts: its key only has to be *conservative* (any doubt
  re-plans), where a growing cache's key has to be *complete* or it hands one
  composite's resolution to another — which is the whole defect above.
  `self._jump_ts` is gone from the runner and rides on the plan, threaded
  through `_reduced_solve` / `_group_step` / `_solve_group` /
  `_solve_group_interpolated`, so `Scheduler` no longer mutates per run.
  Verified bit-identical over 22 trajectory arrays spanning the fast, scan and
  eager paths, batched runs, Strang, both coupling modes and all three shipped
  composites: **max|delta| = 0.000e+00**. Suite 480 -> 485 passed, 1 xfailed.
  **Still open:** `self._warned_save_res` still latches once per instance
  (P0.30). And `_integrator_cache` / `_eager_verdict` remain, because
  `calibration.py` warms up on *one* condition's composite and runs all of
  them — a deliberate cross-condition sharing of the verdict that a plan
  cannot express, since each condition is a different composite. That sharing
  is now the only route left to an inherited verdict, and it is still
  unchecked (review open question 3).

- [ ] **P0.30 — `save_dt` means two different things on two of the three
  execution paths, and the anti-aliasing guardrail logs that it fired on the
  path that discards it.** Found 2026-08-31 (external systems review).
  `Scheduler.run` has three implementations of "advance the composite": the fast
  path (`scheduler.py:640-665`), the `lax.scan` path (`_run_scan_continuous`,
  `:1121`), and the eager `while t < t1` loop (`:763-905`), selected implicitly
  at `:625-638`. The eager loop — taken whenever the composite has a DISCRETE or
  EVENT process, `adaptive_dt=True`, or `debug=True` — saves at `:899-902` on
  macro-step values only, so the effective resolution is
  `max(save_dt, macro_dt)` and dense output is not used. The public docstring
  (`scheduler.py:516-520`) says the opposite: *"Output density, decoupled from
  `macro_dt` via dense output — it costs memory, not ODE steps."*

  *Measured.* `t_span=(0,10)`, `macro_dt=2.0`, `save_dt=0.1`, one 20 rad/s
  oscillator; the only difference is one added DISCRETE process:

  ```
  continuous only (scan/fast path)  save_dt=0.1 -> n_saved=319  actual dt=0.0314
  +1 DISCRETE proc (eager path)     save_dt=0.1 -> n_saved=  6  actual dt=2.0000
  ```

  **Both runs logged** `auto-reduced save_dt 0.1 -> 0.03142 (fastest oscillation
  period 0.3142; ~10 samples/period so raw-state readouts don't alias)`. On the
  eager path that refinement is computed, logged as applied, and thrown away —
  the trajectory returns 64× coarser than the grid the log line promised,
  against a 0.314 s period. A diagnostic asserting a property the code does not
  deliver removes the reason to check.
  *Blast radius:* everything reading the trajectory as the trajectory —
  `gene_reporters` summaries, `calibration`'s fold-change loss, every demo plot,
  `diagnostics.screen_*`. It hits exactly the mixed continuous/discrete/event
  composites the framework is named for, while the continuous-only composites the
  tests use are fine; that asymmetry is why it survived.
  *Two more divergences on the same seam, same root cause (three
  implementations, no equivalence test):* `self._warned_save_res`
  (`scheduler.py:465, 1448`) fires the auto-reduction notice **once per
  `Scheduler` instance, ever**, at `log.info` — invisible under the default
  config, and silent by construction on runs 2..N of a reused instance, so a
  change to the output grid every downstream number depends on is unannounced.
  And `Scheduler(debug=True)` moves execution from the scan path to the eager
  loop (`scan_eligible` requires `not self.debug`, `:637`) — a debug flag that
  changes the numerical path. They agreed to 1.1e-16 on a two-group frozen/Lie
  problem, but nothing pins that.
  *Fix:* (1) make the eager loop use `dfx.SaveAt(ts=...)` per macro step — the
  machinery exists, `_solve_group` already gets a `SaveAt` on the scan path — and
  concatenate, so `save_dt` has one meaning (~1 day). (2) Until then, **raise**
  when `save_dt < macro_dt` selects the eager path (~1 h). (3) Promote the
  auto-reduction notice to `log.warning`, drop the once-per-instance latch, and
  put the *resolved* `save_dt` into `SchedulerResult.stats` so it lands in the
  artefact rather than a log line no handler is listening for (~2 h).
  (4) The structural fix is the equivalence test in P1.16.

- [ ] **P0.52 — `single_process_composite` cannot run 4% of BioModels.**
  Found 2026-09-05 while building a Jacobian corpus. The shipped helper for
  running one Process alone (`composite.py:1006`) raises on **BIOMD 87, 265,
  718, 727** with e.g. *"m/ExoXI is claimed by 2 ports of the same role with
  differing initial values"* — its identity topology collides when a model's
  `ports_schema()` emits two ports that auto-path to the same store path.
  4 of 95 cached models. The helper is what `screen_process` and every
  single-model diagnostic goes through, so those models cannot be screened at
  all.

- [ ] **P0.80 — The guarded chord costs 37% at one cell on a GPU, where it
  saves 32% on a CPU. The single-member solve is kernel-launch bound and the
  chord runs more, smaller sequential ops than Newton's two heavy ones.**
  Measured 2026-09-11/12 on one Tesla T4, DallePezze 2014, Kvaerno5, float64,
  rtol=1e-6/atol=1e-9, warm median of 3 with compile excluded, via
  `scripts/verify_gpu_batch.py`. Step counts are unchanged across the whole
  sequence, so this is cost per step, not more of them.

  | commit | | GPU, 1 cell | GPU, 256 cells | CPU, 1 member |
  |---|---|---:|---:|---:|
  | `89bff6e` | Opt-in StepChord | 0.5069 | 2.3416 | — |
  | `506afe6` | Jacobian work | 0.5611 | 3.4120 | 41 ms |
  | `8207ee7` | Chord, proteostasis | 0.7698 | 2.1415 | 28 ms |
  | `ad29af8` | Unpin dt0 | 0.8306 | 1.9827 | 31 ms |

  **The sign flips with the device.** CPU 41 → 28 ms is the chord doing less
  arithmetic than Newton, which is the point of it. GPU 0.5611 → 0.7698 s is
  the same change costing 37% more, because at one cell there is no work to
  hide a launch behind: a chord's many small sequential ops each pay full
  launch latency where Newton's two heavy iterations amortise it. The
  attribution is the launch count, **not** the sympy codegen — that lands in
  the same window and is a separate axis, and the 256-cell column shows it:
  at batch the chord is the commit that recovers 3.4120 → 2.1415.

  So the shape of the cost inverted. Against jaxkineticmodel on the same T4
  and model, hallsim went from 1.22× at one cell and 2.39× at 256, to 1.98×
  at one cell and 2.02× at 256 — the batch scaling that P0.71 is about is
  largely closed, and what is left is concentrated where the batch dimension
  cannot help.

  *Fix:* the default has to stop depending on the device. Either route the
  root finder on batch width — Newton where a solve is launch-bound, chord
  where it is arithmetic-bound — or fuse the chord's per-iteration ops so its
  launch count stops scaling with iterations. Measure first whether the gap
  is launches or the guards' own small ops: P0.79 added a growth check and an
  `atol` comparison per iteration, which is a few more kernels on exactly the
  path that cannot afford them.

- [ ] **P0.83 — Swapping in a process with a different port layout silently
  unfeeds every consumer of the one it replaced, and the composite still
  runs.** Filed 2026-09-12. `SBMLProcess` puts each species on its own port,
  so GZ06's p53 is at `gz06/x`. `NeuralODEProcess` puts all its fields behind
  one stacked state port — the consolidation that makes it vectorizable — so
  the same species is at `gz06/state/x`. Swap the block into the multi-hallmark
  composite and every downstream reader is left addressing a path the new
  process does not write.

  Nothing fails. `gz06/x` still *exists* in the store, because the consumer's
  own unfed INPUT port is what declares it, so the read returns that port's
  default forever. Measured on the §3.3 hybrid, DDB2 against genomic-instability
  severity at the composite's held α_y:

  | severity | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 | ∂/∂severity |
  |---|---|---|---|---|---|---|
  | mechanistic | 0.3281 | 0.3507 | 0.3691 | 0.4518 | 0.4787 | — |
  | hybrid, edge severed | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0 autodiff, 0.0 finite-diff |

  A whole arm of a figure, plus an end-to-end differentiability claim that
  inverted into its own refutation, from a swap that reported success. With the
  readers retargeted, the same composite reproduces mechanistic `dp14/CDKN1A`
  to ~0.1% (std 8.6079 vs 8.5962) where the severed version was ~20% off.

  The validation layer *did* catch it — `Unfed input: p53_cdkn1a.source reads
  from 'gz06/x' but no process writes there. Will use default value only` — as
  a warning, eight times, in a log alongside routine solver chatter. A warning
  is the wrong severity for "a coupling edge you wired is not connected": there
  is no composite in which reading a hardcoded default in place of a live
  trajectory is the intent, and the failure is invisible in the output because
  defaults are plausible numbers.

  *Fix:* promote unfed INPUT to an error by default, with an opt-out for the
  genuinely-constant case, so a severed edge stops the run instead of quietly
  changing what was measured. Separately, give a process a way to declare the
  store layout it presents, so a replacement can be checked against the one it
  replaces at swap time rather than discovered downstream.

- [ ] **P0.88 — A block port forfeits the Jacobian sparsity the equivalent
  process spelling declares.** Filed 2026-09-12. The same maths written as one
  block-ported process declares a **100% dense** Jacobian (400 colours) where
  the N-process spelling declares **0.50%** (2 colours), and
  `steady_state._jacobian` has no crossover test. Block ports are what this
  repo recommends at scale, so the recommended spelling is the slow one.

- [ ] **P0.89 — Every topology path string and `ProcessKind` is a pytree
  leaf.** Filed 2026-09-12. At 3 000 ports that is 14 998 leaves and **20.7 ms
  to dispatch a no-op `filter_jit`**, plus 73 ms in `_param_digest`, which runs
  on every `plan()`. Latent hazard beside the cost:
  `np.asarray(enum).tobytes()` hashes a *pointer*, into a cache whose job is
  correctness.

- [ ] **P0.90 — `tests/unit` cannot complete in one interpreter, and the
  reason is not known.** Filed 2026-09-12. A full-suite run aborts inside
  `backend_compile_and_load` at a fixed point (~78–79%), and reports a handful
  of `test_steady_state.py` / `test_stiffness_large_group.py` failures that do
  not reproduce in isolation. Ruled out by measurement: machine load (aborts
  identically at load 1.58 and at 303); `TMPDIR` on the full root partition (it
  was already on a 4 TB volume, and forcing it elsewhere changes nothing); the
  persistent compile cache (`HALLSIM_COMPILATION_CACHE_DIR=off` aborts at the
  same place with **zero** preceding failures); any single test file (files
  1–18, 19–27 and 28–36 each pass cleanly with the victim appended); and
  `Composite.flatten`'s n-operand stack (fixed, and the abort merely moved one
  file later). The failure *count* has been 0, 3, 5 and 7 across identical
  code, tracking cache state rather than anything in the tree — so there is no
  evidence of a failing test, only of a run that cannot finish.
  **Did not reproduce 2026-09-28**: six full `tests/unit` runs in one 
  interpreter under the CI markers each reached 100% with no collection 
  abort (1,248 / 1,251 / 1,256 / 1,261 / 1,270 passed across successive 
  states of the tree). Both named victim files are collected under those 
  markers — `test_steady_state.py` entirely, 
  `test_stiffness_large_group.py` bar one slow case — so the condition was 
  exercised. One machine's evidence should not close it, but it is no 
  longer reproducing.

  Mitigated, not fixed: `make test` now runs the files in chunks of
  `TEST_CHUNK` (12) so each gets a fresh interpreter — 861 passed, 0 failed —
  and `make test-single-process` is kept so the ceiling stays reproducible.
  *Fix:* find the mechanism. It is an abort inside XLA compilation, so the
  first question is whether jaxlib leaks a per-compilation resource, and
  whether the ceiling moves with jaxlib version or with the number of distinct
  compilations rather than the number of tests.

- [ ] **P0.91 — Four registry entries and a docs page cite benchmark scripts
  that are not in the tree.** Filed 2026-09-12. `scripts/bench_scheduler.py`,
  `scripts/bench_field.py` and `scripts/verify_gpu_batch.py` are cited as the
  evidence for P0.81's and P0.82's resolutions, P1.28, P1.29 and
  `docs/gpu-verification.md`. They do not exist, are not gitignored, and have
  never been committed. The numbers may be sound — they are not reproducible
  from this repository, which is the standard P0.81 was filed to insist on.
  *Fix:* commit them, or re-derive the numbers with something that is
  committed.
  **Two thirds resolved 2026-09-28**: `scripts/bench_scheduler.py` (388 
  lines) and `scripts/bench_field.py` (295) are now present and tracked; 
  `scripts/verify_gpu_batch.py` is still absent, so the GPU numbers remain 
  the unreproducible ones.
- [ ] **P0.116 — Calibrating a parameter that only touches a downstream linear block recompiles a forward-mode gradient through the whole solve.** Found 2026-09-26 by the second agent trial (`outputs/agent-trial/erbb-compose/report.md`). Fitting the transcript pool's one time constant on eight arms of GSE6462 took 349 s, two compiles of a forward-mode gradient through a nine-arm vmapped solve of Birtwistle 2007, and converged in ten steps. The pool is linear and downstream of every fitted state, so its trajectory is a convolution of the saved ERK* trajectory and the same fit takes about a second by any one-dimensional minimiser on that array, same maths. The stop rule fired: the calibration path lost to hand-rolling by two orders of magnitude on the one piece that improved the held-out score. Fix: `CalibrationProblem` detects from the topology that a fitted parameter reaches no EVOLVED port upstream of its readout, solves the upstream block once and fits on the saved trajectory; more generally, cache the base solve when every fitted leaf is downstream only.
- [ ] **P0.117 — A handle can measurably do the opposite of its own description, and nothing checks.** Found 2026-09-27 when `test_severity_moves_the_readouts` in the mitochondrial-aging demo was given the registry it had been missing. The "Mitochondrial Dysfunction" handle's text says "increased ROS generation"; at full severity `mito/ROS` at day 20 is 7.96 against 8.70 at none. Reproduced on DallePezze 2014 alone with only its own `mito_dysfunction` tripled (old mass 0.936, new mass 0.777, ROS 0.876), so it is the deposit, not the composition: ROS there is produced from old mitochondria's membrane potential, less new mass lifts AMPK, AMPK drives mitophagy, and old mass is cleared faster than the extra conversion makes it. No remap fixes it — at day 20 `mitophagy_old` ÷3 gives 1.052, `ROS_prod_by_Mito_membr_pot_old` ×3 gives 0.969, and the two combined with the dysfunction rate give 0.994 and 0.916. The model is homeostatic for ROS at that endpoint against every push in the dysfunction direction, which is the numeric form of the intake warning that these deposits are transient-response models. The framework gap: a `Handle` declares a direction in prose and `trace_path` reports the size of the effect but never its sign against that claim, so a registry mapping chosen by parameter name applies silently and the readout goes the wrong way. Fix: a declared expected sign per (handle, readout) that `suggest_registry`'s review step must supply and `trace_path` checks, refusing or warning on a mismatch; until then the demo test expects to fail, strictly, with the reason in words.

- [ ] **P0.132 — The eigenvalue that decides whether a rest state is stable can be wrong by any amount, and nothing says when.** Found 2026-12-20 checking an outside review's stability numbers on a marrow deposit (BIOMD0000000852), then measured over 16 vendored deposits at two states each — the start state and, where Newton reaches one, a rest state after a run — by `scripts/benchmarking/spectrum_scaling.py` (32 states, leaf dimensions 3 to 29, numbers under `outputs/spectrum_scaling/`). Each state's Jacobian is projected onto the leaf its conservation laws leave, exactly as `bifurcation.spectrum` does, and the eigenvalue nearest zero is compared with the same matrix's eigenvalues computed in 60 digits, so the error measured is the solve's and not the model's.

  **Six of the 32 lose that eigenvalue by more than 1e-4 relative, two of them completely.** At a rest state of a caspase deposit (BIOMD0000000524) the eigenvalue is −7.7e-08, `spectrum` returns one 2,200% away, and 104 of 200 orderings of the coordinates give it **the wrong sign**: the state is reported stable or unstable depending on an ordering the caller never chose. At the start state of an EGF deposit (BIOMD0000000394) the eigenvalue is +6.8e-06 and every route is 100% wrong, with the wrong sign in 46 to 105 orderings. A fibrosis deposit (BIOMD0000000585) loses 1.2e-03 of its slowest eigenvalue in the framework's own ordering. The marrow deposit loses 9.1e-05 at its rest state and 4.0e-07 at its start state. `spectrum` feeds `critical_eigenvalue`, `unstable_dim`, `fold_coefficient` and `codim1_scan`, which locates a bifurcation by exactly this sign, and none of them reports an error bar.

  **Two condition numbers separate two different failures, and only one of them is fixable.** The *normwise* number, what a standard solve promises, is the error from a perturbation the size of the whole matrix; the *componentwise* number is the error when every entry is wrong by one part in 1e16 of itself, which is how well the entries determine the eigenvalue at all. Where componentwise is small and normwise large, the Jacobian determines the eigenvalue and the float64 solve throws it away: the fibrosis deposit is 3.7 against 1.5e+15, the marrow deposit 1.0 against 4.6e+06, 7 states in all. Where componentwise is itself large, a float64 Jacobian does not determine the eigenvalue and no ordering or rescaling can: 1.5e+29 on the caspase rest state, 3.5e+16 on the EGF start state, 1.8e+12 and 2.0e+11 on two more. The two groups need opposite responses and the framework currently reports neither number.

  **The rescaling first proposed here does not work and is withdrawn.** This entry previously said that the diagonal similarity `J_ij · w_j / w_i`, which leaves the eigenvalues unchanged in exact arithmetic, fixes it; that was measured on one state of one deposit. Over the 32 it makes 7 states **worse** with `w` the state's own size — a crosstalk deposit (BIOMD0000000398) goes from 1.2e-13 to 1.7e-01, and the marrow deposit's own start state from 4.0e-07 to 9.2e-04 — and 4 worse with the step controller's weights `atol + rtol·|y|`. It does rescue the caspase rest state (2.2e+01 to 1.3e-04, and no ordering then takes the wrong sign) and the marrow rest state (9.1e-05 to 8.1e-07). So it is a useful preconditioner on some states and harmful on others, with nothing measured that predicts which, and it is not a fix.

  *Fix:* solve the deciding eigenvalue in extended precision and report both condition numbers beside it. Measured: at 34 digits the fibrosis deposit's eigenvalue goes from 1.2e-03 wrong to 2.0e-23 and the marrow deposit's rest state to exact, each in under 0.25 s at leaf dimensions up to 29 (24 digits reaches 1.2e-09 and 2.6e-13, so the precision needed is itself worth measuring rather than fixing). The library is already a dependency — `mpmath` arrives with `sympy`. That leaves the second group honest rather than fixed: when the componentwise number is large the answer is that this Jacobian does not decide the question, which `spectrum` should say instead of returning a number. A caller wanting a verdict there needs the Jacobian itself to more precision, not a better solve of it. Regression needs no deposit: a matrix with one slow mode beside a mode 14 decades faster, in every ordering, plus one whose componentwise condition number is large, asserting that the second is refused rather than answered.

- [ ] **P1.37 — A population still runs on one core: chunks execute in sequence, not in parallel.** Filed 2026-09-29, split from P0.70 when its stop-rule half was fixed. `Scheduler(batch_chunk=...)` now bounds the trip-count waste a wide batch pays, and that is where the measured 724 s → 418 s of the original report came from — on one core, with no extra workers. The rest of that report is parallelism and is untouched: the same 16 chunks of 64 over 3 spawned processes took **266 s**, another 1.6x, because a batched solve occupied 3.7 of 11 cores and chunks run one after another occupy no more. Nothing is traced across members, so nothing can fail across them; the cost is one compile per worker. The two are independent knobs, and conflating them is what made the original entry look larger than it was. *Fix:* a worker count on the Scheduler beside `batch_chunk`, defaulting to the cores a single solve does **not** already use, spawning per chunk and concatenating as the sequential path already does. Sharding is not the route — `jax.shard_map` and `pmap` both fail inside lineax's LU solve on JAX 0.10.2, recorded under the now-closed P0.70.

## P1 — cannot tell whether a result is trustworthy

The check that would catch a mistake does not exist, does not run, or fails open.

- [ ] **P1.135 — `Scheduler(composite)` binds the composite as the solver and says only that a solver is pinned.** Found 2026-12-20 by a round-6 entry and confirmed from the signature: `Scheduler.__init__`'s first positional argument after `self` is `solver`, so the natural call — passing the thing being run — makes the composite the integrator. The warning it emits says `solver=Composite is pinned`, which reads as a note about solver selection rather than as "your first argument is in the wrong place", and the run proceeds. This is the trustworthiness class rather than the wrong-answer class because the warning does fire and a pinned solver is also recorded as not writing to the routing memory, so a reader who knows the message can recover the cause — but nothing in it names the mistake. *Fix:* refuse a `Composite` as `solver` outright. Nothing can legitimately be passed there, so there is no behaviour to preserve, and the error can name the argument the caller meant.

- [ ] **P1.1 — No `check_gradient`.** End-to-end differentiability is the
  framework's headline claim and ships with no validator. (Review verified the
  adjoint by hand: forward ≡ reverse, finite-difference confirmed. Users cannot.)
- [ ] **P1.2 — `screen_process` never varies `atol`** (`diagnostics.py:384`
  deliberately does not), though tolerance sensitivity is the intake protocol's
  own load-bearing check.
- [ ] **P1.3 — Identifiability is reported but not enforced.** Fisher condition
  number 3.5×10³⁰²; exactly one parameter estimable; σ up to 7128 decades; three
  pairs at |corr| > 0.998. Fitting proceeds regardless.
- [ ] **P1.4 — A held-out arm can be bit-identical to a fit arm** with nothing
  detecting it. ✓✓ `RAS_vs_ctrl` max|Δ| = 0.000e+00.
- [ ] **P1.5 — A fittable coefficient on a `slope` is unlearnable from arms
  where that hallmark's severity is 0.** ✓✓ `∂loss/∂gain = base × severity`.
  The mTOR suppression gain has exactly zero gradient on every fit arm and is
  the only parameter distinguishing the held-out arm.
  *Fix:* report zero-gradient fittables at problem construction.
  **Second instance, 2026-08-24, and it invalidated a headline claim.** The
  outside fibroblast model reports `passos_k_gadd45 = 0.100000` and
  `passos_k_ros = 0.100000` — both exactly their initial values to six decimal
  places — and `dns_mtor_gain = 0.703092` from an init of 0.7. Its key finding
  states that "the Passos feedback loop … creates self-reinforcing senescence",
  but the two parameters governing that loop were never fitted. A report cannot
  be expected to notice three unmoved parameters among sixteen; the problem
  construction can, in one pass, for free.
- [ ] **P1.5b — Two GZ06 reporters score ~0 for a reason that is not the
  reporters.** DDB2 and MDM2 come back at −0.027 and +0.025 log2 on every
  arm-day. Both readouts are live: measured on GZ06 alone at ψ 0.3 → 1.0,
  `rms(x)` moves **+0.416** and `mean(y)` moves **+1.801**. Two separate
  defects produce the zero, and they need separating:
  1. **Identical between arms** — ψ does not differ between ctrl and DDIS,
     because `psi_bridge` gates on `dp14/DNA_damage` and dosed-minus-undosed
     damage at day 14 is −0.753 (P0.14 reaching the p53 axis).
  2. **Flat within an arm** — normalization is `baseline`, so the scored
     quantity is the day-0-to-day-14 fold change *inside* one arm. A ψ(t) that
     is constant over the run gives a constant oscillation amplitude and
     log2(RMS₁₄/RMS₀) ≈ 0. This survives even if the arms did differ.
  There is 1.8 log2 of signal available on the MDM2 axis that the composite
  fails to deliver.
  *Fix:* measure ψ(t) per arm and check `psi_bridge`'s Hill against the
  driver's real operating range — a gate placed off it pins ψ at basal or at
  `hi` for the whole trajectory, which is the placement error CLAUDE.md warns
  about. Distinct from P1.5: nothing here is a zero *gradient*, the readouts
  and the module both work.

- [ ] **P1.14 — The tolerance screen tests a tolerance nobody uses, and files
  the guaranteed disagreement as a blocker.** `screen_process` compares
  `rtol_loose = 1e-3` against `rtol_tight = 1e-7`; the Scheduler runs at
  `DEFAULT_RTOL = 1e-6`. `diagnostics.py:8-10` already documents that GZ06
  diverges at 1e-4 and is bounded from 1e-5 down — so the screen tests two
  decades past the known-bad point, gets the disagreement it was guaranteed, and
  returns `[REJECT] ... escalate=False`. The composite runs at 1e-6, inside the
  converged range. **Enforcing that verdict would have blocked a model that is
  correct where it actually runs.** Tolerance sensitivity is not a property of a
  broken model; it means use the right tolerance.
  *Fix:* ask whether the result is converged **at the operating tolerance**
  (1e-6 vs something tighter), not at a fixed pair. Better: bisect for the
  loosest rtol at which the trajectory is converged and report *that* — a model
  then carries "needs rtol ≤ 1e-5" as a property the Scheduler can check, which
  keeps the anti-damping purpose and makes the verdict actionable instead of a
  rejection. Note P0.17 is invisible to this screen either way: that failure is
  tolerance-*insensitive*.

- [ ] **P1.15 — An unweighted MSE lets one badly-fit reporter monopolise the
  fit.** The 2026-08-30 calibration dropped the loss 43% while making five of six
  reporters slightly *worse*:

  ```
  squared error    before → after
  GLB1 (d7+d14)     2.862 → 0.833     67% of the objective
  everything else   1.377 → 1.382     net worse
  ```

  GLB1 accounts for 2.03 of the 2.02 total reduction. Least squares behaving as
  specified — GLB1 was off by 1.14/1.25 against 0.02–0.59 elsewhere, so all four
  parameters went to it. Log-space fitting does not help: it reparameterises the
  *parameters*, not the residuals.
  *Fix:* pass the per-entry `weight` (precision) argument `gaussian_nll` already
  accepts, so a reporter's contribution reflects its measurement precision rather
  than the magnitude of the model's error on it.

- [ ] **P1.6 — No null-model baseline is reported.** Nothing in the run computes
  the constant null, so a concordance number is quoted with no floor to beat.
  Current state on the two-arm, 24-call configuration (2026-08-30, out of the
  box, corrected dose, damage on `alpha_x`): the composite scores **19/24** and
  the best constant predictor also scores **19/24** — a tie, not a win. The
  data is 19 up and 5 down, so "every reporter rises" is the *majority-class*
  predictor. The progression, same data and dose throughout: 13/24 (ψ at
  K = 52) → 17/24 (ψ at K = 10.79) → 19/24 (`alpha_x`), against a 19/24 null
  the whole way.

  **The deeper problem is the metric, not the missing baseline.** Sign
  agreement is accuracy on a 19:5 imbalanced set, where the choice of null is
  itself arbitrary — all-up is the best constant, all-down (5/24) the worst,
  and neither is neutral. Metrics that need no null, on the same 24 calls:

  | | model | any constant predictor |
  |---|---|---|
  | balanced accuracy | **0.868** | 0.500 |
  | MCC | **+0.607** | 0.000 |

  Confusion `TP=14 FP=0 FN=5 TN=5`: **zero false positives**, all 5 down-calls
  correct (the all-up null gets 0/5), and all 5 errors the same failure — a
  reporter the model relaxed and the data did not. Real skill, invisible in the
  tie. *Actionable:* report MCC and balanced accuracy alongside sign agreement,
  and stop quoting sign agreement alone.
  **An outside notebook (2026-08-29) implemented the check**, emitting
  `oob_null_baseline.csv` / `postfit_null_baseline.csv` per run. That work is
  uncommitted in a sandbox tree, so the reporter is not reproducible here yet —
  porting it is the actionable, and it should land before any concordance number
  is quoted again.

  **Baseline reported 2026-09-12:** `ConcordanceResult.null_abs_error` is the mean |Δ_data| — the error of predicting no change — and the demo's concordance table carries it as a column beside the out-of-the-box and calibrated errors; the calibrated cell is green only when it beats both. What remains open here is the metric argument above, not the missing floor. Measured on the four-parameter fit (2026-09-12_08-59-29, rapamycin gain 0.7), mean |log2FC error| over the seven reporters — published / calibrated / no change: DDIS day 7 0.347 / 0.240 / 0.265, day 14 0.409 / 0.282 / 0.293; RAPA day 7 0.371 / 0.316 / **0.127**, day 14 0.504 / 0.548 / **0.221**. On the fitted arm the calibration beats the floor by a hair; on the held-out arm predicting no change beats both models by 2.5×, because the measured rapamycin changes are small and the model overshoots them.
- [ ] **P1.7 — No parameter provenance.** Nothing distinguishes measured from
  fitted from invented, so a benchmark can be scored against a parameter fitted
  to it — which happened in both models reviewed.
- [ ] **P1.8 — Operating-range violations warn and continue.** DP14 runs 416×
  outside its own range with the framework's 593× exposure warning printed and
  ignored.
- [ ] **P1.10 — `equilibrate=True` is ill-posed for a composite containing an
  autonomous oscillator, and fails.** `steady_state`'s Newton finds the
  *unstable* fixed point at the centre of the Geva-Zatorsky limit cycle;
  starting a forward solve there is unphysical and numerically hostile, which
  is what "the Newton fixed point produces an initial condition the forward
  solver can't handle" means. The module docstring assumes "any limit cycle
  belongs to the perturbation" — GZ06 oscillates unperturbed, so the assumption
  does not hold for any composite that includes it. Currently blocking a real
  user, whose only recourse was to abandon equilibration entirely.
  *Fix:* P3.4 — partial equilibration. Equilibrate the non-oscillatory
  subsystem, hold the oscillator at its published initial condition. Until then
  `equilibrate=True` should refuse with this explanation rather than fail in the
  solver.

- [ ] **P1.16 — The multi-group scheduler has no in-repo workload, so every
  defect in it was found by hand-forcing a configuration.** Found 2026-08-31
  (external systems review). The largest composite in the repository resolves to
  **6 processes, 29 store paths, 35 ports — and `auto_groups()` returns a single
  group** (`{'group_0': 6}`), so it takes the `fast_path_eligible` branch: one
  `diffeqsolve` over the whole span. (Counting only; no number from that demo is
  cited as evidence about the framework.) Consequently
  `_run_scan_continuous` (`scheduler.py:1121-1310`, ~190 lines) and the eager
  `while` loop (`:763-905`, ~140 lines) are exercised only by unit tests, and
  `splitting="strang"`, `coupling_mode="interpolated"`, `adaptive_dt=True` and
  the whole `_InterpFill` / `_FrozenFill` machinery have no standing workload at
  all.
  **P0.2, P0.6, P0.10, P0.13, P0.20, P0.23, P0.29 and P0.30 are all in those
  ~330 lines.** They are not eight independent defects; they are one coverage
  gap producing defects at a steady rate, which is why several are still open
  as "unconfirmed" / "not yet understood" / "unseparated". Fixing them one at a
  time will keep producing new ones.
  *Fix:* not a bigger biological demo — CLAUDE.md is explicitly against that.
  A **synthetic multi-group conformance workload in `tests/`, run in CI**: a
  parametrized fixture over the cross-product of {1, 2, 3, 5 groups} × {lie,
  strang} × {frozen, interpolated, auto} × {adjacent, non-adjacent driving edge}
  × {with/without a DISCRETE process}, built from `hallsim.models` primitives
  only, against an analytic or refined reference. Assert (a) convergence order in
  `macro_dt` per scheme, (b) equivalence across all three execution paths — the
  structural half of P0.30's fix — and (c) that structurally irrelevant
  perturbations (inserting an inert group) do not change the answer. That single
  fixture would have caught P0.23 and P0.30, settles P0.2's order deficit with a
  number instead of an argument, and turns P0.23 from an argument into a failing
  test. 3-5 days. Highest-leverage test in the repo that does not exist.

- [ ] **P1.18 — The validation layer emits 3 warnings and 3 false positives on
  the framework's own two-process example.** Found 2026-08-31 (external systems
  review). `simulate compose` — the README quickstart composite, the smallest
  thing the framework can build — emits:

  ```
  (graph)    Feedback loop among 2 processes: antioxidant -> ros_prod.
  (graph)    High coupling density: 100% (2/2 possible edges). Consider decomposing.
  (coupling) Potential duplication at 'cytoplasm/ROS': ros_prod.ros and antioxidant.ros
             share description terms: {'oxygen','concentration','reactive','species'}
  ```

  The feedback loop *is* the model (production and removal on one pool); the
  density advice is to decompose a two-process composite; the duplication
  heuristic fired on two processes sharing the words "reactive oxygen species".
  P3.11 diagnoses the wholesale `semantic_validation=False` as a *cost* problem
  (`nx.simple_cycles`, fixed via SCCs) and an *annotation-granularity* problem.
  Both are real, but the behavioural driver is under-measured: **a checker whose
  smallest possible input yields 3/3 false positives trains its users to switch
  it off**, and making it faster does not change that.
  *Fix:* measure precision first — what fraction of emitted warnings correspond
  to a defect a reviewer agrees with, across the composites on hand — and rank
  that above further cost work on this checker.

- [ ] **P1.21 — A placement's purpose is never re-checked after calibration,
  and the fitted multi-hallmark composite has no p53 oscillator.** Filed
  2026-09-09. `damage_bridge` is placed so the etoposide arm crosses
  Geva-Zatorsky's Hopf at `alpha_x = 0.1662` and the control arm does not,
  and with the placed vector it does: 44 p53 peaks between day 2 and day 14
  in the etoposide arm, none in control. The fit of 2026-09-08 moves
  `alpha_x_control` 0.665 → 0.823 and Mdm2 degradation `alpha_y` 0.80 → 1.11,
  and at `alpha_y = 1.11` the deposit oscillates at *no* `alpha_x` (solo scan
  0.05–0.25; at 0.80 it oscillates up to 0.20). The 0.1662 constant is a
  slice of the Hopf curve at the published `alpha_y`. So the fitted composite
  pulses in neither arm (etoposide: 3 peaks in days 2–4, none after), the
  DDB2 and MDM2 reporters read levels, and the preprint section's §2
  described a property its §3 model does not have. `check_hill_gates` runs
  on the initial vector and checks only that `K` lies inside the driver's
  range; nothing evaluates a placement's stated purpose on the fitted
  vector, and here the purpose depends on a host parameter the placement
  never names.
  *Measured 2026-09-10: the constraint is nearly free.* Re-scoring the
  2026-09-09 fit with `alpha_y` put back to 0.80 raises the loss from 0.1377
  to 0.1403; with both Geva-Zatorsky parameters put back, 0.1412 — the whole
  p53 side is 0.0035 of a 0.141 descent, and the MAP prior charged exactly the
  0.0026 the move gained. A fit with `alpha_y` held at its published value
  (`simulate multi-hallmark calibrate --proteostasis --hold mdm2_degradation`)
  reaches 0.1399 with the etoposide arm pulsing as placed (7 / 7 / 11 / 26
  peaks per window, identical to the placed vector). So the oscillator was
  walked over for 1.6% of loss by a gradient nothing opposed, twice, on two
  different wirings.
  *Fix:* a placement records the constraint it was solved for, including the
  host parameters it depends on, and the calibration report re-evaluates
  every such constraint on the fitted vector and prints the result — a
  broken constraint is a finding, not a silent success. Design in
  [design-edge-placement.md](design-edge-placement.md), D4 and D5. Holding
  the host constant is the cheapest form of it and is what the canonical fit
  now does.

- [ ] **P1.22 — The damage gate's two driver levels come from the calibration
  experiment, not from the models.** Filed 2026-09-09. `GZ06_DAMAGE_OFF_LEVEL
  = 9.59` and `GZ06_DAMAGE_ON_LEVEL = 12.13` are DP14's DNA_damage ceiling in
  the control arm and its mean in the etoposide arm, both measured on this
  composite under GSE248823's two-day dose window, and `K` is solved between
  them. The interface is therefore placed from the experiment it is later
  scored against, which is the one input a placement may not read: data and
  protocol are calibration's; placement reads the deposits and the
  literature. The margin is 12.5% to the nearer arm, so the placement is also
  fragile.
  *Fix:* solve the crossing between the source deposit's own declared
  reference state and its own published perturbation (DallePezze's native
  `Irradiation` rule, whose exposure `drive_pulse` already compares against),
  and record both as the constraint's inputs.

- [ ] **P1.23 — Trajectory agreement is scored pointwise, which misreads every
  oscillator the repo cares about.** Filed 2026-09-10. The cross-engine rebuild
  (P1.17) put COPASI's etoposide-arm p53 at 3.5e-2 max relative deviation
  against hallsim while every other panel sat at 1e-6 to 9e-4. It is not a
  disagreement: it is a sub-pulse phase shift in the p53–Mdm2 limit cycle, where
  two visually identical trajectories differ by the full amplitude wherever the
  spikes do not align. The repo already knows this — the intake protocol says so
  for the tolerance screen, and the reporters already summarize `gz06/x` as an
  RMS amplitude rather than a level for the same reason — but every comparison
  path that produces a *number* still uses `max|a - b|`: the tolerance screen,
  the cross-engine harness, and any solver or engine comparison built on them.
  The cost is both directions: a phase-shifted match reads as a failure, and a
  genuine amplitude error inside a matching phase can hide under the same
  metric.
  *Fix:* a comparison in `hallsim.diagnostics` that classifies a signal as
  oscillatory (the machinery is in `hallsim.bifurcation`) and scores it on
  cycle-average, amplitude and period rather than pointwise, returning which
  test it applied. Then use it in the tolerance screen and in the conformance
  test P1.17 asks for.
  *Progress 2026-09-11.* `hallsim.diagnostics.trajectory_agreement` scores an
  oscillator on cycle mean, amplitude and period and says which test it
  applied; the conformance suite uses it (GZ06 vs CVODE: 6e-8 over 138 peaks
  where pointwise read as a phase shift). The tolerance screen still scores
  pointwise.

- [ ] **P1.27 — Under interpolated coupling the Scheduler returns a
  trajectory on a grid it chose, not the one asked for, and under Strang
  only window ends; the requested times are not in the result and nothing
  says so.** Found 2026-09-12 benchmarking the Scheduler against a bare
  solve. The compiled lane reuses its saved sample as the interpolant it
  hands the next group, so with `coupling_mode="interpolated"` it raises the
  per-window save count to `coupling_interp_points` (16) and that grid
  replaces `save_dt`: ask for 0.5 on a 1.0 window and the returned `ts` are
  multiples of 1/15, which do not include 0.5. Strang saves one point per
  window whatever `save_dt` says. `RunPlan` records `requested_save_dt`
  beside the `save_dt` it used, but the result carries no flag and no
  warning is logged. Any consumer that assumes the times it asked for —
  a reporter summary at day 7, a comparison against another solve — reads
  the wrong rows silently. *Fix:* the interpolant's sample is the lane's
  business and the output grid is the caller's: sample for coupling at
  whatever resolution the lane needs and return `ys` at the requested
  times (the union grid, subset on return), and give Strang the same
  contract. Until then, at least warn when the returned grid is not the
  requested one.

  **Correction 2026-09-12:** this entry credits `RunPlan` with recording
  `requested_save_dt` beside the `save_dt` it used. Measured: `RunPlan.save_dt`
  records the value that was *requested*, not the one used, so the plan does
  not carry the information either.

  The antialias guardrail is a third path with the same behaviour, reached
  without coupling or Strang — see P0.84, where a request for 40 save points
  came back as 72 with nothing in the return value saying so. Whatever
  contract is chosen here should cover all three, since the caller cannot
  tell which path rewrote its grid.

- [ ] **P1.28 — On a feedback loop the default coupling is frozen in effect, the split is first order in the macro step, and nothing says so.** Measured 2026-09-11 with `scripts/bench_scheduler.py` on a diffusion chain (τ = 1) closed through an 8-state stiff block (`chain:64`, `chain:256`; the loop is x0 → x1 → z → x0). With the default single sweep, `interpolated` equals `frozen` to three digits — 0.501 against 0.502 of the signal range at macro_dt 1.0, 0.133 against 0.133 at 0.25, 0.0537 against 0.0535 at 0.1 — because the stiff block is solved first and sees the chain frozen; an interpolant only ever helps a forward edge, which `_effective_coupling` says in its docstring and the plan never checks. The error falls linearly with the macro step (0.50 → 0.13 → 0.054): Lie splitting on a loop with one sweep is O(macro_dt) whatever the coupling mode, and at a macro step equal to the chain's time constant the default loses half the signal without a warning. `waveform_sweeps=2` costs 2× and takes the error to 0.021 / 5.6e-4 / 1.9e-4; Strang costs 5 % for 0.078 / 0.018 / 0.0069. On the multi-hallmark composite, where forward edges dominate, the ordering reverses: the default is the best point measured (1.2e-3 at macro 0.5 and 2.2e-4 at 0.1, at 2.6× and 2.1× the bare implicit speed), a second sweep buys nothing at 2× the cost, and Strang is 20× worse because it forbids the interpolant. So no single default wins both, and the missing piece is the check: a plan whose coupling graph has a cycle, run with one sweep, is silently first-order. *Proposal:* detect the cycle at plan time (the cross-group edges are already known to the coupling chooser) and warn naming `waveform_sweeps=2`; taking the second sweep automatically is a 2× cost on every looped composite and is a decision, not a fix. Full tables in `docs/benchmarks.md`.

- [ ] **P1.30 — A reporter can read a closed pool, and the guard that checks reporter mappings cannot see it.** Found 2026-09-13. UBB (a transcript) is mapped to Proctor 2007's free ubiquitin, `p07/Ub`. In that model free ubiquitin is consumed by E1 charging at a rate that depends only on ATP, E1 and the pool, and returns only when a ubiquitinated misfolded protein is deubiquitinated or degraded; there is no synthesis. Any perturbation that lowers misfolding leaves ubiquitin charged on E1/E2 and drains the free pool, so the composite reports UBB at −0.9 log2 under rapamycin against a measured −0.03 — a redistribution inside a closed pool read as expression. `reporter_wiring.validate_reporter_mappings` ran on every calibration and said, as a WARNING, `UBB ← p07/Ub: no MIRIAM annotation on the node, so its molecular kind can't be verified`; the deposit annotates neither `Ub` nor `MisP`, the warning went to a log nobody reads (the assistant filtered it out of every log it showed), and even annotated (UniProt P0CG47) the verdict would be "proxy: reads the gene's own protein", which is not the defect. The defect is structural: the observable belongs to a moiety with sinks and no source. `composite_moieties` does not surface it because the importer freezes Proctor's `degUb*` sinks as boundary, so the ubiquitin moiety has no exact law over integrated paths. *Fix:* (1) the verdicts now go into every run's `config.json` and the calibrate command prints them first, unfiltered; (2) add a structural verdict to the guard — an observable whose moiety (over the member's full stoichiometry, sinks included) has no production reaction from outside itself is a closed pool and cannot represent expression — using `composite_stoichiometry` with boundary rows kept as sinks; (3) drop UBB from the reporter set, or read the HSF1-driven load instead.

- [ ] **P1.32 — Complementary event triggers and equality-against-time triggers reject eleven curated deposits at triage.** Found 2026-09-20 by the census: eight deposits carry event pairs with complementary triggers sharing a boundary (geq/lt or gt/leq on one expression) and three trigger on an equality against time. Triage blocks them by design, but a curator ran every one of these, so the block is a statement about our event semantics (fire on a False→True crossing at a sync point) rather than about the deposit; a crossing-time root find, or treating a shared-boundary pair as one toggle, would run them.
- [ ] **P1.34 — `Scheduler.run` came back on the requested save grid for some arms and on every solver step for others of the same structure.** Reported 2026-09-26 by the second agent trial, not reproduced here: a one-state decay with a `PulseSource` and a transcript pool, varied by parameter value and by `tree_at`, returns the 21-point grid every time. In the trial, on Birtwistle 2007 with a `ClampEdge` at 45 /s and a transcript pool, the control and the EGF arms came back on the requested 2,881-point `save_dt` grid and every arm made by `with_params` or `with_handles` came back with 50,568–50,572 points; the scoring crashed on the mismatch. The arms that differed were the stiff ones, so the suspect is the solver-fallback re-run at the end of `run`, which drops the memoised plan. Fix: reproduce on the trial's composite (`outputs/agent-trial/erbb-compose/pipeline.py s2_tone rescore`), build the save grid from `t_span` and `save_dt` on every lane, and test that value-only variants return identical `ts`.
- [ ] **P1.35 — Nothing says that a model cannot hold a sustained input, so a "chronic" number is read off a decaying transient.** Found 2026-09-26 by the third agent trial on Qi 2013 (BIOMD0000000544). The receptor `species_107` has no producing reaction, drains through SOCS1-bound complexes into `species_106`, which `process_from_sbml` identifies and freezes as an inert sink, and there is no receptor synthesis in the model: under a standing interferon the receptor pool goes 12 → 5.8 at 24 h → 2.1 at 7 days and every "steady" nuclear STAT1 level is a point on that decay, still falling 2% a day after 30 days. The screen reports not-at-rest about the initial condition and nothing about this; an outside analysis had already published a "chronic, dosage-invariant" level from it. Fix: `screen_sbml` flags a species with no producer whose only product is a frozen sink as a pool the model consumes and never replaces, and `screen_process` takes `inputs={path: value}` to hold an input at a level and report monotonic drain of any conserved moiety. The primitive that would let such a model carry a tone is receptor turnover, `dR/dt = k_syn − k_deg·R` with `k_syn = k_deg·R₀`, a zero-order source on an imported species; `ClampEdge` is the wrong shape because it would also cancel the ligand-driven consumption that is real.

## P2 — cannot see what was built

  *Progress 2026-09-11.* `Composite.to_sbml()` (`hallsim.sbml_export`)
  writes a continuous composite as one SBML L3V2 document: store paths
  become species (amounts, one unit compartment), shared paths one species,
  model constants and compartments prefixed parameters, edges reactions and
  assignment rules from their declared symbolic forms, clock reconciliation
  compiled into the rates. Verified on a two-model, three-edge composite
  against libRoadRunner and COPASI (1e-7). Still refused by name: SBML
  events, parameter drivers and steps, DISCRETE and EVENT processes — the
  multi-hallmark composite waits on the events follow-up.
- [ ] **P2.1 — No wiring report.** Nothing lists, per store path, who writes it
  and who reads it. NF-κB being write-only was invisible until someone wrote a
  script.
- [ ] **P2.2 — Declared and live edges are indistinguishable.** A topology arrow
  carrying 0.0077 of its target's derivative looks exactly like one carrying
  1.85. `CouplingAuditor` could report the measured share.
- [ ] **P2.3 — No way to see inside an imported SBML model.** Species,
  reactions, rate laws as readable infix, and the stoichiometry matrix (now
  extractable via `proc.stoichiometry()`) are all available and none are
  surfaced. Reading the XML is not an answer.

- [ ] **P2.7 — The `ValidationReport` is computed on every construction and
  thrown away, including the interaction graph P2.1 is asking for.** Found
  2026-08-31 (external systems review). `Composite.__init__` builds a full
  `ValidationReport` including `interaction_graph` (`composite.py:407`,
  `validation.py:849-855`), then either raises or `log.warning`s its string
  form. `Composite` is an `eqx.Module` with exactly three fields (`processes,
  topology, initial`), so there is nowhere to put it and nothing attaches it.
  Consequences: there is no programmatic way to ask a constructed composite what
  its validator said (you must re-run
  `CompositeValidator().validate(comp.processes, comp.topology)` — a second full
  pass); no way to ask whether validation ran at all or with which subsystems
  enabled, since `semantic_validation` is a constructor argument leaving no trace
  on the object; and the interaction graph is rebuilt and discarded every time.
  *Fix:* add `report: ValidationReport | None = eqx.field(static=True,
  default=None)` to `Composite` and populate it — static, so it stays off the
  traced pytree. **P2.1 and P2.2 then become a formatting exercise over data
  already in hand rather than new analysis.** ~4 hours.
  Same seam as P0.31's second half: which declared writers actually contributed
  on the first trace is known at trace time and currently discarded. Recording
  it per store path is what turns "a declared EVOLVED port silently frozen" into
  something visible, and it is the same report.

- [ ] **P2.10 — Fitting a parameter to a trajectory has no visible path, so an
  agent concluded the framework cannot fit.** Filed 2026-09-10. The cross-engine
  rebuild report (P1.17) states that "hallsim has none of these; calibration
  currently means hand-rolled JAX loops" and demonstrates a k1 recovery on
  Proctor 2007 in COPASI instead — about ten lines of basico. The capability
  exists here and is not findable: `Calibrator` takes any traceable loss and
  recovers the same k1 (0.005 → 0.01199 against a true 0.012, 60 steps, 20 s,
  `scratch/2026-09-10-fit-path/k1_recovery.py`, 52 lines of which ~25 are the
  user's), but nothing points a user at it. `docs/calibration.md` opens its
  API section with `CalibrationProblem`, which demands reporters, conditions,
  arm pairs and a gene-expression dataset, and names the 1000-line
  `multi_hallmark_calibrate.py` as "the runnable end-to-end example"; the
  README's only fit command is `simulate multi-hallmark calibrate`, welded to
  one demo; direct `Calibrator` use appears in one demo and the unit tests,
  and a trajectory target — the commonest fitting task there is — has no
  example anywhere. By the standing criterion this is the framework's fault:
  a user who cannot find the path hand-rolls around it or reaches for another
  tool, and the report did the second. The stop-rule comparison is not
  unfavourable on substance (25 lines and 20 s against 10 lines) and entirely
  unfavourable on discoverability.
  *Fix:* a trajectory-target problem — `CalibrationProblem` accepting a time
  series per store path in place of gene-expression fold changes, or a
  sibling class — plus a `simulate fit <composite> --param NAME --target
  file.csv` command that is what the README quotes, and a ten-line example in
  `docs/calibration.md` ahead of the gene-expression layer. The
  `--fit PARAM` option added to `simulate multi-hallmark calibrate` today
  is the same instinct one level down: the identifiability probe was a
  scratch script until it was a flag.

## P3 — capability gaps

- [ ] **P3.136 — `find-models` requires `--species`, so there is no way to ask which deposits are about a subject.** Found 2026-12-20 by two round-6 entries, which both wanted "which deposits carry epigenetic content" and "which carry a telomere species" and could ask neither. Confirmed: the option is `required=True`. This is the same literature-versus-artefacts split `find-papers` had before `--neighbours`, in the other direction — the search finds a quantity by the role it plays in a rate law, which is the right default for attaching an edge, and offers nothing for the prior question of what exists at all. The workaround both entries used was `supply reactions` on candidate deposits one at a time, four calls to learn that one deposit held no telomere species and another held five, and the shipped census cannot close the gap because it carries counts and no species-name column (the existing trap note). *Fix:* make `--species` optional and let a bare query match name, `about`, curator note and GO terms, the way `find-papers` lists every paper reached; a species-name column in the census regeneration would make it answerable offline.

- [ ] **P3.137 — `single_process_composite` takes no starting state, so screening a deposit from a measured state means rebuilding the composite by hand.** Found 2026-12-20 by a round-6 entry; the signature is `(process, name=None)`. The intake protocol says to screen each constituent on its own before composing, and the one thing an entrant most often needs to screen from is not the deposit's published initial condition but an equilibrated or experimentally measured state — which is the same protocol's "not at rest" finding telling them to. The helper that exists for solo screening cannot express it. *Fix:* a `start` argument forwarded to the composite, matching the name `Scheduler.run` already uses.

- [ ] **P3.138 — Four sibling APIs disagree on names and shapes for the same ideas.** Collected 2026-12-20 from three round-6 entries, each verified here. (a) `Scheduler.run` takes `save_dt`; `numerical_check` takes `n_save` for the same quantity. (b) `SweepResult` has `.path(key)`; `SchedulerResult` has only `.get` and `.ok`, so the two result types a user moves between address a trajectory differently. (c) `GainEdge` takes no `name=`, though `process_from_sbml` does, so one process in a composite is named by its dict key and the other by its constructor. (d) `numerical_check`'s `sched_kwargs` reach `Scheduler(...)` through `_screen_one`, so `macro_dt` — the one argument the architecture notes tell everybody to set — raises `TypeError: Scheduler.__init__() got an unexpected keyword argument 'macro_dt'`, because it belongs to `run` and the pass-through goes to the constructor. Individually each is a five-minute annoyance; together they are the measured cost of the framework's own ease-of-use claim, and (d) in particular fails on the argument most likely to be passed. *Fix:* one name per idea, `path` on the shared result protocol, and a pass-through that splits constructor arguments from run arguments rather than sending both to one.

- [ ] **P3.21 — The composite's flat right-hand side costs twice what the
  same field costs as one generated function.** Measured 2026-09-11 against
  jaxkineticmodel on DallePezze with the step counts equal (1 142 at
  ``rtol=1e-10, atol=1e-12``, Kvaerno5 with the Scheduler's Newton): 125 ms
  per 14-day solve through the Scheduler, 68 ms for the identical field
  exported as one CSE'd JAX function, 61 ms for jaxkineticmodel. The
  Scheduler already integrates only the EVOLVED and EXCLUSIVE paths of a
  group (`_ReducedRHS` over `evolved_indices`); a first reading of this
  entry blamed the algebraic slots, and that was a hand-built diffrax call
  on the full flat vector, not the Scheduler. What the factor of two is:
  the flat RHS spends 960 of its 1 577 jaxpr equations on ``slice``/
  ``squeeze`` pairs from element reads of ``y``, ``w`` and ``c``, evaluates
  the model program twice per derivative (assignments, then rates, so that
  a driven boundary input can override its rule between them), and re-runs
  the 14 assignment rules inside every RHS call because the derivative
  reads them. jaxkineticmodel's RHS is 296 equations for the same
  arithmetic. *Fix:* unpack the state vector once in the generated program;
  evaluate it once per derivative with the driver override applied to
  ``w`` before the call; and let the composite pass assigned values to the
  member instead of recomputing them per call where the member's own
  program already has them.

  **Measured like for like 2026-09-11** (`scripts/bench_field.py`;
  `docs/benchmarks.md` §8). The "one generated function" above was the
  `symbolic_field` export, which holds DallePezze's irradiation pulse on for
  ever (P1.29) — a different, harder problem, so the factor of two was never
  the same field. Same solver stack, same 663 steps: the member's program
  called bare 103 ms, the composite's flat RHS 115.5 ms, the flat RHS
  without its assignment pass 78.2 ms, `Scheduler.run` 117.2 ms. The
  assignment pass — every member's whole program re-run before each
  derivative to fill ASSIGNED slots the derivative never reads — was 32 %
  of the solve and 43 % of the compile. **Fixed 2026-09-11 for that item:**
  `build_rhs` keeps an assignment only when a derivative in the loop reads
  it, found by tracing each derivative once on an abstract state; the saved
  trajectory still gets every assigned value through `materialize_assigned`,
  and an undeclared assigned port is now rejected at build. DallePezze
  through the Scheduler: 117.2 → 80.2 ms at 1e-10/1e-12, 20.3 → 14.1 ms at
  defaults, cold 5.1 → 2.9 s, results identical to 6e-15. What remains open
  is per-call cost: the composite's form costs 4× the standalone generated
  function at batch 256 (65 µs against 15 µs; 610 jaxpr equations against
  204) — element reads of `y`, `w`, `c` and a dense stoichiometry product
  the generated form folds into its expressions — bounded in the solve by
  the implicit step's share of RHS work.

  **Second item fixed the same night.** The program's ``dy`` was
  ``N @ stack(velocities)``: a dense species × reaction product per call,
  a scaling bug for a model with hundreds of reactions. The program now
  emits one expression per species — the velocities that touch it with
  their coefficients, plus its rate rule — and the product is gone.
  DallePezze, `scripts/bench_field.py`: batched call 72 → 31 µs for the
  bare program and 65 → 39 µs for the composite's form (the standalone
  floor is 16); through the Scheduler 80.2 → 58.6 ms at 1e-10/1e-12 and
  14.1 → 10.1 ms at defaults. Summation order changed, so results move at
  rounding level (1e-9 at day 14 at the tight tolerance, 672 steps against
  663); all 327 SBML-facing unit tests pass. Over the night, DallePezze
  through the Scheduler went 117 → 59 ms at matched tolerance and
  20 → 10 ms at defaults, compile 5.1 → 3.0 s. What is left is the element
  reads and the port view's gather-slice-restack: 2.4× the standalone
  floor per call, bounded in the solve. On the multi-hallmark composite the two changes
  together measured 2.65× on the Scheduler's default lane in an
  interleaved A/B against 98c3665 (`docs/benchmarks.md` §7).

- [ ] **P3.23 — A reaction-level sample is seconds of serial event loop.** Measured 2026-09-12 on the multi-hallmark composite with Proctor 2007 at reaction level (`demos/hallmark_levers.py`, 11-core M3 Pro): 3.0 s for one cell, 4.7 s for two, 5.8 s for four, 8.9 s for eight; ~6.9×10⁵ reaction events per cell over the 15-day run, ~4 µs an iteration. Direct SSA pays one loop iteration per event and, batched, evaluates every cell per iteration and runs each window to the slowest cell, so on the vectorised lane a population costs ~3 s + 0.7 s per cell and the lever page shows a stale mean field for that long after every pull; the growth with cell count is what (1) below removed, the per-chain floor is what remains. *What does not help here — measured before proposing it:* tau-leaping. At Proctor's settled operating point (ROS 14, day 3 of an exact run) the free E1 and E2 pools sit at 1 molecule, MisP at 4 and every MisP–ubiquitin conjugate at 0–4, so the Cao–Gillespie–Petzold step selection (ε 0.03 or 0.1, critical threshold 3 or 10 firings) allows a leap of 7–8 s that absorbs 0.5–0.8 events, while 57–68 % of all events are on the critical set and would be simulated exactly anyway. The model is small-number by construction — that is why it is stochastic — and leaping is for pools in the thousands. An earlier version of this entry proposed it as a hundredfold saving; it is not one. *What does help:* (1) **landed 2026-09-12** — independent members on host threads instead of one vectorised loop, as `Scheduler(batch_mode="auto"|"vectorized"|"threaded")` with `max_batch_workers`; `auto` takes the threaded lane for a batch carrying a stochastic process and leaves every other batch vectorised, and a traced call is always vectorised since threads are Python. It went in the Scheduler's batched lane rather than a demo-side pool, as this entry asked. On the 80-core host the lane is flat where the vectorised one is linear — 4 cells 11.9 s, 8 cells 12.2 s, 16 cells 12.1 s, 32 cells 12.8 s, against 18.7 / 28.9 / 39.1 / 58.1 s vectorised, with a single chain at 10.1 s — so 32 cells cost 1.27 chains rather than 5.8; 2.16x through `Scheduler.run` at 8 cells, and `demos/hallmark_levers.py` raised its default from 4 cells to 16. The lanes agree to 2.6e-17 of peak with every Gillespie count identical (only `p07/ROS` moves, and it is the continuous ROS drive). This caps at `ceil(cells / cores)` chains on a host with fewer cores than cells, and does nothing for the per-chain cost, which is (2). Earlier Mac figures: four one-cell loops on four threads 4.4 s against 6.9 s batched and 17.4 s sequential, eight on eight threads 5.5 s against 8.9 s. The shard_map and pmap attempts remain broken on this stack (P0.70); see `docs/benchmarks.md` section 6. (2) The per-iteration cost, measured through the Scheduler on one cell over 15 days (2026-09-12): 6.5 µs an event with the generated propensities; 2.3 µs with the propensity call replaced by a constant vector, so the evaluation is about two thirds of the iteration and the loop's own work (two draws, the categorical pick over 94 channels, the stoichiometry column, the save bookkeeping) the rest. A prototype that evaluates the 84 monomial laws as one 94×38 exponent-matrix product (exact to 4×10⁻¹⁶ against the generated laws, the nine x(x−1)/2 dimerisations and the driven synthesis coefficient handled) ran at 9.4 µs — slower: XLA fuses the generated scalar expressions well and the dense elementwise product is more work, not less. What is left inside the evaluation was measured 2026-09-12 and is not the lever either: in isolation the whole propensity call costs 0.27 µs against the 13 µs event it sits inside, of which `_constants(t)` is 26% and the species stack 0.6% — the stack is built once at trace time, not per event. Two dynamics-preserving swaps through the real loop, an inverse-CDF in place of `jax.random.choice` and one fused validity reduction in place of two, came to +3.9% and +3.3% against a 5% control arm, so neither is separable from noise. Branching the save-grid write was 3.8-4.0% slower and is in `docs/benchmarks.md` under rejected. Attribution by removal is unreliable here (the arms sum to 171%); the note there says how to measure it. (3) A slow-scale reduction of the ubiquitin charging cycle (partial equilibrium, Cao–Gillespie–Petzold 2005), which removes the E1/E2 firings — 52 % of one cell-day from the published initial state — rather than leaping over them; model-specific, and the same facility P3.5 asks for.
- [ ] **P3.1 — Severity cannot be a state.** A hallmark dial is a constant set
  before the run, so aging is imposed as an initial condition. For an attractor
  to change, severity must evolve — a depleting repair capacity, a ratchet.
  This is the prerequisite for any bifurcation claim.
- [ ] **P3.2 — No real-eigenvalue continuation.** *Second instance,
  2026-08-24: the outside fibroblast model ran a "bifurcation" scan over
  irradiation dose and produced `bifurcation_dose.png`. Dose enters only inside
  a pulse window there, so after the pulse the vector field is dose-independent
  and no transition can exist — the figure is a monotonic response curve
  labelled as a bifurcation diagram. Both the missing fold scan and the absence
  of any check that a scanned parameter still appears in the RHS after the scan
  window.* `hopf_scan` finds oscillation
  onsets and returns `[]` on a textbook transcritical. Fold and transcritical
  crossings — bistability, invasion thresholds, senescence commitment — are the
  transitions this domain actually has.
- [ ] **P3.3 — No `resilience_scan`.** Recovery rate, AR(1) and variance versus
  age is a 60-line hand-rolled script for the repo's own headline claim.
- [ ] **P3.4 — No partial equilibration.** `steady_state` is all-or-nothing;
  a composite mixing fixed-point states with ratchet states has no whole-system
  fixed point.
- [ ] **P3.5 — No quasi-steady-state / DAE facility.**
- [ ] **P3.6 — No stochastic support.** Batched `y0` pushes a distribution
  through one deterministic flow onto one attractor; that is not a population.
  Scoped 2026-09-06 in `docs/design-stochastic-lane.md`: the propensity vector
  and stoichiometry are already generated for every SBML import and discarded,
  the Scheduler already routes per-group steppers, and the only structural gap
  is that no PRNG reaches the solve path. Design is an SSA `GroupIntegrator`,
  not a fourth `ProcessKind`. Measured on Hui 2016 (a Gillespie deposit, P0.57):
  6.25e5 events/s at 256 cells on CPU, against 4.67e6 jumps/cell for a 14-day
  window — the composite's own horizon costs ~32 min. Tau-leaping buys 3.4×
  and no more, because 24 of 62 species never exceed 10 molecules. Confirmed
  again 2026-09-10 on Proctor 2007 itself, the composite's own proteostasis
  constituent: COPASI's direct method over three replicates ends at 4, 5 and 3
  AggP molecules against a deterministic 3.94 — a model whose aggregate counts
  are single digits, run as an ODE here. Proctor's lineage was written for
  Gillespie simulation, which is the same class of silent mechanism deletion
  as P0.57.
- [~] **P3.7 — No batched parameter sweeps.** Severity varies the pytree, not
  the state, so a sweep is a Python loop.
  **Re-scoped 2026-08-30 — this is a convenience, not a blocker, and the
  headline cost was a modelling error.** The "~3.6 s rebuild+recompile per
  perturbation, ~2.5 h across 2,500 CRISPRi arms" figure was measured with
  P0.24 live *and* with the swept dimension encoded in the **topology** (a
  `ClampEdge` wired to the knocked-down gene). Topology is static, so each arm
  was a new treedef. Encode the arm as data instead — one clamp over the whole
  panel with traced `(N,)` strength and setpoint vectors, zero except at the
  perturbed gene — and the topology is identical across arms. Measured
  (`scratch/2026-08-30_vcc-perturbation-axis/`), 16 arms, CPU: **0 recompiles
  after the first arm**, and `vmap` over arms warm at **2.1 ms/arm (N=200)** and
  **7.8 ms/arm (N=1,000)**. A 300-arm sweep projects to 0.6 s + 4 s compile at
  N=200 and 2.3 s + 20 s compile at N=1,000. `vmap` over a traced parameter
  already does the job; a `param_batch` argument would only spare the user
  writing it.
  *What is actually missing is guidance:* nothing in the docs says that a
  dimension varied across runs belongs in a traced array rather than the
  topology, and the natural way to write a perturbation puts it in the topology.
  That is the defect worth fixing here.
- [ ] **P3.8 — No observable layer.** Nothing carries assay, unit, normaliser
  or transducer, so a millivolt is compared to a ratiometric dye reading.
- [ ] **P3.9 — No uncertainty.** Outputs are lines; a lab needs bands. Options,
  costs and gains ranked in
  [roadmap.md](roadmap.md#uncertainty-options-and-costs). Two blockers
  named there are defects in their own right: the loss is not a log density
  (`gaussian_nll` means over entries and drops the ½, `data_loss` means over
  arms, `prior_weight` is a free multiplier), so any reported width is scaled by
  an unknown factor; and the identifiability report's covariance omits the
  prior precision, so `std_decades` is what the data alone say and is wider
  than the MAP's spread wherever a prior holds. Its noise scale is real since
  2026-12-22: declared through `sigma`, or estimated from the residuals where
  they leave degrees of freedom.
- [~] **P3.10 — Dense Jacobians are materialised where the topology already
  declares sparsity — in `steady_state` *and* in stiffness analysis.**
  **Newton half fixed 2026-09-11:** `steady_state` forms every Jacobian
  through `hallsim.structure.compressed_jacobian`, in as many forward
  passes as the residual's sparsity pattern has colours — the pattern read
  off each process's declared symbolic form, dense only on an undeclared
  process's own block, and checked once against the composite's own
  derivative before it is trusted. A ring of 960 declared leaky integrals
  has two colours: the compiled Jacobian takes 0.25 ms against `jacfwd`'s
  4.0 ms, and the compiled Newton solve 7.1 ms against 11.4 ms with a dense
  pattern. What remains of that is the dense LU in `jnp.linalg.solve`, the
  half still open; `bifurcation.py`'s Newton and the sub-512 path in
  `stiffness.py` still call `jacfwd`. The `conservation_laws` cost below is
  gone for a declared composite — exact from `N`, no sampled Jacobians, no
  SVD (P1.9). Original entry:
  **Second code path confirmed 2026-08-29.** `stiffness.py`'s `jacfwd` builds a
  dense N x N Jacobian, so a 10,001-state composite dies in `analyze_groups`
  with `RESOURCE_EXHAUSTED` (763 MiB allocation, 7.8 GB peak) on a 15 GB card —
  at 381.7 s before the graph shrank and 145.9 s after, i.e. the shrink bought
  time, not headroom. This is now **the** blocker at 10k: N=100 and N=1,000 run
  end to end including gradients, N=10,000 does not. Sparsity is derivable from
  the topology dict, and a matrix-free Jacobian-vector product needs no matrix at
  all. **Stiffness half fixed 2026-08-31:** `stiffness.py` routes anything wider
  than `DENSE_JACOBIAN_MAX_DIM = 512` to `_extremal_eigenvalues`, an Arnoldi
  iteration over JVPs (`scipy.sparse.linalg.LinearOperator` + `eigs`), which
  analyses 10,001 states in 281 s where the dense path exhausted the card. So
  `analyze_groups` is no longer the 10k blocker and the "**the** blocker at 10k"
  claim below is superseded; the `steady_state` half is untouched —
  `steady_state.py:261, 273, 343, 374, 492, 514` still build dense `jacfwd`
  Jacobians, and neither reduction below exists. Original entry, on `steady_state`: ✓ External project, 2026-08-28: a
  910-node linear signalling composite × 300 clamp conditions was intractable
  under `steady_state` (damped Newton + `jacfwd`) on CPU, and was finished only
  by replacing the inner solve with a hand-written linear solve — validated
  bit-exact against `steady_state` (max diff 0.0) on a 40-node subgraph, then
  vmapped over 300 conditions in ~8 s. Two independent reductions are missing,
  and neither costs the nonlinear general case:
  - ~~**Linear fast path.** For an affine RHS, Newton converges in one step and
    the Jacobian is constant, yet it is re-derived per condition and
    iterated.~~ **Withdrawn 2026-09-01: the premise was wrong.**
    `lax.while_loop` traces its body once regardless of iteration count, and
    on an affine residual the loop exits after *one* iteration because a
    single Newton step lands the residual at exactly 0. The general path
    already reduces here. A `is_affine` detector built to exploit it measured
    **3.5 s of a 7.0 s solve at n=240** — every `jax.jvp` re-traces the
    composite RHS — so it cost more than it saved and was reverted.
  - **Sparse Jacobian.** `jacfwd` materialises a dense Jacobian — *n* forward
    passes then a dense factorisation — for a topology whose coupling graph is
    sparse and already known from the topology dict. Sparsity is derivable from
    wiring, not something the user should have to supply.
  - **The cost is in `conservation_laws`, not the Newton solve.** Measured
    2026-09-01, ring of *n* degrading nodes, CPU: `conservation_laws` is
    **12.0 s at n=240** against 7.0 s for everything else in `steady_state`
    put together, and 87% of that is `infer_conservation_laws` — eight sampled
    dense Jacobians plus an SVD of the *n*×8*n* stack. At 910 nodes that is
    ~7,280 forward passes per composite, ×300 clamp conditions. The
    hand-rolled `jnp.linalg.solve` won partly by skipping this entirely.
    *Fixed 2026-09-01 for the law-free case:* a law is kept only when
    `|L·J| ≤ rtol·|J|`, and a unit candidate has `|L·J|_max ≥ σ_min/√n`, so a
    large enough `σ_min` fails every candidate at once — checked on the
    Jacobian the verification already needs, making the guard free. A ring of
    degrading nodes (no moieties, full-rank Jacobian) goes **5.59 s → 0.84 s
    at n=120, 6.7×**; a moiety chain is unchanged (2.97 s → 2.99 s) and still
    finds all 60 laws, since the test is one-directional — a small `σ_min` may
    be a slow mode, which is exactly what the sampling exists to tell apart.
    Composites that *do* have laws still pay nine Jacobians; the exact route
    (declared stoichiometry, one Jacobian) is P1.9.
  *Rule this is an instance of: generality must never be overhead; it must
  reduce for the trivial case.* Until the sparse Jacobian lands, the framework
  still loses a large-but-easy problem to fifteen lines of `jnp.linalg.solve`.
- [ ] **P3.11 — Port semantics cannot be declared per Process, only per port,
  so generated composites switch validation off.** ✓ Same project: 910
  programmatically generated ports, each semantically identical (a protein
  activity, dimensionless), could not be annotated one at a time, so
  `semantic_validation=False` was set for the whole composite — losing unit and
  ontology checking on the *hand-written* processes too, which is where it pays.
  The validation layer assumes annotation is cheap because it was written for
  hand-assembled composites; it becomes all-or-nothing the moment ports are
  generated. Needed: a Process-level declaration (one port class inherited by
  every port it emits) and a per-process, rather than per-composite, opt-out.
  **Measured correction, 2026-08-29 — port count is not the driver, and the
  wholesale switch-off was broader than the problem required.** `Composite()`
  with validation on costs 2.28 / 2.85 / 4.82 s at 100 / 1,000 / 10,000 ports:
  ports are cheap. The cost is `nx.simple_cycles` at `validation.py:569`, which
  enumerates every simple cycle and emits one WARNING each. Cycle count is
  exponential in coupling density and `GraphAnalyzer`'s nodes are *processes*,
  not ports — warnings are flat at 47 from N=100 to N=3,000 ports, and go
  47 → 15,661 as processes go 11 → 31; at 200 genes, 32 modules produced
  3,218,727 warning lines in 36.8 s. Two consequences. Capping the output is not
  the fix — the enumeration is the cost; strongly-connected components answer
  "where is the feedback" in O(V+E) and report a mutually-coupled block instead
  of every loop through it, which is the more useful answer for a composite
  whose feedback is the point. And `composite.py:274` forwards a dict to
  `CompositeValidator(**kwargs)`, so `semantic_validation={"check_graph": False}`
  already drops just the exploding checker and keeps units, ontology and
  redundancy — the checks that are the actual argument against hand-rolling.
  *Cost fixed 2026-08-29:* `validation.py` now reports one warning per
  non-trivial strongly-connected component instead of one per simple cycle.
  A/B on one graph (200 genes, M modules, circulant): 196 / 25,860 / >=500,000
  cycles at M = 8 / 16 / 24 against 1 SCC throughout, 2.06 s -> 0.4 ms. Naming
  the mutually-coupled block once is also the more useful report. **The
  annotation-granularity half of this entry is still open** — there is still no
  per-Process port declaration and no per-process opt-out.

- [~] **P3.13 — P3.12 flattened the per-*port* slope; the per-*process* slope is
  still there, unmeasured, and superlinear in compile.**
  *Scatter fusion landed 2026-09-01: 23 -> 15 eqns/process, compile 1.8x. The
  slope is still linear in process count — see the end of this entry.* Found 2026-08-31
  (external systems review). P3.12's result — jaxpr "871 equations at N=300,
  3,000 and 10,000 alike" — is flatness in *port count within one process*, and
  it reproduces. The composition axis, **process count**, which is the
  framework's whole reason to exist, is linear in jaxpr and superlinear in
  compile, and was not measured anywhere in this file or in `diary.md`.
  Identical mathematics (a ring of N first-order decays with nearest-neighbour
  coupling) spelled two ways — N single-port processes vs one process with an
  N-wide block port. CPU, `HALLSIM_COMPILATION_CACHE_DIR=off`:

  ```
  N     spelling      Composite()  build_rhs  RHS trace   jaxpr eqns   jit compile
  100   N processes   0.305 s      8.5 ms     155 ms       2,701        0.67 s
  100   1 block port  0.001 s      0.5 ms       5 ms           24        0.03 s
  400   N processes   0.148 s     31.9 ms     682 ms      10,801        4.01 s
  400   1 block port  0.003 s      1.3 ms      11 ms           24        0.04 s
  800   N processes   0.298 s     64.9 ms   1,339 ms      21,601       11.66 s
  800   1 block port  0.005 s      2.5 ms      20 ms           24        0.04 s
  1600  N processes   0.600 s    131.9 ms   3,131 ms      43,201       38.33 s
  1600  1 block port  0.014 s      4.9 ms      39 ms           24        0.04 s
  ```

  jaxpr is exactly **27 equations per process** (`27N + 1`), flat at 24 for the
  block. Compile grows as roughly **N^1.7** (100→400 is 6.0× for 4× N; 800→1600
  is 3.3× for 2× N) — **38 s to compile a single RHS evaluation at N=1600**,
  before any solve, ~1000× the block spelling and widening.
  *Where the 27 come from* (measured per-process primitive counts): `4
  convert_element_type, 4 mul, 3 broadcast_in_dim, 3 add, 2 device_put, 2 lt,
  2 select_n, 2 slice, 2 squeeze, 1 gather`, plus the scatter. `slice` +
  `squeeze` are `_port_view` (`composite.py:243-252`) unpacking one gather into
  per-port scalars — P3.12 identified this as "the dict-of-scalars interface
  itself" but scoped it to ports; for a composite of scalar-ported processes it
  is also the per-process cost. `lt` + `select_n` + `add` + `device_put` are
  **one `.at[cols].add(vals)` scatter per process** (`composite.py:346`) plus its
  `np.concatenate` of static index/factor arrays at `composite.py:334-335`, done
  inside the traced `__call__`, per process, per trace.
  *Fix, available and cheap:* `_FlatRHS.__call__` (`composite.py:317-348`)
  already holds every process's `cols`/`facs` as static numpy. Concatenate all
  processes' index arrays **once at build time** and emit a **single** scatter
  over the concatenated contribution vector instead of N scatters. That collapses
  `lt`/`select_n`/`device_put`/scatter-`add` from 4N to 4 and hoists the two
  `np.concatenate` calls out of the traced body. Write semantics are unchanged —
  duplicate indices in one `.at[].add` still sum, which is EVOLVED's contract,
  as P3.12's own migration notes established. Estimated: removes ~10 of the 27
  eqns/process and, more importantly, N separate scatters from the XLA graph,
  the likeliest source of the N^1.7. 1-2 days including a bit-exactness test
  against the current path and a `jaxpr_eqns(N)` **slope** test alongside
  `test_block_port_rhs_is_flat_in_width`. The slope test is the important half:
  without it the next refactor re-introduces the per-process scatter unnoticed.
  *Not measured, wanted:* the same sweep with a full `Scheduler.run` compile
  rather than a bare RHS trace, and with reverse-mode. Both run well past a
  minute at N≥800; the RHS is the inner loop of both, so the N^1.7 is expected to
  carry through and be worse.

  **Scatter fusion landed 2026-09-01.** `_FlatRHS.__call__` now collects every
  process's contribution and emits **one** scatter over the concatenated index
  array; the two `np.concatenate` calls left the traced body. A/B under the
  same machine load, the old spelling monkeypatched back in (visible to
  `make_jaxpr` and a freshly-built `jit`, unlike the Scheduler's `filter_jit`
  core, which is keyed on treedef and silently returns the compiled fused
  version — a probe of mine was blind to exactly that before it was caught):

  ```
    N      scatter     trace     eqns   compile
  100  per-process    208ms     2301     0.68s
  100        fused    193ms     1509     0.36s
  200  per-process    483ms     4601     1.38s
  200        fused    248ms     3009     0.78s
  400  per-process    895ms     9201     2.62s
  400        fused    500ms     6009     1.47s
  400  1 block port     5ms       20     0.06s
  ```

  **23 -> 15 equations per process** (`15N + 9`), compile 1.8x faster at every
  N. Guarded by `test_per_process_cost_does_not_regress` (a *process*-count
  slope test, the axis nothing measured) and
  `test_fused_scatter_still_sums_duplicate_writes`.

  **Not bit-exact, and the residual matters less than the fact of it.** 27 of
  28 reference arrays match exactly, including two composites built
  specifically so many processes write the same columns. `mitochondrial` moves
  **9.095e-13 absolute / 7.450e-15 relative** — bounded, non-accumulating,
  1000x below the solver's `atol=1e-9`. Evaluated eagerly the RHS is
  bit-identical, so it is not accumulation order; it is XLA rounding the
  restructured graph differently (`vals * facs` now runs on one long vector
  instead of one per process, so vectorization and FMA contraction differ).
  Recorded rather than absorbed into the gate: the "bit-exact" claims elsewhere
  in this file are only worth something if the threshold is not moved when one
  fails.

  **Still open: the slope is linear, not flat.** 15 eqns/process is a smaller
  constant on the same axis. The residual is `gather`/`slice`/`squeeze` per
  process — the `dict[str, scalar]` interface, which is the same design
  question P3.12 answered on the port axis and has not been answered on the
  process axis. A block-ported process stays at 20 equations at any N, so for a
  generated network the answer is still "emit one process, not N" (review open
  question 2).

- [ ] **P3.14 — The module layering is acyclic by static import order and a
  14-module cycle by actual dependency; the base abstraction imports the
  optimizer.** Found 2026-08-31 (external systems review). Measured over the 40
  modules under `src/hallsim/`: **top-level imports are 57 edges with zero
  cycles** — the static layering is clean. Counting function-local imports it is
  **98 edges and one strongly-connected component of 14 modules**: `calibration,
  composite, coupling_wiring, hallmarks, models.hill_edge,
  models.running_integral, process, reporter_wiring, scheduler, steady_state,
  stiffness, store, units, validation`. Nineteen modules carry deferred
  `hallsim` imports specifically to break a cycle. The lazy imports make Python
  happy; they do not make the design acyclic, and none of it is visible in the
  import graph a reader sees at the top of a file — so a contract change in any
  of the 14 can require edits in the other 13.
  Sharpest instance, one line: **`process.py:354` — `Process.calibratable_params`
  does `from hallsim.calibration import CalibratableParam`.** The base
  abstraction of the framework imports the optimizer module to construct its
  return value. `process` has fan-in 20, the highest in the repo; `calibration`
  is the largest file (2,147 lines) and the most likely to change.
  *Fix:* move `CalibratableParam` (and `ParameterRef`'s pure-data half) into a
  leaf module — `hallsim/params.py`, or `process.py` itself, since that is where
  it is produced. Same for `composite.py:875` (`from hallsim.calibration import
  CalibratableParam`) and `composite.py:876` (`from hallsim.hallmarks import
  HALLMARK_REGISTRY`, a module-level mutable registry read from inside a
  `Composite` method — already overridable via `registry=`, so the default lookup
  could move to the caller). Half a day, and it shrinks the SCC materially.

- [ ] **P3.15 — Three modules build what an established tool already solved.**
  Found 2026-08-31 (external systems review), against the repo's own principle
  "if COPASI / Tellurium / AMICI solved a problem, borrow it".
  - **`bifurcation.py` (459 lines) — push hardest.** It hand-rolls Newton
    continuation, and its own docstring names the limitation that
    pseudo-arclength continuation exists to remove: *"a branch is followed only
    until it folds — tracing both arms of a hysteresis loop needs a multi-seed
    sweep."* That is the defining feature of AUTO-07p, MatCont, BifurcationKit
    and PyDSTool. **P3.2 ("no real-eigenvalue continuation") is a symptom of
    building rather than borrowing.** The autodiff-through-JAX argument is
    genuine for the *normal-form coefficients*; the continuation stepper itself
    is undifferentiated.
  - **`steady_state.conservation_laws` — borrow.** P1.9 already records that
    moieties are inferred numerically. Exact structural conservation from the
    stoichiometry matrix null space is what COPASI/libRoadRunner ship and what
    `Process.stoichiometry()` was added to enable; finish wiring it rather than
    improving the numerical inference.
  - **`identifiability.py` (270 lines) — borrow the method, keep the code.**
    P1.13's own note says `pinv(JᵀJ)` omits the prior precision and the noise
    scale. pyPESTO / dMod solved this; copying the formulation is cheaper than
    rediscovering it.
  *Justified builds, explicitly not on this list:* `xpp_import.py` (no library
  does this well), `_interp_uniform` (static shape is a hard `lax.scan`
  requirement and the docstring says so), `_ReducedRHS` (nothing off the shelf
  gives a group-restricted implicit solve), `_per_member` batching.

---

- [ ] **P3.16 — The main constructors are flat parameter walls, and three of
  the knobs silently select between three different execution paths.** Found
  2026-08-31 (external systems review); the only finding from that report with
  no entry until now. Measured on the current tree: `Scheduler.__init__` takes
  **27** parameters, `CalibrationProblem.__init__` 20, `Calibrator.__init__`
  19. Eight of the Scheduler's are the `adaptive_dt_*` cluster. The 2026-07-02
  internal review already flagged ~25 and asked for `AdaptiveDt(...)` /
  `Splitting(...)` value objects; the surface grew instead.
  The sharp half is not the count. `splitting`, `coupling_mode` and
  `adaptive_dt` are documented as independent knobs, but they *select the
  execution path*: `adaptive_dt=True` or a DISCRETE/EVENT process forces the
  eager loop, `debug=True` moves off the scan path (`scheduler.py:637`), and
  everything else takes the fast or scan path. So three tuning parameters
  choose between three implementations of "advance the composite" that do not
  agree with each other — P0.30 (`save_dt` means two things) and P0.23
  (interpolated coupling is frozen for non-adjacent groups) are both defects
  *of that selection*, not of the knobs.
  Against the stated goal — "the framework must be easy for AI agents to use"
  — a 27-slot flat constructor where three slots silently reroute the numerics
  is the wrong shape: nothing in the signature says those three interact, and
  nothing in `SchedulerResult` says which path ran.
  *Fix:* group the clusters into value objects, and put the resolved path,
  coupling mode and `save_dt` into `SchedulerResult.stats` so the selection is
  an observable fact rather than an inference. The `stats` half is worth doing
  first and independently — it is a few hours and it makes P0.30/P0.23-class
  divergences visible instead of silent.

- [ ] **P3.19 — A run cannot be placed under `pmap` or `shard_map`, so one
  loop per device — the multi-GPU shape and the CPU shape that beats one
  vmapped loop — is unreachable, and the cause is upstream.** Filed
  2026-09-10 while chasing P0.70. `Scheduler.run` inside `jax.shard_map` or
  `jax.pmap` over host devices raises "pytree does not match out_structure"
  from lineax's LU `ravel_vector`, reached through the implicit solver's
  Newton step in `_reduced_solve`; every width, horizon and warm-up tried
  fails the same way. Reproduced without hallsim: a bare `diffrax.Kvaerno5`
  with `optimistix.Newton` on Robertson runs under `vmap` and fails on the
  identical lineax line under `shard_map`. JAX 0.10.2, diffrax 0.7.2, lineax
  0.1.0, optimistix 0.1.0. So it is not the Scheduler's structure; any
  implicit diffrax solve is affected on this stack, and until it is fixed
  upstream or worked around, the only per-device parallelism available is
  worker processes (P0.70's fix).
  *Fix:* check newer lineax / diffrax releases against the bare
  reproduction, pin what passes, and add that reproduction as a
  `slow`-marked test so the stack cannot regress silently; failing an
  upstream fix, a `Scheduler` population entry point over worker processes
  is the route on every device count.

- [ ] **P3.27 — `single_process_composite` cannot build a model with no species.** Found 2026-09-20 by the census: Morris 2008 and 2009 (BIOMD0000000566, 567, protein aggregation fitted as rate rules on parameters) raise `ValueError: Need at least one array to stack` because the state vector is assembled from species only. A rate rule on a parameter is an integrated quantity; the composite should carry it as a state.
- [ ] **P3.28 — Constructs the importer declines, counted over BioModels.** After the 2026-09-21 re-screen, both branches: `delay` in MathML (10), delayed events (4), symbolic stoichiometry (3), `rateOf` (3), algebraic rules (3), and event triggers or assignments that reference a symbol the translator does not resolve (a handful). Forty-one deposits in all, down from 254: a species with no initial value and a time-varying compartment, which were the bulk of the gap, are translated. A parameter with no value is refused, as libRoadRunner refuses it, and counts as a deposit defect.
- [ ] **P3.31 — No variable-order implicit solver: a model that is very stiff at a tight tolerance is beyond the fixed-order ESDIRK ladder.** Found 2026-09-21 while closing P1.31. Eftimie 2017 (BIOMD0000000769/770, a logistic tumour saturating at 10⁹) solves on the ladder at rtol 1e-3 to libRoadRunner's peak within 0.4% and fails on every rung at rtol 1e-7, the screen's tight tolerance. After the 2026-09-21 re-screen nine deposits still do not finish the screen in 600 s — BIOMD0000000496/497 (Stanford 2013 yeast metabolism, 280 states), BIOMD0000000988, MODEL1001200000, MODEL1305010000 (which CVODE also refuses), MODEL1805150001, MODEL1812070002, MODEL2211070001, MODEL7519354389 — and Eftimie is a bounded reject. CVODE, a variable-order BDF, integrates most of these in milliseconds by dropping to low order on the stiff stretch. diffrax has no BDF; the options are a BDF written for diffrax, or a CVODE call behind a custom primitive with CVODES for the adjoint, and neither is small.
- [ ] **P3.32 — Four deposits still raise inside the importer.** After the 2026-09-21 fixes: MODEL1006230100 and MODEL1006230112 (Vinnakota 2010) and MODEL1908050003 (Benary 2015) raise `TypeError: Cannot convert complex to float` on a path other than the initial-value evaluation that P3.26 fixed, and MODEL2401110001 raises `Invalid NaN comparison` on a path other than function inlining. Each needs its traceback read; the census carries them as framework defects.
- [ ] **P3.33 — Most matched time courses still have no reader, and the gap is now classification rather than parsing.** *Partly closed 2026-09-25.* An RNA-seq counts reader exists: `read_counts_table` resolves an index of Entrez, Ensembl, symbol or accession identifiers through MyGene, sums counts per symbol, and converts to log2 CPM, so `GeneExpressionDataset.from_counts` feeds calibration unchanged. Verified end to end on GSE194123, where 39,376 Entrez rows resolved to 37,662 genes across nine samples and every SASP gene is present. Reclassifying the run lifts readable matched time courses only from 4,813 to 4,876, because `loader_of` sees a series' *supplementary file types* and NCBI's reprocessed counts are not among them. Measured over 120 of the 8,161 unreadable matched series: NCBI has reprocessed 18% overall, 35% of human and 3% of mouse, which extrapolates to about 1,500 more. Closing that needs a per-accession network check on survivors, roughly 8,000 requests, in the shape the `annotated` gate already uses. A MetaboLights reader landed the same day and closes the 433 assay files: `hallsim.metabolites` reads the assignment and ISA-Tab sample files through `metabolights-utils` and returns ChEBI-keyed contrasts, so `maf` joins the readable set and a metabolomics row now clears every gate. Verified on MTBLS1, MTBLS24 and MTBLS92. An mzTab reader landed the same day for PRIDE: `hallsim.proteins` reads the protein section through `pyteomics.mztab` and returns UniProt-keyed contrasts, verified on PXD060715. It is deliberately **not** in `READABLE`, because a tally of 281 PRIDE projects found only 6% deposit an mzTab (10% a MaxQuant `proteinGroups`, 7% a DIA-NN matrix, 9% identifications with no quantities, 60% a table of no fixed layout) and `_ebi_candidate` carries no file list, so no row says whether one exists. `ppx.find_project(acc).remote_files("*.mzTab")` answers it per accession, in the same network pass this entry already wants for NCBI's counts. The other proteomics formats belong to `directlfq`, which declares 46 of them and rolls up from ion level. Metabolomics Workbench closed the same day: `hallsim.metabolites.read_mwtab` parses mwTab with the repository's own `mwtab` package and resolves its PubChem, InChIKey and LIPID MAPS identifiers to ChEBI through UniChem, measuring 80% coverage on ST000001 against 44-53% for MetaboLights' deposited ChEBI annotation; `mwtab` is in `READABLE`. The remaining ~6,600 GEO series ship author-uploaded tables of no fixed layout, plus 2,024 ArrayExpress processed tables. Joined 2026-09-27, with loaders named and no reader: PEtab measurement tables (`petab`, 35 problems) and the tables a BioModels deposit ships beside its model (`table`). A PEtab table is absolute measurements per observable, condition and time, so its reader is a fold change between conditions at matched times, or against time zero, keyed by the model's own species ids.
- [ ] **P3.37 — Plate and well coordinates still read as arm labels.** Left open by P3.34's fix. A token like `P06` or `A11` recurs across samples, so the frequency rule keeps it and a plate-based study reads as hundreds of arms: GSE314310, a ligand-stimulation atlas, parses as 460. Nothing is gated on arm count so the funnel stands, but the perturbation labels on those rows are noise. A positional rule would close it: a token whose distinct values number about as many as the samples is an index whatever its frequency.
- [ ] **P3.40 — A deposit's loader is asserted from its modality where only its files can say.** Fixed for classification 2026-09-25, open for the file list itself. `loader_of` named a reader for ArrayExpress and PRIDE rows from `(source, modality, complete)`, because `_ebi_candidate` populates no file list. Measured over 80 matched ArrayExpress accessions: all ship an SDRF, 66% ship any data file, 34% ship none with their raw reads in ENA, and 8% have a counts-shaped name — the rest are per-sample raw arrays (764 `raw-data` text files, 378 `.cel`, plus `.idat`, `.gpr`, `.bam`, `.mtx`), which need RMA rather than a table read. Those rows now read `unchecked` and stay out of the readable count. The ArrayExpress and PRIDE file lists were fetched 2026-09-25, BioStudies for the one and the PRIDE API for the other: 115 of 1,314 matched ArrayExpress deposits ship a counts-shaped file and 2 of 263 PRIDE projects an mzTab, so on those two sources the item is closed. The same shape recurred on GEO with a file-type token in place of a modality: E-utilities lists a series' supplementary files as `TXT`, `CSV`, `XLSX`, `MTX`, never by name, so the counts-file rule could fire only on GEO's own `COUNTS` token and 51,453 matched RNA-seq series shipping an author table read `none`. *Closed 2026-09-26*: a sequencing series known only by tokens is `unchecked`, its names are fetched from the series' brief SOFT record (`geo_files`, throttled to NCBI's three requests a second), a counts-shaped name must also be a delimited table, and the regate selects what to fetch from a fresh pass rather than the stored row, which had kept an older rule's `pass` on 367 series. Over 57,589 matched RNA-seq series the names put 25,473 (44%) on the counts reader and the readable count from 30,200 to 55,186. What the rest ship is reader work under P3.33: 15,950 a `_RAW.tar` of per-sample files, 6,878 a table under a name that says nothing about counts (1,702 of them a differential-expression result), 5,285 a workbook only, 1,494 nothing beyond the reads in SRA.
- [ ] **P3.41 — The funnel counts deposits where the question is how much independent evidence exists.** Found 2026-09-25 while scoring aging clocks over OSDR brain studies. A repository lists one deposit per tissue, so one experiment arrives as several accessions over one set of organisms: OSD-563, OSD-564 and OSD-612 are the same ten RR-10 mice assayed as three brain regions, and OSD-561 and OSD-562 share 27 animals. Across eight studies, 136 samples came from 89 animals. Counting the deposits produced the only q < 0.05 in that analysis, from ten animals scored as thirty. `Design.n_subjects` and `_replicated` now count subjects where a deposit names them, and `shared_subjects` groups deposits that overlap — but the funnel itself still reports deposits, and `write_report` does not group them into experiments. Closing it means carrying subject identifiers through the row and reporting an experiment count beside the deposit count. ISA-Tab gives `Source Name`; GEO usually gives nothing, so the count is honest only where the repository states it.
- [ ] **P3.42 — Strain is not recorded, and two mouse studies on different backgrounds do not pool.** Found 2026-09-25. The census records organism only. Eight OSDR mouse-brain studies spanned four strains (BALB/c, C57BL/6J, C57BL/6NTac, B6129SF2/J) and between-study variance was 50-84% of total clock-score variance; restricting to one strain dropped I² to zero, so the heterogeneity was background and mission rather than biology. ISA-Tab carries `Characteristics[Strain]` and `Characteristics[Genotype]` and the reader already parses that frame; GEO rarely states it, which is itself worth recording as unknown rather than absent.
- [ ] **P3.38 — Crossing a study's declared factors makes every sample its own arm.** Found 2026-09-25 while reading MetaboLights sample files. `isa_design` labels an arm with the non-time factor values a sample declares, and MTBLS92 declares ten — BMI with 25 distinct values, Menopause, ER, Grade, Her2, N-stage, T-stage, Series, Timepoint, chemotherapy response — whose combination is unique for 419 of 447 samples. This is not the identifier case: `_drop_identifiers` prunes a token carried by one sample and here no token is, because each covariate value recurs. The study is observational and its patient covariates occupy the slot a designed experiment uses for arms, so no vocabulary distinguishes them. The rule that closes it is replication: an arm that holds one sample cannot be contrasted against anything, so factors should be added to a label only while every resulting group keeps at least two samples, cheapest factor first. Same shape as P3.37 and a candidate to fix once for both `parse_design` and `isa_design`. Nothing is gated on arm count, so the funnel stands and only the arm labels on such rows are noise.
- [ ] **P3.35 — The plan splits a small composite that a single implicit solve handles faster.** Measured in `docs/benchmarks.md` §7 (2026-09-11) and re-read 2026-09-22: the two-timescale chain at 72 states, a 64-state diffusion ring closed through an 8-state block relaxing at 10⁴, solves bare on Kvaerno5 in 47 ms and 139 steps, while the Scheduler's default lane at macro step 0.25 takes 108 ms at a relative error of 0.13, since 160 windows each restart two solvers and exchange state, and first-order Lie splitting across the loop sets the error. The same lane wins 2.6× at 264 states and 15× at 1,032, so the crossover lies between 72 and 264 states on this shape. The timescale clustering splits on rate ratio alone; it never asks whether the merged implicit solve is cheap, which a 72×72 factorisation is. The plan should estimate both costs, a merged implicit solve against the split at the chosen macro step, and take the merged fast path when the Jacobian is small enough that splitting only adds overhead; that is the stop rule's condition, a bare solve beating the framework, met on this shape.
- [ ] **P3.68 — Saving at chosen times costs 10× on a single adaptive solve, and the fast path always saves at chosen times.** Measured 2026-10-28 by the performance review on hoffmann2002 (24 species, one event, 596 steps): raw `diffeqsolve` with the unrolled Tsit5 runs 2.8 ms saving only `t1` and 25 ms saving any `SaveAt(ts)`, from 2 to 101 points; diffrax's own Tsit5 is 25 ms either way, and `SaveAt(steps=True)` 19 ms. The same under `RecursiveCheckpointAdjoint`, `ForwardMode` and `DirectAdjoint`, with PID or constant steps, with `step_ts`, and with XLA's CPU thunk runtime off; the optimised HLO has one `while` against two and 241 fusions against 225. The single-group fast path saves `ts` over the whole span, so the model with its events dropped runs slower on the fast path (18.6 ms) than split into ten event windows by the hybrid lane (6.0 ms); eleven saves as a `lax.scan` of ten window solves each saving `t1` take 2.81 ms. The cohort shape sees a small share (4.06 against 3.09 ms forward with `steps`). The mechanism inside diffrax's `ts` path was not found. *Fix:* find it first, with an XLA dump of the loop body. If it stays in diffrax, the fast path solves save window to save window in a scan carrying the solver and controller state, which is the hybrid lane's shape already; for an adaptive group that changes the step sequence (results moved by up to 8 tolerance units here).
- [ ] **P3.69 — A generated composite of a thousand processes runs 12× slower than the same equations vectorised by hand, because every process contributes a scalar right-hand side of its own.** Measured 2026-10-28 by the performance review on a chain of P single-port processes each reading its neighbour, Tsit5 with PID at the default tolerances, 77 steps every row, agreement 7e-11. At P = 1,000 the flat right-hand side is 14,008 equations and 358 µs per call against 20 equations and 11.5 µs for one vectorised expression; at P = 100, 1,408 against 20 and 52.7 against 6.9 µs. The Scheduler ran it in 494 ms against 1.75 ms hand-vectorised, and spent 58 s tracing and compiling against 0.4 s; the index-array reduced wrap and the unrolled stages at that width were two of the three factors and are P3.63 and P3.67, which bring it to about 21 ms. What remains is the per-process scalar call. *Fix:* in `build_rhs`, stack processes that share a class and static fields into one `vmap`ped `derivative` over their stacked parameter leaves, with port views taken as slices where the generated layout is contiguous (natural sort makes `x0…x999` one run). Estimated toward the hand-vectorised cost, not built; it touches every consumer of the per-process order (assignment ordering, unit factors, block ports). Also eager-only at that size: `Composite()` with semantic validation 0.52 s against 0.19 s without, `with_params` 18.5 ms per call (`split_param_address` sorts every process name per address), `evolved_indices` 1.0 ms on the multi-hallmark composite.
- [ ] **P3.70 — The `Calibrator` loop runs its update eagerly with three host syncs a step, defaults to forward mode whatever the parameter count, and `CalibrationProblem` cannot declare a per-member parameter.** Measured 2026-10-28 by the performance review on the cohort shape: `Calibrator.fit` costs 1.32 ms per step at 20 members against 0.80 ms for the same value-and-gradient in a jitted Adam loop (`float(loss)`, `optax.global_norm` and the plateau scale each sync), within noise at 2,000 members. Its default `mode="forward"` pushes one tangent per parameter: 10.2 ms per step against 3.2 ms reverse at 60 parameters, and a 2,000-member panel would be 6,000 tangents a step. `FitParam` is one scalar per process and nothing in `calibration.py` reads `member_params`, so the cohort fit that P3.60 and P3.61 were measured on cannot be written through `CalibrationProblem` at all; it was written on the low-level `Calibrator`. *Fix:* landed 2026-10-28 for the loop: one jitted step carries the loss and gradient, the update, the clamp and the gradient norm (one host sync a step, two fewer), and the default `mode` is picked by parameter count, forward up to `FORWARD_MODE_MAX_PARAMS` (10) and reverse above. Open: a `FitParam` over a member axis that `CalibrationProblem` declares through `with_member_params`.
- [ ] **P3.71 — The fast path's stiffness verdict is measured against `macro_dt`, a window it never solves.** Found 2026-10-28 by the performance review: `_build_plan` resolves the integrators at `macro_dt` before it knows the run is fast-path eligible, and the fast path then solves the whole span in one window. hoffmann2002 with its events dropped routes to Kvaerno5 at `macro_dt=100` and to Tsit5 at `macro_dt=10` for the same solve, 13.2 against 18.6 ms. The verdict should use the window the lane runs, which means `warm_up` must key the same window, or a warmed-up fit on the fast path would miss its verdict under the trace and fall to the implicit solver with a warning.
- [ ] **P3.43 — The path from a screened model to a scored contrast is walked by hand.** Recorded 2026-09-26 from the first agent trial, Birtwistle 2007 against its GEO cluster (`outputs/agent-trial/erbb-mapk/report.md`), in order of time cost after P0.114 and P0.115. (a) *Fixed 2026-09-26 for the silent part*: a platform whose identifiers do not resolve now raises from `load_gene_expression` naming the platform's columns instead of returning an empty frame; GSE24391's HuEx `gene_assignment` column and GSE84096's accession-only platform still need their parsers. (b) *Fixed 2026-09-26*: `time_course_concordance` (per-gene rank over time and pooled, optional lag) and `peak_concordance` (cross-arm rank of peaks) live in `gene_reporters`, and an undefined Spearman is NaN everywhere, never 0.0. (c) `geo_series_urls` answers 404 on a SuperSeries (GSE6786); the family SOFT names its sub-series. (d) The census knows each deposit's arms and times but emits no per-sample `(arm, time) → GSM` map, so `sample_groups` for `from_series_matrix` was four regexes; `dataset_census` should emit it. (e) *Fixed 2026-09-26 on the scorer side*: `compute_concordance` returns `predicted_change=False` with NaN scores when the model is silent on a contrast, so an inhibitor-alone arm on a model without basal signalling is out of scope rather than a row of mismatches; the mechanism that gives such a model basal tone is composition, a `ClampEdge` standing ligand with its setpoint calibrated on those arms, and the transcript that trails a kinase is `transcript_pool`, a leaky `RunningIntegral` on the activity with its time constant calibrated — both primitives existed and neither was findable for the purpose, which P3.44's wiring fix and the trial skill address. (f) The clock was inferred from a rate constant: the SBML declares no time unit, the importer assumed seconds, and nothing checked; `screen_sbml` should report a clock guess from the fastest first-order constant.
- [ ] **P3.44 — The reporter wiring sees almost none of an imported model.** Reported 2026-09-26 by the first agent trial on Birtwistle 2007: 34 of 120 species carry ontology, the assignment-rule observables (`norm_Erk_star`, `norm_Akt_star`) and the active species `ERKstar` carry none although `MEKstar` beside it is annotated, `tf_observables` returned only NRG1, a ligand the CollecTRI-derived factor set lists, and `recommend_reporters` returned nothing, so the regulon route was closed and the trial bridged by hand through eight immediate-early genes read against `norm_Erk_star`. Fix: propagate ontology through assignment rules and the SBML `name` ("ERK*"), and filter the factor set by GO DNA-binding transcription factor activity.
- [ ] **P3.45 — Attaching a piece to an imported model is three idioms, an unplaced clamp and an unscreened whole.** Recorded 2026-09-26 from the second agent trial. (a) `transcript_pool` returns a new Composite, `clamp_species` mutates the process and topology dicts in place, and a `HillEdge` is wired by hand after `with_param_input` adds a port that must be patched into a copied topology; one `Composite.attach(name, process, wiring)` returning a new Composite with `initial` carried, and the helpers expressed through it. (b) `place_clamp_rate` trusted `SBMLProcess.timescale = 1.0`, a default not a measurement, and placed a 22 ms clamp on a model whose fastest state is 27 ms; each arm went from under a second to 15–40 s. Set the timescale from the screen's `rest_tau` at import and refuse a clamp faster than the model's fastest state. (c) `screen_composite` screens members solo and never the assembled model at loose against tight tolerance; a `together=True` pass through the Scheduler. (d) `Calibrator` reports no identifiability: a basal setpoint moved the training loss by 0.005 and the fit "converged"; `CalibrationHistory` should carry the final Fisher diagonal per parameter, which `CalibrationProblem` already knows how to compute. (e) `SBMLProcess` names no inputs, so the published initial condition (10 nM EGF and 10 nM heregulin) is a stimulated state and a control needs the ligands zeroed by hand before equilibration; the importer should name the boundary and ligand species and the not-at-rest screen offer a rest state with inputs at zero. (f) A feedback attaches as a rate *multiplier*, `k_eff = k · (1 + f·H(m; K, n))`, or the edge must copy the constant's value into itself; a rate-scale primitive is missing. (g) `"parameters.<key>"` for a handle and bare `"kcat94"` for `with_param_input` are two spellings of one address.
- [ ] **P3.46 — Four reader gaps the third trial worked around by hand.** Recorded 2026-09-26. (a) GSE16253 and GSE17762 raise "none of 38,784 probes maps to a gene" although their platform table carries a `Gene Symbol` column with 11,546 symbols; reported, not reproduced, and the trial's `load_two_channel` joins `ID_REF` to that column and averages probes per symbol. **Root cause found and demonstrated 2026-09-29, and it is one line:** in `load_gene_expression` the expression table is read with `index_col=0` and no `dtype`, so a platform whose probe ids are all digits yields an `int64` index, while the platform four lines below is read `dtype=str`; `expr.index.intersection(probe_to_gene.keys())` is then empty by construction and the function raises, whatever the platform's annotation holds. Reproduced on two-row synthetic frames: `int64` against `str` gives `[]`, casting the index to `str` gives both probes. A hackathon entry hit it on GSE4090 and GSE129484 and recovered 239 probes by casting. This silently refuses every GEO platform with numeric probe ids, which is the older cDNA-array era, and the error message blames the platform's columns. **(a) fixed 2026-09-29**: the expression table now reads its first column with `converters={0: str}`, so both sides match on the text each file wrote — note that the obvious fix, casting the index afterwards, is wrong, because a column with any missing id is inferred `float64` and `astype(str)` yields `'1007.0'`, failing again and just as silently. Regression `tests/unit/test_gene_reporters.py::test_a_numeric_probe_id_still_joins_to_its_gene`, confirmed to raise the original `ValueError` with the fix reverted. (b)–(d) remain open. (b) A long-format counts deposit, one row per sample × gene with a single count column (GSE190125, 24.3 M rows), has no reader; detect the shape and pivot before converting. (c) `fetch_geo_counts` answered `None` for five of six Down-syndrome deposits; on `None` it should fall back to the series' own supplementary files through `geo_files`, which opened four of the five in nine lines. (d) `peak_concordance` returns NaN both when the rank is undefined and when the model makes one prediction for every arm (five cell types at one dose); the second is a scope statement, not a failure, and should be returned as one, the cross-arm analogue of the `scale=` flag.
- [ ] **P3.47 — Gene dosage cannot be expressed as a handle, and "the thing I dose" has three addresses.** Recorded 2026-09-26 from the third trial, whose whole subject was a 1.5× receptor. `ParameterMapping` writes parameters; the receptor in Qi 2013 is an evolved species with no synthesis, so its abundance is its initial amount and 1.5× had to be written into `y0` through `store_index()` in every script. **Settled 2026-09-27, and not the way this asked.** `Composite.with_initial({path: value_or_callable})` landed as the initial-state analogue of `with_params`; the callable form takes the path's resolved initial value, so a relative change no longer makes the caller resolve port defaults by hand. Later the same day `Composite.initial` became an ordinary value leaf, one `(n_vars,)` or `(batch, n_vars)` array, so a start set through `with_initial` is traced and batched like a parameter and the run-time start argument was removed from every entry point. The *handle* form asked for here is still not built, on one measurement: a dosage written as an initial amount washes out wherever the species turns over — on Kok 2020 a 1.5× receptor is worth 1.016× by 600 h against 1.500× held indefinitely by the same factor on `Receptor_production` — so a dosage belongs on a synthesis rate, which `ParameterMapping` already reaches. The receptor-turnover primitive this trial line also wanted is unnecessary for the same reason: the corpus ships it, as three ordinary SBML reactions. What remains open below is the address question and the mechanism neighbourhood. The address forms now in use for a dose are an SBML boundary constant (`qi.parameters.species_79`), an initial amount through `store_index()`, and a handle's `"parameters.<key>"`; one route should cover all three. Related: `supply mechanisms --model` queries only the model's own species, so a ligand's receptor that the model lacks (IFNAR for a type I interferon deposit) is two hops away and never offered; the neighbourhood should reach a named ligand's receptor even when the model does not contain it.

- [ ] **P3.50 — The dataset census emits the same accession twice with two disagreeing designs, and the export papers over it.** Recorded 2026-09-28. Two routes enumerate a GEO series — its curated DataSet and the series itself — and the mirror logic collapses neither, so 2,033 rows of the 60,931 arrive as duplicate accessions whose recovered designs disagree with each other. The shipped table is deduplicated in `scripts/export_census.py`, which keeps the row a reader would want (a named control first, then arms, then timepoints, then whether the design was recovered). That is an export-level workaround and it says so: the cause is in the census, where a single accession should be enumerated once and its two design sources reconciled — or, if both are worth keeping, the row should carry which route found it so a reader can choose, since `curated` distinguishes them and is not shipped. Until then any consumer reading the run's raw rows rather than the exported table sees both. Found by the architecture review of the export, which noted the same file already declares the workaround in prose.

- [ ] **P0.124 — A boundary species with an assignment rule is exposed as a writable parameter whose writes are discarded, so a handle aimed at it is silently inert.** Found and verified 2026-09-29 while building `supply reactions`. In DallePezze 2014, `Insulin`, `Amino_Acids` and `Irradiation` are boundary species, each set by an `assignmentRule`, and **none is a species *and* a parameter in the file** — libsbml confirms the deposit has no parameter of any of those names and no species/parameter name collision at all. The importer nonetheless exposes `process.parameters["Insulin"] == 1.0`. **Mechanism, verified:** the three land in the `w` vector — `_w_names` is exactly `('Amino_Acids', 'Insulin', 'Irradiation')` — because their assignment rules compute them, and they are absent from `_param_names`. But `parameters` carries **59** entries against `_param_names`'s 56, and the three extras are precisely these, each holding its initial value. So the importer seeds a same-named *shadow* into the parameter dict to make the species reachable at all, while the field reads the `w` slot the rule refills every step. Writing the shadow is therefore a no-op: moving `parameters["Insulin"]` from 1.0 to 0.5 changes the derivative of **zero** states, and `"Insulin"` is not in `ports_schema()` either, so there is no port to wire instead. One cause, two symptoms — the lost identifier and the dead knob are the same defect from either end.

  The live consequence is in the demo registry, where the ***Altered Intercellular Communication*** handle maps `param_name="parameters.Insulin"` — its intent is "Endocrine input to Akt falls". The name resolves, so nothing raises, the severity is differentiable, and the hallmark does nothing to the vector field. Its description says "Uncalibrated placeholder", which is a different and much milder claim than "does not apply". (Attributed to *Deregulated Nutrient Sensing* when first filed; that handle is separately sound once its rapamycin step is sampled.)

  **Measured 2026-09-29 with `handles.inert_handles` over the demo composite and `HALLMARK_REGISTRY`, sampling states along the untreated 14-day trajectory: 10 of 12 handles are live.** The insulin one above is the only *silent* failure — write lands, no derivative moves. *Stem Cell Exhaustion* is inert for a different and much better reason: none of its mappings names a process in this composite, so `apply` raises its own clear error ("Setting its severity would change nothing and every arm would run identically"), which is the loud behaviour this class should have. Three more are live but carry a **dead mapping limb** — `oxidative_stress.MDAMAGE_SA`, `energy.GLYCOL_SA` and `damage_repair.eta` name processes the composite does not contain, and `apply` skips a partial miss silently, so those handles move less than the registry claims. Four handles move exactly one state, which is worth knowing separately: a handle that reaches one state is a single-node tweak rather than the cross-model intervention a composite is for.

  *Two earlier counts from this same check were wrong and are recorded because the reasons generalise.* Evaluating `d/dt` at the initial state called four handles dead; sampling several **times** at that state cleared one (a driver whose step fires later); sampling states along the **trajectory** cleared two more, including `p07.parameters.k69` — a rate multiplying `p07/AggP` and `p07/MisP`, both exactly 0 at t=0, so scaling it moves nothing at the initial state *at any time* while plainly changing the answer once aggregates accumulate. "Does this handle matter" has no answer at a point, which is why `handle_effect` requires a window.

  Note what is **not** wrong, because it was misread once: driving a *downstream rate constant* is not a workaround for this. `Irradiation`'s rule is a 0/1/0 piecewise that encodes when an exposure happens, so it is a gate and the dose amplitude properly lives in `DNA_damaged_by_irradiation`; `multi_hallmark.py` rescales that constant by the exposure ratio when the window changes, which conserves the dose-time integral and is correct parameterisation. The defect is confined to *physical* boundary species — `Insulin` and `Amino_Acids` carry `chebi:CHEBI:5931` and `chebi:CHEBI:33709` — where the species value is itself the quantity someone wants to set or measure.

  **The capability is not missing — it is undiscoverable, and that is the defect.** `SBMLProcess.with_input_driver(input_name, input_port)` exists, checks `input_name in self._w_names`, and its docstring calls itself "the general port-coupling path for boundary inputs — the `w`-vector analogue of `with_param_input`", ending "a prescribed dose (pulse/ramp) is composed, not special-cased". **And `demos/models/multi_hallmark.py` already uses it correctly, two functions from the broken mapping.** It calls `drive_pulse(..., input_name="Irradiation", ...)`, which composes a `PulseSource` onto that boundary input through `with_input_driver`, and separately sets `DNA_damaged_by_irradiation` for the dose *amplitude*, rescaled by the exposure ratio so the dose-time integral survives a window change. That decomposition is right — the rule is a 0/1/0 gate carrying *when*, the rate carries *how much* — and the file's comment saying the input is "not a settable knob" is explaining why the magnitude goes to the rate, not claiming the input cannot be driven.

  So nothing here should be read as "the framework cannot express this", and nothing as "the demo worked around it". The narrow, real defect is that **the same module composes one boundary input properly and writes the other's shadow**, and the framework cannot tell it apart: the shadow is writable, writing it is silent, and nothing points at `with_input_driver`.

  *Fix, in two parts, both smaller than first filed.* (a) Immediately, and better than merely failing loudly: **a boundary species whose assignment rule is constant is a settable input, and the rule says which.** Read off the deposit — `Insulin` and `Amino_Acids` are `piecewise(1, time < -1, piecewise(1, time < 0, 1))`, returning 1 in every branch, while `Irradiation` is `piecewise(0, …, piecewise(1, time < 0.003472, 0))` and genuinely varies. So a constant-valued rule should collapse to a real settable constant the field reads, which makes the shadow the actual value and the handle live; a rule that varies is a protocol the caller must not silently override, and writing its shadow should raise. That split is not a judgement call, and it is not a coincidence either: the indicator varies *because* it encodes a protocol, and the physical inputs are constant *because* the experiment held them fixed. The weaker version of (a) — drop the shadow so `ParameterMapping` raises on an unknown name — is the fallback if constant-detection proves unreliable, and converts one silent wrong answer into a loud one. That will break the nutrient-sensing handle loudly, which is the point, and repointing it is a change to the demo's science rather than to the framework. (b) Make the `parameters` surface honest. `symbol_values()` documents it as "every SBML constant and boundary input at its current value — the `parameters` surface, **which is what the laws read**", and for a boundary input carrying a rule that is false: `boundary_rules()` substitutes the rule into every derivative that reads it, so the rule wins and the entry is never consulted. Either drop rule-carrying boundary inputs from `parameters` (a mapping then raises on an unknown name), or honour a write by treating it as a driver — which is what `with_input_driver` already does, since `boundary_rules()` skips any input in `_input_drivers`. Leaving the promise in the docstring while the value is ignored is the whole of this defect.

  **Why they are not ports — established by breaking it, 2026-09-29.** Making every undriven boundary input an `ASSIGNED` port was tried and reverted. It works numerically and the saved column is right, but it moves the input's time-dependence out of the derivative expression and into the assignment pass, and `symbolic_field` is what `structure.py` reads for the Jacobian pattern and stiffness. `tests/unit/test_symbolic_boundary_rules.py` asserts exactly that invariant — `d/dt DNA_damage` must contain `<time>`, because the irradiation pulse is a piecewise substituted into the field — and it failed, along with a changed screen verdict on the mitochondrial composite and a changed `suggest_registry` output. So the reason is neither ownership nor omission, which were the previous two answers here: **the field has to carry the input's time-dependence symbolically**, and a port hides it.

  That also settles settability, which is the same substitution. A **constant-ruled** input can substitute a *parameter symbol* into the field rather than the literal `1.0` — the field stays symbolic, analysis is unaffected, and `parameters["Insulin"] = 0.5` reaches the dynamics, so a handle on it works with no new mechanism. A **time-varying** rule keeps substituting its piecewise, which is what the test above requires and what stops a dose protocol being flattened into its mean. One change, in `sbml_core` where `boundary_ids` decides what gets substituted; no port change needed, and `_w_settable` already computes the split exactly (`free_symbols == set()`, verified: `Insulin` and `Amino_Acids` yes, `Irradiation` no).

  **One cause under all of it, and it is worth stating above the symptoms.** The importer addresses a model two ways. Ports carry a role (write semantics on a shared store), a default and an ontology, and a topology can wire them. `parameters` is a name→value dict carrying none of those. Quantities move between the two by opt-in methods — `with_species_input`, `with_param_input`, `with_input_driver` — and **identity was retained for exactly the two name sets that already have ports**: `_species_ontology` over `_species_names`, `_assigned_ontology` over `_assigned_names`. `_extract_species_ontology` reads every species' annotations and the boundary inputs' were then dropped on the floor, so a quantity promoted *into* a port had nothing to carry. That is the shared root of five separately-reported silences: assignment-rule annotations lost on import, a promoted constant defaulting to 0, a driver port arriving with neither identity nor value, an undriven boundary input unreachable, and `parameters` advertising itself as the read surface while rule-carrying inputs ignore it.

  The rule that resolves it is the one `with_species_input` already follows: **a quantity keeps its identity and its value when its role changes.** That method converts a port in place, preserving name, default and ontology; the other two minted bare ports instead, which is precisely why they lost both.

  **Fixed 2026-09-29:** `_w_ontology` is retained for every boundary input, driven or not, and `with_input_driver`'s port now carries the driven quantity's ontology and its published value — `insulin_in` gives `chebi:CHEBI:5931` and `1.0` where it gave `{}` and `0.0`. So the sanctioned path is now usable for a readout, and an unwired driver no longer runs the model at zero. Regressions in `tests/unit/test_sbml_import.py::TestIdentitySurvivesRoleChange`. **Still open:** the `parameters` contract, and whether an undriven boundary input should be addressable at all.

  *Filed three times with the mechanism wrong before this, all from the same habit.* "Lands in the constants vector" (it lands in `w`). "Cannot be a port, so this is deep work on the three-vector layout" (`with_input_driver` drives it, and the schema change would be additive). "An omission with no guard and no comment" (it is documented, one method away). Each came from asserting a mechanism before reading the module that owns it, and from filing symptoms one at a time instead of looking for what they shared.

- [ ] **P0.122 — A row in the *loadable* dataset table does not load, names a dose arm as its control, and says `design_recovered` over both.** Found 2026-09-29 by two hackathon entries that reached for the same deposit, and verified here. MTBLS368 (Trammell 2016) is the canonical nicotinamide-riboside dose series and therefore the first dataset any NAD question reaches for. Its shipped row reads `source metabolights`, `loader maf`, `n_arms 14`, `n_timepoints 14`, `design_recovered True`, and `control` = **"nicotinamide riboside chloride / 185 / Male"** — a 185 mg treated arm standing where the control belongs. `MetaboliteDataset.from_metabolights("MTBLS368")` raises `ValueError: none of the 1416 declared samples names a column in the assignment file`. Three failures compound: `loadable` is not verified against the assignment file's own columns, so the table's defining predicate is unchecked for this row; the control is a dosing arm; and `design_recovered` asserts the arms are known while both of the above are wrong, which is the one thing that flag exists to promise. The two entries split on it exactly as the defect predicts — one read the row and believed it, one called the loader and found out — so a consumer's verdict depends on which they did. *Fix:* verify `loadable` by opening the assignment file and intersecting its columns with the declared samples, and let a failed intersection clear `design_recovered` rather than leaving it asserted.

- [ ] **P0.123 — A cross-sectional cohort is reported as a multi-timepoint time course, with a time unit.** Found 2026-09-29 by a hackathon entry and verified here. GSE11504, titled *"Age-related expression data from composite bone marrow from healthy humans"*, is 25 independent donors of different ages. Its shipped row reads `n_arms 1`, `n_timepoints 25`, `time_unit "mo"`, `contrast_kind "dynamics"`, `control` absent. Donor age has been parsed as a 25-point trajectory in months. This is the wrong-answer-with-no-warning class: the call and the framework both tell a consumer to filter for `contrast_kind == "dynamics"` with three or more timepoints to find a controlled course, and this row answers that filter while being a snapshot with no control and no repeated measurement of anything. Worse for this project than a generic parsing slip, because the deposits that describe age are exactly the ones an aging composite wants, so it will keep surfacing for the questions most likely to be asked. *Fix:* a per-sample characteristic that varies across subjects is a stratifier, not a time axis; requiring the same subject at more than one value before declaring `dynamics` would settle it, and an age-valued time unit should be refused outright.

  **The text route takes the same wrong turn.** Measured 2026-11-08 on the first ENCODE census: a biosample summary reads "male adult (20 years) treated with Interleukin-2 for 5 days, anti-CD3 beads for 7 days", `time_values` returns {20, 5, 7}, and three distinct values is the text route's threshold, so 166 of 23,388 ENCODE rows carry `contrast_kind declared` and `dynamics True` on a donor's age beside two treatment durations. Every one of the 166 is a `(N years)` age; no other unit does it. ENCODE states each treatment's duration as a field, so the row never needed the text; the general fix is the one above, with an age in years refused as a timepoint wherever the text route reads it.

- [ ] **P1.38 — There is no periodic forcing source, so a frequency-response question cannot be asked.** Found 2026-09-29 by a hackathon entry whose subject was whether a cell distinguishes hormone pulses from a steady infusion at the same average dose. `hallsim.models.forcing` ships a single pulse and a single step; a pulse train has to be written as a sibling class before any such question can be driven. This is a capability gap rather than a bug, but it blocks a class of aging question rather than one entry: pulsatility falling with age is measured, not hypothesised (insulin burst mass and amplitude fall and the interpulse interval lengthens between 24 and 77 years), and the deposits to ask it on are already screened. *Fix:* a `PeriodicPulse` beside the existing sources, taking period, width and amplitude, with the phase continuous so a gradient through frequency exists.

- [ ] **P3.58 — Seven census columns that a reader cannot act on, found in one round.** Recorded 2026-09-29 from ten parallel hackathon entries; each was reported by at least one and several by three independently. (a) `n_shared_ids`, which `PROVENANCE.md` names as the usable per-dataset join strength, is zero on 58,004 of 58,898 rows because only the `direct` route populates it — three entries independently found it zero across every row in their areas (102 IL-6 rows, 56 butyrate rows, all metabolomics rows), so the column offers no route where it is most needed. (b) `n_arms` parses per-sample titles, so a 997-sample clinical cohort reads 428 arms with a single sample title as its control, and a two-arm metabolomics study reads 9 arms by counting QC injections. (c) `time_unit` carries non-units (`t`, `time unit`, `not applicable`, `hour post inoculation`) and unnormalised duplicates (`min`/`minute`/`minutes`, `s`/`second`). (d) The models table has no column distinguishing inline kinetics from `functionDefinition` kinetics, so a deposit whose 14 reactions are all function calls reads identically to one whose mechanism is readable in place. (e) `go_terms` produces the same trap `n_species` is documented for: two deposits annotated "regulation of autophagy" carry AMPK and mTORC1 and no autophagy species at all, and `PROVENANCE.md` warns about the species count but not about the GO terms. (f) `perturbations` is truncated at 12 entries, so an 18-arm study's arm list cannot be read from the table, and `perturbed` is boolean beside it, so concatenating the two raises a type error. (g) `annotation_coverage` is a scalar, so a deposit at 0.97 does not say *which* species is unannotated — and that one is often the readout the question rests on. Also from the same round: `outputs/hackathon/species.py` prints bare display names with no compartment and no boundary/constant marker, so a two-compartment deposit lists every species twice and species that appear in no reaction print as though they were mechanism. That script is a hackathon tool rather than framework, but the need it papers over is real: nothing in the framework prints a deposit's reactions or rate laws, which is what the call asks contestants to argue from.

- [ ] **The preprint's `ros_identity` edge is justified by an identity the annotations do not assert, and a conversion factor that equates a concentration with a molecule count.** Checked 2026-09-30 after the annotation-qualifier defect was filed, because that defect corrupts exactly this kind of claim. `docs/_preprint-composition-section.md` reads "DallePezze's ROS and Proctor's ROS are one entity (both deposits annotate CHEBI:26523), so Proctor's pool is handed over", with the level edge's gain "the ratio of the two deposits' declared reference levels (10/10 = 1.0)". From the files:

  | | annotation on ROS | ROS value |
  |---|---|---|
  | DallePezze 2014 | `is` chebi:CHEBI:26523 | 10.0, concentration, `substance` = **dimensionless** |
  | Proctor 2007 | `isVersionOf` chebi:CHEBI:26523 | 10.0, amount, `substance` = **item**, `hasOnlySubstanceUnits` true |

  Both mention the term, so the parenthetical is true and the conclusion does not follow: one asserts identity with the ROS class and the other membership of it. Separately and worse, the factor of 1.0 equates a dimensionless concentration with a count of molecules because both pools happen to start at 10 — two unrelated tens rather than a scale reconciliation. Nothing could have caught either: the importer strips the qualifier, and only the clock is reconciled.

  Bounded: one edge in the composite `CLAUDE.md` already forbids citing as evidence, and the census, the solver benchmarks and the hybrid result do not touch ontology matching. But the stated justification is wrong whether or not a number moves, and a factor presented as derived is assumed. *Fix:* restate the edge as the assumption it is — a lumped ROS pool handed over at an assumed unit scale — or anchor the factor; and settle the two open questions, whether the published version carries that wording, and whether the pool is read one-directionally or shared, since a one-directional read at a wrong scale propagates differently from a shared pool. The general fixes are the qualifier on the port and concentration reconciliation, both filed above.

- [ ] **Downloads are written atomically but never checked for completeness, so a truncated transfer caches as a good file.** Found 2026-09-30 by a data scout that hit it on the PRIDE FTP mirror: the connection dropped mid-transfer *without raising*, and a 46%-complete file was logged as ok. It added a Content-Length and expected-size check with retry to its own fetchers after catching it with a direct byte count. We reach PRIDE through EBI Search, so the same mirror is on our path.

  `search.fetch.atomic_write` writes to a temporary file and renames it into place, and its docstring reasons explicitly about a reader seeing "the old file or the new one, never a half-written one" — so the concurrency half was considered and the integrity half was missed. It takes bytes already in memory and cannot know whether the transfer that produced them finished. Nothing in `src/` checks `Content-Length`. This is the dangerous shape: partial protection that reads as complete protection, and a short file then flows into a reader as real data, giving a fold-change computed from a fraction of the samples with no error anywhere.

  *Fix:* compare the received length against `Content-Length` where the server sends one and refuse the write when they disagree, retrying rather than caching; record the expected size beside a cached file so a later read can revalidate. For an archive, that a zip or gzip opens is already a decent integrity check and is worth doing before the rename. Worth an audit of the cache for short files at the same time, since anything already truncated is indistinguishable from good today.

- [ ] **GSE79842's count-matrix column prefixes name the opposite arm, so a case/control comparison built from them comes out sign-inverted.** Found 2026-09-30 by a research agent scouting trisomy-21 data. `DS_` prefixes the **disomic control** and `TS_` the **trisomic case** — the intuitive reading of both is backwards, and nothing in the series metadata contradicts the intuitive one. Any contrast assembled by prefix returns the right magnitude with the wrong sign, which is the worst failure mode available: it looks like a finding. The agent's own numbers are unaffected because it analysed only the Human Trisome Project set, where `Karyotype` is stated as `T21`/`Control` per sample and no arm was inferred.

  This is the deposit's naming rather than our bug, but the dataset census is what a selection is made from, so the census is where the warning has to live. It is the same class as the cross-sectional cohort already recorded as a 25-point time course: a row that answers a filter while meaning something else. *Fix:* carry a per-accession caveat column that a census consumer sees beside the arm labels, seeded with this and with the other known mis-parses; and prefer an explicitly stated per-sample characteristic over any prefix convention when a series offers both. Where only prefixes exist, the row should say the arm assignment is inferred.

- [ ] **`Composite` reconciles time and nothing else, so an annotated process cannot be wired to an unannotated deposit without the caller inventing a convention.** Found 2026-09-30 by a research agent that had to add a static `conc_units` field to every process it wrote in order to join them. `SBMLProcess` extracts `native_time_seconds` and `reconciled_to` puts a member on the composite's clock by chain-rule rescaling; concentration has no equivalent, so one member in µM wired to another in mM is a silent thousandfold error with the same shape as the unreconciled-clock error the intake protocol warns about at length. The unit checker validates what a port *declares*; it cannot supply what a deposit omits, and most deposits omit it. This was a latent gap while composition was optional and is now on the critical path, because the call requires a wired composite and an edge always crosses two members' unit conventions. *Fix:* the same treatment time got — a declared native concentration unit on the process, a `reconciled_to`-style rescale, and a refusal (not a warning) when two members carrying incompatible declared units are wired without one. Where a deposit declares nothing, say so at import the way an assumed clock is already announced loudly.

- [ ] **`steady_state` returns NaN for any deposit whose species start at zero, unless the caller seeds it with a forward pre-solve first.** Found 2026-09-30 by a research agent, which had to write that pre-solve itself. A published initial condition of zero is ordinary — a product pool, a radical species, anything the model makes rather than starts with — and the Newton solve cannot leave the origin from there. The caller cannot tell a genuine failure to converge from this; they get NaN either way, and the intake protocol tells them to equilibrate. *Fix:* take a short forward step internally before the Newton solve when any state starts at zero, and report that it did. The same agent notes the gradient through it needs three lines of boilerplate to resolve conservation laws eagerly, which belongs inside rather than at every call site.

- [ ] **A fourth route to a silently inert handle: a parameter no rate law reads.** Found 2026-09-30 by a research agent on BIOMD0000000852. `cxx` is writable, reports its new value, and reaches the vector field with an effect of exactly **0.000e+00**, because the rate laws read COPASI `ModelValue_N` constants instead of the named parameter. It is the parameter anyone would reach for by name. This is the fourth mechanism on the same pile — a parameter driven by a port, a parameter baked into event math, a dotted `parameters.X` that `is_level` refuses, and now a parameter the laws simply do not reference. *Fix:* triage already has the rate laws in sympy, so flag at import any parameter no law and no rule reads; `sbml_read` carries the laws as written and can answer this from the file alone. A name that cannot affect the answer should not appear in `parameters` as though it could.

- [ ] **`Scheduler.run` silently ignores an initial state passed at the call site.** Found 2026-09-30 by a research agent, and it cost a wrong conclusion ("seeded and unseeded runs are identical") that its own adversarial check caught. `run`'s third positional is `macro_dt`, so a `y0` handed over positionally lands there or is dropped; the supported route is `Composite.with_initial`. A run that quietly uses the composite's initial state instead of the one the caller built is the most dangerous possible silence, because every downstream number looks plausible. *Fix:* accept an explicit `y0` keyword and use it, or raise naming `with_initial` — never both accept the argument and discard it.

- [ ] **Tightening the solver tolerance below the default made a run diverge.** Measured 2026-09-30 on a two-compartment haematopoiesis composite: `rtol=1e-9, atol=1e-10` returns `inf`, the defaults finish correctly in 7.2 s, and `atol=1e0` gives an identical answer in 0.9 s. This is the opposite direction from the canonical case recorded under the tolerance guidance, which is a model diverging at a *loose* tolerance — so the advice "tighten it if in doubt" has a counterexample, and nothing in the result says tolerance caused the divergence. *Fix:* the screen's tolerance pass should report divergence at a tightened tolerance as its own finding rather than leaving a caller to read `inf`, and the guidance needs this case beside the loose one.

- [ ] **`NumericalReport.rest_tau` reports the fastest state, when the slowest is what decides whether a study can see the effect.** Found 2026-09-30: what settled a whole result was the slowest eigenvalue at 1.89 years against a 2.4-year trial, and the report offers only the fastest state's time constant. The fast number answers "will the saved trajectory contain the initial condition"; the slow one answers "is this effect reachable within the study" and is the one a design turns on. The eigenvalue spectrum is already computed for solver routing, so both are in hand. *Fix:* report the slowest time constant beside `rest_tau` and name the state.

- [ ] **A deposit's parameter values are baked into its event math as literals, so no handle and no `with_param` can change the dose its own events deliver.** Reported 2026-09-30 by a round-5 entry, which measured severity 0 and severity 1 of an antibody handle giving identical readouts to every digit; `handle_effect` called the handle inert and was right. Confirmed here from the source: `sbml_events._bake` substitutes each constant into the expression as `sympy.Float(float(consts[name]))` at translate time, and `expand_events` bakes event-assignment defaults the same way. So the value stops being a reference to the parameter the moment the deposit is imported. The entry's framing was that the event process holds its own copy; a copy could at least be written to, and a literal cannot.

  Consequence: for the 265 deposits carrying events, the protocol is exactly the part of the model an intervention wants to change — the dose, the schedule, the knockdown — and it is the one part that is unreachable. `Deposit.event_written` warns not to aim a handle at a name an event *assigns to*; this is the other half, a parameter an event merely *reads*, and nothing warns about it at all. *Fix:* compile event math against the same `c` vector the rate laws read, so a parameter write reaches both, and keep baking only for a value no parameter names.

  **This is the third distinct route to a silently inert handle found in one round**, and the pattern is worth more than the three fixes: a handle can reach nothing because its parameter is driven by a port, because its parameter's value is baked into event math, or because it is a dotted `parameters.X` that `is_level` refuses to treat as a level and it rests at zero. Each is invisible except through `handle_effect`, and `handle_effect`'s own reach measure is unreliable (see the entry above). The framework has no single place that answers "can this handle change the answer"; it has four partial ones that disagree.

- [ ] **The species-name to store-path map is private, so wiring an edge means re-parsing the SBML.** Reported 2026-09-30 by a round-5 entry: joining an edge to "serum IL-6" required going back to the file because the label map is `_species_labels`. This was a minor inconvenience while composition was optional and is now on the critical path, because the hackathon call requires a wired composite and every edge begins by naming a quantity in each member. *Fix:* a public accessor on the process returning `{display name: store path}`, since the importer already builds exactly that.

- [ ] **Screening a composite member on its own runs it with its driven parameters at the store's initial value, which is a condition the member is never in.** Reported 2026-09-30 by a round-5 entry: a deposit whose capping rate is driven by an edge screens solo with capping effectively switched off, so the solo screen certifies a model the composite never runs. This directly undercuts the constituents-first rule, which says to verify every member runs and tunes on its own *before* composing and again when a composite misbehaves — the check is being run on the wrong parameterisation, and it looks clean. *Fix:* `single_process_composite` should seed a driven parameter from the value the edge would supply at the composite's initial state, or refuse and say the member cannot be screened in isolation once a parameter is driven. Reporting which parameters were driven, and at what value the solo run held them, would be enough on its own.

- [ ] **`NumericalReport.ok` flips to False on round-off, with no relative floor on the negativity check.** Reported 2026-09-30: a most-negative state of −7.1e-11 against a composite maximum of 1.8e+04 fails the domain check. The flag exists to catch a concentration going negative, which is a real defect; −7e-11 against 1e4 is the solver's floor. Same shared-floor fix as the two normalisation defects above.

- [ ] **`numerical_check`'s vanishing-state flag is relative to the composite's largest state, so any model spanning many decades reads as half-vanishing and its parameters as unidentifiable.** Reported 2026-09-30 by a round-5 entry on Kowald 2006 wired to DallePezze 2014. The radical species are flagged as never leaving zero and their parameters called unidentifiable, yet all three are identical to four significant figures at `atol` 1e-9, 1e-18 and 1e-30 — they are small, not absent, and they are the species the model exists to describe. The threshold scales with `max|y|` over the composite, so composing a radical-chemistry model (1e-20 range) with a signalling model (1e2 range) makes the smaller one vanish by definition. Compounding it, `atol` is a single scalar for the whole composite, so there is no way to ask for 1e-9 on the signalling states and 1e-24 on the radicals, which is what a fifteen-decade composite needs. Consequence: the screen's advice is inverted for exactly the deposits whose chemistry is written in the units it cannot represent, and a contestant is told a load-bearing parameter cannot be fitted. *Fix:* judge a state against its own scale over the run, not the composite's maximum, and accept a per-state or per-member `atol` — a mapping from store path to tolerance, defaulting to the scalar. The vanishing flag then means "this state is zero relative to itself", which is the question it was meant to ask.

- [ ] **The `find-papers` multi-word guard fires only on zero hits, so a phrase query that returns a plausible count passes silently.** Reported 2026-09-30 by a round-5 entry and reproduced here. Round 3's fix reports each term's own count when a result is *empty*, which caught the case where a quoted multi-word argument returned nothing. It does not catch the worse case: `find-papers "FOXO autophagy"` returns **10 hits** and a credible top paper, against **581** for `find-papers FOXO autophagy` — a 58-fold undercount with no warning, and a premise check built on it reads as done. A shell that does not word-split (zsh, and a loop over term pairs is the natural way to run a premise check) produces exactly this. The command already echoes its query as `TITLE_ABS:"FOXO autophagy"`, so the quoting is visible to the tool at the point it prints. *Fix:* warn whenever any single argument contains whitespace, at any hit count, and print the separate-terms count beside the phrase count so the gap is on screen. Zero hits is the easy half of this and is already handled.

- [ ] **`find-papers` cannot express a directional claim, so the premise check the call demands "in both directions" is unsatisfiable as specified.** Reported 2026-09-30 by a round-5 entry: `inflammatory drives clonal hematopoiesis` and `clonal hematopoiesis drives inflammatory` return the *same 22 hits in the same order*, because Europe PMC ANDs the terms and ignores word order. Probed here from the other side — passing the same words in two orders as a phrase returns different counts (0 against 2) purely from the ordering inside the quotes, which is the exact-phrase trap already filed above. So the tool has two modes and neither can ask a directional question: separated terms are order-blind, and a phrase is order-sensitive but matches almost nothing.

  This explains two earlier rounds. A round-4 entry found the same paper appearing as the top hit of *both* directions of its premise pair and reported it as a defect; a round-5 entry's whole result pivots on a Nature/PNAS disagreement it could only surface by hand. The only thing that actually separates a direction is a lexical antonym pair — `promotes` 44 against `suppresses` 7 — which is a vocabulary trick, not a directional query, and it fails on any claim whose two directions share their verbs.

  The call has asked for a both-directions premise check since round 3 and has been specified in terms of this command, so the gate has never been satisfiable by the route it names. Entries that appeared to satisfy it were either using antonym pairs or reading abstracts by hand. *Fix:* either drop the both-directions requirement to "name the strongest published contradiction and cite it", which is what the good entries actually did, or give the search a directional mode — two term groups plus a relation, resolved by reading the matched abstracts rather than by counting hits. Counting hits cannot answer a directional question at all, and the gate should stop implying it can.

- [ ] **Wiring two deposits costs orders of magnitude more than either alone, and nothing says so.** Measured 2026-09-30 by a round-5 entry: each deposit screens solo in ~8 s, and the coupled 148-state composite did not finish a 10-day solve in 20 minutes, nor a 1-day solve at one macro step; it became affordable only at a 3-hour horizon. The entry's own comparison arms are present and **unrun** as a result. `auto_groups` did report the cycle crossing groups and suggested `waveform_sweeps=2`, so the diagnosis was available — what is missing is any statement that the cost class changed. This now lands on every entry, because the call requires a wired composite, so a contestant's first composition is where they meet it. Related to the cyclic-coupling cost already recorded for the demo composite; what is new is that it is the common case rather than a pathology. *Fix:* have `auto_groups`, or the Scheduler's first call on a new composite, estimate and report the cost against the sum of the members' solo costs, and say which group crossing is responsible. A wired pair being 100x its parts is a fact a caller can plan around; discovering it after a 20-minute hang is not.

- [ ] **`handle_effect.deposits` counts a deposit that only *reads* a path that moved, so it is not evidence that a handle reached that deposit.** Reported 2026-09-30 by a round-5 hackathon entry, which verified it both ways: with both of its coupling edges deleted, `deposits` still names both members, while the count of states moved *inside* the second member goes 19 → 0. Confirmed here from the source rather than a rerun. `_owners` walks `proc.ports_schema()` with no role filter, so an INPUT port on a moved path makes its process an owner — and the moved-path set is built at the default `atol=0.0`, so a bit-level difference is enough to put the bridge path in it. Together those mean the measure reports *port adjacency to something that moved*.

  **A second round-5 entry then found a worse route to the same wrong answer, with a proof case.** Setting both of its coupling gains to zero makes the edges emit constants no severity can change, so no state in the second member *can* be influenced — and `handle_effect` still named four of them at a 180-minute horizon. The two members share one adaptive solve, so a changed trajectory in one shifts the step sequence and hence the other's truncation error; at `atol=0.0` that is indistinguishable from reach. So the measure can name a member the handle is provably unable to affect. This is the same trap the trajectory measure already carries a 1e-6 floor for — two independent solves take different adaptive steps — and the field measure was left at zero. That entry also showed the count is only meaningful when both arms are compared on the *same* window, having first compared a 50-minute cut arm against a 180-minute wired one.

  **A third entry then found the route that tolerance cannot fix.** With its edge deleted there is no path at all from one deposit to the other, yet a handle writing only the first deposit's parameter was reported as reaching all 35 states of the second — at `atol` 0, 1e-3 *and* 1e-2. Both members sit in one timescale group, so a parameter change shifts the group's adaptive step sequence and the second member's limit cycle accumulates phase; once the two runs are far enough out of phase the pointwise difference is the full amplitude, which is why a looser tolerance does not clear it. This is the same trap this repo already documents for the tolerance screen — a cycling model read pointwise reports the whole amplitude for a small period shift, and the advice there is to compare cycle averages or phase-aligned quantities. That reasoning was applied to the screen and not to this measure. So on any composite containing an oscillator, `diverged` and `deposits` are unusable without phase alignment, and oscillators are much of what the corpus holds.

  **A fourth entry found the fifth route, and it points at a design mistake rather than a threshold.** With *both* of its edges cut — no path whatever between the deposits — the proteostasis handle still reported 7 telomere states reached, and all seven are states the screen itself lists as never leaving zero. The cause is that `_trajectory_divergence` scales each state's difference by *that state's own* magnitude, so a state sitting at round-off has its round-off amplified into apparent reach. Note the contradiction with the screen: the vanishing-state flag scales by the *composite's* largest state (filed below), and this measure scales by each state's own. The same question — what do you normalise by — is answered two opposite ways in two functions, and both answers are wrong in their own direction: the screen makes small real states vanish, and this makes zero states loud. *Fix both together:* a state needs an absolute floor as well as a relative one, and the floor belongs in one shared helper rather than being decided twice.

  This matters more than a wrong count: the hackathon call's first gate asks that a handle move at least two composed deposits, and this is the number entries quote for it. An unwired pair whose second member merely reads a driven path satisfies it, and so does a pair whose edges are cut. The states-moved-within-member count, with a divergence magnitude beside it, is the measure that holds, and both entries used that instead. *Fix:* count a member as reached only when a path it *writes* — EVOLVED, EXCLUSIVE or ASSIGNED, i.e. a state it integrates or computes — is in the moved set, and give the field measure the same non-zero floor the trajectory measure already has rather than `atol=0.0`. Report the within-member state count beside the member list, since that is what a reader wants.

- [ ] **P0.126 — Once a parameter is driven, `with_param` on it updates the dict and never reaches the field.** Reported 2026-09-30 by a round-5 hackathon entry and reproduced here on Proctor 2007. `with_param_input("k1", "k1_drive")` mints a driver port whose default overrides the `c` entry, so the parameter is read from `w` from then on. `with_param("parameters.k1", 100×)` still writes the `c` vector and still reports the new value from `.parameters`, and the vector field does not move: ‖d/dt(0)‖ goes 11.547014 → 11.589376 undriven and 11.547014 → 11.547014 driven, with `.parameters["k1"]` reading 0.1 in both. The composite prints "no process writes the driver port … each holds its port default for the whole run", which is a build-time notice about the port rather than a write-time refusal, and it does not say a set value was discarded.

  This is the same defect class as the boundary-species write fixed earlier the same day — a quantity listed as settable, set, and then not used — arriving by the other route: there the rule shadowed the constant, here the driver port does. It cost the entry a wrong conclusion before they traced it (a tenfold repair-rate change reading as exactly 1.000×), and **a handle aimed at a driven parameter is inert the same way**, which only `handle_effect` would catch. A second round-5 entry measured that half independently at the vector field: a handle on `parameters.k6`, a parameter `with_param_input` had taken over, moves the RHS by exactly 0 at all 55 states at severity 1, while the same handle on an undriven `k2` moves it by 6000. Two entries, two routes in, same silence. *Fix:* one of two, not both — either `with_param` refuses a driven name and says which port now owns it, or it writes the driver port's default so the set value is what the unwritten port holds. The second keeps `apply_handles` working on a driven parameter; the first is honest and breaks it. Prefer the second, and make `ports_schema` stop listing a driven parameter under `parameters` as if it were still settable there.

- [ ] **P3.54 — `SchedulerResult` is not a registered pytree, so a batched run cannot be mapped.** Found 2026-09-28 in the build round. `jax.tree_util.tree_flatten` on a result returns a single opaque leaf (`PyTreeDef(*)`), so `jax.vmap(Scheduler.run)` fails with "not a valid JAX type". The framework is batch-native by design and the batch path is the headline feature, so a result object that cannot cross a `vmap` boundary forces a caller to unpack it by hand or to drop to a lower-level call — which is the shape of the stop rule. Registering it with `jax.tree_util.register_pytree_node` (arrays as children, keys and metadata as static aux) is the fix.

- [ ] **P3.56 — Nothing checks whether a rate law leaves the range its functional form is valid over.** Found 2026-09-28 by the build round's methionine entry. `NumericalReport.negative` catches a *state* that leaves its domain, but a *rate law* that reverses sign outside its fitted window is invisible. BIOMD0000000698 has two: `V_BHMT` carries the prefactor `0.7 - 0.025*(AdoMet + AdoHcy - 150)`, which passes through zero and turns the re-methylation flux negative above `AdoMet + AdoHcy = 178` µM, and `V_CBS` reverses below `beta_2/beta_1 = 17.6` µM. Both reproduce exactly from the file. The deposit is therefore valid only inside a window, its own control state sits at 150.8 µM — within 15% of the upper bound — and several counterfactuals a user would naturally try cross it and fail to solve. An affine factor on a flux with no `max(0, ·)` guard is a recognisable shape, and the screen already builds the symbolic field (`structure.symbolic_field`), so a check that reports which rate laws change sign inside the operating range the run actually visits is reachable without running anything extra. The finding to surface is not "this model is wrong" — it is "this model answers only inside this window, and your question sits near its edge", which is exactly the regime a methionine-dependent cell occupies.

- [ ] **P3.57 — A cross-namespace readout yields nothing from `derive_readouts` and says nothing about why.** Found 2026-09-28 by the build round's DNA-damage entry. Its deposit's species carry UniProt ids, its dataset indexes `hgnc.symbol`, and the identity join does not cross the two, so a correspondence it then had to supply and defend by hand returned zero derived rows. The entry's objection is that the UniProt→symbol crosswalk ships in the same package and `reporter_wiring.classify_reporter` already uses it. **The refusal is correct and should stand**: a UniProt id names a protein, an HGNC symbol on a transcriptome names a transcript, and reading one as the other is an assumption — the framework's own checker labels exactly this case `proxy`, which is what the entry reported. Deriving it would make the framework assert a biological equivalence on the user's behalf, which is the thing that was deleted. What is wrong is the silence: the join returns `[]`, `compute_concordance` then says "no reporters given", and nothing tells the caller that both sides carry identifiers in namespaces that cannot be joined by identity, nor that the crosswalk exists if a proxy is what they mean. The fix is one message, not a lookup: when nothing joins but both sides carry ids, report both namespaces and both id sets and name why the join was refused. Three distinct refusals now share this surface — namespaces that cannot be joined by identity (this entry), a ChEBI class that carries no structure and so no skeleton (`CHEBI:17234`, glucose), and a species annotated only with a foreign accession (`kegg.compound:C00021`), which ChEBI's own `database_accession.tsv` could resolve in the same build pass that now produces the skeleton table.

- [ ] **P3.81 — An imported composite is solved as one group, and nothing chooses its groups for it.** Found 2026-12-09 from a calibration fit that had become slower. Since P0.13 an SBML import declares no `timescale`, so a composite of imports is one group and the Scheduler solves every state in one implicit solve. On the three-model demo (60 evolved states) that fit 60 steps in 234.6 s against 103.7 s for the split it had before, a 26-state damage/p53/mTOR block and a 34-state proteostasis block: the proteostasis block needs about 400 solver steps on its own and is stepped 1,085 to 2,107 times beside the p53 oscillator, and one 60-state Kvaerno5 step costs 478 µs against 133 µs and 211 µs for the two blocks. The demo now declares its three timescales and `TimescaleAdvisor` offers each source's time unit at composition, which is advice, not a plan. Measured on the same composite, a rate does not pick the split: clustering on the fastest decay (0.27 s, 13 s, 5.8 s) gives one group; clustering on the median mode (4,500 s, 143,600 s, 375 s) separates the p53 model from the damage model it exchanges feedback with, and that split, like the three-group one, moves the p53 readout by 79% of its range and sends the fitted Mdm2 degradation to 0.906 where the one-group fit takes it to 0.788, while the objective at fixed parameters moves 0.04% and so shows nothing. The unit-derived split moves the worst readout 5.9% and is the only one of the three along a one-way coupling. *Fix:* the plan chooses groups from the coupling graph first, never separating members a cycle runs through (`cyclic_group_sets` already finds them), and among the loop-free splits compares the cost of the merged implicit solve with the split one, which is P3.35 seen from the other side. One composite supports this; test the rule on others before it becomes the default.
- [ ] **P3.83 — The demo calibration stops at its step budget, short of the minimum of its own objective.** Found 2026-12-10 while fitting the same three-model composite, on the same 12 fit values, with an outside optimiser. The demo fit runs 150 Adam steps (285 s) and ends at loss 0.142185. A Nelder-Mead simplex (scipy, 245 loss evaluations, 353 s, each evaluation a forward run in another engine) ends at 0.112060, and passes 0.142 at its 18th evaluation, 24 s in. hallsim's own loss at that point, solved as one group at tight tolerance, is 0.11208, so the lower value is a property of the objective and not of the other engine. The move is mostly `sa_beta_gal_decay`, 0.336 → 0.602. Held-out rapamycin arm at the simplex point: day 7 mean absolute error 0.192 against 0.231, day 14 0.289 against 0.269, day-14 sign agreement 33% against 67%. A finite-difference L-BFGS-B run reached 0.1247 with `mdm2_degradation` at its bound. *Fix:* the fit stops on convergence and not on a step count (`Calibrator` reports whether the budget or a tolerance ended it), and the demo's optimiser settings are re-chosen against the loss a second-order or derivative-free method reaches on the same problem. The loss curve is flat over the last 20 steps because the learning rate is annealed from 0.005 to 5e-7 across the 150 steps, not because the gradient vanished: its norm is 0.244 at the last step against 0.560 at the first. Not established: whether more Adam steps arrive at the same point, and whether 0.112 is the global minimum.
- [ ] **P3.85 — With the solve in the compilation cache, a later session's first run still costs 2.6 to 6.1 s more than a warm run, two thirds of it tracing.** Found 2026-12-10 on the grid of P3.84 after its fix (42 cells, each in a new process that finds the cache). The first run is a median 3.8 s above the warm run. Of that, a median 2.6 s is JAX tracing the run in Python (1.8 s unsplit, 2.3 s for the default two-group plan, 3.9 s at most, with three sweeps on three groups), 0.5 s is lowering it, and 0.9 s is XLA reading 82 to 86 programs back from the cache. The cache is keyed on the lowered program, so both Python stages run before it can answer. All but a handful of those programs are single primitives dispatched eagerly while the run is planned. *Fix:* not chosen. Two candidates: keep the lowered run on disk under the Scheduler's own structural signature (`jax.export`), so that a later session skips the trace; or trace less, since a window body is traced once per group and per sweep. Not established: how the trace time divides between diffrax's solve body and the Scheduler's own code, and what the eagerly dispatched primitives cost in total. `scripts/benchmarking/first_run_cost.py` prints the three stages for any cell.
- [ ] **P3.86 — A fit's gradient program is compiled again by every process: 36 s on the three-model demo.** Found 2026-12-10 with P3.84. A `Scheduler.run` inside a caller's own `jit` still holds host callbacks, from two sources. With `throw=True`, the default and what `CalibrationProblem` runs with, the failure check is baked into the returned trajectory, which is the only way to raise from a program the Scheduler does not own. And on a reverse pass optimistix checks the linear solve in the tangent of every implicit stage (`_implicit_impl_jvp` calls `lx.linear_solve` with its default `throw=True`); that is traced when the backward pass is built, after `checks_as_nan` around the forward solve has closed. Measured on the demo's default two-group plan at a 12-hour step, reverse-mode gradient of a scalar of the final state: the first call takes 35.6 s in a first process and 35.7 s in a later one. With `throw=False`, the loss set to NaN where `result.ok` is false, and the whole `value_and_grad` traced under `checks_as_nan`, it takes 38.2 s and then 17.4 s, the program in the cache. A jitted forward run needs only `throw=False`: 6.8 s, then 3.2 s. *Fix:* the Calibrator owns its jit boundary, so it runs its solves with the failure as data, traces its step under `checks_as_nan`, and raises from Python when a solve failed. What a fit does today when a solve fails mid-fit has to be kept or decided first. Not established: what the remaining 17 s is; tracing and lowering, as in P3.85, is the guess.

- [ ] **P3.144 — The first run of a large block field spends most of its time measuring stiffness, and the cost grows with the square of the state count.** Found 2026-12-22 on a three-block lattice of 31,944 states with trivial maths, after P3.141 and P3.142. The first run takes 7.7 s against 0.045 s for a later one; XLA compilation is 0.75 s of it. In a profiled first run of 10.5 s, 7.2 s was `stiffness._gershgorin_abscissa`. A block port declares dependencies port to port, so a field's pattern is dense and over the entry limit, and the estimate falls to its last branch: every column of the Jacobian in chunks, 126 batched derivatives each returning a chunk-by-n array, about 10^9 values for a matrix with three entries per row. A second Scheduler pays it again. Not measured: the virtual-islet model itself, or any accelerator. *Fix:* not chosen. Candidates: let a block declare its element-level pattern, so the coloured route applies in a handful of derivatives; or, above some size, skip the column-chunked certificate and go straight to the Arnoldi estimate that follows it, which costs Jacobian-vector products and no columns.

- [ ] **P3.87 — `simulate demo multi-hallmark-ssa` takes about 80 minutes at its defaults.** Found 2026-12-11 by running every demo command once at its defaults (`outputs/paper-revision/demo_check/`). The command first raised `KeyError: 'k1_in'` before the first event: `simulate_ssa` checked the initial propensities before asking the `input_provider`, which is the only source of the driven constant `k1_in` in `demos/multi_hallmark_ssa.py`. **Fixed 2026-12-11:** the provider's values for the start time are applied before that check (`test_a_provider_supplies_a_driven_constant_from_the_start`). What remains is the run time. Measured: 17 s for 0.02 days (704 events) and 45 s for 0.1 days (3,719 events), so about 10 s fixed and 9.3 ms per event; the default 14 days is about 520,000 events. The provider lane is an eager Python loop, one propensity evaluation and two random draws per event, against six 24-hour runs of about 40,000 events each in 6 s in the compiled lane (`simulate demo proctor2007-ssa`). The Scheduler runs a stochastic member inside a composite in its compiled lane, with driven constants held over each window (`test_a_driven_constant_reaches_the_stochastic_member`). *Fix:* build this demo as that composite and drop the provider bridge, or give the provider lane a windowed compiled form. The command is left out of the demo list in `demos/README.md` until its default run is short.

## Review notes — 2026-08-31 external systems review

Where the reviewer thought this document's own priorities disagree with its
stated rules. Recorded rather than acted on; triage decisions are the
maintainer's.

- **P3.10 and P3.11 are filed P3 while both appear in the standing-criterion
  table**, which says an edit a user was forced to make is "a P0 regardless of
  how small the edit was". P3.10's own text calls itself "**the** blocker at
  10k" and records a user replacing the inner solve with a hand-written one. By
  this document's own rule they are P0s. The scheme disagrees with itself in
  writing, which will cost the next person triaging by number.
- **P1.1 (no `check_gradient`) should be P0.** End-to-end differentiability is
  stated as a must; P0.1 shows gradients can be finite garbage and P0.29 is a
  second, silent route to the same outcome. `check_gradient` is not a
  nice-to-have validator — it is the **detector** for the highest-severity
  failure class in the system, and the only item on this list that would have
  caught both P0.1 and P0.29 without anyone suspecting them first. Build the
  instrument before the next bug.
- **P1.2 + P1.14 together are a documentation-code disagreement on a safety
  gate, and neither says so.** CLAUDE.md's intake protocol calls tolerance
  sensitivity "the load-bearing check" and makes screening mandatory; P1.2 says
  `screen_process` never varies `atol`; P1.14 says the `rtol` pair it does vary
  is two decades past the known-bad point and produces a guaranteed false
  REJECT. So the mandatory gate does not perform the check the protocol calls
  load-bearing, and performs a different one calibrated wrong. That is a P0 in
  the "config silently disagrees with the code" sense — the protocol document is
  the config.
- **P0.4 and P0.31 are one rule, not two instances.** "If every mapping of an
  applied hallmark misses its target, raise" and "if a returned port name matches
  nothing, raise" are both *an operation that resolves to nothing must say so*.
  Worth generalising.
- **P0.2, P0.6, P0.10, P0.13, P0.20, P0.23, P0.29, P0.30 are one coverage gap**,
  not eight defects — see P1.16.

### Open questions the review could not settle from the code

1. *Answered 2026-08-31:* **is a `Scheduler` reusable across composites?** Yes —
   it is a stateless runner. See P0.29 for what that decision implies.
2. **What is the intended shape of a "thousand-port" generated composite — one
   block-ported process, or a thousand processes?** P3.13's answer differs by
   1000× in compile. If the former, the README should say so and
   `docs/architecture.md` should show the generator pattern; if the latter,
   per-process scatter fusion is a prerequisite, not an optimisation.
3. **Is the stiffness verdict assumed invariant over a calibration's parameter
   search space?** `calibration.py:1105-1112` depends on it; nothing checks it.
   If unsafe, the fit needs a periodic re-verdict; if safe, assert it — measure
   the verdict at the final parameters and fail the run if it moved.
4. **Why do `adaptive_dt` and the eager loop still exist?** The diary records
   `adaptive_dt` as Pareto-dominated. Deleting it removes a 7-parameter cluster,
   one of three execution paths, and one of three implicit path selectors.
5. **What is the acceptance test for "the composition is correct"?** Today it is
   internal consistency plus review panels. `misc/tellurium_compare.py` implies
   the intended answer is RoadRunner/CVODE — see P1.17. Whether cost, flakiness
   or dependency weight is what keeps it out of `tests/` decides whether that is
   a 2-day job or a blocked one.
6. **Is `Composite` intended to stay a three-field frozen module?** Several
   things want to live on it — validation report, interaction graph, resolved
   stiffness verdict, cached `store_keys` — and all are hashable-or-static. A
   deliberate "no, it stays minimal" is a fine answer; an accidental one is
   costing observability (P2.7, P0.29).
7. **Who is the first real user, and what is their first composite?** Everything
   here ranks differently depending on whether that composite is three published
   SBML models on one clock (P0.30, P0.23, P1.16 barely matter; P3.13 not at all)
   or a generated network of hundreds of nodes (P3.13 and P0.29 dominate; the
   SBML path barely matters). The repo currently invests in both and has a
   workload for neither.
8. **Is `demos/` shipped in the distribution on purpose?** `pyproject.toml`
   includes `demos*` because the `simulate` entry point imports it, which makes
   example biology part of the public artefact — against `docs/architecture.md`'s
   own "specific biology is **not** part of the package". Worth deciding whether
   the CLI should live behind an extra.

The full report, including what the reviewer judged well designed and should not
be broken, is the gitignored `docs/review-architecture-systems.md`.

- [ ] **P3.17 — An imported process does not retain where it came from.**
  Filed 2026-09-08. `process_from_sbml` reads a file, builds an `SBMLProcess`
  and keeps neither the source path nor the deposit accession; `metadata()`
  returns `{'name': 'SBMLProcess'}` for DallePezze, Geva-Zatorsky and Proctor
  alike, and the only survivor is `native_time_source`. So nothing downstream
  can say which publication a namespace *is*: the composite schematic has to
  carry `BIOMD582` in a hand-written table, a provenance line in a figure or a
  report has to be retyped, and a composite assembled by an agent from a
  search result loses the accession it searched by. This is against the
  framework's own premise that composites are generated rather than typed.
  *Fix:* keep the resolved source path and, where the file declares one, the
  model id, on the process, and surface both through `metadata()`.

- [ ] **P3.89 — Nothing in the framework compares two candidate mechanisms
  against the same data.** Filed 2026-12-20. The missing property is
  distinguishability (Walter & Pronzato), the companion of identifiability
  and a separate test. `hallsim.identifiability`
  answers "which parameters of *this* composite does the data constrain";
  there is no surface for "can composite B reproduce composite A's
  trajectory once B's own parameters are refitted", which is the question
  a mechanistic study actually asks when two wirings explain the same
  observations. `Calibrator` fits one problem, and `CalibrationProblem`
  holds one composite, so a comparison means driving the optimizer twice
  by hand and comparing losses with no shared residual scale, no
  correction for the two models' differing parameter counts, and no
  statement of what separation the data could resolve. *Fix:* a comparison that takes several
  problems over the same arms, refits each, and reports the separation
  against the residual scale the data supports — the same `residual_scale`
  the identifiability report already measures.

- [ ] **P3.91 — Batched members share one step controller, so a sweep steps
  at its stiffest point's size.** Found 2026-12-20 measuring P3.90's fix.
  Every member of a batched run takes the same steps, which is what makes
  the lane cheap when the members are alike and what makes it useless when
  they are not: on a small smooth deposit a 11,904-point sweep ran in 4.2 s
  against 160.3 s as a loop, while on the multi-hallmark composite the same
  comparison is 1.3x warm and 0.9x including the compile — the batched run's
  first pass is slower than the entire loop. It is also why the two routes
  agree to 5e-10 on the smooth model and only to 1.2e-4 there: the shared
  controller lands the stiff members on steps a solo run would not have
  taken. *Fix:* either per-member step control, or grouping a grid's points
  by the step size they want and running each group as its own batch, which
  the plan cache already keys well enough to make cheap.
  `scripts/benchmarking/sweep_batch_vs_loop.py` measures both ends.
- [ ] **P3.92 — The solver ladder logs a discarded attempt at ERROR and
  never says it recovered, so a successful run reads as a failed one.**
  Found 2026-12-20 on a transcribed two-lineage marrow model. `run` tries up
  to three rungs; when a rung fails, `_guard` logs `Scheduler SOLVE FAILED
  — ... worst state=c/D (|y|=inf) any_nonfinite=True` and raises, `run`
  catches it, promotes the group and the retry succeeds. The caller then
  holds `result.ok` true next to an ERROR line naming a non-finite state,
  with nothing tying the two together, and the saved trajectory is finite
  and correct. Two sessions here read that pair as the framework reporting
  success on a broken solve and went looking for the bug in `ok`. *Fix:* the
  ladder owns the message. A rung that is about to be retried logs at INFO
  and says which rung comes next; ERROR is for the attempt that is actually
  returned. The raise is how the ladder signals itself and should not be
  narrated as a failure at all until the ladder gives up.
- [ ] **P3.93 — `codim1_scan` seeded off the branch tracks a state with no
  cells in it and reports no bifurcation.** Found 2026-12-20 scanning
  competition strength on the same model. Continuation seeds each Newton
  solve with the previous converged point, and a population model keeps the
  trivial equilibrium at every parameter value, so a scan that starts
  outside the physical branch's basin converges onto `S=P=D=0` — here the
  scan over `a_s` from 0 upward returned equilibria at 0.033% and then
  -0.000% stem cells and found nothing, while the same scan run downward
  from the physical branch located a Hopf at `a_s` = 0.2384 with the
  unstable dimension going 0 to 2. Nothing in the result distinguishes the
  two: both are converged equilibria with residuals at 1e-12. *Fix:* the
  scan reports the branch it tracked — at least the residual and the
  distance from the seed per point, so a jump between branches is visible —
  and `equilibrium` takes a domain constraint, since a negative population
  is not a state of the model. The docstring warns about folds ending a
  branch and should warn about this, which is the commoner way to get an
  empty result.
- [ ] **P3.94 — A degenerate Hopf prints as "supercritical", so the word
  that reaches the reader is the one the object itself says does not
  hold.** Found 2026-12-20 on the same scan. `Bifurcation.degenerate` is
  true whenever `|coefficient| < _DEGEN_TOL` and is exactly the flag that
  says the classification fails, but `__str__` picks its tag from
  `supercritical`, which reads only the coefficient's sign. A Hopf with
  `l1` = -3.9e-10 therefore renders as `Hopf(param=0.2383, omega=0.101,
  l1=-3.9e-10, supercritical)` while `degenerate` is true in the same
  object, and a reader who prints the result rather than destructuring it
  gets a definite classification from a scan that refused to make one.
  Reported in a study write-up here before the flag was looked at. *Fix:*
  `__str__` reads `degenerate` first and says so; the tag only names
  super- or subcritical where the coefficient is large enough to mean it.
