# Fixed problems

Defects from `known-problems.md` that are closed. They live here and not there
because that file is the worklist — what is still wrong — while the reviews and
the diary still cite these ids, and a citation has to resolve. Code cites no id
at all: a fixed line states its reason in words.

Moved 2026-09-07. Newest last, in the order they were filed.

- [x] **P0.23 — `coupling_mode="interpolated"` interpolates only the
  *immediately preceding* group; every earlier group stays frozen while the mode
  reports as interpolated.**
  Measured 2026-08-31: bit-identical to `frozen` at `macro_dt` 3.5 / 1.75 /
  0.875, five significant figures, all four observables.
  `_effective_coupling` passes an explicit mode straight through and
  `_run_scan_continuous` sets `interp = coupling == "interpolated" and
  n_groups > 1`, which was true — so it was requested and enabled, and produced
  no difference.

  *Mechanism traced 2026-08-31 (external systems review), and it is one line.*
  `scheduler.py:1253-1262`, inside `_run_scan_continuous`'s `body`, builds
  `_InterpFill(..., idx=write_idxs[gi - 1])` and reassigns `prev = (t_start,
  t_next, gy)` every iteration. So `_InterpFill` (`scheduler.py:248-261`) only
  ever carries group `gi-1`'s trajectory and only re-fills group `gi-1`'s
  columns; groups `0 .. gi-2` are supplied by `_FrozenFill`'s constant. The
  eager path has the identical defect — `prev_idxs = group_write_idxs[gname]`
  is reassigned per group at `scheduler.py:810`.

  Three continuous processes; A a 6 rad/s oscillator, C integrates A, B
  independent. Same composite, same `macro_dt=2.0`, only the *grouping* differs;
  reference is a `macro_dt=10/2048` solve, y(10) = -0.0576600435:

  ```
  grouping                                    frozen y(10)     interp y(10)     identical?  interp err
  {gA:[drv], gC:[dvn]}       edge adjacent    -1.722649856820  -0.051501993040  no          10.68 %
  {gA:[drv], gB:[mid], gC:[dvn]} non-adjacent -1.722649856820  -1.722649856820  bit-identical 2887.60 %
  ```

  Inserting one *unrelated* group between the driver and the driven turns
  interpolated coupling into a bit-exact no-op and multiplies the error by 270×.
  That reproduces this entry's original signature exactly, and it is consistent
  with P0.6 having measured interpolated working (1.7% vs 20.9%) on a
  configuration where the driving edge happened to be adjacent.

  **A design defect, not just a bug.** `auto_groups` clusters by timescale and
  `_order_by_coupling` topologically sorts, but nothing ties *adjacency in the
  group order* to *where the coupling edges are*. The coupling representation
  was written as if the group sequence were a chain; it is a DAG. A topologically
  valid ordering can place any number of groups between a driver and its
  consumer, so adding a fourth model to a working three-model composite can
  silently switch a previously-interpolated edge to frozen, with no diagnostic.
  *Fix:* (1) keep **one interpolant per group**, not one for `gi-1` — accumulate
  `prev` into a list and build the fill from every already-solved group's samples
  this window; the samples are already computed and already a static shape
  (`n_save`), so this costs memory, not compile shape (~1 day including the eager
  path). (2) Make `_effective_coupling`'s verdict **per edge**, not per run
  (`scheduler.py:1074` decides for the whole run from the existence of *any*
  forward cross-group edge), and put the resolved per-edge mode into
  `SchedulerResult.stats` so "interpolated" is an observable fact rather than a
  requested flag. (3) Regression test: insert an inert group between a driver and
  its consumer and assert the interpolated result is unchanged. Today it fails.
  **Bears on P0.2.** That entry calls the Strang/Lie order study "unseparated"
  between NF-κB's oscillation breaking Strang and the P0.20 span-truncation fix.
  There is a third candidate it does not list — whether the NF-κB edge was
  adjacent in the group order in each configuration. Separate it before designing
  around either.
  **Side effect worth knowing.** `coupling_mode="interpolated"` also silently
  changes the output grid: `n_save = max(base_out + 1,
  self.coupling_interp_points)` (`scheduler.py:1170-1172`), so an interpolated
  run returns `coupling_interp_points` samples per macro window regardless of
  `save_dt`. In the measurement above, `macro_dt=save_dt=2.0` gave 6 points
  frozen and 76 interpolated over the same span. A coupling knob should not
  change the shape of the answer.

  **Fixed 2026-09-05.** Both paths now accumulate every group solved in the
  window instead of carrying only the previous one. The groups share the window
  and its save grid, so their dense outputs concatenate into a single
  interpolant — one gather, no per-group loop in the fill. Sites:
  `_run_scan_continuous`'s body (scan) and the eager Lie loop.

  Measured on the P0.23 shape — driver, inert group, consumer, so the driving
  edge spans two positions:

  ```
    grouping  macro_dt         frozen         interp   identical?
    adjacent      2.00   -0.143982589   -0.005120877        False
      spaced      2.00   -0.143982589   -0.005120877        False   (was True)
  ```

  Against a converged reference of -0.005296, the spaced case goes from
  **2618% error to 3.3%**. `spaced` and `adjacent` now agree, which is the
  invariant: inserting an unrelated group must not change the answer.
  Regression tests: `test_interpolated_coupling_survives_an_inert_group_between`
  (both paths) and `test_interpolated_beats_frozen_on_a_non_adjacent_edge`.

  *What interpolation is worth, now that it works* — observed convergence order
  on a two-group split, error vs a converged reference:

  ```
                scheme       2.0       1.0       0.5      0.25     0.125
   feed-forward, lie/frozen   7.2387%   0.6084%   3.6330%   1.9266%   0.9860%
   feed-forward, lie/interp   0.0149%   0.0010%   0.0003%   0.0004%   0.0007%
   feedback,     lie/interp   1.5223%   1.5186%   2.7933%   1.9326%   1.0210%
  ```

  On a **DAG** interpolation does not reduce the splitting error, it removes it:
  the error floors at ~1e-6 relative, which is solver tolerance, not splitting.
  On a **cycle** it reverts to first order (p ~ 0.9) because the backward edge
  still reads a stale value — that residual is what waveform relaxation (P0.47)
  exists to remove, and it is now measured rather than asserted.

- [x] **P0.5 — `_substitute` overwrites `eqx.tree_at` edits on fitted
  `ParameterRef`s.** *Fixed 2026-08-23.* `CalibrationProblem` snapshots each
  fitted field at construction and `_substitute` raises on an edit it would
  overwrite, pointing at `with_overrides` — the single route for changing any
  parameter, fitted or not, by fittable name or by `<process>.<field>` address.
  Overrides are applied last, so they outrank both the fitted iterate and the
  composite's own value; no caller has to know which list a parameter is in.
  Verified on the multi-hallmark demo: zeroing `mtor_nfkb.k_act` — one of the three edges
  the review ablated — raises when edited in the pytree, and via `with_overrides`
  moves the control arm 0.924 relative against the review's 2.7×10⁻¹³. Editing a
  field nobody fits is untouched and still reaches the solver.
  **Still open:** the mitochondrial panel's "loop gain 3×10⁻⁴" claim was
  possibly produced this way and needs re-measuring.
  Original report: any ablation done by editing the pytree is silently undone,
  so an edge appears dead when it is live. This produced a wrong finding in
  review (three edges measured at 2.7×10⁻¹³; true gains 1.85, ≤0.185, 0.0077).

- [x] **P0.6 — Group execution order came from timescale, so cross-group edges
  ran backwards and interpolated coupling was unreachable.** *Fixed
  2026-08-25.* `auto_groups` still clusters by timescale; `_order_by_coupling`
  then topologically sorts the groups so one runs after whatever drives it,
  keeping timescale order on a cycle. The multi-hallmark demo's dp14/gz06 group now
  precedes nfkb, `_effective_coupling` returns `interpolated`, and NF-κB reads
  an interpolant of its driver instead of a staircase.

  Measured on `nfkb/IkBat` against a `macro_dt=0.109` reference:

  | `macro_dt` | frozen | interpolated |
  |---|---|---|
  | 3.5 (shipped) | 20.9% | **1.7%** |
  | 1.75 | 15.2% | 1.7% |
  | 0.875 | 12.6% | 3.4% |

  Correct ordering at the shipped step beats frozen at a 4× smaller step, at no
  cost. An outside reviewer independently measured ~20% at `macro_dt=3.5`,
  matching the frozen column.
  **Open:** the interpolated column is not monotone (1.7 → 1.7 → 3.4); a
  smaller macro step should not be worse, so either the fixed
  `coupling_interp_points=16` interacts with step size or the reference carries
  error. Not yet understood.
  Original report: `timescale = native_time_seconds`; `auto_groups` sorted by
  it, putting NF-κB first; `_effective_coupling` finds no earlier-writes /
  later-reads pair and returns `frozen`. NF-κB integrated 3.5 days against a
  4-point staircase of its own driver.

- [x] **P0.15 — `conservation_laws` returns rows that are not normalised, so
  `LᵀL` is not a projector.** *Fixed 2026-08-25, in the commit that filed it —
  the checkbox was missed.* Rows come back **orthonormal** via
  `_orthonormal_rows`, on both the declared-stoichiometry and the inferred
  path, and the docstring now states `LᵀL` is the projector onto the conserved
  directions. Guarded by the two tests the fix line asked for:
  `test_laws_are_orthonormal` and `test_projector_step_stays_on_the_leaf`
  (`tests/unit/test_steady_state.py:116,126`), both passing.
  What it replaces: rows mutually orthogonal but with squared norms
  `L Lᵀ = diag(2,2,2,3,2,1)`, so projecting with `LᵀL` — the obvious use, and
  the documented one — silently left the conservation leaf. Cost a reviewer a
  basin scan that looked multistable and was not.

- [x] **P0.41 — EVENT and DISCRETE processes fired in dict-insertion order, so
  a jit/vmap round-trip changed which one fired first.** *Fixed 2026-09-04, in
  the commit that filed it.* Found by asking whether the round-off dependence
  in Stucki 2005 was our defect. It was not — COPASI reproduces that on the
  same file — but the question surfaced this, which is ours.

  `Composite.event_processes()` and `discrete_processes()` preserved
  `self.processes` insertion order. The Scheduler iterates them and applies
  each delta **immediately** (`scheduler.py:1106-1131`), so a later process
  reads the state an earlier one wrote — order is semantic whenever two of
  them touch the same path.

  And the order was not stable. `store.py:120` already documents the hazard for
  `build_initial_store`: *JAX sorts dict keys when it flattens a pytree, so
  `processes` comes back sorted from any `jax.jit` / `vmap` / `eqx.tree_at`
  round-trip.* Measured on a two-event composite inserted as
  `["z_evt", "a_evt"]`: before a round-trip the firing order is
  `['z_evt', 'a_evt']`, after `jax.tree_util` flatten/unflatten **and** after
  `eqx.tree_at` it is `['a_evt', 'z_evt']`. So a solo run and a jitted or
  batched run of the same composite could fire interacting events in opposite
  orders and reach different states — the same class of defect as
  `test_batched_matches_solo` under P0.1.

  *Fixed at the container, not the consumers.* `Composite.__init__` now stores
  `processes` name-sorted, so every consumer inherits stable order and the
  hazard is unreachable rather than guarded.

  **That is the actual lesson, and it is why this recurred.** The same defect
  was found and fixed in `build_initial_store` (P0.15-era), where the remedy
  was a local sort at that one call site. `Composite` has **nine** places that
  iterate `self.processes`; before this fix two sorted and seven did not, so
  every new consumer was a fresh chance to reintroduce it — and EVENT dispatch
  duly did. An invariant enforced per call site is not enforced. The first
  patch attempted here name-sorted the two accessors, which would have been
  the same mistake a third time; sorting at construction is what makes it
  structural. Sorted order is also exactly what survives the round-trip, so
  solo and round-tripped runs agree by construction.

  **What this does not fix, and must not be confused with it:** when two
  events are simultaneously satisfiable, *some* order still decides the
  outcome, and the model has not specified one. Sorting makes our answer
  reproducible; it does not make it right. A model in that position is
  rejected at intake by P0.38.

- [x] **P0.42 — The inert-sink heuristic freezes a model's only output.**
  *Fixed 2026-09-05, wiring Kallenberger into the multi-hallmark composite.*
  Three parts: `SBMLProcess.with_unfrozen(*species)` is the explicit opt-out
  (`_frozen_indices` is static, so this rebuilds rather than `tree_at`);
  `Composite` calls `_unfreeze_coupled_sinks` after event expansion, which
  restores any frozen sink another process *reads* — being wired to a reader is
  unambiguous evidence the heuristic misfired, so no call site has to know; and
  the import warning now says the frozen species are unusable as coupling
  sources or reporter observables and names the opt-out, instead of implying a
  tidy-up. Verified on Kallenberger: `tBid` integrates 0 → 186.98 while `Bid`
  falls 224 → 37.02 over the deposit's own 240-minute window, conserving mass
  exactly. Filed 2026-09-04.
  `_frozen_sink_indices` (`sbml_import.py:1218`) freezes
  species that reactions write and nothing reads, so they cannot accumulate and
  wreck the state scaling. The heuristic is self-defeating for exactly the case
  the framework exists to serve: a **source process whose output is a terminal
  product** has, by construction, a downstream-facing species that nothing
  *inside that model* reads.

  Measured on Kallenberger 2014 (BIOMD0000000524): **six** states are frozen
  to zero — `tBid`, `mCherry`, `mGFP`, `PrNES`, `PrER`, `p18inactive` — of
  which `tBid` is the apoptosis-commitment readout and the only thing a
  downstream process would sensibly consume, and four of the others are the
  paper's measured fluorescent reporters. `Bid` falls 224 → 37.02 over 240 min
  while `tBid` stays at exactly 0.0. The mass is recoverable by balance and
  the freeze does warn, but a user composing this to read `tBid` gets a flat
  zero and a log line.

  **There is no opt-out**: `_frozen_indices` is a static field, so `eqx.tree_at`
  cannot reach it and a caller cannot un-freeze a species it means to export.

  *Fix:* the freeze needs an opt-out — a species named as a composition output
  must not be frozen — and the warning should say which species are being
  frozen *and* that this makes them unusable as coupling sources. Better: infer
  from the topology, since a frozen sink wired to another process's INPUT port
  is unambiguous evidence the heuristic is wrong for that model.

- [x] **P0.44 — `native_time_seconds` cannot be set at import, so correcting a
  guessed clock needs `eqx.tree_at` on a private field.**
  *Fixed 2026-09-05.* `process_from_sbml(..., native_time_seconds=60.0)` is the
  front door. The boolean `native_time_declared` is replaced by a three-valued
  `native_time_source` — `"declared"` (the file asserts it), `"supplied"` (the
  caller knows what the file omits), `"assumed"` (the tool default) — which is
  the distinction P0.40 asks for, so a supplied clock is not laundered into a
  declared one. A supplied value that contradicts a declared one warns. Verified
  on Kallenberger: `reconciled_to(86400)` returns 1440, where it returned 86400.
  Filed 2026-09-04.
  `process_from_sbml` takes `timescale` and `parameters` but has no argument
  for the model's native clock, so when a file declares no time unit — which
  is most of them — the only way to supply the right value is to reach into
  the process afterwards. Kallenberger 2014 declares zero `unitDefinition`
  elements; its rate laws are in minutes, so `reconciled_to(86400)` returns
  `time_scale = 86400` where the correct value is **1440**.

  CLAUDE.md records that a wrong clock has cost this project three times.
  A failure with that history should be correctable at the front door.

  *Fix:* `process_from_sbml(..., native_time_seconds=60.0)`, which also gives
  the natural place to record that the value was supplied rather than
  declared — the distinction P0.40 asks for.

- [x] **P0.47 — Timescale splitting cuts feedback loops, silently, with no
  diagnostic and no way to make the split accurate.** Filed 2026-09-05, found
  wiring Kallenberger in.

  DP14 (86400 s) and GZ06 (3600 s) are within `max_ratio`, so the composite was
  **one group** and the Scheduler took the single-solve fast path — the
  `damage_bridge -> dp14 -> gz06 -> p53_cdkn1a` feedback loop was integrated
  exactly. Adding Kallenberger (60 s) pushed the ratio to 1440 and split the
  composite straight through that loop.

  A cycle has no topological order, so whichever group runs first reads the
  other's previous-step value. `_order_by_coupling` **already detected this** —
  `if not ready: # cycle: keep the remaining timescale order` — and proceeded.
  Measured against the exact single-group solve:

  | config | macro_dt 3.5 | 1.75 | 1.0 | 0.5 |
  |---|---|---|---|---|
  | Lie, fast group first (current) | **10.00%** | 3.07% | 1.96% | 1.30% |
  | Lie, slow group first | 14.03% | 2.85% | 1.58% | **0.77%** |
  | Strang | 72.0% | — | 29.2% | 8.8% |
  | Lie + `adaptive_dt` | 65.2% | — | 38.6% | — |

  CDKN1A@14 is the casualty at the demo's own step: 23.44 against 26.03
  converged — the same reporter P0.2 names, for the same reason.

  **Nothing available today fixes it.** Group order changes it by <2x and
  reverses sign with `macro_dt`. Strang is 7x worse (see P0.2). `adaptive_dt`
  is 6-20x worse (P0.49). `coupling_mode="interpolated"` is bit-identical to
  `frozen` — **and that reading was wrong on both counts, corrected
  2026-09-05.**

  It was P0.23 after all. The bit-identical result came from a *three*-group
  composite whose driving edge was non-adjacent, so the interpolant (which
  carried only the previous group) never reached it. Cyclicity was a
  coincidence of that composite, not the cause. With P0.23 fixed, interpolated
  and frozen differ on a cycle and interpolation is worth roughly half the
  error — 11x at the coarsest step:

  ```
    macro_dt   frozen err   interp err
       2.000       7.127%       0.651%
       0.500       3.811%       1.911%
  ```

  The reasoning was wrong in principle too: a cycle only denies an interpolant
  to the group that runs **first**. Every later group has the earlier groups'
  freshly-computed trajectories available over the window. A cycle disables
  half the interpolation, not all of it.

  **Strang is not 7x worse either** — it was measured outside its asymptotic
  regime. Observed order from successive halvings over `dt` 0.5 -> 0.25 ->
  0.125 is **p = 2.33 then 2.07**, second order as designed. It is useless
  above `dt ~ 1.0` (8.9%, 8.0%), then falls to 0.199% at 0.5; at `dt = 0.125`
  it is **0.0094% against Lie's 0.986%, 105x better**. The driver's period is
  ~1.05, so at `dt >= 1` no splitting scheme is asymptotic — and the table
  above samples 3.5/1.0/0.5, almost entirely that band. P0.2 needs the same
  correction.

  So "nothing available today fixes it" is false. What remains true is that the
  cycle's backward edge holds the scheme at first order (p ~ 0.9 measured), and
  that is what waveform relaxation removes.

  *Not fixed by merging the groups.* That was the first attempt and it is an
  avoidance: multi-rate splitting is the capability being demonstrated, and a
  composite whose biology is feedback-coupled is exactly the case it has to
  serve. Backed out; `auto_groups` keeps the split and now warns, and
  `Composite.cyclic_group_sets()` reports which group sets a cycle runs
  through so the condition is queryable rather than folklore.

  **Fixed 2026-09-05: `Scheduler(waveform_sweeps=k)`.** Suggestion #4 built.
  Each macro step re-solves the window k times; within a sweep, group `gi`
  reads groups before it from *this* sweep and groups after it from the *last*
  one. That second half is what a one-pass Lie split never has, and it is
  exactly the backward edge of the loop.

  Measured on a two-group cycle, error vs a converged reference, and the
  observed order from successive halvings:

  ```
              scheme       2.0       1.0       0.5      0.25     0.125
  lie / interpolated   1.5223%   1.5186%   2.7933%   1.9326%   1.0210%
    observed order p      0.00     -0.88      0.53      0.92
         waveform x2   0.0556%   0.0215%   0.0057%   0.0011%   0.0003%
    observed order p      1.37      1.93      2.41      2.03
  ```

  **Error drops 27x at `macro_dt` 2.0 and 3400x at 0.125**; eager path 17x / 71x.

  *What the sweeps do and do not buy — corrected after checking convergence
  properly.* The iteration **does** reach a fixed point: at `macro_dt` 0.25 the
  sweep-to-sweep change is exactly 0 by k=8, and k=2 is already within 2% of
  the converged answer.

  ```
    sweeps        error   change vs prev sweep
         1    1.932600%
         2    0.001063%             1.9315364%
         4    0.001041%             0.0000226%
         8    0.001041%             0.0000000%
  ```

  But the fixed point is **not** the exact solution — it sits at 0.001041%
  against a ~1e-4% solver floor. The residual is the *interpolant's* sample
  count, not the splitting: at the converged k=8, varying
  `coupling_interp_points` moves it directly, while more sweeps do not.

  ```
   interp_pts        error (k=8, macro_dt 0.25)
            8    0.006022%
           16    0.001041%   <- default
           64    0.000439%
          128    0.000384%
  ```

  So the two knobs are separable and both are needed: **sweeps remove the
  stale-edge error, interpolation points set the floor they converge to.**
  Reporting this as "second order" was a mis-read — the observed p ~ 2 is the
  floor's own scaling, not a convergence rate of the iteration.

  *Not verified:* at `macro_dt` 1.0 the sweep-to-sweep change **grows**
  (0.0013% -> 0.0026% -> 0.0056% over k=4/8/16) rather than contracting, so the
  iteration does not cleanly converge at coarse steps. Whether that is
  contraction failure or interpolation noise is untested.

  On a **feed-forward** composite it is bit-identical to one pass, correctly:
  with no cycle there is no stale edge to converge, so the extra passes cost
  k x and buy nothing. Default stays `waveform_sweeps=1`; use
  `Composite.cyclic_group_sets()` to decide where it is worth paying.

  A fixed sweep count rather than the suggestion's `until residual < epsilon`:
  a data-dependent `while` inside `lax.scan` is not reverse-differentiable, and
  end-to-end differentiability is a hard invariant. `coupling_mode="frozen"`
  with `sweeps>1` **raises** — a frozen fill is the same constant every sweep,
  so it would cost k x and change nothing.

  *Fix:* **waveform relaxation — already designed, as suggestion #4 in
  [crossgen-suggestions.md](crossgen-suggestions.md)** (~40 lines wrapping the
  existing Lie loop, Anderson acceleration ~30 more). This entry is what that
  suggestion was waiting for: a measured trigger and cost. The condition is
  narrower than "one-pass Lie loses cross-coupling" — splitting is fine on an
  acyclic group DAG, and only a **cycle spanning groups** forces a permanently
  stale edge, so `cyclic_group_sets()` says where to spend the iteration and
  where to skip it.

  Two constraints recorded there and not in the original pseudocode: a
  residual-tested trip count needs `lax.while_loop`, which is **not
  reverse-differentiable**, so it would foreclose Calibrator unless #6 (IFT at
  sync boundaries) lands with it; a *static* sweep count unrolls, differentiates
  and keeps one compiled executable. Land with P0.23 — same two functions.

  Until then, size `macro_dt` from the table above whenever
  `cyclic_group_sets()` is non-empty.

- [x] **P0.58 — FIXED 2026-09-06. `build_initial_store` compared port initial
  values with exact equality, so a 1e-26 difference blocks the import outright.**
  Filed 2026-09-06. **Stop rule fired**: the triage reported EXPLODING and
  `sbmltoodejax` integrated the same model bounded.

  Dwivedi2014 (BIOMD0000000534-537) is a curated IL-6 QSP model — 41 species,
  71 reactions, 51 parameters, 100% ontology coverage — and the only deposit
  found in a 119-model screen that emits IL6 kinetically. All four arms
  **reject**. The reason is not numerical:

      ValueError: dwi/mwf345ed7a_... is claimed by 5 ports of the same role
      with differing initial values [0.0, 1e-26]

  Four SBML `<event>`s assign the same species; each expanded event port
  declares an initial value, and `store.py:159` rejects on
  `np.all(a == b)` (`_same_default`, `store.py:183`). The values differ by
  **1e-26** against a trajectory whose `max|y|` is 234 — 1e-28 relative. That
  is a CellDesigner export artefact, not "a modelling decision", which is what
  the error message calls it.

  Declaring the value by hand makes all of them run, bounded and finite:

  | model | with `Composite(initial={...: 0.0})` |
  |---|---|
  | BIOMD0000000534 | RAN, finite, `max|y|` = 234.6 |
  | BIOMD0000000537 | RAN, finite, `max|y|` = 703.8 |
  | BIOMD0000000873 | RAN, finite, `max|y|` = 1.4e5 |

  *Two candidate fixes, and the second is the one:*
  (a) compare within a tolerance — a patch, and the tolerance is unit-dependent
  (1e-26 M is a legitimate concentration);
  (b) **an event-assignment port should not declare an initial value at all.**
  An event writes its target when it fires; it does not own where the target
  starts. The owning species does. Under (b) there is no disagreement to
  tie-break and no tolerance to choose.

  Note `_same_default`'s docstring says it "drives a warning and nothing else",
  which the raising call site contradicts.

  **Fixed** by (b): `SBMLEvent.ports_schema` gives a species target
  `default=None` — the abstain the `Port` docstring already documents for
  exactly this case — and keeps the published value for a parameter target,
  which has no other owner. All four Dwivedi arms now **PASS** with
  `rest_residual` ~1e-15. Covered by `tests/unit/test_sbml_events.py`, which
  did not exist: `sbml_events` had no tests at all.

- [x] **P0.59 — FIXED 2026-09-06. The numerical screen reported a construction
  failure as EXPLODING with `max|y| = inf`.** Filed 2026-09-06, found alongside P0.58.

  Dwivedi2014 never reached a solver: `Composite.initial_state_vec` raised, so
  no trajectory exists. The screen recorded
  `EXPLODING + TOLERANCE-SENSITIVE max|y|=inf tol-rel-diff=inf` and rejected on
  it. A model that never ran cannot have exploded, and "exploding" sends the
  reader to solver tolerances instead of to the one-line construction error.

  The FRAMEWORK-SUSPECT annotation did fire and did say `sbmltoodejax
  integrates it bounded` — that annotation is the only reason this was caught,
  and it is doing more work than the verdict it qualifies.

  **Fixed:** `ScreenReport.did_not_construct`, set by building the composite
  in its own guarded step before the tight/loose solves, carrying the
  construction exception instead of sentinel infinities. Same family as the
  three `screen_produced_species` defects fixed the same day: a confident
  verdict about something that was never examined.

- [x] **P0.64 — FIXED 2026-09-06. A combinatorial propensity used as an ODE
  rate law goes negative, and it is machine-checkable.** Third occurrence.

  A rate law of the form `k*x*(x-1)*0.5` is a **Gillespie propensity**: the
  number of distinct pairs among `x` molecules. Integrated as an ODE it is
  negative for `0 < x < 1`, and small pools sit there.

  | deposit | rate law | consequence |
  |---|---|---|
  | Hui 2016 | `kdimerAlk5 * Alk5 * (Alk5 - 1) * 0.5` | mean-field wrong by `1/Alk5`, 3.3% at its own 30.5 molecules |
  | Proctor 2013 | `kdimercJun * cJun_P * (cJun_P - 1) * 0.5` | `cJun_dimer` reaches **-3.302e-4**, invariant to the sixth significant figure across rtol 1e-3…1e-10 — structural, not numerical. Persists 14 days and inverts seven transcription rate laws that read it linearly. |

  Both papers say why: they wanted stochastic *and* deterministic runs from one
  file. So the deposit is faithful and the defect belongs to the modelling
  choice — which is exactly what P0.57's stochastic-intent check is about,
  reached from the rate laws instead of the units.

  **Fixed:** `intake.combinatorial_propensities` scans the kinetic laws for
  an `x*(x-1)` factor where `x` is a species, and `triage_process` reports it
  with the mean-field correction. One pass over the MathML, no solve.
  Measured: Hui 2016 `Alk5Dimerisation` 1 hit, Proctor 2013 `cJunDimerisation`
  1 hit, Dwivedi 2014 0 hits. Reports rather than blocks — a deposit written
  for Gillespie is a legitimate object, and P0.57 is the check for whether it
  should be an ODE at all. Covered by `tests/unit/test_propensity_scan.py`.

- [x] **P0.66 — FIXED 2026-09-07 (`<log/>` with a base rewrites to `ln/ln` in `_preprocess_sbml`; Konrath 2020 imports). `log10()` in a rate law fails the import outright.** Filed
  2026-09-06. `MODEL2004300002` (Konrath 2020, p53/ATM/Wip1, 7 species)
  rejects with `calls function(s) outside sbmltoodejax's mathFuncs table:
  log10()`. `log10(x)` is `log(x)/log(10)`; the pre-processing that already
  flattens function definitions can rewrite it. Same class as P0.63 — a
  curated-quality deposit lost to a one-line translation gap.

- [x] **P0.67 — FIXED 2026-09-07. A batched `y0` was refused whenever the
  composite held a DISCRETE process.** The eager loop gathered a process's
  port view with `state[i]` and scattered its delta with `state.at[idxs]`,
  both leading-axis on a `(batch, n_vars)` state, so the guard refused the
  batch outright. Both now index the trailing axis; a delta entry is a scalar
  (every member) or `(batch,)` (one per member). The regression exposed a
  second one on the continuous side: `_FlatRHS` stacked a state-independent
  derivative (a constant source returns a scalar) next to a per-member one and
  failed on the stack, so any batched run with a constant source was already
  broken. Every piece is now broadcast to the batch shape before the single
  scatter, a no-op unbatched. EVENT processes were refused for the same
  reason one layer up: `condition` was reduced through Python `bool`, one
  verdict for the whole batch. The edge is now computed per member
  (`cond & ~was_active` as arrays), the handler's delta is masked to the
  members that fired, and `EventRecord.members` carries the mask.
  Regressions: `TestSchedulerBatchedGuards::test_batched_y0_with_discrete_matches_solo`
  and `::test_batched_y0_with_event_matches_solo`.

- [x] **P0.69 — FIXED 2026-09-07. Any `<root/>` in a rule failed the import: sbmltoodejax's function table maps `sqrt` to the misspelt `no.sqrt`, so the generated code raised `NameError` at the first assignment rule. `_preprocess_sbml` now rewrites roots as powers (and logs with a base as `ln/ln`), and the cache is versioned so old translations are redone. Erguler 2013 imports (38 species, 87 parameters, FLAG: not at rest) and its Goldbeter–Koshland `piecewise` evaluates to the hand computation at three PERK levels.** Originally filed as a piecewise failure:
  Filed 2026-09-07. BIOMD0000000446 (Erguler 2013, unfolded protein response,
  27 species) is the only kinetic ER-stress deposit in any repository and its
  readouts move in the benchmark (DDIT3 +0.23/+0.54, ATF3 +0.37/+0.74). Its
  eIF2α rule uses a Goldbeter–Koshland function written as a piecewise that
  sbmltoodejax cannot translate. Same class as P0.63/P0.66: a translation
  gap, not a modelling one.

- [x] **P0.16 — `bifurcation.equilibrium` and `hopf_scan` report zero equilibria
  for any model with a conserved moiety.** *Fixed 2026-08-28.* `equilibrium`,
  `spectrum`, `critical_eigenvalue`, `first_lyapunov_coefficient`,
  `fold_coefficient` and `codim1_scan` all take `laws=`. With it the Newton
  runs on the pinned residual (`steady_state.pin_conserved`, one definition
  shared with `steady_state`) and the spectrum is read on the leaf tangent
  space (`steady_state.leaf_basis`). Without it a singular Newton step now
  logs what is wrong instead of returning `None` in silence.
  On DallePezze (6 laws over 23 states) the search returns the
  late-senescence fixed point — SA-β-gal 9.0315, DNA_damage 7.2781, ROS 19.9426
  — and the spectrum splits into the 6 conserved zeros and 17 real modes at
  max Re λ = −0.072969, reproducing the referee's hand-derived −0.0730.
  The second half — real crossings, which is every crossing in that model —
  is covered by `codim1_scan` replacing `hopf_scan`: detection is by change in
  unstable dimension rather than by watching one complex pair, a vanished
  branch is bisected and kept only if the critical eigenvalue really reached
  zero, and each crossing is classified fold or Hopf with its normal-form
  coefficient plus, for a fold, the parameter transversality that separates a
  saddle-node from a transcritical or pitchfork crossing.
  Regression: `test_bifurcation.py` — the analytic two-state moiety, the
  DallePezze endpoint, and the three real normal forms.
  **Remaining limit** (documented, not a defect): continuation is plain
  Newton, so a branch is followed only until it folds. Where a fold joins two
  *stable* branches, Newton steps across to the other arm and the scan sees
  no change; tracing a full hysteresis loop needs a multi-seed sweep per
  parameter value.

- [x] **P0.24 — `write_param` undid the array coercion, so every parameter
  value recompiled.** ✓ External project, 2026-08-29. `write_param`
  (`process.py:82`) is `eqx.tree_at` throughout, and equinox skips
  `__check_init__` on `tree_unflatten` — which `__check_init__`'s own docstring
  states. So construction coerced floats to arrays and the *supported setter*
  handed them straight back as Python floats: static leaves, one compile per
  distinct value. Measured 2.5–2.7 s per `with_params` call at N=1,000 under
  `jax.log_compiles`; compile counts for values 0.02/0.05/0.02 were 1/1/0 with a
  float and 0/0/0 with `jnp.asarray`. This is the exact invariant CLAUDE.md's
  "structure is static, values are traced" exists to protect, on the route P0.9
  added to be the one supported way to set a parameter.
  **Why the guard missed it:** `test_parameter_change_does_not_recompile` built
  its sweep with `eqx.tree_at(..., jnp.asarray(r))` — applying the coercion
  inside the test, so it exercised the hand-rolled route `write_param`'s
  docstring tells callers not to use, with the defect pre-fixed.
  *Fixed 2026-08-29:* `write_param` coerces through `_as_traced`;
  `test_with_params_yields_a_traced_array` and
  `test_with_params_sweep_does_not_recompile` go through the public route with a
  plain Python float, and both fail without the fix.

- [x] **P0.25 — An unrecognised topology entry is skipped silently, and it
  decides splitting order.** ✓ External project, 2026-08-29, found by running
  rather than by grep. `scheduler.py:1068` passes over a topology entry it does
  not recognise without warning, and that loop determines group ordering and
  frozen-vs-interpolated coupling. A composite half-migrated to any new port
  form therefore runs, returns finite numbers, and has mis-ordered its
  operator splitting. *Fixed 2026-08-29:* raises on an unrecognised entry, which also makes a
  port-representation migration safe to do incrementally.

- [x] **P0.21 — A coupling edge could be dead, saturated or sign-inverted and
  only warn.** ✓✓✓ Found across all three NF-κB reviews, 2026-08-31, and the
  fourth instance of the same pattern: the framework printed a correct warning
  and nothing acted on it. `psi_bridge` sat at `K = 52` against a driver
  reaching 27.18 for the whole of its life; `ikkbeta_nfkb` activated on
  `dp14/IKKbeta`, which is **higher in control (33.65 / 22.3 / u=0.1106,
  three reviewers) than in DDIS (22.44 / 18.0 / u=0.1038)**, so it fired
  hardest where the perturbation was absent.

  *Fixed 2026-08-31:* `check_hill_gates` now **raises**. A gate outside its
  driver's realised range and an activating edge whose driver is higher in
  every reference condition than in any perturbed one are both definite
  defects — no value of `K` repairs a sign — and a warning about a definite
  defect is a warning nobody acts on. `allow_dead_edges=True` is the hatch,
  mirroring `allow_unidentifiable`. Both checks reuse the operating ranges
  `check_hill_gates` already computes, so they cost nothing extra. The
  composite as it stood on 2026-08-30 would now refuse to construct, twice.

- [x] **P0.22 — Ihekwaba 2004 removed from the multi-hallmark composite.**
  ✓✓✓ Refereed by all three panel agents (`docs/review-ihekwaba2004-wetlab.md`,
  `docs/review-nfkb-maths.md`, `docs/review-nfkb-physics.md`). The deposit
  itself is sound — maths returned "accept", and the undeclared time unit turned
  out to be seconds, confirmed three ways (58/64 constants are Hoffmann 2002 ÷
  60; period 98 min against a measured ~100). What failed was every seam:

  - **Inert.** 19/24 with both edges live, ablated, or ×10; bit-identical arms
    when ablated.
  - **Driven, not perturbed.** `v64` is an IKK sink with no source anywhere, so
    the edges supplied 100% of the module's IKK; solo it decays to 1.3e-14, and
    `[IKK]* = u/10.368` predicts all three arms to <1%. A 24-state oscillator
    collapsing to a one-dimensional static curve.
  - **Backwards edge** (P0.21 above).
  - **No SASP.** Its only NF-κB-inducible transcript is its own inhibitor — no
    IL6, CXCL8, IL1A, CCL2 or MMP — so it could not emit what the data actually
    moves: **CCL2 +3.05, CXCL1 +2.68, ICAM1 +2.55, IL8/IL6 +1.73** log2FC at
    D14, nine SASP genes above the 96th percentile of 23,104.
  - **Wrong reporter class.** NFKBIA flips sign (−0.36 at D07, +0.32 at D14) —
    IκBα is the early, dose-independent, pulse-tracking target, while the SASP
    genes are the late persistence-requiring class.

  *Consequences of the removal, all measured:* the composite drops to
  **16/20 against an 18/20 majority null** (it had tied at 19/24), because
  NFKBIA had been supplying **3 of the 5 correct down-calls by predicting
  "down" constantly** — scoring like a null while being one. Only **2 negative
  calls remain in the whole evaluation set**, so specificity is estimated from
  n=2 and the metric can no longer discriminate. Fixing that needs reporters
  with real dynamic range in both directions; the data offers an obvious
  down-program — **MKI67 −3.60, TOP2A −3.57, BUB1 −3.28, CCNA2 −3.10, LMNB1
  −2.79**, nine cell-cycle genes below the 1st percentile.

  *Unexpected and load-bearing:* dropping 24 states took the composite from
  three timescale groups to **one**, so it now uses the single-group fast path.
  No operator splitting, no `macro_dt` (verified: bit-identical across an 8×
  refinement), and therefore **P0.2's 17% Lie error and P0.20's span truncation
  no longer apply to it**. Every day-14 number produced while it had three
  groups carries that splitting error.

- [x] **P0.20 — The multi-group scan silently ran a shorter span than it was
  asked for.** ✓✓ Found 2026-08-30 by the NF-κB physics review, reproduced on a
  two-process toy. `scheduler.py:1121` sized the fixed-length `lax.scan` as
  `int(round((t1 - t0) / macro_dt))`, i.e. the *nearest* whole number of macro
  windows rather than enough to reach `t1`. The scan body already clamped its
  last window (`jnp.minimum(t_start + macro_dt, t1)`), so a short final window
  was supported — only the count was wrong. Nothing raised.

  The multi-hallmark demo sat exactly on it: `t_start=-1.0`, `t_end=14.0`,
  `macro_dt=3.5`, so `round(15/3.5) = 4` windows covered 14.0 of 15.0 and the
  run **stopped at t = 13.0**. Every day-14 reporter was the day-13 value, read
  by `jnp.interp` clamping to the last sample — and all five of the run's sign
  errors were at day 14 while both day-7 panels scored 6/6. Rounding could
  overshoot as easily as undershoot; only the sequential path was safe, because
  it steps `while t < t1 - _TIME_EPS`.

  *Fixed 2026-08-30:* add a window when the rounded count does not reach `t1`.
  The three sibling `round()` sites are fine and were checked — `_save_grid`
  uses `linspace(t0, t1, n)`, which pins both endpoints whatever `n` is; the
  subsample stride re-appends `n_macro` explicitly; the discrete-firing check
  floors with an exact-alignment branch. Guarded by
  `TestSpanIsCoveredWhenMacroDtDoesNotDivideIt`, which asserts the *integrated
  value* as well as the endpoint, since a run can label its last sample `t1`
  while having integrated less.

  **It did not change the headline.** Re-scored, the composite is still 19/24;
  every day-14 value moved further in the relaxing direction and no sign
  flipped, so "the model produces an acute response and no durable senescent
  state" is reinforced rather than overturned. Day-7 values moved ≤0.4%, from
  the macro-window boundaries shifting — which incidentally bounds the Lie
  splitting error here at well under a percent.

- [x] **P0.19 — A device OOM is reported as a tracing failure and answered by
  choosing the wrong solver.** ✓ External project, 2026-08-29.
  `scheduler.py:1490` catches bare `RuntimeError`, and
  `issubclass(JaxRuntimeError, RuntimeError)` is `True`. An OOM inside
  `stiffness.py:112` at 10,001 store paths was swallowed and
  `scheduler.py:1503-1518` logged *"cannot measure group stiffness under tracing
  (grad/jvp/vmap)"* with no tracing in progress, then degraded every group to
  `Kvaerno5` — routing the composite onto a dense 10,001×10,001 Newton solve it
  had just proved it could not allocate. The measured spectral abscissa is flat
  at 20 (pure neural) / 70 (mixed) across N=100…3,000, so `Tsit5` is correct at
  every N. The remedy the message suggests, `warm_up`, is the call that failed.
  *Fixed 2026-08-29, verified by measurement:* `stiffness.py` raises a named
  `StiffnessNotConcrete` (a `RuntimeError` subclass) at both sites and the
  scheduler catches that, so resource errors propagate. Re-running the N=10,000
  probe, the same `RESOURCE_EXHAUSTED` now surfaces from `analyze_groups`,
  `scheduler_warm_up` and `scheduler_run_eager` instead of being reported as a
  cold trace, and solver routing is absent rather than a wrong `Kvaerno5`. Narrowing the `except` by ordering would have kept
  the discrimination-by-coincidence: in JAX 0.10 every *tracer* error is a
  `TypeError`, and the `RuntimeError` the scheduler wanted was one
  `stiffness.py` raises deliberately.

- [x] **P0.26 — A batched `y0` writing an ASSIGNED path is silently ignored.**
  ✓ External project, 2026-08-29. Four distinct per-member setpoints written
  into a batched `y0` produced an endpoint spread of exactly 0.0 with no
  warning: the path was ASSIGNED, so `composite.py:169` overwrites the column
  from the process parameter on every RHS call. A population study that varies
  an assigned quantity per member therefore returns one repeated trajectory that
  looks like a legitimate null result.
  *Fixed 2026-08-31.* Reproduced first — four members given setpoints
  0.1/0.4/0.7/1.0 all ended at the process's own 0.5, spread exactly 0.0, no
  warning. `Scheduler.run` now refuses, as one more entry in the existing
  `is_batched` blockers so a caller with several batching problems gets one
  message, and it names the offending path. It fires only when the column
  actually *varies* across members; a uniform value is just the default.
  Regressions in `test_multiscale.py::TestBatchedAssignedPaths`.
  **Known hole:** the check reads concrete values, so it is a no-op when `y0`
  is traced under `vmap`/`jit` — it guards the eager path only, the same shape
  of gap as P0.1.

- [x] **P0.17 — FIXED 2026-09-06. `atol_scale` froze the tolerance on a
  decaying state, and the solve returned 10⁵⁷ with `ok=True`.** ✓✓ From an off-attractor IC on GZ06,
  hallsim returns **−1.53e57** where scipy Radau / LSODA / DOP853 at rtol 1e-10
  all return **+9.9584e-6**, at every horizon ≥ 100 with `macro_dt ≥ 100`:

  ```
  t_end ≤  50   hallsim  9.98e-06   scipy 9.9584e-06   agree
  t_end = 100   hallsim -4.749e+03  scipy 9.9584e-06   ok=True
  t_end = 2000  hallsim -1.530e+57  scipy 9.9584e-06   ok=True
  macro_dt 10 or 1 → correct;  macro_dt 100+ → diverged, ok=True
  ```

  Cause: `scheduler.py:1566`, `atol_vec = max(atol, atol_scale·|y₀|)` with
  `DEFAULT_ATOL_SCALE = 1e-6`. At `x(0) = 13.57` the tolerance on x freezes at
  1.357e-5 for the whole solve — larger than the value x decays to, and 14% of
  the distance to that model's pole at `x = −k = −1e-4`. Confounds separated:
  rtol ±6 orders, `newton_atol` ±8 orders, `dt0` and `max_steps` change nothing;
  pinning `Kvaerno5` fixes it; `atol_scale ≤ 1e-7` is correct.
  **The failure is tolerance-insensitive**, so the loose-vs-tight screen calls it
  converged, and `_guard_result` inspects only diffrax's RESULTS code, never the
  values.
  **The "not currently active" reading was wrong.** Re-found 2026-09-06 from the
  other end — a Dwivedi 2014 review measured `jax.jacfwd` through
  `Scheduler.run` as 0.40% off central differences **from the deposit's own
  IC**, invariant to `rtol` 1e-6…1e-12 and `newton_atol` 1e-6…1e-14. That is
  this entry: not a broken AD path but a correct gradient of a trajectory
  integrated to the wrong tolerance. On a 2-state stiff probe
  (`scratch/2026-09-06-gradient/`) the default cost **4.5% on the value and
  2.6% on the gradient**, resolving a state that had decayed to 1.66e-6
  against an `atol` frozen at 1e-6 — 60% of the answer. It reaches every
  calibration through a stiff group, which is most of them.

  **Fixed by removing the state scaling outright**, not by lowering the
  constant. `rtol` already scales the error allowance by the *current* state,
  which is what `atol_scale·|y₀|` was doing with stale data; `atol` is now a
  true floor near zero, shared by every group. `DEFAULT_ATOL_SCALE`, the
  `atol_scale` argument and `Scheduler._scaled_tolerances` are gone.

  Measured cost of the removal: DP14 34.2 → 38.8 ms, GZ06 26.2 → 27.5 ms, both
  trajectories moving ~1e-5 relative. The DP14 13.3 s → 1.7 s speedup this
  scaling was credited with came from **stiffness routing** (Kvaerno5 over
  Tsit5), which is untouched. After: value error 4.5% → 0.019%, gradient
  2.6% → 0.0054%. Regression test in
  `tests/unit/test_stiffness_routing.py::TestToleranceIsNotStateDerived`.

  *Still open from this entry:* `_guard_result` inspects only diffrax's RESULTS
  code, never the values, so a diverged solve can still report `ok=True`.

- [x] **P0.28 — A cold stiffness cache under `jit`/`grad`/`vmap` crashed with a
  numpy message instead of degrading.** Found 2026-08-30 taking a gradient
  through a perturbation sweep — the first time `Scheduler.run` was called
  inside a transform with an unresolved cache. `stiffness.py:280` did
  `np.asarray(composite.evolved_indices(...))`, and under a transform those
  indices arrive traced, so it raised
  `TracerArrayConversionError: The numpy.ndarray conversion method __array__()
  was called on traced array with shape int32[200]` — uncaught, because it is a
  `TypeError` and the scheduler catches `StiffnessNotConcrete`. The degradation
  path that P0.19 established existed but was unreachable: the raise happens one
  site *earlier* than `_restricted_jacobian`, which is where P0.19 put the
  named exception.
  *Fixed 2026-08-30:* that conversion goes through `_concrete`, so it raises
  `StiffnessNotConcrete` and the scheduler degrades as designed. The shared
  message now names the remedy (`call Scheduler.warm_up(y0) once eagerly before
  differentiating`) rather than describing a Jacobian, since it covers both
  sites.
  **What it cost, measured on the same sweep:** degraded (all groups
  `Kvaerno5`) 571.5 ms/arm; after an eager `warm_up` resolving to `Tsit5`,
  **22.5 ms/arm — 19x.** That is the practical price of P0.1's open half, on a
  real workload rather than the demo.

- [x] **P0.51 — the stop rule fired a second time, on the *continuous* path:
  a parameter sweep re-resolved the solver on every arm.** Measured and
  **fixed 2026-09-05**. Distinct from P0.35, which is the event machinery.

  Hand-rolled `dfx.diffeqsolve` beat `Scheduler.run` by **4.1x and 5.9x** per
  warm arm on BIOMD703 and BIOMD318, with **92 and 166 XLA compiles against 2**,
  at identical solver step counts (37/38.5 and 155/155) and endpoints agreeing
  to 1.2e-7 and 1.6e-9. Same maths, same work.

  **Cause, measured by neutralising each candidate** (stiff 8-state composite,
  6 arms, `HALLSIM_COMPILATION_CACHE_DIR=off`):

  ```
  hand-rolled (one filter_jit)   0.0016 s/arm    7 compiles first / 0 warm
  Scheduler, before              0.0327 s/arm   78 compiles first / 0 warm
  Scheduler, digest neutralised  0.0038 s/arm    1 compile  first / 0 warm
  ```

  The P0.29 parameter digest is **~90%** of it. Keying the stiffness verdict on
  concrete parameter values is correct — the verdict *is* a function of them —
  but a sweep changes a value every arm by construction, so every arm missed
  and re-resolved. The remaining **2.4x** is eager orchestration around the
  compiled core.

  **Calibration was never affected**, contrary to the obvious worry: under
  `jax.grad` the parameters are tracers, the digest abstains, and the warm-up
  verdict is reused. Verified by counting `analyze_groups` calls — **6 optimiser
  steps, 0 analyses**, against 6 analyses for 6 eager arms. (The first attempt
  at that instrument patched `hallsim.stiffness.analyze_groups`, which the
  scheduler binds at import, so it counted zero everywhere and read as "nothing
  happened". Patch `hallsim.scheduler.analyze_groups`.)

  *Fixed:* `run(plan, params_from=composite)` substitutes parameter values into
  a plan's existing resolution, guarded by `structural_fingerprint()` so only
  values may differ. **0.0327 -> 0.0038 s/arm, 8.6x, compiles 78 -> 1** —
  identical to ignoring parameter values, except the caller now *asserts* the
  verdict holds instead of a cache silently assuming it.
  `Scheduler.verify_plan(plan, composite)` measures that assertion and returns
  the groups whose verdict moved; run it against fitted parameters at the end of
  a fit. That closes review open question 3.
  Bit-exactness: 28 reference arrays, **0.000e+00** against HEAD without the
  change.
  **Still open:** the 2.4x orchestration residual, now the whole remaining gap.

- [x] **P1.12 — `screen_process` passes a model sitting 67 384 units/day from
  its own rest state.** *Fixed 2026-08-25.* Fourth failure mode `not_at_rest`,
  reported as a time: `ScreenReport.rest_tau` / `.rest_state` from the new
  public `diagnostics.rest_timescale(composite, y0)`. Flags when the fastest
  state's τ falls below the save interval — that state has relaxed before the
  first sample, so nothing saved is the declared IC. Advisory (does not gate
  `ok`), and a live time-dependent term at t=0 is named in the detail rather
  than counted as disequilibrium, via the new `steady_state.is_autonomous`
  predicate split out of `warn_if_time_dependent`. DallePezze now screens
  `NOT-AT-REST` at **τ = 0.000148 d = 12.8 s on `dp14/Mitophagy`**, matching
  the reviewer's hand-derived 13 s. Added to the intake protocol in
  `CLAUDE.md` beside the other three.
  What it replaces: the screen checked exploding, vanishing and
  tolerance-sensitivity, none of which notice that a declared initial condition
  is nowhere near a steady state. One RHS evaluation would have caught P0.14 at
  import, before any composite was built. Three independent parties — two
  reviewers, an outside calibration agent, and an outside model-building agent
  that chose a 30-day equilibration blind — each hand-rolled this measurement
  because nothing reported it.

- [x] **P2.6 — Three documents describe three different reporter sets**, none
  matching the code. *Fixed 2026-08-23.* All three now state the live set —
  CDKN1A, GLB1, BNIP3, DDB2, MDM2, NFKBIA with their real store paths — and
  `tests/unit/test_gene_reporters.py::TestPublishedReporterTable` parses each
  one and compares it to `MULTI_HALLMARK_REPORTERS`, so they fail rather than
  drift. The two markdown tables sit inside `<!-- reporters:start/end -->`
  markers, leaving prose elsewhere free to name any gene. Also corrected while
  in there: `dataset.md` described the held-out arm as `RAPA_vs_DDIS` against a
  time-matched comparator, where the code runs `RAPA_vs_ctrl` normalised within
  the arm to `ETOPOSIDE_D00`; `calibration.md`'s worked example said the same
  and described summaries as co-solved `RunningIntegral`s, which the multi-hallmark demo
  stopped using in favour of post-hoc zero-phase filters.
  **Found while fixing, not fixed:** `demos/multi_hallmark_hybrid.py:492` reads
  `gz06/x2_integral`, a store path the composite no longer has — that demo
  cannot run.

- [x] **P3.0 — SBML events that assign to a parameter are silently skipped,
  so a constituent cannot run its own published experiment.** *Fixed
  2026-09-04.* `translate_events` keeps a parameter target and records it in
  `_param_targets`; `expand_events` promotes it on the owning process through
  the existing `ImportedODEProcess.with_param_input`, so the assignment
  reaches the rate laws through a store path. The event gets an INPUT read
  port for the target as well, because the handler applies an assignment as a
  delta and needs the current value, and the LATCHED write port starts at the
  parameter's published value rather than zero.
  `expand_events` now returns the promoted owner alongside the event
  processes, and its topology row carries only the promoted-parameter
  entries for the caller to merge.
  Two further defects surfaced on the same path and are fixed with it:
  **a zero delay was read as a delay** (COPASI writes `<delay>0</delay>` on
  every event it exports, so every COPASI model with events was refused for a
  delay it does not have — only a nonzero delay raises now, and a
  state-dependent one still does), and **rule-defined ModelValues would not
  resolve** (COPASI exports a constant as a non-constant parameter plus an
  assignment rule, e.g. `DNAdamagefoci_0 = Gy * FociPerGy`, which was absent
  from the constant table; `fold_constant_rules` folds those to a fixpoint and
  leaves genuinely dynamic rules alone).
  Verified on both models this blocked. Yao 2008 (BIOMD0000000318): `e1`/`e2`
  translate, targets `['S']`. Kollarovic 2016 (BIOMD0000000632): imports
  `[PASS]` with ‖f(y₀)‖/‖y₀‖ = 1.3e-16, and the dose now lands — at 0/5/20 Gy
  `TAF` goes 0.506/2.684/4.861, p21 1.00/3.66/10.31 and CycE-Cdk2 activity
  2.28/0.008/0.00006.

- [x] **P3.12 — A port is structurally a scalar store path, so an N-dimensional
  field costs N ports.** *Closed 2026-08-31.* ✓ External project, 2026-08-29. `Port`
  (`process.py:176-215`) has no shape field, so a Process writing a 10,000-gene
  field declares 10,000 ports and `_port_view` (`composite.py:159`) rebuilds them
  as 10,000 traced scalars on every RHS call. Measured RHS jaxpr size grows at
  **6.00 equations per gene** — 1,631 / 2,831 / 7,031 / 19,031 / 61,031 at
  N = 100 / 300 / 1,000 / 3,000 / 10,000 — against **54, flat at every N**, for
  hand-rolled JAX/Diffrax doing identical maths. At N=1,000 the graph is ~96 %
  `slice` + `squeeze` + `mul`. The whole slope comes from one process; the cost
  is trace and compile, not run (at N=3,000 the reverse pass is 244× on compile
  and 5.9× on run, and the run ratio *falls* with N).
  The per-port work carries real semantics — `idx`, and the `rf`/`wf` unit
  conversion factors — but all three are `eqx.field(static=True)` and therefore
  known at build time, so this is a static contract being re-enforced as traced
  graph nodes on every call.
  *Fix — array-valued ports, prototyped 2026-08-29 in a patched copy:* **243
  jaxpr equations at every N from 100 to 10,000**; at N=10,000 the reverse pass
  goes 304.6 s of trace+compile → 1.13 s (269×), `Scheduler.warm_up` 15.6 → 2.8 s,
  and the endpoint is **bit-exact** through a full Diffrax solve
  (`max_abs_diff = 0.0`). Write semantics survive by measurement: a duplicate
  index inside a block still sums, vector∩vector and vector∩scalar overlaps sum,
  and an EXCLUSIVE clash one element deep raises and names the element —
  provided validation iterates `(port, path)` pairs.
  Two constraints on doing it:
  - **One `ontology` ID for a block breaks merge-or-couple.**
    `analyze_composability` would propose merging two unrelated 10,000-element
    blocks annotated with the same SBO term. Either exclude array ports from
    ontology matching or add an `element_ontology`.
  - **The migration is not incremental until P0.25 is fixed**, because a
    half-migrated composite silently mis-orders its splitting rather than
    failing.
  **Closed 2026-08-31.** A port binds a *list* of store paths:
  `topology[proc][port]` is always a tuple, normalised once in
  `Composite.__init__`, and `Port(elements=...)` declares a block gathered and
  scattered as one slice. Measured on the VCC composite, CPU, against the CPU
  baseline: **871 jaxpr equations at N=300, 3,000 and 10,000 alike**, against
  2,831 / 7,031 / 61,031 — slope 6.00 -> 0.00. At N=1,000 the gradient path is
  **85.2 s -> 8.95 s (9.5x)**, RHS trace 11.8x, grad trace 11.3x. Block and
  scalar spellings agree to exactly 0.0 on store order, initial state and RHS
  output. The LLVM compile wall at N=10,000 is structurally gone. Guarded by
  `test_block_port_rhs_is_flat_in_width` and — because the first scatter
  rewrite silently cost the *scalar* path a broadcast per port —
  `test_scalar_port_cost_per_port_does_not_regress`.
  *Superseded detail — partially addressed 2026-08-29, the multiply half.* Port maps are now
  `(ports, indices, factors)` and `_port_view` does one gather plus one
  elementwise multiply per *process*; the write side stacks once before one
  vector multiply. Framework multiplies went from 2N to **2, independent of N**.
  Re-measured on the same probe: **slope 6.00 -> 4.00 eqns/gene** (1,631->1,342,
  7,031->4,942, 61,031->40,942 at N = 100 / 1,000 / 10,000 — exactly 2N at each).
  At N=1,000 the full gradient path is **107 s -> 70 s** (grad trace 73.71->39.82,
  batch_grad_compile 66.46->51.57). **Run time is unchanged** — XLA already folded
  the identity multiplies — so this is trace/compile only.
  The residual per-gene framework cost is `slice` + `squeeze` — the
  dict-of-scalars interface itself — which only array ports remove. The factor
  arrays this builds are what an array port consumes, so it is a step in, not
  work to unwind.
  **Priority note (written 2026-08-29, superseded):** array ports buy throughput
  but do not change what gets allocated, so they no longer head the queue —
  P3.10's dense Jacobian is what blocks N=10,000 outright. That held until the
  matrix-free stiffness path landed on 2026-08-31; see P3.10.
  Refuted alternative: keeping scalar ports and grouping contiguous index runs
  inside `_port_view` measures 9 equations *worse* than the free fix of eliding
  the identity unit multiply, with an identical slope and `slice` unchanged at
  2,203 — it cannot work while `derivative` receives `dict[str, scalar]`.

- [x] **P0.31 — `derivative()` or `assign()` returning an undeclared port is
  silently dropped.** Found 2026-08-31 (external systems review).
  `_FlatRHS.__call__` (`composite.py:325-331`) iterates `write_map.ports` and
  does `if port not in raw: continue`; nothing checks the converse.
  `assign()` has the same shape at `composite.py:262-264`. Measured — a process
  declaring only `x` and returning `{"x": -s["x"], "typo_port": 99.0}` gives
  `rhs(0, y0) == [-1.]`, the 99.0 contribution gone with no warning. A renamed
  or mistyped port name is the single most likely authoring error and the one a
  generated `Process` will make.
  **Free to fix.** `_FlatRHS.__call__` runs in Python at *trace* time, so a set
  comparison there never enters the jaxpr and costs nothing at runtime:
  `extra = raw.keys() - set(write_map.ports)` → raise naming the undeclared
  ports and the declared set. ~10 lines across `derivative` and `assign`, 1 hour.
  Same rule as P0.4 (`dose_window=None` silently deleting a hallmark dial):
  **an operation that resolves to nothing must say so.** Worth fixing as one
  rule rather than two instances.
  *Related but not a raise:* omitting a *declared* EVOLVED port from
  `derivative()` silently freezes that state (a process declaring `x` and `z`
  but returning only `x` gives `[-1., 0.]`). That is legitimately allowed — a
  process may contribute conditionally — so the answer is the per-path
  contributor report in P2.7, not an error.
  **Fixed 2026-09-07.** `_reject_undeclared` raises from both `_FlatRHS`
  and `_apply_assignments`, naming the process, the method, the undeclared
  ports and what it does declare. `_PortMap` carries the owner name and the
  declared set, so the check is one `frozenset` membership per returned key
  at trace time and never enters the jaxpr. Regressions in
  `test_composition.py::TestUndeclaredPortsRaise`, including the converse:
  omitting a declared port still freezes that state rather than raising.

- [x] **P0.4 — `dose_window=None` silently deletes a hallmark dial.**
  Documented as "sustained drive". `drive_pulse` is skipped, the pulse process
  never exists, and `HallmarkHandle.apply` skips mappings whose target is
  absent. Sweeping severity 0→50 returns the identical attractor to 4 s.f.
  **The exposed surface doubled on 2026-08-29:** Deregulated Nutrient Sensing
  now targets `nutrient_drive.after` the same way, so a composite built without
  that source silently loses the mTOR dial too.
  *Fix:* raise when every mapping of an applied hallmark misses its target.
  **Fixed 2026-09-08.** `HallmarkHandle.apply` raises when *every* mapping
  misses its target, naming the targets it wanted and the processes present.
  A partial miss stays legal: one hallmark spans composites that hold
  different subsets. Severity 0 raises too — the composite is misconfigured
  either way, and a dial that cannot turn is not made acceptable by sitting
  at its centre. `test_composition.py::TestHallmarkWithNoTarget`, and
  `test_models.py` had a test asserting the old ignore-silently behaviour,
  now inverted.

- [x] **P0.27 — An affine unit yields a garbage multiplier, silently.**
  `conversion_factor` (`units.py:25`) returns
  `parse_expression(from).to(to).magnitude`, which is **f(1)**. That is the
  scale only for a linear (ratio-scale) unit; for an affine one, f(x) = ax + b,
  it returns a + b, which is not a scale at all. Measured:
  `degC -> kelvin` returns **274.15** (so 0 degC maps to 0 K rather than 273.15,
  and 100 degC to 27,415 K); `degF -> degC` returns **-17.22**, a negative
  multiplier that flips the sign of every value. The RHS then applies it per
  port on every call, with no warning — `except Exception: return 1.0` catches
  only unparseable units, not this.
  Latent today because concentrations, rates and amounts are all ratio-scale.
  It fires the moment a model declares a temperature (Arrhenius kinetics,
  thermal stress) or a clinical scale such as HbA1c NGSP% <-> IFCC mmol/mol.
  *Fix, minimum:* detect non-multiplicative units and raise. Linearity is
  testable without library internals — f(2) == 2*f(1) for a linear unit — and
  the same two probes give the real pair, scale `f(2) - f(1)` and offset `f(0)`.
  *Fix, full:* carry `(scale, offset)` per port instead of a scalar. Note the
  offset is **role-dependent**: an EVOLVED port carries a derivative, and
  d/dt(ax + b) = a dx/dt, so the offset must be applied on reads and on
  ASSIGNED/LATCHED/INPUT values but **never** on an EVOLVED write. Applying it
  there is a second silent-wrong.
  **Fixed 2026-09-08 (the minimum fix).** `conversion_factor` probes
  linearity with `f(2) == 2 f(1)` and raises on an affine pair; pint refuses
  the doubling outright for an offset unit, which is the same answer. Ratio
  scales are unaffected (`day -> second` 86400, `uM -> mol/L` 1e-6).
  Carrying `(scale, offset)` per port is still not done, so a model that
  genuinely needs a temperature port raises rather than converting — the
  role-dependent offset in the entry above is what that would take.
  `test_validation.py::TestAffineUnitsAreRejected`.

- [x] **P0.32 — `semantic_validation={}` silently disables the entire
  validation layer.** Found 2026-08-31 (external systems review).
  `composite.py:400` is `if semantic_validation:`, and `{}` is falsy. Measured
  on a composite with a genuine `uM` vs `mol` conflict at a shared path:

  ```
  semantic_validation=True (default)    -> ValueError: Semantic validation failed
  semantic_validation={'strict': True}  -> ValueError: Semantic validation failed
  semantic_validation={}                -> CONSTRUCTED (no error)
  semantic_validation=False             -> CONSTRUCTED (no error)
  ```

  `docs/architecture.md` teaches the dict form ("opt out per subsystem with
  `semantic_validation={...}`"), so `{}` reads as "dict form, no overrides, i.e.
  defaults" and means the opposite.
  *Fix:* `if semantic_validation is not False and semantic_validation is not
  None:`. 15 minutes.
  **Fixed 2026-09-08.** The gate is `is not False and is not None`, so only
  those two opt out and `{}` means what the docs teach.
  `test_validation.py::TestEmptyValidationConfig`.

- [x] **P0.55 — `steady_state` returns NaNs silently: the guard is `res > tol`,
  and `NaN > tol` is False.** Filed 2026-09-05, found by the mathematician
  refereeing Hui 2016. `steady_state.py:548` warns only when the Newton
  residual exceeds tolerance. A diverged solve produces `res = nan`, the
  comparison is False, and the caller gets a state vector of NaNs with no
  warning at all — the one case where the warning matters most.

  Hit live: Hui 2016 has `d(AGEprod)/dt` identically 1e-6 at every state, so
  no fixed point exists, and `steady_state` returned **62 NaNs** without
  comment.

  *Fix:* guard on `not (res <= tol)`, which catches NaN, and say in the warning
  that a non-finite residual means no fixed point was approached rather than
  one was missed.
  **Fixed 2026-09-08.** The guard is `not (res <= tol)`, which catches NaN,
  and the warning now distinguishes a non-finite residual (the solve
  diverged, no fixed point was approached) from a merely loose one. The
  regression uses a system whose residual runs to infinity; a toy that
  reaches NaN through this Newton was not found, the reproducer being
  Hui 2016. `test_steady_state.py::test_a_non_finite_residual_warns_and_says_what_it_means`.

- [x] **P0.63 — A large integer literal in an SBML file overflows on import,
  and the model is rejected as EXPLODING.** Filed 2026-09-06.

  Proctor 2010 (BIOMD0000000293, 140 species, 88% annotated, curated) fails
  with `OverflowError: ... Got <class 'int'> with value 11390625000000000000`
  — 1.139e19, past int64's 9.22e18. It is a rate constant, not an index, so
  it should be imported as a float; SBML has no integer type for parameters
  and the value is only an int because it was written without a decimal point.

  Rejected as `EXPLODING + TOLERANCE-SENSITIVE, max|y| = inf`, which is the
  P0.59 pattern again — a construction failure reported as a numerical one.
  P0.59's `did_not_construct` covers the composite-build step; this one raises
  inside the solve, so it slips past.

  *Fix:* coerce numeric SBML literals to float at import. One line, and it
  recovers a curated deposit.
  **Fixed 2026-09-08.** The import pre-pass re-emits every literal with an
  integral value in exponent form (`1500e0`), so a constant power folds in
  float. An *exponent* is left as an integer: `x ** 6` is defined at negative
  `x` and `x ** 6.0` is not. Coercing the AST node alone was not enough —
  libsbml prints a real of integral value without a decimal point, so the
  translator re-parsed it as a Python int and the coercion was undone at the
  only place it mattered. BIOMD0000000293 goes REJECT to FLAG with a real
  rest residual (0.00225, was NaN), and DallePezze's published chi-squared is
  unchanged. `test_sbml_math_rewrite.py`.

- [x] **P1.19 — A composite is not bit-reproducible across a JAX pytree
  round-trip.** Found 2026-08-31 (external systems review).
  `store.build_initial_store` (`store.py:119-123`) documents this hazard and
  guards it: *"The tie-break is by name rather than by dict order on purpose:
  JAX sorts dict keys when it flattens a pytree, so `processes` comes back
  sorted from any `jax.jit` / `vmap` / `eqx.tree_at` round-trip."* The same
  hazard is unguarded in `build_rhs` (`composite.py:558`), `_assignment_pre`
  (`:479`), `auto_groups` (`:748`) and `evolved_indices` (`:600`), all of which
  iterate `self.processes` / `continuous_processes()` in dict order. Measured,
  six processes inserted unsorted, all writing one EVOLVED path:

  ```
  insertion order         : ['zeta','alpha','mu','beta','omega','gamma']
  after eqx.tree_at       : ['alpha','beta','gamma','mu','omega','zeta']
  after eqx.filter_jit    : ['alpha','beta','gamma','mu','omega','zeta']
  RHS at y0: orig = -0.600000015  roundtrip = -0.600000014  bit-identical = False
  ```

  The scatter-add accumulation order changes, so the RHS differs in the last ULP.
  Through a full solve on a six-oscillator composite the divergence stayed
  bounded — 4.8e-15 relative at t=50, 1.8e-14 at t=200, 1.2e-14 at t=1000 — so
  on this evidence it is a **reproducibility** defect, not a correctness one. No
  case was found where the adaptive controller amplified it into a step-sequence
  divergence, and none is claimed to exist.
  Why it matters anyway: `Composite.with_params` (`composite.py:875-899`) is
  implemented with `eqx.tree_at`, so *every ablation and every sweep arm* is a
  round-tripped composite compared against a non-round-tripped baseline — and
  the diary's several "bit-exact" / "max_abs_diff = 0.0" verifications depend on
  which side of a round-trip each ran on, which nothing records.
  *Fix:* iterate `sorted(self.processes)` at the four sites. One line each, no
  behaviour change beyond making the order canonical, matching the precedent
  `build_initial_store` already sets. 1 hour including a test that round-trips
  through `filter_jit` and asserts `build_rhs` is bit-identical.

---
  **Fixed, verified 2026-09-08.** Already closed by the constructor sorting
  added for the EVENT-ordering defect: `Composite.__init__` stores
  `{n: ... for n in sorted(flat_processes)}`, so the composite is canonically
  ordered before any round-trip and JAX's key sorting is a no-op. Re-ran the
  entry's own reproducer — six processes inserted unsorted, all writing one
  EVOLVED path — and the RHS is now bit-identical across `filter_jit`. The
  four unguarded sites it names iterate an already-sorted dict, so no change
  was needed; the property is pinned by
  `test_composition.py::test_a_pytree_round_trip_leaves_the_rhs_bit_identical`
  so it cannot regress silently.

- [x] **P2.8 — The CLI configures no logging, so every `log.info` in the
  framework is invisible from the documented entry point.** Found 2026-08-31
  (external systems review). `src/hallsim/cli.py` contains **zero** `logging`
  references, while CLAUDE.md insists `simulate <command>` is *the* way to invoke
  anything. So: every `log.info` is dropped — including the auto-reduced
  `save_dt` notice (P0.30), the per-group stiffness verdicts under `debug=True`,
  and the group-ordering decisions; every `log.warning` surfaces through
  `logging.lastResort` as bare stderr text with no level prefix, logger name or
  timestamp, and no way to filter or redirect; and there is no `--verbose` /
  `--quiet` on any command.
  *Fix:* `logging.basicConfig` plus `-v/-q` on the `simulate` group callback.
  ~1 hour, and it converts a large amount of already-written diagnostic text
  from invisible to usable.

---
  **Fixed 2026-09-08.** The `simulate` group callback configures logging and
  takes `-v` / `-vv` / `-q`. The root stays at warnings while `-v` lifts the
  `hallsim` logger only, so verbosity means "what the framework decided" and
  not JAX's backend probing; `-q` quietens both. `force=True` so the level a
  user asked for wins over a demo module's own `basicConfig`, and that call
  is now guarded to the script path. `test_cli.py::TestVerbosity`.

- [x] **P0.53 — `composite_schematic` is drawn by hand and has been depicting a
  composite that does not exist.** Filed 2026-09-05. `fig_schematic` places
  every block, label and edge caption at absolute coordinates with nothing
  linking it to the composite. It still draws **ih04 / BIOMD230 / NF-κB**,
  removed on 2026-08-31, captions two edges that went with it (`mTOR -> IKK`,
  `IKKb -> IKK`), and has no block for Kallenberger. The figure is the one a
  reader would take as the composite's definition, and it is two models wrong.

  Only the readouts are derived (`readouts_for(namespace)` reads
  `MULTI_HALLMARK_REPORTERS`), which is why the reporter labels stayed correct
  while everything around them rotted.

  *Guarded 2026-09-05* — it now raises when the composite's SBML members differ
  from what is drawn, so it cannot silently produce a lie. That is not the fix.
  *Fix:* derive the blocks from `composite.processes` (name, BioModels id from
  `metadata()`, readouts as now) and the edge captions from each edge process's
  own `description`, rendering into the existing hand-tuned slots and raising
  when there are more members than slots. Everything needed is already on the
  processes; only the drawing is disconnected from them.

  Related, fixed in the same pass: `plot_runs_comparison` titled each panel by
  its store path's last segment, so the pre/post figures read `FoxO3a`, `x` and
  `y0` instead of BNIP3, DDB2 and MDM2 — correct data, unreadable labels. It
  now takes `labels` and `calibration_report` passes the gene symbols.

  **Fixed 2026-09-08.** Membership, readouts and edge captions now derive from
  the composite: the blocks are drawn from whichever SBML processes are live,
  the readout lines from the run's own reporter set, and each arrow's caption
  from that edge process's `description`. What stays in a table is geometry —
  where a block or a label goes — plus the deposit accession, which cannot be
  derived because an imported process does not retain it (filed separately as
  P3.17). The guard now names the processes that have no slot rather than
  reporting a set difference, so the failure says what to add.

- [x] **P3.18 — DallePezze's ROS and Proctor's ROS are the same species held as
  two unwired pools.** Filed 2026-09-08 from the semantic validator's own
  warning. `ros_misfolding` drove Proctor's rate constant `k2` from
  DallePezze's ROS while `ups/ROS` stayed pinned at 10 inside the same rate
  law, `k2·NatP·ROS`, so the composite multiplied a rescaled ROS by an
  unrescaled one and hid the factor in the gain — Kounis's steady-state
  ratio, in a rate constant.
  *Fixed 2026-09-09.* `SBMLProcess.with_species_input` hands a species over:
  the port keeps its name and ontology and becomes INPUT, the model's own
  reactions stop moving it, and every rate law reads the external value.
  `ups/ROS` is now written by `ros_identity`, a level edge from `dp14/ROS`
  whose gain is the ratio of the two deposits' declared reference levels
  (10/10 = 1.0); `k2` stays at its published value and the validator no
  longer reports the pair. The primitive is SBML comp's replaced element
  with a conversion factor, in-process.

- [x] **P0.71 — The Scheduler's own advice for a batched stochastic run yields
  a population with one noise realisation.** Filed 2026-09-11. A batched `y0`
  on a composite with a stochastic reaction process is refused by
  `_reject_unsupported_batch` with "Run unbatched, drop the blocking feature,
  or vmap Scheduler.run from outside." Doing exactly that —
  `jax.vmap(lambda y: sched.run(comp, y0=y, seed=1).ys)` over three members
  of a 50-molecule decay model — returns three trajectories that are equal in
  every element: the integer seed becomes a single `jax.random.PRNGKey` inside
  the compiled core (`scheduler.py:1056`) and the key is broadcast across
  members. Vmapping the seed alongside `y0` gives distinct replicates, so the
  replicate axis is expressible today; nothing says so, and the documented
  route produces exactly the fake population the batch guard exists to
  prevent, with no warning. Probe:
  `scratch/2026-09-11-jkm-adoption/batched_ssa_probe.py`.
  *Fix:* accept a batched state with stochastic processes by splitting the
  key per member inside `_per_member` (its `in_axes` currently broadcasts the
  key), and let `run` take a `key` alongside `seed`. Until then the refusal
  message must say to vmap the seed too. `docs/design-stochastic-lane.md`
  already states the design: the replicate axis is the key axis.
  **Fixed 2026-09-11.** `Scheduler.run` takes ``key=`` alongside ``seed``;
  the compiled lane splits the key per batch member (`_per_member`), the
  eager lane derives one key per macro window with `jax.random.split` and
  `simulate_ssa` takes ``key=``, and the batch guard refuses a stochastic
  batch only on eager configurations. The probe's batched run now returns
  ``ys`` of shape (201, 2, 2) with members that differ; the outer-vmap route
  with a fixed seed still returns one realisation, and the refusal text now
  says to vmap the seed. Tests: `test_stochastic.py` (independent members,
  seed reproducibility, ``key`` ≡ ``seed``, eager lane seeded and refusing a
  batch).

- [x] **P3.20 — Initial values set by `<initialAssignment>` or by an
  assignment rule are not evaluated at import, so such a deposit does not
  load.** Found 2026-09-11 by the conformance suite. Nazaret 2009
  (BIOMD0000000232) sets ADP and NADH by assignment rules and DeltaPsi and
  six flux parameters by initial assignment, with no `initialConcentration`
  or `value` attribute; `sbmltoodejax` emits `None` for them and the import
  dies in `jnp.array`. The repository has carried a hand-edited copy,
  `nazaret2009_BIOMD0000000232_initialised.xml`, with the values typed in —
  which is the P0.63 pattern of patching the deposit instead of the
  importer. libRoadRunner and COPASI load the original. The original is a
  strict expected failure in `scripts/conformance.py`
  (`CANNOT_IMPORT`) until this is fixed.
  *Fix:* evaluate initial assignments and assignment rules at `t = 0` from
  the sympy form of each rule (`hallsim.sbml_math`) when the importer owns
  the translation, then delete the `_initialised` copy.
  **Fixed 2026-09-11** by the native importer (`hallsim.sbml_core`): initial
  assignments and assignment rules are evaluated at `t = 0` from their sympy
  form. The deposited Nazaret 2009 file imports unchanged and matches
  libRoadRunner to 1e-7 on both conformance windows; the `_initialised` copy
  is deleted and `demos/models/mitochondrial_aging.py` reads the deposit.

- [x] **P2.9 — A composite cannot be exported, so every cross-engine check
  needs a hand-written SBML merge.** Filed 2026-09-10. hallsim imports SBML and
  never emits it. To run the multi-hallmark composite in Tellurium and COPASI
  (P1.17) the three deposits had to be merged offline with libSBML into one
  file, and that merge is 300+ lines of reference surgery: `renameSIdRefs` does
  not descend into kinetic laws or update `speciesReference` species attributes,
  metaids are document-global and collide across documents, cross-document adds
  fail with a bare `-8` unless levels are normalized first (DallePezze is L2V4,
  the other two L2V1), assignment-rule targets need `setConstant(False)`, and
  display-name collisions are not checked by SBML validation at all — DallePezze's
  ROS and Proctor's ROS collided silently and were separated only by prefixing
  every element name by hand. All of that is a re-derivation of wiring the
  composite already holds as data, and it has to be redone by hand every time
  the wiring changes, which makes the conformance check expensive to keep
  current rather than expensive once.
  *Fix:* `Composite.to_sbml()` emitting the flattened model with the coupling
  edges as assignment rules and the clock reconciliation as rate-law scaling —
  the same translation the merge does by hand, from the topology that already
  describes it. It is also the interchange artifact for using COPASI as a
  stochastic and inverse-task engine on sub-models (P3.6), and the thing that
  makes the conformance test cheap to run on any composite rather than on one
  hand-merged file.
  **Fixed 2026-09-11.** `Composite.to_sbml()` (`hallsim.sbml_export`)
  writes the composite as one SBML L3V2 document: store paths as species
  (amounts, one unit compartment), a shared path one species, model
  constants and compartments prefixed parameters, edges as reactions and
  assignment rules from their declared symbolic forms, clock reconciliation
  compiled into rates and event triggers, SBML events, parameter drivers,
  parameter steps and input drivers included. The multi-hallmark composite
  exports and matches libRoadRunner and COPASI to 1.2e-6 over two days on
  42 species (`scripts/conformance.py --multi-hallmark`). Not covered:
  DISCRETE processes, and any hand-written process that declares no
  `reaction_channels()` / `assignment_rules()` — the mitochondrial demo's
  own modules today.

- [x] **P1.17 — Nothing checks hallsim against an established simulator; the
  instrument exists and is not a test.** Found 2026-08-31 (external systems
  review). `misc/tellurium_compare.py` builds the same SBML models in
  libRoadRunner/CVODE and compares per-species trajectories, describing
  RoadRunner as "the trusted stiff integrator; this is our ground-truth check" —
  precisely the right instrument. It is a one-off script in `misc/`, its
  docstring points at a wrong path (`demos/tellurium_compare.py`) and leaks a
  venv name into public-facing text against the repo's own rule, and
  `grep -rn "tellurium\|roadrunner\|copasi\|amici" tests/` returns nothing.
  hallsim re-implements a large amount of SBML semantics on top of
  `sbmltoodejax` — event translation (`sbml_events.py`, 358 lines),
  assignment-rule ordering (`_order_assignments`), `functionDefinition`
  inlining, port-boundary unit conversion (`units.py`), time-unit reconciliation
  (`reconciled_to`) — and every one is a place that can produce a
  plausible-but-wrong trajectory. **The entire correctness argument for all of it
  is currently internal consistency.**
  *Evidence, 2026-09-10, and it is good news.* The whole multi-hallmark
  composite was rebuilt independently in Tellurium 2.2.13 / roadrunner 2.10 and
  in COPASI 4.46 via basico, by merging the three deposits into one 82-species /
  142-reaction / 20-rule SBML with the coupling edges compiled in as assignment
  rules and rate-law rescalings, and simulated over 50 days. Both engines
  reproduce the hallsim trajectory to integration tolerance: max relative
  deviation over 1001 points is 1e-6 to 9e-4 on DNA_damage, CDKN1A, ROS,
  phospho-mTORC1 and AggP in both arms and both engines. So the SBML semantics
  hallsim re-implements are, on this composite, right. Two caveats keep this
  entry open. The harness and its artifacts live outside this repo, so nothing
  here re-runs it. And the one outlier — COPASI's etoposide-arm p53 at 3.5e-2 —
  is not a discrepancy but a phase offset in a limit cycle scored with a
  pointwise metric, which is its own defect (see the oscillation-aware
  comparison entry below). Whether the merge was built against the current
  wiring or the pre-2026-09-09 one, in which DallePezze's ROS drove Proctor's
  `k2` rather than sharing its pool, is not recorded and needs establishing
  before the numbers are quoted.
  *Fix:* promote it to `tests/conformance/`, marked `slow` and gated on
  `pytest.importorskip("roadrunner")`, asserting a per-species relative-deviation
  bound on the bundled offline SBML. 2-3 days to make deterministic and bounded;
  it is ~80% written. Highest-value test asset available.
  *Progress 2026-09-11.* The single-model half is in-repo:
  `scripts/conformance.py` runs every vendored deposit and three
  synthetic models against libRoadRunner and COPASI on two windows, 31/31
  with the native importer. The composite half still needs `Composite.to_sbml()`
  (P2.9); until then the multi-hallmark cross-engine rebuild stays external.

  *Progress 2026-09-11, later.* The composite half has its instrument too:
  `Composite.to_sbml()` plus the composite case in the conformance suite.
  The multi-hallmark composite itself needs event export before it can go
  through it.
  **Closed 2026-09-11.** The instrument is `scripts/conformance.py` — by
  decision a development script, not a test, and the reference engines are
  not a dependency. Every vendored deposit, three synthetic models, a
  two-model three-edge composite, an event composite and the multi-hallmark
  composite itself match libRoadRunner and COPASI to integration tolerance.
  The document is generated from the composite's current wiring, so the
  "which wiring was the merge built against" caveat no longer arises.

- [x] **P0.72 — A composite nested inside another composite fired each SBML
  event twice.** Found 2026-09-11 by the export test. `expand_events` left
  the owner's `_events` in place after turning them into EVENT processes, so
  when the composite was flattened into an outer one `_compose_events`
  expanded them again under a second name; the collision check compares
  names, and the second copy had a different one. Both copies fired.
  **Fixed 2026-09-11:** expansion returns the owner through
  `without_events()`, so a nested composite carries nothing to expand twice
  (`test_a_nested_composite_expands_each_event_once`).

- [x] **P0.73 — An event on a clock-reconciled model fired at the wrong
  composite time.** Found 2026-09-11 while moving `sbml_events` onto
  `sbml_math`. Event math is written in the model's native time, and
  `SBMLEvent.condition` compared the composite's `t` against it directly, so
  a model passed through `reconciled_to` had its timed events fire at
  native-time instants read as composite time — off by the clock ratio. No
  vendored demo composes an event-bearing model, which is why it went
  unseen. **Fixed 2026-09-11:** an event carries its owner's `time_scale`,
  set by `expand_events`, and evaluates trigger and assignments at
  `t · time_scale` (`test_a_reconciled_model_fires_its_event_on_the_composite_clock`).

- [x] **P1.9 — Conservation laws are still inferred numerically for any
  composite containing a hand-written process.** The exact stoichiometric path
  needs every process to declare `stoichiometry()`; one undeclared edge disables
  it. **Fixed 2026-09-11:** `stoichiometry()` now derives from
  `reaction_channels()`, which the seven edge primitives and both forcing
  sources declare, and `conservation_laws` no longer needs everyone. The
  exact integer left null space of `N` over the paths nothing moves outside
  it is taken as it is; only a candidate touching a path an undeclared
  process or a rate rule also moves goes to the sampled Jacobians, and then
  within the span `N` allows rather than the whole space. A composite of
  declared processes samples nothing, one with none declared samples as
  before (`test_exact_laws_survive_an_undeclared_neighbour`,
  `test_an_undeclared_writer_on_a_declared_moiety_breaks_it`).
  `hallsim.structure.composite_moieties` states the exact laws as integer
  coefficients over store paths.

- [x] **P1.13 — Structurally redundant parameters are invisible before a fit.**
  DallePezze's `k33` and `k34` carry the *identical* rate law
  `k·Mito_mass_turnover·mTORC1_pS2448` — the field is invariant under
  `(k33+δ, k34−δ)` to 4.4×10⁻¹⁶ and `∂endpoint/∂k33 = ∂endpoint/∂k34` to ten
  digits — so only their sum is identifiable. `k34` is *named*
  `mito_biogenesis_by_AMPK_pT172` and never reads AMPK. The paper's Figure 6A
  conclusion is an arbitrary split of one coordinate. This is visible from the
  rate laws alone, with no data and no fit, but nothing looks. Distinct from
  P1.3 (Fisher conditioning, needs a fit) and P1.5 (zero-gradient fittables,
  needs arms): this is structural and available at import.
  *Fix:* a collinearity pass over declared rate laws / stoichiometry at
  `Process` construction, naming the redundant group.
  **Fixed 2026-09-11:** `hallsim.identifiability.structural_redundancy`
  differentiates the composite's field, assembled as sympy from the declared
  forms (`hallsim.structure.symbolic_field`), with respect to each parameter
  and groups those whose sensitivities are proportional by a factor free of
  state and time — the same rate law on the same stoichiometry, or two
  constants that only ever multiply. On the DallePezze deposit it names
  `mito_biogenesis_by_mTORC1_pS2448` and `mito_biogenesis_by_AMPK_pT172`
  with ratio 1, and two clamps on one target the same way, since the edges'
  parameters are symbols in their laws too. `CalibrationProblem` runs it on
  the fitted set at construction and warns naming the group
  (`TestStructuralRedundancy`). A parameter reaching a process with no
  symbolic form is reported unassessed rather than cleared.

- [x] **P0.74 — The stochastic lanes read the store raw: a member's
  non-species ports were missing and its ASSIGNED inputs held stale
  values.** Found 2026-09-11 by taking the calibration gradient of the
  multi-hallmark composite with Proctor 2007 at reaction level. The
  compiled lane handed `reaction_propensities` the species vector only, so
  a driven constant (`p07/k1_in`) raised `KeyError`; and both lanes read a
  species input from the flat state, where an ASSIGNED path holds its
  initial value between windows because the assignment pass runs inside
  the ODE right-hand side. Proctor saw ROS = 0 for fourteen days: no
  misfolding, 6 350 events, native protein climbing to 6 550 while the mean
  field settles at 252 — plausible-looking and wrong. **Fixed 2026-09-11:**
  both lanes apply the composite's assignment pass to the window state
  before the member reads it, and every non-species port is read there and
  held over the window, as any Lie-coupled input is; the direct runner
  accepts such ports in `y0`
  (`test_a_driven_constant_reaches_the_stochastic_member`). At the
  published vector the SSA now tracks the mean field: 605 549 events over
  fourteen days, MisP 4 against 5.5, NatP 243 against 252, free proteasome
  86 against 85.

- [x] **P0.75 — The compiled stochastic lane would stop a window at 100 000
  reaction events and say nothing.** Found 2026-09-11 in the same
  experiment, by reading rather than by being bitten: `ssa_step_jax` bounds
  its `while_loop` by `max_events`, which the scan lane fixed at 100 000 per
  macro window, and a window that reached it continued from the truncated
  state with no record of it. Measured on Proctor 2007 in the multi-hallmark
  composite, no half-day window reaches it (605 549 events in 28 windows,
  the same trajectory under either bound), so nothing here was cut; the
  defect is the silence. The bound is a loop bound with no buffer behind it,
  so there was nothing to save by keeping it small. **Fixed 2026-09-11:**
  the bound is 10 million per window (`SSA_MAX_EVENTS_PER_WINDOW`), the run
  records whether any window reached it (`stats[member]["event_cap_hit"]`)
  and warns eagerly when one did.

- [x] **P0.76 — The sympy code generation shared nothing: every rate law
  recomputed what the others had, and each assignment rule was its own
  function.** Found 2026-09-11 by another session profiling the native
  importer against the `sbmltoodejax` path it replaced: XLA's cost analysis
  of the compiled DallePezze fast path showed 1.8× the arithmetic for fewer
  instructions, with the per-call RHS benchmark pointing the other way
  because an isolated batched call is launch-bound. `sbml_math.to_jax`
  printed each tree straight through `lambdify` with no common-subexpression
  elimination, `compile_sbml` lambdified the 41 laws as one tuple but the 14
  assignment rules as 14 functions, and `materialize_assigned` paid for
  every one of them per saved point. **Fixed 2026-09-11:** every
  non-boundary assignment is substituted into what reads it, in dependency
  order, so laws, rate rules and assignments form one expression list,
  lambdified once with sympy's `cse`; a boundary species' rule keeps its
  read of `w`, which is where a driver overrides it. Measured on
  DallePezze, batch 256, CPU: RHS bytes accessed 3.39e6 → 1.90e6,
  `materialize_assigned` over 141×256×37 2.7 → 1.1 ms, the compiled 14-day
  solve 3.23 → 2.88 s. Every cross-engine conformance case passes on the new
  code. The other session filed this defect as P0.72 in its own tree; that
  id is taken here, so it is P0.76 on merge.

- [x] **P1.25 — A pinned implicit solver whose root finder follows the
  controller's tolerance stalls seventeen-fold under diffrax 0.7, and
  nothing says so.** Found 2026-09-11 benchmarking against jaxkineticmodel.
  On the DallePezze field, ``Kvaerno5()`` as shipped (a chord iteration
  whose ``rtol``/``atol`` are taken from the step controller) at
  ``rtol=1e-10, atol=1e-12`` takes 18 260 steps and rejects 9 137 on this
  environment's diffrax 0.7.2, optimistix 0.1.0 and lineax 0.1.0; the
  identical generated field under diffrax 0.6.1 takes 1 142 steps and
  rejects 2, and a full Newton at ``atol=1e-12`` on the new stack hits the
  300 000-step cap. The Scheduler's own default,
  ``Kvaerno5(root_finder=optx.Newton(rtol=rtol, atol=1e-6))``, takes the
  1 142 steps here too, so the default is right and the trap is
  ``Scheduler(solver=...)`` or ``implicit_solver=...`` with a plain diffrax
  implicit solver at a tight controller tolerance. A user who matches
  another tool's tolerances gets a solve seventeen times slower than the
  default with no warning. *Fix:* when a pinned implicit solver's root
  finder inherits the controller tolerances and ``atol < 1e-8``, warn at
  construction naming the default's root finder, or substitute it.
  **Fixed 2026-09-12:** the Scheduler installs its own root finder into any
  implicit solver it is handed whose root finder would copy the
  controller's tolerances — `solver=`, `implicit_solver=`, or the default —
  and keeps one the caller set explicitly
  (`TestPinnedImplicitSolverRootFinder`). `Scheduler(solver=dfx.Kvaerno5())`
  now means what it says, at any tolerance.

- [x] **P0.77 — The compiled stochastic lane held a member's window-start
  value across every intermediate save point, so a saved trajectory of a
  fast stochastic species was a staircase of stale values.** Found
  2026-09-12 drawing Proctor 2007's reporters as a population on the
  calibrated trajectory: UBB's pooled fold-change came out at +1.3 log2 in
  the etoposide arm where the mean field and the data both sit near +0.05,
  with every cell agreeing — not sampling noise. Free ubiquitin starts at
  its published 500 and binds down to about 40 within minutes, and the lane
  wrote the member's state only at the end of each macro window, so the
  first window's four intermediate save points still read 500 and the
  reporter's two-day zero-phase mean at day 0 averaged them in. The
  species pools themselves were right (pooled free ubiquitin 40, 36, 47,
  38 against the mean field's 33, 33, 39, 35 over days 0, 3, 7, 14); only
  the recorded trajectory between window ends was wrong, and everything
  that reads a trajectory — reporters, figures, `materialize_assigned` —
  read it. **Fixed 2026-09-12:** `ssa_window_jax` records the sampled path
  at every save point of the window and the lane writes all of them
  (`test_saved_trajectory_carries_the_sampled_path_inside_a_window`). With
  the fix the 64-cell population mean sits within 0.1 log2 of the mean
  field on both Proctor reporters, both arms, both days.
- [x] **P0.78 — With the chord root finder as the Scheduler's default, every
  reverse-mode gradient through the multi-hallmark solve raised, and with
  the error demoted every gradient was NaN; the forward solve was fine and
  nothing said so.** Found 2026-09-12, four hours after the chord landed
  as the default, by the first gradient anyone took through it: the
  September 10 calibration's own three-parameter loss. The same loss with
  an `optx.Newton` root finder gives 0.27903 and finite gradients. The RHS
  and its tangents are finite everywhere on the trajectory. Instrumenting
  the root finder: the very first step, from the published launch state at
  the Scheduler's fixed `dt0 = 1e-3` days (300 times Proctor 2007's
  0.265 s relaxation), stage 2 of Kvaerno5 runs optimistix's chord for its
  full ten iterations growing by 1e8 per iteration to 2.4e143, and stage 3
  starts from that and returns NaN. The forward solve rejects the step and
  shrinks; the reverse pass factorises the Jacobian at the returned
  iterate, and a NaN factor times the rejected branch's zero cotangent is
  NaN, so one such step poisons every gradient. Optimistix's chord with
  Cauchy termination has no divergence stop, and the rate-based stop its
  other mode and diffrax's `VeryChord` use cannot see this case: the
  relative update size saturates at `1/rtol` while the iterate grows, so
  the rate is exactly 1. A guard on the finiteness of the iterate does not
  help either (1e143 is finite). Newton never leaves O(1), which is why
  the earlier default never showed it. **Fixed 2026-09-12:**
  `hallsim.root_finders.Chord`, the Scheduler's default, carries the
  residual of its current iterate, refuses an update whose residual is
  non-finite or more than `growth_limit` (100; see P0.79) times larger, and so returns
  only iterates whose residual it evaluated. One extra residual per solve.
  Gradient equals Newton's to six figures; on the multi-hallmark control
  arm 1 048 ms against the unguarded chord's 1 002 ms and Newton's
  1 434 ms, the same step count as the unguarded chord (a limit of 2 cost
  11 % more steps; 10, 100 and 1 000 the same steps). Conformance: 0 failing on every case. The launch step
  itself is P1.26. `test_the_scheduler_chord_stops_diverging_with_a_finite_iterate`.

- [x] **P1.26 — Every group starts its first step at the Scheduler's fixed
  `dt0 = 1e-3`, whatever the group's fastest rate, so a stiff launch begins
  with a guaranteed rejection and a nonlinear solve that has to diverge
  first.** Found 2026-09-12 tracing P0.78. On the multi-hallmark composite
  the Proctor 2007 group's fastest relaxation is 0.265 s and the first
  attempted step is 86 s; the chord inside it grows to 1e143 before the
  controller ever sees an error estimate, and the diary's population runs
  record 31–153 rejected steps per member at launch for the same reason.
  jaxkineticmodel never meets this: it starts every solve at `dt0 = 1e-12`
  and lets the controller grow the step. The Scheduler already measures
  each group's spectral abscissa for stiffness routing and carries a
  per-group `dt0_hint` across macro steps; only the first macro step
  ignores what it knows. *Fix:* start each routed group at
  `min(dt0, c / spectral_abscissa)` (or diffrax's own initial-step
  estimate when routing is unavailable), and measure the launch rejections
  before and after on the multi-hallmark and the 1024-member population. **Fixed 2026-09-12:** `DEFAULT_DT0` is `None`; the Scheduler estimates each group's first step from its field at the launch state (Hairer's rule, diffrax's own for `dt0=None`, in `Scheduler._initial_step`), carries it into the compiled lanes as the group's first hint, and passes `dt0=None` through on the eager lane and the fast path; a float still pins it. Measured on the multi-hallmark control arm the gain is small — 44 rejected launch-group steps against 46, 402 against 408 in the other group, trajectories within 1e-4 relative — so the 31–153 launch rejections are the controller working through the transient, not the first step; the claim above overstated the step's share. On a stiff cubic launch (`test_initial_step.py`) the pinned step rejects and the estimated one does not, and the ten-iteration chord divergence of P0.78 no longer has a step to happen in.
- [x] **P0.79 — With the guarded chord's growth limit at 10, a batched run and the same member run alone diverged to 1e-4 relative, with different step counts, where every earlier root finder agreed to 1e-9.** Found 2026-09-12 by the GPU session's batched-versus-single check, which guessed the first-step estimate. Bisected here on the DallePezze fast path, six jittered members, first step pinned: 506afe6 6.7e-10, 8207ee7 2.2e-9, ad29af8 1.5e-4; on ad29af8 optimistix's chord 2.2e-9, Newton 8.1e-10, the guarded chord 1.5e-4; identical members 1e-9; a growth limit that never refuses 1.05e-9 with the single runs' exact step counts. So the guard at 10 fired in the batched run for two members whose single runs never met it: a threshold near the residual growth a converging chord shows on a curved residual is one the rounding of batched kernels can flip, and each flip is a refused update, a rejected step and a different path. The bare root find is bit-identical under `vmap`; the sensitivity is the threshold's placement. **Fixed 2026-09-12:** `growth_limit` defaults to 100 — two orders above legitimate transient growth, six below a diverging chord's 1e8 per iteration — and a residual within `atol` is never refused as growth (an exactly-zero residual at the predictor made any roundoff look like growth). At 100 and 1 000 batched and single agree to 1.05e-9 with identical steps; the three-parameter gradient is unchanged; the multi-hallmark step count was already the unguarded chord's at 10 and above.

- [x] **P0.82 — Routing crashed on a group too large for a dense Jacobian: the matrix-free spectrum estimate never converged on a clustered extreme.** Groups above `DENSE_JACOBIAN_MAX_DIM` (512 states) are classified from ARPACK's 32 largest-magnitude eigenvalues of the restricted Jacobian, at machine-precision tolerance in scipy's default 65-vector Krylov space. First contact with that path, 2026-09-11, `scripts/bench_scheduler.py chain:1024` (1 032 states): a chain's top eigenvalues are a gapless cluster (a 1024-ring's |λ| = 2|sin(πk/n)|/τ, the top 32 differ in the fourth digit), ARPACK raised `ArpackNoConvergence` after 99 000 products, `_resolve_integrators` caught only `StiffnessNotConcrete` and `LinAlgError`, and the run died in a scipy traceback. The bare solves in the same case ran (Kvaerno5 15.7 s, Tsit5 5.1 s), so the one lane that could not solve a 1 032-state composite was the one built for large composites. No test covered the path. Measured on the ring operator: the tolerance is not the lever (1e-3 and 1e-2 still fail at 65 and 128 vectors, k = 1 included); the subspace is — 256 vectors converge k = 32 in 1 597 products, 0.6 s. Dense `eigvals` is 1.5 s at 1 024 states and 21 s at 4 096. **Fixed 2026-09-11:** `ITERATIVE_EIGS_NCV = 256` and `ITERATIVE_EIGS_TOL = 1e-3`; on non-convergence the converged subset is the verdict's input, failing that the Jacobian is formed densely up to `DENSE_FALLBACK_MAX_DIM = 4096`, beyond that `StiffnessInconclusive`, which the Scheduler routes implicit with a warning. The neighbouring `LinAlgError` branch routed *explicit*, against the comment ten lines below it that argues for implicit; it routes implicit now. `tests/unit/test_stiffness_large_group.py`: a 1 024-ring's spectral abscissa comes out at 2/τ (73 s and a traceback before, 18 s and a verdict after).

- [x] **P0.81 — The Scheduler has never been measured against a bare solve on
  a problem it is *for*. Every measurement on record has it losing.** The
  orchestration is justified in the docs by multi-rate groups, events,
  coupling and operator splitting. Searching the registries and the diary for
  a measurement where the Scheduler is faster, cheaper, or otherwise pays for
  itself against doing the same maths directly returns nothing. What does
  exist:

  | case | Scheduler vs one `diffeqsolve`, same maths | source |
  |---|---|---|
  | event composite, 8 species, 1 event | **2395× slower** | P0.35 |
  | single-process stiff ODE, 3 species, 754 steps | **57× slower** | this entry |
  | multi-rate groups | never measured | — |
  | coupling (frozen / interpolated) | never measured | — |
  | Lie / Strang splitting | never measured against a bare solve | P0.2 compares the two schemes' accuracy to each other |

  The 57× is from 2026-09-11 on a T4: GZ06 at the stiffest conditioning point
  of the hybrid demo's grid (α_x=0, α_y=0.005), warm on both sides, same
  tolerances, `auto_stiffness` on and off within noise of each other (77.76 s
  and 77.14 s) against 1.35 s for `dfx.diffeqsolve` over the same RHS at 754
  steps. Note the event case is the feature most often named as the
  justification, and it is the worst number on record.

  **This is not a claim that the orchestration never pays.** Multi-rate and
  coupled composites are exactly the shapes it was built for and exactly the
  shapes nobody has measured, so the honest position is that the central
  architectural claim of the repo is untested, not that it is false. The
  danger is that it reads as established — it is repeated in prose as though
  it had a number behind it, which is how it ended up asserted in a review
  this entry exists to correct.

  *Fix:* measure it. A composite with genuinely separated timescales — two
  groups whose `timescale` differ by the `auto_groups` ratio or more — run
  through the Scheduler against one `diffeqsolve` over the combined RHS at the
  tolerance the stiff group needs, both warm, same machine, reporting wall
  clock and step counts. Then the same for a coupled pair under `frozen` and
  `interpolated`. If the Scheduler wins, the architecture has its first
  supporting measurement and it belongs in the README. If it loses there too,
  that is a larger finding than P0.35 and the design needs revisiting rather
  than the implementation. Either way `docs/benchmarks.md` should carry it, so
  the claim stops being prose.

  **Measured 2026-09-11** (`scripts/bench_scheduler.py`; tables in
  `docs/benchmarks.md` §7). Same reduced field, same Kvaerno5 + chord, same
  controller, `dt0=None`, reference at 1e-10/1e-13. The wrapper: +8 % at 72
  states, +5–16 % at 264, 0 % at 1 032 and on the multi-hallmark composite,
  +28 % on a 7 ms gz06 solve — a fixed few milliseconds per call, not a
  scaling cost. The split (block-port chain, 2026-09-12): at 1 032 states 7× faster
  than the best bare solve (Tsit5) at an error of 5.6e-4 with two sweeps and
  15× at 0.13 with the default, 12× and 26× against the bare implicit solve
  that factorises a 1 032² Jacobian per stage; at 10 008 states 15× and 30×
  against the only bare solve that runs; on the
  multi-hallmark composite 2.6× and 2.1× faster than bare Kvaerno5 at 1.2e-3
  and 2.2e-4 (macro 0.5 and 0.1), with the default coupling the best point
  measured; at 72 states it never pays, the bare solve being 75 ms. Found on
  the way: routing crashed above 512 states (P0.82, fixed), a feedback loop
  under one sweep is silently first order in the macro step (P1.28, now
  warned), interpolated coupling returns its own save grid (P1.27). The 57×
  and 2395× on record were a 3-species ODE and an event composite, the
  shapes the orchestration is not for; the gz06 case re-measured here at
  1.3×. The README line is the user's.

- [x] **P0.92 — `hill_gate` had an undocumented `1e-12` denominator floor that
  killed every low-magnitude coupling edge.** Filed and fixed 2026-09-12. The
  docstring promised `x^n / (K^n + x^n)`; the code computed
  `x^n / (K^n + x^n + 1e-12)`, which dominates whenever `x^n` is near or below
  the floor. `hill_gate(K, K, n)` is 0.5 by definition, and was not:

  | K | n=1 | n=2 | n=4 |
  |---:|---:|---:|---:|
  | 1e-4 | 0.5000 | 0.4999 | **0.0001** |
  | 1e-6 | 0.5000 | **0.3333** | **0.0000** |
  | 1e-8 | 0.4999 | **0.0001** | **0.0000** |

  On a real edge — kowald2006 H2O2, `K=9.67e-10` — `place_hill_gate`
  certified `ok=True` and the edge delivered a **2.84× dynamic range where
  196.1× was intended, a 69× shortfall**. Scaling both operating levels by 1e8
  (identical ratio) restored the full 196.1×, which isolates magnitude as the
  cause. The framework's own gate-placement check passed the dead edge, which
  is what made it dangerous rather than merely wrong.

  *Fixed* by guarding the division with a doubled `jnp.where` instead of an
  additive floor, in `hill_gate`, `michaelis_menten` and the sympy spelling.
  Now 0.5 to machine precision at every magnitude and every `n`, the gradient
  stays finite at the guarded point, and `d/dx` at `x=K` matches central
  differences. The two Hill edges in the multi-hallmark composite have
  `K^n` of 38.78 and 0.1145, so their trajectories are unchanged and figures
  produced before the fix remain comparable.

- [x] **P0.93 — Nesting discarded a sub-composite's `initial=`, a parent
  topology row, and any topology key that was not a port.** Filed and fixed
  2026-09-12. Three silent wrong answers with one cause:
  `_flatten_subcomposites` rebuilt a composite's wiring from the port schema
  and dropped what the caller had written.

  | | measured | now |
  |---|---|---|
  | sub-composite `initial=` dropped | standalone `x(10)=2.891216716`, nested `0.683939773` — **4.2×**, 0 warnings | merged with the namespace prefix; caller's own `initial=` wins |
  | parent `topology=` row for a sub-composite key | discarded, target path never reached the store, 0 warnings | raises, naming the flattened spelling to use |
  | topology key that is not a port | port took its auto-path instead — **99.7%** downstream error, 0 warnings | raises, listing the schema's ports |

  The port-name check already existed in `validate_topology` and was
  unreachable from the constructor, because the row was rebuilt before
  validation saw it.

- [x] **P0.94 — `store_keys()` was not reproducible across processes.** Filed
  and fixed 2026-09-12. Zero-padded spellings of one number (`node2`,
  `node02`) produce the same natural-sort key, and the source is a set, so ties
  resolved by hash order: **3 distinct column layouts across 8 `PYTHONHASHSEED`
  values**, and a state vector saved in one process reloaded permuted with no
  error. The path itself now breaks ties, giving a total order — 8/8 seeds
  identical.

- [x] **P0.95 — `Composite.flatten` compiled one XLA operand per store
  path.** Filed and fixed 2026-09-12. The compile is superquadratic in the
  path count with a *climbing* exponent (n^1.92 → 2.19 → 2.54), 742 s at
  n=50 000 and unfinished after 40 minutes at n=100 000, at flat memory and
  with no hallsim-level message — XLA's own `slow_operation_alarm` at 2m43s
  was the only diagnostic anywhere. It is slower warm as well:

  | paths | value type | before | after |
  |---:|---|---:|---:|
  | 2 000 | python float | 59.6 ms | **1.56 ms** |
  | 2 000 | device scalar | 32.7 ms | **4.73 ms** |
  | 2 000 | device `(8,)` | 49.4 ms | **5.48 ms** |

  *Fixed* by assembling the array in numpy when nothing is traced, keeping
  `jnp.stack` for the traced path where a tracer is the only thing that can
  carry the value. Shape polymorphism, `jit`, and forward/reverse gradients
  all verified unchanged. This was one of the stop-rule instances — a bare
  `jnp.asarray(list)` beat the framework 17× — and it is now closed.

- [x] **P0.96 — `build_rhs` computed a per-process abstract trace and threw it
  away.** Filed and fixed 2026-09-12. `_assignments_read_by` ran
  unconditionally and its first statement is `_columns_read`, one
  `jax.eval_shape` per process, whose result the loop never uses when there are
  no ASSIGNED ports. **87% of `build_rhs`, 24.7× at N=5000**, and the sole
  source of its superlinearity (N^1.23 → N^1.005 without it). The early-out
  pattern already existed eleven lines earlier for a sibling method.

- [x] **P0.97 — `SchedulerResult.ok` raised on any composite with a stochastic
  member.** Filed and fixed 2026-09-12. Lanes report either a diffrax `RESULTS`
  enum or a plain string, and comparing the two raises `Can only compare
  equality between enumerations of the same type` rather than returning False —
  so the documented health check was unavailable on the lane where a silently
  truncated run is most likely. Both spellings are now handled.

- [x] **P0.98 — Composing members on different declared clocks emitted no
  warning from anywhere.** Filed and fixed 2026-09-12. dp14 (days) with gz06
  (hours), unreconciled: **0 p53 peaks instead of 10**, 24.46% mean error,
  `res.ok=True`, 0 build warnings, 0 run warnings from `Composite`, the
  validator or the `Scheduler`. A new `ClockChecker` compares each member's
  effective clock — `native_time_seconds × time_scale`, which reconciliation
  equalises — and raises a unit ERROR naming both clocks and the remedy, in
  keeping with this repo's rule that unit conflicts raise while everything else
  warns. It names members whose clock was *assumed* rather than declared, since
  there the mismatch may be an undeclared unit. Verified that the
  multi-hallmark composite still builds: all three members reconcile to
  `effective=86400`.

- [x] **P0.99 — `with_params` could not address a nested process.** Filed and
  fixed 2026-09-12. The address was split on the *first* dot, but a nested
  process is itself named `<outer>.<inner>`, so `cell.decay.rate` raised
  `KeyError` and `calibration_targets()` returned addresses that `with_params`
  then rejected. Splitting on the last dot handles both spellings.

- [x] **P0.100 — The stiffness verdict cache missed on a one-ULP difference in
  `macro_dt`.** Filed and fixed 2026-09-11. `_integrator_signature` compared
  `macro_dt` as an exact float, and callers derive it by subtracting window
  bounds: `(t0 + span) - t0` differs from `span` by an ULP that varies with
  `t0`. Measured in the neural-ODE shooting fit, one warmed verdict was found
  by one window and missed by the rest — 6 of 13 lookups hit. Rounded to 12
  significant digits in the key; no two `macro_dt` a stiffness verdict can
  distinguish are that close. `fit_neuralode_shooting` also never called
  `warm_up`, so every step routed by cold-cache fallback to the implicit
  solver; with both fixed the learned p53 field measures **non-stiff**
  (`max|Re λ| = 36.5` against the mechanical model's 3.26e+05) and routes to
  Tsit5, **3.5× faster end to end** (1057 s against 3703 s) at bit-identical
  loss.
- [x] **P0.101 — A stochastic member read its coupling inputs from unfilled slots: the assignment pass it was handed was the derivative's pruned one.** `build_rhs` prunes the assignment pass to what a derivative reads (2026-09-11 night, `_assignments_read_by`), and both stochastic lanes took their pass from `build_rhs().assign_*`. An edge that feeds only a reaction-level member — every edge into Proctor 2007 once it runs as one — is read by no derivative, so it left the pass, and the member read the raw flat slot instead: `p07/ROS` at 0.0 and `p07/k1_signal` at its port default 0.005 for the whole run, while the saved trajectory (materialised through the complete pass) showed the right 14.1 and 0.0102. Measured 2026-09-12 on the multi-hallmark composite with `p07.as_stochastic()`, 4 cells, control: MisP 0 and free Ub 300 at every save point against the mean field's 5–7 and 50–75, NatP growing linearly to 6 980 at day 14 against 252, 6 800 events per cell over 15 days where the same member standalone with ROS = 14 fires 48 000 in one day. No warning anywhere; `proteostasis_population.png` predates the pruning. The existing lane test drove its constant from a plain store path, which the pruning cannot touch. **Fixed 2026-09-12:** `Composite.assignment_pass()` is the complete, ordered, checked pass (what `materialize_assigned` already built), and both stochastic lanes apply that; the derivative keeps its pruned copy. `tests/unit/test_stochastic.py::test_an_assignment_only_the_stochastic_member_reads_reaches_it` drives the member's rate through a `StepSource` no derivative reads — zero events before the fix, decays after.

- [x] **P0.37 — `rest_residual` is a global ratio, so one large state with zero
  derivative hides that every other state is moving.** Filed 2026-09-04.
  `‖f(y₀)‖/‖y₀‖` puts every state in one quotient. A species that is large and
  stationary contributes to the denominator and nothing to the numerator, so it
  divides the residual down and the model reads "at rest".

  Measured on Stucki 2005 (BIOMD0000001059). Reported `rest_residual` **0.0415**
  — comfortably the best of any candidate screened this session, and the reason
  it was promoted past four rejected models. The `smacmit` pool sits at 10 with
  derivative exactly 0 until its event fires, contributing ~10 to ‖y₀‖ and 0 to
  ‖f(y₀)‖. **Per state, τ is 1.2–3.0 s against a 7000 s horizon.** Nothing in
  that model is at rest.

  What it hid: with the insult removed entirely (`k7 = 0`), active caspase-3
  rises 0.7104 → 6.65 and crosses the model's own commitment threshold
  `c3 ≥ 4.5` at **t = 690 s**, 1310 s before the insult is scheduled to arrive
  at t = 2000. The apparent switch is relaxation from a non-rest IC to the
  single attractor, which sits above the threshold. The entire pro-apoptotic
  insult moves caspase-3 by **log2FC +0.11**. This is DallePezze's P0.14 defect
  in a sharper form, and the screen that was supposed to catch it reported the
  best rest residual of the day.

  *Fix:* report `rest_residual` **per state** alongside the global ratio, and
  make `ScreenReport` flag the case where the global figure is dominated by
  states with near-zero derivative. `diagnostics.rest_timescale` already
  computes per-state τ — the intake summary just does not surface it.

  **Related, and now overdue:** the zero-perturbation control run specified in
  [design-spontaneous-endpoint.md](design-spontaneous-endpoint.md) would have
  caught this in seconds, without a reviewer. It has now been the deciding
  check on two models (DallePezze, Stucki) and remains unbuilt. It belongs
  before the reviewer panel in the intake order, not after it.

  **Closed 2026-09-12:** `ScreenReport.rest_tau` and `rest_state` report exactly this — how fast the quickest state leaves its declared initial condition, and which state — alongside the norm, and `not_at_rest` reads off them; the intake protocol in CLAUDE.md documents it. The global ratio stays as a summary, no longer as the verdict.

- [x] **P0.62 — `rest_residual` is normalised by `‖y₀‖`, so one large species
  hides every other state's motion.** Filed 2026-09-06.

  Proctor 2013 reports `‖f(y₀)‖/‖y₀‖ = 2.48e-05` and reads as equilibrated. It
  is not: `‖y₀‖ = 100,006` and `Aggrecan_Collagen2` alone is 100,000 of it.
  Per species, `IL1` has **τ = 0.03 h**, and two states drift with no stimulus
  — `Matriptase` to 0.6% of its IC, `TIMP3` to exactly 2× (its IC is half its
  own basal steady state). The aggregate was reported to the user as the
  candidate's strongest property.

  Affects any model with a wide magnitude spread, which is most of them.

  *Fix:* report a per-species relative rate — `|f_i(y0)| / max(|y0_i|, floor)`
  — and flag the worst, alongside the norm.

  **Closed 2026-09-12:** the per-species rate is `ScreenReport.rest_tau` with the worst state named in `rest_state`; see P0.37.

- [x] **P2.5 — sbmltoodejax's `w` vector is computed and thrown away.**
  Assignment-rule species report stale constants; a model's own conservation is
  visibly violated in the output with no warning. Fluxes are unreadable and
  unusable as coupling sources.

  **Closed 2026-09-12:** obsolete. sbmltoodejax was deleted with the native importer (`hallsim.sbml_core`); the member program computes every assignment rule, `Composite.materialize_assigned` writes assigned species into the saved trajectory, and reaction velocities are readable through `SBMLCore.reaction_velocities`.

- [x] **P0.87 — A scalar port bound to several store paths reads only the
  first, through a complete run.** Filed 2026-09-12. Finite, plausible numbers,
  0 warnings, and two of three bound paths contributing nothing. *Fix:* decide
  what the binding means — sum the paths, forbid the binding, or make a
  multi-path port a distinct declaration — and make the other two cases an
  error.

  **Fixed 2026-09-12:** forbidden. `build_rhs` checks every binding: a plain port binds one path, a block port exactly its element count; anything else raises naming the process, the port, the paths and the block-port declaration to use. `tests/unit/test_port_binding.py`.

- [x] **P1.11 — A `ParameterRef` is never validated against the field it
  names.** Point one at a tuple-valued field — `HillActivationEdge.K`, `.n`,
  which are `tuple` and deliberately *not* `calibratable` — and nothing objects.
  Substitution writes a scalar over the tuple and the run dies inside
  `HillActivationEdge.derivative` with `TypeError: iteration over a 0-d array`,
  several frames from anything the user wrote. Observed in an agent session,
  which lost a fit step to it and concluded the framework had a bug in the edge.
  *Fix:* validate every `ParameterRef` at problem construction — the field must
  exist, must not be static, and its current value must be a scalar. Say which
  of those failed and, for a non-`calibratable` field, that fitting it is
  unsupported. The check is cheap and the failure it replaces is unreadable.

  **Fixed 2026-09-12:** every `ParameterRef` is validated when the problem is wired — the field must exist on the process, must not be a static field, and must hold a scalar — and the error names the reference, the address and which of the three failed (a tuple-valued Hill `K`/`n` is named as not fittable). Extended the same day: a process that declares a fittable surface (`calibratable_params()`) is the authority on it, so a reference outside that surface is refused too — a compartment size of an imported model is named as geometry that scales every concentration, not a rate. `tests/unit/test_parameter_ref_validation.py`.

- [x] **P0.65 — A coupling edge with `timescale=None` gets its own scheduler
  group, so `macro_dt = span` freezes the model it couples.** Filed
  2026-09-06 (Proctor 2013 maths review, FW3).

  `HillEdge.timescale` defaults to `None`, so `auto_groups` cannot place the
  edge with the process it drives and gives it a group of its own. Run with
  `macro_dt = t_end` — a natural choice, and the one
  :func:`hallsim.intake.coupling_response` makes — that is a **single Lie step
  over the whole span with every other group frozen**. The RHS is correct
  throughout; only the schedule is wrong.

  It produced "a fully plausible, fully wrong reject-this-model number" on a
  reviewer's first pass. Nothing warns.

  `coupling_response` itself is not currently exposed — it builds a
  single-process composite, so there is exactly one group (verified on
  MODEL2201210001 and BIOMD0000000534). It becomes exposed the moment the
  function is pointed at a composite with edges, which is the obvious next use.

  *Fix:* an edge should inherit the timescale of what it drives, or grouping
  should refuse to isolate a process whose ports all bind another group's
  paths. Failing both, warn when a group contains only edges.

  **Fixed 2026-09-12:** `auto_groups` places a process with no timescale in the group of a process that reads what it writes, failing that one whose output it reads, failing that a group of its own — so a coupling edge solves inside the window of the model it drives instead of across a split from it. The multi-hallmark composite's grouping is unchanged (its edges declare timescales). `tests/unit/test_untimed_grouping.py`. Same fix closes P1.24.

- [x] **P1.24 — A coupling edge with no `timescale` is auto-grouped away from
  the models it couples, and the default macro step then carries an O(1)
  splitting error behind a warning with no number on it.** Found 2026-09-11
  by the composite conformance case (`scripts/conformance.py`). Two
  imported models sharing a species, a Hill edge, a gain level and a clamp:
  `auto_groups()` returns `{group_0: [a, b], default: [drive, bridge, hold]}`
  because the edges' `timescale` is `None`, and Lie splitting at the default
  `macro_dt = 1.0` leaves the clamped species 54% off the monolithic
  solution — libRoadRunner and COPASI on the exported document, and hallsim
  itself with all five processes in one group, agree to 1e-7. First order
  in the step, as Lie splitting is:

  | macro_dt | worst species | rel. dev |
  |---|---|---|
  | 6.0 | a_B | 8.8e-1 |
  | 1.0 | a_B | 5.4e-1 |
  | 0.1 | a_B | 9.0e-2 |
  | 0.01 | a_B | 8.1e-3 |

  The warning says a cycle is cut and to size `macro_dt`; nothing on the
  result says how far the run sits from the unsplit one.
  *Fix:* an edge that declares no timescale has no dynamics of its own and
  belongs on its neighbours' clock — group it with the processes it reads
  and writes. And when a cycle does cross groups, put a splitting-error
  estimate (one macro step re-run at half size) on the result.

  **Fixed 2026-09-12** with P0.65: an untimed edge joins the group of the model it drives, so the conformance composite's five processes no longer split across the edges at the default macro step.

- [x] **P0.86 — One eager `run()` disables forward-mode autodiff for that
  Scheduler.** Filed 2026-09-12. `_plan_for`'s memo key carries `y0`'s shape
  and dtype; a JVP tracer shares both, so the plan built eagerly — carrying
  `RecursiveCheckpointAdjoint`, a `custom_vjp` — is a cache *hit* under a later
  forward trace and `_resolve_adjoint` never runs. Measured on dp14, and the
  order is the whole finding:

  | first call | then `jacfwd` / `jvp` |
  |---|---|
  | `jacfwd` | both fine, 79.68600986 |
  | **eager `run()`** | **both raise** `TypeError: can't apply forward-mode autodiff (jvp) to a custom_vjp function` |
  | `jax.grad` | both fine — reverse mode does not poison the memo |

  "Evaluate eagerly, then differentiate" is what `Scheduler.run`'s own
  docstring advertises, and `warm_up`-then-differentiate is the contract the
  stiffness cache is built around. *Fix:* the memo key has to separate a
  concrete call from a traced one — shape and dtype do not, because that is
  exactly what a tracer reproduces.

  **Fixed 2026-09-12:** the plan memo keys on the adjoint the run will use — resolved from the trace, `ForwardMode` under a JVP tracer — rather than the one asked for, so an eager plan carrying the `custom_vjp` adjoint is not a hit for a later forward-mode trace. `tests/unit/test_forward_mode_after_eager.py`: eager run, then `jacfwd` of the same call.

- [x] **P1.29 — `symbolic_field` folds a boundary species' time-dependent rule into a constant.** Found 2026-09-11 by `scripts/bench_field.py`: the DallePezze field re-emitted from `hallsim.structure.symbolic_field` agrees with the member's program at t = 0 to 6e-16 and disagrees at every later time by up to 6e4 relative on `DNA_damage`. `Irradiation` is a boundary species whose rule is a piecewise in time (a pulse for 0 ≤ t < 0.003472 days); the symbolic form lists it under `field.parameters` at its initial value 1.0, so the generated field irradiates forever (663 steps against 1 140, day-14 state off by 3.4e3 relative). The compiled program and the composite RHS are right — they refresh boundary rules through `boundaryfunc` — so no solve is affected; what is affected is everything built from the symbolic form: `identifiability.structural_redundancy` (which now lists `Irradiation` as a parameter) and any exported single function. The "68 ms for the identical field as one generated function" behind P3.21's factor of two was this field, a different and harder problem; the like-for-like numbers are in P3.21 now. *Fix:* a boundary species with a rule is a rule in the symbolic form, not a parameter — emit it as a `TIME`-dependent expression in the derivatives and keep `parameters` to declared constants.

  **Fixed 2026-09-12:** `SBMLProcess.boundary_rules()` exposes the rules of the boundary species the field reads, in the model's own symbols, and `symbolic_field` substitutes them where the derivative reads them (recursively, so a rule's own parameters and `TIME` bind as everything else does) instead of listing the species as a constant parameter. DallePezze's `DNA_damage` derivative now carries the irradiation pulse as a piecewise in time and `Irradiation` is gone from `parameters`. `tests/unit/test_symbolic_boundary_rules.py`; the symbolic-form and identifiability suites pass unchanged.

- [x] **P3.22 — Routing a 10 000-state group costs a minute: the matrix-free estimate needs 75 000 Jacobian products on a clustered spectrum.** Measured 2026-09-12 on the block-port chain (`scripts/bench_scheduler.py chain:10000`): `Scheduler.plan` 67 s, of which `analyze_groups` 59 s and 74 633 Jacobian-vector products through ARPACK (k = 32, 256-vector Krylov space, tol 1e-3), against 1 597 products at 1 024 states — a ring's top eigenvalues differ in the seventh digit at 10⁴ and the restarts multiply. The verdict is right (abscissa 2.05, not stiff; the 8-state block stiff at 10⁴) and the solve it enables takes 1.1 s, so the plan costs sixty solves; it is cached per `Scheduler` instance, not per composite — a fresh `Scheduler()` on the same composite measured again (second plan 50.9 s), and the benchmark's every variant paid it — so nothing is wrong, only slow, and at 10⁵ it would be an hour per instance. *Proposal:* the verdict reads the abscissa to a factor, so bound it before estimating it. The coloured sparse Jacobian (`structure.jacobian_pattern` + `compressed_jacobian`) costs as many products as the pattern has colours — three for a chain, tens for a reaction network — and Gershgorin's discs on its rows give an upper bound on the abscissa in one pass. A bound below the explicit-substep budget decides "not stiff" outright; only a group whose bound exceeds it goes to the eigenvalue estimate, and that one can ask for k = 8 at tol 1e-2 with a capped iteration count (measured on the 1 024 ring: 1 725 products). Over-routing to implicit on a loose bound is the safe direction and would show up in the benchmark, not in a wrong answer.

- [x] **P3.24 — A single arm and absolute data could not be stated.** Filed and fixed 2026-09-19. Every arm had to be a `(condition, baseline)` pair under one global `normalization`, so a single time course was written as a pair of the condition with itself, and the loss's names (`model_lfc`, `Δ_data`) and calibration.md said fold change was the only comparison, although a `raw` mode existed, as log2 of the value with the model's units assumed. **Fixed:** each arm is an `Arm(condition, reference)`, the reference being `"t0"` (its own start, the default), another condition's name, or `None`, in which case the value itself is compared in the data's units through `GeneReporter.scale`, a fixed conversion. A plain condition name stands for `Arm(name)`. `arm_pairs` and `normalization` are gone from the problem (`arm_pairs` remains as a derived view for figure code), `model_lfc` is `model_readout`, and `GeneExpressionDataset.arm_deltas` takes the same arms so the data contrast follows the model's.

- [x] **P0.110 — Every rate mapping failed inside a jitted solve: the guard against a zero base value staged the concrete array.** Found 2026-09-20 by the generic page (`hallsim.view`) on its first composite: `ParameterMapping.value` checked `bool(jnp.all(jnp.asarray(base) == 0.0))` after confirming `base` was concrete, and inside any trace a `jnp` call on a concrete array is staged, so the `bool` hit a tracer. Only level mappings (which skip the guard) survived, which is why the hallmark-lever page's jitted solve had been broken since the guard landed on 2026-09-19 without its slow test running. **Fixed 2026-09-20:** the guard reads the array with numpy, which a trace does not stage. Regression: `tests/unit/test_handles_under_jit.py` applies a rate mapping under `jax.jit` and `jax.grad`.
- [x] **P0.109 — `screen_process(atol=...)` raised, and the screen called every molar-scale model dead.** Found 2026-09-20 by an outside agent screening Kowald 2006 (BIOMD0000000108), whose concentrations are in M: `atol` fell into `**sched_kwargs` while the solo run passed the production default by name, so the Scheduler saw two values; and the vanishing verdict was an absolute floor, `|y(t_end)| < 1e-9` on every state, which a live model at 1e-12 M cannot clear. **Fixed 2026-09-20:** `atol` is an argument of `screen_process`, held the same across the loose and tight runs and carried into the tunability check and the native reference integrator; a state is vanishing below `max(atol, 1e-6 × the trajectory's peak)`, nothing on its own scale or below what the solver resolves. Regression: `tests/unit/test_diagnostics.py::test_screen_takes_an_absolute_tolerance` screens a decay from 1e-12 M at `atol=1e-18` and expects a pass.
- [x] **P0.85 — `fit_neuralode_shooting` returns the last iterate, not the
  best one.** Filed 2026-09-12. The loop tracks no best-so-far, so a fine-tune
  that converges and then drifts hands back the drifted weights. Measured on
  the §3.3 block, 250 steps: 0.1196 at step 0, 0.0320 at 124, 0.0355 at 186,
  0.0524 at 248 — the returned block is ~1.6× worse than the one the run
  passed through. Keeping the argmin is not a one-liner, because the logged
  loss is on a resampled minibatch and ranking on it would chase sampling
  noise; it needs a fixed evaluation batch held aside for the purpose. Until
  then, callers that care must score the stage against something external —
  which is what the demo does, and why the drift was visible rather than
  merely shipped. **Fixed 2026-09-20:** both NeuralODE trainers are wrappers over `CalibrationProblem`: the block is a `LearnedRef` fittable, each shooting window a batched condition from the observed state (`shooting_conditions`), derivative matching the `Collocation` term alone, and the Calibrator's best-iterate tracking applies. With a minibatched loss the iterates are ranked every `eval_every` steps on the whole objective, or on `eval_loss_fn`; the shooting wrapper ranks on one fixed draw of eight times its step batch, the fixed evaluation batch this entry asked for, and each stage warm-starts from the previous stage's best. A fixed draw of 512 collocation samples was tried first and ranked 9,000 iterates by luck (derivative block amplitude error 0.167 against 0.027); ranking on the whole objective gave 0.045, and the fixed 256-trajectory draw selected the same iterate. Regression guard, the hybrid demo's provenance (`outputs/multi_hallmark_hybrid/provenance_*.json`), held-out amplitude error: old loop 2026-09-14 0.0097 derivative / 0.0101 shooting; wrappers 2026-09-20 0.0167 / 0.0317. Three minibatch seeds of the derivative stage on the new path gave in-sample amplitude errors 0.045, 0.017 and 0.021 with the old loop's single 0.027 inside that range, so the derivative difference is seed spread; the shooting block is one run each side and its gap is not yet attributed. The derivative stage runs in 68 s against the old loop's 1,012 s, whose permutation draw over 4e5 samples cost 140 ms a step.

  **Fixed 2026-09-12:** a Gershgorin bound on the group's Jacobian runs before any eigenvalue estimate — over the coloured sparse pattern when the pattern is small (its size is estimated from port widths first; a 10 000-wide block port would materialise 10⁸ entries, so it is not built), else in column chunks of 256 directional derivatives, never holding n × n. A bound below the explicit-substep budget certifies "not stiff" (`GroupStiffness.bounded`); only a group it cannot clear pays for the estimate. On the block-port chain at 10 008 states `analyze_groups` went 59 s → 1.6 s and `Scheduler.plan` 67 s → 0.9 s, with the same routing (Kvaerno5 on the 8-state block, Tsit5 on the chain; the chain's bound 3.05 against a measured abscissa 2.05). `tests/unit/test_stiffness_large_group.py` covers both branches. The verdict cache is still per Scheduler instance.

- [x] **P0.103 — A cached core runs its stochastic, discrete and event processes at the parameters the core was built with, so every arm of an eager sweep uses the first arm's.** Found 2026-09-12 from the lever page: at Loss of Proteostasis 1.0 (which sets p07's `k69`, proteasome activity, to 0) the mean field reached 1060 misfolded protein and 6321 aggregates while the population stayed at 6 and 3 — a lever that moved the deterministic arm and left the reaction-level arm flat. `Scheduler._build_core` closes over `stochastic_procs` / `discrete_procs` / `event_procs` and passes the composite separately; the continuous groups read the composite handed to the call, those three read the closure. A core built under a trace is deliberately not cached, so this could not show while a caller jitted around the run — `demos/hallmark_levers.py` did until `a3007f3` made the population eager to reach the threaded batch lane, at which point the core became cacheable and every setting after the first ran Proctor at the control preset's rates. Isolated: one `Scheduler` run at `k69=0.001` then `k69=0` returned the first run's 5 molecules for both, where a fresh `Scheduler` on the second returned 961. *Fix:* bind each process from the `composite` argument of `_run_scan_continuous` / `_run_scan_hybrid` rather than from the captured dict. Regression test `test_a_reused_scheduler_reads_reaction_rates_from_each_composite` runs a decay network at k=8 then k=0 through one `Scheduler` in both orders and asserts the second reflects its own rate; it fails against the captured binding. `tests/unit/test_reused_scheduler_hybrid_lane.py` does the same for the compiled discrete/event lane: a kick of 5 then 0 and a counter step of 1 then 0 through one `Scheduler`, both orders, against a fresh one. The class matters beyond this page: any eager parameter sweep, calibration loop or bifurcation scan that reuses a `Scheduler` over a composite carrying one of those three process kinds was silently running every arm at the first arm's parameters.
- [x] **P0.104 — `Composite.with_params` rejected the dotted address its own docstring shows.** Found 2026-09-18 by an outside reviewer following `docs/calibration.md`: `with_params({"p07.parameters.k1": k1})` raised `KeyError: No process 'p07.parameters'`. The key was split on its last dot (for nested `outer.inner` process names) while `write_param` needs the field as `parameters.k1`; `CalibrationProblem.with_overrides` split on the first dot, so the two routes disagreed on the same key. The reviewer finished the tutorial by replacing the parameters dict wholesale. **Fixed 2026-09-18:** `process.split_param_address` takes the longest process name the address starts with and hands the rest to `write_param`; `with_params`, `with_overrides` and the demo's `--fit process.key` addresses all go through it. The tutorial's rate-recovery block is self-contained and runs as written (k1 0.005 → 0.01199 against a true 0.012). Regression: `tests/unit/test_composition.py::TestParameterOverrides::test_with_params_reaches_a_parameters_entry`.
- [x] **P0.105 — `timescale` and `dt_step` were pytree leaves, so any jitted or differentiated function carrying a process pytree turned them into tracers and `auto_groups` failed inside it.** Found 2026-09-18 by an outside agent hand-rolling a `jax.grad` loss over a two-model composite: the sort in `auto_groups` raised on a tracer, with no message pointing at the cause. The fields were exempt from float-to-array coercion (kept as Python floats) but not static, which the code comment beside them already contradicted. **Fixed 2026-09-18:** both are `eqx.field(static=True)`, so a trace cannot reach them; `tests/unit/test_composition.py::test_grouping_fields_are_structure_not_pytree_leaves` groups a composite inside `jax.jit`.
- [x] **P0.35 — `Scheduler` + `expand_events` costs 223.80 s where one jitted
  `dfx.diffeqsolve` over the same RHS costs 0.0934 s warm — 2395×.** Measured
  2026-09-04 on Kollarovic 2016 (BIOMD0000000632, 8 species, one event), both
  sides same maths, same machine, reported in
  `docs/review-kollarovic2016-maths.md` §7.
  **This is the halt condition in CLAUDE.md**, not a performance note: a user
  is 2395× better off bypassing the framework on this shape of problem, which
  is the single most informative signal the repo can produce about itself.
  The cost is **~1.2 s of fixed overhead per macro step, independent of span**,
  so it scales with the number of sync points rather than with the work done.

  **Narrowed 2026-09-04 — it is the event machinery, not macro stepping.**
  Second data point on Kallenberger 2014, 16 species and *no events*: a
  single-group composite takes the fast path and ignores `macro_dt` entirely
  (endpoint difference identically 0 from `macro_dt` 240 down to 1), and
  forcing two groups gives a warm wall of **4–7 ms total** for 1 to 60 macro
  steps — **0.1–4.5 ms per macro step against 1.2 s**. Macro stepping is not
  intrinsically expensive. The 2395x is specific to the event path, which is
  where the fix should look.
  An event composite is exactly the case that forces many macro steps, so the
  overhead lands hardest on the feature that motivated the multi-rate design.
  Note this is dispatch and orchestration cost, not solver cost — the same RHS
  integrates in 93 ms.
  *Fix:* find what costs 1.2 s per macro step and remove it. Candidates to
  measure first: re-tracing the group solves per macro step (see the "tracing
  is not compilation" invariant in CLAUDE.md — 0 recompiles is necessary, not
  sufficient), rebuilding the store view or the port dicts per step, and
  event-condition evaluation outside jit. Until this is closed, no timing
  number from an event composite means anything, and the multi-rate path
  cannot be recommended for the models it was built for.
  **Fixed 2026-09-18, root cause found by profiling.** The per-macro-step cost was a compile per window: the eager macro loop handed the window bounds to the group solve as Python floats, and diffrax's own jit baked them into the traced program as constants, so every `(t, t_next)` was a new cache key and every macro step traced and compiled the solve again. The interpolated-coupling path baked the previous group's `(t0, t1)` into the next group's fill the same way. Measured on the Martinez-Guimera 2017 + Passos 2010 composite (two groups, three SBML events, a level edge): cold 4.4 s for 10 macro steps and 8.3 s for 20 before, 0.6 s for both after, warm 0.2 s either way; the single-group compiled scan was flat throughout, which is why the demo never showed it. Fix: `_solve_group`, `_solve_group_interpolated` and the interpolant handed between groups carry `jnp.asarray` bounds. The 2395x figure of 2026-09-04 predates the compiled hybrid lane and is superseded by these numbers.
- [x] **P0.106 — A composite with events could not be calibrated: the compiled lane's event record was materialised eagerly, and under the jitted loss that read a tracer.** Found 2026-09-18 by an outside agent whose freshly composed composite (two SBML imports carrying events, one level edge) crashed in `CalibrationProblem.fit` with a `TracerBoolConversionError`; the shipped demo composite has no events and never showed it. After the hybrid scan returns, `_execute` builds `EventRecord`s from the `event_fired` array with Python `bool(...)`, which a trace cannot do. **Fixed 2026-09-18:** under a trace the record is skipped (the deltas were applied inside the scan; nothing reads `result.events` inside a loss); eager runs still record every firing. The agent's reproducer (`repro_calibration_tracer_crash.py`, three fit steps on that composite) runs to completion. **Second occurrence, fixed 2026-09-19:** the same `bool(...)` sat in the eager macro-step loop's event branch, which is the path a multi-group composite with events takes under interpolated coupling (the scan lane takes events only under frozen coupling). The same agent hit it as soon as its composite gained a second timescale group. Under a trace the masked delta now lands every window, zero where nothing fired, and no record is kept; `test_an_event_composite_with_two_groups_runs_inside_a_trace` pins it.

- [x] **P0.107 — An imported model's translated events carried a JAX array inside a static field, so two imports of the same file were different structures.** Filed and fixed 2026-09-19. `SBMLEvent.time_scale` was a plain float field, which `__check_init__` coerces to a 0-d array, and the events sit in `SBMLProcess._events`, a static tuple: equinox warned "A JAX array is being set as static" on every import of a model with events, and the array hashed by identity, so the same model's structure differed across instances and every structure-keyed cache missed. Seen on BIOMD0000000287. **Fixed:** `time_scale` is a unit conversion, structure not value, and is static on the imported process and on `SBMLEvent`; `reconciled_to` and `expand_events` set it as a float through `write_param`'s static path. `test_an_import_with_events_is_one_structure` checks that no static field holds an array and that two imports share one treedef.

- [x] **P0.108 — An event-carrying model's protocol was invisible, so a wrong clock on it went unnoticed and the protocol was dropped whole when one input was driven.** Filed and fixed 2026-09-19 from an outside agent's run on BIOMD0000000287 (Passos 2010). The file declares no time unit; the import warns and assumes seconds. The agent passed `native_time_seconds=3600`, and the model ran 3600x slow: its irradiation events at 172800 and 172860 native units, 48 h and 48 h + 60 s on the seconds clock, sit 20 years out on the hours clock, and a 14-day composite covered 336 model-seconds. p21 moved by 4e-6 in both arms, and the agent concluded the damage axis was unidentifiable and four parameters confounded; on the seconds clock the native protocol takes p21 from 0.33 to 15.9 by day 4. The event translation was logged at INFO, which default logging hides, so the agent believed events were dropped at import; and driving an event-owned species refused with "drop the events", so the agent dropped all three, the day-8 `kp38ROS` switch included. **Fixed:** the import logs the protocol, every event's trigger time in native units and on the clock, and warns when it ends more than ten years after t=0 on the declared clock; triage flags the same; `provenance()` carries it as `events`; `with_species_input` on an event-set species drops only the events that write it, says so with their schedule, and refuses only an event that also writes something else; `without_events` takes names; `drive_pulse` drives a species too and takes its `dose` from that schedule (`native_input_level`), with `native_input_exposure` integrating it for the mismatch check.
- [x] **P3.25 — `process_from_sbml(<accession>)` could not fetch 400 of the 1,096 curated BioModels deposits.** Found 2026-09-20 by the corpus census (`simulate census run`): the download helper asked for `<accession>_url.xml`, which is the main file only on older deposits. From BIOMD0000000234 onward the main file often keeps the author's name (`GemcitabineCorrected.xml`, `Philipson2015.xml`, `Csikasz-Nagy2006.xml`) and the conventional name answers HTTP 400, so `simulate find` listed candidates that `.fetch()` and `triage_sbml` could not open. **Fixed 2026-09-20:** `sbml_import._fetch_biomodel_main` tries the convention, and on an HTTP error reads the deposit's record and fetches the file it names as main. Regression: `tests/unit/test_sbml_import.py::test_biomodel_download_falls_back_to_the_records_main_file`.
- [x] **P3.26 — The importer failed on seventeen deposits with an exception of its own.** Found 2026-09-20/21 by the census (`outputs/2026-09-20_20-45-08/census.csv`). Thirteen raise `TypeError: Cannot convert complex to float` (BIOMD0000000059 BIOMD0000000408 BIOMD0000000490 BIOMD0000000601 BIOMD0000000731 BIOMD0000000925 MODEL1006230100 MODEL1006230112 MODEL1405070000 MODEL1806150001 MODEL1908050003 MODEL2003190006 MODEL2007090001): a constant expression — an initial assignment or a parameter — evaluates to a complex number on the sympy path (a fractional power of a negative base or a square root of a negative intermediate, in every case a quantity the paper integrates as real). Three raise `TypeError: Invalid NaN comparison` (MODEL1807180003 MODEL1808150001 MODEL1910030001) and one `BadSignatureError: Duplicate symbol` (MODEL2003040001). libRoadRunner and COPASI run them. The fix for the first is to evaluate such constants with real-valued semantics (`sympy.re` where the imaginary part is zero, else an error naming the expression); the other two are one-line guards once the offending construct is read. **Fixed 2026-09-21:** the complex number was a stale value — the importer seeded a rule's target from its value attribute, so a later rule read 0/0 at t = 0; targets are no longer seeded, and a genuinely complex constant raises naming the expression. NaN is a symbol that lowers to `jnp.nan` at print time, so a comparison against it is false as IEEE says rather than a sympy error, and a lambda that binds a variable twice binds its first argument. Regressions: `tests/unit/test_sbml_core.py::test_a_rule_targets_value_attribute_is_not_read`, `::test_nan_in_a_comparison_imports_and_reads_false`, `::test_a_bound_variable_named_twice_binds_its_first_argument`.
- [x] **P3.30 — A species with no initial value and a compartment set by a rule were refused.** Counted by the census 2026-09-21: 118 and 102 deposits. **Fixed 2026-09-21:** an unset species or parameter defaults to zero with a warning, as libRoadRunner and COPASI do; a compartment a rate rule drives is integrated and one an assignment rule sets is assigned, values being amounts throughout, with the dilution term on a rate-ruled concentration. Conformance against libRoadRunner: Schaber 2012 and Zi 2011 to better than 1e-7. Regressions: `tests/unit/test_sbml_core.py::test_unset_initial_value_defaults_to_zero_with_a_warning`, `::test_varying_compartment_by_rate_rule_keeps_amounts`, `::test_varying_compartment_by_assignment_rule`.
- [x] **P1.31 — Thirty-nine BioModels deposits diverged or raised under the Scheduler's default routing while an independent integrator kept them bounded.** Found 2026-09-20/21 by the corpus census. **Fixed 2026-09-21**, after each of the 39 was run against libRoadRunner and under explicit-only hallsim at both screen tolerances (`outputs/census/2026-09-20_20-45-08/triage_divergences*.jsonl`); they were four things. Twelve had a Jacobian that is not finite at y0 (a square root or fractional power of a state that starts at zero): the stiffness analysis raised, the fallback routed every group implicit, and Newton could not use that Jacobian either — a non-finite Jacobian at y0 now routes explicit (`tests/unit/test_multiscale.py::test_a_non_finite_jacobian_at_y0_routes_explicit_and_runs`). Thirteen were the screen's growth heuristic calling a model that grows past 1000× and is still rising "exploding", then reading the reference's identical peak as a framework fault — agreed growth is now the `growing` advisory (`tests/unit/test_diagnostics.py::test_agreed_growth_is_growth_not_divergence`). One failed only at the loose tolerance, which the screen now reports as a tolerance finding rather than a failed model. Eight turned stiff along their trajectory after a non-stiff verdict at y0 (Eftimie 2017's logistic tumour), and the Scheduler now runs a solver ladder: a group whose explicit solve fails is re-run on the implicit solver, a stiff group runs the fifth-order implicit solver under `LADDER_STEP_BUDGET` and moves to `Kvaerno3` with diffrax's per-step chord if it runs out, and the verdict is remembered (`::test_a_model_that_turns_stiff_is_rerouted_to_the_implicit_solver`). Five the reference could not run either. What the ladder cannot reach is P3.31.
- [x] **P3.29 — Twenty-three deposits did not finish the screen inside 900 s.** Found 2026-09-21 by the census. Every one simulates its ten native units in libRoadRunner in under 0.13 s, so the cost was hallsim's. **Fixed 2026-09-21** for the mechanisms found: Carbo 2013 and its kind were the non-finite Jacobian of P1.31 sending a Newton to grind; Kerkhoven 2013's set was the fifth-order implicit solver with optimistix's per-stage chord at the screen's loose tolerance rejecting steps in cascade — 500 000 steps and failing where diffrax's per-step chord takes 1 528 — which the ladder's third rung now takes over after a hundred thousand steps (119 s to the right answer, against never). Timeouts that remain after the 2026-09-21 re-screen are the fixed-order limit, P3.31.
- [x] **P0.111 — The intake screen cost fifty seconds to a quarter of an hour per model where the solve is seconds.** Found 2026-09-21 when a re-screen of 409 deposits paced at three hours against libRoadRunner's milliseconds; the halt condition in CLAUDE.md. Measured: the tunability gradient through the solve was 56 s on Noble 1998 and the growth check's reference integrator (`odeint` at rtol 1e-12, five million steps) ran past thirteen minutes on Heldt 2012, while the Scheduler's warm solve of the same models is 0.1 s. **Fixed 2026-09-21:** the tunability probe differentiates the compiled core's rate function at sampled states (56 s → 0.75 s; the through-the-solve check stays behind `check_tunability="solve"`); the reference is a bounded bare-diffrax implicit solve; routing verdicts are shared across Scheduler instances (`_RUNG_MEMORY`) so a screen's tight and loose runs and a census's per-deposit instances do not each climb the ladder; the explicit rung has a step budget. Full triage: Heldt 13.5 s, Kerkhoven 62 s, Eftimie 79 s to a bounded reject. Regressions: `tests/unit/test_diagnostics.py::test_field_level_tunability_catches_a_non_finite_parameter_derivative`.
- [x] **P0.112 — A calibration problem could not be built for an arm with no observations.** Found 2026-09-21 by CI on a fresh checkout, which has no series matrix: `CalibrationProblem` stacked an empty column list for each arm's data block and raised, so the multi-hallmark demo's problem could not be constructed before its dataset was fetched. **Fixed 2026-09-21:** an arm without timepoints gets a block with no timepoints, `(n_readouts, 0[, n_batch])`. Regression: `tests/unit/test_cli.py::test_the_problem_builds_without_the_dataset`.
- [x] **P0.113 — The routing memory shared across Scheduler instances was keyed by structure alone.** Found 2026-09-22 by CI: `verify_plan` reported no moved verdict after a million-fold rate change, and a batched run inherited whichever verdict the previous test left behind. The memory that lets a screen's tight and loose runs and a census's per-deposit instances share one ladder climb had dropped the parameter digest from its key, the mistake `_param_digest`'s own docstring names. **Fixed 2026-09-22:** the memory is keyed by structure and parameter digest, with the structure's latest eager verdict kept separately for a traced run that cannot measure its own; an instance that takes a verdict from the memory records it as its own, so its traced runs follow the arm it was warmed on; the test suite clears the memory between tests. Regressions: `tests/unit/test_multiscale.py::test_verify_plan_reports_a_moved_verdict`, `::test_reused_scheduler_does_not_inherit_a_stiffness_verdict`.
- [x] **P3.34 — The mechanical design parser over-read arms, so it under-read time.** *Fixed 2026-09-25.* Diagnosed by cross-checking against an independent screen (Biomni's, 3,434 pairs over 811 GEO series): both runs covered all 811, and they disagreed on 180, all in the direction of Biomni calling something a time course that we did not. The cause was that a token appearing in exactly one sample title — an accession, a well, a plate, an animal id — survived into the arm label, so every sample became its own arm and no arm held more than one timepoint. GSE303646 read as 56 arms of 1 timepoint where it is 4 arms (young/old × control/bleomycin) of 5. `_drop_identifiers` now prunes tokens carried by a single sample before the common head and tail are stripped; frequency decides, so it needs no vocabulary and works on an unseen cohort. Time courses recognised from sample titles rise from 14,227 to 15,608 across the 229,210 GEO series, with no losses on that route. Correct rejections are unchanged: the kidney-organoid biobank and the ligand atlas still fail, and on those Biomni was wrong. Regression: `tests/unit/test_datasets.py`.
- [x] **P3.36 — A stored row could not reproduce its own verdict.** *Found and fixed 2026-09-25 while measuring P3.34.* `screen_dataset` capped `raw.summary` at 600 characters, and 32% of the 359,741 rows hit that cap, but the `timed` gate's text route reads the description. So `census-data rescreen`, whose whole purpose is re-judging a run offline, silently disagreed with the run that wrote it: 1,194 rows lost their verdict for that reason alone and it read as a regression in the parser. The summary is stored untruncated now.
- [x] **P0.114 — One Scheduler hands every later composite of the same structure the first one's initial state.** Found 2026-09-26 by the first agent trial and reproduced on a one-state decay: `Composite(initial={"cell/x": 1.0})` and then `Composite(initial={"cell/x": 3.0})`, run through one `Scheduler.run` with `y0` omitted, both return y(0) = 1.0 and y(4) = 0.135; a fresh Scheduler, or `y0=composite.initial_state_vec()`, returns y(0) = 3.0. The plan is cached on structure and the default `y0` is fixed when the plan is built rather than when it is run, so an arm sweep that sets ligand amounts through `initial` reports the first arm for every arm, at 0.1 s each after the first compile, which is what made it look like it was working. `with_handles` compounds it: it rebuilds the Composite without `initial=`, so a handle-applied arm loses its ligand override even with a fresh Scheduler. *Fixed 2026-09-26*: `run` takes the default `y0` from the composite it is handed on every call, `with_handles` carries `initial` across, and `test_each_composite_runs_from_its_own_initial_state` runs two initials through one Scheduler.
- [x] **P0.115 — A linear-scale series matrix is read as log2, and the fold change is silently wrong.** Found 2026-09-26 by the first agent trial. `load_gene_expression` and `GeneExpressionDataset.from_series_matrix` take the values as deposited and `delta` subtracts them as log2. GEO series matrices from MAS5 and GCOS are linear (GSE6521 median 139, max 113,670; GSE6462 max 32,343; GSE6784 max 14,255; GSE24391 PLIER max 7,928) while RMA and SCAN matrices are log2 (GSE61364 spans −5 to 6, GSE84096 −1 to 4); four of the six matrices the trial fetched were linear and nothing warned. *Fixed 2026-09-26*: `load_gene_expression` passes the table through `as_log2`, which logs a linear table with a floor of 1 and a warning naming the deposit and its stated processing, and `GeneExpressionDataset.log_values` refuses a table whose values exceed the log2 ceiling.
- [x] **P1.33 — `screen_process` crashes on a process with no evolved state, so a composite with a dose drive cannot be screened member by member.** Found 2026-09-26 by the second agent trial and reproduced: `screen_process(PulseSource(), 10.0)` raises `ValueError: zero-size array to reduction operation maximum` from `diagnostics._verdict`, and `screen_composite` on any composite holding a `PulseSource` stops there; a level-mode `HillEdge` comes back `vanishing` with `max_abs` 0 for the same reason. The constituents-first rule cannot be followed on exactly the composites that carry a forcing or a feedback. *Fixed 2026-09-26*: `screen_process` returns a clean report saying "no integrated state" for a member whose ports are all ASSIGNED or INPUT, so `screen_composite` runs through a composite with a dose drive; `test_a_process_with_no_integrated_state_screens_clean`.
- [x] **P0.7 — Prior σ is documented as log10 and passed linear.** Two priors were inoperative: `etoposide_potency` (σ=9000) and `psi_K` (σ=200), max penalty 1.3×10⁻⁸ across the whole clamp box; a second instance on 2026-08-24 left an outside model's `etoposide_potency` at 9237 after fitting because nothing penalised it. *Confirmed fixed 2026-09-26*: `Calibrator._warn_inoperative_priors` names any prior the data overwhelms and says that `prior_sigma` is in log10 decades, so a σ passed in the parameter's own units is reported instead of silently doing nothing.
- [x] **P0.8 — A contested initial value is resolved by a rule the user cannot see.** Was insertion order (and changed under any pytree round-trip), then writer-outranks-reader, defensible but invisible from the topology. *Confirmed fixed 2026-09-26*: `build_initial_store` raises when two ports of one role disagree about a path's initial value and names `Composite(initial=...)` as the place the decision belongs.
- [x] **P0.36 — A composite silently drops a model's events, so the model runs with its own mechanism disabled and reports plausible numbers.** Filed 2026-09-04 after causing the same wrong conclusion twice in one session: Kollarovic 2016's dose enters by an event assigning `TAF`, and a sweep with events uncomposed reported no hysteresis in a model that is bistable; Stucki 2005's three events are its whole mechanism, and uncomposed an eight-point input sweep returned byte-identical results. *Confirmed fixed 2026-09-26*: `Composite.__init__` expands a member's events itself, so `single_process_composite` and every screen carry them, and `without_events(*names)` is the per-event opt-out for the deliberate case of replacing an event-delivered insult with an external driver.
- [x] **P0.38 — Two classes of unrunnable event model are detectable from the trigger syntax alone, and triage imports them anyway.** Filed 2026-09-04 from the Stucki 2005 referee pass: chattering complementary trigger pairs that share a boundary (COPASI returned 2.0e+01 and 7.3e+20 for the same readout on two invocations), and equality triggers on time, which the macro step decides whether to deliver at all. *Confirmed fixed 2026-09-26*: both checks are in `sbml_events` and reject at intake; P1.32 records the eleven curated deposits they reject.
- [x] **P0.40 — `native_time_seconds = 1.0` launders a tool default into a fact.** COPASI writes `s` as its untouched default time unit and the importer read that as a declaration. *Confirmed fixed 2026-09-26*: `native_time_source` records `declared`, `supplied` or `assumed`, and an assumed clock warns at import and is named in the process for anyone composing it.
- [x] **P0.39 — Identically-zero states and the parameters they strand are invisible.** `survivin` and `sursmac` are identically zero for the whole of Stucki's own SED-ML run, 2 of its 8 declared outputs, which leaves 5 of 23 parameters structurally unidentifiable, and nothing reported it. *Fixed 2026-09-26*: `ScreenReport.constant_zero` names every integrated state that never leaves zero over the screen and the detail line says the parameters reachable only through them are unidentifiable there; `test_states_that_never_leave_zero_are_named`.
- [x] **P0.84 — `simulate_conditioned` returns trajectories on a grid the caller cannot discover.** Filed 2026-09-12. It took `ts` and returned `(ys, us)`, never the times `ys` was on; the Scheduler's antialias guardrail refines the grid for a coarse request, so `ys` came back longer than `ts` and every caller paired it with the grid it asked for. Same gap as P1.27 from the other end. *Fixed 2026-09-26*: it returns `(ts, ys, us)` on the grid the trajectories were saved on, caches the grid beside them and recomputes a cache written without it; both callers updated. P1.27 keeps the general form.
- [x] **P1.36 — The screen ignores a composite's declared initial state, so a model can screen clean from a state it will never run from.** Filed 2026-09-27: `screen_process` took a bare process and rebuilt it as a solo composite from port defaults, and `screen_composite` unwrapped its composite into bare processes to call it, so a declared or equilibrated start was dropped in the unwrap; measured on a one-state decay declaring `cell/x = 100`, the screen reported `max|y| = 4`. *Fixed 2026-09-27*: the two entry points are one `screen(composite, t_end)`. It builds each member's solo composite once and sets its start from the composite's values on that member's paths, projected through the topology row, so the composite's values on the member's INPUT paths stand in for the probe drive, and the report says when the start differs from the port defaults. A lone process is screened through `single_process_composite`; the six internal re-wraps went with the split.
- [x] **P3.39 — EBI candidate descriptions are truncated before the time-course check reads them.** Found 2026-09-25. `_ebi_candidate` stored `description` cut to 400 characters, and `timed_evidence` falls back to `time_values(title + summary)` when neither the sample titles nor a declared factor shows a time course, so a study that names its timepoints late in an abstract was counted untimed across PRIDE, MetaboLights, Metabolomics Workbench and ArrayExpress; Zenodo and BioImage Archive summaries carried the same cut. *Fixed 2026-09-27*: every source keeps its description whole and nothing truncates for display, since nothing displays it; the row already stored `raw.summary` uncut. Measured on the first 1,000 entries of each domain: 737 PRIDE, 838 MetaboLights and 501 ArrayExpress abstracts run past 400 characters, and the deposits the text route times went from 10 to 25 on PRIDE, 114 to 133 on MetaboLights and 33 to 59 on ArrayExpress, so the 2026-09-21 run undercounted timed EBI deposits by something between a sixth and a factor of 2.5 depending on the domain. The full-scale number needs the EBI routes re-run; the 3,436 timed EBI rows in that run are a floor.
- [x] **P0.118 — A reader in another group sees an ASSIGNED path as its port default, so a cross-group edge silently carries zero while the saved column reads correct.** Found 2026-09-27 by the third agent of trial 5, isolated to a minimal three-process test with no SBML (`outputs/agent-trial/ir-neuro-ifn/review/assigned_bug.py`, reproduced here). A ramp writes a state, a `HillEdge(mode="level")` assigns a signal from it, and a `RunningIntegral` reads that signal. In one group the integral ends at 13.3709. Split as `{"g1": ["hill"], "g2": ["ramp", "integ"]}` it ends at **exactly 0.0**, and — the part that makes this a P0 rather than a documented limitation — an ordinary `timescale` hint on the two processes makes `auto_groups` produce the same split by itself, so the **default** path is affected. In all four runs the assigned column `sig/signal` reads its correct 0.941176, because `materialize_assigned` recomputes ASSIGNED columns post hoc for the saved trajectory; only the value the RHS actually integrated against is wrong. Mechanism: `_apply_assignments` runs inside `_FlatRHS.__call__` and never writes the persisted ASSIGNED column, and `build_rhs` builds one RHS per group with `_assignment_pre` covering only that group's assigning processes, so a reader in another group evaluates against the stale persisted value, which is the port default (`HillEdge(mode="level")` defaults `signal` to `basal` = 0). The wider hazard is dose delivery: `PulseSource.signal` is ASSIGNED, so any composite where a timescale hint separates the pulse from the process it drives delivers **no dose at all** and runs clean — trial 5 was checked and is not affected, because `auto_groups` kept its pulse with its target. Fix: make the persisted ASSIGNED column authoritative across groups (write it in the assignment pass, not only in the saved output), or refuse at composition time when an ASSIGNED path is read by a process the grouping puts in another group. Either way a cross-group ASSIGNED read must not be able to return a port default silently. *Fixed 2026-09-27*: `build_rhs` took its assignment candidates from `proc_names`, the group's own processes; it now takes them from every continuous process and lets `_assignments_read_by` prune to what this group's derivatives actually reach, so the pruned cost is unchanged (measured: a two-group composite where neither group reads an assigned path still keeps zero assignments in both). The reproduction returns 13.370912 on both splits against 13.370911 unsplit, the residual being operator splitting error. Regression tests in `tests/unit/test_assignment_pass.py`: a reader built as its own group recomputes the writer's assignment, and a timescale-induced `auto_groups` split does not zero it.
- [x] **P3.48 — Ninety-five deposits were refused for a valueless parameter that the file itself says what to do with.** Found 2026-09-28 while re-triaging the deposits whose species count is zero. `sbml_core` refuses a parameter with no value, no initial assignment and no rule, as libRoadRunner does, and 95 deposits fail for that reason alone: 186 of the unset parameters are named `time`, 137 `V`, then `Vm`, `Ca`, `E`, `L`, `I`, `ACh`. They are not ours and not the depositor's: each file's own notes say it "originates from the CellML repository and was automatically converted to SBML", and the artefact is the converter's. CellML gives every component its own view of a shared quantity and connects them; flattening renames each view after its component and drops the connections, so `V_membrane` keeps its value and a rate rule while `V_fast_sodium_current_m_gate` and seven others keep nothing. What survives is the declared name: all eight are `name="V"`. *Fixed 2026-09-28*: `_reconnect_by_name` resolves a valueless quantity to the one quantity in the same document that declares the same name and does have a value, substituting it into every expression `expr_of` builds — rules, initial assignments and kinetic laws alike — and dropping it from the constants the model needs values for. Two valued candidates, or none, stays refused. A valueless `name="time"` in the model's time unit binds to the math layer's time sentinel, not to a symbol called `t`, which a model may use for something of its own. 65 of the 95 compile; the rest fail for unrelated reasons, three of them because their time variable is declared `name="t"` rather than `"time"`, which is left alone rather than grown into a vocabulary. Validation is the physiology: Luo-Rudy 1991 (MODEL0479527919) imports as its eight known states and solves to a textbook action potential — rest −84.08 mV against the file's declared −83.853, overshoot +47.05 mV, an 88 mV upstroke in one 0.5 ms step, full repolarisation to −83.70 mV, and a calcium transient over 1.8e-4 to 6.5e-3 mM. A wrong reconnection would leave the gates reading the wrong voltage and no action potential would form. The recovered family is cardiac and neuronal electrophysiology, which is the multi-timescale oscillatory workload the per-group routing exists for, and it is the only importable form of the Physiome corpus: `search_physiome` finds those models in CellML and says in its own docstring that there is no CellML importer here yet. Regressions in `tests/unit/test_sbml_core.py`: `test_a_dropped_connection_resolves_to_the_variable_naming_it`, `test_a_resolved_view_carries_the_variable_it_names`, `test_an_ambiguous_name_is_still_refused`.
- [x] **P3.49 — The importer held a species nothing reads at its initial value, so a terminal product read as a flat line.** Found 2026-09-28 while re-triaging: a coagulation deposit's log named `Ddimer`, `IIa_i` and `Xa_inactive` among fifteen species "frozen (treated as boundary)". The check is structural — a product of some reaction that appears in no kinetic law or rule — but "nothing reads it" describes the model's internal wiring, not measurability, and a terminal product is by definition read by nothing downstream and is exactly what an assay measures. The warning conceded it: "a terminal product this model exports is indistinguishable from a degradation counter by this test". 303 log entries over the corpus, 234 of them runnable deposits, and the most-frozen names were KEGG compound identifiers (C18064, C18039, C17757, twenty-one deposits each) rather than the `Nil` collector the check was written for. The interaction that made it a real hazard: the dataset census matches a metabolomics dataset to a model through its species' ChEBI and KEGG ids, and freezing does not remove a species from that list — so the corpus could pair a dataset with a model whose matched compound provably never moves, with nothing recording it, since `frozen_species` was exposed on the process and in `provenance()` but never on a census row. Origin: DallePezze 2014's `Nil` degradation collector reaching ~1e6, "the worst scaling offender", in the session that built per-group solver routing; the diary's own next item was the per-group vector `atol` that made it unnecessary. *Fixed 2026-09-28*: nothing is held at import. A species nothing reads is detected, reported at INFO and integrated; because no rate law or rule reads one, its value cannot reach another state, so integrating it cannot change the rest of the solution, while holding it turned a measurable quantity into a constant. The step control already scales per state (`atol + rtol*|y|`), so an accumulator heading for 1e6 no longer dominates the error norm. Holding is opt-in through the new `SBMLProcess.with_frozen`, for the case it was built for. Two independent confirmations that the freeze was already known to be wrong: `scripts/conformance.py` unfroze every frozen species before comparing against libRoadRunner, so every conformance number was measured with it off, and the Composite and the view each carried their own code to undo it for coupling sources and for plotting. The coupling-source check now reads the true failure — `s195` of the Wnt model moves from `dead_sink` ("frozen at its initial value") to `unbounded_accumulator` ("produced but never consumed"), both still **never couple**. Regressions: `tests/unit/test_sbml_import.py::TestProvenance::test_a_species_nothing_reads_is_integrated_not_held`, `::test_a_named_sink_can_still_be_held`, `tests/unit/test_diagnostics.py::test_a_species_nothing_consumes_is_rejected_as_coupling_source`, `::test_a_held_sink_is_a_dead_sink_as_coupling_source`, `tests/unit/test_stochastic.py::test_a_stochastic_copy_integrates_a_sink_the_caller_held`. The shipped models snapshot predates this, so its rest-state and growth columns were computed with the freeze on; `PROVENANCE.md` says so.
- [x] **P3.51 — An opaque process's ASSIGNED port depended on itself, so no composite containing one could have its Jacobian pattern built.** Found 2026-09-28 while giving the screen a structural test for which states are read. The default `port_dependencies` gives a written port every *readable* port of the process, and an ASSIGNED port is readable, so an opaque assigning process declared each of its assigned outputs as its own input. `jacobian_pattern` resolves an assigned dependency through to what the rule reads, saw the self-reference and raised `StructureError: algebraic cycle`. Both demo composites were affected (`mito/leak`, then `mito/resp_competence` behind it), which means `steady_state.conservation_laws` — which calls `check_pattern` and therefore the pattern — could not run on either, and any consumer of the pattern failed on a class of composite rather than on a mistake. *Fixed 2026-09-28*: an ASSIGNED port's default dependencies exclude every ASSIGNED port of the same process. One `assign` call returns them all from the same inputs, so none is an input to another; a dependency between assigned paths of *different* processes is still declared and still ordered, and a genuine cycle still raises. Verified rather than assumed: `check_pattern` confirms the relaxed pattern still covers the real Jacobian of the mitochondrial composite at its initial condition (54 states, 172 nonzeros, 14 colours, previously unbuildable). Regression: `tests/unit/test_structure.py::test_an_opaque_process_assigns_without_an_algebraic_cycle`.
- [x] **P3.52 — Excluding unread states from the growth gate exempted every coupling edge from it.** Found 2026-09-28 by an adversarial review of the change that introduced it, the same day, before it was committed. Removing the import-time freeze (P3.49) left a deposit's accumulator growing, and the screen reported that growth as divergence, so `intake.triage_sbml` **rejected** DallePezze 2014 at peak 4.4e6. The first fix excluded states no derivative reads from the peak, growth, collapse and tolerance measures, on the argument that a state nothing reads cannot change the rest of the solution. The argument is sound and was applied to the wrong composite: the exclusion was computed on the one-process wrapper each member is screened in, where a member's exported path is read by nothing because its neighbours are not there. `reads_value=False` is exactly the marker the framework's own edges put on their output — `HillEdge`, `GainEdge`, `BistableLatch`, and `RunningIntegral` when flat — so a `HillEdge` wired 1e7 too strong, whose output reached 3e8, screened `ok` with `max_abs` reported as 1. Three further consequences, each measured: a cumulative dose 100% wrong at `rtol=1e-3` stopped being tolerance-sensitive and `rtol_required` then *recommended* that tolerance, inverting the intake protocol's load-bearing check; an accumulator an EVENT condition reads was called unread, because the sparsity walk visits only continuous processes; and a process whose declared dependencies omitted a read had `dx/dt = 0.5x` exempted and its 1e13 divergence hidden. *Fixed 2026-09-28*, four ways. Terminality is read from the composite under certification and mapped onto each member's own paths, so only a lone process screened alone falls back to the wrapper — the invariant being that no structural fact the verdict rests on may come from the wrapper. It is then checked against the field: a candidate keeps its exemption only if its Jacobian column is exactly zero at the initial condition and at every sampled state, which is what catches an under-declaration. The read set counts a dependency where it is declared and counts every path an undeclared process kind touches, so an EVENT or DISCRETE reader is never missed. Tolerance sensitivity measures every column, each against its own scale, because an unread column shares its scale with nothing. `max_abs` keeps meaning the peak the trajectory reached, so the census column stays comparable, and the exclusion is reported as `ScreenReport.terminal` and an advisory rather than as prose in `detail`, which every consumer drops. Regressions: `tests/unit/test_diagnostics.py::test_terminality_is_read_from_the_composite_not_the_wrapper`, `::test_a_dependency_declaration_that_omits_a_read_cannot_grant_exemption`, `::test_a_state_nothing_reads_is_not_divergence`.

- [x] **P0.120 — `SBMLProcess.assign` ignores live parameter drivers, so an ASSIGNED port reports a value the model is not running on.** Found 2026-09-28 by the build round's DNA-damage entry. `derivative` scatters `_param_drivers` into the constants vector — "live drivers override a constant with an INPUT-port value" — and `assign` calls the same `_constants(t)` without them, so an assignment rule reading a driven constant is evaluated at the deposit's published value while the derivative runs on the driven one. The entry's instance: the deposit's own DDR path read 2.667 at every dose, not responding to the driven damage parameter at all. This is the sibling of P0.118, which was the same symptom — an ASSIGNED value that is not what the model ran on — from a different cause (a cross-group read returning the port default). ASSIGNED paths are what a reader plots and what a readout usually points at, so the wrong value is the one that reaches a result. Fix: `assign` must apply the driver scatter that `derivative` already performs; the two share `_constants` and should share the override. *Fixed 2026-09-28*: the driver scatter moved into `SBMLProcess._driven_constants`, which `derivative` and `assign` both call, so the two cannot diverge again. A batched driving signal makes the constants per-batch and `assign` vmaps over them as `derivative` does. Regression: `tests/unit/test_sbml_import.py::TestLiveParameterDrivers::test_assign_sees_the_driven_value`.
- [x] **P0.121 — `with_param_input` defaults a promoted constant's port to zero, silently replacing a published value with nothing.** Found 2026-09-28 by the build round's DNA-damage entry, which caught a wrong answer in flight from it. `ImportedODEProcess._driver_input_ports` declares each driver's INPUT port with `default=0.0` whatever the constant's deposited value, so promoting a constant to a driven input and not feeding it — or feeding it from a path that is zero at the start — runs the model with that constant at zero rather than at what the paper published. Nothing reports the substitution, and the run is smooth and bounded. The default should be the constant's own published value, so that an unwired promotion reproduces the deposit instead of a model the deposit never described; a caller who wants zero can say zero. *Fixed 2026-09-28*: a promoted constant's INPUT port defaults to the constant's published value, so an unwired promotion reproduces the deposit. Regression: `::test_a_promoted_constant_defaults_to_its_published_value`.
- [x] **P3.55 — The identity join is exact-id, so a parent compound and its stereoisomer do not match, and the miss is silent.** Found 2026-09-28 by the build round's methionine entry, against `derive_readouts` as shipped the same day. BIOMD0000000698 annotates methionine as `CHEBI:16811`, the generic compound; the Metabolomics Workbench panel ST000058 measures `chebi:16643` (L-methionine) and `chebi:57844` (the zwitterion). Both data ids are hierarchical descendants of the model's, so they are the same substance, and `paths_measuring` returns nothing — case and prefix normalisation via `curie` do not touch the parent/enantiomer/protonation axis. Reproduced here: the panel carries exactly those two ids and the join is empty. This is the common case for metabolomics rather than an edge: a deposit annotates the compound, an assay annotates the species it actually measured. Two consequences. The join yields `[]`, `compute_concordance` then refuses with "no reporters given", and the caller is pushed into supplying a correspondence that the annotations very nearly settled — an instrument silently downgraded to an assumption. And `metabolites.from_workbench`'s docstring states the opposite expectation, that keeping every id is safe because "only the one a model annotates will match", which holds on the protonation axis and fails on this one. Separately the same deposit annotates S-adenosylhomocysteine with `kegg.compound:C00021` and `ncit` only, with no ChEBI at all, so that species could never join by identity on any panel. The fix is structural rather than a curated alias list: resolve ChEBI `is_a` relations, which means vendoring a hierarchy slice under `reference/` alongside `go_aspect.tsv` (nothing ChEBI ships today) and walking parent and child before declaring no match. Until then the minimum is to make the miss loud — when nothing joins but both sides carry ids in the same namespace, report both id sets rather than an empty list. *Fixed 2026-09-28* for the matching, not for the silence. A vendored `reference/ontology/chebi_skeleton.tsv.gz` (2.2 MB, 189,896 rows, built by `scripts/build_reference_tables.py` from ChEBI's structures dump) maps each id to the first block of its InChIKey — connectivity alone — and `paths_measuring` falls back to that when no id matches exactly. Connectivity collapses stereochemistry and protonation in one step, so `CHEBI:16811` now meets `chebi:16643` and `chebi:57844`, while constitutional isomers stay apart (L-leucine and L-isoleucine have different skeletons). Verified on the case that found it: the methionine deposit against ST000058 derives its readout where it previously derived none. `is_a` walking was measured and rejected — the zwitterion is not an `is_a` descendant of methionine, it is a conjugate base, so subsumption recovers only half the case, and `CHEBI:16643`'s ancestors reach 'hydroxides' within a few hops. Bounded by construction: 118,784 of 141,009 skeletons are singletons and the largest class is 61 (the glucose stereoisomers), asserted in `tests/unit/test_reporter_wiring.py::test_the_shipped_chebi_table_is_what_the_join_assumes`. **Two gaps remain, both under P3.57**: ChEBI gives some parents a structure and not others, so a structureless class like `CHEBI:17234` (glucose) still reaches nothing, and a species annotated only with a foreign accession (`kegg.compound:C00021`) has no ChEBI id to resolve at all.
- [x] **P0.13 — `timescale` is a declared unit, not a rate.** Split from P0.6,
  whose execution-order half is fixed. An SBML import sets `timescale =
  native_time_seconds` — the model's declared time unit, not how fast it
  moves — and `auto_groups` clusters on it, so two models with the same
  dynamics but different declared units land in different groups and one with
  the same unit but different speeds lands in the same one.
  *Fix:* cluster on a measured rate. `analyze_groups` already computes a
  spectral abscissa. *Fixed 2026-09-28*: `process_from_sbml` leaves `timescale` unset unless the caller supplies one, so `auto_groups` no longer groups by the unit a model was written in. An SBML composite now takes one group by default — no split, no splitting error — and a caller who knows the rates declares them. Deriving a characteristic time from the deposit is the better answer and is still open; `diagnostics.rest_timescale` measures one already. Regression: `tests/unit/test_sbml_import.py::test_timescale_is_not_inferred_from_the_time_unit`.
- [x] **P0.70 — The stop rule fired on the batch path: 1024 composites in one
  batched run are slower than 1024 sequential runs, and a Python loop of
  64-member chunks beats both.** Filed 2026-09-10. Proteostasis composite, 79
  states, control arm, 14 days, initial conditions jittered log-normally
  (σ = 0.1), CPU, 11 cores, second call timed: B = 64 → 329 ms per member
  (1.6× over singles), 256 → 442 ms (1.2×), **1024 → 707 ms, 724 s against
  540 s for 1024 singles and 418 s for 16 chunks of 64**. Every member
  solved. The mechanism is measured, not inferred: per-member solver step
  counts inside one chunk of 64 spread from ~165 to 258–590, the chunk's wall
  time tracks its maximum (20.8 s at max 258, 30.9 s at max 590), and one
  vmapped `while_loop` has one trip count, so every member steps as many
  times as the slowest and the one-shot 1024 stepped ≥ 590 times for a
  median member that needs ~170. The three members that left the basin did
  not sit in the slowest chunks; the waste is the ordinary spread of an
  adaptive solver over a population. The batch used 3.7 of 11 cores. The
  README's "sub-linear on CPU" holds to about 64 and is false past 256.
  Scripts in `scratch/2026-09-10-batch/`.
  *Sharding from outside does not work on the installed stack (measured
  2026-09-10).* `jax.shard_map` over 8 host devices fails inside the implicit
  solver's linear solve — lineax's LU `ravel_vector` raises "pytree does not
  match out_structure" from `Scheduler._reduced_solve` — at 16 and 256
  members, at 1- and 14-day horizons, and with an unsharded warm-up at the
  per-shard width beforehand (the compiled core is keyed on the batch shape,
  so a sharded call builds its core inside the shard trace). With JAX's
  varying-axes check left on, the failure is an earlier `select_n` check
  that JAX's own message says to disable. JAX 0.10.2, lineax as installed;
  the 2.4× in `docs/benchmarks.md` was measured on an earlier JAX and is not
  reproducible today.
  `pmap` over the same 8 host devices fails on the same lineax line.
  **Worker processes work, and are the number to beat: the 1024 as 16 chunks
  of 64 over 3 spawned processes, each with its own Scheduler, take 266 s
  including each process's compile — 260 ms per member, 2.7× faster than
  the one batched call and 1.6× faster than the chunks run one after
  another** (`scratch/2026-09-10-batch/procs_1024.py`). Nothing is traced
  across members, so nothing can fail; the cost is one compile per process.
  *Fix, in order of what is known to work:* (1) `Scheduler(fixed_dt=...)`
  now uses lockstep integration for non-stiff groups while retaining adaptive
  control for stiffness-routed implicit groups, so selecting population mode
  does not make the published Proctor launch transient fail. (2) a population
  entry point on
  the Scheduler that chunks a batched `y0` and runs the chunks in spawned
  worker processes — chunk size from this measurement (about 64), worker
  count from the cores a single solve uses (3.7 of 11 here) — so the
  measured route is the framework's route and not a script. (3)
  Re-batching by observed step counts between macro steps, which the stats
  already carry per member. The lockstep route is the structural answer for
  a GPU, but it still needs a population entry point and a validated
  per-member step policy. *Fixed 2026-09-29 for the stop-rule condition.* `Scheduler(batch_chunk=...)` splits the leading axis so one vmapped `while_loop`'s single trip count spans a chunk rather than the whole population; `None` chunks a CPU batch at 64 and never chunks on an accelerator, where the batch is already near-flat and more passes buy only launch overhead, and `0` disables it. The framework now does what the hand-rolled loop did, so hand-rolling no longer beats it. Measured on the 80-state composite over 14 days with log-normally jittered starts, second call timed: per-member cost whole against chunked is **78.7 vs 76.1 ms at 64 members, 129.8 vs 118.7 at 128, and 151.9 vs 115.4 at 256** — the batch degrades with width while the chunked run holds near its 64-member cost, which is the filed symptom. The mechanism is separately quantified: over a 256-member population with spread rates, one pass executes 17,920 member-iterations for 6,340 useful ones (64.6% waste), falling to 56.4% at width 64 and 44.2% at width 8. Chunking is exact per member — the members are independent — which is the regression: `tests/unit/test_multiscale.py::TestBatchChunking::test_chunking_changes_no_member` and `::test_every_chunk_width_agrees`. **Do not read this as a win at any scale**: on a cheap model, where a member solves in microseconds, the extra dispatch dominates and chunking loses (measured 0.54–0.79x at 3, 21 and 61 states over a 20-unit horizon), which is why the width is a default rather than a constant and why nothing chunks below it. **Still open, as its own item:** worker processes. The filed measurement had 16 chunks of 64 over 3 spawned processes at 266 s against 418 s for the same chunks in sequence, so parallelism is worth another ~1.6x on top of this and is an independent knob.

- [x] **P3.61 — A logged per-member trace can only be carried as store paths, and the knots riding in the state cost 2.6× on the gradient and on the forward tangent at 2,000 members.** `ProfileSource` holds `times` and `levels` as static tuples, so a trace that differs per member — a visit's measured insulin on a shared sample grid — has no home on it; the route left open is one INPUT path per sample, fed by a batched starting value and assigned into a level by a second process each stage. Measured 2026-10-28 on the bench shape (two ODEs, three log parameters per member, seven knots, RK4 lockstep, same maths to 1.1e-13 mg/dL), per call at 2,000 members: hand-written 13.0 ms per fit step and 18.8 ms per three-tangent pass; knots as seven INPUT paths 85.7 ms and 148 ms (6.6× and 7.9×); the same knots as a per-member array on the trace process 33.4 ms and 59 ms (2.6× and 3.1×, the P3.60 residual). At 20 members 1.02 / 3.87 / 3.43 ms per step. The second process is not the cost — the assign-per-stage route with leaves costs 4 ms over the plain leaves route — the carry is: every stage reads an eleven-wide state instead of three and every knot's tangent and cotangent flow through all 180 steps. This is the 4.6–5× and the 14× the BLSA cohort fit measured against its hand-rolled solve. *Fix:* landed 2026-10-28: `levels` is a traced float array (`times` stays static, since the solver lands on the kinks and needs them before tracing), `Composite.with_member_params` maps it with a leading member axis, a panel passed at construction is refused and pointed there, the symbolic rule carries one symbol per knot, and `symbol_values()` binds them, listing a 1-D array field's entries as it lists a tuple's. On the shipped class, same bench, 2,000 members: 43.6 ms per fit step and 80 ms per three-tangent pass against 17.0 / 25.2 ms hand-written and 124 / 218 ms with the knots as INPUT paths, a busier rerun with the same 2.6× and 3.2× as the stand-in.
- [x] **P3.62 — A pinned Scheduler's solver choice was written to the process-wide routing memory, so every default Scheduler built later in the process inherited it without measuring.** Found 2026-10-28 by the performance review. The pinned branch of `_resolve_integrators` (`solver=` or `auto_stiffness=False`) recorded its integrators through `_remember_verdict`, which writes the rung per group into the module-level memory a routed Scheduler reads before analysing; a pinned explicit solver is rung "explicit", so the next default Scheduler on the same structure and values took the explicit solver as a measured verdict. Reproduced alone: `Scheduler(auto_stiffness=False).warm_up` on DallePezze 2014, then a fresh `Scheduler().warm_up`, returns the unrolled Tsit5, and a run goes from 18 ms and 126 steps on Kvaerno5 to 7.3 s and 215,503 steps. `demos/bench_dispatch.py` runs its pinned arm first, so its routed arm reported 7,313 ms where the diary of 2026-08-07 recorded 1,635 ms, and its batch panel 5.5 s per member against 18 ms. Arrived with the verdict memory of 2026-09-21/22. *Fix:* landed 2026-10-28: the pinned branch keeps its choice on the instance — its own integrator cache and eager verdict — and writes nothing to the shared memory; a test warms a pinned Scheduler and then a default one on a stiff pair and checks the default one still routes to the implicit solver. The shared memory is keyed by the tolerances as well, since a rung a group was promoted to at one tolerance is no evidence at a tighter one.
- [x] **P3.63 — The flat right-hand side and the reduced-solve wrap moved states through constant-index gathers and scatters on every stage: 16 ms of the 37.7 ms cohort-shape gradient at 2,000 members.** Found 2026-10-28 by the performance review on the bench of P3.60 (per-member leaves, RK4 lockstep). XLA on a CPU does not turn a gather or scatter with constant indices into a slice, and the transpose of a gather is a scatter-add, so each costs twice on the reverse pass: `_port_view` gathered a process's columns and multiplied by a unit factor that is 1.0 unless units differ, `_FlatRHS` assembled the derivative with `zeros_like(y).at[..., cols].add`, and `_ReducedRHS` scattered the group's own states into the full-width fill and gathered the derivative back. Holding the index array static changed nothing (37.40 → 37.34 ms): the operation is the cost. Measured by swapping each piece alone at 2,000 members, forward / gradient: shipped 10.13 / 37.40 ms; the wrap as static slice runs 6.79 / 28.91; inside it, the port view by slice 6.38 / 28.92, the derivative assembled without the scatter-add 4.30 / 25.37, both 4.08 / 21.16, equal to a plain closure RHS; all three 4.10 / 21.46 against 4.06 / 21.24 for raw diffrax on the plain RHS. On a generated 1,000-process chain the index-array wrap alone was 494 → 52 ms. *Fix:* landed 2026-10-28: `_PortMap` carries its columns as contiguous runs and whether every factor is 1, and a port view in up to `SLICE_RUNS_MAX` runs is read as static slices with the multiply skipped; the derivative is assembled by slices and one concatenate when each column has one writer, zeros where nothing writes, and keeps the scatter-add only for a column with several writers, which is what EVOLVED's additivity needs; `_ReducedRHS` takes `own` as static runs when it is concrete and ascending, is the identity when the group owns every column, and the Scheduler hands it `Composite.evolved_columns`, the numpy form of `evolved_indices`, because inside a jitted core any closed-over array of more than 32 bytes is already a tracer under this JAX (`jax_embedded_constants_max_bytes`). A test pins that a single-writer composite's RHS jaxpr holds no gather or scatter. Interpolated coupling's fill takes the same static runs (`_interp_fill`, with the previous group's columns put in ascending order once per window), so that lane's per-stage splice is slices too. The assignment pass writes an ASSIGNED port's columns by `lax.dynamic_update_slice` per run the same way (the seven-knot route of P3.61 went 32.6 → 26.7 ms per step against 17.8 hand-written, and 49.2 → 44.2 ms per three-tangent pass against 26.2), and the fast path's grid check reads the numpy save grid before `SaveAt` wraps it, since that conversion inside a trace is a tracer too: a jitted fit with no eager plan was 23.4 ms per value-and-gradient against 15.4 once it read the grid.
- [x] **P3.64 — The unrolled step stacked every stage slope as dense output on every step, and a lockstep run whose saves lie on its step grid never reads it.** Found 2026-10-28 by the performance review: `solvers.py` built `dense_info` with `k = h * stack(ks)` for the inner solver's interpolant, which `SaveAt(ts)` evaluates only at step ends when every save is a whole number of steps from the start, where the endpoints are exact. Cohort shape at 2,000 members, raw diffrax, forward / gradient: the unrolled RK4 with `SaveAt(ts)` 4.06 / 21.24 ms; an RK4 step with endpoint-only dense info and linear interpolation 3.10 / 14.09, agreeing with the hand-written scan to 0.0 at the saves. With P3.63 the framework gradient went 37.7 → 15.3 ms against 13.9 hand-written. *Fix:* landed 2026-10-28: `unrolled(solver, dense=False)` is the endpoint variant (`Unrolled<Name>Endpoints`, `LocalLinearInterpolation`); `_reduced_solve` takes it for a lockstep group when every save lies on the step grid, decided before tracing — on the fast path from the concrete save grid, in the scan lane from the save fraction, the macro step and the fixed step, and only when the span is a whole number of windows, since a clipped last window moves its saves off the grid. Tests: the endpoint variant equals the dense one on the grid to 1e-12 and differs off it; a run on each lane equals the same run with the switch refused to 1e-12; an off-grid `save_dt` never asks for it.
- [x] **P3.65 — Batch chunking fired under an outer trace when only the parameters were traced, inlining 32 solves into a fit's program.** Found 2026-10-28 by the performance review: `_chunk_width` skipped chunking when the start state was traced, but a fit traces the composite's leaves and keeps the start concrete, so a 2,000-member adaptive run under `jax.grad` became 32 vmapped solves of 64 members in the caller's trace: 51,265 equations against 1,631, 59.4 s to the first gradient against 3.2 s, 125 ms per gradient against 96 ms, 1,368 MB of peak growth against 475 MB. The bench's adaptive rows showed a 60 s compile for this reason. *Fix:* landed 2026-10-28: `_chunk_width` tests the composite's leaves together with the start; an eager batch keeps its chunking, and a test traces the parameters alone and checks the width is `None`.
- [x] **P3.66 — An error-controlled group kept diffrax's checkpoint schedule over the 500,000-step explicit budget, recomputing most of a 56-step solve on the reverse pass.** Found 2026-10-28 by the performance review. P3.60's fix gave lockstep groups a checkpoint per step; an adaptive group still handed `RecursiveCheckpointAdjoint()` its step bound, and the schedule drawn from it costs about twice on a short solve. Cohort shape, 2,000 members, adaptive gradient: 96.25 ms with the budget, 43.62 ms with 64 checkpoints, 45.57 ms with `max_steps=4096`; raw diffrax with `max_steps=4e6` shows the same mechanism at 250 ms against 39.9 ms with 64 checkpoints. *Fix:* landed 2026-10-28: `_reduced_solve` gives an adaptive group `ADAPTIVE_CHECKPOINTS` (128) checkpoints within `CHECKPOINT_MEMORY_BUDGET`; past that many steps diffrax recomputes between them, which costs time, never correctness.
- [x] **P3.73 — The implicit chord formed each stage Jacobian through `lx.linearise`, which traced the multi-hallmark composite in 9.1 s where a materialised forward-mode Jacobian takes 3.5 s.** Found 2026-10-28 by the performance review: `Chord.init` built `lx.linearise(JacobianLinearOperator(...))`, running `jax.linearize` with its partial evaluation and then materialising the matrix through a vmapped linear function for the LU, for every implicit stage. Forming the matrix with `jax.jacfwd` into a `MatrixLinearOperator` on the multi-hallmark composite: trace 9.12 → 3.50 s, compile 4.83 → 4.35 s, 30,024 → 22,580 equations, the same 195 steps and the same end state, run 171 → 163 ms; the gradient trace (15.9 s) carried the same term. *Fix:* landed 2026-10-28: the chord forms the matrix by `jax.jacfwd` when the state is one flat array and keeps the linearised operator for a pytree state; `StepChord` inherits it.
- [x] **P3.74 — Every eager run with new parameter values re-traced `build_rhs`'s structure-only probes, and the integrator cache grew by one entry per value for the life of the process.** Found 2026-10-28 by the performance review. A new value re-plans by design, since a stiffness verdict is a function of values; two parts of the cost were not. `build_rhs` re-ran its abstract read probe (50 ms) and assignment check (20 ms) on the multi-hallmark composite, which depend on structure alone: 70 ms of the 245 ms an eager run with a new value costs there, against 176 ms from a held plan (on the bench at 200 members, 5.9 against 3.5 ms). And `_integrator_cache` and the process-wide rung memory kept one entry per value: 41 after 40 values. *Fix:* landed 2026-10-28: the checked, pruned assignment pass is kept per structure (store layout, process classes with their static fields, wiring, member axes), so a rebuild with new values skips both traces and a test counts one probe across a value change; the integrator cache and the rung memory drop their oldest value-keyed entry past `VERDICT_MEMORY_SIZE` (256), keeping the per-structure entries a traced run inherits.
- [x] **P3.67 — The unrolled stages cost 2.5× at run time and 10× at compile on a thousand-state right-hand side.** Measured 2026-10-28 by the performance review on the generated chain of P3.69 at P = 1,000, Tsit5 with PID, 77 steps: the flat right-hand side under diffrax's stage loop traces in 3.9 s, compiles in 5.5 s and runs in 21.7 ms; unrolled, 13.9 s, 48.7 s and 47.7 ms. On a two-state right-hand side the unrolling removed the stage loop's overhead (P3.60: 1.8× forward at 20 members, 5× at 2,000). The crossover, measured the same day on the chain after P3.63 with a single solve, stage loop against unrolled (run / compile): width 9, 0.09 / 0.11 ms and 0.23 / 0.32 s; width 33, 1.30 / 1.16 ms and 0.28 / 0.77 s; width 129, 4.03 / 4.15 ms and 0.45 / 2.18 s; width 513, 13.6 / 14.3 ms and 1.35 / 11.5 s. From a few dozen states the two run within 10% and the unrolled compile grows 5–10×. *Fix:* landed 2026-10-28: a group wider than `UNROLL_MAX_STATES` (64) runs its explicit solver with diffrax's stage loop (`hallsim.solvers.rolled`), decided at the solve site from the group's own width; a test caps the width at 1 and checks the stage-loop solver ran, and at 64 the unrolled one.
- [x] **P3.60 — A hand-written RK4 beats the framework 13× per optimiser step on a cohort-shaped fit at 20 members and 87× on the gradient at 2,000, and none of it is the solver loop: it is diffrax's tableau-driven stage loop, the default checkpoint schedule, and per-member parameters that are gathered from a panel or carried as state because the batch lane maps only the state.** Measured 2026-10-27 on a throwaway script, not tracked: two ODEs with a forcing input, three log parameters per member, classic RK4 at a 1 min step over 180 min, mean squared error on 19 saved points, Adam, the same tableau on both sides — trajectories agree to 8.5e-14 mg/dL and every row reaches the same final loss. Forward / loss-and-gradient per call, at 20 members then at 2,000: hand-written scan, vmapped, 0.12 / 0.55 ms then 1.8 / 10.1 ms; the framework on the same RK4 with each member's parameters as a panel row gathered by a member index carried as a state (P0.54 is the same gap seen from the calibrator) 1.09 / 7.97 ms then 70.8 / 882 ms; the same latent carried as a store path with a batched starting value, read through an INPUT port and written by nothing, 0.68 / 5.29 ms then 25.2 / 102 ms. The Scheduler adds nothing over a raw `diffeqsolve` on the composite's flat right-hand side. Decomposed with raw `diffeqsolve` on the two-state right-hand side at 2,000 members, forward / gradient: diffrax defaults 11.5 / 73 ms; the four stages written out as a solver `step` in place of `AbstractERK`'s stage loop 2.35 / 38 ms; that with `checkpoints` and `max_steps` both set to the 180 steps the run takes 2.40 / 11.3 ms, the hand-written cost. So the kind of while loop, the interpolated saves and `vmap` are not the gap; the tableau machinery is 1.8× forward at 20 members and 5× at 2,000, and the default checkpoint schedule, a handful of checkpoints chosen from the 4,096-step bound, recomputes the forward pass for 2.3–3.4× on the gradient (`max_steps=256` alone made it slower, fewer checkpoints; `DirectAdjoint` did not help). The framework's own share is where the parameters live. In a bare scan at 2,000 members the composite's five-wide state costs 4.9 / 18.6 ms against 2.0 / 11 ms for the two-wide state with the parameters as arguments, and reading the parameters out of the carry costs 12.5 / 30 ms — the same however the columns are read and however the derivative is assembled, so it is not the flat right-hand side's gather or scatter: a parameter in the state is read and exponentiated inside every stage instead of once outside the loop, and its cotangent flows through every step. The panel gather is worse, its transpose being a scatter-add over the panel per stage: 8× on the gradient at 2,000 members. End to end through the low-level `Calibrator`, 20 members × 300 Adam steps: hand-written 0.69 s, framework on RK4 3.19 s, the INPUT-port latent 2.67 s. *Fix:* (1) landed 2026-10-27: a lockstep group's step count over its window is its step bound and, under the default adjoint, its checkpoint count within `CHECKPOINT_MEMORY_BUDGET`; per Adam step at 20 members the panel route went 7.71 → 5.42 ms and the INPUT-port route 5.84 → 4.15 ms, and at 2,000 members the gradient 882 → 753 ms and 102 → 92 ms; (2) landed the same day: `hallsim.solvers.unrolled` wraps any explicit Runge–Kutta solver with its stages written out from the tableau at trace time — the same steps, saves and gradients as diffrax's stage loop to 1e-12 — and the Scheduler applies it to every explicit solver it is given; (3) landed the same day: `Composite.with_member_params` declares parameter arrays with a leading member axis and the batch lane maps them with the state, so a member's `derivative` sees its own row; the stiffness verdict is measured on member 0, and a lockstep run is no longer chunked, since every member takes the same steps (chunking at 64 cost 3× on this shape). After all three, per Adam step at 20 members: hand-written 0.56 ms, the panel route 2.55 ms, the INPUT-port route 2.41 ms, per-member leaves 1.89 ms, default adaptive 2.03 ms; `Calibrator`, 300 steps: 0.70 s against 1.21–1.56 s; the gradient at 2,000 members: hand-written 10.4 ms, panel 84 ms, INPUT-port 58 ms, per-member leaves 29.9 ms. What remains — 3.4× per step at 20 members, 2.9× on the gradient at 2,000 on the leaves route — is the composite's flat right-hand side and the reduced-solve wrapping around a two-equation model: raw diffrax with the same unrolled step and checkpoints runs 2.4 / 11.3 ms at 2,000 members. A jitted fit on a cold Scheduler takes the implicit solver until `warm_up` runs, as its warning says; a per-member fit never has concrete parameters inside the trace, so it warms up first. Lowering the group to a `lax.scan` over the solver's `step` is not the fix: the loop measured within 1.3× of a scan once the step and the checkpoints were right. A cohort fit that measured 73.6 s against hand-written JAX was not this gap: it ran one problem per visit, and each fresh scheduler compiled its own solve. The same cohort fit rebuilt on these fixes (2026-10-28, 2,563 visits, solve through the Scheduler, hierarchy outside) measured 4.6–5.0× per value-and-gradient step, 3.9× on the full fit and 14× on its four-tangent Fisher pass; the part above the residual is its insulin trace carried as seven INPUT paths, P3.61, and the macro step is not a factor (29.0 ms in nine windows against 29.3 in one). (4) landed 2026-10-28 from the framework-wide performance review: the gathers and scatters in the flat right-hand side and the reduced wrap are slices (P3.63), the unrolled step carries only its endpoints when the saves lie on the step grid (P3.64), and the assignment pass writes by slice update. Same bench, per Adam step at 2,000 members: hand-written 13.5 ms, per-member leaves 15.2 ms (1.12×); the value-and-gradient alone through `Scheduler.run` 15.0 ms against 12.3 hand-written and 23.1 for raw diffrax saving through the dense interpolant. At 20 members, 0.80 against 1.41 ms per step: what remains there is diffrax's per-step loop, which the review measured at 0.43 / 1.21 ms forward / gradient for raw diffrax with the leanest step against 0.19 / 0.78 hand-written, a ceiling of the solver library rather than of the framework. The seven-knot insulin route of P3.61 is 26.7 against 17.8 ms per step and 44.2 against 26.2 ms per three-tangent pass, the assignment itself. A jitted fit that never ran an eager plan builds its plan inside the trace, where `SaveAt` has already turned the numpy save grid into a tracer, so the grid check reads the numpy grid before it is wrapped.
- [x] **P3.75 — Inside the right-hand side an assigned value was written into the state and read back out of it on every stage, 1.5× on a two-process fit at 2,000 members.** Found 2026-10-28 while decomposing the forward-tangent cost of the seven-knot route of P3.61 after P3.63: raw diffrax on a plain closure with the same interpolation ran 3 forward tangents in 23.3 ms, the same closure with `ProfileSource._shape` in place of `jnp.interp` 23.1, the composite's flat right-hand side 47.3; on the reverse pass 17.1 against 26.1. The interpolation and the reduced wrap were not it; `_apply_assignments` wrote each ASSIGNED port's value into the flat state (a scatter, then a slice update after P3.63) and the reader's `_port_view` read it back, both with their transposes, per stage. *Fix:* landed 2026-10-28: `_FlatRHS` computes the assigned values in dependency order into a column map (`_assigned_values`) and `_port_view` hands a port fed by one the value as it is — a block port fed partly by assignments takes a per-column update on its own view — so the state is never written inside the right-hand side; `_apply_assignments` remains for the saved trajectory and the stochastic lane. Same bench, 2,000 members, hand-written / framework: fit step 14.0 / 21.4 ms (was 17.8 / 26.7, 1.53× either way: the reverse pass's remaining margin is diffrax's loop, 17.1 raw against 13.0 hand on this shape), three forward tangents 20.4 / 27.0 ms (was 26.2 / 44.2, 1.7× → 1.3×). A test pins that a composite with an assigned input has no scatter, gather or slice update in its RHS jaxpr. The slice-run cap of P3.63 was measured the same day: two processes owning the even and odd columns of a 2k-wide state, gather against slices on the gradient at 2,000 members, equal within noise to 16 runs and the gather 5–10% ahead at 32.
- [x] **P3.72 — `SBMLProcess.derivative` raises on a batched flat state when a parameter driver makes the constants batched.** Found 2026-10-28 by the performance review on the multi-hallmark composite: `sbml_import.py` maps `boundaryfunc` over the state with `c` unmapped, so a direct call of the composite's right-hand side on a `(members, n)` state fails once a driver has given `c` a member axis. The Scheduler maps per member and never reaches this path; a user calling `build_rhs()` on a population does. Correctness, not speed: the failure is loud. *Fix:* landed 2026-10-28: the boundary rules are mapped over the constants' member axis when a driver gave them one; a test evaluates the Geva-Zatorsky field on a three-member state with three driven values and checks each row against its own evaluation.
- [x] **P3.76 — An XPP name that lower-cases to a Python keyword left the imported model uncompilable, and the screen called it exploding.** Found 2026-11-05 by the first live run of `intake.triage_model` over ModelDB: 189088 (Atherton 2016, CA3 pyramidal cell) names its injected current `Is`, the translator lower-cases every identifier, and `is` is a keyword, so the generated derivative `(is / p)` raised `SyntaxError` at its first evaluation. The import itself succeeded, so the failure surfaced inside the numerical screen as `EXPLODING + TOLERANCE-SENSITIVE max|y|=inf [solver failed: SyntaxError]`, a verdict about a model that never ran. `Is` is the conventional name for injected current in neuron files, so this is a class of deposits, not one. *Fix:* landed 2026-11-05: `xpp_import._py_name` suffixes a keyword identifier with an underscore at the two places that must agree, the parser's identifier emission and the eval namespace keys, while the public port and `parameters` names keep the XPP spelling; a test evaluates `par Is=2` through a user function. 189088 now triages `flag` (8 states, 21 parameters, 2 s) on the unit-less clock alone.
- [x] **P0.127 — `analyze_composability` matched store paths by name, so two unrelated exported models were reported as overlapping and handed a rewire.** Found 2026-12-08 while weighing whether to serve the analyzer as an MCP tool. Below the ontology tier sat two name tiers: an exact match on the path after the composite's prefix, at a stated confidence of 0.75, and a substring match on the last segment, at 0.4. COPASI exports every species as `species_N`, so Laub 1998 (BIOMD0000000099, cAMP oscillations in Dictyostelium) against Leloup 2003 (BIOMD0000000073, a circadian clock) returned 7 exact and 6 substring matches and a 13-entry `suggested_rewire`, `species_1` onto `species_10` among them; against Schmierer 2010 (BIOMD0000000300) 11 matches, and the clock against Schmierer 23. Not one pair shared an identifier. The same pair returned nothing when the keyword name differed from the process name, because the process name then stayed in the compared path. `Composite` refused both rewires tried, on an ontology conflict and a sole-owner conflict, so the damage in code was a wrong suggestion and not a wrong model; a caller that only reads the report has no such gate. Both confidences were constants nobody measured. *Fix:* landed 2026-12-08: a match is a shared ontology identifier and nothing else, found by an index on `(namespace, identifier)` in place of the all-pairs loop; `OverlapMatch` carries the identifier it matched on and no confidence or method; `suggested_rewire` holds one-to-one matches only, so an identifier on several paths of one composite (a molecule in two compartments, or the 68 matches between two variants of the Leloup clock, whose phospho-forms and complexes all carry the parent protein's accession) is listed and left to the caller. The three unrelated pairs return no match. What an identifier is worth as an identity is P0.125 and is untouched here. Measured afterwards by an audit the same day on 111 pairs of deposits from one paper: 22% return any match and 16% a rewire, because curators write `is` on 11% of species (286 of 2,573 over 150 random deposits) and 61% of deposits carry none, so the Leloup clock deposited under two light conditions (BIOMD0000000073 against 078) answered "No shared ontology identifiers", which reads as two models with nothing in common. The report now carries `related`, every identifier two composites share under another qualifier with the qualifier named on each side and no rewire (7 for that pair), and `identified`, how many paths of each composite are annotated as being an entry at all, printed in the empty case ("a 1 of 16, b 0 of 18").
- [x] **P0.125 — The importer keeps a MIRIAM term and throws away the qualifier that says whether it is an identity, so two species in one deposit reach a port annotated as the same molecule.** Found 2026-09-30 while making `sbml_inspect` read the whole file. `_extract_species_ontology` loops `getNumCVTerms` and takes `getResourceURI` without ever calling `getBiologicalQualifierType`, then keeps the first URI per namespace. The qualifier is what licenses an identity join: `is` asserts the species *is* that molecule, `isVersionOf` that it is a kind of it, `hasVersion` that the molecule is a kind of *it*, `hasPart` that it is a complex containing it, `isHomologTo` that it is the corresponding thing in another organism.

  Measured on BIOMD0000000282 (Chance 1952, catalase), where the file distinguishes what the import cannot:

  | species | name | what the file says | what the import puts on the port |
  |---|---|---|---|
  | `x` | substrate S (hydrogen peroxide) | `is chebi:CHEBI:16240` | `chebi: CHEBI:16240` |
  | `p` | enzyme-substrate complex ES | `hasVersion chebi:CHEBI:16240` | `chebi: CHEBI:16240` |
  | `e` | enzyme E (catalase) | `isHomologTo uniprot:P04040`, `isVersionOf uniprot:Q65YZ0` | `uniprot: P04040` |

  So free peroxide and the catalase-bound complex are indistinguishable to any identity join inside a single deposit, and a peroxide measurement matches both while nothing reports a conflict; catalase carries a homolog's accession as though it were its own. This is the mechanism under the reporter-mapping failures already filed — P1.30 records a readout pointed at the wrong quantity and treats the annotation as merely absent, where the more common case is an annotation present and weaker than it looks. `derive_readouts` joins on exactly this map, so a `derived` correspondence, the one provenance documented as an instrument rather than an assumption, is the one this silently corrupts.

  `sbml_inspect` now reads the qualifier on every element and `Deposit.inexact_species` names the species whose annotation is not `is`; `supply reactions` prints them. That reports the hazard and does not remove it. *Fix:* carry the qualifier into `Port.ontology` rather than a bare `{namespace: id}`, and have the identity join in `derive_readouts` accept only `is`, with the rest surfaced as candidates a caller must accept at the call site — the same rule the validation methodology already applies to a `supplied` correspondence. A species with two different qualifiers pointing at one namespace should not silently resolve to one of them.

  *Fix landed 2026-12-08*, in a different shape from the one proposed above: the qualifier is not folded into `Port.ontology`, the port carries both. `Port.annotations` holds every `(qualifier, namespace, identifier)` the file states, a second and third identifier in one namespace included, which the first-per-namespace rule had also been dropping (a complex kept one of its `hasPart` components). `Port.ontology` is the view of those that assert `is`, so every identity join — the semantic checker, `analyze_composability`, `derive_readouts` — is correct without being edited. One reader, `sbml_read._annotations`, serves the importer and the inspector. Each consumer states what it accepts: `derive_readouts` joins `is` as `derived`, takes `accept=(...)` for weaker qualifiers and labels those `supplied`, and logs by qualifier what it left out; `targets_for` and `mechanisms.model_symbols` read every annotation, and a suggested mapping says which relation it was found by; the search screens and the reporter recommendations ask for every qualifier explicitly. Measured across the 2,529 cached BioModels deposits before the change: 16% of annotated species carried at least one kept annotation that was not `is`, `isEncodedBy` the largest class at 6% of kept annotations, `hasPart` 2%, `isVersionOf` 1%. The case that shows what it was costing: Rateitschak 2012 (BIOMD0000000585) annotates its STAT1 and SOCS1 observables `isEncodedBy` the gene and nothing else, so a protein observable joined a transcriptome indexed by gene symbol as a `derived` readout, the provenance documented as an instrument. Cost on a 194-species deposit against the commit before: `ports_schema` 188 → 174 µs, the store annotation map 350 → 366 µs while reading every annotation where it read one per namespace, validated `Composite` construction 11.3 → 11.2 ms. Not done here: annotations on parameters, reactions and compartments still stop at the inspector, and `Composite.to_sbml` writes none.

- [x] **P3.77 — Two XPPAUT files were rejected as models when the fault was the reader: a `parm` declaration and a two-argument `log`.** Found 2026-12-08 by an audit of what the workflow figure advertises. `simulate screen 112547 --source modeldb` returned REJECT on "unrecognized XPP line: 'parm vm2=15, …'", and the `.ode` BioModels exports for BIOMD0000001025 on "log() takes 1 positional argument but 2 were given". The keyword table listed spellings one by one (`p`, `par`, `param`, …) where XPPAUT reads a declaration by its leading letters, and the exporter writes an SBML logarithm with a stated base as `log(base, x)`; the deposit's SBML carries six `logbase` terms at the same places. *Fix:* landed 2026-12-08: a line whose first word starts `par` and is not itself being assigned declares parameters, and `log` takes an optional base first. Both files import; the ModelDB one screens to FLAG (not at rest), which is a statement about the model.

- [x] **P3.78 — `fit_neuralode_derivative` on one trajectory raised from inside `jnp.gradient`, and no docstring gave the shape.** Found 2026-12-08 by the same audit: a `(n_t, n_fields)` array, the natural form of a single run, failed with "Spacing arrays must have the same length as the dimension along which the gradient is calculated". *Fix:* landed 2026-12-08: both fitters take one trajectory without its batch axis and state the shapes of `ys` and `us`; a test holds the two forms to the same fit.

- [x] **P2.4 — The importer wrote `dimensionless` on every port, whatever unit the file stated, so the unit check could not fire on an imported model and a coupling edge claimed to be a pure number.** Filed long ago as "`substanceUnits` discarded"; measured 2026-12-08 by an audit of the workflow figure, which found all 1,057 species ports of 60 random deposits `dimensionless`. Over 600 cached BioModels deposits, 438 of the 586 with species (75%) state a substance unit and 9,714 of 26,642 species (36%) carry one, half of them with the compartment's unit stated too. `dimensionless` was also a false statement on the rest: a file that gives no unit has said nothing, which is not a pure number, and it made a hand-written port with a real unit a hard error against any imported species. The library's edges declared `dimensionless` on every port for the same reason. *Fix:* landed 2026-12-08: a species, parameter or compartment port carries the unit its file states, as a pint expression (`micromole / liter`, `particle / liter`, `nanomole / microliter`), and `""` where it states none. A species' unit is taken only where the substance unit is stated on the species or for the model, as the time unit is, because Level 2 falls back on moles and a model in molecule counts that never said so would come out in moles; a Level 3 concentration also needs the compartment's unit. Event ports carry the unit of what they read and set; `GainEdge`, `HillEdge`, `GatedRemoval` and the latch's trigger and target state none and take the path's, and the unit check no longer asks a pure source for one. `conversion_factor` now divides out a number the destination unit carries. Two imported models merged onto one path are rescaled into the first one's unit (3 mM and 3 µM per unit time sum to 3.003 mM), and a concentration against an amount is refused. Cost on a 194-species deposit: `ports_schema` 173 → 171 µs, validated construction 11.1 → 10.8 ms, `build_rhs` 2.4 → 2.4 ms. Not done: reaction-local parameters and non-SBML formats state no unit; `Composite.to_sbml` writes none.

- [x] **P3.79 — Five faults an audit of the workflow figure found and that were fixed the same day, 2026-12-08.** (a) OmicsDI's unfiltered answer is mostly its `biostudies-literature` repository, one entry a paper's supplementary files: 290 of the first 300 rows for three ordinary queries, listed as datasets and taking their places; the query now excludes that repository and the reader skips it, as it skips models. (b) The OpenAlex half of the citation walk returned 401 on every seed with more than 200 citing papers, because the service pages past the first page only for a keyed caller, and only a log line said so; the walk keeps the most-cited few, so it now asks for one page sorted by citations (200, of which 14 were absent from Europe PMC's 403 for one seed). (c) Merging two nested composites onto one path kept the first one's start value and said nothing when the second disagreed (pyruvate 0.0042 against 26.04), where the same merge of two bare processes raises; it now warns, naming both values, unless the caller declares the start. (d) `analyze_composability` suggested a rewire the semantic check then refused, on a pair sharing a KEGG id and differing in ChEBI; a match is now listed with its conflict and left out of the rewire, and all 19 suggested rewires of the audit's pairs build. (e) The handle suggester proposed a relative mapping on a parameter that is exactly zero, which the screen of the same model reports as unmovable; `Target.zero` marks it and `suggest_mappings` leaves it out and logs it. With these: `find-models` no longer classifies cited repositories unless `--repos` is given, BioSimulations is searched by name only, and the numerical-only check is `diagnostics.numerical_check` returning a `NumericalReport`, so that "screen" names the whole check of one model. The other uses of the word were renamed with it: the module `hallsim.screens` is `hallsim.candidates`, `screen_sensitivity` is `handle_sensitivity`, `screen_fittable` is `choose_fittable`, `screen_neighbours` is `inspect_neighbours`, and the dataset census's `screen_dataset` / `rescreen` are `gate_dataset` / `regate` (`supply census-data regate`).
- [x] **P3.80 — `analyze_composability` suggested merges the topology check refuses, and the composability stage had no command.** Found 2026-12-08 by running the analyzer on three and five glycolysis deposits at once, which it takes (every pair is compared; five models in 1.2 ms). Teusink 2000 (BIOMD0000000064) sets ATP, ADP and AMP by assignment rules from one pool of high-energy phosphate, so those ports are ASSIGNED and own their paths; Nielsen 1998, Bakker 2001 and the two Conant deposits (042, 071, 176, 177) integrate the same species. All three carry the same ChEBI entry under `is`, so the analyzer put them in `suggested_rewire`, and all four sets tried raised `Exclusive conflict` in `Composite`. The fault is in a pair as much as in five: 064 against any of the others. *Fix:* landed 2026-12-08. `store.ownership_conflict(roles_a, roles_b)` states the sole-owner rule `validate_topology` enforces, a test holds the two together over every pair of roles, and the analyzer lists such a match with `conflict=("role", ...)` and no rewire. With more than two composites a path now joins a merge only if it can share with everything already merged there (identity and ownership both), and every redirect points at the canonical path itself. The four sets build: 13, 25, 44 and 20 redirects. `validation.check_composition(**composites)` returns the analysis and the validation report of the suggested merge without raising; `simulate composability MODEL ...` and the MCP tool `analyze_composability` run it on deposits from any repository through `intake.import_models`, which shares the screen's file lookup. Seen on the first run: the duplicated-mechanism warning fires once for every merged species of two SBML models, because their port descriptions share the words `sbml` and `species:`; that is the false-positive behaviour P1.18 records and stays open there.

- [x] **P3.82 — A long error-controlled solve stores 128 reverse-pass checkpoints and recomputes between them.** Found 2026-12-09 with P3.81. An error-controlled group stores `ADAPTIVE_CHECKPOINTS` steps whatever its solve takes, and a one-group solve of the demo takes 1,085 to 2,850 steps. Forcing 2,828 took a 60-step reverse-mode fit from 319.9 s to 273.2 s with every fitted value bit-identical; 446 checkpoints cost the same as 128. A split composite is unaffected, since each half-day window takes 38 to 98 steps. *Fixed 2026-12-09*: the Scheduler records the steps each group's eager solve took (`_note_steps`) and sizes a later reverse pass of the same plan at `CHECKPOINT_STEP_HEADROOM` times that (`_checkpoint_budget`), inside the existing checkpoint memory budget, and a reverse-mode fit runs each fitted condition once before its loop so the count exists. A solve within `ADAPTIVE_CHECKPOINTS` keeps the default. 234.6 s to 200.4 s on one group, no change on two, every fitted value bit-identical. Not measured on the 2,000-member cohort the default of 128 was tuned on. Regression: `tests/unit/test_multiscale.py::TestAdjointSelection::test_a_long_solve_sizes_its_checkpoints_from_an_eager_run`.
- [x] **P3.84 — The first run of a composite costs 6 to 18 s and the compilation cache takes off less than a second of it.** Found 2026-12-10 timing every cell of the splitting grid on the three-model demo (60 evolved states) in fresh processes (`scripts/benchmarking/first_run_cost.sh`, 84 processes, mains power). The first `Scheduler.run` takes 6.1 s unsplit, 7.5 s for the default two-group plan at a 12-hour exchange step, 9.7 s under Strang, 11.4 s with two sweeps and up to 18.1 s with three sweeps on three groups; the same call again in that process takes 0.2 s to 2.3 s. A second process that finds the cache the first one wrote takes 5.6 s, 6.7 s, 9.3 s, 11.1 s and 17.5 s: the median saving over the 42 cells is 0.7 s. The directory the first process leaves holds 72 to 76 executables in about 430 KB, the two largest the dense Jacobians of the stiffness measurement, the rest single primitives; none is the solve. Building the composite is 0.68 s in the first process and 0.34 s in the second. *Fixed 2026-12-10*: it was an XLA compile that was never written. JAX writes no program that holds a host callback to its cache, and the solve held ten: four from the Scheduler's own failure check (`eqx.branched_error_if` after every solve) and six from diffrax's checks of its own arguments (the sign of `dt0`, save times ordered and inside the window), which become runtime checks whenever those arguments are traced. On the default plan at a 12-hour step the later process read 78 programs from the cache in 0.08 s and compiled the solve again in 3.5 s. Turning off the Scheduler's check alone (`throw=False`) changed nothing, because of the six. The solve now raises nothing: diffrax is traced with equinox's checks returning NaN (`hallsim.tracing.checks_as_nan`), a group's failure and whether its step size collapsed travel in the per-group stats (`step_collapsed`), and `Scheduler._guard` raises `SolveFailed` from Python where the output leaves the compiled program. The solver ladder reads the group and the collapse off that exception, where it used to parse them out of the message. A run that raises stops solving at its first failed window (`_until_failure`), since the raise no longer interrupts the loop. Same grid after (`outputs/tutorial-check/first_run_cost_run2.jsonl`): a later session's first run takes a median 4.7 s against 10.0 s (3.7 to 7.7 s against 5.6 to 17.5 s), the median saving is 5.7 s against 0.7 s, and no program is left out of the cache. The first session is unchanged (median 10.8 s against 10.6 s), and so are the warm run and the reverse-mode gradient on two split plans (1.46 s and 3.94 s after, 1.46 s and 3.93 s before). What a later session still pays is P3.85; a caller's own jitted program, a fit's gradient among them, is P3.86. Regression: `tests/unit/test_performance.py::test_a_compiled_run_holds_no_host_callback` (seven lanes), `tests/unit/test_multiscale.py::test_a_run_that_raises_stops_solving_at_the_first_failure` and `::test_a_failed_solve_names_its_group_on_the_error`.
- [x] **P3.88 — A paper's own GEO series were missing from its data.** Found and fixed 2026-12-12 while editing the worked session in `demos/README.md`. `search.datasets.paper_data` read a paper's data from Europe PMC's data links alone, which carry the accessions a paper's text names. For Tighanimine 2024 (PMID 38409325) they hold two series the paper reuses (GSE112084, GSE143248), the supplement and MTBLS7118, and none of the three series the paper deposited (GSE248822, GSE248823, GSE248824), although each of those records cites the paper. One consequence: the lookup never showed that the study behind the demo dataset also holds a denser etoposide time course (GSE248822: 0, 24, 48, 168, 240, 336 h; 18 arrays). GEO has no PubMed search field on its series (`[PMID]` and `[PubMed ID]` both return `FieldNotFound`); the link is E-utilities `elink` from `pubmed` to `gds`. **Fixed:** `geo_of_paper` reads that link and `paper_data` lists those series first, each with its own record (samples, platform, design), so a series named by both sources keeps the fuller one; if NCBI does not answer, the Europe PMC links are returned and a warning is logged. The same call now returns the three series for PMID 38409325. Regression: `tests/unit/test_search_datasets.py::test_a_paper_lists_its_own_data` and `::test_a_paper_keeps_its_links_when_geo_does_not_answer`.

- [x] **A large antialias refinement of the save grid is never announced, and it dominates wall clock.** Reported 2026-09-30 by a round-5 entry, which lost most of its wall clock to it. `Scheduler.plan`/`run` default to `antialias=True`, a documented Nyquist guardrail that refines the save grid "finer (never coarser)" when `save_dt` would alias the fastest oscillation. A requested `save_dt` of 5,000 s became **2.92 s**, about 34,000 save points and a factor of 1,712, and the only place that appeared was inside `repr(plan)`. Measured again 2026-12-18 in the fix round: a B-lymphocyte NAD deposit (MODEL2311140001, 18 states) asked for 51 rows over 1e6 s and returned **786,606**, and the same call over 1e8 s took a process to 28 GB. The start-state Jacobian holds one complex pair, −1.493 ± 0.4942i per second: a nominal period of 12.71 s on a mode whose amplitude falls by 5.75e-9 within that period. The guard read `max|Im λ|` alone, so a transient that never completes a cycle set the grid for the whole span. The mitochondrial review had named the missing damping test on Nazaret, where the largest `|Im λ|/|Re λ|` is 0.35. *Fixed 2026-12-20*: `stiffness.fastest_oscillations` splits a spectrum's complex modes into sustained (amplitude outlasts the period, `σT ≤ 1`, growing modes included) and damped, and only a sustained mode refines the grid. The refinement stops at `Scheduler._ANTIALIAS_MAX_VALUES` saved values (2²⁴, counted as rows × states × members, never below the rows asked for). Every decision is logged once per Scheduler with the group's processes, the eigenvalue, the period and the per-period amplitude factor: at WARNING when the grid was refined, stopped at the budget, or kept because the mode is damped, at INFO when the grid already resolves the mode or the default density stands. The deposit now returns 51 rows at both spans. The spectrum is still read once, at the start state; the realised interval is on the plan and in the log line, and on the result only as `ts`.

- [x] **P0.128 — A model's events were wired under its process key, so they watched nothing when the key and the wired paths differed.** Found 2026-12-18 by a fix-round entry and confirmed by its independent rerun. `_compose_events` handed `expand_events` the process key and never the process's topology row, so every event read and set `<key>/<species>`. A composite keyed `tel` with its ports wired under `telomere/` therefore ran with nine events bound to store paths nothing integrates: the checkpoint kinases never switched on, 45 of 54 states differed from the deposit run alone (BIOMD0000000087, `Mec1RPAssDNA` 13.57 against 10.83 at 1e4 s), and nothing warned. *Fixed 2026-12-20*: `expand_events` takes the owner's row and binds each event where that row binds the owner's port, falling back to `<key>/<port>` exactly as the owner does; a promoted parameter keeps its `<key>/<parameter>` path unless the row wires its port. `test_an_event_follows_its_owner_to_the_wired_path` holds it, and the two deposits now agree to the last printed digit.

- [x] **P0.129 — A search source that timed out was counted as zero hits.** Reported 2026-12-18 by a fix-round entry. `supply find-models` asked BioModels five terms; three (`hematopoietic`, `stem cell`, `inflammation`) timed out after about 31 s each, and the summary read "5 distinct candidates from 5 queries". A repeat an hour later lost two terms again, one to a 502. `search_for_model` and `search_for_dataset` logged the failure and returned the same empty list as a repository that holds nothing, so a caller in Python or over MCP could not tell "no such model" from "never heard back". *Fixed 2026-12-20*: both return `search.fetch.Hits`, a list whose `unanswered` maps each source that raised to its error. `find-models` and `find-data` print one line per unanswered source and term under the summary, the MCP tools add the same sentence to `notices`, and `candidates.search_species` and `search_measuring` pass it through. A failed term is not retried.

- [x] **P0.130 — A numerical report could print "ok" while `ok` was False.** Reported 2026-12-18 by a fix-round entry on a liver NAD deposit (MODEL2205250001): `exploding`, `vanishing` and `tolerance_sensitive` all False and `ok` False, with nothing naming the check. `NumericalReport.ok` gated on seven conditions and `__str__` listed its flags separately and left out `growing`, so a model whose only finding was growth past the screened span printed the verdict "ok" beside a False `ok`. *Fixed 2026-12-20*: `NumericalReport.failed` names the checks that gate `ok`, `ok` is `not failed`, and the printed verdict is built from the same tuple, so the two cannot disagree. `test_a_report_that_is_not_ok_names_the_check` holds it for each of the seven.

- [x] **P0.131 — A model at rest did not integrate when its rates are differences of large fluxes.** Found 2026-12-20 by the fix round's rerun of a marrow deposit (BIOMD0000000852): started at its own steady state the run burned its 4,000,000-step budget on the default solver and again on the fallback, and every relaxation to rest failed at any tolerance tighter than the default. The deposit's rates subtract fluxes of about 5e12 per day, so a rate is known to about 4e-3 per day (measured spread 4.7e-3 and 3.6e-3 on two states; `eps*|J||y|` gives 3.4e-3 and 2.3e-3). diffrax solves an implicit stage for the rate, and the chord accepted a stage only when the rate update and the residual were below an absolute 1e-6 per day. At rest the rate is zero, so nothing relative is left, the test is never met, and the step shrinks until it no longer changes the state (about 1e-10 days, the fastest mode's own time). Loosening `newton_atol` from 1e-6 to 1e-3 took a 1e-6-day run from 13,397 steps to 1. *Fixed 2026-12-20*: `root_finders.StageChord`, the Scheduler's default, tests how far an update moves the stage's state, `diagonal * dt * update`, against the controller's weights `atol + newton_rtol * |state|`. The deposit runs 15 years from rest in 41 steps and relaxes at 1e-8 to 1e-11 in 97 to 280 steps, landing on the analytic rest state to 12 digits. On 16 vendored deposits at two tolerances the step counts are identical on 12 and within 2% on 4, with the end state as close to a 1e-11 reference or closer (`outputs/hackathon/fix-round/rest_probe/`). `test_a_model_at_rest_integrates_when_its_rate_is_rounding_error` holds it and fails on the previous chord. The fallback solver's own chord still tests the rate.

- [x] **P3.90 — A parameter sweep had no name, so users wrote a Python loop.** Filed 2026-12-20 after a clonal-haematopoiesis study searched an 11,904-point grid with `itertools.product` and one `Scheduler.run` per point, having first weighed `CalibrationProblem` — a descent, which a sweep against a fixed target is not. `Composite.with_member_params` already mapped a parameter through the batch lane, which is what a sweep is, but nothing in the repo called it a sweep: it was documented as "a parameter per member of a *population*", the package exported no name containing sweep, grid or batch, `Scheduler.run`'s only use of the word pointed at `params_from`, one compiled call per arm, and `docs/architecture.md` stated outright that "a sweep that changes a parameter for the whole population — a hallmark severity, for instance — is one composite per arm". The one worked sweep in the tree, `cmd_sweep` of the multi-hallmark demo behind `simulate demo multi-hallmark sweep`, was a `for` loop over its three arms. Measured on the study's own grid, same maths both sides: 160.3 s as a loop against 7.3 s batched with the compile and 4.2 s warm, agreeing to 5e-10 percentage points. *Fixed 2026-12-20*: `hallsim.sweep` plus `Scheduler.sweep(composite, points, start=...)`, which declares the rows, broadcasts the start to the point count and runs once. `sweep.grid(**axes)` lays out a product; `sweep.points_from_variants(base, variants)` reads the rows off composites that differ only in values, so a sweep over *settings* — handle severities, a recoded ratio — reaches the lane instead of becoming one composite per arm; `SweepResult` indexes trajectories point-first (`path`, `ys`, `at`) and its `final` carries each point's own end state, so an interrupted schedule continues as a second sweep. `cmd_sweep` now runs its three arms as one batched call and prints the same numbers to every digit, the architecture sentence is replaced, and `scripts/benchmarking/sweep_batch_vs_loop.py` is the standing comparison. What the batch does *not* buy on a stiff composite is P3.91. Regression: `tests/unit/test_sweep.py`, seven cases including the loop equivalence and the stretch hand-off.

- [x] **P0.135 — `steady_state` returned ASSIGNED paths at their port defaults, and an equilibrated calibration divided by them.** Reported 2026-12-22 by the OGTT analysis, which seeded a C-peptide equilibrium from the solver's secretion slot. The right-hand side computes an algebraic value and never writes it to the state, so the fixed point kept whatever the initial state held. `CalibrationProblem._equilibrate` reads each readout's reference from the same vector, so with `equilibrate=True` a readout on an ASSIGNED path was scored against the port default. *Fixed 2026-12-22*: `steady_state` fills the assigned paths before returning, gradients included. Regression: `tests/unit/test_assignment_loops.py`.

- [x] **P3.139 — A feedback loop closed through a derivative was refused as an algebraic cycle.** Reported 2026-12-22 by the OGTT analysis: a process that evolves log capacity from glucose and assigns capacity from log capacity could not be wired to the meal model. Assignment order, and the Jacobian's sparsity pattern, took every wired port to be an input of `assign`. *Fixed 2026-12-22*: `Process.assignment_reads` traces `assign` once and reports the ports it reads; the ordering consults it when the wiring closes a loop, and the sparsity pattern when a port has no declared rule. An `assign` that iterates its whole state still counts as reading everything, and the error now names the processes. A process computes all its assigned ports in one call, so a loop that interleaves two processes' separate assigned ports is still refused. Regression: `tests/unit/test_assignment_loops.py`.

- [x] **P3.140 — The XPP importer refused every file with a `global` event.** Reported 2026-12-22 by the OGTT analysis reproducing Ha and Sherman, whose file resets secretion at a set time. The refusal dated from the day before SBML events landed and was never revisited. *Fixed 2026-12-22*: a `global` line becomes an EVENT process through the same class and expansion an SBML event uses, so a Composite carries it by default and `protocol()`, the trigger screen and `without_events()` apply unchanged. Semantics follow XPPAUT's `flags.c`: sign 1 fires on a rising zero crossing and sign -1 on a falling one, a condition met from the start does not fire (`crossing_only`, which the Scheduler reads when it sets an event's starting state), a formula sees the variables set before it in the same event, and a target may be a parameter. Sign 0 and `arret` are refused; `out_put` and `no_interp` are dropped. A state-triggered event fires at the first sync point after its crossing, where XPPAUT interpolates to the crossing, and the importer says so in a warning. Event math reads a parameter at its value at import unless an event sets it, as SBML event math does. Regression: `tests/unit/test_xpp_import.py`, thirteen cases.

- [x] **P3.141 — The flat-state path order was sorted again on every read.** Reported 2026-12-22 by the virtual-islet analysis, whose 10,648-cell tissue has 31,944 state paths, and measured here on a three-block lattice of that size. `store_keys()` walked the wiring into a set, split every path with a regular expression and sorted, on each call, and about thirty call sites read it or `store_index()`: thirteen sorts in a first run and two in every later one, 60 ms each. A repeat run took 161.5 ms, most of it sorting names. *Fixed 2026-12-22*: the order is the wiring's, so the Composite sorts once when it is built and keeps the result as a static field. Repeat run 161.5 ms -> 44.5 ms at 31,944 states and 14.4 ms -> 5.5 ms at 3,000, with identical output; `store_keys()` 59.8 ms -> 0.09 ms. Checked by comparing the stored order with a fresh sort on every read across the fast suite: 10,601 reads, none different. Regression: `tests/unit/test_performance.py::test_the_path_order_is_sorted_once`, `tests/unit/test_port_binding.py::test_the_path_order_is_the_wirings_on_every_variant`.

- [x] **P3.142 — A start state was assembled one JAX array per path.** Reported 2026-12-22 by the virtual-islet analysis, which timed 18.84 s of a 20.65 s setup on a shared Tesla T4 in this one step. `build_initial_store` called `jnp.asarray` on each path's value, and `Composite.flatten` then read each one back with `np.asarray` before stacking: 31,946 array constructions and as many read-backs for a 250 KiB vector, each a device operation on an accelerator. `with_initial` given a dict did the same through `initial_state()`, slicing every path out of the start and stacking them again to change one, and `Scheduler.sweep` did it once more. *Fixed 2026-12-22*: a start value stays numpy, at the dtype JAX would give it, until the whole vector is transferred once; a JAX array, traced or on a device, is kept as it is, so a fitted or differentiated start is unchanged. `with_initial` writes only the columns it names, and `sweep` lays out its start as one array. A non-numeric start value is refused by path. Build of the lattice on CPU 754 ms -> 295 ms; the number of JAX arrays made while building, moving a start and batching one no longer grows with the number of paths. The T4 figure is the reporter's and was not re-measured here. Regression: `tests/unit/test_performance.py::test_a_start_state_costs_no_array_per_path`, five cases in `tests/unit/test_port_binding.py`.

- [x] **P3.143 — Nothing said how to read a block port back out of a result.** Reported 2026-12-22 by the virtual-islet analysis, which scanned path-name prefixes to find a block's columns. Block ports were described in no page, and a result offers one path at a time. *Fixed 2026-12-22*: `Composite.port_columns(process, port)` returns a port's columns in element order, and the architecture page has a paragraph on block ports with a runnable example. Regression: three cases in `tests/unit/test_port_binding.py`.


- [x] **P3.144 — The first run of a large block field spent most of its time measuring stiffness, and the cost grew with the square of the state count.** Found 2026-12-22 on a three-block lattice of 31,944 states, where 7.2 s of a 10.5 s profiled first run was `stiffness._gershgorin_abscissa`, and confirmed by the virtual-islet analysis on its own model at 64.29 s on CPU and 20.17 s on a Tesla T4. A block port declared its dependencies port to port, so a field's pattern was dense and the bound walked every column: 126 batched derivatives of chunk by n for a Jacobian with a few entries a row. *Fixed 2026-12-22*: `Process.element_dependencies` declares, for a pair of ports, which elements depend on which; `structure.jacobian_entries` builds the pattern from it in arrays; and the bound takes one forward pass per colour of the columns. A row with more entries than the pass budget, a pool every cell exchanges with, would put every column in its own colour, so it is read whole by one reverse pass. One extra direction in the same forward call checks the declared pattern against the derivative; a row that disagrees is named in a warning and the bound falls back to the column walk. On a 31,945-state lattice with three fields, six-neighbour flux and a shared bath: check 10.74 s -> 1.03 s, first run 11.47 s -> 1.73 s, the bound the same to roundoff (1.0649) and the run's output identical. Not measured: the reporter's model or an accelerator with this change. An undeclared block still walks its columns (P3.145). Regression: `tests/unit/test_element_dependencies.py`, eight cases.
