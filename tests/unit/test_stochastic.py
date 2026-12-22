"""Tests for reaction-level SSA execution."""

import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallsim.sbml_import import process_from_sbml
from hallsim.composite import Composite
from hallsim.process import Port, PortRole, Process
from hallsim.scheduler import Scheduler
from hallsim.stochastic import SSACompatibilityError, simulate_ssa

MODEL = """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="decay">
    <listOfCompartments><compartment id="c" size="1"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="10"/>
      <species id="B" compartment="c" initialAmount="0"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="1"/></listOfParameters>
    <listOfReactions>
      <reaction id="decay">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="1"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="B" stoichiometry="1"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>k</ci><ci>A</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


def test_ssa_uses_source_stoichiometry_and_preserves_counts(tmp_path):
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay")

    result = simulate_ssa(
        process,
        t_span=(0.0, 3.0),
        save_dt=0.5,
        seed=4,
    )

    assert result.states.shape == (7, 2)
    assert result.reaction_indices.size > 0
    assert np.all(result.states >= 0)
    assert np.all(result.states[:, 0] + result.states[:, 1] == 10)
    channel = process.reaction_channels()[0]
    assert dict(channel.stoichiometry) == {"A": -1.0, "B": 1.0}


def test_ssa_rejects_negative_propensities():
    class Negative:
        _species_names = ("A",)
        _species_y0 = (1.0,)

        def reaction_channels(self):
            from hallsim.sbml_import import SBMLReactionChannel

            return (
                SBMLReactionChannel(
                    reaction_id="bad",
                    rate_law="-1",
                    stoichiometry=(("A", 1.0),),
                ),
            )

        def reaction_propensities(self, t, state):
            return np.asarray([-1.0])

    import pytest

    with pytest.raises(ValueError, match="negative"):
        simulate_ssa(Negative(), t_span=(0.0, 1.0))


def test_ssa_rejects_fractional_initial_counts():
    class Fractional:
        _species_names = ("A",)
        _species_y0 = (0.5,)

        def reaction_channels(self):
            from hallsim.sbml_import import SBMLReactionChannel

            return (
                SBMLReactionChannel(
                    reaction_id="bad",
                    rate_law="1",
                    stoichiometry=(("A", 1.0),),
                ),
            )

        def reaction_propensities(self, t, state):
            return np.asarray([1.0])

    import pytest

    with pytest.raises(SSACompatibilityError, match="integer"):
        simulate_ssa(Fractional(), t_span=(0.0, 1.0))


def test_scheduler_can_advance_an_explicit_stochastic_process(tmp_path):
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay").as_stochastic()
    composite = Composite(
        processes={"decay": process},
        topology={
            "decay": {name: f"decay/{name}" for name in process._species_names}
        },
        validate=False,
        semantic_validation=False,
    )
    result = Scheduler().run(
        composite,
        t_span=(0.0, 1.0),
        macro_dt=0.25,
        save_dt=0.25,
        seed=7,
    )
    assert result.stats["decay"]["num_events"] > 0
    assert np.all(result.ys[:, 0] + result.ys[:, 1] == 10)


def test_composite_rejects_continuous_writer_on_stochastic_count(tmp_path):
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    stochastic = process_from_sbml(str(path), name="decay").as_stochastic()

    class ContinuousWriter(Process):
        def ports_schema(self):
            return {"A": Port(role=PortRole.EVOLVED, default=0.0)}

        def derivative(self, t, state):
            return {"A": 0.25}

    import pytest

    with pytest.raises(ValueError, match="Stochastic count path"):
        Composite(
            processes={"decay": stochastic, "writer": ContinuousWriter()},
            topology={
                "decay": {
                    name: f"cell/{name}" for name in stochastic._species_names
                },
                "writer": {"A": "cell/A"},
            },
            semantic_validation=False,
        )


def _decay_composite(tmp_path, initial_amount=10):
    path = tmp_path / "decay.xml"
    path.write_text(
        textwrap.dedent(MODEL).replace(
            'initialAmount="10"', f'initialAmount="{initial_amount}"'
        ),
        encoding="utf-8",
    )
    process = process_from_sbml(str(path), name="decay").as_stochastic()
    return Composite(
        processes={"decay": process},
        topology={
            "decay": {name: f"decay/{name}" for name in process._species_names}
        },
        validate=False,
        semantic_validation=False,
    )


_SPAN = dict(t_span=(0.0, 1.0), macro_dt=0.25, save_dt=0.25)


def test_batched_stochastic_members_draw_independent_noise(tmp_path):
    composite = _decay_composite(tmp_path, initial_amount=200)
    y0 = jnp.stack([composite.initial_state_vec()] * 3)

    def run(seed):
        return Scheduler().run(composite.with_initial(y0), seed=seed, **_SPAN)

    result = run(3)
    ys = np.asarray(result.ys)
    assert ys.shape == (5, 3, 2)
    assert np.all(ys[..., 0] + ys[..., 1] == 200)
    same_01 = np.array_equal(ys[:, 0], ys[:, 1])
    same_12 = np.array_equal(ys[:, 1], ys[:, 2])
    assert not (same_01 and same_12), ys[-1]
    assert np.all(np.asarray(result.stats["decay"]["num_events"]) > 0)
    assert np.array_equal(np.asarray(run(3).ys), ys)
    assert not np.array_equal(np.asarray(run(4).ys), ys)


def test_ok_puts_a_scalar_lane_beside_batched_ones():
    # A batched run: the diffrax lanes carry the batch axis, the stochastic
    # lane reports one string. `ok` broadcasts before it stacks.
    import diffrax as dfx

    from hallsim.scheduler import SchedulerResult

    def codes(failed):
        def one(flag):
            return dfx.RESULTS.where(
                flag, dfx.RESULTS.max_steps_reached, dfx.RESULTS.successful
            )

        return jax.vmap(one)(jnp.asarray(failed))

    result = SchedulerResult(
        ts=jnp.zeros(1),
        ys=jnp.zeros((1, 4, 1)),
        keys=["a/x"],
        stats={
            "fast": {"result": codes([False] * 4)},
            "slow": {"result": codes([False, False, True, False])},
            "ssa": {"result": "successful"},
        },
    )
    assert np.array_equal(np.asarray(result.ok), [True, True, False, True])


def test_key_argument_matches_seed(tmp_path):
    composite = _decay_composite(tmp_path)
    by_seed = Scheduler().run(composite, seed=7, **_SPAN)
    by_key = Scheduler().run(composite, key=jax.random.PRNGKey(7), **_SPAN)
    assert np.array_equal(np.asarray(by_seed.ys), np.asarray(by_key.ys))


def test_eager_lane_is_seeded_and_refuses_a_batch(tmp_path):
    composite = _decay_composite(tmp_path)
    eager = Scheduler(progress=True)
    first = eager.run(composite, seed=7, **_SPAN)
    again = eager.run(composite, seed=7, **_SPAN)
    assert np.array_equal(np.asarray(first.ys), np.asarray(again.ys))
    assert np.all(first.ys[:, 0] + first.ys[:, 1] == 10)
    y0 = jnp.stack([composite.initial_state_vec()] * 2)
    with pytest.raises(ValueError, match="unbatched"):
        eager.run(composite.with_initial(y0), **_SPAN)


@pytest.mark.parametrize("provider", [None, lambda t, state: None])
def test_ssa_samples_only_reactions_that_have_already_fired(
    tmp_path, provider
):
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay")
    # Independently reconstruct the exact event times of pure death A -> B.
    key = jax.random.PRNGKey(4)
    time = 0.0
    events = []
    for remaining in range(10, 0, -1):
        key, wait_key, _ = jax.random.split(key, 3)
        time += float(jax.random.exponential(wait_key)) / remaining
        events.append(time)
    result = simulate_ssa(
        process,
        t_span=(0.0, 3.0),
        save_dt=0.01,
        seed=4,
        max_events=20,
        input_provider=provider,
    )
    expected = 10 - np.searchsorted(events, result.times, side="right")
    np.testing.assert_array_equal(result.states[:, 0], expected)


@pytest.mark.parametrize("provider", [None, lambda t, state: None])
def test_ssa_event_limit_is_not_silent(tmp_path, provider):
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay")
    with pytest.raises(RuntimeError, match="max_events"):
        simulate_ssa(
            process, t_span=(0.0, 3.0), max_events=1, input_provider=provider
        )


def test_a_stochastic_copy_integrates_a_sink_the_caller_held(tmp_path):
    """A count cannot have the scaling problem holding is for, so the
    reaction-level copy moves a held sink, and its declared stoichiometry
    says so too."""
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay")
    # Nothing is held at import; hold one to make the case.
    process = process.with_frozen("B")
    assert process._frozen_indices
    sink = process._species_names[process._frozen_indices[0]]
    frozen_row = dict(
        zip(
            process.stoichiometry()["species"],
            process.stoichiometry()["matrix"],
        )
    )[sink]
    assert not any(frozen_row)
    stochastic = process.as_stochastic()
    assert stochastic._frozen_indices == ()
    moving_row = dict(
        zip(
            stochastic.stoichiometry()["species"],
            stochastic.stoichiometry()["matrix"],
        )
    )[sink]
    assert any(moving_row)


def test_a_driven_constant_reaches_the_stochastic_member(tmp_path):
    """A stochastic member whose rate constant is driven from a store path:
    the propensities read the driving port, held over each window, in the
    compiled lane and the eager one alike."""
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = (
        process_from_sbml(str(path), name="decay")
        .as_stochastic()
        .with_param_input("k", "k_in")
    )
    topology = {name: f"decay/{name}" for name in process._species_names}
    topology["k_in"] = "drive/k"

    def run(level, **scheduler_kwargs):
        composite = Composite(
            processes={"decay": process},
            topology={"decay": topology},
            initial={"drive/k": level},
            validate=False,
            semantic_validation=False,
        )
        return Scheduler(**scheduler_kwargs).run(
            composite, t_span=(0.0, 1.0), macro_dt=0.25, save_dt=0.25, seed=3
        )

    driven = run(8.0)
    assert driven.stats["decay"]["num_events"] > 0
    assert float(driven.ys[-1, driven.keys.index("decay/A")]) < 10
    assert not bool(driven.stats["decay"]["event_cap_hit"])
    assert run(0.0).stats["decay"]["num_events"] == 0
    eager = run(8.0, progress=True)
    assert eager.stats["decay"]["num_events"] > 0


def test_a_provider_supplies_a_driven_constant_from_the_start(tmp_path):
    """A driven constant no ``y0`` entry carries is read from the provider
    at the start of the run, as at every later event."""
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = (
        process_from_sbml(str(path), name="decay")
        .as_stochastic()
        .with_param_input("k", "k_in")
    )
    result = simulate_ssa(
        process,
        t_span=(0.0, 1.0),
        seed=3,
        input_provider=lambda t, state: {"k_in": 8.0},
    )
    assert result.reaction_indices.size > 0


def test_saved_trajectory_carries_the_sampled_path_inside_a_window(tmp_path):
    """Several save points per macro window: each carries the count at that
    time, not the window-start value held across the window. Pure death
    from 40 at rate 8 halves the pool well inside the first window."""
    path = tmp_path / "decay.xml"
    path.write_text(
        textwrap.dedent(MODEL).replace(
            'initialAmount="10"', 'initialAmount="40"'
        ),
        encoding="utf-8",
    )
    process = process_from_sbml(str(path), name="decay").as_stochastic()
    composite = Composite(
        processes={"decay": process.with_param_input("k", "k_in")},
        topology={
            "decay": {
                **{n: f"decay/{n}" for n in process._species_names},
                "k_in": "drive/k",
            }
        },
        initial={"drive/k": 8.0},
        validate=False,
        semantic_validation=False,
    )
    result = Scheduler().run(
        composite, t_span=(0.0, 1.0), macro_dt=1.0, save_dt=0.1, seed=5
    )
    a = np.asarray(result.ys[:, result.keys.index("decay/A")])
    assert a.shape[0] == 11
    assert a[0] == 40 and a[-1] < 40
    # strictly monotone non-increasing, and moving inside the window
    assert np.all(np.diff(a) <= 0)
    assert np.count_nonzero(np.diff(a)) >= 3


def test_an_assignment_only_the_stochastic_member_reads_reaches_it(tmp_path):
    """A rate constant driven through an ASSIGNED edge that no derivative
    reads: the RHS prunes that assignment, and the member must still see the
    driven value rather than the slot's default, in both lanes."""
    from hallsim.models.forcing import StepSource

    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = (
        process_from_sbml(str(path), name="decay")
        .as_stochastic()
        .with_param_input("k", "k_in")
    )
    topology = {name: f"decay/{name}" for name in process._species_names}
    topology["k_in"] = "drive/k"

    def run(level, **scheduler_kwargs):
        composite = Composite(
            processes={
                "decay": process,
                "drive": StepSource(before=level, after=level, t_step=0.0),
            },
            topology={"decay": topology, "drive": {"signal": "drive/k"}},
            validate=False,
            semantic_validation=False,
        )
        return Scheduler(**scheduler_kwargs).run(
            composite, t_span=(0.0, 1.0), macro_dt=0.25, save_dt=0.25, seed=3
        )

    driven = run(8.0)
    assert driven.stats["decay"]["num_events"] > 0
    assert float(driven.ys[-1, driven.keys.index("decay/A")]) < 10
    assert run(0.0).stats["decay"]["num_events"] == 0
    assert run(8.0, progress=True).stats["decay"]["num_events"] > 0


def _decay_population(tmp_path, members):
    """A pure-SSA composite and a batched ``y0``: one Gillespie chain per
    member, counts only, so the two batch lanes have nothing to disagree
    about except the draw."""
    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay").as_stochastic()
    composite = Composite(
        processes={"decay": process},
        topology={"decay": {n: f"decay/{n}" for n in process._species_names}},
        validate=False,
        semantic_validation=False,
    )
    y0 = jnp.tile(composite.initial_state_vec()[None], (members, 1))
    return composite, y0


BATCH_RUN = dict(t_span=(0.0, 1.0), macro_dt=0.25, save_dt=0.25)


def test_batch_lanes_draw_the_same_population(tmp_path):
    """A stochastic batch maps over host threads rather than vmap lanes,
    because one vmapped event loop steps every member per event on one core.
    The lane is a scheduling choice, so it must not move a single count:
    both split the key per member the same way.

    Discrimination: a lane that failed to split per member would make every
    member identical, which the last assertion rejects.
    """
    composite, y0 = _decay_population(tmp_path, 4)
    key = jax.random.PRNGKey(3)
    runs = {
        mode: Scheduler(batch_mode=mode).run(
            composite.with_initial(y0), key=key, **BATCH_RUN
        )
        for mode in ("vectorized", "threaded", "auto")
    }
    reference = np.asarray(runs["vectorized"].ys)
    assert reference.shape[1] == 4
    for mode in ("threaded", "auto"):
        assert np.array_equal(np.asarray(runs[mode].ys), reference)
    assert not np.array_equal(reference[:, 0], reference[:, 1])


def test_a_threaded_batch_falls_back_under_a_trace(tmp_path):
    """Threads are Python, so a traced call takes the vectorized lane
    whatever the mode asks for, rather than trying to run a thread pool over
    tracers."""
    composite, y0 = _decay_population(tmp_path, 3)
    sched = Scheduler(batch_mode="threaded")

    @jax.jit
    def traced(key):
        return sched.run(composite.with_initial(y0), key=key, **BATCH_RUN).ys

    key = jax.random.PRNGKey(5)
    eager = Scheduler(batch_mode="vectorized").run(
        composite.with_initial(y0), key=key, **BATCH_RUN
    )
    assert np.array_equal(np.asarray(traced(key)), np.asarray(eager.ys))


def test_batch_mode_and_worker_count_are_validated():
    with pytest.raises(ValueError, match="batch_mode must be"):
        Scheduler(batch_mode="parallel")
    with pytest.raises(ValueError, match="max_batch_workers must be"):
        Scheduler(max_batch_workers=0)
    assert Scheduler(max_batch_workers=2)._batch_workers() == 2


def test_auto_keeps_an_accelerator_batch_vectorized(tmp_path, monkeypatch):
    """Host threads pay off by giving each member its own core. An
    accelerator has one device for every member, so ``auto`` must not thread
    there — N threads would buy N launches and nothing else. An explicit
    ``threaded`` is the caller's choice and still stands.

    Discrimination: without the backend check the first assertion is True,
    since the batch is stochastic and untraced.
    """
    _, y0 = _decay_population(tmp_path, 4)
    monkeypatch.setattr(Scheduler, "_platform", staticmethod(lambda _: "gpu"))
    assert Scheduler()._threaded_batch(True, y0) is False
    assert Scheduler(batch_mode="threaded")._threaded_batch(True, y0) is True
    monkeypatch.setattr(Scheduler, "_platform", staticmethod(lambda _: "cpu"))
    assert Scheduler()._threaded_batch(True, y0) is True
    assert Scheduler()._threaded_batch(False, y0) is False


def test_a_reused_scheduler_reads_reaction_rates_from_each_composite(
    tmp_path,
):
    """A compiled core is cached per structure and reused across parameter
    values, so the reaction network has to come from the composite handed to
    each call. Taken from the closure the core was built with, every arm of a
    sweep runs at the first arm's rates while the continuous groups follow
    the composite — a lever that moves the mean field and leaves the
    population flat.

    Discrimination: with the process bound at build time the second run
    reuses the first run's rate and fires events at k=0.
    """
    from hallsim.process import write_param

    path = tmp_path / "decay.xml"
    path.write_text(textwrap.dedent(MODEL), encoding="utf-8")
    process = process_from_sbml(str(path), name="decay").as_stochastic()

    def composite_at(k):
        proc = write_param(process, "parameters.k", k)
        return Composite(
            processes={"decay": proc},
            topology={"decay": {n: f"decay/{n}" for n in proc._species_names}},
            validate=False,
            semantic_validation=False,
        )

    run = dict(t_span=(0.0, 1.0), macro_dt=0.25, save_dt=0.25, seed=3)
    shared = Scheduler()
    decaying = shared.run(composite_at(8.0), **run)
    halted = shared.run(composite_at(0.0), **run)
    assert int(decaying.stats["decay"]["num_events"]) > 0
    assert int(halted.stats["decay"]["num_events"]) == 0

    order_independent = Scheduler()
    first = order_independent.run(composite_at(0.0), **run)
    second = order_independent.run(composite_at(8.0), **run)
    assert int(first.stats["decay"]["num_events"]) == 0
    assert int(second.stats["decay"]["num_events"]) > 0
