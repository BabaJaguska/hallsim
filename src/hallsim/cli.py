import json
import logging
import sys

import click
import equinox as eqx

#: -q, none, -v, -vv. The default is WARNING because the framework's warnings
#: are the ones a user must not miss; INFO carries the decisions it made
#: (auto-reduced save_dt, stiffness verdicts, group ordering).
_LEVELS = [logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG]


class _Utf8Group(click.Group):
    """A command group whose output is UTF-8 in any locale. Reports carry
    arrows and Greek letters, which an ASCII terminal setting cannot encode."""

    def main(self, *args, **kwargs):
        for stream in (sys.stdout, sys.stderr):
            encoding = (getattr(stream, "encoding", None) or "").lower()
            if encoding.replace("-", "") != "utf8" and hasattr(
                stream, "reconfigure"
            ):
                stream.reconfigure(encoding="utf-8")
        return super().main(*args, **kwargs)


@click.group(cls=_Utf8Group)
@click.version_option(package_name="hallsim")
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Show what the framework decided (-v) and how (-vv).",
)
@click.option(
    "-q", "--quiet", is_flag=True, help="Errors only; suppress warnings."
)
def simulate(verbose, quiet):
    """hallsim simulation commands."""
    _set_logging(verbose, quiet)


def _set_logging(verbose: int, quiet: bool) -> int:
    level = _LEVELS[0 if quiet else min(1 + verbose, len(_LEVELS) - 1)]
    # force=True so the level a user asked for wins over any basicConfig a
    # demo module ran at import; without a handler every log.warning arrives
    # through logging.lastResort as bare stderr with no level or logger name.
    # The root stays at warnings so -v means "what hallsim decided" and not
    # JAX's backend probing; -q quietens everything.
    logging.basicConfig(
        level=logging.ERROR if quiet else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("hallsim").setLevel(level)
    return level


@click.group(cls=_Utf8Group)
@click.version_option(package_name="hallsim")
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Show what the framework decided (-v) and how (-vv).",
)
@click.option(
    "-q", "--quiet", is_flag=True, help="Errors only; suppress warnings."
)
def supply(verbose, quiet):
    """Where models and data come from: the repositories, the literature
    and the census. Nothing here runs a simulation."""
    level = _set_logging(verbose, quiet)
    # A search is a wait on repositories, and the per-source lines are the
    # only sign it is moving; a cold index build takes minutes in silence
    # otherwise.
    if not quiet:
        logging.getLogger("hallsim.search").setLevel(min(level, logging.INFO))


@click.group("hallsim", cls=_Utf8Group)
@click.version_option(package_name="hallsim")
def hallsim_cli():
    """hallsim: `simulate` and `supply` under one name, and the server
    that offers both to an AI assistant."""


hallsim_cli.add_command(simulate)
hallsim_cli.add_command(supply)


@supply.command("mechanisms")
@click.argument("symbols", nargs=-1)
@click.option(
    "--model",
    default=None,
    help="A BioModels id or SBML path: use its annotated proteins as the "
    "symbols, and list what the literature says among them and one step "
    "outside them.",
)
@click.option(
    "--kind",
    default=None,
    help="One statement type: Phosphorylation, Dephosphorylation, "
    "Activation, Inhibition, IncreaseAmount, Complex, ...",
)
@click.option(
    "--min-evidence",
    type=int,
    default=2,
    help="Drop mechanisms attested by fewer sentences than this.",
)
@click.option("--limit", type=int, default=25, help="Rows per section.")
def mechanisms_cmd(symbols, model, kind, min_evidence, limit):
    """Literature-mined mechanisms from INDRA's database, each with its
    evidence count, a sentence and the paper it came from.

    Two SYMBOLS list what the first does to the second. More symbols, or
    --model, list the neighbourhood: mechanisms among those species, which
    the model may already carry, then mechanisms reaching one step outside
    them, which are the candidate pieces to compose. Kinetics are never
    in the answer; a piece's rates stay unknown until calibrated.
    """
    from hallsim.mechanisms import around, mechanisms, model_symbols

    symbols = list(symbols)
    if model:
        from hallsim.sbml_import import process_from_sbml

        symbols += model_symbols(process_from_sbml(model, name="model"))
        click.echo(f"{len(symbols)} annotated proteins: {' '.join(symbols)}")
    if not symbols:
        raise click.UsageError("give SYMBOLS or --model")
    if len(symbols) == 2 and not model:
        found = mechanisms(subject=symbols[0], object=symbols[1], kind=kind)
        found = [m for m in found if m.evidence >= min_evidence]
        click.echo(f"{len(found)} mechanisms, {symbols[0]} on {symbols[1]}")
        for m in found[:limit]:
            click.echo(f"  {m}")
        return
    hood = around(symbols, kind=kind, min_evidence=min_evidence)
    for title, rows in (
        ("among the model's species", hood.among),
        ("one step outside, candidate pieces", hood.outside),
    ):
        click.echo(f"\n{len(rows)} mechanisms {title}")
        for m in rows[:limit]:
            click.echo(f"  {m}")


@simulate.group("demo")
def demo():
    """Worked examples: framework mechanics on toy processes, and the
    multi-hallmark case study. Test workloads, not models to build on."""


# ── Composable architecture commands ─────────────────────────────────────


@demo.command("compose")
@click.option("--t1", type=float, default=50.0, help="End time")
@click.option("--dt", type=float, default=1.0, help="Save interval")
@click.option(
    "--validate/--no-validate", default=True, help="Run semantic validation"
)
def compose(t1, dt, validate):
    """Demo: compose ROS production + antioxidant defense, solve ODE.

    Wires two processes to the same store path (cytoplasm/ROS) and runs
    the combined system. Shows the composable architecture in action.
    """
    import jax.numpy as jnp

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process
    from hallsim.scheduler import Scheduler

    class ROSProduction(Process):
        rate: float = 0.05

        def ports_schema(self):
            return {
                "ros": Port(
                    role=PortRole.EVOLVED,
                    default=0.1,
                    units="uM",
                    description="Reactive oxygen species concentration",
                    ontology={"chebi": "CHEBI:26523"},
                ),
            }

        def derivative(self, t, state):
            return {"ros": jnp.array(self.rate)}

    class AntioxidantDefense(Process):
        scavenge_rate: float = 0.02

        def ports_schema(self):
            return {
                "ros": Port(
                    role=PortRole.EVOLVED,
                    default=0.1,
                    units="uM",
                    description="Reactive oxygen species concentration",
                    ontology={"chebi": "CHEBI:26523"},
                ),
            }

        def derivative(self, t, state):
            return {"ros": -self.scavenge_rate * state["ros"]}

    processes = {
        "ros_prod": ROSProduction(),
        "antioxidant": AntioxidantDefense(),
    }
    topology = {
        "ros_prod": {"ros": "cytoplasm/ROS"},
        "antioxidant": {"ros": "cytoplasm/ROS"},
    }

    click.echo("Processes:")
    for name, proc in processes.items():
        click.echo(f"  {name}: {type(proc).__name__}")
        for pname, port in proc.ports_schema().items():
            click.echo(f"    port '{pname}' -> {port}")

    click.echo(f"\nTopology: {json.dumps(topology, indent=2)}")

    composite = Composite(
        processes,
        topology,
        semantic_validation=validate,
    )

    click.echo(f"\nStore paths: {composite.store_paths()}")

    sim = Scheduler()
    result = sim.run(composite, t_span=(0.0, t1), macro_dt=dt, save_dt=dt)

    click.echo(f"\nSimulation t=[0, {t1}], dt={dt}")
    click.echo(f"Time points: {len(result.ts)}")

    ts = result.ts
    ros = result.get("cytoplasm/ROS")
    click.echo(f"\n{'t':>8s}  {'ROS (uM)':>10s}")
    click.echo(f"{'-' * 8}  {'-' * 10}")
    indices = list(range(min(5, len(ts)))) + list(
        range(max(5, len(ts) - 3), len(ts))
    )
    indices = sorted(set(i for i in indices if 0 <= i < len(ts)))
    prev = -1
    for i in indices:
        if prev >= 0 and i > prev + 1:
            click.echo(f"{'...':>8s}  {'...':>10s}")
        click.echo(f"{float(ts[i]):8.1f}  {float(ros[i]):10.4f}")
        prev = i

    ss = float(ros[-1])
    expected_ss = 0.05 / 0.02
    click.echo(
        f"\nSteady state ROS: {ss:.4f} uM (expected: {expected_ss:.1f} uM)"
    )


@demo.command("compose-kick")
@click.option("--t1", type=float, default=100.0, help="End time")
@click.option(
    "--kick-time", type=float, default=50.0, help="Time of perturbation"
)
@click.option("--kick-ros", type=float, default=5.0, help="ROS delta at kick")
def compose_kick(t1, kick_time, kick_ros):
    """Demo: composable simulation with a mid-run perturbation."""
    import jax.numpy as jnp

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process
    from hallsim.scheduler import Scheduler

    class ROSProduction(Process):
        rate: float = 0.05

        def ports_schema(self):
            return {
                "ros": Port(role=PortRole.EVOLVED, default=0.1, units="uM")
            }

        def derivative(self, t, state):
            return {"ros": jnp.array(self.rate)}

    class AntioxidantDefense(Process):
        scavenge_rate: float = 0.02

        def ports_schema(self):
            return {
                "ros": Port(role=PortRole.EVOLVED, default=0.1, units="uM")
            }

        def derivative(self, t, state):
            return {"ros": -self.scavenge_rate * state["ros"]}

    processes = {
        "ros_prod": ROSProduction(),
        "antioxidant": AntioxidantDefense(),
    }
    topology = {
        "ros_prod": {"ros": "cytoplasm/ROS"},
        "antioxidant": {"ros": "cytoplasm/ROS"},
    }

    # Mid-run perturbation expressed as a first-class EVENT process: the
    # KickEvent fires once when its condition (t >= kick_time) becomes
    # true and applies its delta via the Scheduler's event dispatcher.
    from hallsim.models.kick_event import KickEvent

    processes["kick"] = KickEvent(
        kick_time=kick_time, deltas={"ros": kick_ros}
    )
    topology["kick"] = {"ros": "cytoplasm/ROS"}

    composite = Composite(processes, topology, semantic_validation=False)
    click.echo(
        f"Solving {len(processes)} processes over t=[0, {t1}] "
        f"(the first run compiles; a few seconds)..."
    )
    result = Scheduler().run(
        composite, t_span=(0.0, t1), macro_dt=1.0, save_dt=1.0
    )

    ts = result.ts
    ros = result.get("cytoplasm/ROS")

    click.echo(f"Perturbation: +{kick_ros} uM ROS at t={kick_time}")
    click.echo(f"\n{'t':>8s}  {'ROS (uM)':>10s}")
    click.echo(f"{'-' * 8}  {'-' * 10}")

    key_times = [0, kick_time - 1, kick_time, kick_time + 1, t1]
    for target in key_times:
        idx = int(jnp.argmin(jnp.abs(ts - target)))
        label = ""
        if (
            abs(float(ts[idx]) - kick_time) < 0.5
            and float(ts[idx]) >= kick_time
        ):
            label = "  <-- kick"
        click.echo(f"{float(ts[idx]):8.1f}  {float(ros[idx]):10.4f}{label}")

    click.echo(
        f"\nRecovery: ROS returns to ~{float(ros[-1]):.2f} uM (steady state: 2.5 uM)"
    )


@demo.command("validate")
@click.option("--strict", is_flag=True, help="Promote warnings to errors")
def validate_demo(strict):
    """Demo: show the semantic validation layer catching issues."""
    import jax.numpy as jnp

    from hallsim.process import Port, PortRole, Process
    from hallsim.validation import CompositeValidator

    class ProcessA(Process):
        rate: float = 0.1

        def ports_schema(self):
            return {
                "x": Port(
                    role=PortRole.EVOLVED,
                    default=1.0,
                    units="uM",
                    description="ROS concentration from mitochondrial damage",
                    ontology={"chebi": "CHEBI:26523"},
                ),
                "y": Port(role=PortRole.INPUT, default=0.5, units="uM"),
            }

        def derivative(self, t, state):
            return {"x": jnp.array(self.rate)}

    class ProcessB(Process):
        rate: float = 0.05

        def ports_schema(self):
            return {
                "x": Port(
                    role=PortRole.EVOLVED,
                    default=1.0,
                    units="nM",
                    description="ROS concentration from oxidative stress",
                ),
                "y": Port(role=PortRole.EVOLVED, default=0.5, units="uM"),
            }

        def derivative(self, t, state):
            return {"x": -self.rate * state["x"], "y": jnp.array(0.01)}

    processes = {"proc_a": ProcessA(), "proc_b": ProcessB()}
    topology = {
        "proc_a": {"x": "pool/ROS", "y": "pool/signal"},
        "proc_b": {"x": "pool/ROS", "y": "pool/signal"},
    }

    click.echo("Processes:")
    for name, proc in processes.items():
        click.echo(f"  {name}:")
        for pname, port in proc.ports_schema().items():
            ont = f", ontology={port.ontology}" if port.ontology else ""
            click.echo(
                f"    {pname}: {port.role.value}, units={port.units!r}{ont}"
            )

    click.echo("\nTopology:")
    for name, topo in topology.items():
        click.echo(f"  {name}: {topo}")

    validator = CompositeValidator(strict=strict)
    report = validator.validate(processes, topology)

    click.echo(f"\n{'=' * 60}")
    click.echo("VALIDATION REPORT")
    click.echo(f"{'=' * 60}")
    click.echo(report)
    click.echo(f"{'=' * 60}")
    click.echo(f"Valid: {report.is_valid}")

    if report.interaction_graph:
        click.echo(
            f"\nInteraction graph nodes: "
            f"{[n['id'] for n in report.interaction_graph.get('nodes', [])]}"
        )
        click.echo(
            f"Interaction graph edges: "
            f"{len(report.interaction_graph.get('links', []))}"
        )


@demo.command("multiscale")
@click.option("--t1", type=float, default=100.0, help="End time (seconds)")
@click.option(
    "--macro-dt", type=float, default=5.0, help="Macro step interval"
)
def multiscale(t1, macro_dt):
    """Demo: multi-timescale simulation with continuous + discrete + event processes."""
    import jax.numpy as jnp

    from hallsim.composite import Composite
    from hallsim.process import Port, PortRole, Process, ProcessKind
    from hallsim.scheduler import Scheduler

    class ROSProduction(Process):
        kind: ProcessKind = ProcessKind.CONTINUOUS
        timescale: float = eqx.field(static=True, default=1.0)
        rate: float = 0.5

        def ports_schema(self):
            return {
                "ros": Port(role=PortRole.EVOLVED, default=0.0, units="uM")
            }

        def derivative(self, t, state):
            return {"ros": jnp.array(self.rate)}

    class SlowDecay(Process):
        kind: ProcessKind = ProcessKind.CONTINUOUS
        timescale: float = eqx.field(static=True, default=100.0)
        rate: float = 0.01

        def ports_schema(self):
            return {
                "ros": Port(role=PortRole.EVOLVED, default=0.0, units="uM")
            }

        def derivative(self, t, state):
            return {"ros": -self.rate * state["ros"]}

    class HeartbeatCounter(Process):
        kind: ProcessKind = ProcessKind.DISCRETE
        dt_step: float = eqx.field(static=True, default=20.0)

        def ports_schema(self):
            return {
                "beats": Port(
                    role=PortRole.LATCHED, default=0.0, units="dimensionless"
                )
            }

        def update(self, t, state):
            return {"beats": jnp.array(1.0)}

    class ROSAlarm(Process):
        kind: ProcessKind = ProcessKind.EVENT
        threshold: float = 30.0

        def ports_schema(self):
            return {
                "ros": Port(role=PortRole.INPUT, default=0.0, units="uM"),
                "alarm": Port(
                    role=PortRole.LATCHED, default=0.0, units="dimensionless"
                ),
            }

        def condition(self, t, state):
            return state["ros"] > self.threshold

        def handler(self, t, state):
            return {"alarm": 1.0 - state["alarm"]}

    composite = Composite(
        processes={
            "ros_prod": ROSProduction(),
            "slow_decay": SlowDecay(),
            "heartbeat": HeartbeatCounter(),
            "alarm": ROSAlarm(),
        },
        topology={
            "ros_prod": {"ros": "cell/ROS"},
            "slow_decay": {"ros": "cell/ROS"},
            "heartbeat": {"beats": "state/heartbeats"},
            "alarm": {"ros": "cell/ROS", "alarm": "state/alarm"},
        },
    )

    click.echo("Multi-Timescale Demo")
    click.echo("=" * 50)
    click.echo()
    click.echo("Processes:")
    click.echo(
        "  ros_prod    [CONTINUOUS, ts=1s]    ROS production (rate=0.5 uM/s)"
    )
    click.echo(
        "  slow_decay  [CONTINUOUS, ts=100s]  first-order decay (rate=0.01/s)"
    )
    click.echo(
        "  heartbeat   [DISCRETE, dt=20s]     increments counter every 20s"
    )
    click.echo("  alarm       [EVENT]                fires when ROS > 30 uM")
    click.echo()

    groups = composite.auto_groups()
    click.echo(f"Auto-groups: {json.dumps({k: v for k, v in groups.items()})}")
    click.echo()

    scheduler = Scheduler()
    result = scheduler.run(composite, t_span=(0.0, t1), macro_dt=macro_dt)

    ts = result.ts
    ros = result.get("cell/ROS")
    beats = result.get("state/heartbeats")
    alarm = result.get("state/alarm")

    click.echo(f"{'t':>8s}  {'ROS (uM)':>10s}  {'beats':>6s}  {'alarm':>6s}")
    click.echo(f"{'-' * 8}  {'-' * 10}  {'-' * 6}  {'-' * 6}")

    for i in range(len(ts)):
        click.echo(
            f"{float(ts[i]):8.1f}  {float(ros[i]):10.4f}  "
            f"{int(float(beats[i])):6d}  {int(float(alarm[i])):6d}"
        )

    click.echo()
    click.echo(f"Events fired: {len(result.events)}")
    for ev in result.events:
        click.echo(f"  t={ev.time:.1f}: {ev.process} -> {ev.delta}")

    click.echo()
    click.echo(
        f"Final ROS: {float(ros[-1]):.2f} uM (steady state: {0.5 / 0.01:.0f} uM)"
    )
    click.echo(f"Final heartbeats: {int(float(beats[-1]))}")
    click.echo(f"Alarm triggered: {'yes' if float(alarm[-1]) > 0.5 else 'no'}")


@demo.command("clamp")
@click.option(
    "--level", type=float, default=2.0, show_default=True, help="Setpoint"
)
@click.option("--t1", type=float, default=60.0, show_default=True)
@click.option(
    "--rel-error",
    type=float,
    default=0.01,
    show_default=True,
    help="Residual offset the placed clamp rate must hold to.",
)
@click.option(
    "--k",
    "k_clamps",
    type=float,
    multiple=True,
    help="Clamp rates to overlay (repeatable). Default: 0.05, 0.2, 1.",
)
def clamp(level, t1, rel_error, k_clamps):
    """Chronic vs transient exposure: hold a consumed species at a setpoint.

    Runs a ligand-uptake model with and without a ClampEdge, sweeps the clamp
    rate against its residual offset, and writes the three-panel figure to
    ``outputs/clamp_setpoint/``.
    """
    from demos.clamp_setpoint import run_demo

    overrides = {"level": level, "t1": t1, "rel_error": rel_error}
    if k_clamps:
        overrides["k_clamps"] = list(k_clamps)
    run_demo(**overrides)


def _parse_seeds(ctx, param, values):
    from hallsim.search.citations import identifier

    try:
        return tuple(identifier(v) for v in values)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


#: What an expansion lists: every paper reached, or only those the screen
#: finds a code repository, model file or deposit in.
_NEIGHBOURS = ("all", "artefacts")


def _citation_options(neighbours):
    """The citation-expansion options, listing ``neighbours`` by default."""

    def decorate(f):
        for opt in reversed(_citation_option_list(neighbours)):
            f = opt(f)
        return f

    return decorate


def _citation_option_list(neighbours):
    return [
        click.option(
            "--expand",
            "expand_top",
            type=click.IntRange(0),
            default=0,
            show_default=True,
            help="Expand the top N papers of this search through the "
            "citation graph, one hop.",
        ),
        click.option(
            "--seed",
            "seeds",
            multiple=True,
            callback=_parse_seeds,
            help="A paper to expand by hand: PMID, PMC id or DOI. "
            "Repeat for several.",
        ),
        click.option(
            "--direction",
            type=click.Choice(["both", "cited-by", "cites"]),
            default="both",
            show_default=True,
            help="cited-by reaches extensions, code releases and data "
            "reuse; cites reaches what a model was fitted to.",
        ),
        click.option(
            "--neighbours",
            type=click.Choice(_NEIGHBOURS),
            default=neighbours,
            show_default=True,
            help="Which of the papers reached to list. all: every one, "
            "most-cited first, without reading any of them, which is the "
            "literature around a paper. artefacts: only those the screen "
            "finds a code repository, model file or deposit in, which "
            "reads every reached paper's full text and supplement.",
        ),
        click.option(
            "--per-seed",
            type=click.IntRange(1),
            default=100,
            show_default=True,
            help="Neighbours kept per seed and direction, most-cited "
            "first.",
        ),
        click.option(
            "--graph",
            type=click.Choice(["both", "europepmc", "openalex"]),
            default="both",
            show_default=True,
            help="Citation graph to walk. Neither holds every edge.",
        ),
    ]


def _expand_citations(
    seeds, direction, per_seed, graph, repo_limit, neighbours
):
    """Expand ``seeds`` one hop, print the counts, and return the papers
    to list: every one reached, most-cited first and unscreened, or the
    ones the screen found something in."""
    from hallsim.search.citations import (
        DIRECTIONS,
        GRAPHS,
        expand,
        inspect_neighbours,
    )

    found = expand(
        seeds,
        directions=DIRECTIONS if direction == "both" else (direction,),
        graphs=GRAPHS if graph == "both" else (graph,),
        per_seed=per_seed,
    )
    click.echo(f"\n=== CITATION EXPANSION of {len(found.seeds)} seed(s) ===")
    for (seed, way, source), n in found.reached.items():
        click.echo(f"  {seed:22s} {way:9s} {source:10s} {n:5d} papers")
    if neighbours == "all":
        click.echo(
            f"  {len(found.neighbours)} distinct after dedup and cap, "
            "listed most-cited first; none read for code or deposits "
            "(--neighbours artefacts)"
        )
        return sorted(
            found.neighbours,
            key=lambda n: (-n.paper.cited_by, -(n.paper.year or 0)),
        )
    hits = inspect_neighbours(found.neighbours, repo_limit=repo_limit)
    click.echo(
        f"  {len(found.neighbours)} distinct after dedup and cap; "
        f"{len(hits)} with a code repository, model file or deposit "
        "(--neighbours all lists every paper)"
    )
    return hits


def _echo_neighbour(hit, roles=None):
    paper = hit.paper
    via = ", ".join(f"{way} {seed}" for seed, way in hit.via)
    click.echo(
        f"  {paper.year or '????'}  {paper.cited_by:>6} cites  "
        f"{paper.label:22s} {paper.title[:80]}"
    )
    click.echo(f"      via {via} [{', '.join(hit.graphs)}]")
    for repo in hit.repositories:
        click.echo(f"      {repo.kind:18s} {repo.url}")
    for path in hit.model_files:
        click.echo(f"      model file         {path.rsplit('/', 1)[-1]}")
    for kind, ids in hit.pointers.items():
        click.echo(f"      {kind:18s} {', '.join(ids[:6])}")
    if roles:
        click.echo(f"      species roles      {roles}")


@supply.command("find-models")
@click.argument("query", nargs=-1, required=True)
@click.option(
    "--species",
    "pattern",
    required=True,
    help="Regex matched against species id and display name (e.g. "
    "'IL6|CXCL8|MMP1'). Word-boundary it or TNF matches TNFR.",
)
@click.option(
    "--role",
    "roles",
    type=click.Choice(["produces", "consumes", "reads", "input"]),
    multiple=True,
    help="Keep deposits where a matching species plays this role; repeat "
    "for several. Default: any role.",
)
@click.option(
    "--limit",
    default=15,
    show_default=True,
    help="Hits per query per repository.",
)
@click.option(
    "--sources",
    default=None,
    help="Comma-separated repositories. Default: biomodels. `all` adds "
    "jws, modeldb, physiome and europepmc, which takes minutes: reading a "
    "Europe PMC hit downloads the paper's supplement.",
)
@click.option(
    "--screen/--no-screen",
    "screen_matches",
    default=False,
    help="Screen each match, as `simulate screen` does.",
)
@click.option(
    "--repos/--no-repos",
    default=False,
    help="Follow the code-availability links of the papers found and say "
    "what each repository holds: importable files, or source that needs "
    "translating. Slow: the forges rate-limit keyless calls.",
)
@click.option(
    "--repo-limit",
    type=int,
    default=10,
    help="repositories to classify per run (the forges rate-limit keyless "
    "calls)",
)
@_citation_options("artefacts")
def find_models(
    query,
    pattern,
    roles,
    limit,
    sources,
    screen_matches,
    repos,
    repo_limit,
    expand_top,
    seeds,
    direction,
    neighbours,
    per_seed,
    graph,
):
    """Search for models in which a quantity takes part.

    A text search answers "is this deposit about IL6"; composing needs to
    know what the deposit does with IL6. Each hit is listed under the roles
    the quantity plays in it: produced (the deposit supplies it), consumed
    or read by a rate law (the deposit is the downstream biology, and a
    producer is the edge you attach), or held as a fixed input (the
    plainest attachment point). Each query term is searched separately and
    the hits are pooled.

        supply find-models NFkB inflammation --species '\bIL6\b|\bCXCL8\b'
        supply find-models lactate --species '\blactate\b' --role produces

    `--expand N` takes the first N papers found, and `--seed` any paper by
    hand, one hop through the citation graph; what that reaches is
    read the same way and listed with the seed and direction that
    reached it. `--neighbours all` lists every paper reached instead,
    unread.

        supply find-models exercise glucose --species '\bglucose\b' --expand 3

    Every candidate yields a row, including the ones whose roles could
    not be read: `qualitative` is an SBML-qual logical model,
    `constraint-based` an SBML-fbc one, `no-rate-laws` a drawn pathway map,
    `no-fetcher` a repository nothing here downloads from, and none of
    them says the species is absent.
    """
    import re
    from collections import Counter

    from hallsim.candidates import ROLES, species_roles
    from hallsim.search.fetch import unanswered_notices
    from hallsim.search.models import (
        DEFAULT_SOURCES,
        named_sources,
        search_for_model,
    )

    src = sources.split(",") if sources else None
    seen, cands, unanswered = set(), [], []
    for term in query:
        found = search_for_model(term, limit=limit, sources=src)
        unanswered += unanswered_notices(term, found)
        for c in found:
            if c.id not in seen:
                seen.add(c.id)
                cands.append(c)
    asked = named_sources(src) or list(DEFAULT_SOURCES)
    click.echo(
        f"{len(cands)} distinct candidates from {len(query)} quer"
        f"{'y' if len(query) == 1 else 'ies'}, asked of {', '.join(asked)}"
        + ("" if src else " (`--sources all` asks the other repositories)")
    )
    for notice in unanswered:
        click.echo(f"  {notice}")
    wanted = tuple(roles) or ROLES
    rows = species_roles(cands, pattern, roles=wanted)
    # A re-hosted deposit is screened under its BioModels accession, so a
    # row can carry that id rather than the candidate's own; two candidates
    # can also resolve to the same deposit.
    by = {}
    for c in cands:
        by.setdefault(c.id, c)
        embedded = re.search(r"BIOMD\d{10}", c.id)
        if embedded:
            by.setdefault(embedded.group(0), c)

    matches, listed = [], set()
    for r in rows:
        if r.ok and r.model_id not in listed:
            listed.add(r.model_id)
            matches.append(r)
    for role in wanted:
        playing = [r for r in matches if r.having(role)]
        click.echo(f"\n=== {role.upper()} /{pattern}/ ===")
        for r in sorted(playing, key=lambda r: -len(r.having(role))):
            c = by.get(r.model_id)
            mark = "cur" if c is not None and c.curated else "UNC"
            click.echo(
                f"  {mark} {r.model_id:20s} n={r.n_species:4d} "
                f"rx={r.n_reactions:4d} {list(r.having(role))[:8]}"
            )
            click.echo(f"      {c.name[:96] if c is not None else ''}")
        if not playing:
            click.echo("  (none)")

    click.echo(f"\noutcome: {dict(Counter(r.status for r in rows))}")
    for r in rows:
        if r.status not in ("match", "no-match"):
            click.echo(f"  [{r.status}] {r.model_id}: {r.note[:88]}")

    papers = [c for c in cands if c.source == "europepmc"]
    if repos and papers:
        from hallsim.search.literature import repositories_cited

        click.echo(f"\n=== REPOSITORIES cited by {len(papers)} paper(s) ===")
        cited = repositories_cited(papers, limit=repo_limit)
        for cand, by_papers in cited:
            click.echo(
                f"  {cand.kind:18s} {cand.source}:{cand.id}  "
                f"{cand.description[:90]}"
            )
            click.echo(f"      cited by {', '.join(by_papers)}")
        if not cited:
            click.echo("  (none)")

    if expand_top and not papers:
        click.echo(
            f"\n--expand {expand_top}: no Europe PMC paper among the "
            "candidates to expand; include europepmc in --sources, or pass "
            "a paper with --seed."
        )
    if (expand_top and papers) or seeds:
        from hallsim.search.literature import paper_candidate

        hits = _expand_citations(
            [c.id for c in papers[:expand_top]] + list(seeds),
            direction,
            per_seed,
            graph,
            repo_limit,
            neighbours,
        )
        carrying = [paper_candidate(h.paper) for h in hits if h.model_files]
        screened = {
            r.model_id: r
            for r in species_roles(carrying, pattern, roles=wanted)
        }
        for hit in hits:
            r = screened.get(hit.paper.pmcid) if hit.model_files else None
            if r is None:
                verdict = None
            elif r.ok:
                verdict = {
                    w: list(r.having(w))[:6] for w in wanted if r.having(w)
                }
            else:
                verdict = r.status
            _echo_neighbour(hit, verdict)

    if screen_matches and matches:
        from hallsim.intake import screen_model

        click.echo(f"\n=== SCREEN of {len(matches)} match(es) ===")
        for r in matches:
            c = by[r.model_id]
            click.echo(f"\n{c.name[:88]}")
            click.echo(str(screen_model(r.model_id, c.source)))


@supply.command("discover")
@click.argument("topic", required=False, default="")
@click.option(
    "--alias",
    "aliases",
    multiple=True,
    help="Alternative disease or topic name.",
)
@click.option(
    "--mechanism",
    "mechanisms",
    multiple=True,
    help="Additional gene/pathway query.",
)
@click.option(
    "--url",
    "urls",
    multiple=True,
    help="Paper, PDF, or repository URL to inspect.",
)
@click.option(
    "--web",
    is_flag=True,
    help="Also search Brave (BRAVE_SEARCH_API_KEY required).",
)
@click.option(
    "--papers/--no-papers",
    default=True,
    help="Search Europe PMC without an API key.",
)
@click.option(
    "--limit", type=click.IntRange(1, 20), default=10, show_default=True
)
@click.option(
    "--max-documents", type=click.IntRange(0), default=20, show_default=True
)
@click.option(
    "--max-repositories", type=click.IntRange(0), default=10, show_default=True
)
@click.option(
    "--timeout", type=click.FloatRange(min=0, min_open=True), default=30.0
)
@click.option(
    "--json-output",
    type=click.File("w"),
    help="Save the full evidence and error report.",
)
def discover(
    topic,
    aliases,
    mechanisms,
    urls,
    web,
    papers,
    limit,
    max_documents,
    max_repositories,
    timeout,
    json_output,
):
    """Find model papers and follow their code links.

    For a topic with no deposit: the papers, then the repositories they
    cite, classified by what they hold. No output filter, unlike `find-models`.

    supply discover "Down syndrome" --alias "trisomy 21" --web

    supply discover --url https://example.org/paper --no-papers
    """
    from hallsim.search.web import BraveSearch, discover_models

    if not topic and not urls:
        raise click.UsageError("Supply a topic or --url.")
    if topic and not papers and not web and not urls:
        raise click.UsageError("Enable --papers or --web, or supply --url.")
    try:
        provider = BraveSearch() if web else None
        report = discover_models(
            topic,
            aliases=aliases,
            mechanisms=mechanisms,
            urls=urls,
            provider=provider,
            europepmc=papers,
            limit=limit,
            max_documents=max_documents,
            max_repositories=max_repositories,
            timeout=timeout,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"{len(report.leads)} leads; {report.documents_read} documents read"
    )
    for lead in report.leads:
        c = lead.candidate
        click.echo(f"  [{c.kind}] {c.name}\n    {c.url}")
        if c.description:
            click.echo(f"    {c.description[:200]}")
        for evidence in lead.evidence:
            click.echo(f"    via {evidence.stage}: {evidence.url}")
    click.echo(
        "Repository inspection checks filenames, not model validity or biological relevance."
    )
    click.echo(
        f"Deferred: {report.deferred_documents} documents, "
        f"{report.deferred_repositories} repositories"
    )
    for error in report.errors:
        click.echo(
            f"  Failed {error['stage']}: "
            f"{error.get('url', error.get('query', ''))}: {error['error']}",
            err=True,
        )
    if json_output:
        json.dump(report.to_dict(), json_output, indent=2)
        json_output.write("\n")
    if report.errors and not report.leads:
        raise click.ClickException(
            "Discovery failed; see retrieval errors above."
        )


@hallsim_cli.command("mcp")
@click.option("--http", is_flag=True, help="serve over HTTP instead of stdio")
@click.option("--port", type=int, default=8000, show_default=True)
def mcp_server(http, port):
    """Serve the search and the intake gate as MCP tools: find_models,
    find_data, dataset_design, paper_datasets, sources; species_roles (what
    role a species plays in a deposit), screen_model (import and screen a
    hit from any repository), analyze_composability (what two or more hits
    share, and whether they compose as they are), census_models and
    census_datasets (the shipped census tables, offline). Register it in
    Claude Code with `claude mcp add hallsim -- hallsim mcp`."""
    from hallsim.agent_tools import framework_tools
    from hallsim.search.server import build_server

    mcp = framework_tools(build_server("hallsim"))

    if http:
        mcp.run(transport="http", port=port)
    else:
        mcp.run(transport="stdio")


@supply.command("find-data")
@click.argument("query", nargs=-1, required=False)
@click.option("--limit", type=int, default=20)
@click.option("--organism", default=None, help='e.g. "Homo sapiens"')
@click.option(
    "--source",
    "sources",
    multiple=True,
    help="a repository to ask; repeatable. Default: omicsdi, geo, zenodo, "
    "geo-datasets, petab, encode. `all` asks every repository directly.",
)
@click.option(
    "--composite",
    default=None,
    help="module:name of a composite (or a page over one): keep the hits "
    "that measure one of its annotated quantities, and say which",
)
@click.option(
    "--paper",
    default=None,
    help="a PubMed id: list the data that paper deposits or cites, its "
    "supplement included, instead of searching",
)
@click.option(
    "--check/--no-check",
    default=False,
    help="Read the head of each series' platform table from GEO and say "
    "how the loader would map its probes to genes.",
)
def find_data(query, limit, organism, sources, composite, paper, check):
    """Search the data repositories for a time course to calibrate against.

    Asks the OmicsDI index over 29 repositories, GEO, Zenodo, the PEtab
    benchmark collection and ENCODE; `--source all` asks every repository
    directly, PRIDE, MetaboLights, Metabolomics Workbench, ArrayExpress and
    the BioImage Archive among them. Every hit says what it
    measured, and how its samples are arranged as read from their titles:
    arms, a control arm when one is named, timepoints. With --composite the
    list is narrowed to what that composite carries, by ontology. With
    --paper the paper's own data is listed instead of a search. Each query
    term is searched separately and the hits are pooled, with --limit
    applied to each term in each source: quote a phrase to search it whole.

        supply find-data "interferon time course" --limit 8
    """
    from hallsim.candidates import coverage, loader_route
    from hallsim.search.fetch import unanswered_notices
    from hallsim.search.datasets import (
        SOURCES,
        datasets_of,
        distinct,
        platform_head,
        search_for_dataset,
    )

    if not query and not paper:
        raise click.UsageError("give a query, or --paper PMID")
    for s in sources:
        if s not in SOURCES and s != "all":
            raise click.BadParameter(
                f"unknown source {s!r}; have all, {', '.join(SOURCES)}",
                param_hint="--source",
            )
    if "all" in sources:
        sources = tuple(SOURCES)
    comp = None
    if composite:
        from hallsim.view import Page

        comp = _import_target(composite)
        if isinstance(comp, Page):
            comp = comp.composite
    hits = list(datasets_of(paper, with_files=True)) if paper else []
    unanswered = []
    for term in query:
        found = search_for_dataset(
            term,
            limit=limit,
            sources=list(sources) or None,
            organism=organism,
        )
        unanswered += unanswered_notices(term, found)
        hits += found
    hits = distinct(hits)
    covered = {}
    if comp is not None:
        covered = {d.accession: coverage(d, comp) for d in hits}
        hits = [d for d in hits if covered[d.accession]]
    hits.sort(
        key=lambda d: (
            -len(covered[d.accession].paths) if covered else 0,
            -d.design.n_timepoints,
            not d.series_matrix_has_values,
        )
    )
    click.echo(f"{len(hits)} datasets")
    for notice in unanswered:
        click.echo(f"  {notice}")
    for d in hits:
        click.echo(
            f"\n{d.accession:14s} {d.short_kind:<14.14s} "
            f"{d.organism:<16.16s} "
            + (f"{d.n_samples:4d} samples  " if d.n_samples else "")
            + d.platform
        )
        click.echo(f"    {d.title[:100]}")
        if d.samples or d.stated is not None:
            click.echo(f"    design: {d.design.summary()}")
        if d.samples:
            click.echo(f"    samples: {', '.join(d.samples[:6])}")
        if d.curated:
            click.echo(f"    curated: {d.curated}")
        if d.factors:
            click.echo(f"    factors: {', '.join(d.factors[:6])}")
        if d.files:
            click.echo(f"    files: {', '.join(d.files[:6])}")
        if d.pubmed:
            click.echo(f"    paper: PMID {d.pubmed}")
        cov = covered.get(d.accession)
        if cov:
            click.echo(f"    measures ({cov.via}): {', '.join(cov.paths[:8])}")
        if check and d.series_matrix_has_values:
            click.echo(
                f"    platform: {loader_route(platform_head(d.accession))}"
            )


@supply.command("reactions")
@click.argument("model")
@click.option(
    "--species/--no-species", default=True, help="List the species too."
)
@click.option(
    "--notes",
    is_flag=True,
    default=False,
    help="Print every note in the file in full, and where each one hangs. "
    "The model's own note is abridged without this; notes on single "
    "parameters, species and reactions are always shown in full.",
)
def reactions(model, species, notes):
    """What a deposit holds: its species, reactions and rate laws.

    Choosing a deposit means arguing from its mechanism rather than its title,
    and this reads the file to show it - compartments, boundary and constant
    markers, every reaction's stoichiometry and rate law as written, and the
    bodies of any functionDefinitions the laws call. Species referenced by no
    reaction and no rule are marked UNUSED: they are inert whatever they are
    named, so an intervention wired to one drives nothing.

        supply reactions BIOMD0000000140
        supply reactions path/to/model.xml --notes
    """
    from hallsim.sbml_read import read_sbml

    deposit = read_sbml(model, name="deposit")
    click.echo(
        f"{deposit.name}: SBML L{deposit.sbml_level}V{deposit.sbml_version}, "
        f"{len(deposit.species)} species, "
        f"{len(deposit.reactions)} reactions, {len(deposit.rules)} rules, "
        f"{len(deposit.parameters)} parameters, "
        f"{len(deposit.functions)} functionDefinitions"
        + (
            f"; packages {', '.join(deposit.packages)}"
            if deposit.packages
            else ""
        )
    )
    if deposit.notes:
        # Usually the whole abstract, so it is abridged unless asked for; the
        # notes that carry a condition hang on single elements, not here.
        blurb = deposit.notes
        if not notes and len(blurb) > 400:
            blurb = blurb[:400].rstrip() + " ... (--notes for all of it)"
        click.echo(f"\nWhat the file says about itself\n  {blurb}")
    if deposit.history:
        click.echo("  " + "; ".join(f"{k}: {v}" for k, v in deposit.history))
    if deposit.model_units:
        click.echo(
            "\nModel-level units\n  "
            + ", ".join(f"{k} = {v}" for k, v in deposit.model_units)
        )
    if deposit.units:
        click.echo("\nUnit definitions")
        for unit in deposit.units:
            click.echo(f"  {unit}")
    if deposit.compartments:
        click.echo("\nCompartments - size divides every concentration in it")
        for comp in deposit.compartments:
            click.echo(f"  {comp}")
    if deposit.constraints:
        click.echo("\nConstraints - the author's own validity range")
        for constraint in deposit.constraints:
            click.echo(f"  {constraint}")
    if not deposit.reactions and deposit.rules:
        click.echo(
            "  no reactions: this deposit's mechanism is in its rules, and a "
            "reaction count of 0 is not an empty model"
        )
    if species:
        click.echo("\nSpecies")
        for spec in deposit.species:
            click.echo(f"  {spec}")
        inexact = deposit.inexact_species
        if inexact:
            click.echo(
                f"  {len(inexact)} annotations above are weaker than identity. "
                "The import keeps each with its qualifier, and an identity "
                "join (a derived readout, a merge) leaves them out; a "
                "handle or a literature lookup still reaches them:"
            )
            for sid, qualifier, term in inexact[:8]:
                click.echo(f"    {sid} {qualifier} {term}")
            if len(inexact) > 8:
                click.echo(f"    ... and {len(inexact) - 8} more")
    if deposit.reactions:
        click.echo("\nReactions")
        for rxn in deposit.reactions:
            click.echo(f"  {rxn}")
    if deposit.functions:
        click.echo("\nfunctionDefinitions (where the laws above lead)")
        for fid, body in deposit.functions.items():
            click.echo(f"  {fid} = {body}")
    if deposit.rules:
        click.echo("\nRules")
        for rule in deposit.rules:
            click.echo(f"  {rule}")
    if deposit.initial_assignments:
        click.echo(
            "\ninitialAssignments - these override the initial values above"
        )
        for assignment in deposit.initial_assignments:
            click.echo(f"  {assignment}")
    if deposit.parameters:
        click.echo("\nParameters")
        for parameter in deposit.parameters:
            click.echo(f"  {parameter}")
        zeros = deposit.zero_parameters
        if zeros:
            click.echo(
                f"  {len(zeros)} of these "
                + ("is" if len(zeros) == 1 else "are")
                + " exactly zero "
                f"({', '.join(p.id for p in zeros[:12])}"
                + (", ..." if len(zeros) > 12 else "")
                + "). A term at zero was set there by someone; what that "
                "means is yours to decide, and any note above is the only "
                "place the file says why."
            )
    if deposit.events:
        click.echo("\nEvents - usually the deposit's protocol")
        for event in deposit.events:
            click.echo(f"  {event}")
        click.echo(
            "  An event assigns outright, so a handle aimed at "
            f"{', '.join(deposit.event_written)} is overwritten when it fires."
        )
    if notes:
        click.echo(
            f"\nEvery note in the file ({len(deposit.annotated_notes)})"
        )
        for where, text in deposit.annotated_notes:
            click.echo(f"  [{where}] {text}")


@supply.command("find-papers")
@click.argument("terms", nargs=-1)
@click.option("--limit", default=10, show_default=True, help="Papers to list.")
@click.option(
    "--anywhere",
    is_flag=True,
    default=False,
    help="Require each term anywhere in the text, not just the title and "
    "abstract. Raises the count and lowers the precision.",
)
@click.option(
    "--raw",
    is_flag=True,
    default=False,
    help="Send TERMS to Europe PMC verbatim, for its own query syntax.",
)
@click.option(
    "--repo-limit",
    type=int,
    default=20,
    show_default=True,
    help="Repositories to classify when expanding (the forges rate-limit "
    "keyless calls).",
)
@_citation_options("all")
def find_papers(
    terms,
    limit,
    anywhere,
    raw,
    repo_limit,
    expand_top,
    seeds,
    direction,
    neighbours,
    per_seed,
    graph,
):
    """Check a claim against the literature, ranked by citation count.

    Every TERM must appear in the title or abstract, so a hit is a paper
    about the claim rather than one mentioning it. The count is the answer as
    much as the list is: search the direction you believe AND its opposite,
    and a claim that returns nothing either way is unexamined rather than
    established.

    Pass the terms separately. A quoted multi-word argument is one term and is
    searched as an exact phrase, which almost always returns nothing - on an
    empty result this prints each term's own count so the two kinds of zero
    cannot be confused.

        supply find-papers EZH2 senescence
        supply find-papers EZH2 HLA-E
        supply find-papers EZH2 "MHC class I"    # a phrase, on purpose

    `--expand N` follows the first N papers listed one hop through the
    citation graph, and `--seed` any paper by hand. Every paper reached is
    listed, which is what has been built on a paper and what it rests on;
    `--neighbours artefacts` keeps only those the screen finds a code
    repository, model file or deposit in.

        supply find-papers --seed PMID:17111212 --direction cited-by
        supply find-papers --seed PMID:17111212 --neighbours artefacts
    """
    from hallsim.search.literature import search_papers, term_counts

    if not terms and not seeds:
        raise click.UsageError("Give TERMS, or a paper to expand with --seed.")
    if not terms:
        for hit in _expand_citations(
            list(seeds), direction, per_seed, graph, repo_limit, neighbours
        ):
            _echo_neighbour(hit)
        return
    field = "" if anywhere else "TITLE_ABS"
    query = " ".join(terms) if raw else list(terms)
    found = search_papers(query, limit=limit, field=field)
    click.echo(f"{found.hit_count} hits | {found.query}")
    if not found.hit_count:
        if raw:
            click.echo("  no paper matches this query")
            return
        click.echo("  0 together. Each term on its own:")
        for term, count in term_counts(list(terms), field=field).items():
            phrase = " - searched as an exact phrase" if " " in term else ""
            click.echo(f"    {count:>8}  {term}{phrase}")
        click.echo(
            "  A term at 0 is the reason. Every term high with 0 together is "
            "the real finding: nobody has connected them."
        )
        return
    for paper in found.papers:
        pmid = paper.pmid or "-"
        click.echo(
            f"  {paper.year or '????'}  {paper.cited_by:>6} cites  "
            f"{paper.journal[:26]:26s}  PMID:{pmid:<9} {paper.title[:88]}"
        )
    if expand_top or seeds:
        for hit in _expand_citations(
            list(found.papers[:expand_top]) + list(seeds),
            direction,
            per_seed,
            graph,
            repo_limit,
            neighbours,
        ):
            _echo_neighbour(hit)


@simulate.command("screen")
@click.argument("model")
@click.option(
    "--t-end",
    type=float,
    default=None,
    help="solo solve window, in the model's native time unit; the default is "
    "the deposit's own authored SED-ML horizon, or 10 if it states none",
)
@click.option(
    "--source",
    default="biomodels",
    show_default=True,
    help="the repository MODEL is an id in, as `supply find-models` lists it: "
    "biomodels, jws, modeldb, physiome, biosimulations, europepmc",
)
def screen(model, t_end, source):
    """Screen one model on its own before it joins a composite.

    Imports MODEL - a BioModels id, a path to an SBML, COPASI, CellML or
    XPPAUT file, or with --source an id in another repository - checks
    what the file declares, and runs the numerical check: exploding, vanishing,
    tolerance-sensitive, not at rest, non-tunable. Nothing should be
    composed unscreened.
    """
    from pathlib import Path

    from hallsim.intake import screen_model

    if source == "biomodels" and model.isdigit():
        target, name = int(model), f"biomodel_{model}"
    else:
        target, name = model, Path(model).stem
    verdict = screen_model(target, source, t_end=t_end, name=name)
    click.echo(str(verdict))
    if verdict.screen is not None:
        click.echo(str(verdict.screen))


@simulate.command("composability")
@click.argument("models", nargs=-1, required=True)
def composability(models):
    """What two or more models share, and whether they compose as they are.

    MODELS are BioModels ids, paths to SBML, COPASI, CellML or XPPAUT
    files, or source:id for a hit from another repository as `supply
    find-models` lists it (jws:teusink). Every pair is compared. Species
    both models annotate as the same entity are listed with the rewire that
    merges them, first model canonical; a match that cannot share one path
    says why. The models are then merged as suggested and checked: units,
    time units and ontology that disagree are errors, feedback loops,
    duplicated mechanisms and inputs nothing writes are warnings. Models
    with nothing in common are joined by a coupling edge, which this does
    not look for.
    """
    from hallsim.intake import import_models
    from hallsim.validation import check_composition

    if len(models) < 2:
        raise click.UsageError("give two or more MODELS")
    try:
        composites = import_models(models)
    except LookupError as exc:
        raise click.ClickException(str(exc))
    overlap, validation = check_composition(**composites)
    click.echo(str(overlap))
    click.echo("")
    click.echo(str(validation))


@simulate.command("handles")
@click.argument("models", nargs=-1)
@click.option(
    "--demo",
    is_flag=True,
    help="Use the multi-hallmark demo composite instead of MODELS.",
)
def handles(models, demo):
    """Where the hallmarks of aging would land on a model.

    MODELS are BioModels ids or SBML/COPASI paths, imported side by side.
    For each hallmark intent (hallsim.hallmarks) the table lists the rates
    its annotated species take part in, as ready ParameterMapping entries,
    or says that nothing on the model is annotated the way it asks. A
    suggestion is a place the biology could act; review it before it goes
    into a registry.
    """
    from pathlib import Path

    from hallsim.composite import Composite
    from hallsim.handles import suggest_registry
    from hallsim.hallmarks import HALLMARK_INTENTS

    if demo:
        from demos.models.multi_hallmark import (
            build_multi_hallmark_composite,
        )

        comp = build_multi_hallmark_composite(validate=False)
    elif models:
        from hallsim.sbml_import import process_from_sbml

        procs = {}
        for m in models:
            target = int(m) if m.isdigit() else m
            name = f"biomodel_{m}" if m.isdigit() else Path(m).stem
            procs[name] = process_from_sbml(target, name=name)
        comp = Composite(
            processes=procs,
            topology={},
            validate=False,
            semantic_validation=False,
        )
    else:
        raise click.UsageError("give MODELS or --demo")
    for name, handle in suggest_registry(HALLMARK_INTENTS, comp).items():
        click.echo(f"\n{name}  [{handle.category}]  {handle.description}")
        if not handle.mappings:
            click.echo("    no annotated species matches")
        for m in handle.mappings:
            click.echo(
                f"    {m.process_name}.{m.param_name:<46s} "
                f"x(1 {'+' if m.slope >= 0 else '-'} {abs(m.slope):g}*s)"
            )
            click.echo(f"        {m.description}")


@supply.command("rejections")
@click.option(
    "--class", "cls", default=None, help="Show only this failure class."
)
@click.option("--slot", default=None, help="Show only this slot.")
def rejections(cls, slot):
    """Which deposits were screened out of a slot, and why.

    A search that ends in "nothing suitable" is a result only when the reasons
    are recorded. The distribution of failure classes is a finding about the
    field, and the registry stops the same deposit being re-screened by the
    next session.
    """
    from hallsim.rejections import load, summary

    if cls is None and slot is None:
        click.echo(summary())
        return
    rows = [
        r
        for r in load()
        if (cls is None or r.failure_class == cls)
        and (slot is None or r.slot == slot)
    ]
    click.echo(f"{len(rows)} matching")
    for r in rows:
        click.echo(f"\n  {r.id}  {r.model}")
        click.echo(f"    {r.failure_class} ({r.slot}) - {r.reason}")
        click.echo(f"    evidence: {r.evidence}")


@supply.group("census")
def census():
    """Measure a repository: what survives each intake gate, and why.

    Stage 0 of the composition benchmark. `run` screens every SBML deposit
    in BioModels, curated and uncurated, through the same gate as `simulate
    screen`,
    in parallel with a per-deposit timeout, streaming one row per deposit
    to `outputs/census/<stamp>/rows.jsonl` (tail `progress.log`). `report`
    writes the tables, the figures, the per-deposit failure list and a
    write-up with a preprint paragraph and a blog section, and, for a
    whole census, refreshes the tracked table under `results/census/`.
    """


@census.command("run")
@click.option("--workers", type=int, default=4, show_default=True)
@click.option(
    "--t-end",
    type=float,
    default=None,
    help="screen horizon, in each model's native time unit; the default is "
    "each deposit's own authored SED-ML horizon, or 10 where it states none",
)
@click.option(
    "--timeout",
    type=float,
    default=300.0,
    show_default=True,
    help="seconds per deposit before its worker is killed",
)
@click.option(
    "--limit", type=int, default=None, help="first N accessions only"
)
@click.option(
    "--only",
    default=None,
    help="comma-separated accessions or bare numbers, instead of the listing",
)
@click.option(
    "--run-dir",
    default=None,
    help="resume into an existing run directory",
)
@click.option(
    "--branch",
    type=click.Choice(["all", "curated", "uncurated"]),
    default="all",
    show_default=True,
    help="curated (BIOMD) deposits, uncurated (MODEL) ones, or both",
)
@click.option("--refresh", is_flag=True, help="re-list the repository")
@click.option(
    "--retry-timeouts",
    is_flag=True,
    help="re-screen the deposits a previous pass timed out on",
)
@click.option(
    "--tasks-per-worker",
    type=int,
    default=6,
    show_default=True,
    help="deposits a worker screens before it is recycled (bounds memory)",
)
@click.option(
    "--redo",
    is_flag=True,
    help="re-screen the given accessions even if the run already has them",
)
def census_run(
    workers,
    t_end,
    timeout,
    limit,
    only,
    run_dir,
    branch,
    refresh,
    retry_timeouts,
    tasks_per_worker,
    redo,
):
    """Screen a branch of BioModels (or --only a few) and stream the rows."""
    from hallsim.census import list_accessions, run_census

    if only:
        accessions = [
            f"BIOMD{int(x):010d}" if x.strip().isdigit() else x.strip()
            for x in only.split(",")
        ]
    else:
        accessions = list_accessions(branch, refresh=refresh)
    run = run_census(
        accessions,
        run_dir=run_dir,
        workers=workers,
        t_end=t_end,
        timeout=timeout,
        limit=limit,
        retry_timeouts=retry_timeouts,
        tasks_per_worker=tasks_per_worker,
        redo=redo,
    )
    click.echo(f"rows -> {run / 'rows.jsonl'}")


@census.command("report")
@click.option(
    "--run-dir",
    default=None,
    help="a census run directory; default outputs/census/latest",
)
def census_report(run_dir):
    """Tables, figures, failure list and write-up for a run; a whole
    census also refreshes the tracked table under results/census."""
    from pathlib import Path

    from hallsim.census import PUBLISHED, write_report
    from hallsim.io import outdir

    run = Path(run_dir) if run_dir else outdir("census") / "latest"
    rep = write_report(run)
    click.echo(str(rep.writeup))
    if rep.published is None:
        click.echo(f"results/census not updated: {rep.skipped}")
        return
    for name in PUBLISHED:
        click.echo(str(rep.published / name))
    if rep.delta is None:
        click.echo("first tracked table")
        return
    d = rep.delta
    click.echo(
        f"against the tracked table: {len(d['added'])} added, "
        f"{len(d['removed'])} removed, "
        f"{len(d['changed'])} changed verdict (gate/salvage)"
    )
    for c in d["changed"][:25]:
        click.echo(f"  {c['accession']}  {c['from']} -> {c['to']}")
    if len(d["changed"]) > 25:
        click.echo(f"  ... {len(d['changed']) - 25} more")


@supply.group("census-data")
def census_data():
    """Measure the data repositories: every deposited time course, and
    what a screened model could be scored on.

    The data side of `supply census`. `run` enumerates the routes (the
    model papers through Europe PMC, every ENCODE experiment and every GEO
    series for the organisms, every PRIDE, MetaboLights, Metabolomics
    Workbench and ArrayExpress entry, the BioImage Archive) and streams one
    row per dataset through
    the gates timed, measured, matched, loadable to
    `outputs/census-data/<stamp>/rows.jsonl`, resumable. Arms, a control
    and the perturbation labels are recorded, not gated. `report` writes
    the funnel per route and modality, the pair list and the paper census.
    """


@census_data.command("run")
@click.option(
    "--models-run",
    default=None,
    type=click.Path(exists=True, file_okay=False),
    help="a `supply census` run directory whose deposits carry species "
    "ids (default: outputs/census/latest)",
)
@click.option("--run-dir", default=None, type=click.Path(file_okay=False))
@click.option(
    "--route",
    "routes",
    multiple=True,
    type=click.Choice(
        [
            "papers",
            "encode",
            "geo",
            "ebi",
            "osdr",
            "bioimages",
            "gds",
            "atlas",
            "petab",
            "models",
        ]
    ),
    help="a route to enumerate (default: all, in this order); repeatable. "
    "encode lists every released experiment, its knockdowns with the "
    "control ENCODE names and the GEO series copying them; gds and atlas "
    "are the curated views of GEO and ArrayExpress deposits, petab the "
    "benchmark collection of models with their data, models the data each "
    "screened BioModels deposit ships beside itself",
)
@click.option(
    "--organism",
    "organisms",
    multiple=True,
    help='ENCODE and GEO organisms (default: "Homo sapiens", "Mus musculus")',
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="cap each route for a pilot; leaves no completion marker",
)
@click.option(
    "--all-models",
    is_flag=True,
    help="match against every deposit with species ids, not only the "
    "ones that clear the gates or need a cheap fix",
)
@click.option(
    "--resolve",
    is_flag=True,
    help="resolve perturbation labels to ChEBI ids and UniProt targets "
    "(keyless lookups, cached; recorded, never gated)",
)
@click.option(
    "--files",
    "with_files",
    is_flag=True,
    help="list the files of each paper's supplement (downloads archives)",
)
@click.option("--workers", type=int, default=4, show_default=True)
def census_data_run(
    models_run,
    run_dir,
    routes,
    organisms,
    limit,
    all_models,
    resolve,
    with_files,
    workers,
):
    """Enumerate the routes and screen every dataset. Resumes a
    --run-dir; a finished route is skipped."""
    from pathlib import Path

    from hallsim.dataset_census import (
        DEFAULT_ORGANISMS,
        ROUTES,
        run_census,
    )
    from hallsim.io import outdir

    models = Path(models_run) if models_run else outdir("census") / "latest"
    if not (models / "rows.jsonl").exists():
        raise click.UsageError(f"no model census at {models}")
    run = run_census(
        models,
        run_dir=run_dir,
        routes=tuple(routes) or ROUTES,
        organisms=tuple(organisms) or DEFAULT_ORGANISMS,
        limit=limit,
        usable_only=not all_models,
        resolve=resolve,
        with_files=with_files,
        workers=workers,
    )
    click.echo(str(run))


@census_data.command("regate")
@click.option(
    "--run-dir", default=None, type=click.Path(exists=True, file_okay=False)
)
@click.option(
    "--models-run",
    default=None,
    type=click.Path(exists=True, file_okay=False),
    help="the model census to match against (default: the run's own)",
)
@click.option("--all-models", is_flag=True)
@click.option(
    "--files",
    "with_files",
    is_flag=True,
    help="fetch the file list of every row that reaches the loader and "
    "waits on one (one request per deposit)",
)
@click.option(
    "--factors",
    "with_factors",
    is_flag=True,
    help="fetch the declared experimental factors of every ArrayExpress "
    "row from BioStudies (one request per deposit; tens of thousands "
    "over a whole run)",
)
@click.option(
    "--design",
    "with_design",
    is_flag=True,
    help="read the per-sample factors every metabolomics row declares, so "
    "its arms, timepoints and control come from the deposit rather than "
    "from sample titles it never shipped (one request per deposit)",
)
@click.option("--workers", type=int, default=4, show_default=True)
def census_data_regate(
    run_dir,
    models_run,
    all_models,
    with_files,
    with_factors,
    with_design,
    workers,
):
    """Judge every stored row again under the current gates and models;
    asks the repositories only for what --files, --factors and --design
    name. Then run `report`."""
    import json
    from pathlib import Path

    from hallsim.dataset_census import load_models, regate
    from hallsim.io import outdir

    run = Path(run_dir) if run_dir else outdir("census-data") / "latest"
    if models_run is None:
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        models_run = cfg["models_run"]
    models = load_models(models_run, usable_only=not all_models)
    n = regate(
        run,
        models,
        with_files=with_files,
        with_factors=with_factors,
        with_design=with_design,
        workers=workers,
    )
    click.echo(f"{n} rows screened again against {len(models)} models")


@census_data.command("report")
@click.option(
    "--run-dir", default=None, type=click.Path(exists=True, file_okay=False)
)
def census_data_report(run_dir):
    """Funnel, design and match tables, the pair list and the paper
    census for a run (default: the latest)."""
    from pathlib import Path

    from hallsim.dataset_census import write_report
    from hallsim.io import outdir

    run = Path(run_dir) if run_dir else outdir("census-data") / "latest"
    click.echo(str(write_report(run)))


@demo.command("stiffness")
@click.option(
    "--macro-dt",
    default=5.0,
    show_default=True,
    help="Solve interval the stability-substep budget is measured against.",
)
def stiffness(macro_dt):
    """Report the per-group stiffness verdict of the multi-hallmark composite.

    Linearizes each auto-group at its initial state, measures the
    Jacobian spectrum, and shows which solver class the Scheduler would
    auto-select. Use it on any composite via
    ``hallsim.stiffness.analyze_groups``.
    """
    from demos.models.multi_hallmark import build_multi_hallmark_composite
    from hallsim.stiffness import analyze_groups

    comp = build_multi_hallmark_composite()
    report = analyze_groups(comp, dt=macro_dt)
    click.echo(f"Per-group stiffness @ macro_dt={macro_dt}")
    click.echo("=" * 60)
    for verdict in report.values():
        click.echo(str(verdict))
    click.echo()
    click.echo(
        "STIFF groups are integrated implicitly (Kvaerno5 + scaled vector "
        "atol); the rest explicitly (Tsit5). Stiffness index = "
        "max|Re λ| x macro_dt = stability-limited substeps per interval."
    )


@demo.command("gz06-damage-scan")
def gz06_damage_scan():
    """Which Geva-Zatorsky 2006 parameter should carry DNA damage?

    Scans the three degradation channels the DNA-damage literature implicates
    for a Hopf bifurcation, and reports which one a damage-signed move
    actually crosses. The pattern generalises: place a coupling edge on the
    parameter whose bifurcation the perturbation reaches, not on whichever
    parameter is exposed.
    """
    from demos.gz06_damage_channel_scan import main as run_scan

    run_scan()


@demo.command("multi-hallmark")
@click.argument(
    "command",
    type=click.Choice(
        [
            "run",
            "calibrate",
            "score",
            "screen",
            "sweep",
            "export",
            "fetch-data",
        ]
    ),
    default="run",
)
@click.option(
    "--lr",
    type=float,
    default=None,
    help="Adam learning rate / cosine start (default 0.005)",
)
@click.option(
    "--steps", type=int, default=None, help="fit steps (default 150)"
)
@click.option(
    "--no-cosine",
    "no_cosine",
    is_flag=True,
    help="constant LR + reduce-on-plateau instead of cosine decay",
)
@click.option(
    "--grad-clip",
    "grad_clip",
    type=float,
    default=None,
    help="clip gradient global-norm to this value",
)
@click.option(
    "--no-plateau",
    "no_plateau",
    is_flag=True,
    help="disable reduce-on-plateau LR schedule",
)
@click.option(
    "--equilibrate",
    is_flag=True,
    help="Newton-solve the whole composite to a fixed point and share it as "
    "t=0 (off by default: DP14 senescence is progressive and has none)",
)
@click.option(
    "--run",
    type=click.Path(),
    default=None,
    help="score: the calibrate run directory to re-score (default: latest)",
)
@click.option(
    "--pool",
    type=click.Choice(["all", "declared"]),
    default="all",
    help="screen: every calibratable parameter of the composite, or only "
    "the demo's declared candidate set",
)
@click.option(
    "--no-clamp",
    "no_clamp",
    is_flag=True,
    help="calibrate: let Mdm2 degradation leave the treated arm's "
    "oscillatory window (default: boxed inside it)",
)
@click.option(
    "--rapa-intensity",
    type=float,
    default=None,
    help="how hard rapamycin hits mTORC1 S2448 phosphorylation: severity -1 "
    "holds the rate at (1 - this) x published. A property of the dose, "
    "invisible to the etoposide arm, so it comes from the rapamycin arm "
    "(default: the demo's declared value)",
)
@click.option(
    "--fit",
    multiple=True,
    metavar="PARAM",
    help="fit exactly these parameters (repeatable); the rest stay at "
    "their placed values. A name from the demo's declared set, or any "
    "parameter as `process.key` the way `screen` names it (e.g. "
    "dp14.DNA_repair, p07.Source, mtor_synthesis.gain). Default: the "
    "four the paper reports",
)
def multi_hallmark(
    command,
    lr,
    steps,
    no_cosine,
    grad_clip,
    no_plateau,
    equilibrate,
    fit,
    rapa_intensity,
    run,
    pool,
    no_clamp,
):
    """The multi-hallmark composite (Dalle Pezze 2014 + Geva-Zatorsky 2006 +
    Proctor 2007) scored against GSE248823.

    \b
      run        score the composite out of the box, no fitting (default)
      calibrate  fit the mechanism parameters, evaluate on held-out arms
      score      re-score a saved fit under changed conditions, no refit
      sweep      two-hallmark severity sweep
      export     write a saved fit's composite as SBML, one document per arm
      fetch-data download GSE248823 from GEO (run does this on first use)
    """
    from types import SimpleNamespace

    from demos.multi_hallmark_calibrate import cmd_run, cmd_sweep

    # Fitting is the out-of-the-box run continued: cmd_run scores every arm,
    # then fits when args.calibrate is set, reusing that score as the baseline.
    args = SimpleNamespace(
        command=command,
        calibrate=command == "calibrate",
        lr=lr,
        steps=steps,
        cosine=not no_cosine,
        grad_clip=grad_clip,
        no_plateau=no_plateau,
        equilibrate=equilibrate,
        fit=fit,
        rapa_intensity=rapa_intensity,
        run=run,
        pool=pool,
        no_clamp=no_clamp,
    )
    from demos.multi_hallmark_calibrate import cmd_score, cmd_screen

    from demos.multi_hallmark_calibrate import cmd_export, cmd_fetch_data

    dispatch = {
        "sweep": cmd_sweep,
        "score": cmd_score,
        "screen": cmd_screen,
        "export": cmd_export,
        "fetch-data": cmd_fetch_data,
    }
    dispatch.get(command, cmd_run)(args)


@demo.command("proctor2007-ssa")
@click.option(
    "--runs",
    type=click.IntRange(min=2),
    default=6,
    show_default=True,
    help="Number of independent stochastic runs.",
)
@click.option(
    "--hours",
    type=click.FloatRange(min=0, min_open=True),
    default=24.0,
    show_default=True,
    help="Simulation duration in hours.",
)
@click.option(
    "--samples",
    type=click.IntRange(min=2),
    default=289,
    show_default=True,
    help="Number of saved time points.",
)
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="First random seed; incremented for each run.",
)
@click.option(
    "--max-events",
    type=click.IntRange(min=1),
    default=2_000_000,
    show_default=True,
    help="Reaction event capacity per run.",
)
@click.option(
    "--inhibited",
    is_flag=True,
    help="Use inhibited proteasome activity (k69=0).",
)
@click.option(
    "--output",
    type=click.Path(file_okay=False),
    default=None,
    help="Output directory (default: repository outputs/proctor2007_ssa).",
)
def proctor2007_ssa(runs, hours, samples, seed, max_events, inhibited, output):
    """Plot repeated standalone Proctor 2007 Gillespie simulations."""
    from demos.proctor2007_ssa import run

    run(
        runs=runs,
        hours=hours,
        samples=samples,
        seed=seed,
        max_events=max_events,
        inhibited=inhibited,
        output=output,
    )


@demo.command("multi-hallmark-ssa")
@click.option("--t-end", type=float, default=14.0, show_default=True)
@click.option("--save-dt", type=float, default=0.1, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--max-events", type=int, default=10_000_000, show_default=True)
def multi_hallmark_ssa(t_end, save_dt, seed, max_events):
    """Run the one-way DP14/GZ06 + Proctor Gillespie hybrid."""
    from demos.multi_hallmark_ssa import run

    result, _ = run(
        t_end=t_end,
        save_dt=save_dt,
        seed=seed,
        max_events=max_events,
    )
    click.echo(
        f"SSA events={result.reaction_indices.size} "
        f"samples={len(result.times)}"
    )


def _serve_options(f):
    for opt in reversed(
        [
            click.option("--port", type=int, default=8050, show_default=True),
            click.option("--host", default="127.0.0.1", show_default=True),
            click.option("--debug", is_flag=True, help="Dash debug mode"),
        ]
    ):
        f = opt(f)
    return f


def _bake_options(f):
    for opt in reversed(
        [
            click.option(
                "--bake",
                "bake_dir",
                type=click.Path(file_okay=False),
                default=None,
                help="write the page as a static site to this directory "
                "instead of serving it: every slider setting on a grid "
                "(--step) solved once, read back by plain HTML and JS. "
                "The wiring tab stays with the server",
            ),
            click.option(
                "--step",
                type=click.FloatRange(min=0.01, max=1.0),
                default=0.25,
                show_default=True,
                help="slider spacing of the baked grid",
            ),
        ]
    ):
        f = opt(f)
    return f


@demo.command("hallmark-levers")
@_serve_options
@_bake_options
@click.option(
    "--cells",
    type=click.IntRange(min=0),
    default=16,
    show_default=True,
    help="cells in the Proctor 2007 population (one Gillespie path each, "
    "run one host thread each). The presets are sampled at startup and "
    "each new setting once; a sample costs one chain per wave of cells "
    "over available cores. 0 draws the mean field instead",
)
@click.option(
    "--seed", type=int, default=0, show_default=True, help="population seed"
)
def hallmark_levers(port, host, debug, bake_dir, step, cells, seed):
    """Serve the hallmark-lever page: one slider per hallmark of aging,
    wired into the multi-hallmark composite. Every pull applies the
    severity through the hallmark layer, re-solves Dalle Pezze 2014,
    Geva-Zatorsky 2006 and Proctor 2007 as one system and redraws them
    against the etoposide arm. The etoposide exposure window is shaded,
    with longer windows on a switch; Proctor 2007 is drawn as a population
    of cells at reaction level, with the population mean over it. The
    wiring tab is `simulate view`'s. With --bake the page is written as a
    static site instead.

    Needs the `app` extra: pip install "hallsim[app]".
    """
    from demos.hallmark_levers import main

    out = main(
        port=port,
        host=host,
        debug=debug,
        cells=cells,
        seed=seed,
        bake=bake_dir,
        step=step,
    )
    if out is not None:
        click.echo(f"baked to {out}; serve it from any static host")


def _import_target(target: str):
    """``module:name`` resolved and, when it is a callable that is not a
    page or composite, called."""
    import importlib

    from hallsim.composite import Composite
    from hallsim.view import Page

    module, sep, name = target.partition(":")
    if not sep:
        raise click.BadParameter("expected module:name", param_hint="TARGET")
    obj = getattr(importlib.import_module(module), name)
    if callable(obj) and not isinstance(obj, (Page, Composite)):
        obj = obj()
    return obj


@simulate.command("view")
@click.argument("target")
@_serve_options
@_bake_options
@click.option(
    "--registry",
    default=None,
    help="module:name of a handle registry, one lever per handle that "
    "reaches the composite",
)
@click.option(
    "--t-end", type=float, default=10.0, show_default=True, help="run length"
)
@click.option("--macro-dt", type=float, default=0.5, show_default=True)
@click.option(
    "--population",
    multiple=True,
    help="a process to draw as a population of cells at reaction level",
)
@click.option(
    "--cells",
    type=click.IntRange(min=0),
    default=8,
    show_default=True,
    help="cells per population process",
)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option(
    "--run",
    "runs",
    multiple=True,
    type=click.Path(),
    help="a calibration run folder; given, the page gains a fit tab",
)
def view(
    target,
    port,
    host,
    debug,
    bake_dir,
    step,
    registry,
    t_end,
    macro_dt,
    population,
    cells,
    seed,
    runs,
):
    """Serve a composite as a page: levers over its handles and its wiring
    with a signal trace; with --run, a saved calibration run too. With
    --bake, write the levers as a static site instead of serving.

    TARGET is module:name - a composite, a `hallsim.view.Page`, or a
    callable returning either. A composite gets one slider per registry
    handle that reaches it, a panel per written state grouped by process,
    and a control preset at zero severity.

    Needs the `app` extra: pip install "hallsim[app]".
    """
    from hallsim.view import Page, bake, page_for, serve

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    obj = _import_target(target)
    if isinstance(obj, Page):
        page = obj
    else:
        reg = _import_target(registry) if registry else None
        page = page_for(
            obj,
            reg,
            t_end=t_end,
            macro_dt=macro_dt,
            population=tuple(population),
            cells=cells,
            seed=seed,
        )
    if bake_dir:
        out = bake(page, bake_dir, step=step)
        click.echo(f"baked to {out}; serve it from any static host")
        return
    serve(page, host=host, port=port, debug=debug, runs=runs)


@simulate.command("info")
def info():
    """Show info about the composable architecture."""
    click.echo("hallsim Composable Architecture")
    click.echo("================================")
    click.echo()
    click.echo("Core concepts:")
    click.echo(
        "  Process   - Equinox module declaring ports + computing derivatives/updates"
    )
    click.echo(
        "  Port      - Named connection point (INPUT / EVOLVED / EXCLUSIVE / LATCHED)"
    )
    click.echo("  Topology  - Wires process ports to shared store paths")
    click.echo(
        "  Composite - Bundles processes + topology, auto-groups by timescale"
    )
    click.echo(
        "  Scheduler - Default runner: multi-rate, native batched populations,"
    )
    click.echo("              JIT/grad-friendly, single-group fast path")
    click.echo()
    click.echo("Process kinds:")
    click.echo(
        "  CONTINUOUS - derivative(t, state) -> dy/dt, solved by Diffrax ODE"
    )
    click.echo(
        "  DISCRETE   - update(t, state) -> delta, called every dt_step seconds"
    )
    click.echo(
        "  EVENT      - condition + handler, fires on False->True crossing"
    )
    click.echo()
    click.echo("Validation layer:")
    click.echo("  UnitChecker      - pint-based dimensional analysis")
    click.echo("  SemanticChecker  - ontology-based species disambiguation")
    click.echo("  GraphAnalyzer    - feedback loops, fan-in, coupling density")
    click.echo("  CouplingAuditor  - duplicate reaction detection")
    click.echo()
    click.echo("CLI commands:")
    rows = []
    for name, cmd in sorted(simulate.commands.items()):
        if isinstance(cmd, click.Group):
            rows += [
                (f"{name} {sub}", c) for sub, c in sorted(cmd.commands.items())
            ]
        else:
            rows.append((name, cmd))
    width = max(len(n) for n, _ in rows)
    for name, cmd in rows:
        click.echo(
            f"  simulate {name:<{width}}  - {cmd.get_short_help_str(limit=70)}"
        )
    click.echo()
    click.echo("Python usage:")
    click.echo(
        "  from hallsim.process import Process, Port, PortRole, ProcessKind"
    )
    click.echo("  from hallsim.composite import Composite")
    click.echo("  from hallsim.scheduler import Scheduler")
    click.echo("  from hallsim.validation import CompositeValidator")


if __name__ == "__main__":
    simulate()
