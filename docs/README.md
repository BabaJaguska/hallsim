# Documentation

Where to start depends on what you want to do.

| You want to | Read |
|---|---|
| Install hallsim and run a first composite | The [project README](../README.md) |
| Reproduce the demonstration in the paper | The [walkthrough](../demos/README.md#walkthrough-multi-hallmark-demo-composite) in `demos/` |
| Understand how processes, ports and composites fit together, and how published models are imported and composed | [architecture.md](architecture.md) |
| Fit parameters to data and score a model against measurements | [calibration.md](calibration.md) |
| See how fast it runs, and how the numbers were measured | [benchmarks.md](benchmarks.md) |

## The pages

- **[architecture.md](architecture.md)**: the core objects, the scheduler,
  the validation that runs when a composite is built, composing models,
  SBML import, perturbation handles, populations, and a map of the source
  files.
- **[calibration.md](calibration.md)**: gene reporters, the calibration
  API, held-out scoring, priors, differentiating through a stiff composite,
  and the dataset the demonstration uses (GSE248823).
- **[benchmarks.md](benchmarks.md)**: what the scheduler, the solvers and
  batched populations cost, measured, and how to reproduce the numbers.
- **[roadmap.md](roadmap.md)**: planned work.
- **[known-problems.md](known-problems.md)** and
  **[fixed-problems.md](fixed-problems.md)**: the defect list, open and
  closed, each entry with the evidence behind it.
- **[rejections.md](rejections.md)**: published models that were screened
  and not used, with the reason.

## The repository

| Folder | Content |
|---|---|
| `src/hallsim/` | The framework |
| `demos/` | Worked examples, with their own [guide](../demos/README.md) |
| `demos/models/` | The models the examples compose, and the SBML files they import |
| `tests/` | The test suite (`make test`) |
| `scripts/` | Benchmark and development scripts |
| `docs/` | This folder |

Three commands come with the package: `simulate` runs, screens and
composes models, `supply` searches the model and data repositories, and
`hallsim mcp` starts the server an AI assistant connects to. Each lists its
commands with `--help`.
