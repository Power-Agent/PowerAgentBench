# Contributing to PowerAgentBench

PowerAgentBench is intended to support reproducible evaluation of power-system agents. Contributions should strengthen a benchmark contract, physical validity, agent reproducibility, or evaluation coverage.

There are two kinds of contribution: **adding a new benchmark** and **changing an existing one**. Both follow the benchmark design standard in [AGENTS.md](AGENTS.md). Read it first.

## Repository layout in one minute

- Each benchmark is a self-contained folder: `benchmarks/<category>/<benchmark_name>/`, where the category is `steady` or `dynamic` and the name describes the task.
- Each benchmark has its own environment, tests and README. There is no root package.
- Network cases used by more than one benchmark live in `cases/`.
- `tools/validate_benchmarks.py` checks every benchmark folder against the standard.

## Adding a new benchmark

1. **Propose it first.** Open an issue or a draft pull request describing the task, the simulator, what the agent sees, the action space and how it is scored. Say whether it needs licensed software.
2. **Copy the template.**

   ```bash
   cp -r benchmarks/_template benchmarks/<category>/<benchmark_name>
   ```

   Name the folder after the task in `snake_case`, for example `voltage_control` or `protection_coordination`. Do not use level numbers.
3. **Fill in the required files**: `README.md`, `benchmark.json`, `actionspace.json`, `actioncost.json`, `solution_template.json`, `baseline_summary.json`, an environment file and `tests/`. AGENTS.md describes each one.
4. **Add your code** inside the folder. Do not import from another benchmark's folder.
5. **Add one row** for the benchmark to the catalog table in the root `README.md`.
6. **Check it.**

   ```bash
   python tools/validate_benchmarks.py
   cd benchmarks/<category>/<benchmark_name>
   # then run the install and test commands you wrote in benchmark.json
   ```

7. **Open the pull request** with one benchmark per pull request.

You do not need to edit any CI workflow. CI reads the `tests` block of your `benchmark.json` and creates the test job.

## Changing an existing benchmark

For substantial new features, dependencies, command-line tools, or file formats, discuss the problem and proposed scope in an issue or draft pull request before implementation. Explain the concrete use case and why existing functionality is insufficient. Small bug fixes and documentation corrections do not require a separate proposal.

1. Read the benchmark's README and its contract files.
2. Keep public task inputs separate from hidden oracle information.
3. Preserve deterministic seeds and record any new source of randomness.
4. Add or update tests for changed scoring, action validation, or serialization behavior. Cover successful inputs, rejected inputs, and relevant boundary cases.
5. Keep the README, the contract files and the code consistent in the same pull request. Keep terminology, field names, units and commands the same across them.
6. Do not commit API keys, private endpoints, model outputs containing secrets, or licensed simulator data.

For intentional changes to benchmark results, regenerate the affected reference outputs, including `baseline_summary.json`, and explain the expected numerical differences and the impact on comparisons with previous results. If old and new scores are no longer comparable, give the task a new `task_id`. If regeneration cannot be performed, state the limitation and reason in the pull request. Do not change expected test results merely to make a failing test pass.

When adding a metric, document its definition, interpretation and edge-case behavior in the benchmark README.

## Test locally

Run the structure check from the repository root. It needs only the Python standard library:

```bash
python tools/validate_benchmarks.py
```

Run a benchmark's own tests from its folder, using the commands in its `benchmark.json`. For example:

```bash
cd benchmarks/steady/n1_mitigation
python -m pip install -e .[dev]
python -m pytest -q
```

```bash
cd benchmarks/steady/powerflow_restoration
uv sync
uv run pytest -q -m "not slow"
```

To see every benchmark's install and test command at once:

```bash
python tools/validate_benchmarks.py --ci-matrix
```

When adding a test module, make sure the benchmark's `tests.command` collects it, or explain why it requires manual validation. Passing a unit or contract suite does not establish that full benchmark simulations were run.

## What CI runs

The `benchmarks` workflow has two parts:

- **Structure check**: `tools/validate_benchmarks.py` on every pull request and on pushes to `main`, `feat/**` and `fix/**`.
- **Benchmark tests**: one job per benchmark and Python version, taken from each `benchmark.json`. A pull request runs only the benchmarks it touches. Changes under `cases/`, `tools/` or `.github/` run all of them, and so do pushes and manual runs.

Benchmarks that need licensed software have offline tests only where those can run without it. Their full evaluation is validated manually; say what you ran in the pull request.

## Pull requests

Use a focused pull request with a descriptive title and complete the [pull request template](.github/pull_request_template.md). Keep unrelated refactoring or infrastructure changes separate from the main contribution, and do not edit another benchmark's folder in the same pull request.

Report the test commands actually executed, their results, the Python version, and any validation not performed. Link relevant CI runs and identify the tested revision. For documentation-only changes, explain why tests were not run.

Keep the description and validation summary current after review changes. Explain compatibility or reproducibility impacts, including dependency changes, new output fields, and changes to scoring or accepted inputs.
