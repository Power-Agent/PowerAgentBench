# PowerAgentBench benchmark design standard

This file defines the format every benchmark in this repository follows. Read it before adding or
changing a benchmark. It is written for human contributors and for AI coding agents helping them.

A benchmark that follows this standard can be listed, installed, tested and compared with the others
without anyone having to read its code first. The standard is checked by a script:

```bash
python tools/validate_benchmarks.py
```

CI runs the same script on every pull request.

## 1. Where a benchmark lives

```text
benchmarks/<category>/<benchmark_name>/
```

- `<category>` is `steady` (steady-state studies) or `dynamic` (time-domain and dynamic-model studies).
  A new category needs a maintainer discussion first.
- `<benchmark_name>` describes **the task the agent performs**, in `snake_case`: `n1_mitigation`,
  `fault_severity_prediction`, `bess_controller_tuning`.
- Do not use difficulty levels (`level_1`, `level2`), numbers or bare brand names as folder names.
  Benchmarks differ in task, tools and scoring, so a level number does not make them comparable.
  A brand name such as "RestoreBench" belongs in the `title` field and the README heading.

Network cases that more than one benchmark can use go in the shared `cases/` library at the
repository root. Data that only one benchmark uses stays inside that benchmark's folder.

## 2. Each benchmark is self-contained

A benchmark folder holds everything specific to it: code, tests, prompts, data, results tables and
its own Python environment. There is no shared root package.

- Declare the environment in `pyproject.toml` or `requirements.txt` inside the folder.
- Do not import code from another benchmark's folder. Copy a small helper, or propose a shared
  package in an issue first.
- Every command in the README is run from the benchmark folder.
- Machine-specific paths, endpoints and API keys come from environment variables or a local `.env`
  file that is ignored by Git. Commit a `.env.example` instead.

## 3. Required files

| File | Purpose |
|---|---|
| `README.md` | The human-readable specification. Starts with the benchmark summary (section 5). |
| `benchmark.json` | Machine-readable metadata, scoring summary, environment and test commands (section 4.1). |
| `actionspace.json` | Everything the agent may do or submit, with limits (section 4.2). |
| `actioncost.json` | What actions cost and what budget the agent has (section 4.3). |
| `solution_template.json` | An empty or example submission in the exact format the evaluator accepts (section 4.4). |
| `baseline_summary.json` | Reference scores: the do-nothing baseline and any published results (section 4.5). |
| `pyproject.toml` or `requirements.txt` | The benchmark's own environment. |
| `tests/` | Offline tests. They must run without API keys, network access or licensed software. |

Copy `benchmarks/_template/` to start. It contains every required file with placeholders.

## 4. File formats

All contract files are JSON objects. Fields listed as required are checked by the validator. Any
other field is allowed, so a benchmark can add what its evaluator needs.

Every contract file carries the same `task_id`. It is a stable, unique, lowercase identifier of the
form `<category>_<benchmark_name>[_<case_or_variant>]`, for example `steady_n1_mitigation_case39`.
Results and papers cite the `task_id`, so do not change it after results are published. If the task
changes in a way that makes old scores incomparable, give it a new `task_id`.

### 4.1 `benchmark.json`

```json
{
  "schema_version": "1.0",
  "id": "steady/n1_mitigation",
  "task_id": "steady_n1_mitigation_case39",
  "title": "N-1 Audit and Mitigation (IEEE 39-bus)",
  "category": "steady",
  "summary": "One sentence saying what the agent has to do.",
  "tags": ["contingency-analysis", "mitigation"],
  "cases": ["case39"],
  "simulator": {"name": "PyPSA", "open_source": true},
  "licensed_software": [],
  "interface": "solution-file",
  "scoring": {
    "primary_metric": "remaining_violation_score",
    "direction": "minimize",
    "secondary_metrics": ["action_cost"],
    "ranking_rule": "Lower remaining_violation_score first, then lower action_cost.",
    "evaluator": "python scripts/evaluate_solution.py --solution <file>"
  },
  "environment": {
    "python": ">=3.10",
    "file": "pyproject.toml",
    "install": "python -m pip install -e .[dev]"
  },
  "tests": {
    "python": ["3.10", "3.11", "3.12"],
    "install": "python -m pip install -e .[dev]",
    "command": "python -m pytest -q"
  },
  "maintainers": ["Name or GitHub handle"]
}
```

| Field | Required | Meaning |
|---|---|---|
| `schema_version` | yes | Version of this standard. Currently `"1.0"`. |
| `id` | yes | `<category>/<benchmark_name>`. Must equal the folder path under `benchmarks/`. |
| `task_id` | yes | See above. |
| `title` | yes | Display name. Brand names go here. |
| `category` | yes | `steady` or `dynamic`. Must equal the parent folder. |
| `summary` | yes | One sentence on what the agent does. |
| `tags` | yes | Free keywords: study type, skill tested, grid. May be empty. |
| `cases` | yes | Names of the network cases used. Names under `cases/` when shared. |
| `simulator` | yes | `name` and `open_source` (true or false) of the physics engine. |
| `licensed_software` | yes | Every commercial tool needed to run the full benchmark. Empty list if none. |
| `interface` | yes | How the agent interacts: `solution-file`, `tool-loop`, `mcp-server` or `harness`. |
| `scoring` | yes | `primary_metric`, `direction` (`minimize` or `maximize`), `ranking_rule` and `evaluator` are required. |
| `environment` | yes | `python` (version range), `file` (the environment file) and `install` (the command). |
| `tests` | yes | `command` runs the offline tests from the benchmark folder. `install` and `python` (CI versions) are optional. Set `command` to `null` only with a `note` explaining why there are no offline tests yet. |
| `maintainers` | yes | Who reviews changes to this benchmark. At least one. |
| `formerly` | no | An earlier name, so old references can be traced. |
| `upstream` | no | URL of an original standalone repository. |

`scoring` is what makes benchmarks comparable at a glance: a reader can tell which number to look
at and which direction is better without reading the evaluator. Full metric definitions stay in the
README.

CI reads `tests` to build its job matrix. A new benchmark gets a CI job without any workflow edits.

### 4.2 `actionspace.json`

Defines everything the agent is allowed to do or submit. "Action" is meant broadly: a control move,
a tool call, a tuned parameter or a predicted value are all actions.

Required fields:

| Field | Meaning |
|---|---|
| `schema_version` | `"1.0"` |
| `task_id` | Same as in `benchmark.json`. |
| `name` | Short name of the task. |
| `actions` | Non-empty list. Each entry has a unique `id`, a `type` and a `description`. |

Each action should also state its limits where they exist: `min_value`, `max_value`, `step`,
`unit`, `allowed_values`, or an `args` object for a tool call. State what is locked or out of scope
in a `locked` or `out_of_scope` field, so an agent cannot argue that an unlisted move was allowed.

Recommended top-level fields: `objective`, `case_files`, `simulator`, `operating_limits`,
`public_inputs` (what the agent sees) and `hidden` (what only the evaluator sees).

### 4.3 `actioncost.json`

Required fields:

| Field | Meaning |
|---|---|
| `schema_version` | `"1.0"` |
| `task_id` | Same as in `benchmark.json`. |
| `cost_unit` | Unit of the cost numbers, for example `benchmark_cost_points` or `simulation_runs`. |
| `actions` or `costs` | Per-action costs (a list keyed by action `id`) or named cost items (an object). |

Add a `budget` object whenever the agent is limited: maximum simulations, validations, maneuvers or
turns. State whether invalid actions consume budget. Add a `ranking_rule` if cost breaks ties.

### 4.4 `solution_template.json`

A JSON object in exactly the format the evaluator or harness accepts as a submission. It should be
loadable as-is, either as an empty submission or as a clearly marked example. Include `task_id`
when the evaluator allows extra fields.

### 4.5 `baseline_summary.json`

Required field: `task_id`. The rest is free-form, but it should let a reader answer "what score does
an agent get by doing nothing, and what do reference methods get?". Record the command and settings
that produced the numbers. If results are published only as figures, say where they are and do not
invent numbers.

## 5. README structure

Start the README with a level-1 heading and one short paragraph, then a `## Benchmark summary`
section with this table. The validator checks that the section and the eight row labels exist.

```markdown
## Benchmark summary

| | |
|---|---|
| **Task** | What the agent has to achieve. |
| **Agent sees** | Public inputs: case data, scenario, tools, feedback. |
| **Hidden from agent** | What only the evaluator knows: oracle labels, witnesses, held-out data. |
| **Action space** | What the agent may do or submit. Link `actionspace.json`. |
| **Budget and cost** | Limits and costs. Link `actioncost.json`. |
| **Scoring** | Primary metric, direction and ranking rule. |
| **Baselines** | Reference scores. Link `baseline_summary.json`. |
| **Environment** | Python version, simulator, licensed software, install command. |
```

After the summary the README is free-form, but it should cover, in this order where it applies:
task details, scenario construction and seeds, action space, cost model, scoring and metric
definitions, how to install, how to run and evaluate, results, limitations, citation.

## 6. Design rules

These apply to every benchmark.

1. **Public and hidden are separate.** State what the agent sees and what only the evaluator sees.
   Hidden oracle values, witness solutions and held-out labels are never returned to the agent
   during a run. If they ship in the repository, keep them in a clearly named folder such as
   `private/` and say so in the README.
2. **The evaluator decides, not the agent.** Success and scores are recomputed by the simulator or
   scorer from the agent's actions. An agent's own claim of success is never scored.
3. **The action space is closed.** Anything not listed in `actionspace.json` is not allowed, and
   the evaluator rejects it.
4. **Budgets are enforced in code.** A limit that only exists in the prompt is not a limit.
5. **Runs are reproducible.** Fix and document seeds. Record every source of randomness. Version
   datasets and prompts that affect results.
6. **Scores have a floor.** Publish the do-nothing baseline, and a scripted or random baseline
   where one makes sense, so a reader can tell whether an agent's score is good.
7. **State what needs a licence.** If the full benchmark needs commercial software, say which
   parts still run without it, and keep the offline tests free of it.
8. **No secrets and no licensed data.** Never commit API keys, private endpoints or simulator
   files you are not allowed to redistribute.

## 7. Adding a benchmark

1. Open an issue or draft pull request describing the task, the simulator and the scoring idea.
2. Copy `benchmarks/_template/` to `benchmarks/<category>/<benchmark_name>/`.
3. Fill in the six required files and add your code, environment file and tests.
4. Add one row for the benchmark to the catalog table in the root `README.md`.
5. Run `python tools/validate_benchmarks.py` and your benchmark's own tests.
6. Open the pull request and complete the template. One benchmark per pull request.

## 8. Changing an existing benchmark

- Changes to scoring, the action space, budgets, datasets or prompts change results. Regenerate
  `baseline_summary.json`, explain the expected differences in the pull request, and give the task
  a new `task_id` if old and new scores cannot be compared.
- Keep the README, the contract files and the code consistent in the same pull request.
- Do not edit another benchmark's folder in the same pull request.
