# <Benchmark title>

<One short paragraph: what the agent has to do and why it is a meaningful power-system task.>

> This folder is the starting point for a new benchmark. Copy it to
> `benchmarks/<category>/<benchmark_name>/`, replace every `<placeholder>`, and delete this note.
> The format is defined in [AGENTS.md](../../AGENTS.md).

## Benchmark summary

| | |
|---|---|
| **Task** | <What the agent has to achieve.> |
| **Agent sees** | <Public inputs: case data, scenario, tools, feedback.> |
| **Hidden from agent** | <What only the evaluator knows: oracle labels, witnesses, held-out data.> |
| **Action space** | <What the agent may do or submit.> See [actionspace.json](actionspace.json). |
| **Budget and cost** | <Limits and costs.> See [actioncost.json](actioncost.json). |
| **Scoring** | <Primary metric, direction, ranking rule.> |
| **Baselines** | <Reference scores.> See [baseline_summary.json](baseline_summary.json). |
| **Environment** | <Python version, simulator, licensed software, install command.> |

## Task

<Details of the task, the scenario and how it was constructed. State seeds and versions.>

## Action space

<Every allowed action, its limits, and what is locked or out of scope.>

## Cost model and budget

<What each action costs, the budget, and whether invalid actions consume it.>

## Scoring

<Metric definitions, edge cases, and the ranking rule. State what the evaluator recomputes.>

## Install

```bash
cd benchmarks/<category>/<benchmark_name>
python -m pip install -e .[dev]
```

## Run and evaluate

```bash
<command that scores solution_template.json or runs a baseline>
```

## Tests

```bash
python -m pytest -q
```

## Results

<Baseline and published results. Say how to regenerate them.>

## Limitations

<What the benchmark does not measure, and modelling simplifications.>
