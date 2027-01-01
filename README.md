# PowerAgentBench

PowerAgentBench is a benchmark suite for evaluating AI agents on power-system operation and planning tasks. It covers steady-state and dynamic studies: contingency analysis, AC power-flow convergence restoration, dynamic model-quality review, transient-stability severity prediction and controller tuning.

Every benchmark is built around a public/hidden split. Agents see public case data, scenarios, action spaces and tool APIs. Evaluators recompute steady-state or dynamic validity from the agent's actions and return the scores.

## Benchmark catalog

Benchmarks are grouped into two categories and named after the task the agent performs. Each one is a self-contained folder with its own environment, tests and documentation, and all of them follow the same format, defined in [AGENTS.md](AGENTS.md).

### Steady-state

| Benchmark | Task | Interface | Simulator | Primary metric |
|---|---|---|---|---|
| [`n1_mitigation`](benchmarks/steady/n1_mitigation/) | Remove base-case and N-1 violations on a stressed IEEE 39-bus case at the lowest action cost | Solution file | PyPSA | `remaining_violation_score` (lower is better) |
| [`n2_contingency_search`](benchmarks/steady/n2_contingency_search/) | Find the most severe N-2 outage pairs under a limited validation budget, report them with evidence, optionally mitigate | Tool loop | Built-in DC power flow | `validated_top20_recall` (higher is better) |
| [`powerflow_restoration`](benchmarks/steady/powerflow_restoration/) | **RestoreBench.** Restore AC power-flow convergence on IEEE 118-bus and PEGASE 89-bus snapshots within ten reactive-control maneuvers | Agent harness or standalone scorer | pandapower | `success_rate` (higher is better) |

### Dynamic

| Benchmark | Task | Interface | Simulator | Primary metric |
|---|---|---|---|---|
| [`model_quality_review`](benchmarks/dynamic/model_quality_review/) | Repair a WECC solar PV dynamic model so it passes the DMView test suite, changing only four REECAU1 gains within five suite runs | Agent harness | PSS/E 36.2 + DMView 3.4 (**licensed**) | `n_pass` out of 8 tests (higher is better) |
| [`fault_severity_prediction`](benchmarks/dynamic/fault_severity_prediction/) | Predict the severity of an unseen short-circuit fault on the IEEE 39-bus system from a memory of simulated faults, then check it against an RMS simulation | MCP server | DIgSILENT PowerFactory (**licensed**, only for new simulations) | Absolute error on the severity score (lower is better) |
| [`bess_controller_tuning`](benchmarks/dynamic/bess_controller_tuning/) | **TuneBench.** Tune a BESS controller so its simulated response matches reference trajectories, within 15 simulations | MCP server | ANDES | RMSE against the target (lower is better) |
| [`der_incident_triage`](benchmarks/dynamic/der_incident_triage/) | Identify and correctly classify DER telemetry anomalies (binary dropout, thermal divergence, PR CUSUM) via the `odse-mcp` `DetectAnomalies` tool, under a fixed validation budget | MCP server | `PhysicalHeuristicDetector` (`odse`) | `triage_f1` (higher is better) |

The benchmarks differ in task, tools and scoring, so their scores are not comparable with each other. Compare agents within one benchmark, using that benchmark's `task_id`.

Print the catalog from the metadata files:

```bash
python tools/validate_benchmarks.py --list
```

### Earlier names

Benchmarks were previously numbered by level. The numbers did not express a common difficulty scale, so they were replaced by task names.

| Earlier name and path | Current path |
|---|---|
| Steady Level 1, `benchmarks/steady/level_1` | `benchmarks/steady/n1_mitigation` |
| Steady Level 2, `benchmarks/steady/level_2` | `benchmarks/steady/n2_contingency_search` |
| Steady Level 3, `benchmarks/steady/level_3` | `benchmarks/steady/powerflow_restoration` |
| Dynamic Level 1, `benchmarks/dynamic/level1` | `benchmarks/dynamic/model_quality_review` |
| Dynamic Level 2, `benchmarks/dynamic/level2` | `benchmarks/dynamic/fault_severity_prediction` |
| Dynamic Level 3, `benchmarks/dynamic/level3` | `benchmarks/dynamic/bess_controller_tuning` |

The shared root package `poweragentbench/` and the root `scripts/` and `tests/` folders moved into the two benchmarks that used them, `n1_mitigation` and `n2_contingency_search`.

## Repository structure

```text
PowerAgentBench/
├── AGENTS.md                        # Benchmark design standard: the format every benchmark follows
├── CONTRIBUTING.md                  # How to contribute and open a pull request
├── cases/                           # Shared network case library
│   ├── case39/                      # IEEE 39-bus: PyPSA, MATPOWER and PandaPower formats
│   └── solar_wecc/psse/             # WECC solar PV dynamic case (PSS/E .sav and .dyr)
├── benchmarks/
│   ├── _template/                   # Copy this folder to start a new benchmark
│   ├── steady/
│   │   ├── n1_mitigation/
│   │   ├── n2_contingency_search/
│   │   └── powerflow_restoration/
│   └── dynamic/
│       ├── model_quality_review/
│       ├── fault_severity_prediction/
│       └── bess_controller_tuning/
├── tools/
│   └── validate_benchmarks.py       # Checks every benchmark folder against AGENTS.md
└── .github/workflows/benchmarks.yml # Structure check plus one test job per benchmark
```

Every benchmark folder contains the same core files:

```text
benchmarks/<category>/<benchmark_name>/
├── README.md                # Specification, starting with a standard summary table
├── benchmark.json           # Metadata, scoring summary, environment and test commands
├── actionspace.json         # What the agent may do or submit, with limits
├── actioncost.json          # Action costs and budget
├── solution_template.json   # The submission format
├── baseline_summary.json    # Reference scores
├── pyproject.toml           # or requirements.txt: the benchmark's own environment
└── tests/                   # Offline tests
```

## Quick start

There is no root package. Pick a benchmark, change into its folder and follow its README. Each benchmark installs into its own environment.

### N-1 audit and mitigation

```bash
cd benchmarks/steady/n1_mitigation
python -m pip install -e .[dev]

# Score a solution
python scripts/evaluate_solution.py --solution solution_template.json
```

### Agentic N-2 contingency search

```bash
cd benchmarks/steady/n2_contingency_search
python -m pip install -e .[dev]

# Run the scripted baselines on deterministic variants of the IEEE 39-bus case
python scripts/run_steady_n2_baselines.py --case-source case39 --cases 8 --budget 80 --report-k 20
```

LLM runs with Ollama or OpenAI models, model configuration, metrics and result files are described in the [benchmark README](benchmarks/steady/n2_contingency_search/README.md).

### RestoreBench

```bash
cd benchmarks/steady/powerflow_restoration
uv sync

# Verify the frozen corpora without any LLM credential
uv run restorebench-verify --dataset-dir dataset/pegase89

# Score a maneuver attempt produced by any model
uv run restorebench-score attempt.json
```

### Dynamic benchmarks

`model_quality_review` needs PSS/E 36.2 and DMView 3.4. `fault_severity_prediction` needs DIgSILENT PowerFactory to run new simulations; its KPI analysis and scoring run in plain Python. `bess_controller_tuning` runs on open-source ANDES. See each benchmark's README for setup.

## Case formats

The IEEE 39-bus stressed scenario is provided in three formats so that agents and solvers are not tied to a single tool:

- **PyPSA** (`cases/case39/pypsa/case39.nc`): primary format, read by `n1_mitigation` and `n2_contingency_search`.
- **PandaPower** (`cases/case39/pandapower/case39.json`): for PandaPower-based tools.
- **MATPOWER** (`cases/case39/matpower/case39.m`): for MATPOWER or MATPOWER-compatible solvers.

Rebuild or re-export the case with the scripts in `benchmarks/steady/n1_mitigation/scripts/`.

## Adding a benchmark

1. Read [AGENTS.md](AGENTS.md). It defines the folder layout, the required files and the design rules.
2. Copy `benchmarks/_template/` to `benchmarks/<category>/<benchmark_name>/` and fill it in.
3. Add a row to the catalog table above.
4. Run the structure check and your benchmark's tests:

   ```bash
   python tools/validate_benchmarks.py
   ```

5. Open a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md).

CI builds its test matrix from each benchmark's `benchmark.json`, so a new benchmark gets a CI job without any workflow changes.

## Development notes

- Keep hidden oracle quantities, private endpoint URLs and API keys outside the public repository. Local `.env` files are ignored by Git.
- Rotate any API key that is accidentally shared or committed.
- Regenerate results after modifying prompts, adapters, scoring rules or case-generation settings.
- Passing a benchmark's offline tests does not establish that full benchmark simulations were run.
