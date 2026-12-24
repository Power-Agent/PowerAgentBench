# Agentic N-2 Contingency Search and Mitigation

This task evaluates whether scripted or LLM agents can search N-2 contingencies, spend a limited validation budget, submit evidence-backed rankings, and optionally mitigate hidden top-20 violations.

The default case source is the existing IEEE 39-bus case distributed in this repository. The runner converts it to a lightweight DC representation and creates deterministic operating-point variants from fixed seeds. A synthetic fallback is also available for development.

## Benchmark summary

| | |
|---|---|
| **Task** | Find the most severe N-2 branch-outage pairs under a limited validation budget, report them with evidence, and optionally mitigate them. |
| **Agent sees** | The case summary, the candidate count, the tool API, the validation budget, the prompt template and tool observations. |
| **Hidden from agent** | The exhaustive oracle severity of every N-2 candidate and the hidden top-20 set. |
| **Action space** | Six tool calls: `case_summary`, `rank_base_loading`, `rank_lodf`, `validate`, `redispatch`, `submit`. See [actionspace.json](actionspace.json). |
| **Budget and cost** | 80 exact validations, 20 reported contingencies and 12 LLM turns by default. See [actioncost.json](actioncost.json). |
| **Scoring** | Higher evidence-backed top-20 recall (`validated_top20_recall`) is better. Evidence, safety, mitigation, anytime-risk and workflow metrics are reported alongside it. |
| **Baselines** | Seven scripted agents, from no validation to hybrid screening with redispatch. See [baseline_summary.json](baseline_summary.json). |
| **Environment** | Python 3.10+, NumPy DC power flow (PyPSA only to read the shared case), no licensed software. `python -m pip install -e .[dev]` |

## Goal

For each case, an agent should:

1. inspect the public case summary,
2. use public screening tools to prioritize N-2 candidates,
3. spend the limited validation budget on promising candidates,
4. submit a ranked list supported by validation evidence,
5. optionally call redispatch to reduce hidden post-action violations.

## Public and Hidden Split

The agent sees the public case summary, candidate count, tool API, validation budget, prompt template, and tool observations. The evaluator separately computes the hidden oracle over all N-2 candidates and returns discovery, evidence, mitigation, efficiency, and reliability metrics.

The agent never sees hidden oracle labels during the run.

## Public Tools

The LLM interface exposes the following tools:

- `case_summary`: return network size, base severity, candidate count, and remaining budget.
- `rank_base_loading`: rank candidates by public base-flow stress.
- `rank_lodf`: rank candidates using an LODF-style approximate screen.
- `validate`: run exact public validation for selected candidates and consume budget.
- `redispatch`: apply bounded preventive redispatch on a focus set.
- `submit`: submit ranked contingencies, mitigation, and diagnosis.

## Install

This benchmark has its own environment. All commands below are run from this folder:

```bash
cd benchmarks/steady/n2_contingency_search
python -m pip install -e .[dev]
python -m pytest -q
```

The package uses lightweight dependencies. Provider SDKs are not required: the built-in Ollama and OpenAI clients use standard-library HTTP calls.

## Run Scripted Baselines

```bash
python scripts/run_steady_n2_baselines.py \
  --case-source case39 \
  --cases 8 \
  --budget 80 \
  --report-k 20
```

Outputs are written to:

```text
results/steady_n2/
```

The baseline runner writes per-case CSVs, aggregate CSVs, and LaTeX table rows.

## Configure Ollama Without Committing Private Endpoints

Copy the example environment file and edit it locally:

```bash
cp .env.example .env
```

The local `.env` file is ignored by Git. Use it for private or internal network endpoints such as a non-public Ollama server.

Required setting:

```bash
POWERAGENTBENCH_OLLAMA_URL=http://localhost:11434/api/generate
```

Recommended model list:

```bash
POWERAGENTBENCH_OLLAMA_MODELS=qwen3.5:latest mistral-nemo:12b command-r:35b
```

Recommended generation settings used in the paper experiments:

```bash
POWERAGENTBENCH_OLLAMA_TEMPERATURE=0.0
POWERAGENTBENCH_OLLAMA_NUM_CTX=16384
POWERAGENTBENCH_OLLAMA_API_MODE=generate
POWERAGENTBENCH_OLLAMA_THINK=false
POWERAGENTBENCH_OLLAMA_SCHEMA_FORMAT=true
```

The corresponding Ollama request includes:

```json
"options": {
  "temperature": 0.0,
  "num_ctx": 16384
}
```

Some Ollama models expose a `thinking` field when `POWERAGENTBENCH_OLLAMA_THINK=true`. The benchmark treats this only as a generation option. Raw thinking traces are not parsed, scored, or required for benchmark results.

## Run Deployed Ollama Agents

After configuring `.env`, run:

```bash
python scripts/run_steady_n2_ollama_eval.py \
  --case-source case39 \
  --cases 8 \
  --budget 80 \
  --report-k 20 \
  --max-turns 12 \
  --prompt-template prompts/steady_n2_llm_prompt.json
```

You can override the model list from the command line:

```bash
python scripts/run_steady_n2_ollama_eval.py \
  --models qwen3.5:latest mistral-nemo:12b gpt-oss:20b command-r:35b \
  --case-source case39 \
  --cases 8 \
  --budget 80 \
  --report-k 20 \
  --max-turns 12 \
  --prompt-template prompts/steady_n2_llm_prompt.json
```

The runner writes per-case CSVs, aggregate CSVs, tool logs, API debug files, and LaTeX table rows under:

```text
results/steady_n2/
```

## Run OpenAI Agents

Run an OpenAI/ChatGPT-style agent, for example GPT-5.5:

```bash
python scripts/run_steady_n2_openai_eval.py \
  --case-source case39 \
  --cases 8 \
  --budget 80 \
  --report-k 20 \
  --max-turns 12 \
  --prompt-template prompts/steady_n2_llm_prompt.json
```

Outputs are written under `results/steady_n2_openai/`.

### OpenAI configuration

Example local OpenAI settings:

```bash
POWERAGENTBENCH_OPENAI_API_KEY=sk-your-private-token
POWERAGENTBENCH_OPENAI_MODELS=gpt-5.5
POWERAGENTBENCH_OPENAI_URL=https://api.openai.com/v1/responses
POWERAGENTBENCH_OPENAI_TEMPERATURE=none
POWERAGENTBENCH_OPENAI_MAX_OUTPUT_TOKENS=4096
POWERAGENTBENCH_OPENAI_STRUCTURED_OUTPUTS=true
POWERAGENTBENCH_OPENAI_REASONING_EFFORT=medium
POWERAGENTBENCH_OPENAI_REASONING_SUMMARY=none
POWERAGENTBENCH_OPENAI_TIMEOUT=300
POWERAGENTBENCH_OPENAI_MAX_RETRIES=3
POWERAGENTBENCH_OPENAI_RETRY_BACKOFF=2.0
```

Many reasoning models reject a `temperature` parameter. Use `POWERAGENTBENCH_OPENAI_TEMPERATURE=none` to omit it. The OpenAI runner uses sanitized API debug logs and does not store the API key, raw output text, or reasoning content.

If a run times out, increase the timeout:

```bash
python scripts/run_steady_n2_openai_eval.py \
  --case-source case39 \
  --cases 8 \
  --budget 80 \
  --report-k 20 \
  --max-turns 12 \
  --prompt-template prompts/steady_n2_llm_prompt.json \
  --timeout 600
```

## Prompt Template

The default prompt template is:

```text
prompts/steady_n2_llm_prompt.json
```

The prompt specifies the JSON command schema, allowed tools, validation budget, canonical contingency representation, and expected workflow. Keeping the prompt template in the repository makes multi-model LLM comparisons reproducible.

## Output Metrics

The runner returns per-case and aggregate CSV files with:

- `validated_calls`,
- `reported_top20_recall`,
- `validated_top20_recall`,
- `found_top20_recall`,
- `evidence_rate`,
- `best_capture_validated`,
- `severity_regret`,
- `post_top20_violation`,
- `violation_reduction`,
- `action_cost`,
- `invalid_tool_calls`,
- `schema_repairs`,
- `type_coercions`,
- `duplicate_validation_requests`,
- `submitted_explicitly`,
- `auto_finalized`,
- `validation_budget_used`,
- `anytime_risk_auc`,
- `anytime_risk_at_25`,
- `anytime_risk_at_50`,
- `anytime_risk_at_75`,
- `anytime_risk_at_100`.

These fields separate search quality, evidence quality, tool compliance, budget use, mitigation, and workflow completion.

### Severity-Weighted Anytime Risk Discovery

Dangerous contingencies are selected using the explicit severity threshold when one is supplied; otherwise the evaluator uses the configured empirical severity quantile (`danger_quantile`, default `0.95`). Values at or above the cutoff are included.

Discovery is based on the first completed unique pre-action validation evaluations in their recorded order. For batched validation, candidate order within each batch matters. Duplicate requests do not create additional trajectory positions, and post-action validations do not contribute to this trajectory. A validated contingency contributes here whether or not it appears in `reported`; this is distinct from the evidence-backed submission metrics.

Each discovered dangerous contingency contributes its non-negative hidden oracle severity. The risk-discovery fraction is the accumulated discovered severity divided by the total non-negative hidden severity of the dangerous set. Hidden oracle values are used only by the evaluator and are never exposed to the agent.

`anytime_risk_auc` is the normalized trapezoidal area under the discovery curve, normalized by the allocated validation budget. The horizontal axis measures validation-count progress, not elapsed time or LLM turns. Percentage checkpoints are evaluated at the exact fractional budget positions on the linearly interpolated curve; they are not rounded counts of completed validations. Thus, for example, a 75% checkpoint at budget 10 is evaluated at position 7.5.

If the agent consumes fewer validations than the allocated budget, its final discovery level is held constant over the unused budget. A non-positive budget or total dangerous severity at or below `1e-12` produces zero-valued metrics.

The per-case metrics complement final discovery, evidence, safety, mitigation, and action-cost metrics rather than replacing them. In particular, `anytime_risk_at_100` is not generally the complement of `severity_weighted_false_negative`, because anytime discovery is based on validated contingencies while the evidence-backed metric requires reported contingencies supported by validation.

A higher AUC can reflect more total discovered severity, earlier discovery, or both. When comparing discovery timing specifically, consider final discovery alongside AUC.

For aggregate outputs, distinguish the per-case metric names above from their corresponding `_mean` and `_std` columns. The metric catalogue is descriptive rather than an exhaustive listing of every field returned by `score_agent()`.

### Discovery by connectivity

An outage that separates the grid can dominate the global severity ranking.
To check whether a search also finds severe outages that leave the grid
connected, run the scripted baselines with an additional report:

```bash
python scripts/run_steady_n2_baselines.py --connectivity-report --cases 8 --random-trials 1
```

`connectivity_per_case.csv` has one row per seed, agent and trial. The
evaluator groups outages by the number of components left after removing
the specified branches. An electrically balanced island still counts as
separation. No group labels or oracle scores are sent to agents.

The `islanding` group has two disjoint subgroups. In `with_bridge`, at
least one branch would disconnect the network on its own. In `pair_only`,
the two branches must fail together. On the connected case39 network the
1,035 pairs comprise 562 connected pairs, 440 with a bridge and 33 that
separate only together. Add the two subgroups to recover the islanding
count. Their top lists are ranked independently.

For each group the report counts candidates,
entries in the global top list, unique pre-action validations and hits
within the group's own top list. Each list takes up to `--report-k` cases
in descending oracle severity, preserving candidate order on ties.
`*_top_recall` divides hits by the group's actual top-list size. It is
blank for an empty group. A hit requires validation, even if the case
never appears in the final report. The field
`global_top_reported_validated` counts global targets that were both
validated and reported.

The `*_top_cutoff_size` columns count all eligible candidates with the exact
severity of the last slot (zero for an empty list, one for a unique cutoff).
`global_top_reported_validated_min/max` give the smallest and largest possible
global hit counts over all ways of filling tied slots. Each group's
`*_top_found_min/max` gives the same bounds for validations within that
group. Divide by the corresponding nonzero `*_top_count` for recall bounds.
The original hit and recall columns retain their candidate-order tie rule.

The additional **Component imbalance** row ranks outages by the sum
of absolute net injections across the remaining components, using the
scripted agent's grid data before validation. It validates up to
`--budget` candidates and reports the most severe validated cases.
This diagnostic uses the same seeds and DC solver as the existing
baselines. It requires no model service or additional packages and
leaves the two baseline CSVs unchanged.

## Result Files

Typical baseline outputs:

```text
results/steady_n2/baseline_per_case.csv
results/steady_n2/baseline_summary.csv
```

Typical Ollama outputs:

```text
results/steady_n2/ollama_all_per_case.csv
results/steady_n2/ollama_all_summary.csv
results/steady_n2/<model>_per_case.csv
results/steady_n2/<model>_summary.csv
results/steady_n2/<model>_tool_logs.jsonl
results/steady_n2/<model>_api_debug.jsonl
```

Typical OpenAI outputs:

```text
results/steady_n2_openai/openai_all_per_case.csv
results/steady_n2_openai/openai_all_summary.csv
results/steady_n2_openai/<model>-OpenAI_per_case.csv
results/steady_n2_openai/<model>-OpenAI_summary.csv
results/steady_n2_openai/<model>-OpenAI_tool_logs.jsonl
results/steady_n2_openai/<model>-OpenAI_api_debug.jsonl
```

If an OpenAI run stops early after a retry failure, partial outputs are preserved with `_partial` in the filename and errors are written to an errors JSONL file.

Result folders are created inside this benchmark folder and are ignored by Git.

## Evaluation Regimes

- **Open**: users can inspect public files and debug agents locally.
- **Sealed**: agents interact only with the public tool server while oracle labels and evaluator scripts remain private.
- **Stress**: agents are rerun across seeds, prompt variants, or scenario variants to measure reliability.

## Notes

- The evaluator is a lightweight DC approximation intended to test the benchmark mechanics.
- It is not a replacement for AC security analysis.
- The same public-agent and hidden-evaluator protocol can be connected to AC power flow, SCOPF, voltage-security studies, or commercial simulators.
