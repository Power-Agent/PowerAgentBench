## Purpose

<!-- What problem does this solve, and who will use the change? Link a related issue or discussion if one exists. For new tooling or infrastructure, describe the concrete workflow and why existing functionality is insufficient. -->

## Changes and scope

<!-- Summarize the changes and name the affected benchmark folder(s) or shared components (cases/, tools/, CI). Explain how new functionality is used through an existing execution path or a documented manual workflow. -->

## Validation

<!-- Report evidence from the revision being reviewed. For documentation-only changes, explain why tests were not run. Do not report unit tests as full benchmark simulation results. -->

- Tested revision and Python version:
- Commands executed and results:
- CI run and status:
- Validation not performed and reason:

## Benchmark and compatibility impact

<!-- State "None" with a brief explanation when applicable. Otherwise describe changes to scoring, accepted inputs, output fields, dependencies, reproducibility, or comparisons with previous results. Identify affected documentation and any regenerated reference outputs. -->

## Review checklist

<!-- Check only items that have been verified. Explain any item that does not apply. -->

- [ ] The change addresses a concrete problem and excludes unrelated work.
- [ ] Relevant tests cover the changed behavior, and CI includes them or manual-validation limits are explained.
- [ ] Documentation and commands match the implementation.
- [ ] Public/hidden data boundaries are preserved, and no secrets or licensed simulator data are included.
- [ ] The description and validation evidence reflect the current revision.

### New benchmark only

<!-- Delete this section if the pull request does not add a benchmark. The format is defined in AGENTS.md. -->

- [ ] The folder is `benchmarks/<category>/<benchmark_name>/`, named after the task, with no level number.
- [ ] All required files are present and `python tools/validate_benchmarks.py` passes.
- [ ] `benchmark.json` states the primary metric, its direction, the environment and the offline test command.
- [ ] The README starts with the benchmark summary table and says which parts need licensed software.
- [ ] `baseline_summary.json` contains the do-nothing baseline, and the command that produced the numbers.
- [ ] The benchmark is listed in the catalog table of the root `README.md`.
