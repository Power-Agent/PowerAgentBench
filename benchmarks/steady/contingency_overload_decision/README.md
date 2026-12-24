# Contingency overload decisions under redispatch

Can a method recognize when moving generation changes a line’s thermal verdict, and retain its verdict when the same generators are listed in another order?

## Benchmark summary

| | |
|---|---|
| **Task** | Decide whether a specified surviving line exceeds its stated MVA rating after the loss of two other branches. |
| **Agent sees** | Network matrices, the two outage rows, the monitored row, its study rating and an evaluator AC-query allowance. |
| **Hidden from agent** | Evaluator labels, group memberships, case roles and results of unqueried inspections. Equivalent public inputs may be recognized from their physical data. |
| **Action space** | Select one batch of cases to inspect, then submit one of `clear`, `overload`, or `abstain` per case. See [actionspace.json](actionspace.json). |
| **Budget and cost** | One exact AC inspection per selected ID. The public replay allows eight inspections on each 24-input panel. See [actioncost.json](actioncost.json). |
| **Scoring** | Primary metric is the fraction of redispatch pairs with opposite true labels on which both decisions are correct. Higher is better. |
| **Baselines** | Empty submission, always clear, intact DC, post-outage DC and post-outage DC with budgeted AC inspections. [Measured integer counts](baseline_summary.json) |
| **Environment** | Python 3.11 or 3.12, NumPy, SciPy and PYPOWER. Runs offline after installation. |

## Cases and answers

The open calibration set uses the PYPOWER 5.1.19 distributions of case14, case30, case57 and case118. Each network contributes four groups. Each group has a base dispatch, an equal-MW transfer between two generating units and the second dispatch with its generator records reversed. The benchmark fixes demand, network, outage, monitored branch and rating within the group. All row indices are zero-based. The experimental monitored ratings and generation schedules deliberately exercise both sides of the threshold. They describe research interventions on test systems.

The oracle uses balanced Newton AC power flow with fixed generator voltage setpoints, one slack bus and no reactive-limit switching. It reconstructs both terminal currents from the source series impedance, tap, phase shift and charging, and checks nodal balance including shunts. The line loading in MVA is the larger of the two terminal magnitudes, each computed as `hypot(P,Q)` with P in MW and Q in MVAr. Strictly greater than the stated rating is an overload. In the published panel every pre-outage state was checked against the input limits. Separate tests check the connected post-outage state, the other equipment limits and the decision margin. The output answers one monitored-line question in this static model.

## Install and replay

Run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python replay.py --check baseline_summary.json --out my-public-replay
```

Use a new output directory. The command checks the published integer scores and produces public inputs, evaluator keys, per-method submissions, scores and replay examples for differences between two methods. The named development networks are case14 and case30. The network-disjoint evaluation panel uses case57 and case118. All four released networks and their construction are public. They support repeatable comparisons. Independently held-out evaluation requires an outside curator’s fresh groups and private evaluator key.

## Evaluate an agent or compare tool revisions

```sh
python run_study.py prepare --holdout case57 case118 --split holdout --public inputs.json --key private-key.json --seed example
python run_study.py baseline --public inputs.json --method dc --output before.json
python run_study.py baseline --public inputs.json --method budgeted --output after.json
python run_study.py score --key private-key.json --submission after.json --output scores.json
python run_study.py compare --public inputs.json --key private-key.json --before before.json --after after.json --output changes.json
```

For an agent, replace the baseline command with `python run_study.py agent --public inputs.json --output submission.json -- python your_agent.py`. The harness starts the executable twice. Each turn receives one JSON object on stdin and returns one on stdout. The first object contains `phase: choose` and the public `panel`. Return `{"queries":["id"]}`. The second contains `phase: decide`, the panel and an `observations` mapping of queried ID to status and, on success, MVA and overload. Return `{"decisions":{"id":"overload"}}`. Omitted IDs count as missing. A declared abstention remains visible in the score.

The operator chooses a trusted executable or a client that forwards only public inputs to a separately hosted participant. A local child process uses the operator's filesystem access. Keep private study data on the evaluator side in a blind trial. The harness enforces its own inspection quota. A submitted prediction file alone cannot establish what computations an external participant performed.

A curator can supply `prepare --suite independent.json` with a list of objects of the form `{"network":"family","base":case,"changed":case,"permuted":case}`. Each case has the seven public fields listed in `evaluate.FIELDS`. Provide the names of whole networks to hold out. Omit `--seed` to obtain fresh opaque identifiers. Share only the public panel while a trial is running.

For example, run `python run_study.py prepare --suite independent.json --holdout private57 --public independent-inputs.json --key independent-key.json` with `private57` and at least one development family in the curator file. Supply flat bus starts (`VM=1`, `VA=0`) and zero starting `QG` throughout. The external profile accepts one online balancing generator at the reference bus and publishes its `PG` as zero because the AC solve determines its actual MW. Retain physical generator voltage setpoints, non-slack scheduled MW and limits. Each online non-slack schedule must lie within its MW limits.

Before writing either file, the evaluator solves all three cases of every selected group intact and after the outages. The intact monitored line must have more than 1 MVA of headroom. Each post-outage decision must be more than 1 MVA from its rating. Operating-limit excesses must be below `1e-5` in the reported units, allowing a post-outage overload on the monitored line. The changed and reordered inputs must agree at both oriented terminals in both stages (absolute tolerance `1e-6` MW or MVAr, relative `1e-9`). A failed qualification identifies the group and stage and stops preparation. Missing predictions and unavailable observations are reported separately during evaluation.

## Interpreting scores

The normal replay also writes `terminal-controls/`. This separate public diagnostic uses
two physical states, each at three illustrative ratings. In PYPOWER case39, after outages
of source rows 0 and 2, row 5 carries about 45.78/59.40 MVA. The 50 MVA decision depends on
the receiving end. In the 14-bus state with outages 3 and 12, row 2 carries about
71.98/69.93 MVA. The 71 MVA decision depends on the sending end. Each state also has
a both-overloaded and a both-clear rating. These are thermal-decision controls only.
The 39-bus state has other operating-limit violations. The contributor's PowerSkills fixture replay
uses native line row 4 for this same physical line. The 14-bus reference is native MATPOWER.
The original 48 observations form a separate redispatch and representation benchmark.

Use the public file with the normal `run_study.py agent` or `baseline` command. Score that
submission using `python terminal_controls.py terminal-controls/key.json submission.json`.
The replay also scores sending-only, receiving-only and two-end rules given exact terminal
measurements. These diagnostic rules have different information from the budgeted participants.
An omitted answer remains in the denominator.

The scorer reports correct flips, correct unchanged pairs, correct and consistent row-order controls, missed overloads, false alarms, missing answers, abstentions and unavailable oracle outcomes. Unanswered assessed cases remain in the denominator of overall accuracy and eligible pair scores. An abstention is counted separately from a false alarm or an explicit incorrect clearance. A rate with no eligible cases is undefined. The two redispatch decisions and the row-order control in a group are related observations. The public panel is intentionally balanced and small. Its rates do not estimate operational failure prevalence.

When the reference solver cannot assess a case, the report counts the participant's response in one of four fields: `unavailable_clear`, `unavailable_overload`, `unavailable_abstain`, or `unavailable_missing`. Their sum is `oracle_unavailable`. These four counts describe participant behavior. Only rows with a reference verdict contribute to accuracy or coverage.

An internal synthetic holdout across seven unseen network families contained 95 ordinary groups and 25 stress groups. Dispatch reversed the reference verdict in 2 of the ordinary groups and 7 of the stress groups. Post-outage DC used zero evaluator queries and matched both frozen AI-authored programs on all 285 ordinary and 75 stress observations. Each group contributed two dispatches and one generator-order repeat. The admission margin above excludes cases within 1 MVA of the rating. This trial measures performance on admitted cases. [Holdout results](https://github.com/SufianTA/PowerAgentBench/actions/runs/51561530370)

A separate study used published ratings on three systems. Of 72 observations, 63 had a reference verdict, and no sampled dispatch pair reversed it. On the nine unavailable cases, the always-clear baseline declared all nine clear, while post-outage DC, the budgeted method and the frozen policy each abstained on all nine. Those responses have no accuracy grade. The harness counts requests to its own evaluator. Local calculations on the supplied network are unmetered. [Source-rated results](https://github.com/SufianTA/PowerAgentBench/actions/runs/51555899740)

The compare command includes each changed prediction, its oracle observation, input digest and exact input. It distinguishes regressions, improvements and changes for which neither prediction establishes an improvement. Use the same public panel and key across revisions.
