# nano-rlm as an eval harness

This runs nano-rlm as a
[verifiers v1](https://docs.primeintellect.ai/verifiers/v1/overview) harness, installed
from a git commit, on three tasksets from prime-envs:

- [OpenThoughts TBLite](https://github.com/PrimeIntellect-ai/prime-envs/tree/main/environments/terminal/openthoughts_tblite):
  100 terminal tasks, each in its own prebuilt container and scored by the task's hidden
  pass/fail verifier.
- [SWE-bench Pro V2](https://github.com/PrimeIntellect-ai/prime-envs/tree/main/environments/swe/swebench_pro):
  harder, long-context repository work. See "SWE-bench Pro" below.
- [ScaleSWE](https://github.com/PrimeIntellect-ai/prime-envs/tree/main/environments/swe/scaleswe):
  17,202 issue-resolving tasks in Python repositories, used for training. See "ScaleSWE"
  below.

It is how nano-rlm changes get A/B-tested on real tasks: each arm is a config that pins a
nano-rlm commit and sets its policy, and `compare.py` pairs the arms by task.

## What's in the package

**`NanoRlmHarness`** installs nano-rlm from a git commit (`repo`, `version`) and runs it
over ACP.

- It sends two tables to nano-rlm unchanged: `policy` becomes runtime-v1 `policy`, and
  `harness` becomes runtime-v1 `harness`. nano-rlm validates both when the session starts.
- It records nano-rlm's session metrics on the trace, such as `num_compactions` and
  `num_harness_writes`.

The tasksets are prime-envs' own (`openthoughts-tblite`, `swebench-pro`, `scaleswe`).

This is its own uv project, not a dependency group of nano-rlm. The verifiers commit it
needs pins `mcp==2.2.0`, which conflicts with nano-rlm's `mcp<2`. On the host, nano-rlm
isn't installed at all; it's installed only inside each sandbox.

### In a trainer

The package itself depends only on verifiers. The tasksets, and the verifiers commit the
evals here use, are in the `dev` dependency group, so prime-rl can install the harness from
git and bring its own of both.

To train, set `training_mode = true` in the harness `policy` table: a compaction gets one
attempt, and an unusable summary or an empty reply stops the rollout with `format_violation`.
In edit mode, set the trainer's `seq_len` to about twice the context limit. A sample can run
past the limit by the length of the reply or summary that ends it. In the 32k runs below,
cutting samples at 32,768 tokens would have dropped 56% of the summary tokens, and at 65,536
under 1%.

## Setup

From this directory:

```bash
uv sync --python 3.12
export PRIME_API_KEY=...        # or run `prime login` once (see below)
```

The Prime key covers the sandboxes, the tunnel from the sandboxes back to your machine,
and the task model, which runs on Prime Inference (verifiers' default client). Instead of
exporting it, you can run `prime login` once. All three read `api_key` from
`~/.prime/config.json` when `PRIME_API_KEY` is unset, and an exported `PRIME_API_KEY` takes
precedence.

The configs pin `version` to a nano-rlm commit. The sandbox fetches that commit from
`repo` (your fork by default), so **it has to be pushed**. Bump it when nano-rlm changes;
installs are cached per commit.

## Run

```bash
uv run vf-run @ configs/smoke.toml --dry-run   # resolves the taskset, harness and tables
uv run vf-run @ configs/smoke.toml             # 3 TBLite tasks
uv run vf-run @ configs/tblite.toml            # all 100 TBLite tasks, 3 rollouts each
```

The configs use the `prime` runtime: TBLite's images are Prime platform images that local
Docker can't pull.

- **Model:** `model` picks the task model; override it with `-m <id>`.
- **Compaction:** `policy.summarize_at_tokens` (25k for TBLite) makes compaction happen
  within a task.
- **Harness scope:** only local harness stores are used. There's no `global_dir`, so
  nothing carries across tasks.

Output goes to `outputs/<taskset>--<model>--<harness>--<id>/` (`--run.name` renames
it), and `traces.jsonl` holds one episode per rollout. Runs stay local; nothing is
uploaded to the Prime platform. `vf-run` can't resume a run. To re-run tasks that failed,
name them in a new run, `--select.include.names '["<task>", ...]'`, and `cat` its
`traces.jsonl` onto the first one: `compare.py` leaves out the rollouts with errors.

Smoke check: rollouts finish and have a reward, and longer tasks show
`num_compactions` > 0.

## SWE-bench Pro

The `swe*.toml` configs run prime-envs' SWE-bench Pro V2 taskset. These use its 51-task
HARD-51 subset (`subset = "hard51"`); the `swe32k*.toml` ones use other tasks, at a 32k
limit. Those and the `hard32k*.toml` configs are described under "Context edits A/B":

- `configs/swe_smoke.toml`: 3 tasks
- `configs/swe.toml`: 5 tasks with 2 rollouts each (10 rollouts per run) to keep cost
  down. `shuffle = true` picks the 5 with verifiers' fixed seed, so every run gets the same
  5, none of them among the smoke run's 3 (the subset's first 3). Remove `limit` to run
  all 51.

```bash
uv run vf-run @ configs/swe_smoke.toml
uv run vf-run @ configs/swe.toml
```

- **Grading:** the V2 protocol runs the agent offline. The agent's changes to the
  repository are captured as a diff and replayed in a fresh box, where the upstream
  verifier runs. nano-rlm's install runs during setup, which stays online.
- **Compaction threshold:** the `swe*.toml` configs on HARD-51 compact at 80k tokens, not 25k like TBLite. At
  25k, a few source files filled the context. The agent then re-read them after every
  compaction until it ran out of its 1M-token budget: two of three smoke tasks never got
  past this.
- **Delegation guidance on:** the SWE configs set `delegation_prompt = true`. It adds
  guidance on when to spawn child agents, how to brief them, and how to collect and
  reconcile their results. Without it, no agent spawned a child in 811 TBLite rollouts or
  the SWE smoke runs. The TBLite configs leave it off.

Few HARD-51 tasks may pass outright. The taskset also records `required_tests_passed`, the
fraction of the task's required tests that pass. Compare it too, with
`python compare.py --metric=required_tests_passed ...`.

The traces record the captured diff in `info.model_patch`. Check in the smoke run that it
holds only the agent's changes to the repository: nano-rlm's own files live under `/tmp`.

## ScaleSWE

The `scaleswe32k*.toml` configs measure the model and settings an RL run would start from:
Inkling 2 Mini at low reasoning effort, `training_mode = true`, and a 32k limit. The
`*_edits.toml` ones add edit mode, compacting at the limit.

- `configs/scaleswe32k_gate.toml` and `scaleswe32k_gate_edits.toml`: 10 tasks drawn from the
  whole set, 2 rollouts each. Only a third of these rollouts reached the limit.
- `configs/scaleswe32k.toml` and `scaleswe32k_edits.toml`: 40 tasks, 2 rollouts each, drawn
  from the 6,184 tasks whose reference patch changes at least 100 lines, so that more of them
  reach it.

Both draws are random with a fixed seed. Look at how often tasks reach the limit, and how
often one rollout solves a task and the other doesn't: GRPO skips groups whose rollouts all
get the same reward.

Results at nano-rlm `1989514` (no errors in any run). They used verifiers `1863cfb` and
prime-envs `7cba756`, where ScaleSWE's system prompt also told the agent it could look up
documentation online. Don't compare them with runs on the versions pinned now:

| | Gate: 10 tasks x 2 | | Main: 40 tasks x 2 | |
|---|---|---|---|---|
| | compaction | edits | compaction | edits |
| Solved | 13 of 20 | 11 of 20 | 21 of 80 | 28 of 80 |
| Cost per rollout | $0.007 | $0.009 | $0.018 | $0.018 |
| Rollouts that reached 32k | 7 | 6 | 52 | 29 |
| Compactions | 15 | 8 | 182 | 86 |
| Edits (rejected) | - | 15 (0) | - | 171 (1) |
| Tasks with one solved, one failed | 1 of 10 | 1 of 10 | 3 of 40 | 2 of 40 |

- **Reward:** on the main tasks edits solve more, by 0.09 (95% interval +0.01 to +0.18), at
  the same cost. Treat it as a lead, not a result: it rests on 7 tasks that differ, the gate
  pointed the other way, and on the 28 tasks where compaction reached the limit the interval
  includes zero (+0.05, -0.02 to +0.16).
- **Few tasks can teach anything.** Over all four rollouts, 24 of the 40 tasks were never
  solved and 9 always were. At a group size of 8, about a quarter of groups would mix solved
  and failed rollouts (11% to 40%).
- **Many never-solved tasks can't be solved from the prompt.** In all 8 of the 24 that were
  read, the hidden tests need something the prompt doesn't state, such as an exact error
  message, a renamed function or a module name. Screen for this before training.

### Screening tasks

Many ScaleSWE tasks can't be solved from their issue: the hidden tests need an exact message
or name that only the fix's author would know, or a data file that isn't there when the tests
run (the grader deletes new files under `tests/`). `screen_scaleswe.py` has a model read each
task's issue, tests and reference fix, and flags these:

```bash
uv run python screen_scaleswe.py verdicts.jsonl --min-lines 100 --limit 200
```

It costs about $0.0017 per task. Checked against the 50 tasks above, four rollouts each:

| | Tuning half | Held-out half |
|---|---|---|
| Never-solved tasks flagged | 13 of 13 | 13 of 14 |
| Solved tasks wrongly flagged | 0 of 11 | 1 of 12 |

Of the 40 main tasks it keeps 15: 6 with both solved and failed rollouts, 9 always solved, and
7 that reach the 32k limit with compaction. So it removes tasks nobody can pass, but not ones
that are too easy.

On fresh tasks, it called 115 of 200 fair. `configs/scaleswe32k_screened_edits.toml` runs 40 of
those in edit mode, 4 rollouts each ($0.011 per rollout, no errors), on the same older versions
as the results above:

| Of 40 tasks | Unscreened (2 rollouts in each arm) | Screened (4 in edit mode) |
|---|---|---|
| Never solved | 24 | 10 |
| Some rollouts solved | 7 | 9 |
| Always solved | 9 | 21 |

- **Screening isn't enough to pick training tasks.** Only 9 of 40 can teach GRPO anything at
  4 rollouts. An estimated third would at a group size of 8 (17% to 50%).
- **Nothing cheap predicts the useful ones.** Over the 55 fair tasks with results, fix size,
  files changed, issue length and test count barely separate them (AUC 0.49 to 0.62). It takes
  rollouts of the model being trained.
- **It misses some unfair tasks.** Of 6 never-solved ones read, 3 still have tests that
  contradict the issue or the repository's own conventions.

## Context edits A/B

Compares nano-rlm's two ways of handling a full context on the same commit: `compaction`
(today's default) and edit mode, where the agent manages its own context with
`rlm.context` ([Edit mode](../../docs/context.md#edit-mode)). Each `*_edits.toml` config
matches its compaction config apart from the policy (`compaction = false`,
`context_edits = true`, the same limit).

| step | configs | what it checks |
|---|---|---|
| Smoke | `smoke.toml`, `smoke_edits.toml` | No new error types; under 20% of `rlm.context.save` calls rejected (`num_context_edits_rejected`); at least half the edit-mode rollouts that pass 75% of the limit make an accepted edit |
| Pilot | `pilot_25k.toml`, `pilot_16k.toml` (compaction only, 30 tasks x 3) | Rollout noise, how often the context reaches the threshold, and whether 16k already breaks the baseline. It sets the margin and task count for the full run |
| Pilot, edits | `pilot_16k_edits.toml` (the same 30 tasks x 3 in edit mode) | An early paired read against `pilot_16k.toml`, and edit-mode failure modes, before the full run |
| Full | `tblite.toml` vs `tblite_edits.toml` (or a 16k pair if the pilot says so); `swe.toml` vs `swe_edits.toml` | Reward and cost |
| Tight limit | `swe32k_gate.toml` vs `swe32k_gate_edits.toml` (20 tasks x 2), then `swe32k.toml` vs `swe32k_edits.toml` (80 more x 2) | Reward and cost at 32k, on SWE-bench Pro tasks outside HARD-51 |
| Fallback | `hard32k.toml` vs `hard32k_edits.toml` vs `hard32k_edits_compact.toml` (HARD-51 x 2) | What edit mode should do when the context fills up anyway: roll back or compact |

The tight condition is 16k, not lower, because about 7k tokens of every request are fixed:
the system prompt alone is about 24k characters. At 12k, edit-mode agents had 3-5k
tokens to work in and still sat at about 9k after dropping everything but the task.

If the smoke run fails its checks, iterate on the `context_edits` prompt text (a
`prompt_overrides` entry, or the source) and run it again; after two failed iterations,
stop and report rather than run the full comparison.

Read the full run with `compare.py`, overall and on the tasks under pressure:

```bash
uv run python compare.py compaction=outputs/<run>/traces.jsonl edits=outputs/<run>/traces.jsonl
uv run python compare.py --pressured-by=compaction compaction=... edits=...
uv run python compare.py --metric=cost compaction=... edits=...
```

- **Pressured subset.** `--pressured-by=compaction` keeps the tasks where a compaction-arm
  rollout compacted. Most TBLite tasks never reach 25k, and on those the arms only differ
  in the prompt, so an overall difference is diluted.
- **Stops.** `compaction_failed` in the edits arm means the agent freed no room after its
  rollbacks. If edit mode loses mainly that way, improve the prompt and reminders before
  drawing conclusions.
- **Budget.** Both arms share `max_total_tokens`. An early edit re-bills the rest of the
  context, so compare `max_total_tokens` stops too.
- **SWE.** Its reward is near ceiling at 5 x 2; read it for cost and failure modes only.
- **32k tasks.** The two `swe32k` pairs hold 100 tasks: a seeded random draw, spread over
  the repositories, from the 258 tasks outside HARD-51 whose reference patch changes at
  least 100 lines. Continue past the gate only if at most a quarter of rollouts in either
  arm stop on `max_total_tokens`, there are no new error types, and under 20% of saves are
  rejected. Decide without looking at reward; then the gate's rollouts count too, and
  `cat` joins an arm's two `traces.jsonl` files for `compare.py`.

- **Fallback arms.** `hard32k_edits.toml` rolls back at the limit (`compaction = false`)
  and `hard32k_edits_compact.toml` compacts there (`compaction = true`). Run the first 10
  tasks of the new arm as a gate, `vf-run @ configs/hard32k_edits_compact.toml -n 10 -s True`,
  and continue under the same rules as the 32k gate: `-s True --select.skip 10` runs the
  other 41. In that arm `num_compactions` counts
  the times the agent did not free room in time, so read it beside `num_context_edits`: a
  softer landing may make agents edit less. With 51 tasks, expect to see only reward
  differences of about 8 points or more.

The edit-mode arms also report `num_context_edits`, `num_context_rollbacks` and
`context_edit_tokens_removed` per arm in `compare.py`'s last table.

### Results

Edit mode minus compaction with `inkling-2-small-flex`, 2 rollouts per task, with 95%
intervals:

| condition | reward | cost per rollout | `max_total_tokens` stops (compaction / edits) |
|---|---|---|---|
| HARD-51, 80k limit | -0.02 (-0.11 to +0.06) | -$0.014 (-$0.022 to -$0.006) | 3 / 1 of 102 |
| 100 tasks outside HARD-51, 32k limit | -0.015 (-0.045 to +0.020) | -$0.001 (-$0.005 to +$0.003) | 6 / 4 of 200 |

- Reward is a tie in both. Edit mode is cheaper at 80k, but not at 32k.
- The 32k tasks are too easy to show a reward gain: compaction solves 93% of rollouts.
- The edit-mode prompt was written after studying rollouts on HARD-51. The 32k tasks were
  new to it.
- Both comparisons ran with `tool_choice="none"` on compaction's summary request (up to
  `b0f2ebc`). Prime Inference then renders the prompt without its tool block, so none of
  the 873 summary calls hit the prompt cache, which added about $0.007 to each compaction
  rollout. Had they hit it, edit mode minus compaction would be about -$0.007 (-$0.014 to
  +$0.001) at 80k and +$0.006 (+$0.002 to +$0.011) at 32k. These are estimates from the
  traces, not a new run. The `hard32k*.toml` configs pin a commit with this fixed.

#### What edit mode does at the limit

The `hard32k*.toml` configs: HARD-51 at a 32k limit, 51 tasks x 2, so 102 rollouts per arm,
with `inkling-2-small-flex` and the summary cache fix:

| | compaction | edits, roll back | edits, compact |
|---|---|---|---|
| Solved | 77 | 73 | 75 |
| Cost per rollout | $0.087 | $0.099 | $0.070 |
| `max_total_tokens` stops | 5 | 15 | 3 |
| Compactions or rollbacks per rollout | 6.9 | 4.5 | 2.6 |
| Accepted edits per rollout | - | 12.4 | 5.8 |

Paired by task, with 95% intervals:

| difference | reward | cost per rollout |
|---|---|---|
| edits, compact - compaction | -0.02 (-0.09 to +0.05) | -$0.017 (-$0.024 to -$0.011) |
| edits, compact - edits, roll back | +0.02 (-0.08 to +0.12) | -$0.029 (-$0.039 to -$0.020) |
| edits, roll back - compaction | -0.04 (-0.15 to +0.07) | +$0.012 (+$0.003 to +$0.021) |

- **In edit mode, prefer compacting at the limit** (`compaction = true`, the default). It is
  the cheapest arm, below compaction alone on 42 of 51 tasks. More than half of that saving
  is fewer summaries; the rest is shorter runs.
- Rolling back costs more than compaction alone and runs out of token budget most often.
- Reward doesn't separate the arms. Compacting in edit mode could still be up to 9 points
  worse than compaction alone, or 5 better.
- This is one model at one limit, on the tasks whose rollouts shaped the edit-mode prompt.

## Comparing runs

Run the same tasks under each arm, then compare pass rates per task (paired by task), not
only in aggregate. Tasks differ far more from one another than the arms are likely to.
`compare.py` does this:

```bash
uv run python compare.py a=outputs/<run>/traces.jsonl b=outputs/<run>/traces.jsonl
```

It leaves out rollouts that errored, such as provider failures, and pairs the tasks scored
in every arm. It reports each pairwise difference in mean reward, with a 95% interval
bootstrapped over tasks, then the compaction and harness-write totals per arm.

For cost, it reports dollars per rollout and the share of input tokens read from the
provider's prompt cache. The dollars are the billed cost of the task model's calls.
`--metric=cost` compares that cost per task, the way it compares reward. Don't compare
arms by verifiers' `num_total_tokens`. It counts each distinct input token once, so it
leaves out the conversation's repeated, cached re-reads, which make up most of a rollout's
bill.

Every config uses `thinkingmachines/inkling-2-small-flex`. Runs before it used
`deepseek/deepseek-v4.1-flash`, which Prime Inference has since retired, so don't compare
results across the switch, and read the figures above as from that model.

A task model must answer compaction's summary request with text. The request allows tool
calls, so that it hits the prompt cache, and a reply that calls a tool is resampled up to
`max_compaction_attempts` times. A model that often calls tools there can run out of
attempts: in an earlier run with `deepseek/deepseek-v4-flash`, 184 of 610 of those calls
came back as tool calls, and 9 of 100 rollouts stopped with `compaction_failed`. Check
that stop when switching models.
