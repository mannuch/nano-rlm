"""Compare vf-eval runs of the same taskset, paired by task.

    python compare.py a=outputs/<run>/traces.jsonl b=outputs/<run>/traces.jsonl
    python compare.py --metric=required_tests_passed a=... b=...
    python compare.py --metric=cost a=... b=...
    python compare.py --pressured-by=a a=... b=...

Rollouts whose trace carries an error (provider failures, for example) are left out;
tasks are paired over those with a scored rollout in every arm. Differences are per-task
means of the reward, of a numeric trace metric with `--metric`, or of the rollout's cost
in dollars with `--metric=cost`, with 95% intervals bootstrapped over tasks.

`--pressured-by=<arm>` compares only the tasks where a rollout of that arm reached its
context threshold (it compacted or rolled back), the tasks context management can
affect. Name a baseline arm, so the subset isn't chosen by the treatment.

Cost is what the provider billed for the task model's calls (each call's `usage.cost`,
cached reads at their discount). Verifiers' `num_total_tokens` counts each distinct
input token once, so it leaves out the repeated, cached re-reads of the conversation
that make up most of a rollout's bill.
"""

import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict

SESSION_METRICS = (
    "num_compactions",
    "num_context_edits",
    "num_context_edits_rejected",
    "num_context_rollbacks",
    "context_edit_tokens_removed",
    "num_harness_writes",
    "num_harness_writes_global",
)
PRESSURE_METRICS = ("num_compactions", "num_context_rollbacks")
"""A rollout whose context reached the threshold did one of these at least once."""
"""nano-rlm session metrics totalled per arm."""


def load(path: str, metric: str) -> list[dict]:
    rows = []
    for line in open(path):
        episode = json.loads(line)
        trace = episode["traces"][0]
        errors = trace.get("errors") or []
        metrics = trace.get("metrics") or {}
        reward = (trace.get("rewards") or {}).get("solved", {}).get("score")
        usage = [
            call["usage"] for call in trace.get("calls") or [] if call.get("usage")
        ]
        model_cost = sum(u.get("cost") or 0 for u in usage)
        values = {"reward": reward, "cost": model_cost}
        rows.append(
            {
                "task": episode["task"]["data"]["name"],
                "error": errors[0].get("type") if errors else None,
                "value": values[metric] if metric in values else metrics.get(metric),
                "stop": trace.get("stop_condition"),
                "model_cost": model_cost,
                "input": sum(
                    u.get("prompt_tokens", 0) + u.get("cached_input_tokens", 0)
                    for u in usage
                ),
                "cached": sum(u.get("cached_input_tokens", 0) for u in usage),
                "metrics": metrics,
            }
        )
    return rows


def bootstrap(diffs: list[float], n: int = 10_000) -> tuple[float, float, float]:
    rng = random.Random(0)
    means = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return st.mean(diffs), means[int(0.025 * n)], means[int(0.975 * n)]


def main(args: list[str]) -> None:
    metric = "reward"
    pressured_by = None
    paths = {}
    for arg in args:
        key, value = arg.split("=", 1)
        if key == "--metric":
            metric = value
        elif key == "--pressured-by":
            pressured_by = value
        else:
            paths[key] = value
    arms = {name: load(path, metric) for name, path in paths.items()}
    scored = {
        name: [r for r in rows if not r["error"] and r["value"] is not None]
        for name, rows in arms.items()
    }

    print(
        "| arm | rollouts | scored | errors | stops | $/rollout "
        "| input tokens/rollout | cached |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name, rows in arms.items():
        errors = Counter(r["error"] for r in rows if r["error"])
        stops = Counter(r["stop"] for r in rows)
        ok = scored[name] or [{"model_cost": 0, "input": 0, "cached": 0}]
        model = st.mean(r["model_cost"] for r in ok)
        cached = sum(r["cached"] for r in ok) / max(1, sum(r["input"] for r in ok))
        print(
            f"| {name} | {len(rows)} | {len(scored[name])} | {dict(errors) or '-'} "
            f"| {dict(stops)} | {model:.4f} "
            f"| {st.mean(r['input'] for r in ok):,.0f} | {cached:.0%} |"
        )

    per_task = {name: defaultdict(list) for name in arms}
    for name, rows in scored.items():
        for r in rows:
            per_task[name][r["task"]].append(r["value"])
    tasks = sorted(set.intersection(*(set(t) for t in per_task.values())))
    subset = ""
    if pressured_by is not None:
        pressured = {
            r["task"]
            for r in scored[pressured_by]
            if any(r["metrics"].get(k) for k in PRESSURE_METRICS)
        }
        tasks = [t for t in tasks if t in pressured]
        subset = f", where a rollout of {pressured_by} reached its context threshold"
    means = {name: {t: st.mean(per_task[name][t]) for t in tasks} for name in arms}
    print(f"\nPaired over {len(tasks)} tasks scored in every arm{subset}.\n")
    print(f"| arm | mean {metric} |")
    print("|---|---|")
    for name in arms:
        print(f"| {name} | {st.mean(means[name].values()):.4f} |")

    print("\n| comparison | difference | 95% interval | tasks higher / lower / same |")
    print("|---|---|---|---|")
    names = list(arms)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diffs = [means[b][t] - means[a][t] for t in tasks]
            mean, low, high = bootstrap(diffs)
            higher = sum(d > 0 for d in diffs)
            lower = sum(d < 0 for d in diffs)
            print(
                f"| {b} − {a} | {mean:+.4f} | {low:+.4f} to {high:+.4f} "
                f"| {higher} / {lower} / {len(diffs) - higher - lower} |"
            )

    print("\n| arm | " + " | ".join(SESSION_METRICS) + " |")
    print("|---|" + "---|" * len(SESSION_METRICS))
    for name, rows in scored.items():
        totals = [sum(r["metrics"].get(k) or 0 for r in rows) for k in SESSION_METRICS]
        print(f"| {name} | " + " | ".join(f"{int(v):,}" for v in totals) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
