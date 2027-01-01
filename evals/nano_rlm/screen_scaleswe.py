"""Flag ScaleSWE tasks whose hidden tests need something the issue doesn't state.

    uv run python screen_scaleswe.py verdicts.jsonl --names names.txt
    uv run python screen_scaleswe.py verdicts.jsonl --min-lines 100 --limit 200

A judge model reads each task's issue, the tests that must pass and the reference fix, lists
what the tests need that only the fix's author would know, and estimates how likely a skilled
engineer is to pass. A task is fair if that chance is at least `FAIR`.

Verdicts are appended one JSON object per line, and tasks already in the file are skipped, so
an interrupted run can be repeated.
"""

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path
from string import Template

from datasets import load_dataset
from openai import AsyncOpenAI

MODEL = "deepseek/deepseek-v4.1-flash-1214"
FAIR = 50

PROMPT = Template("""\
You are checking whether a coding task is fair. An engineer gets the ISSUE and the repository as it was before the fix. They never see the TESTS or the REFERENCE FIX. Their work passes only if every listed test passes.

Decide whether a careful, skilled engineer could write a solution that passes, or whether the tests need something they could only guess.

For each thing the tests check, ask where an engineer would learn it:
- "issue": the issue states it, or it follows directly from what the issue asks for.
- "repo": it is existing behavior, an existing name, or a clear convention in the repository, or the plain result of any correct fix.
- "hidden": it is a specific choice that other correct solutions would make differently, and neither the issue nor the existing code settles it. Typical cases: the exact text of a new message; the name, module path, signature or attribute of something new or renamed; which internal function gets called and how; an exact format or value; a data file the fix changes; behavior the issue does not mention.

Lines the reference fix removes or leaves in place show what the repository already had. Lines it adds are the reference author's choices, which the engineer cannot see.

Before grading, the listed tests are put in place, but test data files from the reference fix are not, and any new file the engineer added under a tests directory is deleted. If a listed test reads a data file that only the reference fix adds, nobody can pass it: that is a hidden need with guess_chance 0. If it reads a data file that the reference fix changes, ask whether the old content would still work.

Judge only what the listed tests need. A choice in the reference fix that no listed test checks does not matter. If a hidden detail is the obvious choice that most engineers would make anyway, say so and count it as likely to be guessed.

ISSUE
<<<
$issue
>>>

TESTS THAT MUST PASS
$ids

TEST SOURCE
<<<
$tests
>>>

TEST DATA FILES THE REFERENCE FIX ADDS OR CHANGES (the engineer never sees these)
$data

REFERENCE FIX (the engineer never sees this)
<<<
$fix
>>>

Reply with only this JSON:
{"hidden": [{"need": "what the test needs, with the exact name or text", "test": "test name", "guess_chance": 0-100}], "pass_chance": 0-100}
"hidden" lists only hidden needs, and is empty if there are none. "guess_chance" is how likely a skilled engineer is to match it without knowing. "pass_chance" is how likely their solution is to pass every listed test, counting the hidden needs but assuming they get the hard parts of the work right.
""")

TEST_DIR = re.compile(r"(^|/)tests?/", re.IGNORECASE)
TEST_CODE = re.compile(r"/(test_[^/]*|[^/]*_test|conftest|__init__)\.py$")
NOT_CODE = re.compile(
    r"(^|/)(tests?|docs?)/|CHANGE|\.(rst|md|json|lock|xml|po|svg|csv|geojson)$"
)


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[... {len(text) - limit} more characters cut]"


def split_files(patch: str) -> list[tuple[str, str]]:
    """Each file's (path, diff) in a git patch."""
    diffs = [d for d in re.split(r"(?=^diff --git)", patch, flags=re.M) if d.strip()]
    return [(d.splitlines()[0].split(" b/")[-1], d) for d in diffs]


def changed_lines(patch: str) -> int:
    return sum(
        line[:1] in ("+", "-") and line[:3] not in ("+++", "---")
        for line in patch.splitlines()
    )


def test_source(row: dict, ids: list[str]) -> str:
    """The tests that decide the reward: the script, the test patch, or both, by their ids."""
    parts = []
    if any("test_fail_to_pass" in i for i in ids):
        parts.append("# test_fail_to_pass.py\n" + clip(row["f2p_script"] or "", 15_000))
    if any("test_fail_to_pass" not in i for i in ids):
        names = {i.split("::")[-1].split("[")[0] for i in ids}
        hunks = []
        for path, diff in split_files(row["f2p_patch"] or ""):
            if len(diff) < 9_000:
                hunks.append(diff)
            else:
                pieces = re.split(r"(?=^@@)", diff, flags=re.M)
                hunks += [f"{path}\n{piece}" for piece in pieces[1:]]
        hunks.sort(key=lambda h: -sum(name in h for name in names))
        parts.append(clip("\n".join(hunks), 16_000))
    return "\n\n".join(parts)


def test_data_files(patch: str) -> str:
    files = [
        ("added: " if "\nnew file mode" in diff[:400] else "changed: ") + path
        for path, diff in split_files(patch)
        if TEST_DIR.search(path) and not TEST_CODE.search(path)
    ]
    return "\n".join(files[:40]) or "(none)"


def reference_fix(patch: str) -> str:
    code = [(p, d) for p, d in split_files(patch) if not NOT_CODE.search(p)]
    code.sort(key=lambda f: not f[0].endswith(".py"))
    return clip("\n".join(clip(diff, 6_000) for _, diff in code), 20_000)


def build_prompt(row: dict) -> str:
    ids = json.loads(row["FAIL_TO_PASS"])
    return PROMPT.substitute(
        issue=row["problem_statement"],
        ids="\n".join(ids[:40]),
        tests=test_source(row, ids),
        data=test_data_files(row["patch"]),
        fix=reference_fix(row["patch"]),
    )


async def judge(client: AsyncOpenAI, row: dict) -> dict:
    cost = 0.0
    # The judge now and then replies with broken JSON or runs out of tokens while reasoning.
    for _ in range(3):
        reply = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": build_prompt(row)}],
            max_tokens=16_000,
            temperature=0.6,
            reasoning_effort="low",
        )
        cost += getattr(reply.usage, "cost", None) or 0
        found = re.search(r"\{.*\}", reply.choices[0].message.content or "", re.S)
        try:
            verdict = json.loads(found.group()) if found else None
        except json.JSONDecodeError:
            verdict = None
        if verdict and "pass_chance" in verdict:
            return {
                "name": row["instance_id"],
                "fair": verdict["pass_chance"] >= FAIR,
                "pass_chance": verdict["pass_chance"],
                "hidden": verdict.get("hidden", []),
                "cost": cost,
            }
    return {"name": row["instance_id"], "fair": None, "cost": cost}


def api_key() -> str:
    if key := os.environ.get("PRIME_API_KEY"):
        return key
    return json.loads(Path("~/.prime/config.json").expanduser().read_text())["api_key"]


async def main(args: argparse.Namespace) -> None:
    dataset = load_dataset("PrimeIntellect/Scale-SWE-Verified", split="train")
    names = set(args.names.read_text().split()) if args.names else None
    rows = [
        row
        for row in dataset
        if (names is None or row["instance_id"] in names)
        and changed_lines(row["patch"]) >= args.min_lines
    ]
    random.Random(0).shuffle(rows)
    rows = rows[: args.limit]
    lines = args.output.read_text().splitlines() if args.output.exists() else []
    done = {json.loads(line)["name"] for line in lines}
    todo = [row for row in rows if row["instance_id"] not in done]

    client = AsyncOpenAI(
        base_url="https://api.pinference.ai/api/v1", api_key=api_key(), max_retries=4
    )
    slots = asyncio.Semaphore(args.concurrency)
    verdicts = []

    async def run(row: dict) -> None:
        async with slots:
            verdict = await judge(client, row)
        verdicts.append(verdict)
        with args.output.open("a") as out:
            out.write(json.dumps(verdict) + "\n")

    async with asyncio.TaskGroup() as group:
        for row in todo:
            group.create_task(run(row))
    print(
        f"{len(verdicts)} judged, {len(rows) - len(todo)} already done: "
        f"{sum(v['fair'] is True for v in verdicts)} fair, "
        f"{sum(v['fair'] is False for v in verdicts)} not, "
        f"{sum(v['fair'] is None for v in verdicts)} without a verdict, "
        f"${sum(v['cost'] for v in verdicts):.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="JSON Lines file of verdicts")
    parser.add_argument("--names", type=Path, help="only these tasks, one per line")
    parser.add_argument(
        "--min-lines", type=int, default=0, help="smallest fix to include"
    )
    parser.add_argument("--limit", type=int, help="a random draw of this many tasks")
    parser.add_argument("--concurrency", type=int, default=16)
    asyncio.run(main(parser.parse_args()))
