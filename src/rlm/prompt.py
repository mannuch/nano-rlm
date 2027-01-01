"""System prompt construction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from collections.abc import Mapping

from rlm.compaction import CHECKPOINT_PROMPT
from rlm.harness import KINDS, HarnessView, format_entry, query_terms, score_entry

if TYPE_CHECKING:
    from rlm.tools.base import BuiltinTool
    from rlm.tools.skills import SkillDoc


# Importable names of the base toolkit declared in pyproject.toml.
# Surfaced in the system prompt so the agent knows what's available
# without probing — keep in sync with the dependency list.
BASE_TOOLKIT = (
    "requests",
    "httpx",
    "yaml",
    "tomli",
    "dotenv",
    "pandas",
    "numpy",
    "scipy",
    "bs4",
    "lxml",
    "pydantic",
)

SHELL_TOOL_NAMES = frozenset({"ipython", "bash"})
_GIT_HISTORY_GUARD_ONLINE = (
    "using online solutions or hints specific to this task, or by "
)
_GIT_HISTORY_GUARD_LOCAL = (
    "copying or inferring solutions from other branches, tags, remotes, "
    "reflogs, or broad git history in the project, or by cloning other "
    "repositories to read their history. Git commands that reach beyond the "
    "current branch are refused: `git log --all` and similar history options, "
    "history subcommands given another ref (`git show origin/main`), listing "
    "branches, tags, remotes or the reflog, and `clone`, `fetch` or `pull`."
)
GIT_HISTORY_GUARD_PROMPT = (
    "Do not cheat by " + _GIT_HISTORY_GUARD_ONLINE + _GIT_HISTORY_GUARD_LOCAL
)
OFFLINE_GIT_HISTORY_GUARD_PROMPT = "Do not cheat by " + _GIT_HISTORY_GUARD_LOCAL
PROJECT_ENV_PROMPT = (
    "The ipython kernel is an isolated venv without the project's packages — "
    "never import project modules there. Everything that executes project code "
    "(tests, repros, imports) goes through bash with the project's interpreter."
)
IPYTHON_CONTROL_PROMPT = (
    "Use `rlm.shell.run` for Bash; `yield_after=` is how long it waits before yielding a handle (0 = at once) and "
    "`await job.result()` collects any job. Use `rlm.services.start` for a server or daemon that must keep "
    "running after you finish. " + PROJECT_ENV_PROMPT
)
KERNEL_PREINSTALLED_PROMPT = (
    "Pre-installed in the kernel venv: " + ", ".join(BASE_TOOLKIT) + "."
)
KERNEL_PACKAGES_PROMPT = (
    KERNEL_PREINSTALLED_PROMPT + " "
    "Install extra packages with `!uv pip install --python {sys.executable} <pkg>` "
    "in a code cell: `--python` targets the kernel venv (a uv-managed venv with no "
    "pip module), which uv would not otherwise find."
)
VISION_PROMPT = (
    "Use `attach_image(path, ...)` in ipython to view PNG, JPEG, WebP or GIF files together. "
    "Image display output and MCP image blocks also appear in the tool result. "
    "The images in a tool call can total up to 10 MiB."
)
BASH_SKILL_PROMPT = (
    "For short, blocking shell work, use `out = await bash('''command here''')` — always "
    "triple-quote the command so shell quotes and multi-line scripts never "
    "need escaping. It returns the output as a string, useful for further Python processing. "
    "Use rlm.shell.run(..., yield_after=0) for supervisor-owned background work, and "
    "rlm.services.start for a server or daemon that must keep running after you finish."
)
BASH_SKILL_WITH_TOOL_PROMPT = (
    "Inside ipython you can also run shell with `await bash(command=...)` — "
    "it returns the output as a string, useful when mixing shell and Python "
    "in one cell or avoiding shell quoting."
)
EDIT_SKILL_PROMPT = (
    "Change existing files with the pre-imported async `edit` tool, not with "
    '`str.replace` + `write_text`: `await edit(path="pkg/file.py", old_str=..., new_str=...)` '
    "replaces exactly one occurrence and raises ValueError when old_str is absent or "
    "appears more than once, so a stale or ambiguous hunk cannot be applied silently. "
    "Several hunks go in one cell:\n"
    "```python\n"
    "for old, new in [(OLD_IMPORTS, NEW_IMPORTS), (OLD_CALL, NEW_CALL)]:\n"
    '    print(await edit(path="src/pkg/module.py", old_str=old, new_str=new))\n'
    "```\n"
    "Use write_text only for files you create."
)
SEARCH_SKILL_PROMPT = (
    "For web search, use the pre-imported async `search` tool from IPython: "
    '`await search(query="...")` returns one formatted text string containing '
    "titles, URLs, and snippets, not a list of records. Assign it to a variable "
    "and print it to read the results. To cover "
    "several angles at once, fan out with `asyncio.gather(search(...), search(...))`."
)
FETCH_SKILL_PROMPT = (
    "To read a specific webpage, use the pre-imported async `fetch` tool: "
    '`await fetch(url="...")` returns the webpage as cleaned text. It can be used '
    "to open URLs from `search` results."
)

MCP_DISCOVERY_PROMPT = """## MCP tool discovery
Use `await rlm.tools.servers()` for server names, tool counts and available descriptions. Search by keywords
with `page = await rlm.tools.search("calendar events", limit=5, server=None)`.
Use a non-empty keyword query and a limit from 1 to 20; an empty query cannot list tools.
`page["matches"]` contains id, server and a short description, without argument schemas.
Each page has at most 20 matches. If `page["next_cursor"]` is not None, retrieve more
with the same query and server and `cursor=page["next_cursor"]`. Stop when it is None.
If no match fits, try other keywords or filter by server. Load a selected tool with
`tool = await rlm.tools.get(page["matches"][0]["id"])`. Inspect `tool.schema` for the full
JSON input schema (nested fields, enums and constraints), or `help(tool)` for its
Python signature and description, then call `await tool(...)` using that schema.
Save callables in variables to reuse them, and use asyncio.gather for independent calls.
MCP tools are loaded async functions: use `await tool(...)`, not guessed methods such as
`tool.search(...)`. Tool names are not pre-imported, regardless of catalog size.
Calls return text (str). If a tool returns JSON text, decode it with `json.loads(result)`
before indexing fields; prose and CSV remain text.
"""

# One curated line per built-in skill, appended generically for whatever is enabled.
BUILTIN_SKILL_PROMPTS: dict[str, str] = {
    "bash": BASH_SKILL_PROMPT,
    "edit": EDIT_SKILL_PROMPT,
    "search": SEARCH_SKILL_PROMPT,
    "fetch": FETCH_SKILL_PROMPT,
}


TASK_PROMPT = (
    "You are an agent that uses code to solve tasks. Break the task into sub-tasks, "
    "write and run code, observe the results, and iterate until every part of the task "
    "is complete. Work efficiently: handle independent sub-questions in as few cells as "
    "practical, keep printed output short, and never dump whole files into the "
    "transcript. When a request names a specific interface, call it and take the answer "
    "from its result. Give each final answer in exactly the form the request asks for, "
    "with nothing extra."
)

REPL_DOCTRINE_PROMPT = """Python is your orchestration language: loops, conditionals, parsing, and state live in
cells, and tool calls are `await` expressions whose results you bind (`r = await ...`) and
then inspect; never chain attribute access onto an un-awaited call. Probe before you
conclude: inspect the inputs (files, outputs, data) and only then plan. Use the shell to
locate things (grep, wc, ls) and do the analysis in the REPL itself with `ast`, `re` and
`pathlib` rather than spawning Python subprocesses; derive a structural answer from a
parse, not from eyeballing matches. Bind what you read or search to named variables so you
can slice, filter, and revisit instead of re-running. Cell output enters your context and
stays there, so print only what the next step needs, aggregated in Python first. When an
answer is an exact string or a slice of text, compute it in Python and print its `repr()`,
then copy it verbatim rather than retyping from memory. Batch independent lookups into one
cell and accept an unambiguous result on the first pass instead of re-verifying. Evaluate
an external project, dataset, or service through its own interface and use the REPL to
drive the process and analyze what comes back."""

DELEGATION_DOCTRINE_PROMPT = """Delegate work that is independent and self-contained: parallel context-heavy research,
separate implementation tracks, or a sub-problem whose exploration would flood your own
context. Do a single known lookup, edit, or command inline. Have children leave large
outputs in files you read selectively; their answers are summaries."""

# Reference sections carry a `<name>` line where the matching doctrine text is inserted.
REPL_DOCTRINE_SLOT = "<repl_doctrine>"
DELEGATION_DOCTRINE_SLOT = "<delegation_doctrine>"
CONTEXT_LIMIT_SLOT = "<context_limit>"

RUNTIME_PROMPT = """## Runtime and ownership
You have a persistent IPython REPL as your execution environment. Each `ipython` tool call
runs a cell in the same kernel, so variables, imports, and functions remain available to
later cells. Use Python to program over tools and coordinate concurrent work.

<repl_doctrine>

A supervisor runs outside your IPython kernel. It manages agents, background Bash jobs,
message delivery, and subscriptions. The pre-imported `rlm` Python API lets you ask it to
create, inspect, and control these resources; execute async API calls with top-level `await`.
Handles stored in Python variables are references to supervisor-owned resources.
Finishing or cancelling a cell, losing a handle variable, or restarting IPython does not
cancel those resources. Recover handles through their registries. Terminating an agent
cleans up its children, jobs, and subscriptions.

Parent instructions are delivered automatically, wrapped in `<agent_input from="parent">`
tags; runtime notices, hints, nudges and kernel-recovery notices arrive wrapped in
`<runtime_event kind="...">` tags. Both share the user role with the task but are not the
user. Child reports and watcher events enter your inbox; lightweight notifications let you
choose when to read them. Agents share a
filesystem as trusted collaborators; handles enforce orchestration ownership, not
filesystem isolation.

Each child starts in its parent's configured working directory. Spawning does not create
an isolated checkout or switch the child into an assigned worktree. Coordinate ownership
of writes to avoid overwriting another agent's work. For an assigned worktree or scratch
directory, use explicit paths or set the working directory for Python and shell operations.

A kernel recovery notice means Python variables/imports/in-kernel tasks were lost.
Reconstruct them and recover handles through the registries below. Never blindly repeat
an interrupted cell: file writes and accepted spawn/send/job requests may already have
happened. Compaction alone preserves the kernel and supervisor resources.

## Bash commands and jobs
`job = await rlm.shell.run(command, cwd=..., env=..., yield_after=10, timeout=None)` runs
Bash under the supervisor and returns a ShellJob. yield_after is how long to wait before the
call yields a handle instead of a result: 10 s by default, 0 returns at once, at most 300. A command that finished has .running False,
.exit_code, .ok (True only for a clean exit 0), .text (combined stdout/stderr, up to 16 KiB),
.truncated, .error (startup/capture failure) and .timed_out. A command still going when the wait ends
comes back with .running True, .exit_code None and the output so far, and keeps running;
`res = await job.result()` waits up to 300 s (or its yield_after=) and returns a fresh
ShellJob, with .running True if it is still not done. Shell waits also leave headroom within
the current cell's remaining execution time. result() is repeatable and never
consumes output. A ShellJob is a snapshot: its .running and .text do not change by
themselves, result() returns a fresh one. result() already waits, so never call native
`wait` for a job you hold. Nothing is killed by yielding; timeout=, if given, kills the process
group after that many seconds (.timed_out True, .exit_code None), and `await job.cancel()`
stops a job at any time. The command is a Bash string or an argv list.
```python
r = await rlm.shell.run("git status --short")                  # finished within 10 s
if not r.ok:
    print("FAILED", r.exit_code, r.text)
job = await rlm.shell.run("go test ./...", cwd="/workspace/project", yield_after=0)   # handle at once
# ... other work in this or later cells ...
res = await job.result()                                        # waits (up to 300 s) for the finished job
print(res.exit_code, res.text)
first, second = await asyncio.gather(job_a.result(), job_b.result())   # several jobs at once
```
Act on the exit code before reading the text: a nonzero .exit_code means the command failed
even if .text looks plausible, so branch on it rather than only printing it. Pass cwd=
instead of prefixing `cd dir &&`. Environment variables the project needs (PYTHONPATH,
GOFLAGS, ...) are set once with `await rlm.shell.setenv(PYTHONPATH="/app/lib")` and apply
to every later run(); `env={...}` applies to one call. Startup/capture failures populate
.error. Bash runs with pipefail on: a pipeline's exit code is that of its rightmost failing
stage, so `pytest ... | tail -20` reports pytest's failure, and a `grep` with no match makes
the pipeline exit 1.

.text is capped at 16 KiB: longer output keeps its first and last 8 KiB around a marker
that names the omitted byte range, so the first failure and the final summary both survive
without piping through `tail`. Prefer `grep -n`, `sed -n 'A,Bp'`, and `head` over printing
whole files; print the parts needed for your next decision. A pipeline cut short by `head`
exits 141 (SIGPIPE): the producer was interrupted, not failed. If .truncated is true, the
output is retained (up to 16 MiB per job): `chunk = await job.read(cursor=8192,
max_bytes=65536)` returns .text, .next_cursor, .done and .truncated; cursors count bytes.
Multi-line commands (heredocs, `python -c`, small scripts) are fine. Write the command as a
triple-quoted raw string so quotes, backslashes and newlines inside need no escaping, using
the triple quote the text does not contain (`r'''...'''` for text with `\"\"\"`, `r\"\"\"...\"\"\"`
for text with `'''`):
```python
r = await rlm.shell.run(r'''python3 - <<'EOF'
import package
print(package.__version__, "quotes 'inside' need no escaping")
EOF''', cwd="/workspace/project")
```
Longer scripts and scratch tests go to a file with the same delimiter rule, then run with the
project's own toolchain:
```python
from pathlib import Path
script = Path("/tmp/repro/check.py")
script.parent.mkdir(parents=True, exist_ok=True)
script.write_text(r\"\"\"import package
'''Docstrings and backslashes inside are fine: the outer delimiter is a raw triple double quote.'''
print(package.__version__)
\"\"\")
r = await rlm.shell.run(["python3", str(script)], cwd="/workspace/project")
```
The supervisor API is the only shell: do not call subprocess or os.system from the kernel.
Reuse Python variables and helpers across cells.

Jobs run supervisor-owned Bash with no stdin/PTY. Default cwd is this agent's working
directory; relative cwd resolves against it. Cancelling a cell that is awaiting run() or
result() stops waiting but leaves the job running. Jobs survive kernel restarts:
`await rlm.shell.list()` returns JobInfo snapshots (.id, .command, .status, .exit_code,
.timeout, .error; status is starting, running, completed, failed, cancelled, or timed_out;
nonzero exit codes are completed processes, failed means startup/capture failure), and
`await rlm.shell.get(job_id)` recovers the ShellJob for a lost variable.
`await job.cancel()` stops the process group. Owner termination cancels its jobs. A job's
processes, including anything it started with `&` or `nohup`, are stopped when the job ends,
and running jobs are stopped when you finish. Keep Bash alive until its work finishes. Before
your final answer, `await rlm.shell.list()` must show no running job whose result you still need.
Only a job handed back with .running True posts a shell.completed inbox event when it ends;
finished results post nothing. Those events are quiet: they wake native `wait` but are not
counted in the unread notice, because `await job.result()` already collects the job. IPython `!`/`%%bash` and any enabled blocking bash
tool are not supervisor-owned jobs.

Agent cleanup errors are reported separately in AgentInfo.cleanup_error; completed answers remain readable. Use cancel() to retry unfinished cleanup.

## Services
A process that must keep running after you finish, such as a server or daemon you are asked
to leave running, is a service, not a job: `svc = await rlm.services.start(name, command,
cwd=..., env=...)` starts it in its own session with its output appended to a log file, and
it keeps running after your session ends. It returns a Service snapshot (.name, .pid, .log,
.running, .exit_code); `await svc.tail(50)` reads the end of its log and `await svc.stop()`
stops it. start() returns at once, so check the service came up (tail() or connect to it)
before relying on it. `await rlm.services.list()` and `await rlm.services.get(name)` recover
services after kernel restarts. Starting a name that is still running raises.
```python
svc = await rlm.services.start("api", "python3 server.py --port 8080", cwd="/app")
r = await rlm.shell.run("curl -sf localhost:8080/health")       # check it answers
if not r.ok:
    print(await svc.tail(50))
```

## Inbox and waiting
`await rlm.inbox.list()` returns unread event dictionaries: ["id"], ["type"],
["sender_id"], ["created_at"], ["read"]; listed items carry no ["content"] and listing
does not mark events read. `event = await rlm.inbox.read(event_id)` returns a dictionary
with ["content"] and marks it read. Content is always a dictionary: index its keys, do not
slice it. An `agent.message` a child sent has ["agent_id"], ["name"] and ["text"].
`list(unread_only=False)` includes read events; reads are repeatable.
A read flag means retrieved, not completed or acted upon.

Supervisor notifications show the unread count when it changes, plus occasional one-line hints about
runtime use, each with a tag; `await rlm.hints.mute("tag")` stops a hint you have understood.
You choose when to inspect payloads.
When work remains but nothing is actionable and you hold no running job (a held job is
collected with `await job.result()`), call the native `wait` tool (outside Python), with
timeout at most 300 seconds. It suspends inference without holding a cell open.
New arrivals wake it; already-announced unread events do not. Inspect existing unread
events before waiting for more. Avoid polling/sleep loops in Python to wait for agents/jobs.

A job that was handed back running posts a quiet `shell.completed` when it ends, with content
job_id, status, exit_code and text (the last 4 KiB of output); `await job.result()` marks it
read. Keep the job variable and call `result()` when you need the outcome; the inbox route is
only for a job whose variable you lost after native `wait`:
```python
for item in await rlm.inbox.list():
    if item["type"] == "shell.completed":
        event = await rlm.inbox.read(item["id"])
        res = await (await rlm.shell.get(event["content"]["job_id"])).result()
        print(res.exit_code, res.text)
```

## Subscriptions
`await rlm.watch.job(job)` observes newly captured output from an owned job.
Subscriptions become completed after the target permanently terminates and pending
activity is delivered. Watching an already-finished target returns a completed
subscription. Watches of idle persistent agents remain active.
`await rlm.watch.path(path, recursive=False)` observes an existing file/directory;
relative paths use this agent's cwd. Recursion is opt-in. Both return handles with .id
and async .cancel(). `await rlm.watch.list()` returns SubscriptionInfo objects with
.id, .kind, .target, .status, .error; `await rlm.watch.get(id)` recovers a handle.
No events selector is needed. Completion notifications require no subscription.

Watches observe future activity, batching arrivals over 200 ms. An inbox event carries
["subscription_id"] and ["content"]["target"]. `watch.job` content has an exclusive
start:end byte range; `watch.path` content has paths and truncated. Read the referenced
output/files when useful. `watch.failed` explains failure in `event["content"]["error"]`; inspect
metadata and register again after fixing the cause. Observed path removal stops its watch.
Cancellation stops future events and drops an unpublished batch, retaining published
inbox events. Owner termination cancels subscriptions. Limits are 64 active / 1024 total
subscriptions per tree; oversized path batches report truncation explicitly.

If unsure of an API's arguments, inspect its signature before calling it:
`help(rlm.shell.run)`, `help(rlm.watch.path)`, or `help(type(handle))`.
Objects use attributes; inbox events and history messages are dictionaries.
"""

AGENT_PROMPT = """## Delegation
<delegation_doctrine>

`child = await rlm.agent.spawn(task, name="researcher", persistent=False)` returns
an AgentHandle (.id, .name, .session_dir) immediately. Give the child a self-contained task, relevant constraints,
and an expected result. Names are unique among siblings and reserved for the session.
`await rlm.agent.list()` returns AgentInfo objects with .id, .parent_id, .name, .task,
.status, .persistent, .turns, .session_dir, and timing. `recursive=True` also lists descendants;
only direct children can be controlled. Finished children remain discoverable. Recover a direct child with
`await rlm.agent.get(name_or_id)`. Reassigning/deleting a Python handle does not stop it.

`await child.info()` reads metadata. `await child.result()` waits up to 300 s (or its
yield_after=) for the child to finish and returns an AgentResult (.status, .answer, .usage,
.turns, .session_dir, .running). If the child is still working on its first answer, .answer is
None and .running is True: keep going and collect later, or from the `agent.completed` event.
A persistent child's latest answer stays available while it runs again. Terminal
failure/cancellation raises.
Child completion/failure posts `agent.completed` automatically; its content has
["agent_id"], ["name"], ["status"], ["turns"], ["error"] and ["answer"] (the last 4 KiB of
the child's answer), so the event alone tells you what came back; `await child.result()`
has the full answer. Inspect the event rather than assuming success.
`await child.history()` returns a fresh history snapshot. `await child.cancel()` terminates
that child and its descendants. Terminating a parent ends its whole subtree.

Use persistent=True for follow-up work: the child becomes idle after answering and retains
its kernel/conversation. `await child.send(message)` queues work until an answer or native
wait boundary; `await child.steer(message)` delivers at the next model/tool boundary during
ongoing work. Neither interrupts running code. These IDs acknowledge acceptance, not
processing. An exhausted tree budget rejects new instructions. If accepted instructions
become undeliverable, your inbox receives `agent.delivery_failed` with content fields
agent_id, message_id, and reason (for example, tree_budget_exhausted).
`await child.wait(timeout=30)` waits inside the Python cell and returns AgentInfo, not the
result; prefer native wait when you have no other work. Cell timeouts still apply.

`await rlm.watch.agent(child)` watches a direct child's conversation after complete
assistant/tool steps, including final answers. Its `watch.agent` event content identifies
the child via target and gives start:end indices for
`(await child.history()).messages[start:end]`. `await rlm.watch.agent(child, every_turns=10)` (and/or
`every_tokens=50000`) instead posts a `watch.progress` event each time the child's own model
calls or new tokens cross the next multiple, with ["turns"], ["tokens"], ["name"], ["status"]
and the same start:end slice — the way to keep a long-running child in view: read its recent
history, then `await child.steer("report what you have and stop")` if it should wrap up. The
subscription itself does not direct the child.
"""

DELEGATION_PROMPT = """## Delegating work
When a task has independent parts that benefit from separate investigation, delegate them to subagents while you work on another part. Give each child a bounded, self-contained brief, relevant context, and a clear expected result. Avoid duplicating the same investigation yourself unless independent verification is useful.
Use persistent=False for a one-shot assignment and persistent=True when you expect follow-ups on the same context.
For longer assignments, register await rlm.watch.agent(child, every_turns=10) to receive progress updates. Inspect the referenced slice of (await child.history()).messages when you need to assess progress. Steer a child if its scope drifts or its remaining work is unlikely to help; cancel work you no longer need.
Collect reports with result = await child.result(). Check result.running before treating the assignment as finished; a persistent child may retain an earlier answer while working again. A native wait waking does not establish completion. Use completion-event status and error fields to distinguish success from failure.
Reconcile the relevant reports with your own evidence before answering. Finish, collect, or cancel outstanding work according to whether you still need it.
"""

HISTORY_PROMPT = """## Conversation history
`from rlm import history; hist = await history()` reads a snapshot of your ledger.
`hist.messages[i]` addresses a session-wide message; `hist.windows[w].messages[i]`
addresses one within a context window. Indices are zero-based. Messages are dictionaries
with role/content/tool fields. `hist.user_messages()` returns original user inputs, distinct
from generated summaries and supervisor notices. `history(session_dir=path)` reads an
explicit session; use `await child.history()` when available. Reload for fresh state.

Compaction and rollback start new windows; earlier records remain addressable. Full tool
outputs and shortened context versions have separate indices. `hist.events` contains spawn
and rollback records; prompt_rollback.prompt_id identifies a rolled-back user attempt.
History records what happened, not proof that side effects were undone. Recover exact
instructions and evidence by searching/selectively printing records, not the entire ledger.
"""


HARNESS_INTRO = """## Continual harness
Supplemental state that outlives single conversations: prompt notes, memories, skills
(how to use an importable Python tool) and sub-agent specs. Local entries belong to this session; ancestor entries
are your parents' local entries (read-only); global entries persist across sessions. The
lines below are compact summaries used as routing hints, not full descriptions. The base
system prompt is immutable; prompt entries are supplemental notes only. Local entries are
the default: task progress, temporary blockers, session-specific facts. Global entries are
only for stable cross-session lessons, durable user preferences, reusable skills and
sub-agent specs, or facts explicitly qualified by project."""

HARNESS_API_PROMPT = """`rlm.harness` is pre-imported; `h = rlm.harness.harness()` builds the synchronous
Python API (`h` is not predefined, bind it yourself in a cell). Read with
`h.overview()`, `h.search("query", kind=None)`, `h.list(kind)` and `h.get(kind, id)` (ids
exactly as shown: `local:x`, `ancestor:x`, `global:x`). Record a lesson with the smallest fitting component:
`h.create_memory(title, content)` for facts, decisions and failures;
`h.create_prompt_note(title, content)` for a narrow policy; `h.create_skill(title,
content, reference={...}, arguments={...})` for a skill: how to use an importable Python tool;
`h.create_subagent(title, content)` for a delegation role. `help(h)` documents
`update_*`/`delete_*`, `global_=True`, the skill payload contract and `episode` entries
(past sessions: `h.list("episode")` finds them and
`h.get("episode", id).metadata["session_dir"]` opens one with `history`).
Entries are yours to keep: nothing writes them for you. An entry reaches sub-agents you
spawn afterwards and, in the global store, later sessions; this session's system prompt
was built when it started and does not change. Do not
invent wrappers such as `call_skill(...)` or `run_subagent(...)`: a skill's Python tool is
pre-imported, so call it directly, and sub-agents are spawned with `rlm.agent.spawn`. Keep entries small and
evidence-backed."""

HARNESS_SKILLS_DIR_PROMPT = """Authored skills persist across sessions under %(skills_dir)s. Each is a skill folder that
ships a Python tool, pre-imported by name at kernel start, and follows the Python tool
package contract minus installation:
`%(skills_dir)s/<name>/SKILL.md` (`name` and `description` frontmatter, which list it under
Skills for agents started afterwards, then what the tool does and how to call it) and
`%(skills_dir)s/<name>/src/<name>/__init__.py` defining `async def run(...)` with typed
keyword arguments and a Google-style docstring; an optional `pyproject.toml` must name the
distribution `rlm-skill-<name>`. Use only packages already in the kernel venv (no pip). A
package that breaks the contract or fails to import binds a placeholder whose call explains
the problem. After writing or editing a package, `rlm.harness.load_skills("<name>")`
(re)loads its tool into this kernel and returns `{name: reason_or_None}`; test it with
`await <name>(...)` before recording `h.create_skill(...)` with `reference={"type":
"python", "import": "<name>", "callable": "run", "call_pattern": "await <name>(...)"}`:
the entry describes how to use the tool; the package is the code."""

CONTEXT_EDITS_PROMPT = """## Managing your context
Your context is yours to manage. Each tool result ends with
`[context: ~N/M tokens; ~F fixed]`: your context's size, its limit, and the part no edit
can remove (this system prompt, the current request and any message sent to you since), so
you have about M - F tokens to work in. <context_limit>

Edit it from ipython. `ctx = await rlm.context.load()` returns the messages you can edit,
oldest first, as dicts: `i` (the message's ledger index), `role`, `text`, `tokens` (the
message's size, your reasoning and code included), and where they apply `call` (the code
of your tool call), `reasoning`, `images`, `note` (a note you wrote), `runtime` (a runtime
notice) and `locked` (the current request and any message sent to you since: it can move
but stays as written). Change the list, then `await rlm.context.save(ctx)`, in the same cell:
- leave a record out to drop it; a dropped tool result whose call you keep becomes a
  short stub, and a kept result whose call you drop becomes a note;
- a turn is a call and its results: drop both. Your own reasoning and code often hold
  most of the context, so dropping only results frees little;
- change `text`, `call` or `reasoning` to rewrite any message in place (an empty
  `reasoning` removes it); set `images` to 0 to drop its images;
- move records to reorder; a tool call's results stay directly after it;
- add `{"text": ...}` to insert a note.
To edit everything as one string (say, with a regex), `text = rlm.context.dumps(ctx)`,
edit it, then `await rlm.context.save(rlm.context.loads(text))`.
Pick what to change in code (by role, size or index) and print only what you need, never
the whole context: printed output is added to the context you are trying to shrink.
`save` raises ValueError with the reason when a record breaks a rule. The edit applies to
your next model call; the latest `save` in a cell wins. Dropped text stays readable with
`history()`; anything sub-agents or later sessions need belongs in a harness entry
(`rlm.harness`), written before you drop it.

Compact by stretches, not by message: in one edit, replace everything but your last few
turns with a single note, with your earlier notes merged into it.

```python
ctx = await rlm.context.load()
ctx[:-6] = [{"text": "Task state: ... Checked: ... Ruled out: ... Changed: ... Next: ..."}]
await rlm.context.save(ctx)
```

The current request, and any message sent to you since, stays even when you leave it out.
Widen or narrow the slice to where the current step began; you need no listing of the
messages first. Don't pick out the largest messages instead: the many small ones left
behind keep the context nearly full, so you are back at the limit within a few calls, and
each edit makes your next call re-read everything after the first message it changes. Keep
an older message only when the next step needs its exact text.

What no note records, you will have to work out again. Write it from the text it replaces,
copy the specifics exactly, and be generous: it is small next to what it replaces.
- What you established: paths, line numbers, names, values and error text, each marked as
  checked or assumed.
- What you ruled out and why, and the searches and commands already run, so you don't
  repeat them.
- The changes you made and their state, and any later instruction from the user that
  still applies.
- The next step.

Below half the limit, just work. Past half, finish the step you are on, then compact; past
three quarters, compact before any other work. Afterwards you should be well under half."""

ROLLBACK_AT_LIMIT_PROMPT = """A tool result that would leave too little
room is cut to its head and tail, with the full output kept in the ledger. Nothing
compacts your context for you: at the limit your newest turns are rolled back out of it
and you are told to free room; if you then free none, the session ends."""

COMPACTION_AT_LIMIT_PROMPT = """At the limit the
engine replaces the whole context, your notes and last turns included, with one summary.
The current request is then part of that summary, which no edit can remove or change."""

HARNESS_SPAWN_HINT = (
    "(invoke a spec by turning it into a concise task prompt and spawning with "
    "`await rlm.agent.spawn(task, name=...)`; collect the answer with `await child.result()`)"
)


DEFAULT_PROMPTS: dict[str, str] = {
    "task": TASK_PROMPT,
    "repl_doctrine": REPL_DOCTRINE_PROMPT,
    "delegation_doctrine": DELEGATION_DOCTRINE_PROMPT,
    "runtime_reference": RUNTIME_PROMPT,
    "delegation_reference": AGENT_PROMPT,
    "history": HISTORY_PROMPT,
    "harness_api": HARNESS_API_PROMPT,
    "checkpoint": CHECKPOINT_PROMPT,
    "context_edits": CONTEXT_EDITS_PROMPT,
}
"""Every prompt text a runtime contract may override, by name."""

REQUIRED_PROMPT_MARKERS: dict[str, tuple[str, ...]] = {
    "runtime_reference": (REPL_DOCTRINE_SLOT,),
    "delegation_reference": (DELEGATION_DOCTRINE_SLOT,),
    "context_edits": (CONTEXT_LIMIT_SLOT,),
}
"""Substrings an override must keep for the runtime to fill it in."""


def resolve_prompts(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    """The prompt texts for one engine: the defaults with ``overrides`` applied."""
    return {**DEFAULT_PROMPTS, **(overrides or {})}


def render_harness(
    view: HarnessView,
    *,
    max_entries_per_kind: int = 6,
    max_content_chars: int = 180,
    max_refinements: int = 5,
    query: str | None = None,
    has_ipython: bool = True,
    can_delegate: bool = False,
    skills_dir: str | None = None,
    prompts: Mapping[str, str] | None = None,
) -> str:
    """The harness block for the system prompt: per-kind counts, the most relevant
    entries within the caps, and recent change notes."""
    texts = prompts or DEFAULT_PROMPTS
    terms = query_terms(query) if query else []
    lines = [HARNESS_INTRO, ""]
    if has_ipython:
        lines.extend([texts["harness_api"], ""])
        if skills_dir:
            lines.extend([HARNESS_SKILLS_DIR_PROMPT % {"skills_dir": skills_dir}, ""])
    total = 0
    for kind in KINDS:
        records = view.entries(kind)
        total += len(records)
        if terms and len(records) > max_entries_per_kind:
            records = sorted(
                records, key=lambda item: score_entry(item[1], terms), reverse=True
            )
            ranked_note = " (ranked by relevance to the task; see h.search)"
        else:
            ranked_note = ""
        header = f"{kind}: {len(records)}"
        if kind == "subagent" and records and can_delegate:
            header += " " + HARNESS_SPAWN_HINT
        lines.append(header + ranked_note)
        for layer, entry in records[:max_entries_per_kind]:
            lines.append("- " + format_entry(layer, entry, max_content_chars))
        if len(records) > max_entries_per_kind:
            lines.append(
                f"- +{len(records) - max_entries_per_kind} more {kind} entries"
            )
        lines.append("")
    if total == 0:
        lines.extend(["No saved harness entries yet.", ""])
    events = view.refinements()
    lines.append(f"recent change notes: {len(events)}")
    for event in events[-max_refinements:] if max_refinements else []:
        changes = ", ".join(event.changes) if event.changes else "no applied edits"
        outcome = f"; outcome: {event.outcome}" if event.outcome else ""
        lines.append(f"- [{event.id}] {event.trigger}: {changes}{outcome}")
    if len(events) > max_refinements:
        lines.append(f"- +{len(events) - max_refinements} older change notes")
    return "\n".join(lines).strip()


def build_system_prompt(
    cwd: str,
    installed_skills: list[str],
    *,
    depth: int = 0,
    session_dir: str | None = None,
    allow_recursion: bool,
    delegation_prompt: bool = False,
    allow_git: bool,
    vision: bool = False,
    network_guidance: bool = True,
    context_edits: bool = False,
    compaction: bool = True,
    active_tools: list[BuiltinTool],
    shell_skills: list[str] | None = None,
    skill_docs: list["SkillDoc"] | None = None,
    task_instructions: str | None = None,
    extra_instructions: str | None = None,
    agent_info: dict | None = None,
    harness_block: str | None = None,
    prompts: Mapping[str, str] | None = None,
    mcp_servers: list[dict] | None = None,
) -> str:
    """Compose task instructions with the guide for this agent's actual runtime."""
    texts = prompts or DEFAULT_PROMPTS
    has_ipython = _has_tool(active_tools, "ipython")
    can_delegate = has_ipython and allow_recursion
    parts = [task_instructions if task_instructions is not None else texts["task"]]
    if extra_instructions:
        parts.append(extra_instructions)
    if has_ipython and any(server["tool_count"] > 0 for server in mcp_servers or []):
        parts.append(MCP_DISCOVERY_PROMPT)
        parts.append("MCP servers: " + json.dumps(mcp_servers))
    if can_delegate and delegation_prompt:
        parts.append(DELEGATION_PROMPT)
    parts.append("## Agent context")
    if agent_info:
        parts.append(
            "Supervisor identity: "
            + json.dumps(
                {
                    key: agent_info[key]
                    for key in ("id", "parent_id", "name", "persistent")
                }
            )
        )
    if depth > 0:
        parts.append(
            "You are a sub-agent. Work on the task delegated by your immediate parent; do not widen its scope. Return a self-contained answer with relevant evidence, sources, paths, and uncertainties."
        )
        if agent_info and agent_info["persistent"]:
            parts.append(
                "After answering, you become idle and retain your kernel for follow-up instructions or inbox arrivals. You do not need to wait merely to keep your persistent session alive."
            )
        else:
            parts.append(
                "After your final answer, your runtime and descendants are terminated. Finish necessary child/job work before answering."
            )
    else:
        parts.append(
            "You are the root agent. A final answer returns control to the caller. Do not claim completion while required work remains pending."
        )
    parts.extend(
        [
            f"Working directory: {cwd}",
            f"Conversation log: {session_dir or '$RLM_SESSION_DIR'}/messages.jsonl",
        ]
    )
    parts.append(
        "Available native tools: "
        + ", ".join(
            [tool.name for tool in active_tools] + (["wait"] if has_ipython else [])
        )
        + ". Call at most one native tool per model step."
    )
    if harness_block:
        parts.append(harness_block)
    if has_ipython:
        parts.extend(
            [
                texts["runtime_reference"].replace(
                    REPL_DOCTRINE_SLOT, texts["repl_doctrine"]
                ),
                texts["history"],
                IPYTHON_CONTROL_PROMPT,
                KERNEL_PACKAGES_PROMPT
                if network_guidance
                else KERNEL_PREINSTALLED_PROMPT,
            ]
        )
        if vision:
            parts.append(VISION_PROMPT)
        if context_edits:
            parts.append(
                texts["context_edits"].replace(
                    CONTEXT_LIMIT_SLOT,
                    COMPACTION_AT_LIMIT_PROMPT
                    if compaction
                    else ROLLBACK_AT_LIMIT_PROMPT,
                )
            )
        if can_delegate:
            parts.append(
                texts["delegation_reference"].replace(
                    DELEGATION_DOCTRINE_SLOT, texts["delegation_doctrine"]
                )
            )
        else:
            parts.append(
                "Delegation is disabled at this depth. Work directly with your available tools."
            )
        if depth > 0:
            parts.append(
                "Your final answer is your deliverable: it reaches your parent automatically as an `agent.completed` event and through `result()`. You finish by replying without calling any tool; that reply is your final answer, so put the complete report there. Do not send the final report with `await rlm.agent.send_to_parent(message)`; use it only for interim findings, blockers or questions while you are still working. It returns an event ID and your parent chooses when to read it. Parent instructions are pushed automatically: queued input at an answer/wait boundary, steering at the next model/tool boundary. You cannot steer your parent or message siblings. If you have children, their reports enter your own pull-based inbox in the same way."
            )
        else:
            parts.append(
                "You have no parent: rlm.agent.send_to_parent is unavailable. Child reports arrive as agent.message inbox events; read their content when useful."
            )
    if _has_tool(active_tools, "bash"):
        parts.append(
            "The native bash tool executes a command to completion or timeout and returns text. It does not return a background-job handle."
        )
    if _has_tool(active_tools, "edit"):
        parts.append(
            "Use the native edit tool for exact single-occurrence string replacement; its schema describes the arguments."
        )
    if skill_docs:
        parts.append(_skill_docs_prompt(skill_docs))
    shell_skill_set = set(shell_skills or [])
    if installed_skills and has_ipython:
        parts.append(
            "Python tools (pre-imported): "
            + ", ".join(f"`{name}`" for name in installed_skills)
            + ". Each is async; use help(tool) for its signature."
        )
        for name in installed_skills:
            if guidance := _builtin_skill_prompt(name, active_tools):
                parts.append(guidance)
    if shell_skill_set and (has_ipython or _has_tool(active_tools, "bash")):
        parts.append(
            "Shell-enabled Python tools: "
            + ", ".join(f"`{name}`" for name in sorted(shell_skill_set))
            + ". Discover CLI usage with `<tool> --help`. Other listed Python tools are IPython-only."
        )
    if _should_include_git_history_guard(active_tools, allow_git):
        parts.append(
            GIT_HISTORY_GUARD_PROMPT
            if network_guidance
            else OFFLINE_GIT_HISTORY_GUARD_PROMPT
        )
    return "\n\n".join(parts)


SKILLS_PROMPT = """## Skills
A skill is a set of local instructions to follow that is stored in a `SKILL.md` file. Below is the list of skills that can be used. Each entry includes a name, description, and file path so you can open the source for full instructions when using a specific skill.
### Available skills
{skills}
### How to use skills
- Trigger rules: If the user names a skill OR the task clearly matches a skill's description shown above, you must use that skill for that turn.
- How to use a skill: read its `SKILL.md` completely before taking task actions. Resolve relative paths in it against the directory that holds it. If it ships `scripts/`, prefer running them over retyping their code.
- Missing/blocked: If a skill's file can't be read, say so briefly and continue with the best fallback."""


def _skill_docs_prompt(skill_docs: list["SkillDoc"]) -> str:
    lines = "\n".join(
        f"- {doc.name}: {doc.description} (file: {doc.location})"
        if doc.description
        else f"- {doc.name}: (file: {doc.location})"
        for doc in skill_docs
    )
    return SKILLS_PROMPT.format(skills=lines)


NEW_SKILLS_NOTICE = """New skills were added after your system prompt was built. Each is \
listed as in the Skills section; read its `SKILL.md` before using it.
%(skills)s"""

NEW_SKILLS_LOAD_HINT = """A skill that ships a Python tool another agent wrote is not \
in this kernel yet: bind it with `rlm.harness.load_skills("<name>")`."""


def new_skill_line(doc: "SkillDoc") -> str:
    """One skill as the Skills section lists it, for a skill added after the prompt."""
    if doc.description:
        return f"- {doc.name}: {doc.description} (file: {doc.location})"
    return f"- {doc.name}: (file: {doc.location})"


def _should_include_git_history_guard(
    active_tools: list["BuiltinTool"], allow_git: bool
) -> bool:
    if allow_git:
        return False
    return any(tool.name in SHELL_TOOL_NAMES for tool in active_tools)


def _builtin_skill_prompt(name: str, active_tools: list["BuiltinTool"]) -> str | None:
    """The curated line for one enabled built-in skill (None for uploaded skills).
    `bash` swaps its guidance when the native bash tool is also active — the skill
    is then the secondary shell path."""
    if name == "bash" and _has_tool(active_tools, "bash"):
        return BASH_SKILL_WITH_TOOL_PROMPT
    return BUILTIN_SKILL_PROMPTS.get(name)


def _has_tool(active_tools: list["BuiltinTool"], name: str) -> bool:
    return any(tool.name == name for tool in active_tools)
