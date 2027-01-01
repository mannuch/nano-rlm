# Context and history

A session has no fixed length. When the conversation outgrows the model's context window, the engine compacts it into a handoff summary and carries on, while the kernel keeps every variable and the full record stays on disk, readable from Python. The model loses nothing it cannot get back.

## Compaction

Compaction is on by default and unlimited: `compaction: false` turns it off and `max_compactions` caps it. The default `max_total_tokens` budget still bounds the session, since each compaction spends new tokens too.

**When.** The engine reads the model's context window from the provider's `/models` response and compacts once the summary budget (`summary_budget_tokens`, 24k by default) plus 8k tokens remain; small windows keep at least half. `summarize_at_tokens` pins the threshold instead. Without a known window or explicit threshold, compaction happens only when the provider reports an overflow (a 400 or 413 naming a context limit), which also triggers it with a threshold set.

**How.** The engine asks the model for a plain-text handoff summary, without reasoning, and resumes on a fresh context seeded with it. The checkpoint prompt asks the summary to keep the task's requirements, evidence, outstanding assignments, jobs, subscriptions, pending event actions, output cursors and history references, plus the commands and edits that matter, and to name the important kernel variables so the resumed context knows what exists. The summary gets `summary_budget_tokens` of the window, reasoning included, capped at half a known window to leave room for the retained input: a summary request that would leave it less is trimmed first, oldest and cheapest context first. Tool outputs give way to a stub, then reasoning is dropped (tool calls stay as the record of what was done), then whole exchanges are replaced by one omission marker. The task or previous summary and the newest exchange are always kept, and a newest reply too large for what remains keeps its beginning and end. These share a budget across content and reasoning, at most 4k tokens from the beginning and 16k from the end, reduced further to fit the available space. An empty or tool-calling reply, or one longer than the budget, is resampled. A rejected checkpoint request may fall back to the last state that passed a threshold check. When compacting an interrupted reply, every retry retains that reply's ends; if the protected context cannot fit, compaction fails without replacing the live context. After `max_compaction_attempts` failures the run ends cleanly with what the conversation holds. An overflow with nothing beyond the task to drop propagates, because there is nothing to reclaim.

**Replies that run into the window.** A reply cut off by the advertised context window stays in the conversation, minus any tool call it was cut off in, and compaction runs at once with the summary asked to record where that reply left off and what came next. The session continues from the summary, so every reply it produced is one the conversation builds on. A reply stopped by a completion cap below the window is the turn's answer and ends the prompt like any reply without a tool call. Without an advertised window the two cannot be told apart, and a length-cut reply ends the prompt.

Training mode uses one attempt per compaction. An unusable final summary (empty, tool-calling, over the summary budget, or not normally terminated) ends the prompt with `format_violation`. Its terminal attempt is advertised as a `format_violation` semantic edge so a trainer can retain those tokens and assign zero reward. Earlier discarded attempts remain separate. A rejected provider request or an exhausted context-recovery path ends with `compaction_failed` without a format-violation edge.

The kernel keeps running through compaction, so variables, imports and in-memory data survive it. The same policy applies to every agent in the tree.

## Edit mode

With `policy.context_edits`, the agent manages its own context: it reads the context with `rlm.context.load()` and commits an edited copy with `rlm.context.save()` ([Python API](python-api.md#context)). This follows the Context Language Models design (Shao et al., 2026), in which the model edits a mirror of its own context; here the mirror is a list of records and the edit is ordinary Python in the kernel. `compaction` decides what happens if the context fills up anyway: by default the engine compacts it, and with `compaction: false` it rolls back the newest turns ([below](#at-the-limit)).

**What the agent is told.** In edit mode the system prompt gets a "Managing your context" section (`context_edits` in `rlm.prompt.DEFAULT_PROMPTS`, overridable and tunable with [GEPA](prompt-optimization.md)): the `rlm.context` API, the rules a save must keep, that an edit should load, change and save in one cell without printing the whole context, and that an edit makes the next call re-read everything after the first message it changes. It also says what happens at the limit, how to compact (replace everything but the last few turns with one note that merges the earlier ones, rather than pick out large messages, which leaves the many small ones behind), what the note must hold (what was established, ruled out, already run and changed, and the next step) and when (past half the limit once the current step is done, past three quarters at once). Every tool result then ends with a budget line, `[context: ~N/M tokens; ~F fixed]`, the context's estimated size against its limit and the part no edit can remove (the system prompt and the current request, estimated by their share of the serialized context):

- it adds `past 25% of the limit` (then 50%, 75%) the first time the context crosses each mark, and again after the context drops back below one; at 50% and 75% it also says to replace all but the last few turns with one note, after the current step or now;
- it adds `close to the limit: replace all but your last few turns with one note now` on every result once the room left is under the larger of 10% of the limit and twice the largest of the last three tool results, so a large output does not jump straight past the limit;
- after an accepted edit, a second line gives the size before and after and the tokens the next call re-reads, and one more line names each repair the save needed (see below).

The line is part of the tool result, so the ledger records it too.

**What an edit can do.** Drop any message except the current request, which is the latest prompt and every message that reached the agent since it (a steer, a parent's instruction); rewrite any other message in place (tool results, user messages, runtime notices, the agent's own text and reasoning, the code of its tool calls, its earlier notes), keeping its role; reorder messages; and insert notes, which enter the context as `<runtime_event kind="context">` user-role messages. A tool call keeps its results directly after it, in order, and moves with them; a tool result is split by rewriting it and putting a note after the call's last result. New text is only ever user-role, so an edit cannot fabricate an assistant turn. The system prompt is never part of the editable context, and the current request can move but not change. Instructions delivered after the agent's final reply start a new request, while a steer whose turn failed or was cancelled stays part of the next prompt's. A save that splits a tool call from its results is repaired rather than refused, since providers need one result per call: a dropped result whose call stays becomes a stub naming its ledger index, a kept result whose call was dropped becomes a note holding its text, and a call's results move back to directly after it, so anything placed between them ends up after the results. When an edit would leave two assistant messages next to each other, or one first, the engine puts a short note before it.

Rewriting an assistant message removes its opaque provider reasoning (`reasoning_details`), which can't be edited consistently; its plain reasoning text stays unless the edit changes or clears it. A rewritten user message stays user-role, so the ledger is how to tell it from real input: its `context_message` carries `source_message_index`, and the `context_edit` record lists it under `rewritten`.

**When it applies.** The supervisor validates a save during the cell and the engine applies the latest valid one when the cell ends, before logging the cell's own result: the new window ends with the call that made the edit, and its result joins it. A cancelled or failed prompt discards a pending edit and restores the earlier window, as for any rollback.

**The ledger stays the record.** An edit modifies no existing record. It appends a `context_message` for each rewrite (with `source_message_index`) and note, a `context_window` with `reason: "edit"` listing what the model sees next, and a `context_edit` record naming the kept, dropped and rewritten indices. Every earlier window still lists exactly what the model saw.

### At the limit

The limit is `summarize_at_tokens`, or derived from the provider's advertised window as for compaction. The context can reach it after a tool result, the provider can reject a request as too long, or a reply can run into the window. What the engine does then depends on `compaction`.

**With compaction on**, it [compacts](#compaction) as it would outside edit mode. The summary covers the context as the agent last edited it, not what earlier edits removed, and replaces all of it, notes included. It is then the only place the current request is kept, so it takes the request's place as the message an edit can move but not change or drop. Compactions are counted in `num_compactions`, which in edit mode is how often the agent did not free room in time. Once `max_compactions` is spent, the engine rolls back instead.

**With `compaction: false`**, it rolls back: it drops the newest model turns (each with its tool results) until the context is a reserve under the limit, keeping every user, parent and runtime message, and leaves one `<runtime_event kind="context_limit">` notice. The notice names what was dropped and warns that re-running it unchanged will overflow the context again, estimates how many tokens are fixed (the system prompt and the current request, which no edit removes), and tells it to replace everything but its last few turns with one note, in one cell and without printing the context, since printed output adds to it. The dropped turns still happened; their text stays in the ledger. The window's `reason` is `overflow_rollback`, and a `context_rollback` record lists the dropped indices. Each rollback past the third without an accepted edit drops a reserve deeper, down to a quarter of the limit. Once the agent has used its `max_context_rollbacks` (50 by default, counted over the whole run as in the CLM reference harness), the next time it reaches the limit it gets one final turn; if it still frees no room, the run ends with `compaction_failed`.

So that one large output doesn't cost the agent its newest turns, a reserve under the limit, 2,048 tokens or an eighth of the limit if smaller, is kept while the engine rolls back. A tool result that would leave less is cut to its head and tail, keeping at least 128 tokens, with a note naming the ledger message that holds the full output. The ledger keeps the full result, with the cut copy as its `context_message`. While the engine can compact, results are not cut for the limit.

### Training

An edit is a `compaction` semantic edge from the request that made it, plus `context_edit` when that turn did nothing but edit. When the engine compacts in that same turn, both lead to the summary request, beside its `compaction_attempt` edge. A rollback adds a `context_rollback` edge from each dropped request ([Tracing headers](runtime-contract.md#tracing-headers)). Session metrics count `num_context_edits`, `num_context_edits_rejected`, `context_edit_tokens_removed`, `num_context_rollbacks` and `context_rollback_messages_dropped`.

## Tool output

When a tool call's arguments cannot be parsed as a JSON object, the engine skips the call and records `{}` in the assistant message. The matching tool error includes the parser diagnostic and the original argument text so the agent can correct and resubmit it. If that text exceeds `max_tool_output_bytes`, the error shows the beginning and end and points to the full text in the assistant record's `tool_calls[].args._raw` in `messages.jsonl`.

A tool result longer than 20 KB (`max_tool_output_bytes`) enters the conversation as its first and last 10 KB around a notice with the whole output's token estimate, line count and omitted bytes. The full result stays in the ledger.

A command or cell always runs to its end, however much it prints. Its result keeps at most the first and last 512 KiB of output (bash divides that between stdout and stderr) and records how much more the whole output measured, so the notice reports the whole output's size either way. The ledger keeps the retained ends with a marker where the middle was dropped. `rlm.shell` jobs keep up to 16 MiB each in their own files ([Shell jobs](python-api.md#shell-jobs)).

## The ledger

Each agent appends its conversation to `messages.jsonl` in its session directory. The ledger serves the agent's own recovery: it is what `history()` reads and what compacted contexts point to. Clients that trace model calls record requests and responses at their own proxy and receive metrics and semantic edges over ACP, independent of this file.

- **Messages.** Message records carry a stable event `id`, a zero-based `message_index` and a `message` with the role, content and tool calls. System messages and installed summaries are recorded; checkpoint prompts and raw checkpoint responses are not. A tool result truncated for the context has a separate record linking back through `source_message_index`.
- **Windows.** A `context_window` record opens a window with a zero-based `window` index, a `reason` (`start`, `compaction`, `rollback`, or in [edit mode](#edit-mode) `edit` and `overflow_rollback`; ledgers from older builds may also hold `harness`, for a refinement that rebuilt the system prompt) and the ordered `message_indices` that seed it. Later records with a `window` field append to it, and closed windows never change. A failed or cancelled prompt rolls back by opening a new window with the restored context, so addresses in the failed window stay valid.
- **Prompts and turns.** A `user` record begins a prompt attempt, and `prompt_rollback.prompt_id` marks one that failed or was cancelled; its records remain as history. The `turn` field counts loop iterations and is not an index.
- **Other records.** Lifecycle records such as `kernel_recovery`, child spawns and delivered inbox notifications are in the same file. Ledgers from older builds may also hold `rollup` records and `block` fields from a tiered compaction this build no longer has.

Indices are local to each agent. A session opens a fresh ledger and refuses to reopen an existing `messages.jsonl` for writing. If a write fails (for example, the disk is full), the session cuts the file back to its last whole record. It keeps the unwritten records in memory and writes them with the next record, so the session continues and the file holds only whole records. The session must write every record before it finishes, or finishing fails. If the session cannot cut back a failed write, the session refuses further prompts. Rollback restores the in-memory context even if its own record cannot be written.

## Reading history

```python
from rlm import history

hist = await history()                     # this agent's ledger ($RLM_SESSION_DIR)
requests = hist.user_messages()             # original inputs, rolled-back attempts included
message = hist.messages[3]                  # by message index
earlier = hist.windows[0].messages          # the first context window
other = await history(session_dir="/path/to/session")
message = other.windows[4].messages[2]      # if that session has reached window 4
```

A snapshot holds the complete records as of the read; read again to see new activity. `hist.events` holds the lifecycle records, including each child's spawn prompt and rollback markers. For a child, `await child.history()` goes through the supervisor ([Agents](python-api.md#agents)). Compacted contexts point to this API, so the model can recover details without putting the transcript back in context.

## Session directory

Every agent writes `$RLM_HOME/sessions/<id>/`, and children nest under their parent, mirroring the call tree:

```text
~/.rlm/sessions/abc123/
├── meta.json
├── messages.jsonl
├── inbox.jsonl
├── jobs/<job-id>/{output.bin, meta.json}
├── harness/
│   └── harness_state.json
├── sub-d4e5/
│   ├── meta.json
│   ├── messages.jsonl
│   └── sub-f6g7/
└── sub-h8i9/
```

These files are meant for debugging, visualization and extracting training data. `harness/` is the agent's local [continual harness](continual-harness.md) store; the optional global store lives outside any session directory ([The global store](continual-harness.md#the-global-store)).
