"""Model-managed context: the model edits the context it will see next.

In edit mode (``policy.context_edits``) the kernel reads the live context with
``rlm.context.load()`` and commits a changed copy with ``rlm.context.save()``. The
supervisor hands both calls to the engine's :class:`ContextEdits`, which renders the
context as records and validates a save into an :class:`EditPlan`. The engine applies
the plan after the cell, before the cell's own result is logged, so the plan never
races the turn that made it.

The ledger stays append-only: rewrites and notes are new messages, and the edited
context is a new window that re-lists the indices it keeps.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rlm.provenance import RUNTIME_EVENT, runtime_event

NOTE_KIND = "context"
"""``runtime_event`` kind of a note the model inserts into its context."""

LIMIT_KIND = "context_limit"
"""``runtime_event`` kind of the notice a rollback leaves at the end of the context."""

STUB_NOTE = "[context edited: earlier messages were removed here]"
"""Separates two assistant messages a drop would otherwise make adjacent."""

DROPPED_RESULT = (
    "[output removed by a context edit; the full text is ledger message {index}]"
)
"""Stands in for a tool result a save dropped while keeping its call, since providers
need a result for every call."""

_REASONING_FIELDS = ("reasoning_content", "reasoning")
"""Plain-text reasoning fields an assistant message may carry, as providers name them."""

_OPAQUE_REASONING_FIELDS = ("reasoning_details",)
"""Provider reasoning that can't be edited consistently: dropped from a rewritten
assistant message."""


class ContextEditError(ValueError):
    """A save that cannot be applied; the message says why, for the model."""


@dataclass(frozen=True)
class Budget:
    """What the engine knows about the context's size when a save is checked."""

    tokens: int | None
    """The live context's size in tokens, from the last request's usage."""
    limit: int | None
    """Size at which the engine rolls back; ``None`` when no limit is known."""


@dataclass
class EditPlan:
    """A validated save: the next context, as kept ledger indices and new messages."""

    window: int
    entries: list[tuple[int | None, dict]]
    """``(index, message)`` in order; ``index`` is ``None`` for a message the plan
    creates (a rewrite or a note), which the engine logs before applying."""
    sources: dict[int, int] = field(default_factory=dict)
    """Position in ``entries`` -> the ledger index a rewritten message replaces."""
    notes: list[int] = field(default_factory=list)
    """Positions in ``entries`` of model-written notes."""
    kept: list[int] = field(default_factory=list)
    dropped: list[int] = field(default_factory=list)
    rewritten: list[int] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    """What the save broke and was repaired, for the model: see ``_regroup``."""
    tokens_before: int | None = None
    tokens_after: int | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "kept": len(self.kept),
            "dropped": len(self.dropped),
            "rewritten": len(self.rewritten),
            "notes": len(self.notes),
            "repairs": list(self.repairs),
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
        }


# --- reading messages --------------------------------------------------------


def message_text(message: dict) -> str:
    """The text a model sees in a message's content, without image parts."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def image_count(message: dict) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for part in content
        if isinstance(part, dict) and part.get("type") == "image_url"
    )


def _call_text(message: dict) -> str | None:
    """A single tool call as editable text: the code of an ``ipython`` call, else the
    raw JSON arguments. ``None`` when the message has no call or several."""
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        return None
    function = calls[0].get("function") or {}
    arguments = function.get("arguments") or ""
    if function.get("name") == "ipython":
        try:
            code = json.loads(arguments).get("code")
        except (json.JSONDecodeError, AttributeError):
            code = None
        if isinstance(code, str):
            return code
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def _with_call(message: dict, text: str) -> dict:
    calls = message["tool_calls"]
    function = dict(calls[0].get("function") or {})
    if function.get("name") == "ipython":
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        function["arguments"] = json.dumps({**arguments, "code": text})
    else:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise ContextEditError(
                f"the call arguments are not valid JSON: {error.msg}"
            ) from None
        if not isinstance(parsed, dict):
            raise ContextEditError("the call arguments must be a JSON object")
        function["arguments"] = text
    return {**message, "tool_calls": [{**calls[0], "function": function}]}


def reasoning_text(message: dict) -> str:
    """An assistant message's reasoning as plain text: its plain reasoning field, else
    the text of its provider reasoning blocks."""
    for key in _REASONING_FIELDS:
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    details = message.get("reasoning_details")
    if not isinstance(details, list):
        return ""
    return "".join(
        detail.get("text") or detail.get("summary") or ""
        for detail in details
        if isinstance(detail, dict)
    )


def _with_reasoning(message: dict, text: str) -> dict:
    """``message`` with its reasoning replaced, in the plain fields it already used
    (``reasoning_content`` when it had none), or removed when ``text`` is empty."""
    fields = [key for key in _REASONING_FIELDS if isinstance(message.get(key), str)]
    rewritten = {
        key: value
        for key, value in message.items()
        if key not in _REASONING_FIELDS and key not in _OPAQUE_REASONING_FIELDS
    }
    if text:
        for key in fields or ["reasoning_content"]:
            rewritten[key] = text
    return rewritten


def _with_text(message: dict, text: str, images: int | None) -> dict:
    """``message`` with its text replaced and its image parts kept, or all dropped
    when ``images`` is 0."""
    content = message.get("content")
    if isinstance(content, list):
        image_parts = [
            part
            for part in content
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        if images == 0 or not image_parts:
            return {**message, "content": text}
        return {**message, "content": [{"type": "text", "text": text}, *image_parts]}
    return {**message, "content": text}


def _is_runtime(message: dict) -> bool:
    return message.get("role") == "user" and message_text(message).lstrip().startswith(
        f"<{RUNTIME_EVENT}"
    )


def note_message(text: str) -> dict:
    return runtime_event(NOTE_KIND, text)[0]


def note_text(message: dict) -> str:
    """The body of a model note, without its ``runtime_event`` wrapper."""
    text = message_text(message)
    start = text.find(">\n")
    end = text.rfind("\n</")
    if start == -1 or end == -1 or end < start:
        return text
    return text[start + 2 : end]


def size(messages: Sequence[dict]) -> int:
    """Serialized characters, the measure edits are compared by."""
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


# --- rendering ----------------------------------------------------------------


def render(
    indices: Sequence[int],
    messages: Sequence[dict],
    *,
    locked: set[int],
    notes: set[int],
    tokens: int | None = None,
) -> list[dict]:
    """The records ``rlm.context.load()`` returns: every message the model can edit,
    which is the context minus the system message and the in-flight call. Each record's
    ``tokens`` estimates the whole message, reasoning and call included, as a share of
    ``tokens`` (the context's size) or at four characters per token without it."""
    per_char = tokens / (size(messages) or 1) if tokens else 0.25
    records = []
    for index, message in _editable(indices, messages):
        role = message.get("role")
        record: dict[str, Any] = {
            "i": index,
            "role": role,
            "tokens": round(per_char * size([message])),
        }
        if index in notes:
            record["note"] = True
            record["text"] = note_text(message)
        else:
            record["text"] = message_text(message)
        if role == "user" and _is_runtime(message) and index not in notes:
            record["runtime"] = True
        if role == "assistant" and (reasoning := reasoning_text(message)):
            record["reasoning"] = reasoning
        if (call := _call_text(message)) is not None:
            record["call"] = call
        elif message.get("tool_calls"):
            record["calls"] = len(message["tool_calls"])
        if count := image_count(message):
            record["images"] = count
        if index in locked:
            record["locked"] = True
        records.append(record)
    return records


def _editable(
    indices: Sequence[int], messages: Sequence[dict]
) -> list[tuple[int, dict]]:
    pairs = list(zip(indices, messages, strict=True))
    if pairs and pairs[0][1].get("role") == "system":
        pairs = pairs[1:]
    if (
        pairs
        and pairs[-1][1].get("role") == "assistant"
        and pairs[-1][1].get("tool_calls")
    ):
        pairs = pairs[:-1]
    return pairs


# --- validating a save -----------------------------------------------------------


def _groups(pairs: list[tuple[int, dict]]) -> dict[int, int]:
    """Ledger index of each tool result -> the index of the assistant call it answers.
    A tool result belongs to the nearest preceding assistant message with calls."""
    owner: dict[int, int] = {}
    current: int | None = None
    for index, message in pairs:
        role = message.get("role")
        if role == "assistant":
            current = index if message.get("tool_calls") else None
        elif role == "tool" and current is not None:
            owner[index] = current
        elif role != "tool":
            current = None
    return owner


def _encodable(text: Any, what: str) -> str:
    if not isinstance(text, str):
        raise ContextEditError(f"{what} must be a string")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ContextEditError(f"{what} is not valid UTF-8 text") from None
    return text


def _regroup(
    chosen: list[tuple[int | None, dict, bool]],
    owner: dict[int, int],
    by_index: dict[int, dict],
    repairs: list[str],
) -> list[tuple[int | None, dict, bool]]:
    """Repair the tool exchanges a save broke, so that every kept call is followed
    directly by its results and no result is left without its call:

    - a result dropped while its call stays becomes a stub that points to the ledger,
      or stays as it is when it is no longer than the stub;
    - a result kept while its call is dropped becomes a note holding its text;
    - a kept call's results move to directly after it, so whatever sat between them
      ends up after the results.

    Each repair is described in ``repairs``, for the model."""
    results: dict[int, list[int]] = {}
    for tool_index, call_index in owner.items():
        results.setdefault(call_index, []).append(tool_index)
    where = {entry[0]: pos for pos, entry in enumerate(chosen) if entry[0] is not None}

    stubbed: list[int] = []
    restored: list[int] = []
    converted: list[int] = []
    shaped: list[tuple[int | None, dict, bool]] = []
    order: list[int] = []  # positions in ``chosen``, in the order they are placed
    for pos, (index, message, changed) in enumerate(chosen):
        call_index = owner.get(index) if index is not None else None
        if call_index is not None and call_index in where:
            continue  # placed with its call
        if call_index is not None:
            text = (
                f"Output of message {index}, whose tool call (message {call_index}) "
                f"was dropped from the context:\n{message_text(message)}"
            )
            if count := image_count(message):
                text += f"\n[{count} image(s) not kept]"
            shaped.append((None, note_message(text), True))
            converted.append(index)
            order.append(pos)
            continue
        shaped.append((index, message, changed))
        order.append(pos)
        for tool_index in results.get(index, []) if index is not None else []:
            if tool_index in where:
                shaped.append(chosen[where[tool_index]])
                order.append(where[tool_index])
                continue
            original = by_index[tool_index]
            stub = DROPPED_RESULT.format(index=tool_index)
            if len(message_text(original)) <= len(stub) and not image_count(original):
                shaped.append((tool_index, original, False))
                restored.append(tool_index)
            else:
                shaped.append((tool_index, _with_text(original, stub, 0), True))
                stubbed.append(tool_index)

    if stubbed:
        repairs.append(
            f"message(s) {_listed(stubbed)}: tool results dropped while their call "
            "stayed, replaced by stubs pointing to the ledger (drop the call as well to "
            "remove both)"
        )
    if restored:
        repairs.append(
            f"message(s) {_listed(restored)}: tool results dropped while their call "
            "stayed, kept since they are no longer than a stub"
        )
    if converted:
        repairs.append(
            f"message(s) {_listed(converted)}: tool results kept while their call was "
            "dropped, turned into notes holding their text"
        )
    if order != sorted(order):
        repairs.append(
            "tool results moved to directly after their call: anything placed between "
            "a call and its results now follows them"
        )
    return shaped


def _listed(indices: Sequence[int]) -> str:
    return ", ".join(str(index) for index in indices)


def plan_edit(
    items: Sequence[Any],
    *,
    window: int,
    indices: Sequence[int],
    messages: Sequence[dict],
    locked: set[int],
    notes: set[int],
    budget: Budget,
    min_tokens: int = 0,
) -> EditPlan:
    """Validate a save against the live context and return the next context.

    ``items`` are the saved records, in the order the next context lists them:
    ``{"i": n}`` keeps ledger message ``n``, adding ``"text"``, ``"call"``,
    ``"reasoning"`` or ``"images": 0`` rewrites it, and ``{"text": ...}`` without
    ``"i"`` inserts a note. Records omitted are dropped. The system message and the
    in-flight call always stay; locked messages are re-inserted if omitted.
    """
    editable = _editable(indices, messages)
    position = {index: pos for pos, (index, _) in enumerate(editable)}
    by_index = dict(editable)
    owner = _groups(editable)
    plan = EditPlan(window=window, entries=[])

    seen: set[int] = set()
    chosen: list[tuple[int | None, dict, bool]] = []
    for number, item in enumerate(items):
        where = f"record {number}"
        if not isinstance(item, dict):
            raise ContextEditError(f"{where} is not a record (a dict)")
        if "i" not in item:
            unknown = set(item) - {"text"}
            if unknown:
                raise ContextEditError(
                    f"{where} is a new note and takes only 'text', not "
                    + ", ".join(sorted(unknown))
                )
            text = _encodable(item.get("text"), f"{where} text")
            chosen.append((None, note_message(text), True))
            continue
        index = item["i"]
        if type(index) is not int:
            raise ContextEditError(f"{where}: 'i' must be an integer ledger index")
        if index not in by_index:
            raise ContextEditError(
                f"{where}: message {index} is not an editable message of the current "
                "context; reload with rlm.context.load()"
            )
        if index in seen:
            raise ContextEditError(f"{where}: message {index} appears twice")
        seen.add(index)
        unknown = set(item) - {"i", "text", "call", "reasoning", "images"}
        if unknown:
            raise ContextEditError(
                f"{where}: unknown field(s) " + ", ".join(sorted(unknown))
            )
        original = by_index[index]
        message = original
        changed = False
        if "text" in item:
            text = _encodable(item["text"], f"{where} text")
            if index in notes:
                if text != note_text(original):
                    message = note_message(text)
                    changed = True
            elif text != message_text(original):
                message = _with_text(message, text, item.get("images"))
                changed = True
        if "reasoning" in item:
            reasoning = _encodable(item["reasoning"] or "", f"{where} reasoning")
            if original.get("role") != "assistant":
                raise ContextEditError(
                    f"{where}: message {index} is not an assistant message, so it has "
                    "no reasoning"
                )
            if reasoning != reasoning_text(original):
                message = _with_reasoning(message, reasoning)
                changed = True
        if "images" in item:
            count = item["images"]
            if count != 0 and count != image_count(original):
                raise ContextEditError(
                    f"{where}: 'images' can only be set to 0, to drop the images"
                )
            if count == 0 and image_count(original):
                message = _with_text(message, message_text(message), 0)
                changed = True
        if "call" in item:
            call = _encodable(item["call"], f"{where} call")
            current = _call_text(original)
            if current is None:
                raise ContextEditError(
                    f"{where}: message {index} has no single tool call to rewrite"
                )
            if call != current:
                message = _with_call(message, call)
                changed = True
        if changed and index in locked:
            raise ContextEditError(
                f"{where}: message {index} is the current request, which cannot change"
            )
        if changed and message.get("role") == "assistant":
            message = {
                key: value
                for key, value in message.items()
                if key not in _OPAQUE_REASONING_FIELDS
            }
        chosen.append((index, message, changed))

    for index in sorted(locked & set(by_index) - seen, key=position.__getitem__):
        # A locked message the save left out goes back after the last record that
        # preceded it in the live context.
        slot = 0
        for pos, (other, _, _) in enumerate(chosen):
            if other is not None and position[other] < position[index]:
                slot = pos + 1
        chosen.insert(slot, (index, by_index[index], False))
        seen.add(index)

    chosen = _regroup(chosen, owner, by_index, plan.repairs)

    # Keep the conversation shaped as providers expect it: no two assistant
    # messages in a row, and no assistant message first after the system prompt.
    shaped: list[tuple[int | None, dict, bool]] = []
    for entry in chosen:
        before = shaped[-1][1] if shaped else None
        is_assistant = entry[1].get("role") == "assistant"
        if is_assistant and (before is None or before.get("role") == "assistant"):
            shaped.append((None, note_message(STUB_NOTE), True))
        shaped.append(entry)
    if len(editable) < len(messages) - (messages[0].get("role") == "system"):
        # The in-flight call follows the plan: it must not land after an assistant.
        if shaped and shaped[-1][1].get("role") == "assistant":
            shaped.append((None, note_message(STUB_NOTE), True))

    head = [(indices[0], messages[0])] if messages[0].get("role") == "system" else []
    plan.entries = [*head]
    for index, message, changed in shaped:
        if index is not None and not changed:
            plan.entries.append((index, message))
            plan.kept.append(index)
            continue
        if index is not None:
            plan.sources[len(plan.entries)] = index
            plan.rewritten.append(index)
        else:
            plan.notes.append(len(plan.entries))
        plan.entries.append((None, message))
    remaining = {*plan.kept, *plan.sources.values()}
    plan.dropped = [index for index, _ in editable if index not in remaining]

    before_size = size(m for _, m in editable)
    after_size = size(m for _, m, _ in shaped)
    total = size(messages)
    if budget.tokens is not None and total:
        plan.tokens_before = budget.tokens
        plan.tokens_after = round(
            budget.tokens * (total - before_size + after_size) / total
        )
    placed = [index for index, _, _ in chosen if index is not None]
    moved = placed != sorted(placed, key=position.__getitem__)
    if not plan.dropped and not plan.rewritten and not plan.notes and not moved:
        repaired = f" once repaired ({'; '.join(plan.repairs)})" if plan.repairs else ""
        raise ContextEditError(f"the save changes nothing{repaired}")
    if after_size > before_size:
        if budget.limit is None or budget.tokens is None:
            raise ContextEditError(
                "the save grows the context, and no context limit is known to check it "
                "against"
            )
        if plan.tokens_after is not None and plan.tokens_after >= budget.limit:
            raise ContextEditError(
                f"the save grows the context to about {plan.tokens_after} tokens, past "
                f"the {budget.limit}-token limit"
            )
    if min_tokens and plan.tokens_before is not None:
        removed = plan.tokens_before - (plan.tokens_after or 0)
        if removed < min_tokens:
            raise ContextEditError(
                f"the save frees about {max(removed, 0)} tokens; edits must free at "
                f"least {min_tokens}"
            )
    return plan


# --- the engine's side ---------------------------------------------------------


class ContextEdits:
    """One agent's edit state: renders its context for ``load()``, validates a save,
    and holds the latest valid plan until the engine applies it after the cell."""

    def __init__(
        self,
        *,
        context: Callable[[], tuple[int, Sequence[int], Sequence[dict]]],
        locked: Callable[[], set[int]],
        budget: Callable[[], Budget],
        max_edits: int | None = None,
        min_tokens: int = 0,
    ):
        self._context = context
        self._locked = locked
        self._budget = budget
        self.max_edits = max_edits
        self.min_tokens = min_tokens
        self.notes: set[int] = set()
        """Ledger indices of model-written notes, rewritable as notes."""
        self.pending: EditPlan | None = None
        self.edits = 0
        self.rejected = 0
        self.tokens_removed = 0

    def load(self) -> dict[str, Any]:
        window, indices, messages = self._context()
        return {
            "window": window,
            "records": render(
                indices,
                messages,
                locked=self._locked(),
                notes=self.notes,
                tokens=self._budget().tokens,
            ),
        }

    def save(self, window: int, items: Sequence[Any]) -> dict[str, Any]:
        """Validate ``items`` and stage the plan; ``{"rejected": reason}`` when they
        cannot be applied. The latest valid save in a cell wins."""
        try:
            if self.max_edits is not None and self.edits >= self.max_edits:
                raise ContextEditError(
                    f"this agent has used its {self.max_edits} context edits"
                )
            live_window, indices, messages = self._context()
            if window != live_window:
                raise ContextEditError(
                    "the context changed since load(); call rlm.context.load() again"
                )
            plan = plan_edit(
                items,
                window=window,
                indices=indices,
                messages=messages,
                locked=self._locked(),
                notes=self.notes,
                budget=self._budget(),
                min_tokens=self.min_tokens,
            )
        except ContextEditError as error:
            self.rejected += 1
            return {"rejected": str(error)}
        self.pending = plan
        return {"staged": plan.summary()}

    def take(self, window: int) -> EditPlan | None:
        """The staged plan, if it still applies to ``window``; clears it either way."""
        plan, self.pending = self.pending, None
        if plan is None or plan.window != window:
            return None
        return plan

    def discard(self) -> None:
        self.pending = None

    def applied(self, plan: EditPlan, note_indices: Sequence[int]) -> None:
        self.edits += 1
        self.notes.update(note_indices)
        if plan.tokens_before is not None and plan.tokens_after is not None:
            self.tokens_removed += max(plan.tokens_before - plan.tokens_after, 0)


# --- at the limit ---------------------------------------------------------------

RESERVE_TOKENS = 2_048
"""Room kept free under the limit for the agent's next reply, at most an eighth of the
limit: a tool result is cut to leave it, and a rollback frees it."""

OUTPUT_FLOOR_TOKENS = 128
"""The least of a tool result an agent is shown, however full its context is."""


def reserve(limit: int) -> int:
    return min(RESERVE_TOKENS, limit // 8)


def cap_output(text: str, *, base_tokens: int, limit: int, ledger_index: int) -> str:
    """``text`` cut to its head and tail so that a context of ``base_tokens`` plus it
    stays a reserve under ``limit``, keeping at least ``OUTPUT_FLOOR_TOKENS``. The agent
    always sees the result it asked for, and the full text stays at ``ledger_index``. A
    text no longer than its cut version, note included, is returned whole."""
    room = limit - reserve(limit) - base_tokens
    if (len(text) + 3) // 4 <= room:
        return text
    keep = 4 * max(room, OUTPUT_FLOOR_TOKENS)
    head = text[: keep // 2]
    tail = text[len(text) - keep // 2 :]
    cut = (len(text) - len(head) - len(tail) + 3) // 4
    capped = (
        f"{head}\n[... ~{cut:,} tokens of this output cut to keep your context under "
        f"its {limit:,}-token limit; the full output is ledger message {ledger_index}. "
        "Narrow the command (head, grep, a count) or free room with rlm.context ...]\n"
        f"{tail}"
    )
    return min(text, capped, key=len)


def rollback_target(limit: int, rollbacks_since_edit: int) -> int:
    """The size a rollback brings the context down to: a reserve under the limit, the
    least that leaves room to edit, and a reserve deeper for each rollback past the
    third without an edit, so an output that keeps refilling the context cannot
    livelock the agent."""
    depth = max(1, rollbacks_since_edit - 2)
    return max(limit - reserve(limit) * depth, limit // 4)


@dataclass
class Rollback:
    """The context after dropping the newest call groups to get under the limit."""

    kept: list[tuple[int, dict]]
    dropped: list[int]
    """Ledger indices of the dropped messages, oldest first."""
    dropped_calls: list[int]
    """Ledger indices of the dropped assistant messages (one per model call)."""


def plan_rollback(
    indices: Sequence[int],
    messages: Sequence[dict],
    *,
    tokens: int,
    target: int,
    keep: set[int],
) -> Rollback | None:
    """Drop the newest assistant messages and their tool results until the context
    is estimated under ``target`` tokens. User, parent and runtime messages stay, as
    do the indices in ``keep``. ``None`` when nothing can be dropped."""
    pairs = list(zip(indices, messages, strict=True))
    total = size(messages) or 1
    per_char = tokens / total
    owner = _groups(pairs)
    calls = [
        index
        for index, message in pairs
        if message.get("role") == "assistant" and index not in keep
    ]
    removed: set[int] = set()
    estimate = tokens
    dropped_calls: list[int] = []
    for call in reversed(calls):
        if estimate < target:
            break
        group = {call, *(tool for tool, owned in owner.items() if owned == call)}
        removed |= group
        dropped_calls.append(call)
        estimate -= round(per_char * size(m for i, m in pairs if i in group))
    if not removed:
        return None
    return Rollback(
        kept=[(i, m) for i, m in pairs if i not in removed],
        dropped=[i for i, _ in pairs if i in removed],
        dropped_calls=sorted(dropped_calls),
    )


def fixed_tokens(
    indices: Sequence[int], messages: Sequence[dict], *, tokens: int, locked: set[int]
) -> int:
    """Estimated tokens of ``tokens`` that no edit can remove: the system message and
    the locked messages, scaled by their share of the serialized context."""
    total = size(messages)
    if not total:
        return 0
    fixed = [
        message
        for index, message in zip(indices, messages, strict=True)
        if message.get("role") == "system" or index in locked
    ]
    return round(tokens * size(fixed) / total)


def largest_editable(
    indices: Sequence[int],
    messages: Sequence[dict],
    *,
    tokens: int,
    locked: set[int],
    count: int = 5,
) -> list[tuple[int, str, int]]:
    """The ``count`` largest messages an edit can remove or shrink, as ``(index,
    role, estimated tokens)``, largest first."""
    per_char = tokens / (size(messages) or 1)
    sizes = [
        (index, message.get("role") or "?", round(per_char * size([message])))
        for index, message in _editable(indices, messages)
        if index not in locked
    ]
    return sorted(sizes, key=lambda item: -item[2])[:count]


def limit_notice(
    dropped: Sequence[tuple[int, dict]],
    *,
    limit: int,
    final: bool,
    fixed: int | None = None,
    largest: Sequence[tuple[int, str, int]] = (),
) -> tuple[dict, dict]:
    """The runtime notice a rollback leaves: what was dropped, where the room is, and
    what to do now."""
    lines = []
    for index, message in dropped:
        call = _call_text(message)
        name = ((message.get("tool_calls") or [{}])[0].get("function") or {}).get(
            "name"
        )
        if call is not None:
            preview = " ".join(call.split())[:160]
            lines.append(f"- message {index}: {name} call `{preview}`")
        else:
            preview = " ".join(message_text(message).split())[:160]
            lines.append(f"- message {index}: reply `{preview}`")
    head = (
        f"Your context reached its {limit}-token limit, so your newest turns were "
        "rolled back out of it. They still happened: their side effects (files, jobs, "
        "agents) are real, and their full text stays readable with "
        "`from rlm import history; hist = await history()`. Check running agents and "
        "jobs with `await rlm.agent.list()` and `await rlm.shell.list()` before "
        "repeating anything."
    )
    rerun = (
        "Their output is what overflowed your context: re-running them unchanged will "
        "overflow it again. If you need one, make it print far less (head, grep, a "
        "count), or write its output to a file and read only the part you need."
    )
    room = []
    if fixed is not None:
        room.append(
            f"About {fixed:,} of the {limit:,} tokens are fixed: the system prompt and "
            "the current request, which no edit removes."
        )
    if largest:
        room.append(
            "Largest messages you can drop or shorten: "
            + ", ".join(
                f"message {index} ({role}, ~{tokens:,} tokens)"
                for index, role, tokens in largest
            )
            + "."
        )
    how = (
        "Load, edit and save in one cell, and don't print the whole context: printed "
        "output is added to it."
    )
    action = (
        "This is your final turn: free room with rlm.context now, or the session ends. "
        if final
        else "Free room with rlm.context now, before continuing the task. "
    ) + how
    text = (
        head
        + "\n\nRolled back:\n"
        + "\n".join(lines)
        + "\n\n"
        + (rerun + "\n\n" if lines else "")
        + ("\n".join(room) + "\n\n" if room else "")
        + action
    )
    return runtime_event(LIMIT_KIND, text)
