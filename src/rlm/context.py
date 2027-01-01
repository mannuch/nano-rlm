"""Edit the context you will see next (edit mode: ``policy.context_edits``).

``records = await load()`` returns every message you can edit, oldest first, as
dictionaries: ``i`` (its ledger index), ``role``, ``text``, ``tokens`` (the whole
message's estimated size, reasoning and call included), and when they apply ``call``
(the code of the tool call an assistant message made), ``reasoning`` (an assistant
message's reasoning), ``images`` (how many images a tool result shows), ``note`` (a note
you wrote), ``runtime`` (a runtime notice) and ``locked`` (the current request and any
message sent to you since: it can move but not change or go).

Change the list with any Python, then ``await save(records)``:

- leave a record out to drop that message;
- change ``text``, ``call`` or ``reasoning`` to rewrite it in place; clearing
  ``reasoning`` removes it;
- set ``images`` to 0 to drop a message's images;
- move records to reorder the context;
- add ``{"text": ...}`` without ``i`` to insert a note.

A tool call keeps its results directly after it: a result dropped while its call stays
becomes a stub pointing to the ledger, a result kept without its call becomes a note,
and a call's results move back to directly after it; the edit records these repairs.
``save`` raises ``ValueError`` with the reason when a record breaks a rule, so you can
fix it in the same cell. The edit applies when the cell ends, to your next model call;
the latest ``save`` in a cell wins. Dropped and rewritten messages stay in the
ledger, readable with ``history()``.

To edit the context as one string, for example with a regex across turns, use
``text = dumps(records)``, edit ``text``, then ``await save(loads(text))``. Each record
becomes a block under a header line such as
``[[ctx 7f3a i=12 role=tool tokens=830]]``, with its ``reasoning`` and ``call`` in
sub-blocks headed ``[[ctx 7f3a reasoning]]`` and ``[[ctx 7f3a call]]``. Delete a block to drop the record, move it to reorder, and add a
block headed ``[[ctx 7f3a new]]`` to insert a note. ``7f3a`` stands for this session's
``NONCE``. A text line that starts with ``[[ctx`` is escaped with a backslash, so text
can't pass for a header.
"""

from __future__ import annotations

import re
import secrets
from typing import Any

from rlm import broker

NONCE = secrets.token_hex(2)
"""Marks ``dumps`` headers, so a header can't be mistaken for one from elsewhere."""

_FIELDS = ("text", "call", "reasoning", "images")
"""Record fields ``save`` sends when they changed."""

_INT_ATTRS = ("i", "tokens", "images", "calls")
_FLAGS = ("note", "runtime", "locked")
_HEADER = re.compile(r"\[\[ctx (\S+)(?: (.*))?\]\]")
_ESCAPED = re.compile(r"\\*\[\[ctx")

_loaded: dict[str, Any] = {}
"""The last ``load()``: its window and each record's original fields, so ``save``
sends only what changed."""


async def load() -> list[dict[str, Any]]:
    """The messages of your context you can edit, as records (see the module doc)."""
    reply = await broker.agent_request("context.load", window=None, records=[])
    _loaded.clear()
    _loaded["window"] = reply["window"]
    _loaded["records"] = {
        record["i"]: {key: record.get(key) for key in _FIELDS}
        for record in reply["records"]
    }
    return [dict(record) for record in reply["records"]]


async def save(records: list[dict[str, Any]]) -> None:
    """Make ``records`` the editable part of your next context (see the module doc).
    Raises ``ValueError`` if they break a rule; nothing changes then."""
    if "window" not in _loaded:
        raise RuntimeError("call rlm.context.load() before rlm.context.save()")
    if not isinstance(records, list):
        raise TypeError("save() takes the list of records load() returned, edited")
    originals = _loaded["records"]
    changes: list[Any] = []
    for record in records:
        if not isinstance(record, dict) or "i" not in record:
            changes.append(record)
            continue
        original = originals.get(record["i"], {})
        change: dict[str, Any] = {"i": record["i"]}
        for key in _FIELDS:
            if key in record and record[key] != original.get(key):
                change[key] = record[key]
        changes.append(change)
    reply = await broker.agent_request(
        "context.save", window=_loaded["window"], records=changes
    )
    if "rejected" in reply:
        raise ValueError(reply["rejected"])


def _body(text: Any) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"record text must be a string, not {type(text).__name__}")
    return ["\\" + line if _ESCAPED.match(line) else line for line in text.split("\n")]


def dumps(records: list[dict[str, Any]]) -> str:
    """``records`` as one editable string; ``loads`` reads it back (see the module
    doc)."""
    lines: list[str] = []
    for record in records:
        if "i" not in record:
            lines += [f"[[ctx {NONCE} new]]", *_body(record.get("text", ""))]
            continue
        attrs = [f"i={record['i']}", f"role={record.get('role', '')}"]
        attrs += [f"{key}={record[key]}" for key in _INT_ATTRS[1:] if key in record]
        attrs += [flag for flag in _FLAGS if record.get(flag)]
        lines += [f"[[ctx {NONCE} {' '.join(attrs)}]]", *_body(record.get("text", ""))]
        for key in ("reasoning", "call"):
            if key in record:
                lines += [f"[[ctx {NONCE} {key}]]", *_body(record[key])]
    return "\n".join(lines)


def _record(attrs: str, number: int) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for word in attrs.split():
        key, sep, value = word.partition("=")
        if not sep and key in _FLAGS:
            record[key] = True
        elif sep and key in _INT_ATTRS and value.isdigit():
            record[key] = int(value)
        elif sep and key == "role":
            record[key] = value
        else:
            raise ValueError(f"line {number}: unknown header field {word!r}")
    if "i" not in record:
        raise ValueError(f"line {number}: a record header needs i=<index>")
    return record


def loads(text: str) -> list[dict[str, Any]]:
    """The records in a string from ``dumps``, edited or not; pass them to ``save``.
    Raises ``ValueError`` on a line that starts with ``[[ctx`` but is not a header."""
    records: list[dict[str, Any]] = []
    record: dict[str, Any] | None = None
    key = "text"
    body: list[str] = []

    def flush() -> None:
        if record is not None:
            record[key] = "\n".join(body)

    for number, line in enumerate(text.split("\n"), start=1):
        if line.startswith("[[ctx"):
            match = _HEADER.fullmatch(line)
            if match is None or match.group(1) != NONCE:
                raise ValueError(
                    f"line {number}: {line[:80]!r} is not a header of this session's "
                    f"dumps() (nonce {NONCE}); escape a text line that starts with "
                    "'[[ctx' with a backslash"
                )
            flush()
            attrs = match.group(2) or ""
            body = []
            if attrs in ("reasoning", "call"):
                if record is None or "i" not in record:
                    raise ValueError(
                        f"line {number}: a {attrs} block must follow a record's header"
                    )
                if attrs in record:
                    raise ValueError(f"line {number}: the record already has {attrs}")
                key = attrs
                continue
            record = {} if attrs == "new" else _record(attrs, number)
            records.append(record)
            key = "text"
            continue
        if record is None:
            if line.strip():
                raise ValueError(f"line {number}: text before the first header")
            continue
        body.append(line[1:] if _ESCAPED.match(line) and line[0] == "\\" else line)
    flush()
    return records


__all__ = ["NONCE", "dumps", "load", "loads", "save"]
