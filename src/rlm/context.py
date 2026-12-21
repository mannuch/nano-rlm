"""Edit the context you will see next (edit mode: ``policy.context_edits``).

``records = await load()`` returns every message you can edit, oldest first, as
dictionaries: ``i`` (its ledger index), ``role``, ``text``, ``tokens`` (the whole
message's estimated size, reasoning and call included), and when they apply ``call``
(the code of the tool call an assistant message made), ``images`` (how many images a
tool result shows), ``note`` (a note you wrote), ``runtime`` (a runtime notice) and
``locked`` (the current request: it can move but not change or go).

Change the list with any Python, then ``await save(records)``:

- leave a record out to drop that message;
- change ``text`` (or ``call``) to rewrite a tool result, your own text, your code or one
  of your notes;
- set ``images`` to 0 to drop a tool result's images;
- add ``{"text": ...}`` without ``i`` to insert a note.

Records stay in the order ``load()`` returned them, and user messages and runtime notices
can be dropped but not rewritten. A tool call keeps its results: a result dropped while
its call stays becomes a stub pointing to the ledger, a result kept without its call
becomes a note, and anything placed between a call and its results moves after them; the
edit records these repairs. ``save`` raises ``ValueError`` with the reason when a record
breaks a rule, so you can fix it in the same cell. The edit applies when the cell ends,
to your next model call; the latest ``save`` in a cell wins. Dropped and rewritten messages stay in the
ledger, readable with ``history()``.
"""

from __future__ import annotations

from typing import Any

from rlm import broker

_loaded: dict[str, Any] = {}
"""The last ``load()``: its window and each record's original text, call and images, so
``save`` sends only what changed."""


async def load() -> list[dict[str, Any]]:
    """The messages of your context you can edit, as records (see the module doc)."""
    reply = await broker.agent_request("context.load", window=None, records=[])
    _loaded.clear()
    _loaded["window"] = reply["window"]
    _loaded["records"] = {
        record["i"]: {key: record.get(key) for key in ("text", "call", "images")}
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
        for key in ("text", "call", "images"):
            if key in record and record[key] != original.get(key):
                change[key] = record[key]
        changes.append(change)
    reply = await broker.agent_request(
        "context.save", window=_loaded["window"], records=changes
    )
    if "rejected" in reply:
        raise ValueError(reply["rejected"])


__all__ = ["load", "save"]
