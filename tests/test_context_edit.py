"""Edit mode: the model edits its own context with rlm.context."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from copy import deepcopy
from typing import Any

import httpx
import pytest
from openai import BadRequestError
from conftest import (
    DummyChoice,
    DummyClient,
    DummyMessage,
    DummyResponse,
    DummyToolCall,
    DummyUsage,
    make_runtime_config,
)

from rlm import context as context_api
from rlm.config import ExecutionPolicy, RuntimeConfig
from rlm.context_edit import (
    STUB_NOTE,
    Budget,
    ContextEditError,
    cap_output,
    plan_edit,
    plan_rollback,
    render,
)
from rlm.engine import RLMEngine
from rlm.history import History


def _call(index: int, code: str = "x") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"c{index}",
                "type": "function",
                "function": {
                    "name": "ipython",
                    "arguments": json.dumps({"code": code}),
                },
            }
        ],
    }


def _result(index: int, text: str) -> dict:
    return {"role": "tool", "tool_call_id": f"c{index}", "content": text}


CONTEXT = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
    _call(2, "print(1)"),
    _result(2, "one " * 50),
    _call(4, "print(2)"),
    _result(4, "two"),
    _call(6, "edit"),
]
INDICES = list(range(len(CONTEXT)))


def _plan(items, *, locked=frozenset({1}), notes=frozenset(), budget=None):
    return plan_edit(
        items,
        window=0,
        indices=INDICES,
        messages=CONTEXT,
        locked=set(locked),
        notes=set(notes),
        budget=budget or Budget(tokens=1_000, limit=10_000),
    )


def test_render_hides_the_system_prompt_and_the_in_flight_call():
    records = render(INDICES, CONTEXT, locked={1}, notes=set())
    assert [r["i"] for r in records] == [1, 2, 3, 4, 5]
    assert records[0] == {
        "i": 1,
        "role": "user",
        "text": "task",
        "tokens": 9,
        "locked": True,
    }
    assert records[1]["call"] == "print(1)"
    assert records[2]["text"] == "one " * 50


def test_record_tokens_count_the_whole_message_as_a_share_of_the_context():
    reasoning = {**_call(2, "print(1)"), "reasoning_content": "thinking " * 100}
    context = [*CONTEXT[:2], reasoning, *CONTEXT[3:]]
    records = render(INDICES, context, locked={1}, notes=set(), tokens=1_000)
    assert records[1]["text"] == ""
    assert records[1]["tokens"] > records[2]["tokens"] > records[3]["tokens"]
    assert sum(r["tokens"] for r in records) < 1_000


def test_plan_rewrites_drops_and_inserts_notes():
    plan = _plan(
        [
            {"i": 1},
            {"text": "ledger: printed one and two"},
            {"i": 4},
            {"i": 5, "text": "2"},
        ]
    )
    assert plan.dropped == [2, 3]
    assert plan.rewritten == [5]
    assert [index for index, _ in plan.entries] == [0, 1, None, 4, None]
    assert plan.entries[4][1] == _result(4, "2")
    assert "ledger: printed one and two" in plan.entries[2][1]["content"]
    assert plan.tokens_after < plan.tokens_before


def test_plan_rewrites_call_code_and_keeps_its_id():
    plan = _plan(
        [{"i": 1}, {"i": 2, "call": "print('one')"}, {"i": 3}, {"i": 4}, {"i": 5}]
    )
    message = plan.entries[2][1]
    assert message["tool_calls"][0]["id"] == "c2"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "code": "print('one')"
    }


@pytest.mark.parametrize(
    ("items", "reason"),
    [
        ([{"i": 1, "reasoning": "r"}], "no reasoning"),
        ([{"i": 1}, {"i": 6}], "not an editable message"),
        ([{"i": True}], "integer"),
        ([{"i": 1}, {"i": 1}], "twice"),
        ([{"text": "\ud800"}], "UTF-8"),
        ([{"i": 1}, {"i": 2}, {"i": 3}, {"i": 4}, {"i": 5}], "changes nothing"),
    ],
)
def test_plan_rejects_invalid_saves(items, reason):
    with pytest.raises(ContextEditError, match=reason):
        _plan(items)


def test_plan_repairs_broken_tool_exchanges():
    stubbed = _plan([{"i": 1}, {"i": 2}, {"i": 4}, {"i": 5}])
    assert [index for index, _ in stubbed.entries] == [0, 1, 2, None, 4, 5]
    assert stubbed.sources == {3: 3}
    stub = stubbed.entries[3][1]
    assert stub["tool_call_id"] == "c2" and "ledger message 3" in stub["content"]
    assert stubbed.dropped == [] and stubbed.rewritten == [3]
    assert "replaced by stubs" in stubbed.repairs[0]

    converted = _plan([{"i": 1}, {"i": 3}, {"i": 4}, {"i": 5}])
    assert [index for index, _ in converted.entries] == [0, 1, None, 4, 5]
    assert "one one" in converted.entries[2][1]["content"]
    assert converted.dropped == [2, 3] and converted.notes == [2]
    assert "turned into notes" in converted.repairs[0]

    moved = _plan([{"i": 1}, {"i": 2}, {"text": "n"}, {"i": 3}])
    assert [index for index, _ in moved.entries] == [0, 1, 2, 3, None]
    assert "moved to directly after their call" in moved.repairs[0]

    # A result placed before its call goes back to directly after it.
    reordered = _plan([{"i": 1}, {"i": 4}, {"i": 5}, {"text": "n"}, {"i": 3}, {"i": 2}])
    assert [index for index, _ in reordered.entries] == [0, 1, 4, 5, None, 2, 3]
    assert "moved to directly after their call" in reordered.repairs[0]

    # A result no longer than the stub stays as it is.
    with pytest.raises(ContextEditError, match="changes nothing once repaired"):
        _plan([{"i": 1}, {"i": 2}, {"i": 3}, {"i": 4}])


def test_locked_prompt_is_reinserted_and_cannot_change():
    plan = _plan([{"i": 4}, {"i": 5}])
    assert [index for index, _ in plan.entries][:2] == [0, 1]
    with pytest.raises(ContextEditError, match="current request"):
        _plan([{"i": 1, "text": "other task"}])


def test_plan_reorders_groups_and_rewrites_user_text():
    plan = _plan([{"i": 4}, {"i": 5}, {"i": 1}, {"i": 2}, {"i": 3}], locked=set())
    assert [index for index, _ in plan.entries] == [0, None, 4, 5, 1, 2, 3]
    assert STUB_NOTE in plan.entries[1][1]["content"]
    plan = _plan([{"i": 1, "text": "task, restated"}, {"i": 4}, {"i": 5}], locked=set())
    assert plan.rewritten == [1]
    assert plan.entries[1][1] == {"role": "user", "content": "task, restated"}


def test_plan_rewrites_reasoning_and_drops_opaque_blocks():
    context = [
        *CONTEXT[:2],
        {
            **_call(2, "print(1)"),
            "reasoning_content": "long thinking",
            "reasoning_details": [{"type": "reasoning.text", "text": "long thinking"}],
        },
        *CONTEXT[3:],
    ]
    records = render(INDICES, context, locked={1}, notes=set())
    assert records[1]["reasoning"] == "long thinking"

    def edited(reasoning):
        plan = plan_edit(
            [{"i": 1}, {"i": 2, "reasoning": reasoning}, {"i": 3}, {"i": 4}, {"i": 5}],
            window=0,
            indices=INDICES,
            messages=context,
            locked={1},
            notes=set(),
            budget=Budget(tokens=1_000, limit=10_000),
        )
        return plan.entries[2][1]

    message = edited("short")
    assert message["reasoning_content"] == "short"
    assert "reasoning_details" not in message
    assert message["tool_calls"] == context[2]["tool_calls"]
    assert "reasoning_content" not in edited("")


def test_stub_separates_assistant_messages_left_adjacent():
    context = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer one"},
        {
            "role": "user",
            "content": '<runtime_event kind="notice">\nx\n</runtime_event>',
        },
        {"role": "assistant", "content": "answer two"},
        {"role": "user", "content": "next"},
        _call(6),
    ]
    plan = plan_edit(
        [{"i": 1}, {"i": 2}, {"i": 4}, {"i": 5}],
        window=0,
        indices=list(range(len(context))),
        messages=context,
        locked={5},
        notes=set(),
        budget=Budget(tokens=100, limit=1_000),
    )
    roles = [m["role"] for _, m in plan.entries]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
    assert STUB_NOTE in plan.entries[3][1]["content"]


def test_growth_needs_a_known_limit_and_room():
    note = {"text": "x" * 4_000}
    with pytest.raises(ContextEditError, match="no context limit"):
        _plan([{"i": 1}, note], budget=Budget(tokens=1_000, limit=None))
    with pytest.raises(ContextEditError, match="past the"):
        _plan([{"i": 1}, note], budget=Budget(tokens=1_000, limit=1_100))
    assert _plan([{"i": 1}, note], budget=Budget(tokens=1_000, limit=100_000)).notes


def test_cap_output_keeps_head_and_tail_under_the_limit():
    text = "".join(f"line {n}\n" for n in range(2_000))
    assert cap_output(text, base_tokens=1_000, limit=50_000, ledger_index=7) == text

    capped = cap_output(text, base_tokens=12_000, limit=16_000, ledger_index=7)
    assert capped.startswith("line 0\n") and capped.endswith("line 1999\n")
    assert "ledger message 7" in capped and "16,000-token limit" in capped
    assert 12_000 + len(capped) // 4 <= 16_000 - 2_000 + 60

    floor = cap_output(text, base_tokens=20_000, limit=16_000, ledger_index=7)
    assert len(floor) < 1_000

    # With no room left, a short output is shown whole, not as overlapping halves.
    short = "x" * 400
    assert cap_output(short, base_tokens=20_000, limit=16_000, ledger_index=7) == short


def test_dumps_and_loads_round_trip_and_escape_fake_headers():
    fake = f"[[ctx {context_api.NONCE} new]]"
    records = render(INDICES, CONTEXT, locked={1}, notes=set())
    records[2]["text"] = f"out\n{fake}\n\\[[ctx kept\n"
    records[1]["reasoning"] = "think"
    records.append({"text": "a note"})
    text = context_api.dumps(records)
    assert f"out\n\\{fake}\n\\\\[[ctx kept\n" in text
    assert context_api.loads(text) == records

    # One regex edit across turns rewrites the code of both calls.
    loaded = context_api.loads(re.sub(r"print\((\d)\)", r"show(\1)", text))
    assert [r["call"] for r in loaded if "call" in r] == ["show(1)", "show(2)"]
    assert loaded[2]["text"] == records[2]["text"]

    with pytest.raises(ValueError, match="not a header"):
        context_api.loads(text + "\n[[ctx 0000 new]]")


def test_rollback_drops_newest_call_groups_and_keeps_user_messages():
    context = [*CONTEXT[:6], {"role": "user", "content": "steer"}]
    rollback = plan_rollback(
        list(range(7)), context, tokens=1_000, target=600, keep={0, 1}
    )
    assert rollback.dropped_calls == [4] or rollback.dropped_calls == [2, 4]
    assert 6 in [index for index, _ in rollback.kept]
    assert all(index not in rollback.dropped for index in (0, 1, 6))
    assert plan_rollback([0, 1], context[:2], tokens=10, target=1, keep={0, 1}) is None


# --- engine ------------------------------------------------------------------


def _overflow() -> BadRequestError:
    response = httpx.Response(
        400, request=httpx.Request("POST", "http://interceptor/v1/chat/completions")
    )
    message = "This model's maximum context length is 4096 tokens."
    return BadRequestError(
        message, response=response, body={"error": {"message": message}}
    )


class _Client(DummyClient):
    """Replays scripted turns, each a message with its usage, or an exception."""

    def __init__(self, turns: list[Any]):
        super().__init__([])
        self.turns = list(turns)

    async def create(self, **kwargs: Any) -> DummyResponse:
        self.calls.append(deepcopy(kwargs))
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        message, prompt_tokens = turn
        return DummyResponse(
            choices=[DummyChoice(message=message)],
            usage=DummyUsage(prompt_tokens=prompt_tokens, completion_tokens=10),
        )


def _cell(code: str, id: str) -> DummyMessage:
    return DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": code}, id=id)])


def _config(split: bool = False, **policy: Any) -> RuntimeConfig:
    config = make_runtime_config(
        policy=ExecutionPolicy(
            compaction=policy.pop("compaction", False),
            context_edits=True,
            summarize_at_tokens=policy.pop("limit", 50_000),
            max_depth=0,
            **policy,
        )
    )
    if split:
        config = config.model_copy(
            update={
                "execution_command": (sys.executable, "-m", "rlm.execution"),
                "builtin_tools": ("ipython",),
            }
        )
    return config


EDIT = """\
ctx = await rlm.context.load()
big = next(r for r in ctx if r["role"] == "tool")
big["text"] = "short"
ctx.insert(len(ctx), {"text": "ledger: the big output said X"})
await rlm.context.save(ctx)
"""


@pytest.mark.parametrize("split", [False, True])
async def test_an_accepted_edit_becomes_the_next_context(session, split):
    client = _Client(
        [
            (_cell("print('X' * 3000)", "c1"), 100),
            (_cell(EDIT, "c2"), 900),
            (DummyMessage(content="done"), 300),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config(split))  # type: ignore

    result = await engine.run("read and tidy up")

    assert result.answer == "done"
    sent = client.calls[2]["messages"]
    roles = [m["role"] for m in sent]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant", "tool"]
    assert sent[3] == {"role": "tool", "tool_call_id": "c1", "content": "short"}
    assert "ledger: the big output said X" in sent[4]["content"]
    assert sent[5]["tool_calls"][0]["id"] == "c2"
    # The edit-only cell printed nothing: its result is the budget line and receipt.
    assert sent[6]["content"].startswith("\n\n[context: ~")
    assert "/50,000 tokens; ~" in sent[6]["content"]
    assert "[context edit applied: ~910 -> ~" in sent[6]["content"]
    assert "Managing your context" in sent[0]["content"]

    history = History(session.dir)
    reasons = [window.reason for window in history.windows]
    assert reasons == ["start", "edit"]
    original = history.windows[0].message_indices[3]
    assert history.messages[original]["content"].startswith("X" * 3000)
    (record,) = [e for e in history.events if e["type"] == "context_edit"]
    assert (record["dropped"], list(record["rewritten"].values())) == ([], [original])

    snapshot = engine.execution_snapshot()
    assert snapshot["metrics"]["num_context_edits"] == 1
    assert snapshot["limits"]["context_edits"] is True
    edges = snapshot["semantic_edges"]["edges"]
    into_last = {
        e["type"]
        for e in edges
        if e["target_request_id"] == edges[-1]["target_request_id"]
    }
    assert into_last == {"compaction", "context_edit"}
    await engine.aclose()


async def test_a_message_sent_mid_turn_outlives_an_edit_that_drops_everything(session):
    wipe = _cell(
        "ctx = await rlm.context.load()\n"
        "print('locked:', [r['text'] for r in ctx if r.get('locked')])\n"
        "ctx[:] = [{'text': 'note'}]\n"
        "await rlm.context.save(ctx)",
        "c1",
    )
    steers: list[asyncio.Task] = []

    class SteeringClient(_Client):
        async def create(self, **kwargs: Any) -> DummyResponse:
            if not self.calls:
                steers.append(asyncio.create_task(engine.steer("and answer this")))
                await asyncio.sleep(0)
            return await super().create(**kwargs)

    client = SteeringClient(
        [
            (_cell("print('working')", "c0"), 100),
            (wipe, 200),
            (DummyMessage(content="first answer"), 100),
            (wipe, 200),
            (DummyMessage(content="second answer"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    def users(call: int) -> list[str]:
        sent = client.calls[call]["messages"]
        return [m["content"] for m in sent if m["role"] == "user"]

    assert (await engine.prompt("first task")).answer == "first answer"
    assert await steers[0] == {"outcome": "injected"}
    after_edit = users(2)
    assert [t for t in after_edit if "note" not in t] == [
        "first task",
        "and answer this",
    ]
    assert (
        "locked: ['first task', 'and answer this']"
        in (client.calls[2]["messages"][-1]["content"])
    )

    # The next prompt is the current request, so the last one's messages can go.
    assert (await engine.prompt("second task")).answer == "second answer"
    assert [t for t in users(4) if "note" not in t] == ["second task"]
    await engine.aclose()


async def test_a_steer_from_a_failed_turn_is_part_of_the_next_request(session):
    wipe = _cell(
        "ctx = await rlm.context.load()\n"
        "ctx[:] = [{'text': 'note'}]\n"
        "await rlm.context.save(ctx)",
        "c1",
    )
    steers: list[asyncio.Task] = []
    failures = [RuntimeError("provider down")]

    class FailingClient(_Client):
        async def create(self, **kwargs: Any) -> DummyResponse:
            if not steers:
                steers.append(asyncio.create_task(engine.steer("and answer this")))
                await asyncio.sleep(0)
            elif failures:
                raise failures.pop()
            return await super().create(**kwargs)

    client = FailingClient(
        [
            (_cell("print('working')", "c0"), 100),
            (wipe, 200),
            (DummyMessage(content="first answer"), 100),
            (wipe, 200),
            (DummyMessage(content="second answer"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    def kept(call: int) -> list[str]:
        sent = client.calls[call]["messages"]
        users = [m["content"] for m in sent if m["role"] == "user"]
        return [text for text in users if "note" not in text]

    with pytest.raises(RuntimeError, match="provider down"):
        await engine.prompt("first task")
    assert await steers[0] == {"outcome": "injected"}

    assert (await engine.prompt("continue")).answer == "first answer"
    assert kept(2) == ["and answer this", "continue"]

    # Once a turn has answered it, the steer can go like any other message.
    assert (await engine.prompt("second task")).answer == "second answer"
    assert kept(4) == ["second task"]
    await engine.aclose()


@pytest.mark.parametrize(
    ("reply", "locked"),
    [("task A is done", ["task B"]), ("Let me check:", ["task A", "task B"])],
)
async def test_instructions_after_a_final_reply_start_a_new_request(
    session, monkeypatch, reply, locked
):
    client = _Client(
        [
            (DummyMessage(content=reply), 100),
            (
                _cell(
                    "ctx = await rlm.context.load()\n"
                    "print([r['text'] for r in ctx if r.get('locked')])",
                    "c1",
                ),
                200,
            ),
            (DummyMessage(content="task B is done"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore
    queue = [{"id": "b", "type": "queue", "content": "task B", "sender_id": "root"}]

    def take_instructions(self, invocation_id, *, include_queue=False):
        taken = list(queue) if include_queue else []
        if taken:
            queue.clear()
        return taken

    monkeypatch.setattr(
        "rlm.supervisor.SessionTreeSupervisor.take_instructions", take_instructions
    )
    assert (await engine.prompt("task A")).answer == "task B is done"
    printed = client.calls[2]["messages"][-1]["content"]
    assert [task for task in ("task A", "task B") if task in printed] == locked
    await engine.aclose()


async def test_dropping_tool_results_by_role_keeps_their_calls_with_stubs(session):
    code = (
        "ctx = await rlm.context.load()\n"
        "await rlm.context.save([r for r in ctx if r['role'] != 'tool'])\n"
    )
    client = _Client(
        [
            (_cell("print('X' * 3000)", "c1"), 100),
            (_cell(code, "c2"), 900),
            (DummyMessage(content="done"), 300),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    await engine.run("tidy up")

    sent = client.calls[2]["messages"]
    roles = [m["role"] for m in sent]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert sent[3]["tool_call_id"] == "c1"
    assert "removed by a context edit" in sent[3]["content"]
    repaired = "[context edit repaired: message(s) 3: tool results dropped"
    assert repaired in sent[5]["content"]
    await engine.aclose()


async def test_a_rejected_save_raises_in_the_cell_and_changes_nothing(session):
    code = (
        "ctx = await rlm.context.load()\n"
        "try:\n"
        "    await rlm.context.save([*ctx, {'i': 999}])\n"
        "except ValueError as error:\n"
        "    print('rejected:', error)\n"
    )
    client = _Client(
        [
            (_cell("print('x')", "c1"), 100),
            (_cell(code, "c2"), 200),
            (DummyMessage(content="done"), 300),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    await engine.run("try a bad edit")

    output = client.calls[2]["messages"][-1]["content"]
    assert "rejected:" in output and "not an editable message" in output
    assert [w.reason for w in History(session.dir).windows] == ["start"]
    assert engine.execution_snapshot()["metrics"]["num_context_edits_rejected"] == 1
    await engine.aclose()


def test_budget_line_reminds_as_the_context_fills(session):
    config = _config(limit=1_000)
    engine = RLMEngine(client=DummyClient([]), session=session, runtime_config=config)  # type: ignore

    def line(tokens: int, output: int = 10) -> str:
        return engine._budget_line(tokens, output, None, None)

    assert line(100) == "\n\n[context: ~100/1,000 tokens; ~0 fixed]"
    assert line(300).endswith("; past 25% of the limit]")
    assert line(310) == "\n\n[context: ~310/1,000 tokens; ~0 fixed]"
    assert "; past 50% of the limit: finish the step you are on" in line(600)
    assert "; past 75% of the limit: replace all but your last few turns" in line(760)
    assert "; close to the limit: replace all but your last few turns" in line(920)
    assert line(100) == "\n\n[context: ~100/1,000 tokens; ~0 fixed]"
    assert line(300).endswith("; past 25% of the limit]")
    # A large recent output widens the warning band.
    assert "close to the limit" in line(500, output=300)


DROP_ALL = (
    "ctx = await rlm.context.load()\nawait rlm.context.save([{'text': 'my note'}])\n"
)


async def test_edit_mode_compacts_at_the_limit_and_locks_the_summary(session):
    client = _Client(
        [
            (_cell("print('a')", "c1"), 100),
            (_cell("print('b')", "c2"), 900),
            (DummyMessage(content="SUMMARY of the task"), 900),
            (_cell(DROP_ALL, "c3"), 100),
            (DummyMessage(content="done"), 100),
        ]
    )
    config = _config(limit=500, compaction=True)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    result = await engine.run("keep printing")

    assert result.answer == "done"
    system = client.calls[0]["messages"][0]["content"]
    assert "replaces the whole context" in system
    assert "rolled back out of" not in system
    assert "cut to its head and tail" not in system
    # The summary request holds the turn that reached the limit.
    summarized = client.calls[2]["messages"]
    assert [m.get("tool_call_id") for m in summarized if m["role"] == "tool"] == [
        "c1",
        "c2",
    ]
    # Dropping everything keeps the summary: it is where the request now lives.
    after_edit = client.calls[4]["messages"]
    assert [m["role"] for m in after_edit[:3]] == ["system", "user", "user"]
    assert sum("SUMMARY of the task" in str(m["content"]) for m in after_edit) == 1
    assert sum("my note" in str(m["content"]) for m in after_edit) == 1

    metrics = engine.execution_snapshot()["metrics"]
    assert metrics["num_compactions"] == 1
    assert metrics["num_context_edits"] == 1
    assert metrics["num_context_rollbacks"] == 0
    reasons = [w.reason for w in History(session.dir).windows]
    assert reasons == ["start", "compaction", "edit"]
    await engine.aclose()


async def test_edit_mode_measures_the_edited_context_before_compacting(session):
    client = _Client(
        [
            (_cell("print('X' * 6000)", "c1"), 100),
            (_cell(EDIT, "c2"), 2_100),
            (DummyMessage(content="done"), 300),
        ]
    )
    config = _config(limit=2_000, compaction=True)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    assert (await engine.run("read and tidy up")).answer == "done"
    metrics = engine.execution_snapshot()["metrics"]
    assert (metrics["num_context_edits"], metrics["num_compactions"]) == (1, 0)
    await engine.aclose()


async def test_edit_mode_rolls_back_once_compactions_are_spent(session):
    client = _Client(
        [
            (_cell("print('a')", "c1"), 900),
            (DummyMessage(content="SUMMARY"), 900),
            (_cell("print('b')", "c2"), 900),
            (DummyMessage(content="done"), 100),
        ]
    )
    config = _config(limit=500, compaction=True, max_compactions=1)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    assert (await engine.run("go")).answer == "done"
    metrics = engine.execution_snapshot()["metrics"]
    assert metrics["num_compactions"] == 1
    assert metrics["num_context_rollbacks"] == 1
    assert any("SUMMARY" in str(m["content"]) for m in client.calls[3]["messages"])
    await engine.aclose()


async def test_provider_overflow_in_edit_mode_compacts_when_allowed(session):
    client = _Client(
        [
            (_cell("print('a')", "c1"), 100),
            _overflow(),
            (DummyMessage(content="SUMMARY"), 100),
            (DummyMessage(content="done"), 100),
        ]
    )
    config = _config(compaction=True)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    assert (await engine.run("go")).answer == "done"
    metrics = engine.execution_snapshot()["metrics"]
    assert (metrics["num_compactions"], metrics["num_context_rollbacks"]) == (1, 0)
    await engine.aclose()


async def test_an_output_that_would_overflow_is_cut_not_rolled_back(session):
    client = _Client(
        [
            (_cell("print('X' * 60_000)", "c1"), 45_000),
            (DummyMessage(content="done"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    result = await engine.run("print a lot")

    assert result.answer == "done"
    shown = client.calls[1]["messages"][-1]["content"]
    assert "cut to keep your context under its 50,000-token limit" in shown
    assert 45_000 + len(shown) // 4 < 50_000
    history = History(session.dir)
    assert "overflow_rollback" not in [w.reason for w in history.windows]
    index = int(shown.split("ledger message ")[1].split(".")[0])
    assert history.messages[index]["content"].count("X") == 60_000
    await engine.aclose()


async def test_an_output_near_the_limit_is_whole_when_the_engine_can_compact(session):
    client = _Client(
        [
            (_cell("print('X' * 6_000)", "c1"), 47_000),
            (DummyMessage(content="done"), 100),
        ]
    )
    config = _config(compaction=True)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    assert (await engine.run("print near the limit")).answer == "done"
    assert client.calls[1]["messages"][-1]["content"].count("X") == 6_000
    assert engine.execution_snapshot()["metrics"]["num_compactions"] == 0
    await engine.aclose()


async def test_rollback_at_the_limit_then_the_run_ends_without_an_edit(session):
    client = _Client(
        [
            (_cell("print('a')", "c1"), 100),
            (_cell("print('b')", "c2"), 900),
            (_cell("print('c')", "c3"), 900),
            (_cell("print('d')", "c4"), 900),
        ]
    )
    config = _config(limit=500, max_context_rollbacks=1)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    result = await engine.run("keep printing")

    assert engine.stop_reason == "compaction_failed"
    assert "no room was freed" in result.answer
    after_first = client.calls[2]["messages"]
    assert "rolled back out of it" in after_first[-1]["content"]
    assert "tokens are fixed" in after_first[-1]["content"]
    assert "re-running them unchanged" in after_first[-1]["content"]
    assert not any(m.get("tool_call_id") == "c2" for m in after_first)
    assert "final turn" in client.calls[3]["messages"][-1]["content"]

    history = History(session.dir)
    assert [w.reason for w in history.windows].count("overflow_rollback") == 2
    rollbacks = [e for e in history.events if e["type"] == "context_rollback"]
    assert [r["final_turn"] for r in rollbacks] == [False, True]
    edges = engine.execution_snapshot()["semantic_edges"]["edges"]
    assert "context_rollback" in {e["type"] for e in edges}
    assert engine.execution_snapshot()["metrics"]["num_context_rollbacks"] == 1
    await engine.aclose()


async def test_a_rolled_back_rewrite_traces_to_its_original_request(session):
    rewrite = (
        "ctx = await rlm.context.load()\n"
        "ctx[1]['call'] = 'print(1)'\n"
        "await rlm.context.save(ctx)\n"
    )
    client = _Client(
        [
            (_cell("print('X' * 3000)", "c1"), 100),
            (_cell(rewrite, "c2"), 900),
            (_cell("print('y')", "c3"), 100_000),
            (DummyMessage(content="done"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    await engine.run("go")

    edges = engine.execution_snapshot()["semantic_edges"]["edges"]
    rolled_back = {
        e["source_request_id"] for e in edges if e["type"] == "context_rollback"
    }
    assert edges[0]["source_request_id"] in rolled_back
    assert len(rolled_back) == 3
    await engine.aclose()


async def test_an_edit_does_not_restore_the_runs_rollbacks(session):
    drop = (
        "ctx = await rlm.context.load()\n"
        "await rlm.context.save([r for r in ctx if not r.get('runtime')])\n"
    )
    client = _Client(
        [
            (_cell("print('a')", "c1"), 100),
            (_cell("print('b')", "c2"), 900),
            (_cell(drop, "c3"), 100),
            (_cell("print('c')", "c4"), 900),
            (DummyMessage(content="done"), 100),
        ]
    )
    config = _config(limit=500, max_context_rollbacks=1)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    result = await engine.run("keep printing")

    assert result.answer == "done"
    metrics = engine.execution_snapshot()["metrics"]
    assert metrics["num_context_edits"] == 1
    assert metrics["num_context_rollbacks"] == 1
    assert "final turn" in client.calls[4]["messages"][-1]["content"]
    await engine.aclose()


async def test_provider_overflow_rolls_back_and_retries(session):
    client = _Client(
        [
            (_cell("print('a')", "c1"), 100),
            _overflow(),
            (DummyMessage(content="done"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    result = await engine.run("go")

    assert result.answer == "done"
    retried = client.calls[2]["messages"]
    assert not any(m.get("tool_call_id") == "c1" for m in retried)
    assert "rolled back out of it" in retried[-1]["content"]
    await engine.aclose()


async def test_a_failed_prompt_restores_the_context_from_before_the_edit(session):
    client = _Client(
        [
            (_cell("print('X' * 3000)", "c1"), 100),
            (_cell(EDIT, "c2"), 900),
            RuntimeError("provider down"),
            (DummyMessage(content="fine"), 100),
        ]
    )
    engine = RLMEngine(client=client, session=session, runtime_config=_config())  # type: ignore

    with pytest.raises(RuntimeError, match="provider down"):
        await engine.prompt("tidy")
    restored = session.messages
    assert [m["role"] for m in restored] == ["system"]

    assert (await engine.prompt("again")).answer == "fine"
    assert client.calls[-1]["messages"][: len(restored)] == restored
    await engine.aclose()
