"""The agent loop."""

from __future__ import annotations

import asyncio
import itertools
import io
import tokenize
import json
import re
import logging
import os
import time
import uuid
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from openai import APIStatusError, AsyncOpenAI
from typesafe_sdk import TypeSafeError

from rlm.client import (
    call_with_retries,
    extract_usage,
    make_client,
    model_call_headers,
    stream_completion,
)
from rlm.provenance import agent_input, runtime_event
from rlm.compaction import (
    CUT_REPLY_NOTE,
    TOOL_OUTPUT_MAX_BYTES,
    PINNED_PROMPT_NOTE,
    CompactionFailed,
    CompactionFormatViolation,
    REPL_NOTE,
    compactable,
    default_threshold,
    discover_context_window,
    drilldown_note,
    estimated_tokens,
    is_context_overflow,
    prompt_pointer_note,
    trim_summary_input,
    truncate_tool_output,
)
from rlm.config import RuntimeConfig
from rlm.harness import (
    EPISODE_CONTENT_CHARS,
    EPISODE_PROMPTS,
    SKILLS_DIR_ENV,
    HarnessView,
    build_view,
    episode_path,
    local_dir,
)
from rlm.harness_remote import BROKERED_ENV, REMOTE_ENV
from rlm.skills_sync import WORKER_DIR_NAME
from rlm.semantic import Compaction, SemanticEdgeTracker
from rlm.mcp import MCPServer, validate_mcp_servers
from rlm.prompt import (
    NEW_SKILLS_LOAD_HINT,
    NEW_SKILLS_NOTICE,
    build_system_prompt,
    new_skill_line,
    render_harness,
    resolve_prompts,
)
from rlm.refine_judge import RefineJudge, build_evidence
from rlm.refinement import (
    AUTO_REFINE_NOTE,
    RefinementFailed,
    RefinementRejected,
    RefinementResult,
    apply_proposal,
    baseline_of,
    find_result,
    load_history,
    notice_text,
    parse_proposal,
    refine_prompt,
    rollback_proposal,
)
from rlm.session import Session
from rlm.staircase import Block, Staircase, select_tail
from rlm.skills import enable_builtin_skills
from rlm.supervisor import SessionTreeSupervisor
from rlm.tools import (
    SKILLS_ROOT,
    BuiltinTool,
    IPythonREPL,
    SkillDoc,
    ToolContext,
    ToolOutcome,
    discover_skill_docs,
    discover_skills,
    get_active_builtin_tools,
    get_builtin_tool,
    get_installed_skills,
)
from rlm.types import (
    CompactionApplied,
    ProgrammaticToolCallStats,
    RefinementApplied,
    RefinementDeclined,
    RefinementJudged,
    RLMMetrics,
    RLMResult,
    TokenUsage,
)

logger = logging.getLogger(__name__)


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"invalid JSON constant: {constant}")


def _parse_tool_call_args(raw: str) -> tuple[dict | None, dict | None]:
    """Parse a tool-call arguments blob. Returns (args, error_info).

    Accepts strict JSON objects only. Errors return (None, error_info), where
    error_info contains ``_parse_error`` and ``_raw`` for logging.
    """
    try:
        args = json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        return None, {
            "_parse_error": f"{exc.msg} at line {exc.lineno} column {exc.colno}",
            "_raw": raw,
        }
    except (TypeError, ValueError) as exc:
        return None, {"_parse_error": str(exc), "_raw": raw}
    if not isinstance(args, dict):
        return None, {
            "_parse_error": f"expected JSON object, got {type(args).__name__}",
            "_raw": raw,
        }
    return args, None


def _invalid_tool_call_feedback(name: str, error: dict, max_bytes: int) -> str:
    raw = error["_raw"]
    text = raw if isinstance(raw, str) else json.dumps(raw)
    preview = truncate_tool_output(text, max_bytes)
    source = "Original arguments"
    if preview != text:
        source += " (full text in messages.jsonl under tool_calls[].args._raw)"
    return (
        f"Error: invalid JSON arguments for tool '{name}': {error['_parse_error']}\n"
        "The call was skipped. The {} in the call history is a placeholder. "
        f"Retry with a complete JSON object.\n{source}:\n{preview}"
    )


def _new_tokens(response, usage: TokenUsage) -> int:
    """One call's contribution to the tree budget: completion + uncached prompt tokens.
    The cached context prefix re-billed on every call is not new work; a provider that
    reports no cache detail counts the full prompt (conservative)."""
    details = getattr(getattr(response, "usage", None), "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return max(usage.prompt_tokens - cached, 0) + usage.completion_tokens


def _side_reply_text(response: Any) -> str:
    """The usable text of a compaction side reply. Only a complete, tool-free reply's
    final text counts: a reply that lives entirely in the reasoning channel is empty
    and gets resampled like any other empty one."""
    choice = response.choices[0]
    message = choice.message
    text = (message.content or "").strip()
    if choice.finish_reason == "stop" and not message.tool_calls:
        return text
    return ""


def _last_assistant_text(messages: list[dict]) -> str:
    """The most recent non-empty assistant content, for a graceful capped stop."""
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return ""


WAIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "wait",
        "description": "Suspend inference until a new inbox event, parent instruction, or timeout. The IPython kernel remains free. This is a yield boundary for queued parent instructions. Unread events already announced do not wake this wait again.",
        "parameters": {
            "type": "object",
            "properties": {
                "timeout": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 300,
                    "description": "Maximum seconds to wait; default 300.",
                }
            },
            "additionalProperties": False,
        },
    },
}


MAX_EMPTY_REPLY_NUDGES = 2
EMPTY_REPLY_NUDGE = (
    "Your last reply was empty (no text and no tool call). Continue the task: call a "
    "tool, or state your final answer in plain text."
)

# Allow one continuation nudge for a plan-like reply without a tool call.
MAX_PLAN_REPLY_NUDGES = 1

# Per-prompt limit for string-delimiter hints.
MAX_QUOTE_NESTING_HINTS = 2
_QUOTE_NESTING_RE = re.compile(r"Cell In\[\d+\][\s\S]{0,400}?SyntaxError: ")
_TRIPLE_QUOTE_RE = re.compile(r"\"\"\"|'''")
# A plain-quoted string that runs past its line: a heredoc or multi-line command pasted into
# `run("...")`.
_PLAIN_MULTILINE_RE = re.compile(r"[\"'][^\"'\n]*\n")
QUOTE_NESTING_HINT = (
    "That SyntaxError comes from program text nested inside a Python string literal. Pick a "
    'delimiter the text does not contain: r"""...""" for source with \'\'\' or backslashes, '
    "r'''...''' for source with \"\"\", or \"\\n\".join([...]) for both; for existing files use "
    "the edit tool with short old_str/new_str hunks."
)
MULTILINE_COMMAND_HINT = (
    "That SyntaxError comes from a multi-line command inside a plain-quoted Python string. "
    "Write multi-line commands (heredocs, python -c, scripts) as a triple-quoted raw string: "
    "r'''...''' (or r\"\"\"...\"\"\" when the text contains '''), so quotes, backslashes and "
    "newlines inside need no escaping."
)
PLAN_REPLY_NUDGE = (
    "Your last reply reads as a plan, not a final answer, and made no tool call. If the "
    "task is complete, state what you changed; otherwise continue with the next action."
)
_PLAN_OPENER_RE = re.compile(
    r"^(Let me|Let's|I'll|I will|Now let me|Now I|Next,? I|First,? I|I need to|I should)\b"
)


def _looks_like_plan(text: str) -> bool:
    """A short reply that opens like a next step, or any reply that ends in a colon."""
    stripped = text.strip()
    if not stripped:
        return False
    return stripped.endswith(":") or (
        len(stripped) < 300 and bool(_PLAN_OPENER_RE.match(stripped))
    )


@dataclass
class _Pass:
    """A refinement pass's outcome: the applied result, why it declined, or why it
    failed."""

    result: RefinementResult | None = None
    declined: str | None = None
    failed: str | None = None


def _judge_summary(record: dict[str, Any]) -> RefinementJudged | None:
    judge = record.get("judge")
    if judge is None:
        return None
    return RefinementJudged(
        would_refine=None if "error" in judge else judge["gate_decision"],
        input_tokens=sum(
            call.get("input_tokens") or 0 for call in judge.get("usage", {}).values()
        ),
    )


def _pass_summary(entry: dict[str, Any]) -> dict[str, Any]:
    """A pass's ledger record without what it put in the conversation."""
    return {
        key: value
        for key, value in entry.items()
        if key not in ("message", "provenance", "rebuilt_window")
    }


class RLMEngine:
    def __init__(
        self,
        *,
        cwd: str | None = None,
        session: Session | None = None,
        client: AsyncOpenAI | None = None,
        mcp_servers: dict[str, MCPServer] | None = None,
        runtime_config: RuntimeConfig | None = None,
        supervisor: SessionTreeSupervisor | None = None,
        invocation_id: str | None = None,
        semantic_edges: SemanticEdgeTracker | None = None,
        parent_session_id: str | None = None,
        spawned_by_request_id: str | None = None,
    ):
        if runtime_config is None:
            raise ValueError(
                "RLMEngine requires an explicit runtime_config: standalone "
                "environment configuration was removed (rlm is consumed via "
                "the ACP runtime contract; children inherit in-memory)."
            )
        self.runtime_config = runtime_config
        config = self.runtime_config
        self.model = config.model
        # The kernel starts in cwd and then chdirs to it, so a relative path would
        # resolve twice. execution_cwd is a path on the worker, used as given.
        self.cwd = config.execution_cwd or (
            str(Path(cwd).resolve()) if cwd else os.getcwd()
        )
        self.exec_timeout = config.policy.exec_timeout
        self.training_mode = config.policy.training_mode
        self.max_total_turns = config.policy.max_total_turns
        self.max_tool_output_bytes = config.policy.max_tool_output_bytes
        self.compaction = config.policy.compaction
        self.summarize_at_tokens = config.policy.summarize_at_tokens
        self.summary_budget_tokens = config.policy.summary_budget_tokens
        self.context_window: int | None = None
        self.max_compactions = config.policy.max_compactions
        self.max_compaction_attempts = (
            1 if self.training_mode else config.policy.max_compaction_attempts
        )
        self._staircase = Staircase(config.policy.compaction_fanout)
        self.compaction_tail_tokens = config.policy.compaction_tail_tokens
        self.compaction_prompt_tokens = config.policy.compaction_prompt_tokens
        self.system_prompt_path = config.system_prompt_path
        self.append_to_system_prompt = config.resolved_append_to_system_prompt
        self.prompts = resolve_prompts(config.prompt_overrides)
        self.max_depth = config.policy.max_depth
        self.depth = config.invocation.depth
        self.allow_git = config.policy.allow_git
        self.vision = config.policy.vision
        self.network_guidance = config.policy.network_guidance
        self.harness_config = config.harness
        self._harness: HarnessView | None = None
        self._skills_dir = (
            str(SKILLS_ROOT)
            if config.harness.enabled and config.harness.author_skills
            else None
        )

        # Task MCP tool servers to expose as IPython skills.
        self.mcp_servers = validate_mcp_servers(mcp_servers or {})

        # Built-in skills and tool set for this run, from the runtime contract.
        self.skills = list(config.skills)
        self.builtin_tools = config.builtin_tools
        self.kernel_env = dict(config.kernel_env)
        self.max_tokens = config.policy.max_tokens

        self._owns_client = client is None
        self.client = client or make_client(config.provider)
        self.session = session
        self._supervisor = supervisor
        self._invocation_id = invocation_id or (
            supervisor.root_id if supervisor is not None else uuid.uuid4().hex
        )
        self._semantic_edges = semantic_edges or (
            supervisor.semantic_edges
            if supervisor is not None
            else SemanticEdgeTracker()
        )
        self._semantic_edges.register_session(
            self._invocation_id,
            parent_session_id=parent_session_id,
            spawned_by_request_id=spawned_by_request_id,
        )
        self._owns_supervisor = False
        self._total_usage = TokenUsage()
        # Engine-local tree-cap accounting. No supervisor exists when nothing needs
        # brokering (max_depth=0, no MCP, no search); that session is a one-engine
        # tree, so its own counters are the tree totals.
        self._own_turns = 0
        self._own_new_tokens = 0
        self._last_handoff_summary: str | None = None
        self._last_prompt_tokens = 0
        self._last_good = 0
        """Message count of the newest state that passed a threshold check - by
        definition a state with a full reserve of room, so a checkpoint over it fits."""
        self._compacted = False
        self._last_call_id: str | None = None
        self._last_request_id: str | None = None
        self._task_text = ""

        # Continual harness refinement bookkeeping.
        self._refinement_count = 0
        self._refinement_records: list[dict[str, Any]] = []
        self._turns_since_refine_review = 0
        self._last_refine_review_at: float | None = None
        # Blocks the latest compaction produced, pending an auto-refine review.
        self._compact_refine_blocks: list[Block] | None = None
        # Stable message index where the next review's evidence starts.
        self._review_mark = 0
        judge = config.harness.refine_judge
        self._refine_judge = (
            RefineJudge(judge)
            if judge is not None and config.harness.enabled and self.depth == 0
            else None
        )

        # Metrics
        self._metrics = RLMMetrics()
        self._metrics._sub_rlm_enabled = self.max_depth > 0

        self._tool_state: dict[str, object] = {}

        # IPython REPL (started lazily in single-agent execution)
        self._repl: IPythonREPL | None = None
        self._steering_active = False
        self._steering_pending: list[tuple[str, str | None, asyncio.Future]] = []
        self._steering_ids: dict[str, tuple[str, asyncio.Future]] = {}
        self._steering_applied: list[tuple[int, dict]] = []
        self._steering_ready = asyncio.Event()
        self._pending_kernel_notices: list[str] = []
        self._prompt_kernel_notices: list[str] = []
        # The SKILL.md paths known to this agent: listed in its system prompt's Skills
        # section or announced since. Announced lines are kept through compaction until
        # the prompt is rebuilt.
        self._known_skills: frozenset[str] = frozenset()
        self._new_skill_lines: list[str] = []

        # Where the current branch (the context since the last compaction) begins:
        # its first turn, ledger message index, and context window. A compaction
        # closes the branch into a staircase block covering these ranges.
        self._branch_start_turn: int = 0
        self._branch_first_index: int = 0
        self._branch_first_window: int = 0
        # The latest prompt (ledger index and message), kept verbatim across
        # compaction so the task never has to be reconstructed from a summary.
        self._pinned_prompt: tuple[int, dict] | None = None
        # The first line of every prompt, for the episode written at close.
        self._prompt_lines: list[str] = []
        self._started_at = time.time()

        self._active_tools: list[BuiltinTool] = []
        self._active_tool_schemas: list[dict] = []
        self._turn = 0
        self._empty_reply_nudges = 0
        self._plan_reply_nudges = 0
        self._quote_nesting_hints = 0
        self._last_answer = ""
        self._has_result = False
        self._started = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    def _ensure_session(self):
        """Create session if not set."""
        if self.session is not None:
            return
        session_dir = os.environ.get("RLM_SESSION_DIR")
        self.session = Session(session_dir)

    @property
    def stop_reason(self) -> str:
        """Reason the most recent prompt stopped."""
        return self._metrics.stop_reason

    async def run(self, prompt: str) -> RLMResult:
        """Run a single agent loop to completion."""
        try:
            return await self.prompt(prompt)
        finally:
            await self.aclose()

    async def steer(self, text: str, message_id: str | None = None) -> dict:
        """Insert a user message at the next model boundary without cancelling tools."""
        if message_id is not None and message_id in self._steering_ids:
            previous, receipt = self._steering_ids[message_id]
            if previous != text:
                raise ValueError("steering message ID reused with different content")
            return await asyncio.shield(receipt)
        if not self._steering_active:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        receipt = asyncio.get_running_loop().create_future()
        if message_id is not None:
            self._steering_ids[message_id] = (text, receipt)
        self._steering_pending.append((text, message_id, receipt))
        self._steering_ready.set()
        return await asyncio.shield(receipt)

    def _apply_steering(self) -> None:
        while self._steering_pending:
            text, message_id, receipt = self._steering_pending[0]
            message = {"role": "user", "content": text}
            index = self.session.log(
                {
                    "type": "user",
                    "turn": self._turn,
                    "content": text,
                    "message": message,
                    "steering_id": message_id,
                },
                in_context=True,
            )
            self._steering_applied.append((index, message))
            self._last_good = len(self.session.messages)
            self._steering_pending.pop(0)
            receipt.set_result({"outcome": "injected"})
        self._steering_ready.clear()

    async def _wait_for_events(self, timeout: float) -> str:
        events = asyncio.create_task(
            self._supervisor.wait_for_events(self._invocation_id, timeout)
        )
        steering = asyncio.create_task(self._steering_ready.wait())
        try:
            done, _ = await asyncio.wait(
                (events, steering), return_when=asyncio.FIRST_COMPLETED
            )
            return (
                events.result()
                if events in done
                else "A new user message is available."
            )
        finally:
            events.cancel()
            steering.cancel()
            await asyncio.gather(events, steering, return_exceptions=True)

    async def prompt(
        self,
        prompt: str,
        *,
        message_type: str = "user",
        event_ids: list[str] | None = None,
        refine: dict | None = None,
    ) -> RLMResult:
        """Run one user turn while accepting steering at model boundaries."""
        if self._steering_active:
            raise RuntimeError("a prompt is already running")
        self._steering_active = True
        self._steering_applied = []
        try:
            return await self._prompt(
                prompt, message_type=message_type, event_ids=event_ids, refine=refine
            )
        finally:
            self._steering_active = False
            for _, message_id, receipt in self._steering_pending:
                if message_id is not None:
                    self._steering_ids.pop(message_id, None)
                receipt.set_result(
                    {"outcome": "promptRequired", "reason": "noRunningTurn"}
                )
            self._steering_pending.clear()
            self._steering_ready.clear()

    async def _prompt(
        self,
        prompt: str,
        *,
        message_type: str = "user",
        event_ids: list[str] | None = None,
        refine: dict | None = None,
    ) -> RLMResult:
        """Run one user turn while preserving conversation and kernel state.

        ``refine`` (``instructions``, ``global_``, ``rollback_id``, ``review``,
        ``focus``) runs a host-requested harness refinement before the turn; with an
        empty prompt the refinement is the whole turn and its notice (or the review's
        decline) is the answer.
        """
        if self._closed or self._close_task is not None:
            raise RuntimeError("RLM engine is closed")
        self._empty_reply_nudges = 0  # the nudge budget is per user turn
        self._plan_reply_nudges = 0
        self._quote_nesting_hints = 0

        if self.session is not None:
            self.session.check_writable()

        if self.depth > self.max_depth:
            answer = f"[depth limit {self.max_depth} reached, cannot start]"
            self._metrics.stop_reason = "depth_limit"
            self._last_answer = answer
            self._has_result = True
            return RLMResult(
                answer=answer,
                turns=0,
                session_dir=self.session.dir if self.session is not None else None,
            )

        self._has_result = False
        self._prompt_kernel_notices = []
        if prompt.strip():
            self._task_text = prompt
            if message_type != "supervisor_notification":
                self._prompt_lines.append(prompt.strip().splitlines()[0][:80])

        if not self._started:
            try:
                await self._start(prompt)
            except BaseException as exc:
                self._metrics.stop_reason = (
                    "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
                )
                raise
        messages_before = self.session.messages
        last_good_before = self._last_good
        branch_start_before = self._branch_start_turn
        branch_first_before = (self._branch_first_index, self._branch_first_window)
        staircase_before = self._staircase.snapshot()
        pinned_before = self._pinned_prompt
        skills_before = (self._known_skills, list(self._new_skill_lines))
        compacted_before = self._compacted
        semantic_edges_before = self._semantic_edges.checkpoint(self._invocation_id)
        turn_before = self._turn
        usage_before = TokenUsage(
            prompt_tokens=self._total_usage.prompt_tokens,
            completion_tokens=self._total_usage.completion_tokens,
        )
        self._metrics.stop_reason = ""
        prompt_id = uuid.uuid4().hex
        context_before = list(self.session.context_indices)
        message = {"role": "user", "content": prompt}
        provenance = None
        if message_type == "supervisor_notification":
            message, provenance = runtime_event("notice", prompt)
        elif message_type == "parent_message" or self.depth > 0:
            parent_id = self._supervisor.agent_context(self._invocation_id)["parent_id"]
            message, provenance = agent_input(
                prompt, agent=parent_id, kind="instruction"
            )
        try:
            if refine is not None:
                if self._harness is None:
                    raise ValueError(
                        "the continual harness is disabled for this session"
                    )
                refined = await self._refine(
                    trigger="host",
                    instructions=refine.get("instructions"),
                    global_=refine.get("global_", False),
                    rollback_id=refine.get("rollback_id"),
                    gate=refine.get("review", False),
                    focus=refine.get("focus", False),
                )
            if refine is not None and not prompt.strip():
                self._metrics.stop_reason = "refined"
                if refined.result is not None:
                    answer = notice_text(refined.result)
                elif refined.declined is not None:
                    answer = f"[refinement declined: {refined.declined}]"
                else:
                    answer = f"[refinement failed: {refined.failed}]"
                result = RLMResult(answer=answer, session_dir=self.session.dir)
            else:
                self.session.log(
                    {
                        "id": prompt_id,
                        "type": message_type,
                        **({"event_ids": event_ids} if event_ids else {}),
                        "turn": self._turn,
                        "content": prompt,
                        "message": message,
                        **({"provenance": provenance} if provenance else {}),
                    },
                    in_context=True,
                )
                if message_type != "supervisor_notification":
                    self._pinned_prompt = (self.session.message_count - 1, message)
                self._last_good = len(self.session.messages)
                result = await self._run_loop()
        except BaseException as exc:
            self._pending_kernel_notices.extend(self._prompt_kernel_notices)
            attempted_turns = self._turn - turn_before
            try:
                try:
                    self.session.log(
                        {
                            "type": "prompt_rollback",
                            "prompt_id": prompt_id,
                            "start_turn": turn_before,
                            "attempted_turns": attempted_turns,
                            "reason": "cancelled"
                            if isinstance(exc, asyncio.CancelledError)
                            else "error",
                        }
                    )
                finally:
                    self.session.replace_context(
                        messages_before
                        + [message for _, message in self._steering_applied],
                        reason="rollback",
                        indices=context_before
                        + [index for index, _ in self._steering_applied],
                    )
            finally:
                self._last_good = (
                    len(self.session.messages)
                    if self._steering_applied
                    else last_good_before
                )
                self._compacted = compacted_before
                self._branch_start_turn = branch_start_before
                self._branch_first_index, self._branch_first_window = (
                    branch_first_before
                )
                self._staircase.restore(staircase_before)
                self._pinned_prompt = pinned_before
                self._known_skills, self._new_skill_lines = skills_before
                self._semantic_edges.restore(self._invocation_id, semantic_edges_before)
                self._turn = turn_before
                self._metrics.stop_reason = (
                    "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
                )
            raise
        result.usage = TokenUsage(
            prompt_tokens=self._total_usage.prompt_tokens - usage_before.prompt_tokens,
            completion_tokens=(
                self._total_usage.completion_tokens - usage_before.completion_tokens
            ),
        )
        result.turns = self._turn - turn_before
        self._last_answer = result.answer
        self._has_result = True
        return result

    async def _start(self, prompt: str) -> None:
        """Initialize the session, tools, conversation, and persistent kernel."""

        self._active_tools = get_active_builtin_tools(
            self.exec_timeout, self.builtin_tools
        )
        if self.runtime_config.split_execution:
            from rlm.execution import validate_tools

            validate_tools(tool.name for tool in self._active_tools)
        self._active_tool_schemas = [tool.schema() for tool in self._active_tools]

        if self.compaction:
            self.context_window = await discover_context_window(self.client, self.model)
            if self.summarize_at_tokens is None and self.context_window is not None:
                self.summarize_at_tokens = default_threshold(
                    self.context_window, self.summary_budget_tokens
                )

        self._ensure_session()

        self.session.write_meta(
            session_id=self.session.dir.name,
            model=self.model,
            depth=self.depth,
            status="running",
            start_time=time.time(),
            prompt_preview=prompt[:200],
            cwd=self.cwd,
        )
        # Credential-free built-ins run locally; privileged skills are brokered.
        local_skills = [name for name in self.skills if name != "search"]
        enable_builtin_skills(local_skills, self.session.dir)
        broker_endpoint = None
        if (
            self._supervisor is not None
            or any(tool.name == "ipython" for tool in self._active_tools)
            or self.depth < self.max_depth
            or self.mcp_servers
            or "search" in self.skills
        ):
            if self._supervisor is None:
                self._supervisor = SessionTreeSupervisor(
                    root_session=self.session,
                    runtime_config=self.runtime_config,
                    cwd=self.cwd,
                    mcp_servers=self.mcp_servers,
                    root_invocation_id=self._invocation_id,
                    semantic_edges=self._semantic_edges,
                )
                self._owns_supervisor = True
            try:
                await self._supervisor.start()
                broker_endpoint = self._supervisor.endpoint_for(self._invocation_id)
                if any(tool.name == "ipython" for tool in self._active_tools):
                    self._active_tool_schemas.append(WAIT_SCHEMA)
                if self.mcp_servers or "search" in self.skills:
                    reserved_names = {
                        "rlm",
                        *local_skills,
                        *discover_skills(skills_dir=self._skills_dir),
                    }
                    brokered_skills = self._supervisor.write_brokered_skill_modules(
                        self.session.dir, reserved_names
                    )
                    logger.info(
                        "rlm: exposed %d supervisor-owned skill(s) - %s",
                        len(brokered_skills),
                        ", ".join(brokered_skills),
                    )
            except BaseException:
                if self._owns_supervisor:
                    await self._supervisor.aclose()
                    self._supervisor = None
                    self._owns_supervisor = False
                raise

        harness_dirs: dict[str, str] = {}
        if self.harness_config.enabled:
            ancestors = list(self.runtime_config.invocation.ancestor_harness_dirs)
            self._harness = build_view(
                local_dir(self.session.dir),
                global_dir=self.harness_config.global_dir,
                ancestor_dirs=ancestors,
            )
            # The kernel reaches the stores through the broker.
            harness_dirs[BROKERED_ENV] = "1"
            if self.runtime_config.split_execution:
                # The worker names its own mirrored skills directory.
                harness_dirs[REMOTE_ENV] = "1"
            else:
                harness_dirs[SKILLS_DIR_ENV] = self._skills_dir or ""

        repl_type = IPythonREPL
        repl_options = {}
        if self.runtime_config.split_execution:
            from rlm.execution import RemoteREPL

            repl_type = RemoteREPL
            repl_options["command"] = self.runtime_config.execution_command
            repl_options["tcp"] = self.runtime_config.execution_tcp
            repl_options["tools"] = [tool.name for tool in self._active_tools]
            repl_options["skills_root"] = SKILLS_ROOT
            repl_options["write_back"] = self._skills_dir is not None
        self._repl = repl_type(
            **repl_options,
            cwd=self.cwd,
            session=self.session,
            kernel_env=self.kernel_env,
            depth=self.depth,
            max_depth=self.max_depth,
            broker_endpoint=broker_endpoint,
            exec_timeout=self.exec_timeout,
            allow_git=self.allow_git,
            harness_dirs=harness_dirs,
            skills_dir=self._skills_dir,
        )
        try:
            startup = asyncio.create_task(self._repl.run_in_thread(self._repl.start))
            cancelled = False
            while True:
                try:
                    await asyncio.shield(startup)
                    break
                except asyncio.CancelledError:
                    if startup.done():
                        raise
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            if (
                self.runtime_config.split_execution
                and self.depth == 0
                and self._supervisor is not None
            ):
                # The root's worker lives for the session, so the session's jobs and
                # services run through it, wherever an agent started them.
                self._supervisor.attach_host(self._repl.host_call)

            self._install_system_prompt(prompt)
            self._last_good = len(self.session.messages)
            self._branch_first_index = self.session.message_count
            self._branch_first_window = self.session.window
            self._started = True
        except BaseException:
            self._repl.shutdown()
            self._repl = None
            if self._owns_supervisor and self._supervisor is not None:
                await self._supervisor.aclose()
                self._supervisor = None
                self._owns_supervisor = False
            raise

    def _publish_agent_step(self, start: int) -> None:
        if self._supervisor is not None:
            self._supervisor.agent_step(self._invocation_id, start)

    def _note_quote_nesting(self, tool_output: str, code: str) -> None:
        """Hint on malformed string literals in the cell, within a per-prompt budget."""
        if (
            self._supervisor is None
            or self._quote_nesting_hints >= MAX_QUOTE_NESTING_HINTS
            or not _QUOTE_NESTING_RE.search(tool_output or "")
        ):
            return
        broken_string = False
        previous = None
        try:
            for token in tokenize.generate_tokens(io.StringIO(code).readline):
                if token.type == tokenize.ERRORTOKEN and token.string in {"'", '"'}:
                    broken_string = True
                if (
                    previous is not None
                    and previous.type == tokenize.STRING
                    and token.type == tokenize.NAME
                    and previous.end == token.start
                ):
                    broken_string = True
                previous = token
        except tokenize.TokenError as exc:
            broken_string |= "string" in str(exc)
        except (IndentationError, SyntaxError):
            return
        if not broken_string:
            return
        if _TRIPLE_QUOTE_RE.search(code or ""):
            text = QUOTE_NESTING_HINT
        elif "\n" in (code or "") and _PLAIN_MULTILINE_RE.search(code or ""):
            text = MULTILINE_COMMAND_HINT
        else:
            return  # an ordinary Python mistake, not literal nesting
        self._quote_nesting_hints += 1
        self._supervisor.hint(self._invocation_id, "quote-nesting", text)

    def _deliver_kernel_notices(self) -> None:
        if self._repl is None:
            return
        notices = self._pending_kernel_notices + self._repl.take_recovery_notices()
        self._pending_kernel_notices = []
        for notice in notices:
            message, provenance = runtime_event("recovery", notice)
            self.session.log(
                {
                    "type": "kernel_recovery",
                    "message": message,
                    "provenance": provenance,
                },
                in_context=True,
            )
            self._prompt_kernel_notices.append(notice)

    def _announce_new_skills(self) -> None:
        """Tell the model about skills added under the skills root since its system
        prompt was built, once each: the prompt is not rebuilt just to list them."""
        new = [
            doc
            for doc in discover_skill_docs(SKILLS_ROOT)
            if doc.location not in self._known_skills
        ]
        if not new:
            return
        self._known_skills |= {doc.location for doc in new}
        lines = [new_skill_line(self._kernel_skill_doc(doc)) for doc in new]
        self._new_skill_lines.extend(lines)
        text = NEW_SKILLS_NOTICE % {"skills": "\n".join(lines)}
        if self._skills_dir is not None:
            text += "\n" + NEW_SKILLS_LOAD_HINT
        message, provenance = runtime_event("skills", text)
        self.session.log(
            {"type": "skills_notice", "message": message, "provenance": provenance},
            in_context=True,
        )

    def _deliver_supervisor_input(
        self, *, include_queue: bool = False, notify: bool = True
    ) -> bool:
        if self._supervisor is None:
            return False
        instructions = self._supervisor.take_instructions(
            self._invocation_id, include_queue=include_queue
        )
        for event in instructions:
            message, provenance = agent_input(
                event["content"],
                agent=event.get("sender_id"),
                kind="steer" if event.get("type") == "steer" else "instruction",
            )
            self.session.log(
                {
                    "type": "parent_message",
                    "event_id": event["id"],
                    "message": message,
                    "provenance": provenance,
                },
                in_context=True,
            )
        if notify:
            notice = self._supervisor.inbox_notice(self._invocation_id)
            if notice:
                message, provenance = runtime_event(
                    "notice",
                    notice["text"],
                    unread=notice["unread"],
                    hints=notice["hints"],
                    error="true" if notice["error"] else None,
                )
                self.session.log(
                    {
                        "type": "supervisor_notification",
                        "message": message,
                        "provenance": provenance,
                    },
                    in_context=True,
                )
        if instructions:
            self._last_good = len(self.session.messages)
        return bool(instructions)

    async def _run_loop(self) -> RLMResult:
        if not self._started:
            raise RuntimeError("RLM engine is not started")

        final_text = ""
        # Cap-stop salvage looks only at messages produced by THIS prompt, so a later
        # prompt on an already-capped session can't replay a stale prior answer.
        salvage_from = len(self.session.messages)
        self._last_handoff_summary = None

        for turn in itertools.count(self._turn):
            messages = self.session.messages
            # Cap checks run before the turn is counted, so a capped stop reports the
            # true number of model calls; the final answer falls back to this prompt's
            # last assistant text, then a compaction handoff summary, then a marker —
            # a capped sub-agent still hands its parent something.
            if capped := self._spent_tree_cap():
                self._metrics.stop_reason = capped
                final_text = (
                    _last_assistant_text(messages[salvage_from:])
                    or self._last_handoff_summary
                    or (
                        "[turn budget reached]"
                        if capped == "max_total_turns"
                        else "[token budget reached]"
                    )
                )
                break
            self._apply_steering()
            self._deliver_kernel_notices()
            self._deliver_supervisor_input()
            await self._refine_at_boundary()
            self._announce_new_skills()
            messages = self.session.messages
            self._turn = turn + 1
            try:
                response, usage = await self._complete(messages, turn)
            except CompactionFailed as error:
                # The context is exhausted and could not be summarized: end the run
                # cleanly with what the conversation holds - still a trainable sample.
                self._metrics.stop_reason = (
                    "format_violation"
                    if isinstance(error, CompactionFormatViolation)
                    else "compaction_failed"
                )
                final_text = "[context exhausted: compaction failed]"
                break
            call_id = self._last_call_id

            self._metrics.turns_since_last_compaction = (
                turn + 1 - self._branch_start_turn
            )

            msg = response.choices[0].message
            msg_dict = msg.model_dump(exclude_none=True)
            msg_dict.setdefault("content", "")

            if (
                self._ran_into_window(response.choices[0].finish_reason, usage)
                and self._can_compact()
                and self._spent_tree_cap() is None
                and not (
                    self.max_tokens
                    and self._total_usage.completion_tokens >= self.max_tokens
                )
            ):
                # The reply stays in the conversation, minus any tool call it was cut
                # off in, and the summary carries it into the next window.
                msg_dict.pop("tool_calls", None)
                step_start = self.session.message_count
                self.session.log_assistant(turn, None, msg_dict)
                self._publish_agent_step(step_start)
                try:
                    await self._compact_branch(
                        self.session.messages,
                        turn,
                        context_tokens=usage.total,
                        cut_reply=True,
                    )
                except CompactionFailed as error:
                    self._metrics.stop_reason = (
                        "format_violation"
                        if isinstance(error, CompactionFormatViolation)
                        else "compaction_failed"
                    )
                    final_text = "[context exhausted: compaction failed]"
                    break
                continue

            # Log assistant message; parse tool-call args once, reuse below.
            tool_calls_log: list[dict] | None = None
            parsed_args: list[dict | None] = []
            if msg.tool_calls:
                tool_calls_log = []
                dumped_calls = msg_dict.get("tool_calls") or []
                for idx, tc in enumerate(msg.tool_calls):
                    args, err = _parse_tool_call_args(tc.function.arguments)
                    parsed_args.append(args)
                    tool_calls_log.append(
                        {
                            "name": tc.function.name,
                            "args": err if args is None else args,
                        }
                    )
                    if args is None and idx < len(dumped_calls):
                        # Some endpoints validate historical arguments before inference.
                        fn = dumped_calls[idx].get("function")
                        if isinstance(fn, dict):
                            fn["arguments"] = "{}"
            step_start = self.session.message_count
            self.session.log_assistant(turn, tool_calls_log, msg_dict)
            messages = self.session.messages

            if msg.tool_calls and (len(msg.tool_calls) > 1 or parsed_args[0] is None):
                for idx, tc in enumerate(msg.tool_calls):
                    feedback = []
                    if len(msg.tool_calls) > 1:
                        feedback.append("Error: only one tool call per turn allowed")
                    if parsed_args[idx] is None:
                        feedback.append(
                            _invalid_tool_call_feedback(
                                tc.function.name,
                                tool_calls_log[idx]["args"],
                                self.max_tool_output_bytes or TOOL_OUTPUT_MAX_BYTES,
                            )
                        )
                    self.session.log_tool_result(
                        turn, tc.function.name, "\n".join(feedback), 0.0, call_id=tc.id
                    )
                self._publish_agent_step(step_start)
                continue

            if not msg.tool_calls:
                self._publish_agent_step(step_start)

            # Token budget check
            if (
                self.max_tokens
                and self._total_usage.completion_tokens >= self.max_tokens
            ):
                self._metrics.stop_reason = "token_budget"
                final_text = msg.content or "[token budget exhausted]"
                break

            # No tool calls → done
            if not msg.tool_calls:
                if self._steering_pending:
                    continue
                if self._deliver_supervisor_input(include_queue=True, notify=False):
                    continue
                empty = not (msg.content or "").strip()
                normal_stop = response.choices[0].finish_reason in (
                    None,
                    "stop",
                    "tool_calls",
                )
                if self.training_mode and empty and normal_stop:
                    self._metrics.stop_reason = "format_violation"
                    break
                # Give empty replies a bounded opportunity to continue.
                if (
                    not self.training_mode
                    and empty
                    and normal_stop
                    and self._empty_reply_nudges < MAX_EMPTY_REPLY_NUDGES
                ):
                    self._empty_reply_nudges += 1
                    message, provenance = runtime_event(
                        "nudge", EMPTY_REPLY_NUDGE, reason="empty_reply"
                    )
                    self.session.log(
                        {
                            "type": "empty_reply_nudge",
                            "message": message,
                            "provenance": provenance,
                        },
                        in_context=True,
                    )
                    continue
                if (
                    not self.training_mode
                    and normal_stop
                    and _looks_like_plan(msg.content or "")
                    and self._plan_reply_nudges < MAX_PLAN_REPLY_NUDGES
                ):
                    self._plan_reply_nudges += 1
                    message, provenance = runtime_event(
                        "nudge", PLAN_REPLY_NUDGE, reason="plan_reply"
                    )
                    self.session.log(
                        {
                            "type": "plan_reply_nudge",
                            "message": message,
                            "provenance": provenance,
                        },
                        in_context=True,
                    )
                    continue
                self._metrics.stop_reason = "done"
                final_text = msg.content or ""
                break
            self._empty_reply_nudges = 0
            self._plan_reply_nudges = 0

            tc = msg.tool_calls[0]
            tool_name = tc.function.name
            tool_args = parsed_args[0]
            t0 = time.time()
            tool = get_builtin_tool(tool_name, self.builtin_tools)
            if tool_name == "wait" and self._supervisor is not None:
                timeout = tool_args.get("timeout", 300)
                if (
                    set(tool_args) - {"timeout"}
                    or isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or timeout < 0
                ):
                    tool_result = ToolOutcome(
                        content="Error: wait accepts timeout between 0 and 300 seconds."
                    )
                else:
                    note = ""
                    if timeout > 300:
                        note = f"Note: wait timeout clamped from {timeout:g} to 300 seconds.\n"
                        timeout = 300
                    tool_result = ToolOutcome(
                        content=note + await self._wait_for_events(timeout)
                    )
            elif tool is None:
                tool_result = ToolOutcome(content=f"Error: unknown tool '{tool_name}'")
            else:
                repl = self._repl
                scope_id = None
                if (
                    tool_name == "ipython"
                    and repl is not None
                    and self._supervisor is not None
                    and self._invocation_id is not None
                ):
                    scope_id = await self._supervisor.open_scope(
                        self._invocation_id, call_id
                    )
                try:
                    if scope_id is not None:
                        repl.set_broker_scope(scope_id)
                    run = repl.run_in_thread if repl is not None else asyncio.to_thread
                    if self.runtime_config.split_execution:
                        tool_task = asyncio.create_task(
                            run(repl.execute_tool, tool.name, tool_args)
                        )
                    else:
                        tool_task = asyncio.create_task(
                            run(tool.execute, tool_args, self._tool_context(messages))
                        )
                    try:
                        tool_result = await asyncio.shield(tool_task)
                    except asyncio.CancelledError:
                        settled_result = None
                        if repl is not None:
                            repl.interrupt()
                        try:
                            while True:
                                try:
                                    settled_result = await asyncio.shield(tool_task)
                                except asyncio.CancelledError:
                                    if repl is not None:
                                        repl.interrupt()
                                    continue
                                except Exception:
                                    logger.warning(
                                        "rlm: tool failed while cancellation was settling",
                                        exc_info=True,
                                    )
                                break
                        finally:
                            if repl is not None:
                                repl.finish_interrupt()
                        if settled_result is not None:
                            for event in settled_result.metric_events:
                                self._metrics.record(event)
                        raise
                finally:
                    if scope_id is not None:
                        try:
                            await self._supervisor.close_scope(scope_id)
                        finally:
                            if repl is not None:
                                try:
                                    repl.set_broker_scope(None)
                                except Exception:
                                    logger.warning(
                                        "rlm: failed to clear broker scope",
                                        exc_info=True,
                                    )
            duration = time.time() - t0
            for event in tool_result.metric_events:
                self._metrics.record(event)

            result = tool_result.content
            if tool_result.images and not self.vision:
                result += "\n[images are not shown: this model has no image input]"

            content = truncate_tool_output(
                result,
                self.max_tool_output_bytes or TOOL_OUTPUT_MAX_BYTES,
                tool_result.omitted,
            )
            self.session.log_tool_result(
                turn,
                tool_name,
                result,
                duration,
                call_id=tc.id,
                context_content=content,
                images=tool_result.images if self.vision else None,
            )
            if tool_name == "ipython":
                self._note_quote_nesting(result, str(tool_args.get("code") or ""))
            self._publish_agent_step(step_start)
            self._deliver_kernel_notices()
            messages = self.session.messages

            if tool_name == "wait":
                self._deliver_supervisor_input(include_queue=True, notify=False)
                messages = self.session.messages
            if self._should_compact(messages, usage, content):
                try:
                    await self._compact_branch(
                        messages,
                        turn,
                        context_tokens=usage.total + estimated_tokens(content),
                    )
                except CompactionFailed as error:
                    self._metrics.stop_reason = (
                        "format_violation"
                        if isinstance(error, CompactionFormatViolation)
                        else "compaction_failed"
                    )
                    final_text = "[context exhausted: compaction failed]"
                    break

        result = RLMResult(
            answer=final_text,
            session_dir=self.session.dir,
            usage=self._total_usage,
            turns=self._turn,
        )
        return result

    async def aclose(self) -> None:
        """Finalize artifacts and stop the complete recursive session tree."""
        if self._close_task is not None and self._close_task.done():
            if self._close_task.cancelled() or self._close_task.exception() is not None:
                self._close_task = None
                self._closed = False
        if self._closed and self._close_task is None:
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._aclose_impl())
        cancelled = False
        while True:
            try:
                await asyncio.shield(self._close_task)
                break
            except asyncio.CancelledError:
                if self._close_task.done():
                    raise
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def _aclose_impl(self) -> None:
        self._closed = True
        try:
            if self._owns_supervisor and self._supervisor is not None:
                await self._supervisor.aclose()
        finally:
            try:
                if self._owns_client:
                    await self.client.close()
                if self._refine_judge is not None:
                    await self._refine_judge.aclose()
            finally:
                self._close_local()

    def close(self) -> None:
        """Close synchronous resources, or run async cleanup outside an event loop."""
        if self._closed:
            return
        if self._owns_supervisor or self._owns_client:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(self.aclose())
            else:
                raise RuntimeError("use 'await engine.aclose()' inside an event loop")
            return
        self._closed = True
        self._close_local()

    def _close_local(self) -> None:
        try:
            if self._repl is not None:
                self._repl.shutdown()
                self._repl = None
        finally:
            if self.session is not None:
                self._record_episode()
                if self._has_result:
                    direct_tool_stats = None
                    child_tool_stats = None
                    if self._supervisor is not None and self._invocation_id is not None:
                        direct_tool_stats, child_tool_stats = (
                            self._supervisor.programmatic_tool_call_stats(
                                self._invocation_id
                            )
                        )
                    self.session.finalize(
                        self._last_answer,
                        usage={
                            "prompt_tokens": self._total_usage.prompt_tokens,
                            "completion_tokens": self._total_usage.completion_tokens,
                        },
                        turns=self._turn,
                        metrics=self._metrics,
                        trusted_direct_tool_stats=direct_tool_stats,
                        trusted_child_tool_stats=child_tool_stats,
                    )
                    self._has_result = False
                else:
                    self.session.close()

    def _record_episode(self) -> None:
        """Write this root session's episode into the global harness store: every
        prompt's first line, the coarsest compaction blocks, the outcome and where the
        ledger is. The engine
        only ever inserts (keyed by session id, so a second close rewrites the same
        entry); nothing inside a session removes episodes. A write failure is logged
        and never blocks close."""
        harness = self._harness
        if (
            self.depth != 0
            or not self.harness_config.record_episodes
            or harness is None
            or harness.global_ is None
            or not self._prompt_lines
        ):
            return
        blocks = self._staircase.segments()
        stop_reason = self._metrics.stop_reason or "closed"
        answer = self._last_answer if self._has_result else ""
        prompts = self._prompt_lines
        listed = [f"{i}. {line}" for i, line in enumerate(prompts[:EPISODE_PROMPTS], 1)]
        if len(prompts) > EPISODE_PROMPTS:
            listed.append(f"... +{len(prompts) - EPISODE_PROMPTS} more")
        content = (
            f"Prompts ({len(prompts)}):\n"
            + "\n".join(listed)
            + "\n\n"
            + (self._staircase.render() or "(no compaction)")
            + f"\n\nOutcome ({stop_reason}): "
            + (answer[:1000] or "(no answer)")
        )
        session_id = self.session.dir.name
        try:
            entry = harness.global_.upsert(
                "episode",
                prompts[0],
                content[:EPISODE_CONTENT_CHARS],
                id=f"episode-{session_id}",
                path=episode_path(self._started_at, session_id),
                metadata={
                    "session_dir": str(self.session.dir),
                    "session_id": session_id,
                    "stop_reason": stop_reason,
                    "prompts": list(prompts),
                    "turns": self._turn,
                    "prompt_tokens": self._total_usage.prompt_tokens,
                    "completion_tokens": self._total_usage.completion_tokens,
                    "cwd": self.cwd,
                    "blocks": [block.to_record() for block in blocks],
                    "started_at": self._started_at,
                    "ended_at": time.time(),
                },
                source="engine",
            )
        except OSError:
            logger.warning("rlm: could not record the session episode", exc_info=True)
            return
        try:
            self.session.log(
                {
                    "type": "episode",
                    "id": entry.id,
                    "global_dir": str(harness.global_.dir),
                }
            )
        except (OSError, RuntimeError):
            logger.warning("rlm: could not log the session episode", exc_info=True)

    def _programmatic_tool_call_stats(
        self,
    ) -> tuple[ProgrammaticToolCallStats, ProgrammaticToolCallStats, int]:
        if self.session is None:
            return ProgrammaticToolCallStats(), ProgrammaticToolCallStats(), 0
        direct = ProgrammaticToolCallStats.from_log(
            self.session.dir / "programmatic_tool_calls.jsonl"
        )
        child_aggregate = self.session.aggregate_child_metrics(
            "local_programmatic_tool_call_stats"
        )
        child = child_aggregate.tool_call_stats
        if self._supervisor is not None:
            trusted_direct, trusted_child = (
                self._supervisor.programmatic_tool_call_stats(self._invocation_id)
            )
            direct = direct.merge(trusted_direct)
            child = child.merge(trusted_child)
        return direct, child, child_aggregate.num_sessions

    def _can_compact(self) -> bool:
        return self.compaction and (
            self.max_compactions is None
            or self._metrics.num_compactions < self.max_compactions
        )

    def _spent_tree_cap(self) -> str | None:
        """The stop_reason of a spent tree budget, or None. Live supervisor totals
        cover the whole tree; without a supervisor this engine is the whole tree."""
        if self._supervisor is not None:
            turns = self._supervisor.total_turns
            tokens = self._supervisor.total_tokens
        else:
            turns = self._own_turns
            tokens = self._own_new_tokens
        if self.max_total_turns is not None and turns >= self.max_total_turns:
            return "max_total_turns"
        budget = self.runtime_config.policy.max_total_tokens
        if budget is not None and tokens >= budget:
            return "max_total_tokens"
        return None

    def _should_compact(
        self, messages: list[dict], usage: TokenUsage, extra_text: str = ""
    ) -> bool:
        if self.summarize_at_tokens is None or not self._can_compact():
            return False
        # A spent tree cap stops the session next iteration: don't burn a model
        # call summarizing a conversation that is about to end. (The reactive
        # overflow path stays available - that call was already permitted.)
        if self._spent_tree_cap() is not None:
            return False
        if not compactable(messages):
            return False
        tokens = usage.total + estimated_tokens(extra_text)
        return tokens >= self.summarize_at_tokens

    def _ran_into_window(self, finish_reason: str | None, usage: TokenUsage) -> bool:
        """A reply cut off by the advertised context window, not by a completion cap."""
        return (
            finish_reason == "length"
            and self.context_window is not None
            and usage.total >= self.context_window
        )

    async def _model_attempt(self, **request: Any) -> Any:
        if self._supervisor is None:
            return await stream_completion(self.client, **request)
        async with self._supervisor.inference_slot(self._invocation_id):
            return await stream_completion(self.client, **request)

    async def _call_model(
        self,
        messages: list[dict],
        *,
        checkpoint: bool = False,
        compaction_id: str | None = None,
        refinement_id: str | None = None,
        rollup: bool = False,
    ) -> tuple[Any, TokenUsage]:
        """One model request. ``checkpoint`` marks a side call (compaction summary or
        rollup, harness refinement): it spends tokens but is not a work turn."""
        checkpoint = checkpoint or refinement_id is not None
        request_id = self._semantic_edges.start_request(
            self._invocation_id,
            compaction_id=compaction_id,
            refinement_id=refinement_id,
            rollup=rollup,
        )
        request: dict = {
            "model": self.model,
            "messages": messages,
            "extra_headers": model_call_headers(request_id, self._invocation_id),
        }
        if self._active_tool_schemas:
            request["tools"] = self._active_tool_schemas
            if checkpoint:
                request["tool_choice"] = "none"
            else:
                request["parallel_tool_calls"] = False

        try:
            response = await call_with_retries(self._model_attempt, **request)
        except BaseException:
            self._semantic_edges.fail_request(request_id)
            raise
        self._semantic_edges.finish_request(request_id)
        self._last_request_id = request_id
        usage = extract_usage(response)
        self._total_usage.prompt_tokens += usage.prompt_tokens
        self._total_usage.completion_tokens += usage.completion_tokens
        new_tokens = _new_tokens(response, usage)
        self._own_new_tokens += new_tokens
        if not checkpoint:
            self._own_turns += 1
            self._turns_since_refine_review += 1
        if self._supervisor is not None:
            if checkpoint:
                self._supervisor.record_usage(new_tokens)
            else:
                self._supervisor.record_call(new_tokens, self._invocation_id)
        if not checkpoint:
            self._last_prompt_tokens = usage.prompt_tokens
            self._last_call_id = request_id
        return response, usage

    async def _complete(
        self, messages: list[dict], turn: int
    ) -> tuple[Any, TokenUsage]:
        """Complete one turn; a prompt the provider rejects as too long is compacted
        and retried once."""
        try:
            response, usage = await self._call_model(messages)
        except APIStatusError as error:
            # Reactive compaction needs no discovered threshold: the overflow
            # itself is the signal.
            if not self._can_compact() or not is_context_overflow(error):
                raise
            if not compactable(messages):
                if self._compacted:
                    # The conversation is already a compaction floor and still
                    # overflows - out of moves, end cleanly.
                    raise CompactionFailed(
                        "the compacted conversation still overflows"
                    ) from error
                raise
        else:
            if (
                self.summarize_at_tokens is not None
                and usage.total < self.summarize_at_tokens
            ):
                # Usage-verified: this exact prompt was accepted below the threshold,
                # so a checkpoint over it fits.
                self._last_good = len(messages)
            return response, usage

        # The rejected prompt is longer than the window, however the estimate reads.
        context_tokens = estimated_tokens(len(json.dumps(messages, ensure_ascii=False)))
        if self.context_window is not None:
            context_tokens = max(context_tokens, self.context_window + 1)
        await self._compact_branch(messages, turn, context_tokens=context_tokens)
        try:
            return await self._call_model(self.session.messages)
        except APIStatusError as error:
            # The rebuilt conversation is sized to fit, so this is out of moves.
            if is_context_overflow(error):
                raise CompactionFailed(
                    "the rebuilt conversation still overflows"
                ) from error
            raise

    @staticmethod
    def _shorter_summary_input(
        base: list[dict],
        snapshot: list[dict] | None,
        *,
        prompt_tokens: int | None,
        remove_tokens: int,
    ) -> tuple[list[dict], list[dict] | None]:
        """Trim the summary input further. When trimming cannot shrink it, try the last
        good snapshot once (it fit the window when it was live, whatever its message count);
        fail rather than resend an input unchanged."""
        shorter = trim_summary_input(
            base,
            context_tokens=prompt_tokens
            or estimated_tokens(len(json.dumps(base, ensure_ascii=False))),
            remove_tokens=remove_tokens,
        )
        if shorter != base:
            return shorter, snapshot
        if snapshot is not None and snapshot != base:
            return snapshot, None
        raise CompactionFailed(
            "summary input cannot be shortened further: the retained context alone "
            "exceeds the model's window"
        )

    @property
    def _summary_budget(self) -> int:
        """Leave at least half a known window for the summary's input."""
        if self.context_window is None:
            return self.summary_budget_tokens
        return min(self.summary_budget_tokens, max(1, self.context_window // 2))

    def _fit_summary_input(
        self, messages: list[dict], checkpoint_prompt: str, context_tokens: int | None
    ) -> list[dict]:
        """Trim a summary request until the summary has its budget of the advertised
        context window. `context_tokens` measures `messages` as a prompt."""
        if self.context_window is None:
            return messages
        if context_tokens is None:
            context_tokens = estimated_tokens(
                len(json.dumps(messages, ensure_ascii=False))
            )
        excess = (
            context_tokens
            + estimated_tokens(checkpoint_prompt)
            + self._summary_budget
            - self.context_window
        )
        if excess <= 0:
            return messages
        return trim_summary_input(
            messages, context_tokens=context_tokens, remove_tokens=excess
        )

    async def _compact_branch(
        self,
        messages: list[dict],
        turn: int,
        *,
        context_tokens: int | None = None,
        cut_reply: bool = False,
    ) -> None:
        """Close the current branch into a staircase block and replace the session
        context with the staircase.

        The branch summary is a checkpoint call over the live context; its block is
        appended to the staircase and any tier that just filled is rolled up by side
        calls. The new window is ``[system, prompt, user(framing + staircase), *tail]``:
        the current prompt (when it fits ``compaction_prompt_tokens``) and the most
        recent messages that fit ``compaction_tail_tokens`` stay verbatim, keeping their
        ledger indices, and the IPython kernel is preserved. Side calls are housekeeping, not work turns: they do
        not count toward ``max_total_turns``, while their tokens land in
        ``_total_usage`` and count toward token budgets. Every committed side request
        remains represented in the semantic graph.

        The summary request is trimmed up front so the summary keeps
        ``summary_budget_tokens`` of the context window; ``context_tokens`` measures
        ``messages`` as a prompt. ``cut_reply`` marks a conversation whose last reply ran
        into the window, which the summary is asked to pick up from; that compaction
        keeps no verbatim tail, so the new window never ends on the cut reply.

        Forwarding active tool schemas preserves vLLM's system-message tool block
        and prime-rl's trajectory extension property across compaction.
        ``tool_choice="none"`` forbids tool calls in side responses.
        """
        indices = self.session.context_indices
        tail_start = (
            len(messages)
            if cut_reply
            else select_tail(
                messages, indices, self._branch_first_index, self._tail_budget()
            )
        )
        tail = messages[tail_start:]
        pinned = self._pinned_for_window(indices[tail_start:])
        dropped_chars = _count_messages_chars(messages[1:tail_start])
        if pinned is not None and pinned[0] in indices[:tail_start]:
            dropped_chars -= _count_messages_chars([pinned[1]])
        turns_since_last = turn + 1 - self._branch_start_turn

        checkpoint_prompt = self.prompts["checkpoint"]
        if cut_reply:
            checkpoint_prompt += CUT_REPLY_NOTE
        if pinned is not None:
            checkpoint_prompt += (
                "\n\nThe current request remains in context verbatim after compaction:"
                " do not restate it."
            )
        if tail:
            checkpoint_prompt += (
                f"\n\nThe last {len(tail)} messages of the conversation remain in context "
                "verbatim after compaction: cover what precedes them and how the current "
                "state came to be."
            )
        if self._repl is not None:
            checkpoint_prompt += REPL_NOTE
        if self._prompt_kernel_notices:
            checkpoint_prompt += (
                "\n\nPreserve this latest kernel recovery warning in the continuation summary:\n"
                + self._prompt_kernel_notices[-1]
            )
        if self._new_skill_lines:
            checkpoint_prompt += (
                "\n\nPreserve these skills, added after the system prompt was built, in the "
                "continuation summary:\n" + "\n".join(self._new_skill_lines)
            )
        compaction = self._semantic_edges.begin_compaction(self._invocation_id)
        try:
            summary_text, usage = await self._branch_summary(
                messages,
                checkpoint_prompt,
                compaction,
                context_tokens=context_tokens,
                cut_reply=cut_reply,
            )
            block = Block(
                tier=1,
                branches=(
                    self._staircase.branch_count,
                    self._staircase.branch_count + 1,
                ),
                messages=(
                    self._branch_first_index,
                    indices[tail_start] - 1 if tail else self.session.message_count - 1,
                ),
                windows=(self._branch_first_window, self.session.window),
                turns=(self._branch_start_turn, turn),
                summary=summary_text,
                request_id=self._last_request_id,
            )
            self._staircase.add_branch(block)
            rollups = await self._seal_rollups(compaction)
        except BaseException as exc:
            self._semantic_edges.finish_compaction(
                compaction.compaction_id,
                "cancelled"
                if isinstance(exc, asyncio.CancelledError)
                else "format_violation"
                if isinstance(exc, CompactionFormatViolation)
                else "failed",
            )
            raise

        system_msg = messages[0]
        self._last_handoff_summary = summary_text
        framing = self.prompts["staircase_framing"]
        if pinned is not None:
            framing += " " + PINNED_PROMPT_NOTE
        elif (
            self._pinned_prompt is not None
            and self._pinned_prompt[0] not in indices[tail_start:]
        ):
            framing += " " + prompt_pointer_note(self._pinned_prompt[0])
        compaction_message, provenance = runtime_event(
            "compaction",
            framing
            + "\n\n"
            + self._staircase.render()
            + "\n\n"
            + drilldown_note(str(Path(self._kernel_session_dir()) / "messages.jsonl")),
        )
        summary_index = self.session.log(
            {"type": "context_message", "message": compaction_message}
        )
        seed = [system_msg, compaction_message, *tail]
        seed_indices = [indices[0], summary_index, *indices[tail_start:]]
        if pinned is not None:
            seed[1:1] = [pinned[1]]
            seed_indices[1:1] = [pinned[0]]
        window = self.session.replace_context(
            seed, reason="compaction", indices=seed_indices
        )
        self._last_good = len(self.session.messages)
        self._compacted = True
        self._semantic_edges.finish_compaction(compaction.compaction_id, "completed")

        # Log the compaction for traceability.
        self.session.log(
            {
                "type": "compaction",
                "turn": turn,
                "summary": summary_text,
                "block": block.to_record(),
                "rollups_sealed": [list(rollup.key) for rollup in rollups],
                "tail_message_indices": list(indices[tail_start:]),
                "provenance": provenance,
                "window": window,
                "summary_message_index": summary_index,
                "pinned_prompt_index": pinned[0] if pinned is not None else None,
                "summary_chars": len(summary_text),
                "dropped_chars": dropped_chars,
                "turns_since_last_compaction": turns_since_last,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                },
            }
        )

        # Metrics: close the old branch.
        self._metrics.record(
            CompactionApplied(
                dropped_chars=dropped_chars,
                summary_chars=len(summary_text),
                turns_since_last_compaction=turns_since_last,
            )
        )
        self._branch_start_turn = turn + 1
        # The kept tail opens the next branch, so block ranges stay gapless.
        self._branch_first_index = (
            indices[tail_start] if tail else self.session.message_count
        )
        self._branch_first_window = window
        self._metrics.turns_since_last_compaction = 0
        self._compact_refine_blocks = [block, *rollups]

    def _pinned_for_window(
        self, tail_indices: Sequence[int]
    ) -> tuple[int, dict] | None:
        """The prompt to re-attach ahead of the staircase: the latest one, unless it
        is already in the kept tail or exceeds ``compaction_prompt_tokens``."""
        pinned = self._pinned_prompt
        if pinned is None or pinned[0] in tail_indices:
            return None
        if estimated_tokens(json.dumps(pinned[1])) > self.compaction_prompt_tokens:
            return None
        return pinned

    def _tail_budget(self) -> int:
        if self.summarize_at_tokens is None:
            return self.compaction_tail_tokens
        return min(self.compaction_tail_tokens, self.summarize_at_tokens // 4)

    async def _branch_summary(
        self,
        messages: list[dict],
        checkpoint_prompt: str,
        compaction: Compaction,
        *,
        context_tokens: int | None,
        cut_reply: bool,
    ) -> tuple[str, TokenUsage]:
        """The handoff summary of the current branch, from the live context."""
        # Only the summary request is shortened; the live context and ledger
        # remain intact until a complete summary succeeds. An incomplete, empty, or
        # tool-calling reply is resampled. Reasoning is never part of the summary.
        base = self._fit_summary_input(messages, checkpoint_prompt, context_tokens)
        # A cut reply must survive every attempt, including overflow recovery.
        snapshot: list[dict] | None = None if cut_reply else messages[: self._last_good]
        for attempt in range(self.max_compaction_attempts):
            last_attempt = attempt + 1 == self.max_compaction_attempts
            checkpoint = [
                *base,
                {"role": "user", "content": checkpoint_prompt},
            ]
            try:
                response, usage = await self._call_model(
                    checkpoint,
                    checkpoint=True,
                    compaction_id=compaction.compaction_id,
                )
            except APIStatusError as e:
                if not is_context_overflow(e):
                    raise
                if not last_attempt:
                    base, snapshot = self._shorter_summary_input(
                        base,
                        snapshot,
                        prompt_tokens=None,
                        remove_tokens=self._summary_budget,
                    )
                continue
            text = _side_reply_text(response)
            if text:
                return text, usage
            if last_attempt:
                raise CompactionFormatViolation(
                    f"no usable summary after {self.max_compaction_attempts} attempts"
                )
            self._semantic_edges.release_summary_request(compaction.compaction_id)
            finish_reason = response.choices[0].finish_reason
            if self._ran_into_window(finish_reason, usage):
                # The summary needed more room than it had: give it another budget.
                base, snapshot = self._shorter_summary_input(
                    base,
                    snapshot,
                    prompt_tokens=usage.prompt_tokens,
                    remove_tokens=max(
                        usage.prompt_tokens
                        + 2 * self._summary_budget
                        - self.context_window,
                        1024,
                    ),
                )
            elif (
                self.context_window is None
                and finish_reason == "length"
                and (
                    self.summarize_at_tokens is None
                    or usage.prompt_tokens >= self.summarize_at_tokens
                )
            ):
                base, snapshot = self._shorter_summary_input(
                    base,
                    snapshot,
                    prompt_tokens=usage.prompt_tokens,
                    remove_tokens=self._summary_budget,
                )
        raise CompactionFailed(
            f"no usable summary after {self.max_compaction_attempts} attempts"
        )

    async def _seal_rollups(self, compaction: Compaction) -> list[Block]:
        """Roll up every tier the staircase can seal, finest first, and return the
        sealed blocks.

        One compaction spends at most ``max_compaction_attempts`` rollup calls in
        total: the usual cycle needs none or one, so the budget only binds when
        earlier rollups keep failing. A rollup that yields no usable reply, or does
        not fit the budget, is skipped: the staircase shows its children instead and
        the next compaction retries it.
        """
        sealed: list[Block] = []
        skipped: set[tuple[int, int, int]] = set()
        calls_left = self.max_compaction_attempts
        while pending := [
            key for key in self._staircase.unsealed() if key not in skipped
        ]:
            for key in pending:
                if calls_left == 0:
                    return sealed
                tier, start, end = key
                children = self._staircase.children(tier, start, end)
                request = [
                    self.session.messages[0],
                    {
                        "role": "user",
                        "content": self.prompts["rollup"]
                        + "\n\n".join(
                            f"{child.header()}\n{child.summary}" for child in children
                        ),
                    },
                ]
                text = ""
                while calls_left > 0:
                    calls_left -= 1
                    try:
                        response, usage = await self._call_model(
                            request,
                            checkpoint=True,
                            compaction_id=compaction.compaction_id,
                            rollup=True,
                        )
                    except APIStatusError:
                        logger.warning(
                            "rlm: tier %d rollup of branches %d-%d skipped",
                            tier,
                            start,
                            end - 1,
                            exc_info=True,
                        )
                        break
                    text = _side_reply_text(response)
                    if text:
                        break
                if not text:
                    skipped.add(key)
                    continue
                block = Block(
                    tier=tier,
                    branches=(start, end),
                    messages=(children[0].messages[0], children[-1].messages[1]),
                    windows=(children[0].windows[0], children[-1].windows[1]),
                    turns=(children[0].turns[0], children[-1].turns[1]),
                    summary=text,
                    request_id=self._last_request_id,
                )
                self._staircase.seal(block)
                self.session.log(
                    {
                        "type": "rollup",
                        **block.to_record(),
                        "usage": {
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                        },
                    }
                )
                sealed.append(block)
        return sealed

    @property
    def refinement_records(self) -> list[dict[str, Any]]:
        """This engine's refinement passes, applied or not, as in the ledger but
        without what they put in the conversation."""
        return list(self._refinement_records)

    def execution_snapshot(self) -> dict:
        """Return a credential-free snapshot of cumulative execution state."""
        if self.session is None:
            raise RuntimeError("RLM session is not initialized")
        direct_tool_stats, child_tool_stats, num_child_sessions = (
            self._programmatic_tool_call_stats()
        )
        metrics = deepcopy(self._metrics)
        metrics.apply_programmatic_tool_call_stats(
            direct_tool_stats, child_tool_stats, num_child_sessions
        )
        metric_values = {
            key: value
            for key, value in metrics.to_dict().items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        snapshot = {
            "model": self.model,
            "turns": self._turn,
            "usage": {
                "prompt_tokens": self._total_usage.prompt_tokens,
                "completion_tokens": self._total_usage.completion_tokens,
                "total_tokens": self._total_usage.total,
            },
            "metrics": metric_values,
            "programmatic_tool_call_stats": direct_tool_stats.merge(
                child_tool_stats
            ).to_dict(),
            "supervisor": {
                "subagent_calls": self._supervisor.total_calls
                if self._supervisor is not None
                else 0,
                "active_subagent_calls": self._supervisor.active_calls
                if self._supervisor is not None
                else 0,
            },
            "limits": {
                "training_mode": self.training_mode,
                "max_depth": self.runtime_config.policy.max_depth,
                "max_concurrent_subagents": self.runtime_config.policy.max_concurrent_subagents,
                "max_subagent_calls": self.runtime_config.policy.max_subagent_calls,
                "max_tokens": self.runtime_config.policy.max_tokens,
                "compaction": self.compaction,
                "summarize_at_tokens": self.summarize_at_tokens,
                "summary_budget_tokens": self.summary_budget_tokens,
                "max_compactions": self.runtime_config.policy.max_compactions,
                "max_compaction_attempts": self.max_compaction_attempts,
                "compaction_fanout": self._staircase.fanout,
                "compaction_tail_tokens": self.compaction_tail_tokens,
                "compaction_prompt_tokens": self.compaction_prompt_tokens,
                "allow_git": self.runtime_config.policy.allow_git,
                "network_guidance": self.runtime_config.policy.network_guidance,
                "harness_enabled": self.harness_config.enabled,
                "harness_global": self.harness_config.global_dir is not None,
                "auto_refine": self.harness_config.auto_refine,
                "refine_turn_interval": self.harness_config.refine_turn_interval,
                "refine_cooldown_seconds": self.harness_config.refine_cooldown_seconds,
                "max_refinements": self.harness_config.max_refinements,
                "max_refinement_attempts": self.harness_config.max_refinement_attempts,
                "harness_author_skills": self._skills_dir is not None,
                "record_episodes": self.harness_config.record_episodes,
                "prompt_overrides": sorted(self.runtime_config.prompt_overrides),
            },
            "harness": self._harness.counts() if self._harness is not None else None,
            "semantic_edges": self._semantic_edges.snapshot(),
        }
        return snapshot

    async def _refine_at_boundary(self) -> None:
        """Run a kernel-requested refinement, else consider an automatic one, between
        two model calls: never inside a cell."""
        if self._harness is None:
            return
        request = (
            self._supervisor.take_refine_request(self._invocation_id)
            if self._supervisor is not None
            else None
        )
        if request is not None:
            await self._refine(trigger="kernel", **request)
            return
        await self._maybe_auto_refine()

    async def _maybe_auto_refine(self) -> None:
        config = self.harness_config
        if not config.auto_refine or self.depth != 0 or self._harness is None:
            return
        if (
            config.max_refinements is not None
            and self._refinement_count >= config.max_refinements
        ):
            return
        blocks = self._compact_refine_blocks
        reason = "compact" if blocks else "turn_interval"
        if reason == "turn_interval" and (
            self._turns_since_refine_review < config.refine_turn_interval
        ):
            return
        now = time.monotonic()
        if (
            self._last_refine_review_at is not None
            and now - self._last_refine_review_at < config.refine_cooldown_seconds
        ):
            return
        self._compact_refine_blocks = None
        turns = self._turns_since_refine_review
        self._turns_since_refine_review = 0
        self._last_refine_review_at = now

        judge = config.refine_judge if config.auto_refine_review == "judge" else None
        outcome = await self._refine(
            trigger=f"auto:{reason}",
            gate=judge is not None and judge.mode == "gate",
            shadow=judge is not None and judge.mode == "shadow",
            evidence=blocks,
            turns_since_review=turns,
        )
        if outcome.failed is None:
            self._metrics.record(
                RefinementApplied(
                    trigger=f"auto:{reason}",
                    edits_applied=0,
                    edits_rejected=0,
                    review_only=True,
                )
            )

    def _judge_evidence(
        self, trigger: str, blocks: list[Block] | None, start: int, store
    ) -> dict[str, Any]:
        """The judge's state: context messages logged since ``start``, a stable
        message index that survives window rebuilds, seen from ``store``, the store
        the pass writes."""
        messages = [
            (index, message)
            for index, message in zip(
                self.session.context_indices, self.session.messages, strict=True
            )
            if index >= start
        ]
        return build_evidence(
            task=self._task_text,
            trigger=trigger,
            messages=messages,
            view=self._harness,
            history=load_history(store),
            scope=store.scope,
            blocks=blocks,
        )

    async def _refine(
        self,
        *,
        trigger: str,
        instructions: str | None = None,
        global_: bool = False,
        rollback_id: str | None = None,
        gate: bool = False,
        focus: bool = False,
        shadow: bool = False,
        evidence: list[Block] | None = None,
        turns_since_review: int | None = None,
    ) -> _Pass:
        """One refinement pass: a single planning call (or a rollback), then apply,
        rebuild the system prompt, and tell the model what changed.

        The planner declines by proposing no edits, which changes nothing. With
        ``gate`` the TypeSafe judge decides first and a decline makes no model call;
        ``focus`` has the judge write the plan's instructions without gating; ``shadow``
        only records its verdict. An automatic pass (``turns_since_review`` set) also
        tells the planner when not to edit, and ``evidence`` is the compaction blocks
        behind it. A pass that produces no usable proposal is reported in the
        conversation and never ends the run.
        """
        if rollback_id is not None and (gate or focus or shadow):
            raise ValueError("a rollback takes no review or focus")
        view = self._harness
        if view is None:
            raise RuntimeError("the continual harness is disabled for this session")
        store = view.global_ if global_ else view.local
        if store is None:
            raise RefinementFailed("no global harness store is configured")
        config = self.harness_config
        record: dict[str, Any] = {"trigger": trigger}
        if evidence:
            record["blocks"] = [list(block.key) for block in evidence]
        if (
            config.max_refinements is not None
            and self._refinement_count >= config.max_refinements
        ):
            rationale = f"this agent reached max_refinements={config.max_refinements}"
            self._log_refinement_declined(
                record,
                reason="limit",
                rationale=rationale,
                notice=f"Refinement declined: {rationale}.",
            )
            return _Pass(declined=rationale)

        if rollback_id is None:
            judge_runs = gate or focus or shadow
            if judge_runs and self._refine_judge is None:
                raise ValueError("a TypeSafe review requires harness.refine_judge")
            state = (
                self._judge_evidence(trigger, evidence, self._review_mark, store)
                if judge_runs
                else None
            )
            self._review_mark = self.session.message_count
            if judge_runs:
                mode = "gate" if gate else "focus" if focus else "shadow"
                try:
                    verdict = await self._refine_judge.review(state, force=not gate)
                except TypeSafeError as error:
                    logger.warning("rlm: refinement judge failed: %s", error)
                    record["judge"] = {"mode": mode, "error": str(error)}
                    if gate:
                        self._log_refinement_declined(
                            record,
                            reason="failed",
                            rationale=f"review failed: {error}",
                        )
                        return _Pass(failed=f"review failed: {error}")
                else:
                    record["judge"] = {"mode": mode, **verdict.record()}
                    if not verdict.should_refine:
                        self._log_refinement_declined(
                            record, reason="gate", rationale=verdict.rationale
                        )
                        return _Pass(declined=verdict.rationale)
                    if mode != "shadow" and verdict.instructions:
                        instructions = (
                            f"{verdict.instructions}\n\nHost instructions: {instructions}"
                            if instructions
                            else verdict.instructions
                        )

        if self._supervisor is not None:
            self._supervisor.set_refine_in_flight(self._invocation_id, True)
        try:
            return await self._plan_and_apply(
                store,
                record,
                trigger=trigger,
                instructions=instructions,
                rollback_id=rollback_id,
                evidence=evidence,
                turns_since_review=turns_since_review,
            )
        finally:
            if self._supervisor is not None:
                self._supervisor.set_refine_in_flight(self._invocation_id, False)

    async def _plan_and_apply(
        self,
        store,
        record: dict[str, Any],
        *,
        trigger: str,
        instructions: str | None,
        rollback_id: str | None,
        evidence: list[Block] | None,
        turns_since_review: int | None,
    ) -> _Pass:
        view = self._harness
        config = self.harness_config
        importable = {*discover_skills(self.session.dir, self._skills_dir), "rlm"}
        usage_total = TokenUsage()
        request_ids: list[str] = []
        baseline = None
        refinement = None
        try:
            if rollback_id is not None:
                proposal = rollback_proposal(find_result(store, rollback_id))
            else:
                refinement = self._semantic_edges.begin_refinement(self._invocation_id)
                baseline = baseline_of(store)
                prompt = refine_prompt(
                    view,
                    load_history(store),
                    scope=store.scope,
                    instructions=instructions,
                    importable_names=sorted(importable),
                    evidence=evidence,
                    auto_note=AUTO_REFINE_NOTE
                    % {"trigger": trigger, "turns": turns_since_review}
                    if turns_since_review is not None
                    else None,
                    template=self.prompts["refine"],
                )
                proposal = None
                base = self.session.messages
                for _ in range(config.max_refinement_attempts):
                    try:
                        response, usage = await self._call_model(
                            [*base, {"role": "user", "content": prompt}],
                            refinement_id=refinement.refinement_id,
                        )
                    except APIStatusError as error:
                        if not is_context_overflow(error):
                            raise
                        base = self.session.messages[: self._last_good]
                        continue
                    request_ids.append(self._last_request_id)
                    usage_total.prompt_tokens += usage.prompt_tokens
                    usage_total.completion_tokens += usage.completion_tokens
                    choice = response.choices[0]
                    text = (choice.message.content or "").strip()
                    if choice.finish_reason == "stop" and not choice.message.tool_calls:
                        try:
                            proposal = parse_proposal(text)
                            break
                        except RefinementRejected as error:
                            logger.info("rlm: refinement reply rejected: %s", error)
                    self._semantic_edges.release_refinement_request(
                        refinement.refinement_id
                    )
                if proposal is None:
                    raise RefinementFailed(
                        f"no usable proposal after {config.max_refinement_attempts} attempts"
                    )
                if not proposal.edits:
                    self._semantic_edges.finish_refinement(
                        refinement.refinement_id, "declined"
                    )
                    rationale = proposal.rationale or proposal.summary
                    self._log_refinement_declined(
                        record,
                        reason="no_edits",
                        rationale=rationale,
                        notice=f"Refinement declined: {rationale}"
                        if trigger == "kernel"
                        else None,
                        request_ids=request_ids,
                        usage={
                            "prompt_tokens": usage_total.prompt_tokens,
                            "completion_tokens": usage_total.completion_tokens,
                        },
                    )
                    return _Pass(declined=rationale)
            result = apply_proposal(
                store,
                proposal,
                trigger=trigger,
                importable_names=importable,
                baseline=baseline,
                rollback_of=rollback_id,
                usage={
                    "prompt_tokens": usage_total.prompt_tokens,
                    "completion_tokens": usage_total.completion_tokens,
                },
                request_ids=request_ids,
            )
        except BaseException as exc:
            if refinement is not None:
                self._semantic_edges.finish_refinement(
                    refinement.refinement_id,
                    "cancelled"
                    if isinstance(exc, asyncio.CancelledError)
                    else "failed",
                )
            if isinstance(exc, RefinementFailed):
                self._log_refinement_declined(
                    record,
                    reason="failed",
                    rationale=str(exc),
                    notice=f"Refinement failed: {exc}",
                    request_ids=request_ids,
                )
                return _Pass(failed=str(exc))
            raise

        self._refinement_count += 1
        window = self._install_system_prompt(self._task_text)
        message, provenance = runtime_event(
            "refinement", notice_text(result), trigger=trigger, scope=result.scope
        )
        entry = {
            "type": "refinement",
            **record,
            "result": result.to_dict(),
            "rebuilt_window": window,
            "message": message,
            "provenance": provenance,
        }
        self.session.log(entry, in_context=True)
        self._refinement_records.append(_pass_summary(entry))
        applied = sum(1 for e in result.applied_edits if e.applied)
        self._metrics.record(
            RefinementApplied(
                trigger=trigger,
                edits_applied=applied,
                edits_rejected=len(result.applied_edits) - applied,
                judge=_judge_summary(record),
            )
        )
        if refinement is not None:
            self._semantic_edges.finish_refinement(
                refinement.refinement_id, "completed"
            )
        return _Pass(result=result)

    def _log_refinement_declined(
        self,
        record: dict[str, Any],
        *,
        reason: str,
        rationale: str,
        notice: str | None = None,
        **extra: Any,
    ) -> None:
        """A pass that changed nothing. ``notice`` also tells the model, in context."""
        entry = {
            "type": "refinement_declined",
            **record,
            "reason": reason,
            "rationale": rationale,
            **extra,
        }
        if notice is not None:
            message, provenance = runtime_event("refinement", notice, reason=reason)
            entry.update(message=message, provenance=provenance)
        self.session.log(entry, in_context=notice is not None)
        self._refinement_records.append(_pass_summary(entry))
        self._metrics.record(
            RefinementDeclined(
                trigger=record["trigger"], reason=reason, judge=_judge_summary(record)
            )
        )

    def _install_system_prompt(self, task_text: str) -> int | None:
        """Build the system prompt and make it the context's first message.

        The first call seeds the context; later calls (the harness changed) replace the
        system message in place, opening a new context window whose other messages keep
        their indices. Returns that window's index when one was opened.
        """
        system_message = {
            "role": "system",
            "content": self._load_system_prompt(self._active_tools, task_text),
        }
        messages = self.session.messages
        if messages and messages[0].get("role") == "system":
            index = self.session.log({"type": "system", "message": system_message})
            indices = [index, *self.session.context_indices[1:]]
            return self.session.replace_context(
                [system_message, *messages[1:]], reason="harness", indices=indices
            )
        self.session.log({"type": "system", "message": system_message}, in_context=True)
        return None

    def _harness_block(self, task_text: str) -> str | None:
        if self._harness is None:
            return None
        has_ipython = any(tool.name == "ipython" for tool in self._active_tools)
        return render_harness(
            self._harness,
            max_entries_per_kind=self.harness_config.max_prompt_entries_per_kind,
            max_content_chars=self.harness_config.max_prompt_content_chars,
            max_refinements=self.harness_config.max_prompt_refinements,
            query=task_text,
            has_ipython=has_ipython,
            can_delegate=has_ipython and self.depth < self.max_depth,
            skills_dir=str(self._kernel_skills_dir())
            if self._skills_dir is not None
            else None,
            prompts=self.prompts,
        )

    def _kernel_skills_dir(self) -> Path:
        """The skills root as the kernel sees it: in split execution, the worker's
        mirror of it."""
        session_dir = getattr(self._repl, "session_dir", None)
        return Path(session_dir) / WORKER_DIR_NAME if session_dir else SKILLS_ROOT

    def _kernel_skill_doc(self, doc: SkillDoc) -> SkillDoc:
        """``doc`` with the location the kernel can read it at."""
        location = Path(doc.location)
        if not location.is_relative_to(SKILLS_ROOT):
            return doc
        kernel_location = self._kernel_skills_dir() / location.relative_to(SKILLS_ROOT)
        return replace(doc, location=str(kernel_location))

    def _kernel_session_dir(self) -> str:
        """The session directory as the kernel sees it: in split execution, the
        worker's, since the harness's own is on another machine."""
        return getattr(self._repl, "session_dir", None) or str(self.session.dir)

    def _load_system_prompt(
        self, active_tools: list[BuiltinTool], task_text: str = ""
    ) -> str:
        skill_docs = discover_skill_docs(SKILLS_ROOT)
        self._known_skills = frozenset(doc.location for doc in skill_docs)
        self._new_skill_lines = []
        return build_system_prompt(
            self.cwd,
            discover_skills(self.session.dir, self._skills_dir),
            depth=self.depth,
            session_dir=self._kernel_session_dir(),
            allow_recursion=self.depth < self.max_depth,
            delegation_prompt=self.runtime_config.policy.delegation_prompt,
            allow_git=self.allow_git,
            vision=self.vision,
            network_guidance=self.network_guidance,
            active_tools=active_tools,
            shell_skills=get_installed_skills(),
            skill_docs=[self._kernel_skill_doc(doc) for doc in skill_docs],
            mcp_servers=self._supervisor.mcp_server_summaries()
            if self._supervisor
            else None,
            task_instructions=Path(self.system_prompt_path).read_text()
            if self.system_prompt_path
            else None,
            extra_instructions=self.append_to_system_prompt,
            agent_info=self._supervisor.agent_context(self._invocation_id)
            if self._supervisor
            else None,
            harness_block=self._harness_block(task_text),
            prompts=self.prompts,
        )

    def _tool_context(self, messages: list[dict]) -> ToolContext:
        repl = self._repl if isinstance(self._repl, IPythonREPL) else None
        return ToolContext(
            messages=messages,
            metrics=self._metrics,
            total_usage=self._total_usage,
            last_prompt_tokens=self._last_prompt_tokens,
            exec_timeout=self.exec_timeout,
            allow_git=self.allow_git,
            repl=self._repl,
            state=self._tool_state,
            cwd=self.cwd,
            # A shell command stops with a cancelled turn.
            interrupt_event=repl._interrupt_requested if repl else None,
        )


def _count_messages_chars(messages: list[dict]) -> int:
    """Sum the content-char length across ``messages`` (text + tool-call args).

    Used as a rough "how much was dropped" metric on compaction. Tool-call
    argument strings are counted since they consume context just like
    message content does.
    """
    total = 0
    for message in messages:
        total += _content_chars(message.get("content"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                total += _tool_call_chars(tc)
    return total


def _content_chars(content) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(_content_chars(item) for item in content)
    if isinstance(content, dict):
        total = 0
        for field_name in ("text", "input_text", "output_text"):
            value = content.get(field_name)
            if isinstance(value, str):
                total += len(value)
        nested = content.get("content")
        if nested is not None:
            total += _content_chars(nested)
        return total
    return 0


def _tool_call_chars(tool_call) -> int:
    if isinstance(tool_call, dict):
        function = tool_call.get("function")
    else:
        function = getattr(tool_call, "function", None)
    if function is None:
        return 0
    if isinstance(function, dict):
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
    total = 0
    if isinstance(name, str):
        total += len(name)
    if isinstance(arguments, str):
        total += len(arguments)
    return total
