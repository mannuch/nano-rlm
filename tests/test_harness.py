"""Tests for the continual harness store, its kernel view, and prompt rendering."""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

import pytest
from conftest import (
    SKILL_FIXTURES_DIR,
    DummyClient,
    DummyMessage,
    DummyToolCall,
    make_runtime_config,
    tool_result,
)

from rlm.config import ExecutionPolicy, HarnessConfig, InvocationContext, RuntimeConfig
from rlm.engine import RLMEngine
from rlm.history import read_records
from rlm.harness import (
    HarnessEntry,
    HarnessStore,
    HarnessView,
    episode_path,
    build_view,
    harness,
    local_dir,
    query_terms,
)
from rlm.harness_remote import METHODS, RemoteHarnessView, agent_view, decode, dispatch
from rlm.prompt import HARNESS_INTRO, render_harness
from rlm.session import Session
from rlm.tools.skills import discover_skill_docs
from rlm.supervisor import SessionTreeSupervisor
from rlm.types import RLMResult


def test_store_crud_and_versioning(tmp_path):
    store = HarnessStore(tmp_path / "h")
    entry = store.create("memory", "Check git status", "run git status first")
    assert entry.id == "check_git_status" and entry.version == 1
    with pytest.raises(ValueError, match="already exists"):
        store.create("memory", "Check git status", "again")

    updated = store.update("memory", entry.id, "Check git status", "run it twice")
    assert updated.version == 2 and updated.content == "run it twice"
    assert updated.path == "general"  # omitted fields are preserved

    with pytest.raises(ValueError, match="does not exist"):
        store.update("memory", "missing", "t", "c")
    with pytest.raises(ValueError, match="unknown harness kind"):
        store.create("note", "t", "c")  # type: ignore[arg-type]

    data = json.loads((tmp_path / "h" / "harness_state.json").read_text())
    assert data["schema"] == 1
    assert list(data["entries"]) == [
        "prompt",
        "memory",
        "skill",
        "subagent",
        "episode",
    ]
    assert data["entries"]["memory"]["check_git_status"]["version"] == 2

    assert store.delete("memory", entry.id) is True
    assert store.delete("memory", entry.id) is False
    assert store.list() == []


def test_skill_entries_require_a_python_reference(tmp_path):
    store = HarnessStore(tmp_path / "h")
    with pytest.raises(ValueError, match="Python reference"):
        store.create("skill", "Search", "use websearch")
    with pytest.raises(ValueError, match="callable or call_pattern"):
        store.create(
            "skill", "Search", "x", reference={"type": "python", "import": "websearch"}
        )
    entry = store.create(
        "skill",
        "Search",
        "use websearch",
        reference={"type": "python", "import": "websearch", "callable": "run"},
        arguments={"queries": {"type": "array", "required": True}},
    )
    # A content-only update keeps the reference and argument contract.
    updated = store.update("skill", entry.id, "Search", "use websearch for releases")
    assert updated.reference["import"] == "websearch"
    assert updated.arguments["queries"]["required"] is True


def test_two_stores_on_one_file_never_clobber_each_other(tmp_path):
    first = HarnessStore(tmp_path / "h")
    second = HarnessStore(tmp_path / "h")
    first.create("memory", "From first", "a")
    second.create("memory", "From second", "b")
    assert {e.id for e in first.list("memory")} == {"from_first", "from_second"}
    assert {e.id for e in second.list("memory")} == {"from_first", "from_second"}
    first.record_refinement("test", ["create memory:from_first"])
    assert [e.trigger for e in second.list_refinements()] == ["test"]


def test_view_layers_prefixes_and_ancestor_read_only(tmp_path):
    ancestor = HarnessStore(tmp_path / "parent")
    ancestor.create("memory", "Parent lesson", "use uv run")
    view = build_view(
        tmp_path / "child",
        global_dir=tmp_path / "global",
        ancestor_dirs=[tmp_path / "parent"],
    )
    view.create_memory("Child lesson", "own note")
    view.create_prompt_note("Shared policy", "never guess", global_=True)

    layers = [(layer, e.id) for layer, e in view.entries("memory")]
    assert layers == [("local", "child_lesson"), ("ancestor", "parent_lesson")]
    assert view.get("memory", "ancestor:parent_lesson").content == "use uv run"
    assert view.get("memory", "local:parent_lesson") is None
    assert view.get("prompt", "shared_policy").scope == "global"

    with pytest.raises(PermissionError):
        view.update_memory("ancestor:parent_lesson", "x", "y")
    with pytest.raises(PermissionError):
        view.delete_memory("ancestor:parent_lesson")
    # A global: prefix routes the edit to the global store without global_=True.
    view.update_prompt_note("global:shared_policy", "Shared policy", "verify first")
    assert view.global_.get("prompt", "shared_policy").version == 2

    overview = view.overview()
    assert (
        "[ancestor:parent_lesson]" in overview and "[global:shared_policy]" in overview
    )
    assert view.counts()["ancestors"] == 1
    assert view.counts()["global"]["prompt"] == 1


def test_view_without_global_rejects_global_writes(tmp_path):
    view = build_view(tmp_path / "local")
    with pytest.raises(RuntimeError, match="no global harness store"):
        view.create_memory("x", "y", global_=True)
    assert view.counts()["global"] is None


def test_query_terms_and_search_ranking(tmp_path):
    assert query_terms("worktree? rlm api 修复登录 naïve мир a") == [
        "worktree",
        "rlm",
        "api",
        "修复",
        "复登",
        "登录",
        "naïve",
        "мир",
    ]
    view = build_view(tmp_path / "h")
    view.create_memory("Pytest imports", "run pytest through the project venv")
    view.create_memory("Git status", "check git status before committing")
    view.create_memory("Pytest venv", "pytest and venv both appear here", path="pytest")
    ranked = [e.id for e in view.search("pytest venv")]
    assert ranked[0] == "pytest_venv"
    assert set(ranked) == {"pytest_venv", "pytest_imports"}
    assert [e.id for e in view.search("")] == [
        "pytest_venv",
        "git_status",
        "pytest_imports",
    ]
    assert [e.id for e in view.search("", limit=1)] == ["pytest_venv"]
    with pytest.raises(TypeError):
        view.search("x", limit=0)


def test_render_harness_caps_and_ranks(tmp_path):
    view = build_view(tmp_path / "h")
    assert "No saved harness entries yet." in render_harness(view)

    for index in range(8):
        view.create_memory(f"Note {index}", f"about {'pytest' if index == 6 else 'x'}")
    view.create_subagent("Reviewer", "review a diff for correctness")
    view.record_refinement("kernel: repeated failure", ["create memory:note_6"])

    block = render_harness(view, query="run pytest", can_delegate=True)
    assert block.startswith(HARNESS_INTRO)
    lines = block.splitlines()
    memory_lines = [line for line in lines if line.startswith("- [local:note_")]
    assert len(memory_lines) == 6
    assert memory_lines[0].startswith("- [local:note_6]")
    assert "- +2 more memory entries" in lines
    assert "ranked by relevance" in block
    assert "await rlm.agent.spawn(task, name=...)" in block
    assert "- [local:reviewer] Reviewer" in block
    assert "recent change notes: 1" in block
    assert "kernel: repeated failure: create memory:note_6" in block

    leaf = render_harness(view, can_delegate=False, has_ipython=False)
    assert "rlm.agent.spawn" not in leaf and "rlm.harness.harness()" not in leaf


def test_harness_config_and_ancestor_context():
    config = make_runtime_config()
    assert config.harness == HarnessConfig()
    assert config.harness.enabled and config.harness.global_dir is None

    context = (
        InvocationContext().child("/s/root/harness").child("/s/root/sub-a/harness")
    )
    assert context.depth == 2
    assert context.ancestor_harness_dirs == ("/s/root/sub-a/harness", "/s/root/harness")
    assert InvocationContext().child(None).ancestor_harness_dirs == ()

    with pytest.raises(ValueError):
        HarnessConfig(max_prompt_entries_per_kind=0)
    with pytest.raises(ValueError):
        HarnessConfig(unknown=True)  # type: ignore[call-arg]


def test_harness_env_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv("RLM_HARNESS_BROKERED", raising=False)
    monkeypatch.delenv("RLM_HARNESS_REMOTE", raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        harness()
    explicit = harness(session_dir=tmp_path / "s")
    assert explicit.local.dir == local_dir(tmp_path / "s").resolve()

    monkeypatch.setenv("RLM_HARNESS_BROKERED", "1")
    view = harness()
    assert isinstance(view, RemoteHarnessView)
    with pytest.raises(RuntimeError, match="outside an active cell"):
        view.list("memory")
    with pytest.raises(AttributeError, match="keeps out of the kernel"):
        view.local  # noqa: B018

    monkeypatch.setenv("RLM_HARNESS_REMOTE", "1")
    assert isinstance(harness(session_dir=tmp_path / "elsewhere"), RemoteHarnessView)
    assert isinstance(harness(session_dir=tmp_path / "s"), RemoteHarnessView)
    (local_dir(tmp_path / "s")).mkdir(parents=True)
    assert harness(session_dir=tmp_path / "s").local.dir == explicit.local.dir


def _split(config: RuntimeConfig) -> RuntimeConfig:
    return config.model_copy(
        update={
            "execution_command": (sys.executable, "-m", "rlm.execution"),
            "builtin_tools": ("ipython",),
        }
    )


@pytest.mark.parametrize("split", [False, True])
async def test_engine_renders_harness_and_kernel_writes_to_it(session, tmp_path, split):
    """The kernel's rlm.harness view targets the session's store through the broker,
    with the view's errors and without its path, and the system prompt carries the
    harness block with what was already recorded. Each write is audited in the store's
    change records and counted in the session metrics; a skill must name a module the
    kernel can import."""
    global_dir = tmp_path / "global"
    HarnessStore(global_dir, scope="global").create(
        "prompt", "Global policy", "verify before claiming success"
    )
    code = (
        "h = rlm.harness.harness()\n"
        "h.create_memory('Kernel lesson', 'written from the kernel')\n"
        "print(h.get('prompt', 'global:global_policy').content)\n"
        "try:\n"
        "    h.create_memory('Kernel lesson', 'again')\n"
        "except ValueError as error:\n"
        "    print('ValueError:', error)\n"
        "try:\n"
        "    print(h.local.dir)\n"
        "except AttributeError as error:\n"
        "    print(error)\n"
        "try:\n"
        "    h.create_skill('Bogus', 'x', reference={'type': 'python',\n"
        "        'import': 'no_such_module', 'callable': 'run'}, arguments={})\n"
        "except ValueError as error:\n"
        "    print('SkillError:', error)\n"
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": code})]),
            DummyMessage(content="ok"),
        ]
    )
    config = make_runtime_config(harness=HarnessConfig(global_dir=str(global_dir)))
    if split:
        config = _split(config)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    result = await engine.run("remember things")

    output = tool_result(client)
    assert "verify before claiming success" in output
    assert "ValueError:" in output
    assert "keeps out of the kernel" in output
    assert "SkillError: skill references unknown module 'no_such_module'" in output
    assert str(local_dir(session.dir).resolve()) not in output
    system_prompt = client.calls[0]["messages"][0]["content"]
    assert HARNESS_INTRO in system_prompt
    assert "[global:global_policy] Global policy" in system_prompt
    assert result.answer == "ok"

    stored = json.loads((local_dir(session.dir) / "harness_state.json").read_text())
    assert (
        stored["entries"]["memory"]["kernel_lesson"]["content"]
        == "written from the kernel"
    )
    (audit,) = HarnessStore(local_dir(session.dir)).results()
    assert (audit["trigger"], audit["summary"]) == (
        "agent",
        "create memory:kernel_lesson",
    )
    (edit,) = audit["applied_edits"]
    assert edit["before"] is None
    assert edit["after"]["content"] == "written from the kernel"
    snapshot = engine.execution_snapshot()
    assert snapshot["limits"]["harness_global"] is True
    assert snapshot["metrics"]["num_harness_writes"] == 1
    assert snapshot["metrics"]["num_harness_writes_global"] == 0


async def test_disabled_harness_leaves_prompt_and_kernel_untouched(session):
    client = DummyClient(
        [
            DummyMessage(
                tool_calls=[
                    DummyToolCall(
                        "ipython",
                        {
                            "code": "import os; print(os.environ.get('RLM_HARNESS_BROKERED'))"
                        },
                    )
                ]
            ),
            DummyMessage(content="ok"),
        ]
    )
    config = make_runtime_config(harness=HarnessConfig(enabled=False))
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    await engine.run("no harness")

    assert tool_result(client).strip() == "None"
    assert HARNESS_INTRO not in client.calls[0]["messages"][0]["content"]
    assert not local_dir(session.dir).exists()
    assert engine.execution_snapshot()["limits"]["harness_enabled"] is False


def test_runtime_config_copies_harness_to_children():
    config = RuntimeConfig(
        **{
            **make_runtime_config().model_dump(),
            "harness": HarnessConfig(global_dir="/g"),
        }
    )
    child = config.model_copy(update={"invocation": config.invocation.child("/p")})
    assert child.harness.global_dir == "/g"
    assert child.invocation.ancestor_harness_dirs == ("/p",)


async def test_spawned_child_inherits_parent_store_as_ancestor(tmp_path):
    """The supervisor hands each child its parent's local harness directory."""
    seen: list[tuple[int, tuple[str, ...]]] = []

    class Engine:
        def __init__(self, *, runtime_config, session, **kwargs):
            self.runtime_config = runtime_config
            self.session = session

        async def prompt(self, prompt: str) -> RLMResult:
            context = self.runtime_config.invocation
            seen.append((context.depth, context.ancestor_harness_dirs))
            return RLMResult(answer="done", session_dir=self.session.dir)

        async def aclose(self) -> None:
            pass

    session = Session(tmp_path / "root")
    config = make_runtime_config(
        policy=ExecutionPolicy(max_depth=2),
        harness=HarnessConfig(global_dir=str(tmp_path / "global")),
    )
    supervisor = SessionTreeSupervisor(
        root_session=session,
        runtime_config=config,
        cwd=str(tmp_path),
        engine_factory=Engine,
    )
    await supervisor.start()
    scope = await supervisor.open_scope(supervisor.root_id)
    endpoint = supervisor.endpoint_for(supervisor.root_id)
    try:
        child = supervisor._spawn(
            supervisor._caller(endpoint.capability, scope), scope, "task", None, False
        )
        await child.done.wait()
    finally:
        await supervisor.close_scope(scope)
        await supervisor.aclose()
        session.close()

    assert seen == [(1, (str(local_dir(session.dir)),))]
    assert child.runtime_config.harness.global_dir == str(tmp_path / "global")


def _write_package(root, name: str, body: str, *, skill_md: bool = True) -> None:
    package = root / name / "src" / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(body)
    if skill_md:
        (root / name / "SKILL.md").write_text(
            f"# {name}\n\nCall `await {name}(...)`.\n"
        )


def test_list_authored_skills_checks_the_contract_without_importing(tmp_path):
    from rlm.tools.skills import discover_skills, list_authored_skills

    assert list_authored_skills(None) == []
    assert list_authored_skills(tmp_path / "missing") == []
    root = tmp_path / "skills"
    _write_package(root, "word_count", "async def run(text: str) -> int: ...\n")
    _write_package(root, "no_md", "async def run(): ...\n", skill_md=False)
    (root / "flat").mkdir()
    (root / "flat" / "__init__.py").write_text("async def run(): ...\n")
    _write_package(root, "bad_name", "async def run(): ...\n")
    (root / "bad_name" / "pyproject.toml").write_text('[project]\nname = "bad-name"\n')
    _write_package(root, "good_name", "async def run(): ...\n")
    (root / "good_name" / "pyproject.toml").write_text(
        '[project]\nname = "rlm-skill-good_name"\n'
    )
    (root / "not a package").mkdir()
    (root / "pdf-tools" / "scripts").mkdir(parents=True)  # an instruction-only skill
    (root / "pdf-tools" / "SKILL.md").write_text("---\nname: pdf-tools\n---\n")

    skills = {s.name: s for s in list_authored_skills(root)}
    assert set(skills) == {"word_count", "no_md", "flat", "bad_name", "good_name"}
    assert skills["word_count"].error is None
    assert skills["word_count"].path == str(root / "word_count" / "src")
    assert skills["word_count"].skill_md == str(root / "word_count" / "SKILL.md")
    assert skills["good_name"].error is None
    assert skills["no_md"].error == "expected no_md/SKILL.md"
    assert skills["flat"].error == "expected flat/src/flat/__init__.py"
    assert "'rlm-skill-bad_name'" in skills["bad_name"].error
    assert discover_skills(None, root)[-5:] == sorted(skills)

    _write_package(root, "say", "async def run(s: str) -> str: ...\n")
    with pytest.raises(ValueError, match="installed and authored: say"):
        discover_skills(None, root)
    # The fixture packages are editable-installed from this directory, as install.sh
    # installs from the skills root, so they are installed tools rather than authored.
    assert list_authored_skills(SKILL_FIXTURES_DIR) == []


@pytest.mark.parametrize("split", [False, True])
async def test_authored_packages_are_importable_in_the_kernel(
    session, tmp_path, monkeypatch, split
):
    """Under split execution the worker's kernel imports a mirror of the skills root,
    and the prompt names the mirror."""
    root = tmp_path / "skills"
    monkeypatch.setattr("rlm.engine.SKILLS_ROOT", root)
    _write_package(
        root,
        "word_count",
        'async def run(text: str, top: int = 5) -> str:\n    """Count words."""\n    return f"{len(text.split())} words"\n',
    )
    _write_package(root, "undocumented", "async def run() -> str:\n    return 'ok'\n")
    _write_package(root, "broken", "import definitely_missing_module\n")
    _write_package(root, "sync_run", "def run():\n    return 1\n")
    _write_package(root, "no_md", "async def run(): ...\n", skill_md=False)
    code = (
        "print(await word_count('a b c'))\n"
        "print(inspect.signature(word_count))\n"
        "print(undocumented.__doc__.strip())\n"
        "for bad in (broken, sync_run, no_md):\n"
        "    try:\n"
        "        await bad()\n"
        "    except RuntimeError as e:\n"
        "        print(e)\n"
        "print(os.environ['RLM_HARNESS_SKILLS_DIR'])"
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": code})]),
            DummyMessage(content="ok"),
        ]
    )
    config = make_runtime_config(harness=HarnessConfig(author_skills=True))
    if split:
        config = _split(config)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    await engine.run("use the authored skill")

    output = tool_result(client)
    kernel_root = Path(output.strip().splitlines()[-1])
    assert (kernel_root != root) is split
    assert "3 words" in output
    assert "(text: str, top: int = 5)" in output
    assert "Call `await undocumented(...)`." in output
    assert "'broken' is unusable: import failed" in output
    assert "definitely_missing_module" in output
    assert "'sync_run' is unusable: it must define `async def run(...)`" in output
    assert "'no_md' is unusable: expected no_md/SKILL.md" in output
    system_prompt = client.calls[0]["messages"][0]["content"]
    assert "`word_count`" in system_prompt and "`broken`" in system_prompt
    assert f"persist across sessions under {kernel_root}" in system_prompt
    assert (
        f"- word_count: (file: {kernel_root / 'word_count' / 'SKILL.md'})"
        in system_prompt
    )
    assert engine.execution_snapshot()["limits"]["harness_author_skills"] is True


@pytest.mark.parametrize("split", [False, True])
async def test_load_skills_brings_a_package_written_mid_session_into_the_kernel(
    session, tmp_path, monkeypatch, split
):
    """Under split execution a package written in the worker's mirror comes back to
    the skills root, where the engine announces it at the path the kernel sees."""
    root = tmp_path / "skills"
    monkeypatch.setattr("rlm.engine.SKILLS_ROOT", root)
    write_package = (
        "from pathlib import Path\n"
        "root = Path(os.environ['RLM_HARNESS_SKILLS_DIR'])\n"
        "pkg = root / 'greeter' / 'src' / 'greeter'\n"
        "pkg.mkdir(parents=True, exist_ok=True)\n"
        "(pkg / '__init__.py').write_text(BODY)\n"
        "(root / 'greeter' / 'SKILL.md').write_text('# greeter')\n"
    )
    first = (
        "BODY = 'async def run(name: str) -> str:\\n    return f\"hi {name}\"\\n'\n"
        + write_package
        + "print(rlm.harness.load_skills())\n"
        "print(await greeter(name='ann'))\n"
        "print(rlm.harness.load_skills('say', 'nope'))\n"
        "print(root)\n"
    )
    second = (
        "BODY = 'async def run(name: str) -> str:\\n    return f\"bye {name}\"\\n'\n"
        + write_package
        + "print(rlm.harness.load_skills('greeter'))\n"
        "print(await greeter(name='ann'))\n"
        "print(inspect.signature(greeter))\n"
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": first})]),
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": second})]),
            DummyMessage(content="ok"),
        ]
    )
    config = make_runtime_config(harness=HarnessConfig(author_skills=True))
    if split:
        config = _split(config)
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    await engine.run("author a skill")

    output = tool_result(client)
    kernel_root = Path(output.strip().splitlines()[-1])
    assert (kernel_root != root) is split
    assert "{'greeter': None}" in output and "hi ann" in output
    assert "'say': \"'say' is an installed or generated Python tool\"" in output
    assert "'nope': \"no package 'nope' under" in output
    output = tool_result(client, turn=1)
    assert "{'greeter': None}" in output and "bye ann" in output
    assert "(name: str)" in output
    assert "programmatic_tool_calls.jsonl" in {p.name for p in session.dir.iterdir()}
    # The root did not exist when the prompt was built; the next build's scan finds it.
    assert "- greeter:" not in client.calls[0]["messages"][0]["content"]
    assert [doc.name for doc in discover_skill_docs(root)] == ["greeter"]
    # Meanwhile the next model step announces it once, with the load hint.
    notices = [
        m["content"]
        for m in client.calls[1]["messages"]
        if '<runtime_event kind="skills">' in str(m.get("content"))
    ]
    assert len(notices) == 1
    assert f"- greeter: (file: {kernel_root / 'greeter' / 'SKILL.md'})" in notices[0]
    assert 'rlm.harness.load_skills("<name>")' in notices[0]
    later = [str(m.get("content")) for m in client.calls[2]["messages"]]
    assert sum('<runtime_event kind="skills">' in c for c in later) == 1


def test_render_harness_mentions_skills_dir_only_when_set(tmp_path):
    view = build_view(tmp_path / "h")
    assert "Authored skills persist" not in render_harness(view)
    assert "Authored skills persist" not in render_harness(
        view, skills_dir="/s", has_ipython=False
    )
    block = render_harness(view, skills_dir="/s")
    assert "Authored skills persist across sessions under /s" in block
    assert "/s/<name>/src/<name>/__init__.py" in block and "/s/<name>/SKILL.md" in block


def _episode_metadata(**overrides):
    return {
        "session_dir": "/tmp/abc",
        "session_id": "abc",
        "stop_reason": "done",
        "prompts": ["fix the parser"],
        "turns": 3,
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "cwd": "/repo",
        "blocks": [],
        "started_at": 1.0,
        "ended_at": 2.0,
        **overrides,
    }


def test_episode_entries_are_engine_owned(tmp_path):
    store = HarnessStore(tmp_path / "g", scope="global")
    entry = store.upsert(
        "episode",
        "fix the parser",
        "Outcome (done): fixed",
        id="episode-abc",
        path="episodes/2026-09",
        metadata=_episode_metadata(),
        source="engine",
    )
    assert entry.kind == "episode" and store.count("episode") == 1
    reloaded = HarnessStore(tmp_path / "g", scope="global").load()
    assert reloaded.get("episode", "episode-abc").metadata == _episode_metadata()
    view = build_view(local_dir(tmp_path), global_dir=tmp_path / "g")
    assert view.counts()["global"]["episode"] == 1
    assert "episode: 1\n  - [global:episode-abc] fix the parser" in view.overview()
    assert [e.id for e in view.search("parser", kind="episode")] == ["episode-abc"]
    for call in (
        lambda: view.create("episode", "t", "c", global_=True),
        lambda: view.update("episode", "global:episode-abc", "t", "c"),
        lambda: view.delete("episode", "global:episode-abc"),
    ):
        with pytest.raises(PermissionError, match="written by the engine"):
            call()
    assert reloaded.load().count("episode") == 1

    legacy = tmp_path / "old"
    legacy.mkdir()
    (legacy / "harness_state.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "entries": {"prompt": {}, "memory": {}, "skill": {}, "subagent": {}},
                "refinements": [],
            }
        )
    )
    assert HarnessStore(legacy).load().count("episode") == 0


@pytest.mark.parametrize("record", [True, False])
async def test_root_session_records_an_episode_at_close(session, tmp_path, record):
    global_dir = tmp_path / "global"
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": "1"})]),
            DummyMessage(content="fixed the parser"),
        ]
    )
    config = make_runtime_config(
        harness=HarnessConfig(global_dir=str(global_dir), record_episodes=record)
    )
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    result = await engine.run("fix the parser\nsecond line")

    assert result.answer == "fixed the parser"
    assert engine.execution_snapshot()["limits"]["record_episodes"] is record
    store = HarnessStore(global_dir, scope="global").load()
    episodes = store.list("episode")
    records = [
        r
        for r in read_records(session.dir / "messages.jsonl")
        if r["type"] == "episode"
    ]
    if not record:
        assert episodes == [] and records == []
        return
    (episode,) = episodes
    assert episode.id == f"episode-{session.dir.name}"
    assert episode.title == "fix the parser"
    assert episode.source == "engine"
    assert episode.content == (
        "Prompts (1):\n1. fix the parser\n\n(no compaction)\n\n"
        "Outcome (done): fixed the parser"
    )
    meta = episode.metadata
    assert meta["session_dir"] == str(session.dir)
    assert meta["stop_reason"] == "done"
    assert meta["prompts"] == ["fix the parser"] and meta["turns"] == 2
    assert episode.path == episode_path(meta["started_at"], session.dir.name)
    assert re.fullmatch(
        r"episodes/\d{4}-\d{2}/\d{2}T\d{6}\.\d{3}-" + session.dir.name, episode.path
    )
    assert meta["blocks"] == []
    assert meta["ended_at"] >= meta["started_at"]
    assert records[0]["id"] == episode.id
    assert records[0]["global_dir"] == str(global_dir.resolve())


async def test_compacted_session_episode_carries_its_blocks(session, tmp_path):
    global_dir = tmp_path / "global"
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": "1"})]),
            DummyMessage(content="branch one summary"),
            DummyMessage(content="done"),
        ]
    )
    config = make_runtime_config(
        policy=ExecutionPolicy(summarize_at_tokens=1),
        harness=HarnessConfig(global_dir=str(global_dir), record_episodes=True),
    )
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore
    await engine.run("task")
    await engine.aclose()

    store = HarnessStore(global_dir, scope="global").load()
    (episode,) = store.list("episode")
    assert "\n\n[tier 1 | branch 0 |" in episode.content
    assert "branch one summary" in episode.content
    assert [b["tier"] for b in episode.metadata["blocks"]] == [1]
    assert episode.version == 1


async def test_child_sessions_record_no_episode(session, tmp_path):
    global_dir = tmp_path / "global"
    config = make_runtime_config(
        invocation=InvocationContext(depth=1),
        harness=HarnessConfig(global_dir=str(global_dir), record_episodes=True),
    )
    engine = RLMEngine(
        client=DummyClient([]),  # type: ignore
        session=session,
        runtime_config=config,
    )
    engine._prompt_lines = ["child task"]
    engine._harness = build_view(local_dir(session.dir), global_dir=global_dir)

    engine._record_episode()
    engine.close()

    assert HarnessStore(global_dir, scope="global").load().count("episode") == 0


async def test_multi_prompt_episode_lists_every_prompt(session, tmp_path):
    global_dir = tmp_path / "global"
    answers = [DummyMessage(content=f"answer {i}") for i in range(12)]
    config = make_runtime_config(
        harness=HarnessConfig(global_dir=str(global_dir), record_episodes=True)
    )
    engine = RLMEngine(
        client=DummyClient(answers), session=session, runtime_config=config
    )  # type: ignore
    try:
        for i in range(12):
            await engine.prompt(f"step {i}\ndetails")
    finally:
        await engine.aclose()

    (episode,) = HarnessStore(global_dir, scope="global").load().list("episode")
    assert episode.title == "step 0"
    assert episode.content.startswith(
        "Prompts (12):\n1. step 0\n2. step 1\n"
        + "".join(f"{i + 1}. step {i}\n" for i in range(2, 10))
        + "... +2 more\n\n(no compaction)\n\nOutcome (done): answer 11"
    )
    assert episode.metadata["prompts"] == [f"step {i}" for i in range(12)]
    assert [
        e.id
        for e in build_view(local_dir(tmp_path), global_dir=global_dir).search(
            "step 7", kind="episode"
        )
    ] == [episode.id]


def test_episode_paths_sort_chronologically():
    first = episode_path(1_758_400_000.000, "bbbb")
    same_ms = episode_path(1_758_400_000.000, "aaaa")
    later = episode_path(1_758_400_000.001, "aaaa")
    next_month = episode_path(1_761_000_000.0, "0000")
    assert first == "episodes/2025-09/20T202640.000-bbbb"
    assert sorted([next_month, later, first, same_ms]) == [
        same_ms,
        first,
        later,
        next_month,
    ]
    assert next_month.startswith("episodes/2025-10/")


def test_entry_payloads_are_validated_by_kind(tmp_path):
    store = HarnessStore(tmp_path / "h")
    with pytest.raises(ValueError, match="session_id"):
        store.upsert(
            "episode", "t", "c", id="episode-x", metadata={"session_dir": "/tmp/x"}
        )
    with pytest.raises(ValueError, match="started_at"):
        store.upsert(
            "episode",
            "t",
            "c",
            id="episode-x",
            metadata=_episode_metadata(started_at="soon"),
        )
    with pytest.raises(ValueError, match="arguments"):
        store.create(
            "skill",
            "Search",
            "x",
            reference={"type": "python", "import": "websearch", "callable": "run"},
            arguments={"queries": "a list"},
        )
    entry = store.create(
        "skill",
        "Search",
        "x",
        reference={
            "type": "python",
            "import": "websearch",
            "callable": "run",
            "note": 1,
        },
        arguments={"queries": {"type": "array", "required": True}},
    )
    # Payloads are normalized: known fields filled in, unknown ones kept.
    assert entry.reference == {
        "type": "python",
        "import": "websearch",
        "callable": "run",
        "call_pattern": None,
        "note": 1,
    }
    assert entry.arguments == {
        "queries": {
            "type": "array",
            "required": True,
            "default": None,
            "description": None,
        }
    }
    # Memory metadata stays free-form.
    free = store.create("memory", "m", "c", metadata={"anything": [1, 2]})
    assert free.metadata == {"anything": [1, 2]}

    state = tmp_path / "h" / "harness_state.json"
    data = json.loads(state.read_text())
    data["entries"]["skill"]["search"]["reference"] = {"type": "python"}
    state.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid skill entry 'search'"):
        HarnessStore(tmp_path / "h").load()


def test_view_methods_are_self_documenting():
    # `help(h)` is the model's reference for everything the prompt leaves out.
    undocumented = [
        name
        for name in dir(HarnessView)
        if not name.startswith("_")
        and not (getattr(HarnessView, name).__doc__ or "").strip()
    ]
    assert undocumented == []


def test_remote_harness_dispatch_mirrors_the_view(tmp_path):
    """A kernel's calls run on the view its engine would build, and come back with the
    same values, layers and error types."""
    parent = tmp_path / "parent"
    HarnessStore(parent).create("memory", "Parent lesson", "from the parent")
    view = agent_view(
        tmp_path / "child",
        HarnessConfig(global_dir=str(tmp_path / "g")),
        (str(parent),),
    )

    def call(method, *args, **kwargs):
        response = dispatch(view, method, list(args), kwargs)
        return json.loads(json.dumps(response))

    entry = decode(call("create_memory", "Lesson", "content")["value"])
    assert isinstance(entry, HarnessEntry) and entry.id == "lesson"
    entries = decode(call("entries", "memory")["value"])
    assert [(layer, e.id) for layer, e in entries] == [
        ("local", "lesson"),
        ("ancestor", "parent_lesson"),
    ]
    assert call("create_memory", "Lesson", "again")["raised"]["type"] == "ValueError"
    assert (
        call("delete_memory", "ancestor:parent_lesson")["raised"]["type"]
        == "PermissionError"
    )
    assert dispatch(view, "list", ["memory"], {}, read_only=True)["value"]
    assert dispatch(view, "create_memory", ["New", "x"], {}, read_only=True) == {
        "raised": {
            "type": "PermissionError",
            "message": "another session's harness is read-only",
        }
    }
    assert dispatch(None, "list", [], {}) == {
        "raised": {
            "type": "RuntimeError",
            "message": "the continual harness is disabled for this session",
        }
    }
    assert agent_view(tmp_path, HarnessConfig(enabled=False), ()) is None
    for name in METHODS:
        remote, local = getattr(RemoteHarnessView, name), getattr(HarnessView, name)
        assert inspect.signature(remote) == inspect.signature(local)
        assert remote.__doc__ == local.__doc__


async def test_split_kernel_reads_a_past_episode_through_the_supervisor(
    session, tmp_path
):
    """An episode's session directory is on the engine's machine; the supervisor
    serves its ledger and store to a split kernel, and nothing else."""
    harness_config = HarnessConfig(
        global_dir=str(tmp_path / "global"), record_episodes=True
    )
    past = Session(tmp_path / "past")
    await RLMEngine(
        client=DummyClient([DummyMessage(content="fixed the parser")]),  # type: ignore
        session=past,
        runtime_config=make_runtime_config(harness=harness_config),
    ).run("fix the parser")
    code = (
        "(episode,) = rlm.harness.harness().list('episode')\n"
        "past = await rlm.history(episode.metadata['session_dir'])\n"
        "print(past.user_messages()[0]['content'])\n"
        "try:\n"
        f"    await rlm.history({str(tmp_path / 'elsewhere')!r})\n"
        "except RuntimeError as error:\n"
        "    print('refused:', error)\n"
        "try:\n"
        f"    rlm.harness.harness({str(tmp_path / 'elsewhere')!r}).list('memory')\n"
        "except RuntimeError as error:\n"
        "    print('store refused:', error)\n"
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": code})]),
            DummyMessage(content="ok"),
        ]
    )
    config = _split(make_runtime_config(harness=harness_config))
    engine = RLMEngine(client=client, session=session, runtime_config=config)  # type: ignore

    await engine.run("what did the last session do?")

    output = tool_result(client)
    assert "fix the parser" in output
    assert (
        "refused:" in output and "is not an episode in this agent's harness" in output
    )
    assert "store refused:" in output
