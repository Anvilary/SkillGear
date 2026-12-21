"""Tests for Claude Code, Codex CLI, Antigravity CLI, and Pi parsers."""

from __future__ import annotations

from pathlib import Path

from skillgear.models import ProfileConfig
from skillgear.parsers import discover_profile_logs, parse_profile_session
from tests.conftest import write_jsonl


def test_claude_parser_subagents_and_skill_telemetry(tmp_path: Path) -> None:
    claude_home = tmp_path / ".claude"
    proj = claude_home / "projects" / "-synth-repo"
    main_log = proj / "sess-100.jsonl"
    sub_log = proj / "sess-100" / "subagents" / "agent-sub1.jsonl"
    orphan_legacy_sub = proj / "agent-legacy.jsonl"

    write_jsonl(
        main_log,
        [
            {
                "type": "system",
                "subtype": "init",
                "skills": ["commit-signing", "release-check"],
                "timestamp": "2026-11-01T10:00:00Z",
            },
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "sess-100",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-01T10:00:01Z",
                "message": {"role": "user", "content": "Run the test suite and prepare commit."},
            },
            {
                "type": "api-request-blob",
                "message": {"role": "user", "content": "Duplicate blob"},
            },
            {
                "type": "assistant",
                "uuid": "a1",
                "timestamp": "2026-11-01T10:00:05Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Skill", "input": {"skill": "commit-signing"}},
                        {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "pytest -ra"}},
                    ],
                },
            },
            {
                "type": "user",
                "uuid": "u2",
                "timestamp": "2026-11-01T10:00:06Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok", "is_error": False}],
                },
            },
        ],
    )
    write_jsonl(
        sub_log,
        [
            {
                "type": "user",
                "message": {"role": "user", "content": "Subagent internal prompt must not count as user turn"},
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "sub-t1",
                            "name": "Read",
                            "input": {"file_path": "/synth/.claude/skills/release-check/SKILL.md"},
                        },
                        {"type": "tool_use", "id": "sub-t2", "name": "Bash", "input": {"command": "ruff check ."}},
                    ],
                },
            },
        ],
    )
    write_jsonl(orphan_legacy_sub, [{"type": "user", "message": {"content": "Legacy subagent"}}])

    prof = ProfileConfig(name="claude", kind="claude", home=claude_home)
    logs = discover_profile_logs(prof)
    assert logs == [main_log]

    rec = parse_profile_session(main_log, prof)
    assert rec.session_id == "sess-100"
    assert rec.subagent_files_merged == 1
    assert [t.text for t in rec.user_turns()] == ["Run the test suite and prepare commit."]
    assert rec.visible_skills_status == "observed"
    assert rec.visible_skills == ["commit-signing", "release-check"]
    assert rec.read_skills_status == "observed"
    assert rec.read_skills == ["commit-signing", "release-check"]
    assert [c.normalized_command for c in rec.commands] == ["pytest -ra", "ruff check ."]


def test_codex_parser_rollout_exec_and_zst_handling(tmp_path: Path) -> None:
    codex_home = tmp_path / ".codex00"
    rollout = codex_home / "sessions" / "2026" / "11" / "02" / "rollout-abc.jsonl"
    exec_log = codex_home / "sessions" / "2026" / "11" / "03" / "rollout-exec.jsonl"
    zst_log = codex_home / "sessions" / "2026" / "11" / "04" / "rollout-old.jsonl.zst"

    write_jsonl(
        rollout,
        [
            {
                "type": "session_meta",
                "timestamp": "2026-11-02T09:00:00Z",
                "payload": {"id": "codex-thread-1", "cwd": "/synth/repo"},
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-02T09:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": (
                        "<skills_instructions>\n"
                        "## Available skills\n"
                        "- pr-review (file: /synth/.codex00/skills/pr-review/SKILL.md)\n"
                        "</skills_instructions>"
                    ),
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-02T09:00:02Z",
                "payload": {"type": "message", "role": "user", "content": "Review this PR carefully."},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-02T09:00:02Z",
                "payload": {"type": "user_message", "message": "Review this PR carefully."},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-02T09:00:05Z",
                "payload": {
                    "type": "item_completed",
                    "item": {
                        "id": "cmd-1",
                        "type": "CommandExecution",
                        "command": ["cat", "/synth/.codex00/skills/pr-review/SKILL.md"],
                        "exit_code": 0,
                    },
                },
            },
        ],
    )
    write_jsonl(
        exec_log,
        [
            {"type": "thread.started", "thread_id": "exec-2"},
            {
                "type": "item.completed",
                "item": {"id": "i1", "type": "command_execution", "command": "make check", "exit_code": 0},
            },
        ],
    )
    zst_log.parent.mkdir(parents=True, exist_ok=True)
    zst_log.write_bytes(b"compressed-placeholder")

    prof = ProfileConfig(name="codex00", kind="codex", home=codex_home)
    discovered = discover_profile_logs(prof)
    assert len(discovered) == 3

    rec = parse_profile_session(rollout, prof)
    assert rec.session_id == "codex-thread-1"
    assert len(rec.user_turns()) == 1
    assert rec.visible_skills_status == "observed"
    assert rec.visible_skills == ["pr-review"]
    assert rec.read_skills_status == "observed"
    assert rec.read_skills == ["pr-review"]

    exec_rec = parse_profile_session(exec_log, prof)
    assert exec_rec.visible_skills_status == "unknown"
    assert exec_rec.read_skills_status == "observed"

    zst_rec = parse_profile_session(zst_log, prof)
    assert zst_rec.unreadable_reason == "compressed_zst_unsupported"
    assert zst_rec.visible_skills_status == "unknown"
    assert zst_rec.read_skills_status == "unknown"


def test_antigravity_parser_prefers_full_and_marks_unknown_visibility(tmp_path: Path) -> None:
    prof_home = tmp_path / ".local" / "share" / "agy01-profile" / "home"
    logs_dir = prof_home / ".gemini" / "antigravity-cli" / "brain" / "conv-42" / ".system_generated" / "logs"
    short_log = logs_dir / "transcript.jsonl"
    full_log = logs_dir / "transcript_full.jsonl"

    write_jsonl(short_log, [{"type": "USER_INPUT", "content": "ignored short"}])
    write_jsonl(
        full_log,
        [
            {
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "step_index": 0,
                "timestamp": "2026-11-05T12:00:00Z",
                "content": (
                    "<USER_REQUEST>\nFix the linter error.\n</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>\nCommand Working Directory: /synth/demo\n</ADDITIONAL_METADATA>"
                ),
            },
            {
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "step_index": 1,
                "timestamp": "2026-11-05T12:00:05Z",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "read_file",
                        "args": {"Path": "/synth/.gemini/antigravity-cli/skills/lint-guard/SKILL.md"},
                    },
                    {
                        "id": "c2",
                        "name": "run_command",
                        "args": {"CommandLine": "ruff check ."},
                    },
                ],
            },
            {
                "type": "GENERIC",
                "source": "MODEL",
                "step_index": 2,
                "tool_call_id": "c1",
                "status": "DONE",
                "content": "Created At: 2026-11-05T12:00:05Z\nSkill contents...",
            },
            {
                "type": "GENERIC",
                "source": "MODEL",
                "step_index": 3,
                "tool_call_id": "c2",
                "status": "DONE",
                "content": "Command exited with code 0.\nAll checks passed!",
            },
        ],
    )

    prof = ProfileConfig(name="agy01", kind="antigravity-cli", home=prof_home)
    discovered = discover_profile_logs(prof)
    assert discovered == [full_log]

    rec = parse_profile_session(full_log, prof)
    assert rec.session_id == "conv-42"
    assert rec.cwd == "/synth/demo"
    assert [t.text for t in rec.user_turns()] == ["Fix the linter error."]
    assert rec.visible_skills_status == "unknown"
    assert rec.read_skills_status == "observed"
    assert rec.read_skills == ["lint-guard"]
    assert [c.normalized_command for c in rec.commands] == ["ruff check ."]


def test_pi_parser_active_branch_and_compaction(tmp_path: Path) -> None:
    pi_agent = tmp_path / ".pi" / "agent"
    sess_file = pi_agent / "sessions" / "demo" / "2026-11-06_session.jsonl"

    write_jsonl(
        sess_file,
        [
            {"type": "session", "id": "pi-s1", "cwd": "/synth/demo", "timestamp": "2026-11-06T08:00:00Z"},
            {
                "type": "message",
                "id": "n1",
                "parentId": None,
                "timestamp": "2026-11-06T08:00:01Z",
                "message": {"role": "user", "content": "Check tests."},
            },
            {
                "type": "message",
                "id": "n2_abandoned",
                "parentId": "n1",
                "timestamp": "2026-11-06T08:00:02Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": "tc-old", "name": "bash", "arguments": {"command": "rm -rf build"}}],
                },
            },
            {
                "type": "compaction",
                "id": "n3",
                "parentId": "n1",
                "timestamp": "2026-11-06T08:00:03Z",
                "summary": "Earlier turns compacted",
            },
            {
                "type": "message",
                "id": "n4",
                "parentId": "n3",
                "timestamp": "2026-11-06T08:00:04Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "tc-1",
                            "name": "read",
                            "arguments": {"path": "/synth/.pi/agent/skills/test-guard/SKILL.md"},
                        },
                        {
                            "type": "toolCall",
                            "id": "tc-2",
                            "name": "bash",
                            "arguments": {"command": "pytest -q"},
                        },
                    ],
                },
            },
            {
                "type": "message",
                "id": "n5",
                "parentId": "n4",
                "timestamp": "2026-11-06T08:00:05Z",
                "message": {"role": "toolResult", "toolCallId": "tc-2", "isError": False, "content": "passed"},
            },
        ],
    )

    prof = ProfileConfig(name="pi", kind="pi", home=pi_agent)
    rec = parse_profile_session(sess_file, prof)
    assert rec.session_id == "pi-s1"
    assert rec.compaction_events_stripped == 1
    assert [c.normalized_command for c in rec.commands] == ["pytest -q"]
    assert rec.visible_skills_status == "unknown"
    assert rec.read_skills_status == "observed"
    assert rec.read_skills == ["test-guard"]


def _count_completed_codex_commands(rows: list[dict]) -> int:
    """Independent reference oracle for completed Codex command events in a synthetic session."""
    shell_names = {"bash", "shell", "exec_command", "local_shell", "unified_exec", "container.exec"}
    incomplete = {"in_progress", "running", "pending", "queued"}
    completed_ids: set[str] = set()
    completed_count = 0
    outputs: set[str] = set()
    fallback_calls: list[tuple[str, str]] = []

    for row in rows:
        kind = row.get("type")
        pl = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if kind == "item.completed":
            it = row.get("item") or {}
            if it.get("type") == "command_execution" and str(it.get("status") or "").lower() not in incomplete:
                cid = str(it.get("call_id") or it.get("id") or f"exec-{completed_count}")
                if cid not in completed_ids:
                    completed_ids.add(cid)
                    completed_count += 1
        elif kind == "event_msg" and pl.get("type") == "item_completed":
            it = pl.get("item") or {}
            if it.get("type") == "CommandExecution" and str(it.get("status") or "").lower() not in incomplete:
                cid = str(it.get("call_id") or it.get("id") or f"item-{completed_count}")
                if cid not in completed_ids:
                    completed_ids.add(cid)
                    completed_count += 1
        elif kind == "response_item":
            pt = pl.get("type")
            if pt == "function_call":
                cid = str(pl.get("call_id") or pl.get("id") or "")
                name = str(pl.get("name") or "").lower()
                if cid and name in shell_names:
                    fallback_calls.append((cid, name))
            elif pt in ("function_call_output", "custom_tool_call_output"):
                cid = str(pl.get("call_id") or pl.get("id") or "")
                if cid:
                    outputs.add(cid)

    seen_fb: set[str] = set()
    for cid, _ in fallback_calls:
        if cid not in completed_ids and cid in outputs and cid not in seen_fb:
            seen_fb.add(cid)
            completed_count += 1
    return completed_count


def test_codex_code_mode_exec_compacted_over_2mb_and_command_invariant(tmp_path: Path) -> None:
    codex_home = tmp_path / ".codex02"
    rollout = codex_home / "sessions" / "2026" / "11" / "10" / "rollout-hybrid.jsonl"
    huge_output = "X" * (2_400_000)

    rows = [
        {
            "type": "session_meta",
            "timestamp": "2026-11-10T10:00:00Z",
            "payload": {"id": "codex-hybrid-1", "cwd": "/synth/repo"},
        },
        {
            "type": "compacted",
            "timestamp": "2026-11-10T10:01:00Z",
            "payload": {"summary": "Prior context compacted"},
        },
        # Code-mode JS wrapper (must NOT count as a CommandEvent)
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:02:00Z",
            "payload": {
                "type": "custom_tool_call",
                "call_id": "js-exec-1",
                "name": "exec",
                "input": "await tools.shell({command: 'pytest -ra'});",
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:02:01Z",
            "payload": {"type": "custom_tool_call_output", "call_id": "js-exec-1", "output": "done"},
        },
        # Hybrid function_call + item_completed sharing call_id 'c1' (must count ONCE)
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:02:02Z",
            "payload": {
                "type": "function_call",
                "call_id": "c1",
                "name": "exec_command",
                "arguments": '{"command": "pytest -ra"}',
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:02:03Z",
            "payload": {"type": "function_call_output", "call_id": "c1", "output": "Exit code: 0"},
        },
        {
            "type": "event_msg",
            "timestamp": "2026-11-10T10:02:03Z",
            "payload": {
                "type": "item_completed",
                "item": {"id": "c1", "type": "CommandExecution", "command": ["pytest", "-ra"], "exit_code": 0},
            },
        },
        # Uncompleted function_call without output (must NOT count)
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:02:04Z",
            "payload": {
                "type": "function_call",
                "call_id": "c_incomplete",
                "name": "shell",
                "arguments": '{"command": "ruff check ."}',
            },
        },
        # In-progress item_completed (must NOT count)
        {
            "type": "event_msg",
            "timestamp": "2026-11-10T10:02:05Z",
            "payload": {
                "type": "item_completed",
                "item": {"id": "c_prog", "type": "CommandExecution", "command": "sleep 5", "status": "in_progress"},
            },
        },
        # >2MB completed item_completed row (MUST be parsed, not dropped)
        {
            "type": "event_msg",
            "timestamp": "2026-11-10T10:03:00Z",
            "payload": {
                "type": "item_completed",
                "item": {
                    "id": "c_big",
                    "type": "CommandExecution",
                    "command": ["make", "check"],
                    "aggregated_output": huge_output,
                    "exit_code": 0,
                },
            },
        },
        # Legacy response_item shell call with output and no item_completed (MUST count once)
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:04:00Z",
            "payload": {
                "type": "function_call",
                "call_id": "c_legacy",
                "name": "shell",
                "arguments": '{"command": "git status"}',
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-11-10T10:04:01Z",
            "payload": {"type": "function_call_output", "call_id": "c_legacy", "output": "Exit code: 0"},
        },
    ]
    write_jsonl(rollout, rows)

    prof = ProfileConfig(name="codex02", kind="codex", home=codex_home)
    rec = parse_profile_session(rollout, prof)

    assert rec.compaction_events_stripped == 1
    assert "exec" not in [c.tool_name for c in rec.commands]
    assert len(rec.commands) == _count_completed_codex_commands(rows)
    assert [c.normalized_command for c in rec.commands] == ["pytest -ra", "make check", "git status"]


def test_antigravity_checkpoint_system_message_and_claude_continuation_links(tmp_path: Path) -> None:
    agy_home = tmp_path / "agy00"
    agy_log = agy_home / ".gemini" / "antigravity-cli" / "brain" / "conv-sys" / ".system_generated" / "logs" / "transcript_full.jsonl"
    write_jsonl(
        agy_log,
        [
            {"type": "SYSTEM_MESSAGE", "source": "SYSTEM", "step_index": 0, "created_at": "2026-11-12T10:00:00Z", "content": "Policy reminder"},
            {"type": "CHECKPOINT", "source": "SYSTEM", "step_index": 1, "created_at": "2026-11-12T10:01:00Z", "content": "Checkpoint summary"},
            {"type": "ERROR_MESSAGE", "source": "SYSTEM", "step_index": 2, "created_at": "2026-11-12T10:01:30Z", "error": "Transient warning"},
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "step_index": 3, "created_at": "2026-11-12T10:02:00Z", "content": "<USER_REQUEST>Run tests.</USER_REQUEST>"},
        ],
    )
    agy_prof = ProfileConfig(name="agy00", kind="antigravity-cli", home=agy_home)
    agy_rec = parse_profile_session(agy_log, agy_prof)
    assert agy_rec.compaction_events_stripped == 1
    assert agy_rec.metadata.get("checkpoint_count") == 1
    assert [t.text for t in agy_rec.user_turns()] == ["Run tests."]

    claude_home = tmp_path / ".claude"
    child_log = claude_home / "projects" / "-synth" / "child-1.jsonl"
    write_jsonl(
        child_log,
        [
            {"type": "derived-from", "v": 1, "sessionId": "child-1", "sessions": ["parent-1"]},
            {"type": "continued-in", "timestamp": "2026-11-12T11:05:00Z", "sessionId": "child-1", "continuedInSessionId": "grandchild-1"},
            {"type": "system", "subtype": "local_command", "content": "/clear"},
            {"type": "user", "sessionId": "child-1", "timestamp": "2026-11-12T11:00:00Z", "message": {"role": "user", "content": "Continue work."}},
        ],
    )
    cl_prof = ProfileConfig(name="claude", kind="claude", home=claude_home)
    cl_rec = parse_profile_session(child_log, cl_prof)
    assert cl_rec.metadata.get("derived_from") == ["parent-1"]
    assert cl_rec.metadata.get("continued_in") == ["grandchild-1"]
    assert [t.text for t in cl_rec.user_turns()] == ["Continue work."]
