"""Tests for catalog/compaction noise stripping and resumed-session deduplication."""

from __future__ import annotations

from pathlib import Path

from skillgear.dedupe import deduplicate_sessions
from skillgear.models import CommandEvent, ProfileConfig, SessionRecord, Turn
from skillgear.noise import clean_prompt_text
from skillgear.parsers import parse_profile_session
from skillgear.redact import Redactor
from skillgear.signals import extract_session_signals
from tests.conftest import write_jsonl


def test_clean_prompt_text_strips_injected_catalogs_and_compaction_noise() -> None:
    raw = (
        "<skills>\n"
        "- commit-signing (/synth/skills/commit-signing/SKILL.md): No, we always sign commits.\n"
        "</skills>\n"
        "<system-reminder>\n"
        "The following skills are available:\n"
        "- release-check: Run before release\n"
        "</system-reminder>\n"
        "<user_rules>Never do X.</user_rules>\n"
        "<USER_REQUEST>\n"
        "Please fix the failing unit test.\n"
        "</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>time: 2026</ADDITIONAL_METADATA>"
    )
    cleaned = clean_prompt_text(raw)
    assert cleaned.catalog_detected is True
    assert cleaned.visible_skills == ["commit-signing", "release-check"]
    assert cleaned.catalog_blocks_stripped >= 2
    assert cleaned.text == "Please fix the failing unit test."

    compaction = clean_prompt_text(
        "This session is being continued from a previous conversation that ran out of context. "
        "No, we always use -S."
    )
    assert compaction.is_compaction is True
    assert compaction.text == ""

    # Newer Codex <skills_instructions> format uses `- skill-name: desc` without `(file: ...)`;
    # trailing colons must be stripped while keeping interior namespace colons intact.
    codex_catalog = clean_prompt_text(
        "<skills_instructions>\n"
        "- skill-miner: Mine session transcripts.\n"
        "- pr-review: Audit pull requests.\n"
        "- acme:lint-check: Run workspace linter.\n"
        "</skills_instructions>\n"
        "Inspect build status."
    )
    assert codex_catalog.catalog_detected is True
    assert codex_catalog.visible_skills == ["skill-miner", "pr-review", "acme:lint-check"]
    assert codex_catalog.text == "Inspect build status."


def test_resumed_session_prefix_dedupe_prevents_double_counting(tmp_path: Path) -> None:
    claude_home = tmp_path / ".claude"
    proj = claude_home / "projects" / "-synth-repo"
    s1 = proj / "orig.jsonl"
    s2 = proj / "resumed.jsonl"
    unrelated = proj / "unrelated.jsonl"

    write_jsonl(
        s1,
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "orig",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-10T10:00:00Z",
                "message": {"role": "user", "content": "Implement parser."},
            },
            {
                "type": "user",
                "uuid": "u2",
                "sessionId": "orig",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-10T10:01:00Z",
                "message": {"role": "user", "content": "No, we always sign commits with -S."},
            },
            {
                "type": "assistant",
                "timestamp": "2026-11-10T10:01:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "git commit -S -m x"}}],
                },
            },
        ],
    )

    # Resumed session has a new sessionId and replays u1+u2 plus one new turn u3.
    write_jsonl(
        s2,
        [
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "resumed",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-10T10:00:00Z",
                "message": {"role": "user", "content": "Implement parser."},
            },
            {
                "type": "user",
                "uuid": "u2",
                "sessionId": "resumed",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-10T10:01:00Z",
                "message": {"role": "user", "content": "No, we always sign commits with -S."},
            },
            {
                "type": "assistant",
                "timestamp": "2026-11-10T10:01:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "git commit -S -m x"}}],
                },
            },
            {
                "type": "user",
                "uuid": "u3",
                "sessionId": "resumed",
                "cwd": "/synth/repo",
                "timestamp": "2026-11-10T10:05:00Z",
                "message": {"role": "user", "content": "Now run pytest."},
            },
            {
                "type": "assistant",
                "timestamp": "2026-11-10T10:05:30Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "b2", "name": "Bash", "input": {"command": "pytest -ra"}}],
                },
            },
        ],
    )

    # Unrelated short session starting with a generic prompt must NOT be deduped against another short session.
    prof = ProfileConfig(name="claude", kind="claude", home=claude_home)
    r1 = parse_profile_session(s1, prof)
    r2 = parse_profile_session(s2, prof)

    short_a = SessionRecord(
        session_id="short-a",
        canonical_key="claude:short-a",
        harness="claude",
        profile="claude",
        source_path=str(unrelated),
        cwd="/synth/other-a",
        started_at=1000.0,
        ended_at=1010.0,
        timestamp_source="transcript",
        turns=[Turn(index=0, role="user", text="Run tests", timestamp=1000.0)],
        commands=[CommandEvent(tool_name="Bash", command="pytest", normalized_command="pytest", timestamp=1001.0)],
    )
    short_b = SessionRecord(
        session_id="short-b",
        canonical_key="claude:short-b",
        harness="claude",
        profile="claude",
        source_path=str(unrelated) + ".2",
        cwd="/synth/other-b",
        started_at=5000.0,
        ended_at=5020.0,
        timestamp_source="transcript",
        turns=[
            Turn(index=0, role="user", text="Run tests", timestamp=5000.0),
            Turn(index=1, role="user", text="Fix failure", timestamp=5010.0),
        ],
        commands=[],
    )

    processed, stats = deduplicate_sessions([r1, r2, short_a, short_b])
    assert stats.resumed_sessions_deduped == 1
    assert [t.text for t in r2.user_turns()] == ["Now run pytest."]
    assert [c.normalized_command for c in r2.commands] == ["pytest -ra"]
    assert short_b.resumed_from is None
    assert len(short_b.user_turns()) == 2

    red = Redactor()
    corr_count = sum(
        1
        for sess in processed
        for sig in extract_session_signals(sess, red)
        if sig.signal_type == "correction"
    )
    assert corr_count == 1


def test_distinct_antigravity_template_runs_and_claude_derived_links(tmp_path: Path) -> None:
    # Distinct Antigravity conv_ids sharing a >=60 char template prompt in the same cwd
    # at different timestamps must NOT be falsely deduped as resumes.
    long_template = (
        "Execute the full repository validation checklist and report any regressions clearly."
    )
    agy_a = SessionRecord(
        session_id="conv-a",
        canonical_key="antigravity-cli:conv-a",
        harness="antigravity-cli",
        profile="agy00",
        source_path=str(tmp_path / "conv-a.jsonl"),
        cwd="/synth/repo",
        started_at=1000.0,
        ended_at=1010.0,
        timestamp_source="transcript",
        turns=[Turn(index=0, role="user", text=long_template, timestamp=1000.0, event_id="0")],
    )
    agy_b = SessionRecord(
        session_id="conv-b",
        canonical_key="antigravity-cli:conv-b",
        harness="antigravity-cli",
        profile="agy00",
        source_path=str(tmp_path / "conv-b.jsonl"),
        cwd="/synth/repo",
        started_at=2000.0,
        ended_at=2010.0,
        timestamp_source="transcript",
        turns=[Turn(index=0, role="user", text=long_template, timestamp=2000.0, event_id="0")],
    )

    # Claude parent + child explicitly linked via continued_in / derived_from (even if timestamp shifted)
    cl_parent = SessionRecord(
        session_id="cl-parent",
        canonical_key="claude:cl-parent",
        harness="claude",
        profile="claude",
        source_path=str(tmp_path / "cl-parent.jsonl"),
        cwd="/synth/repo",
        started_at=3000.0,
        ended_at=3010.0,
        timestamp_source="transcript",
        turns=[Turn(index=0, role="user", text="Initial task.", timestamp=3000.0)],
        metadata={"continued_in": ["cl-child"]},
    )
    cl_child = SessionRecord(
        session_id="cl-child",
        canonical_key="claude:cl-child",
        harness="claude",
        profile="claude",
        source_path=str(tmp_path / "cl-child.jsonl"),
        cwd="/synth/repo",
        started_at=3100.0,
        ended_at=3200.0,
        timestamp_source="transcript",
        turns=[
            Turn(index=0, role="user", text="Initial task.", timestamp=3100.0),
            Turn(index=1, role="user", text="Follow-up step.", timestamp=3150.0),
        ],
        metadata={"derived_from": ["cl-parent"]},
    )

    processed, stats = deduplicate_sessions([agy_a, agy_b, cl_parent, cl_child])
    assert agy_a.is_duplicate is False
    assert agy_b.is_duplicate is False
    assert agy_b.resumed_from is None
    assert stats.duplicate_sessions_skipped == 0
    assert stats.resumed_sessions_deduped == 1
    assert cl_child.resumed_from == "cl-parent"
    assert [t.text for t in cl_child.user_turns()] == ["Follow-up step."]


def test_harness_injected_patterns_stripped_and_counted(synthetic_env: dict[str, Path]) -> None:
    from skillgear.config import load_skillgear_config
    from skillgear.indexer import run_index

    codex_dir = synthetic_env["codex00"] / "sessions" / "2026" / "11" / "15"
    write_jsonl(
        codex_dir / "rollout-injected.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-11-15T10:00:00Z", "payload": {"id": "inj-1", "cwd": str(synthetic_env["workspace"])}},
            {
                "type": "event_msg",
                "timestamp": "2026-11-15T10:00:01Z",
                "payload": {
                    "type": "user_message",
                    "message": "The following is the Codex agent history added since your last approval.\nNever push directly.\n>>> ACTION END",
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-15T10:00:02Z",
                "payload": {
                    "type": "user_message",
                    "message": (
                        "<codex_internal_context source=\"goal\">\n"
                        "Always maintain synthetic state cleanly.\n"
                        "</codex_internal_context>\n\n"
                        "No, we always sign commits with -S."
                    ),
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-15T10:00:03Z",
                "payload": {
                    "type": "user_message",
                    "message": "Warning: apply_patch was requested via exec_command. Instead of exec_command always use apply_patch.",
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-15T10:00:04Z",
                "payload": {
                    "type": "user_message",
                    "message": "Warning: apply_patch was requested via shell_command. Instead of shell_command always use apply_patch.",
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-15T10:00:05Z",
                "payload": {
                    "type": "user_message",
                    "message": "<recommended_plugins>\nAlways install extra plugin.\n</recommended_plugins>",
                },
            },
        ],
    )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    report = run_index(cfg, use_cache=False)

    removed = report.summary.injected_signals_removed_by_pattern
    assert removed.get("codex:codex_approval_history", 0) >= 1
    assert removed.get("codex:codex_apply_patch_warning", 0) == 2
    assert removed.get("codex:codex_recommended_plugins", 0) >= 1
    assert report.summary.injected_turns_matched_by_pattern.get("codex:codex_internal_context", 0) == 1

    # Genuine user correction appended after `<codex_internal_context>` must survive.
    excerpts = [s.excerpt for s in report.signals]
    assert any("sign commits with -S" in ex for ex in excerpts)
    assert not any("Codex agent history" in ex for ex in excerpts)
    assert not any("apply_patch was requested" in ex for ex in excerpts)
    assert not any("install extra plugin" in ex for ex in excerpts)
