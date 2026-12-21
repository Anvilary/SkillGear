"""Tests for visible vs read skill tracking, unknown evidence, and post-creation baselining."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from skillgear.cli import main as cli_main
from skillgear.config import load_skillgear_config
from skillgear.indexer import compute_skill_baselines, run_index
from skillgear.inventory import build_inventory
from skillgear.models import SessionRecord, Turn
from tests.conftest import write_jsonl, write_skill


def test_skill_baseline_excludes_pre_creation_and_honors_unknown_telemetry(
    synthetic_env: dict[str, Path],
) -> None:
    # Existing skill created on 2026-10-15T00:00:00Z
    write_skill(
        synthetic_env["codex00"] / "skills",
        "commit-signing",
        "Enforce signed git commits with -S",
        created_at="2026-10-15T00:00:00Z",
    )

    # 1. Pre-existence Codex session (2026-10-01) -> MUST be excluded from post-creation baseline
    pre_codex = synthetic_env["codex00"] / "sessions" / "2026" / "10" / "01" / "rollout-pre.jsonl"
    write_jsonl(
        pre_codex,
        [
            {
                "type": "session_meta",
                "timestamp": "2026-10-01T10:00:00Z",
                "payload": {"id": "pre-1", "cwd": str(synthetic_env["workspace"])},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-10-01T10:00:01Z",
                "payload": {"type": "user_message", "message": "No, we always sign commits with -S."},
            },
        ],
    )

    # 2. Post-creation Codex session (2026-11-01): skill visible, NOT read
    post_codex = synthetic_env["codex00"] / "sessions" / "2026" / "11" / "01" / "rollout-post.jsonl"
    write_jsonl(
        post_codex,
        [
            {
                "type": "session_meta",
                "timestamp": "2026-11-01T10:00:00Z",
                "payload": {"id": "post-codex-1", "cwd": str(synthetic_env["workspace"])},
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-01T10:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": "## Available skills\n- commit-signing (file: ~/.codex00/skills/commit-signing/SKILL.md)",
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-01T10:00:02Z",
                "payload": {"type": "user_message", "message": "Commit our fix."},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-01T10:00:03Z",
                "payload": {
                    "type": "item_completed",
                    "item": {"id": "c1", "type": "CommandExecution", "command": "git commit -m wip", "exit_code": 0},
                },
            },
        ],
    )

    # 3. Post-creation Antigravity session (2026-11-02): visibility UNKNOWN, read OBSERVED
    agy_log = (
        synthetic_env["agy01_home"]
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / "agy-post-1"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    write_jsonl(
        agy_log,
        [
            {
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "step_index": 0,
                "timestamp": "2026-11-02T10:00:00Z",
                "content": "<USER_REQUEST>Finalize commit.</USER_REQUEST>",
            },
            {
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "step_index": 1,
                "timestamp": "2026-11-02T10:00:02Z",
                "tool_calls": [
                    {"id": "r1", "name": "read_file", "args": {"Path": "/x/skills/commit-signing/SKILL.md"}}
                ],
            },
            {
                "type": "GENERIC",
                "source": "MODEL",
                "step_index": 2,
                "tool_call_id": "r1",
                "status": "DONE",
                "content": "skill rules...",
            },
        ],
    )

    # 4. Post-creation compact Antigravity transcript.jsonl (no tool calls -> read status UNKNOWN)
    agy_compact = (
        synthetic_env["agy00_home"]
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / "agy-compact"
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    write_jsonl(
        agy_compact,
        [
            {
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "step_index": 0,
                "timestamp": "2026-11-03T10:00:00Z",
                "content": "<USER_REQUEST>Check status.</USER_REQUEST>",
            },
        ],
    )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    report = run_index(cfg)
    baseline = report.skill_baselines["commit-signing"]

    assert baseline.pre_existence_sessions_excluded == 1
    assert baseline.corrections_before_skill == 1
    assert baseline.corrections_after_skill == 0
    assert baseline.eligible_sessions_after_creation == 3

    # Only Codex post-session exposed visible skills; both Antigravity logs had visibility=unknown
    assert baseline.visibility_observed_sessions == 1
    assert baseline.visibility_unknown_sessions == 2
    assert baseline.visible_count == 1
    assert baseline.visibility_evidence_status == "partial"

    # Codex + Agy full exposed read telemetry; compact transcript.jsonl was read=unknown
    assert baseline.read_observed_sessions == 2
    assert baseline.read_unknown_sessions == 1
    assert baseline.read_count == 1
    assert baseline.visible_but_unread_count == 1
    assert baseline.read_evidence_status == "partial"

    # Unknown-timestamp session must be excluded from post-creation denominator
    inv = build_inventory(cfg)
    unk_sess = SessionRecord(
        session_id="unk-ts",
        canonical_key="pi:unk-ts",
        harness="pi",
        profile="pi_main",
        source_path="/synth/unk.jsonl",
        cwd=None,
        started_at=None,
        ended_at=None,
        timestamp_source="unknown",
        turns=[Turn(index=0, role="user", text="hi")],
        visible_skills_status="unknown",
        read_skills_status="unknown",
    )
    only_unk = compute_skill_baselines([unk_sess], inv, [])
    assert only_unk["commit-signing"].eligible_sessions_after_creation == 0
    assert only_unk["commit-signing"].unknown_timestamp_sessions_excluded == 1
    assert only_unk["commit-signing"].visibility_evidence_status == "unknown"
    assert only_unk["commit-signing"].read_evidence_status == "unknown"


def test_canonical_hub_git_origin_and_observed_floor_plus_health_cli(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    # 1. Create a git-backed canonical hub skills directory where `hub-skill` was authored in Oct 2026
    hub_root = synthetic_env["manifest_path"].parent
    hub_skill_md = write_skill(
        hub_root / "skills",
        "hub-skill",
        "Canonical git-tracked skill",
    )
    subprocess.run(["git", "-C", str(hub_root), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(hub_root), "config", "user.name", "Synth"], check=True)
    subprocess.run(["git", "-C", str(hub_root), "config", "user.email", "synth@example.com"], check=True)
    subprocess.run(["git", "-C", str(hub_root), "add", "skills/hub-skill/SKILL.md"], check=True)
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE="2026-10-10T00:00:00Z",
        GIT_COMMITTER_DATE="2026-10-10T00:00:00Z",
    )
    subprocess.run(
        ["git", "-C", str(hub_root), "commit", "-m", "Add hub-skill"],
        check=True,
        env=env,
        capture_output=True,
    )

    # Synced copy in codex00 has a newer filesystem mtime (Nov 20), outside git
    copied_skill_md = write_skill(
        synthetic_env["codex00"] / "skills",
        "hub-skill",
        "Canonical git-tracked skill",
    )
    nov20 = 1795132800.0  # 2026-11-20T00:00:00Z
    os.utime(copied_skill_md, (nov20, nov20))
    os.utime(copied_skill_md.parent, (nov20, nov20))

    # Non-git skill edited on Nov 20, yet observed in transcript on Nov 05 -> observed_floor must clamp it
    edited_skill_md = write_skill(
        synthetic_env["codex00"] / "skills",
        "edited-skill",
        "Edited skill without git",
    )
    os.utime(edited_skill_md, (nov20, nov20))
    os.utime(edited_skill_md.parent, (nov20, nov20))

    # Session on 2026-11-05 (between git origin Oct 10 and sync mtime Nov 20)
    write_jsonl(
        synthetic_env["codex00"] / "sessions" / "2026" / "11" / "05" / "rollout-hub.jsonl",
        [
            {
                "type": "session_meta",
                "timestamp": "2026-11-05T10:00:00Z",
                "payload": {"id": "hub-s1", "cwd": str(synthetic_env["workspace"])},
            },
            {
                "type": "response_item",
                "timestamp": "2026-11-05T10:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": "## Available skills\n- hub-skill (file: ~/.codex00/skills/hub-skill/SKILL.md)\n- edited-skill (file: ~/.codex00/skills/edited-skill/SKILL.md)",
                },
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-05T10:00:02Z",
                "payload": {
                    "type": "item_completed",
                    "item": {
                        "id": "cmd-1",
                        "type": "CommandExecution",
                        "command": ["cat", "~/.codex00/skills/hub-skill/SKILL.md"],
                        "exit_code": 0,
                    },
                },
            },
        ],
    )

    health_json = tmp_path / "health.json"
    assert (
        cli_main(
            [
                "health",
                "--manifest",
                str(synthetic_env["manifest_path"]),
                "--format",
                "json",
                "--output",
                str(health_json),
            ]
        )
        == 0
    )
    payload = json.loads(health_json.read_text(encoding="utf-8"))
    by_name = {row["skill_name"]: row for row in payload["skills"]}

    assert by_name["hub-skill"]["created_at_source"] == "git:hub"
    assert by_name["hub-skill"]["created_at"] == "2026-10-10"
    assert by_name["hub-skill"]["eligible_sessions"] == 1
    assert by_name["hub-skill"]["read_count"] == 1

    assert by_name["edited-skill"]["created_at_source"] == "mtime+observed_floor"
    assert by_name["edited-skill"]["created_at"] == "2026-11-05"
    assert by_name["edited-skill"]["eligible_sessions"] == 1
    assert by_name["edited-skill"]["visible_but_unread"] == 1
    assert hub_skill_md.is_file()


def test_hub_skill_health_harness_unknown_share_and_never_read_marker(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    hub_root = synthetic_env["manifest_path"].parent
    manifest_text = synthetic_env["manifest_path"].read_text(encoding="utf-8")
    synthetic_env["manifest_path"].write_text(
        manifest_text.replace("  - commit-signing", "  - read-skill\n  - unused-skill\n  - future-skill"),
        encoding="utf-8",
    )

    write_skill(hub_root / "skills", "read-skill", "Read skill tracking verification", created_at="2026-10-01T00:00:00Z")
    write_skill(hub_root / "skills", "unused-skill", "Never read skill tracking verification", created_at="2026-10-01T00:00:00Z")
    write_skill(hub_root / "skills", "future-skill", "Zero post-creation session skill", created_at="2026-12-01T00:00:00Z")
    write_skill(synthetic_env["claude_home"] / "skills", "non-hub-local", "Profile local only", created_at="2026-10-01T00:00:00Z")

    # 1. Claude session: visibility=observed, read=observed (`read-skill` read)
    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth" / "h-cl.jsonl",
        [
            {"type": "user", "sessionId": "h-cl", "cwd": str(synthetic_env["workspace"]), "timestamp": "2026-11-01T10:00:00Z", "message": {"role": "user", "content": "<skills>\n- read-skill: desc\n- unused-skill: desc\n</skills>\nCheck health."}},
            {"type": "assistant", "timestamp": "2026-11-01T10:00:05Z", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "~/.config/agent-hub/skills/read-skill/SKILL.md"}}]}},
        ],
    )
    # 2. Codex session: visibility=observed, read=observed (read neither)
    write_jsonl(
        synthetic_env["codex00"] / "sessions" / "2026" / "11" / "02" / "rollout-hc.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-11-02T10:00:00Z", "payload": {"id": "hc-1", "cwd": str(synthetic_env["workspace"])}},
            {"type": "response_item", "timestamp": "2026-11-02T10:00:01Z", "payload": {"type": "message", "role": "developer", "content": "## Available skills\n- read-skill (file: ~/.codex00/skills/read-skill/SKILL.md)\n- unused-skill (file: ~/.codex00/skills/unused-skill/SKILL.md)"}},
            {"type": "event_msg", "timestamp": "2026-11-02T10:00:02Z", "payload": {"type": "user_message", "message": "Check status."}},
        ],
    )
    # 3. Antigravity compact session: visibility=unknown, read=unknown
    write_jsonl(
        synthetic_env["agy00_home"] / ".gemini" / "antigravity-cli" / "brain" / "agy-h1" / ".system_generated" / "logs" / "transcript.jsonl",
        [
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "step_index": 0, "timestamp": "2026-11-03T10:00:00Z", "content": "<USER_REQUEST>Review pipeline.</USER_REQUEST>"},
        ],
    )

    priv_dir = tmp_path / "priv"
    health_json = priv_dir / "health.json"
    health_md = priv_dir / "health.md"
    review_md = priv_dir / "review_sheet.md"
    common = ["--manifest", str(synthetic_env["manifest_path"]), "--no-cache"]

    assert cli_main(["health", *common, "--hub-only", "--format", "json", "--output", str(health_json)]) == 0
    assert cli_main(["health", *common, "--hub-only", "--format", "markdown", "--output", str(health_md)]) == 0
    assert cli_main(["review-sheet", *common, "--format", "markdown", "--output", str(review_md)]) == 0

    data = json.loads(health_json.read_text(encoding="utf-8"))
    by_name = {r["skill_name"]: r for r in data["skills"]}
    assert set(by_name) == {"read-skill", "unused-skill", "future-skill"}

    rs = by_name["read-skill"]
    assert rs["eligible_sessions"] == 3
    assert rs["visible_count"] == 2
    assert rs["read_count"] == 1
    assert rs["never_read_since_creation"] is False
    assert rs["harness_telemetry"]["antigravity-cli"]["visibility_unknown_share"] == 1.0
    assert rs["harness_telemetry"]["antigravity-cli"]["read_unknown_share"] == 1.0
    assert rs["harness_telemetry"]["codex"]["visibility_unknown_share"] == 0.0

    us = by_name["unused-skill"]
    assert us["eligible_sessions"] == 3
    assert us["visible_count"] == 2
    assert us["read_count"] == 0
    assert us["never_read_since_creation"] is True
    assert "NEVER READ" in us["never_read_note"]

    assert "NEVER READ" in health_md.read_text(encoding="utf-8")
    assert "no post-creation sessions" in health_md.read_text(encoding="utf-8")
    rev_text = review_md.read_text(encoding="utf-8")
    assert "## Hub Skill Health (Aggregate)" in rev_text
    assert "unused-skill" in rev_text
    assert "NEVER READ" in rev_text


def test_opportunity_aware_relevant_sessions_estimate_and_exclusions(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    hub_root = synthetic_env["manifest_path"].parent
    manifest_text = synthetic_env["manifest_path"].read_text(encoding="utf-8")
    manifest_text = manifest_text.replace("  - commit-signing", "  - commit-signing\n  - ui-qa\n  - execgear")
    manifest_text = manifest_text.replace(
        "    exclude:\n      - execgear",
        "    exclude:\n      - execgear\n  codex:\n    exclude:\n      - execgear",
    )
    synthetic_env["manifest_path"].write_text(manifest_text, encoding="utf-8")

    write_skill(
        hub_root / "skills",
        "ui-qa",
        "Verify browser layout screenshots and playwright desktop viewports.",
        created_at="2026-10-01T00:00:00Z",
    )
    write_skill(
        hub_root / "skills",
        "execgear",
        "Use ExecGear for durable long-running background commands.",
        created_at="2026-10-01T00:00:00Z",
    )

    ui_repo = synthetic_env["user_home"] / "Projects" / "playwright-ui-app"
    ui_repo.mkdir(parents=True, exist_ok=True)
    # 1. Relevant session matching ui-qa via cwd + turn tokens (and reads ui-qa)
    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth" / "opp-1.jsonl",
        [
            {"type": "user", "sessionId": "opp-1", "cwd": str(ui_repo), "timestamp": "2026-11-01T10:00:00Z", "message": {"role": "user", "content": "Verify browser layout screenshots on desktop."}},
            {"type": "assistant", "timestamp": "2026-11-01T10:00:05Z", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "~/.config/agent-hub/skills/ui-qa/SKILL.md"}}]}},
        ],
    )
    # 2. Relevant session matching ui-qa via description tokens (unread)
    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth" / "opp-2.jsonl",
        [
            {"type": "user", "sessionId": "opp-2", "cwd": str(synthetic_env["workspace"]), "timestamp": "2026-11-02T10:00:00Z", "message": {"role": "user", "content": "Inspect playwright desktop layout screenshots."}},
            {"type": "assistant", "timestamp": "2026-11-02T10:00:05Z", "message": {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}},
        ],
    )
    # 3. Unrelated database migration sessions (4 codex sessions -> increases all-sessions denominator for ui-qa, NOT relevant;
    # include one codex session mentioning execgear keywords that MUST be removed from execgear visible & relevant counts)
    for idx in range(4):
        msg_text = (
            "Use ExecGear durable background command."
            if idx == 0
            else "Optimize postgres SQL index query plan."
        )
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-rel-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{idx}T10:00:00Z", "payload": {"id": f"rel-{idx}", "cwd": str(synthetic_env["workspace"])}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:01Z", "payload": {"type": "user_message", "message": msg_text}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:05Z", "payload": {"type": "agent_message", "message": "Done."}},
            ],
        )

    out_json = tmp_path / "health.json"
    out_md = tmp_path / "health.md"
    common = ["--manifest", str(synthetic_env["manifest_path"]), "--no-cache", "--hub-only"]
    assert cli_main(["health", *common, "--format", "json", "--output", str(out_json)]) == 0
    assert cli_main(["health", *common, "--format", "markdown", "--output", str(out_md)]) == 0

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "relevant_matching_rule" in payload
    by_name = {r["skill_name"]: r for r in payload["skills"]}

    ui = by_name["ui-qa"]
    assert ui["eligible_sessions"] == 6
    assert ui["relevant_sessions_estimate"] == 2
    assert ui["relevant_read_count"] == 1
    assert ui["all_sessions_read_rate"] == round(1 / 6, 3)
    assert ui["relevant_read_rate_estimate"] == 0.5
    assert "name/description tokens" in ui["relevant_matching_rule"]

    eg = by_name["execgear"]
    assert eg["excluded_harnesses"] == ["claude", "codex"]
    assert eg["manifest_excluded_sessions"] == 6
    assert eg["non_excluded_eligible_sessions"] == 0
    assert eg["visibility_observed"] == 0
    assert eg["visible_rate"] is None
    assert eg["read_observed"] == 0
    assert eg["read_rate"] is None
    assert eg["relevant_sessions_estimate"] == 0
    assert eg["relevant_read_rate_estimate"] is None
    assert eg["never_read_since_creation"] is False
    assert eg["harness_telemetry"]["codex"]["excluded_by_manifest"] is True
    assert eg["harness_telemetry"]["claude"]["excluded_by_manifest"] is True

    md_text = out_md.read_text(encoding="utf-8")
    assert "relevant_sessions (est.)" in md_text
    assert "read_relevant (est.)" in md_text
    assert "Matching rule:" in md_text
    assert "excluded: claude,codex" in md_text
    eg_line = next(ln for ln in md_text.splitlines() if ln.startswith("| execgear "))
    assert "| N/A |" in eg_line
    assert "0.0%" not in eg_line
    assert "0%" not in eg_line
    assert "codex(n=4, excluded: N/A)" in eg_line

    # Partial exclusion case: if a non-excluded pi session mentions ExecGear, pi stays in denominators while codex/claude stay excluded
    write_jsonl(
        synthetic_env["pi_agent"] / "sessions" / "synth" / "pi-eg.jsonl",
        [
            {"type": "session", "id": "pi-eg", "cwd": str(synthetic_env["workspace"]), "timestamp": "2026-11-15T10:00:00Z"},
            {"type": "message", "id": "m1", "parentId": None, "timestamp": "2026-11-15T10:00:01Z", "message": {"role": "user", "content": "<available_skills><skill><name>execgear</name><description>Use ExecGear.</description></skill></available_skills>\nRun durable background command with execgear."}},
            {"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-11-15T10:00:02Z", "message": {"role": "assistant", "content": [{"type": "toolCall", "id": "t1", "name": "read", "arguments": {"path": "~/.config/agent-hub/skills/execgear/SKILL.md"}}]}},
        ],
    )
    out_partial = tmp_path / "health_partial.json"
    assert cli_main(["health", *common, "--format", "json", "--output", str(out_partial)]) == 0
    by_name_partial = {r["skill_name"]: r for r in json.loads(out_partial.read_text(encoding="utf-8"))["skills"]}
    eg_partial = by_name_partial["execgear"]
    assert eg_partial["non_excluded_eligible_sessions"] == 1
    assert eg_partial["manifest_excluded_sessions"] == 6
    assert eg_partial["visibility_observed"] == 1
    assert eg_partial["visible_count"] == 1
    assert eg_partial["visible_rate"] == 1.0
    assert eg_partial["relevant_sessions_estimate"] == 1
    assert eg_partial["relevant_read_count"] == 1
    assert eg_partial["relevant_read_rate_estimate"] == 1.0
