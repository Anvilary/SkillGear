"""End-to-end synthetic tests for proposals, overlap analysis, eval specs, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from skillgear.cli import main as cli_main
from skillgear.config import load_skillgear_config
from skillgear.indexer import run_index
from skillgear.proposals import generate_proposals
from skillgear.redact import Redactor
from tests.conftest import write_jsonl, write_skill


def test_end_to_end_proposals_overlap_and_cli(synthetic_env: dict[str, Path], tmp_path: Path, capsys) -> None:
    # Existing skill + standing rule to verify overlap classification
    write_skill(
        synthetic_env["claude_home"] / "skills",
        "lint-before-push",
        "Run ruff check and pytest before pushing commits",
        created_at="2026-10-01T00:00:00Z",
    )
    (synthetic_env["claude_home"] / "CLAUDE.md").write_text(
        "# Rules\n- Always run pytest -ra before committing.\n",
        encoding="utf-8",
    )

    secret_token = "ghp_" + "Q1w2E3r4T5y6" * 3

    # Session 1 (Claude): mid-flow correction on commit signing + leaked token that must be redacted
    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth-repo" / "c1.jsonl",
        [
            {
                "type": "user",
                "sessionId": "c1",
                "cwd": str(synthetic_env["workspace"]),
                "timestamp": "2026-11-10T10:00:00Z",
                "message": {"role": "user", "content": f"Push branch using token {secret_token}."},
            },
            {
                "type": "user",
                "sessionId": "c1",
                "timestamp": "2026-11-10T10:02:00Z",
                "message": {
                    "role": "user",
                    "content": f"No, we always sign git commits with -S in {synthetic_env['workspace']}.",
                },
            },
            {
                "type": "assistant",
                "timestamp": "2026-11-10T10:03:00Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "pytest -ra"}}
                    ],
                },
            },
        ],
    )

    # Session 2 (Codex): second mid-flow correction on signing git commits in a second workspace
    second_ws = synthetic_env["user_home"] / "Projects" / "demo-repo-two"
    second_ws.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        synthetic_env["codex00"] / "sessions" / "2026" / "11" / "11" / "rollout-s2.jsonl",
        [
            {
                "type": "session_meta",
                "timestamp": "2026-11-11T10:00:00Z",
                "payload": {"id": "codex-s2", "cwd": str(second_ws)},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-11T10:00:01Z",
                "payload": {"type": "user_message", "message": "Prepare release commit."},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-11T10:01:00Z",
                "payload": {"type": "user_message", "message": "You should have signed git commits with -S."},
            },
            {
                "type": "event_msg",
                "timestamp": "2026-11-11T10:01:30Z",
                "payload": {
                    "type": "item_completed",
                    "item": {"id": "k1", "type": "CommandExecution", "command": "pytest -ra", "exit_code": 0},
                },
            },
        ],
    )

    # Session 3 (Pi): repeated ruff check + pytest command
    write_jsonl(
        synthetic_env["pi_agent"] / "sessions" / "demo" / "p1.jsonl",
        [
            {"type": "session", "id": "pi-p1", "cwd": str(synthetic_env["workspace"]), "timestamp": "2026-11-12T10:00:00Z"},
            {
                "type": "message",
                "id": "m1",
                "parentId": None,
                "timestamp": "2026-11-12T10:00:01Z",
                "message": {"role": "user", "content": "Run test suite."},
            },
            {
                "type": "message",
                "id": "m2",
                "parentId": "m1",
                "timestamp": "2026-11-12T10:00:05Z",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "toolCall", "id": "tc1", "name": "bash", "arguments": {"command": "pytest -ra"}}],
                },
            },
        ],
    )

    cfg = load_skillgear_config(
        manifest_path=synthetic_env["manifest_path"],
        workspaces=[synthetic_env["workspace"]],
    )
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor)
    proposals = generate_proposals(report, redactor, min_recurrence=2)

    assert len(proposals) >= 2
    signing = next(p for p in proposals if p.domain == "git")
    assert signing.tier == "high-value"
    assert signing.ai_got_it_wrong_by_default is True
    assert signing.recurrence_count == 2
    assert set(signing.harnesses) == {"claude", "codex"}
    assert signing.eval_spec.should_trigger_prompt
    assert signing.eval_spec.should_not_trigger_prompt
    assert signing.eval_spec.pass_condition
    for ev in signing.sanitized_evidence:
        assert secret_token not in ev.paraphrase
        assert str(synthetic_env["user_home"]) not in ev.paraphrase

    pytest_prop = next(p for p in proposals if "pytest" in " ".join(p.suggested_commands))
    assert pytest_prop.overlap.matched_skills or pytest_prop.overlap.matched_rules

    # Verify CLI subcommands end-to-end against synthetic paths
    out_json = tmp_path / "proposals.json"
    out_md = tmp_path / "proposals.md"
    out_bundle = tmp_path / "bundle.json"
    common_flags = [
        "--manifest",
        str(synthetic_env["manifest_path"]),
        "--workspace",
        str(synthetic_env["workspace"]),
    ]

    assert cli_main(["doctor", *common_flags]) == 0
    assert cli_main(["inventory", *common_flags, "--format", "json"]) == 0
    assert cli_main(["index", *common_flags, "--format", "text"]) == 0
    assert cli_main(["propose", *common_flags, "--format", "json", "--output", str(out_json)]) == 0
    assert cli_main(["propose", *common_flags, "--format", "markdown", "--output", str(out_md)]) == 0
    assert cli_main(["export-bundle", *common_flags, "--output", str(out_bundle)]) == 0

    capsys.readouterr()
    loaded_props = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded_props) >= 2
    md_text = out_md.read_text(encoding="utf-8")
    assert "Should trigger prompt" in md_text
    assert "Should not trigger prompt" in md_text
    assert "Pass condition" in md_text
    assert secret_token not in md_text
    assert str(synthetic_env["user_home"]) not in md_text
    bundle_text = out_bundle.read_text(encoding="utf-8")
    assert secret_token not in bundle_text
    assert str(synthetic_env["user_home"]) not in bundle_text


def test_fold_into_existing_proposal_attaches_post_creation_baseline(synthetic_env: dict[str, Path]) -> None:
    write_skill(
        synthetic_env["codex00"] / "skills",
        "commit-signing",
        "Always sign git commits with -S before pushing",
        created_at="2026-10-01T00:00:00Z",
    )
    for idx, prof_dir in enumerate((synthetic_env["codex00"], synthetic_env["codex01"])):
        write_jsonl(
            prof_dir / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-fold-{idx}.jsonl",
            [
                {
                    "type": "session_meta",
                    "timestamp": f"2026-11-1{idx}T10:00:00Z",
                    "payload": {"id": f"fold-{idx}", "cwd": str(synthetic_env["workspace"])},
                },
                {
                    "type": "response_item",
                    "timestamp": f"2026-11-1{idx}T10:00:01Z",
                    "payload": {
                        "type": "message",
                        "role": "developer",
                        "content": "## Available skills\n- commit-signing (file: ~/.codex00/skills/commit-signing/SKILL.md)",
                    },
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-1{idx}T10:00:02Z",
                    "payload": {"type": "user_message", "message": "No, always sign git commits with -S."},
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-1{idx}T10:00:03Z",
                    "payload": {
                        "type": "agent_message",
                        "message": "Committed the changes.",
                    },
                },
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor)
    proposals = generate_proposals(report, redactor, min_recurrence=2)

    assert len(proposals) == 1
    prop = proposals[0]
    assert prop.overlap.recommended_action == "fold-into-existing"
    assert prop.tier == "fold-into-existing"
    matched = prop.overlap.matched_skills[0]
    assert matched.name == "commit-signing"
    assert matched.baseline is not None
    assert matched.baseline.visible_but_unread_count == 2
    assert matched.baseline.corrections_after_skill == 2


def test_cross_session_command_threshold_and_portability_ranking(
    synthetic_env: dict[str, Path],
) -> None:
    repo_a = synthetic_env["user_home"] / "Projects" / "repo-alpha"
    repo_b = synthetic_env["user_home"] / "Projects" / "repo-beta"
    repo_c = synthetic_env["user_home"] / "Projects" / "repo-gamma"
    for r in (repo_a, repo_b, repo_c):
        r.mkdir(parents=True, exist_ok=True)

    # 3 single-repo sessions running `make single-target`, wrapped plumbing, and an interpreter heredoc
    for i in range(3):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"2{i}" / f"rollout-single-{i}.jsonl",
            [
                {
                    "type": "session_meta",
                    "timestamp": f"2026-11-2{i}T10:00:00Z",
                    "payload": {"id": f"single-{i}", "cwd": str(repo_a)},
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-2{i}T10:00:01Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"s-{i}-1", "type": "CommandExecution", "command": "/bin/bash -lc 'ls -la /tmp/x && git status'", "exit_code": 0},
                    },
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-2{i}T10:00:02Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"s-{i}-2", "type": "CommandExecution", "command": "make single-target", "exit_code": 0},
                    },
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-2{i}T10:00:03Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"s-{i}-3", "type": "CommandExecution", "command": "/bin/bash -lc 'python3 - <<\"PY\"\nprint(1)\nPY'", "exit_code": 0},
                    },
                },
                *(
                    [
                        {
                            "type": "event_msg",
                            "timestamp": f"2026-11-2{i}T10:00:04Z",
                            "payload": {
                                "type": "item_completed",
                                "item": {"id": f"s-{i}-4", "type": "CommandExecution", "command": "python3 unique_one_off.py", "exit_code": 0},
                            },
                        }
                    ]
                    if i == 0
                    else []
                ),
            ],
        )

    # 3 cross-repo sessions running single repeated command `ruff check .` (0 corrections -> caps at nice-to-have)
    for idx, (harness, prof_dir, cwd) in enumerate(
        (
            ("codex", synthetic_env["codex01"], repo_a),
            ("claude", synthetic_env["claude_home"], repo_b),
            ("pi", synthetic_env["pi_agent"], repo_b),
        )
    ):
        if harness == "codex":
            write_jsonl(
                prof_dir / "sessions" / "2026" / "11" / "25" / "rollout-port.jsonl",
                [
                    {"type": "session_meta", "timestamp": "2026-11-25T10:00:00Z", "payload": {"id": "port-codex", "cwd": str(cwd)}},
                    {"type": "event_msg", "timestamp": "2026-11-25T10:00:01Z", "payload": {"type": "item_completed", "item": {"id": "pc1", "type": "CommandExecution", "command": "ruff check .", "exit_code": 0}}},
                ],
            )
        elif harness == "claude":
            write_jsonl(
                prof_dir / "projects" / "-repo-beta" / "port-cl.jsonl",
                [
                    {"type": "user", "sessionId": "port-cl", "cwd": str(cwd), "timestamp": "2026-11-26T10:00:00Z", "message": {"role": "user", "content": "Lint project."}},
                    {"type": "assistant", "timestamp": "2026-11-26T10:00:01Z", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "ruff check ."}}]}},
                ],
            )
        else:
            write_jsonl(
                prof_dir / "sessions" / "beta" / "port-pi.jsonl",
                [
                    {"type": "session", "id": "port-pi", "cwd": str(cwd), "timestamp": "2026-11-27T10:00:00Z"},
                    {"type": "message", "id": "m1", "parentId": None, "timestamp": "2026-11-27T10:00:01Z", "message": {"role": "user", "content": "Lint project."}},
                    {"type": "message", "id": "m2", "parentId": "m1", "timestamp": "2026-11-27T10:00:02Z", "message": {"role": "assistant", "content": [{"type": "toolCall", "id": "tp1", "name": "bash", "arguments": {"command": "ruff check ."}}]}},
                ],
            )

    # 3 sessions across 3 distinct cwds running wrapped multi-tool sequence `ruff check -> pytest -ra` -> nice-to-have (0 corrections)
    for idx, cwd in enumerate((repo_a, repo_b, repo_c)):
        write_jsonl(
            synthetic_env["codex01"] / "sessions" / "2026" / "11" / f"2{idx + 6}" / f"rollout-seq-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-2{idx + 6}T10:00:00Z", "payload": {"id": f"seq-{idx}", "cwd": str(cwd)}},
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-2{idx + 6}T10:00:01Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"sq-{idx}", "type": "CommandExecution", "command": "/bin/bash -lc 'set -eu; ruff check . && pytest -ra'", "exit_code": 0},
                    },
                },
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, min_command_recurrence=2, use_cache=False)

    cmds_in_signals = {s.command for s in report.signals if s.signal_type == "repeated_command"}
    assert "git status" not in cmds_in_signals
    assert "__HEREDOC_NON_SKILL__" not in cmds_in_signals
    assert "python3 unique_one_off.py" not in cmds_in_signals
    assert not any("-lc" in c or "<" in c or "&&" in c or "||" in c for c in cmds_in_signals)
    assert "ruff check" in cmds_in_signals
    assert "ruff check -> pytest -ra" in cmds_in_signals

    proposals = generate_proposals(report, redactor, min_recurrence=2)
    seq_prop = next(p for p in proposals if "ruff check -> pytest -ra" in p.suggested_commands)
    ruff_prop = next(p for p in proposals if "ruff check" in p.suggested_commands)
    single_prop = next(p for p in proposals if "make single-target" in p.suggested_commands)

    # Command-only clusters with 0 corrections must stay nice-to-have.
    assert seq_prop.tier == "nice-to-have"
    assert seq_prop.distinct_cwds == 3
    assert ruff_prop.tier == "nice-to-have"
    assert single_prop.tier == "nice-to-have"
    assert proposals.index(ruff_prop) < proposals.index(seq_prop) < proposals.index(single_prop)


def test_command_clusters_strip_shell_control_syntax_and_drop_syntax_only(
    synthetic_env: dict[str, Path],
) -> None:
    from skillgear.indexer import IndexReport, run_index
    from skillgear.models import IndexSummary, Inventory, SignalMatch
    from skillgear.parsers.common import normalize_command
    from skillgear.proposals import generate_proposals
    from skillgear.signals import canonical_command_key, is_plumbing_command

    # Direct normalization & key stripping across shell loops, conditionals, subshells, pipes, and line continuations
    loop_norm = normalize_command("for f in src/*.py; do ruff check \"$f\"; done")
    assert loop_norm == "ruff check"
    assert canonical_command_key(loop_norm) == "ruff check"

    cond_norm = normalize_command("if [ -f pyproject.toml ]; then pytest -q | tee out.log; else ruff check .; fi")
    assert cond_norm == "pytest -q -> tee out.log -> ruff check ."
    assert canonical_command_key(cond_norm) == "pytest -q -> ruff check"

    subshell_norm = normalize_command("(cd /tmp/work && sha256sum release.tar.gz)")
    assert subshell_norm == "sha256sum release.tar.gz"
    assert canonical_command_key(subshell_norm) == "sha256sum"

    git_cont = normalize_command("git -C /tmp/work commit \\\n  -S -m 'signed'")
    assert canonical_command_key(git_cont) == "git commit -S"
    assert canonical_command_key("git -C /tmp/work --no-pager status") == ""
    assert is_plumbing_command("while read -r line; do echo \"$line\"; done")
    assert is_plumbing_command("for && do && then && fi")
    assert is_plumbing_command("git commit && -") is False
    assert canonical_command_key("git commit && -") == "git commit"

    # End-to-end session mining strips shell control syntax and drops pure-syntax clusters
    repo = synthetic_env["user_home"] / "Projects" / "shell-clean"
    repo.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"1{i}" / f"rollout-loop-{i}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{i}T10:00:00Z", "payload": {"id": f"loop-{i}", "cwd": str(repo)}},
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-1{i}T10:00:01Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"lp-{i}-1", "type": "CommandExecution", "command": "for f in a b; do pytest -q; done", "exit_code": 0},
                    },
                },
                {
                    "type": "event_msg",
                    "timestamp": f"2026-11-1{i}T10:00:02Z",
                    "payload": {
                        "type": "item_completed",
                        "item": {"id": f"lp-{i}-2", "type": "CommandExecution", "command": "while read -r l; do echo \"$l\"; done", "exit_code": 0},
                    },
                },
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, min_command_recurrence=2, use_cache=False)
    proposals = generate_proposals(report, redactor, min_recurrence=2)

    assert len(proposals) == 1
    assert proposals[0].suggested_commands == ["pytest -q"]
    assert proposals[0].tier == "nice-to-have"
    banned = {"for", "do", "done", "then", "fi", "while", "if", "&&", "||", "|"}
    title_words = {w.lower() for w in proposals[0].title.replace(":", "").split()}
    assert not (banned & title_words)

    # Pure shell-syntax candidate signals are dropped even if injected directly
    synthetic_report = IndexReport(
        summary=IndexSummary(2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        inventory=Inventory(),
        sessions=[],
        sanitized_sessions=[],
        signals=[
            SignalMatch("repeated_command", "k-syn", "Run standard command: for && do && done", "workflow", "codex", "c0", "s1", 100.0, "for && do && done", False, command="for && do && done"),
            SignalMatch("repeated_command", "k-syn", "Run standard command: for && do && done", "workflow", "codex", "c0", "s2", 200.0, "for && do && done", False, command="for && do && done"),
            SignalMatch("workflow", "k-syn-txt", "if then fi", "workflow", "codex", "c0", "s1", 100.0, "if then fi", False),
            SignalMatch("workflow", "k-syn-txt", "if then fi", "workflow", "codex", "c0", "s2", 200.0, "if then fi", False),
        ],
        skill_baselines={},
    )
    assert generate_proposals(synthetic_report, redactor, min_recurrence=2) == []


def test_titles_drop_numeric_hash_date_tokens_and_derive_from_dominant_correction(
    synthetic_env: dict[str, Path],
) -> None:
    from skillgear._text import stemmed_tokens

    tokens = stemmed_tokens(
        "2026 220p 30x 20261017t165517z 0d8145f1c2a45d6faada pr6711 Always sign commits"
    )
    assert tokens == {"sign", "commit"}

    repo_a = synthetic_env["user_home"] / "Projects" / "repo-a"
    repo_b = synthetic_env["user_home"] / "Projects" / "repo-b"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    for idx, (cwd, prompt) in enumerate(
        (
            (repo_a, "No, we always sign git commits with -S before pushing."),
            (repo_b, "You should have signed git commits with -S."),
        )
    ):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-title-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{idx}T10:00:00Z", "payload": {"id": f"t-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:01Z", "payload": {"type": "user_message", "message": "Prepare PR."}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:01:00Z", "payload": {"type": "user_message", "message": prompt}},
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, use_cache=False)
    props = generate_proposals(report, redactor, min_recurrence=2)
    assert len(props) == 1
    title = props[0].title
    assert "sign" in title.lower() and "commit" in title.lower()
    assert not title.lower().startswith("enforce git convention:")
    assert props[0].first_seen_date == "2026-11-10"
    assert props[0].last_seen_date == "2026-11-11"


def test_review_sheet_includes_bounded_snippets_dates_and_private_perms(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    import csv
    import os
    import stat

    repo_a = synthetic_env["user_home"] / "Projects" / "repo-one"
    repo_b = synthetic_env["user_home"] / "Projects" / "repo-two"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    long_corr = "No, we always verify signed tags before release. " + ("extra context " * 20)
    secret_tok = "ghp_" + "Z1x2C3v4B5n6" * 3
    for idx, (cwd, date_s, msg) in enumerate(
        (
            (repo_a, "2026-10-05T09:00:00Z", f"{long_corr} token={secret_tok}"),
            (repo_b, "2026-11-15T12:00:00Z", "You should have verified signed tags before release."),
            (repo_b, "2026-12-01T14:00:00Z", "Always verify signed tags before release."),
        )
    ):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / f"1{idx % 3}" / "01" / f"rollout-rev-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": date_s, "payload": {"id": f"rev-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": date_s, "payload": {"type": "user_message", "message": "Prepare tag."}},
                {"type": "event_msg", "timestamp": date_s, "payload": {"type": "user_message", "message": msg}},
            ],
        )

    priv_dir = tmp_path / "priv-out"
    md_out = priv_dir / "review_sheet.md"
    csv_out = priv_dir / "review_sheet.csv"
    assert (
        cli_main(
            [
                "review-sheet",
                "--manifest",
                str(synthetic_env["manifest_path"]),
                "--no-cache",
                "--format",
                "markdown",
                "--output",
                str(md_out),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "review-sheet",
                "--manifest",
                str(synthetic_env["manifest_path"]),
                "--no-cache",
                "--format",
                "csv",
                "--output",
                str(csv_out),
            ]
        )
        == 0
    )

    assert stat.S_IMODE(os.stat(priv_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(md_out).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(csv_out).st_mode) == 0o600

    md_text = md_out.read_text(encoding="utf-8")
    assert secret_tok not in md_text
    assert "2026-10-05" in md_text
    assert "2026-12-01" in md_text

    with csv_out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    r0 = rows[0]
    assert r0["first_date"] == "2026-10-05"
    assert r0["last_date"] == "2026-12-01"
    assert r0["distinct_sessions"] == "3"
    assert r0["distinct_cwds"] == "2"
    assert r0["label"] == ""
    assert r0["notes"] == ""
    for k in ("snippet_1", "snippet_2", "snippet_3"):
        assert len(r0[k]) <= 200
        assert secret_tok not in r0[k]
    assert r0["snippet_1"] != "" and r0["snippet_2"] != ""


def test_tier_rules_build_first_boundaries(synthetic_env: dict[str, Path]) -> None:
    from skillgear.indexer import IndexReport
    from skillgear.models import IndexSummary, Inventory, SignalMatch

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)

    def _run_case(signals: list[SignalMatch]) -> str:
        rep = IndexReport(
            summary=IndexSummary(0, len(signals), 0, 0, 0, 0, 0, 0, 0, 0, 0),
            inventory=Inventory(),
            sessions=[],
            sanitized_sessions=[],
            signals=signals,
            skill_baselines={},
        )
        props = generate_proposals(rep, redactor, min_recurrence=2)
        assert len(props) == 1
        return props[0].tier

    # 1. corrections=1 across 3 cwds and 3 sessions (even with 2 requirements) -> NOT build-first
    assert (
        _run_case(
            [
                SignalMatch("correction", "k1", "Always sign commits with -S", "git", "codex", "c0", "s1", 100.0, "No, always sign commits with -S.", True, cwd="<W:a>"),
                SignalMatch("hard_requirement", "k1", "Always sign commits with -S", "git", "claude", "cl", "s2", 200.0, "Always sign commits with -S.", False, cwd="<W:b>"),
                SignalMatch("hard_requirement", "k1", "Always sign commits with -S", "git", "codex", "c0", "s3", 300.0, "Always sign commits with -S.", False, cwd="<W:c>"),
            ]
        )
        == "high-value"
    )

    # 2. 3 corrections across 3 sessions in only 1 cwd -> project-specific (>80% single cwd) -> nice-to-have
    assert (
        _run_case(
            [
                SignalMatch("correction", "k2", "Always sign commits with -S", "git", "codex", "c0", "s1", 100.0, "No, always sign commits with -S.", True, cwd="<W:only>"),
                SignalMatch("correction", "k2", "Always sign commits with -S", "git", "codex", "c0", "s2", 200.0, "No, always sign commits with -S.", True, cwd="<W:only>"),
                SignalMatch("correction", "k2", "Always sign commits with -S", "git", "claude", "cl", "s3", 300.0, "No, always sign commits with -S.", True, cwd="<W:only>"),
            ]
        )
        == "nice-to-have"
    )

    # 3. 3 corrections across 2 distinct sessions in 2 cwds -> build-first
    assert (
        _run_case(
            [
                SignalMatch("correction", "k3a", "Always sign commits with -S", "git", "codex", "c0", "s1", 100.0, "No, always sign commits with -S.", True, cwd="<W:a>"),
                SignalMatch("correction", "k3b", "Always sign commits with -S", "git", "codex", "c0", "s1", 110.0, "You should have signed commits with -S.", True, cwd="<W:a>"),
                SignalMatch("correction", "k3c", "Always sign commits with -S", "git", "claude", "cl", "s2", 200.0, "No, always sign commits with -S.", True, cwd="<W:b>"),
            ]
        )
        == "build-first"
    )

    # 4. 0 corrections + 3 strong repeated hard requirements across 2 harnesses and 2 cwds -> build-first
    assert (
        _run_case(
            [
                SignalMatch("hard_requirement", "r1", "Never push directly to main", "git", "codex", "c0", "s1", 100.0, "Never push directly to main.", False, cwd="<W:a>"),
                SignalMatch("hard_requirement", "r2", "Never push directly to main", "git", "claude", "cl", "s2", 200.0, "Never push directly to main.", False, cwd="<W:b>"),
                SignalMatch("hard_requirement", "r3", "Never push directly to main", "git", "codex", "c0", "s3", 300.0, "Never push directly to main.", False, cwd="<W:b>"),
            ]
        )
        == "build-first"
    )


def test_recurring_prompt_templates_do_not_count_as_corrections(
    synthetic_env: dict[str, Path],
) -> None:
    write_skill(
        synthetic_env["claude_home"] / "skills",
        "release-audit-guide",
        "Run release audit checklist verify artifacts and tag provenance before release.",
        created_at="2026-10-01T00:00:00Z",
    )
    uncovered_template = (
        "You are my deployment readiness coordinator. Always inspect staging health probes, "
        "verify database migration dry runs, confirm rollback checkpoints, and never mutate "
        "production secrets or environment manifests during verification."
    )
    covered_template = (
        "Run the release audit checklist: verify release artifacts, check tag provenance, "
        "validate release readiness notes, and do not skip artifact signature checks before release."
    )
    repo_a = synthetic_env["user_home"] / "Projects" / "svc-a"
    repo_b = synthetic_env["user_home"] / "Projects" / "svc-b"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    for idx, cwd in enumerate((repo_a, repo_b, repo_a)):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-tpl-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{idx}T10:00:00Z", "payload": {"id": f"tpl-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:01Z", "payload": {"type": "user_message", "message": uncovered_template}},
            ],
        )
        write_jsonl(
            synthetic_env["codex01"] / "sessions" / "2026" / "11" / f"2{idx}" / f"rollout-cov-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-2{idx}T10:00:00Z", "payload": {"id": f"cov-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-2{idx}T10:00:01Z", "payload": {"type": "user_message", "message": covered_template}},
            ],
        )

    # Genuine mid-flow user correction must still count as correction.
    write_jsonl(
        synthetic_env["codex00"] / "sessions" / "2026" / "11" / "18" / "rollout-real-corr.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-11-18T10:00:00Z", "payload": {"id": "rc-1", "cwd": str(repo_a)}},
            {"type": "event_msg", "timestamp": "2026-11-18T10:00:01Z", "payload": {"type": "user_message", "message": "Fix unit test."}},
            {"type": "event_msg", "timestamp": "2026-11-18T10:00:05Z", "payload": {"type": "user_message", "message": "No, always use pytest -ra."}},
        ],
    )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, use_cache=False)

    assert report.summary.total_prompt_templates == 6
    assert report.summary.total_corrections == 1

    proposals = generate_proposals(report, redactor, min_recurrence=2)
    uncovered = next(
        p for p in proposals if any("deployment readiness" in ev.paraphrase.lower() for ev in p.sanitized_evidence)
    )
    covered = next(
        p for p in proposals if any("release audit" in ev.paraphrase.lower() for ev in p.sanitized_evidence)
    )

    assert uncovered.kind == "prompt-template"
    assert uncovered.tier == "prompt-template"
    assert uncovered.correction_count == 0
    assert uncovered.ai_got_it_wrong_by_default is False

    assert covered.kind == "prompt-template"
    assert covered.tier == "fold-into-existing"
    assert covered.correction_count == 0
    assert covered.overlap.recommended_action == "fold-into-existing"


def test_hub_skill_overlap_whitelist_and_pr_audit(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    import csv

    hub_skills_dir = synthetic_env["manifest_path"].parent / "skills"
    # Update manifest whitelist to include `pr-review` while omitting `unlisted-hub-draft`.
    manifest_text = synthetic_env["manifest_path"].read_text(encoding="utf-8")
    synthetic_env["manifest_path"].write_text(
        manifest_text.replace("  - commit-signing", "  - commit-signing\n  - pr-review"),
        encoding="utf-8",
    )
    write_skill(
        hub_skills_dir,
        "pr-review",
        (
            "Review existing GitHub pull requests for correctness, regressions, "
            "maintainability, policy compliance and merge readiness. Use for PR audits, "
            "review feedback, and approval advice."
        ),
        created_at="2026-09-01T00:00:00Z",
    )
    write_skill(
        hub_skills_dir,
        "unlisted-hub-draft",
        "Quarterly warehouse backup compaction audit and retention archival verification",
        created_at="2026-09-01T00:00:00Z",
    )

    repo_a = synthetic_env["user_home"] / "Projects" / "alpha"
    repo_b = synthetic_env["user_home"] / "Projects" / "beta"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    pr_prompts = [
        (
            repo_a,
            "You are my PR audit assistant reviewing open GitHub pull requests for correctness, "
            "regressions, and approval feedback. Always inspect branch diffs carefully and never "
            "approve unverified merges before checking policy compliance.",
        ),
        (
            repo_b,
            "You are my PR audit assistant checking open GitHub pull requests for policy compliance, "
            "regressions, and merge readiness. Always verify every diff carefully and report clear "
            "review feedback before approval.",
        ),
        (
            repo_a,
            "You are auditing the current top open unreviewed PR inventory for merge readiness, "
            "regressions, and policy compliance. Always review changed lines and summarize review "
            "feedback cleanly before approval.",
        ),
        (
            repo_b,
            "You are auditing the current top open unreviewed PR inventory for merge readiness, "
            "regressions, and policy compliance. Always inspect changed lines and summarize review "
            "feedback before final approval.",
        ),
    ]
    for idx, (cwd, prompt) in enumerate(pr_prompts):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"0{idx + 1}" / f"rollout-pr-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-0{idx + 1}T10:00:00Z", "payload": {"id": f"pr-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-0{idx + 1}T10:00:01Z", "payload": {"type": "user_message", "message": prompt}},
            ],
        )

    uncovered_prompt = (
        "Run quarterly warehouse backup compaction and retention archival verification across "
        "cold storage partitions. Always check checksum manifests and verify archive integrity "
        "across regions before pruning snapshots."
    )
    for idx, cwd in enumerate((repo_a, repo_b)):
        write_jsonl(
            synthetic_env["codex01"] / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-bk-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{idx}T10:00:00Z", "payload": {"id": f"bk-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:01Z", "payload": {"type": "user_message", "message": uncovered_prompt}},
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, use_cache=False)

    inv_names = {s.name for s in report.inventory.skills}
    assert "pr-review" in inv_names
    assert "unlisted-hub-draft" not in inv_names

    proposals = generate_proposals(report, redactor, min_recurrence=2)
    pr_props = [
        p
        for p in proposals
        if any("pull request" in ev.paraphrase.lower() or "unreviewed pr" in ev.paraphrase.lower() for ev in p.sanitized_evidence)
    ]
    assert len(pr_props) >= 2
    for prp in pr_props:
        assert prp.overlap.recommended_action == "fold-into-existing"
        assert prp.overlap.top_skill_name == "pr-review"
        assert prp.overlap.top_skill_score >= 0.35

    backup_prop = next(
        p
        for p in proposals
        if any("warehouse" in ev.paraphrase.lower() or "backup" in ev.paraphrase.lower() for ev in p.sanitized_evidence)
    )
    assert backup_prop.overlap.recommended_action == "create-new"
    assert backup_prop.overlap.top_skill_name != "unlisted-hub-draft"

    csv_out = tmp_path / "priv" / "review.csv"
    md_out = tmp_path / "priv" / "review.md"
    common = ["--manifest", str(synthetic_env["manifest_path"]), "--no-cache"]
    assert cli_main(["review-sheet", *common, "--format", "csv", "--output", str(csv_out)]) == 0
    assert cli_main(["review-sheet", *common, "--format", "markdown", "--output", str(md_out)]) == 0

    assert "top_overlapping_skill" in md_out.read_text(encoding="utf-8")
    assert "already covered by pr-review" in md_out.read_text(encoding="utf-8")
    with csv_out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    pr_rows = [r for r in rows if "pr-review" in r["top_overlapping_skill"]]
    assert len(pr_rows) >= 2
    for r in pr_rows:
        assert r["overlap"] == "already covered by pr-review"
        assert r["top_skill_name"] == "pr-review"
        assert float(r["top_skill_score"]) >= 0.35


def test_fixed_anchor_clustering_stops_snowball_and_flags_mixed(
    synthetic_env: dict[str, Path],
) -> None:
    from skillgear.indexer import IndexReport
    from skillgear.models import IndexSummary, Inventory, SignalMatch
    from skillgear.proposals import _cluster_signals

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)

    # Transitive chain under the same domain `git`:
    # Anchor A = {merge, queue, squash} (3 stems).
    # Bridge B = {queue, squash, bisect} (Jaccard(B, A) = 2/4 = 0.50 >= 0.45 -> joins A).
    # Unrelated C = {squash, bisect, cherrypick} (old transitive union gave 2/5 = 0.40 & ov 0.67,
    # while fixed-anchor Jaccard(C, A) = 1/5 = 0.20 < 0.45 -> C must stay separate!).
    topic_a1 = SignalMatch("correction", "ka1", "Always squash merge queue", "git", "codex", "c0", "s1", 100.0, "No, squash merge queue.", True, cwd="<W:a>")
    topic_a2 = SignalMatch("correction", "ka2", "Always squash merge queue", "git", "codex", "c0", "s2", 110.0, "No, squash merge queue.", True, cwd="<W:b>")
    topic_b1 = SignalMatch("correction", "kb1", "Queue squash bisect", "git", "codex", "c0", "s3", 120.0, "No, queue squash bisect.", True, cwd="<W:a>")
    topic_c1 = SignalMatch("correction", "kc1", "Bisect cherrypick submodule", "git", "codex", "c0", "s4", 130.0, "Never squash bisect cherrypick.", True, cwd="<W:a>")
    topic_c2 = SignalMatch("correction", "kc2", "Bisect cherrypick submodule", "git", "codex", "c0", "s5", 140.0, "Never squash bisect cherrypick.", True, cwd="<W:b>")

    clusters = _cluster_signals([topic_a1, topic_a2, topic_b1, topic_c1, topic_c2])
    assert len(clusters) == 2
    cluster_sets = [{sig.session_id for sig in grp} for _, grp in clusters]
    assert {"s1", "s2", "s3"} in cluster_sets
    assert {"s4", "s5"} in cluster_sets

    # Oversized cluster (> 25 sessions) flags `mixed` and caps at MAX_TEXT_CLUSTER_SESSIONS (40).
    many_signals = [
        SignalMatch(
            "hard_requirement",
            f"m-{i}",
            "Always enforce clean staging tags",
            "git",
            "codex",
            "c0",
            f"sess-{i}",
            1000.0 + i,
            "Always enforce clean staging tags before tagging.",
            False,
            cwd=f"<W:r{i % 3}>",
        )
        for i in range(45)
    ]
    rep = IndexReport(
        summary=IndexSummary(0, 45, 0, 0, 0, 0, 0, 0, 0, 45, 0),
        inventory=Inventory(),
        sessions=[],
        sanitized_sessions=[],
        signals=many_signals,
        skill_baselines={},
    )
    props = generate_proposals(rep, redactor, min_recurrence=2, max_proposals=10)
    assert len(props) == 2
    counts = sorted(p.recurrence_count for p in props)
    assert counts == [5, 40]
    oversized = next(p for p in props if p.recurrence_count == 40)
    assert oversized.cluster_status == "mixed"
    assert oversized.tier != "build-first"


def test_headers_collapsed_pasted_content_stripped_project_scope_and_overlap_floor(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    import csv

    write_skill(
        synthetic_env["claude_home"] / "skills",
        "minor-unrelated-skill",
        "Archive cloud storage buckets and audit IAM billing permissions",
        created_at="2026-10-01T00:00:00Z",
    )
    repo_a = synthetic_env["user_home"] / "Projects" / "proj-a"
    repo_b = synthetic_env["user_home"] / "Projects" / "proj-b"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    # Different project/phase headers around identical requirement + <pasted_content> wrapper
    # must collapse into ONE proposal titled from the requirement, not the header.
    pasted_prompts = [
        (
            repo_a,
            "<pasted_content id=\"aa11\">\n"
            "PROJECT PHOENIX HARNESS V2\n"
            "Always verify database schema backups before dropping migration indexes.\n"
            "</pasted_content>",
        ),
        (
            repo_b,
            "PHASE 3: CHECKPOINT WAVE 4\n"
            "Always verify database schema backups before dropping migration indexes.",
        ),
    ]
    for idx, (cwd, prompt) in enumerate(pasted_prompts):
        write_jsonl(
            synthetic_env["claude_home"] / "projects" / "-synth" / f"hdr-{idx}.jsonl",
            [
                {
                    "type": "user",
                    "sessionId": f"hdr-{idx}",
                    "cwd": str(cwd),
                    "timestamp": f"2026-11-0{idx + 1}T10:00:00Z",
                    "message": {"role": "user", "content": prompt},
                }
            ],
        )

    # 5 out of 6 sessions in repo_a (83.3% > 80%) -> marked project-specific and tiered nice-to-have
    for idx in range(6):
        cwd = repo_a if idx < 5 else repo_b
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"1{idx}" / f"rollout-proj-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-1{idx}T10:00:00Z", "payload": {"id": f"pj-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:01Z", "payload": {"type": "user_message", "message": "Check schema."}},
                {"type": "event_msg", "timestamp": f"2026-11-1{idx}T10:00:02Z", "payload": {"type": "user_message", "message": "No, always regenerate OpenAPI client stubs after editing protobuf routes."}},
            ],
        )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, use_cache=False)
    proposals = generate_proposals(report, redactor, min_recurrence=2)

    backup_props = [p for p in proposals if "backup" in p.title.lower() or "schema" in p.title.lower()]
    assert len(backup_props) == 1
    bp = backup_props[0]
    assert "HARNESS" not in bp.title.upper()
    assert "PHASE" not in bp.title.upper()
    assert "pasted_content" not in bp.title.lower()
    assert "verify database schema backups" in bp.title.lower()
    assert bp.scope == "cross-project"
    assert bp.overlap.top_skill_name == ""
    assert bp.overlap.top_skill_score == 0.0

    openapi = next(p for p in proposals if "openapi" in p.title.lower())
    assert openapi.scope == "project-specific"
    assert openapi.dominant_cwd_share > 0.80
    assert openapi.tier == "nice-to-have"
    assert not any(p.title.lower().startswith("enforce ") and "," in p.title for p in proposals)

    csv_out = tmp_path / "priv" / "review.csv"
    assert cli_main(["review-sheet", "--manifest", str(synthetic_env["manifest_path"]), "--no-cache", "--format", "csv", "--output", str(csv_out)]) == 0
    with csv_out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bp_row = next(r for r in rows if "database schema backups" in r["proposal_title"].lower())
    assert bp_row["top_overlapping_skill"] == "none"
    assert bp_row["top_skill_name"] == ""
    openapi_row = next(r for r in rows if "openapi" in r["proposal_title"].lower())
    assert openapi_row["scope"] == "project-specific"
    assert openapi_row["tier"] == "nice-to-have"


def test_rule_candidate_category_targets_and_existing_rule_check(
    synthetic_env: dict[str, Path], tmp_path: Path
) -> None:
    import csv

    # Existing standing rule in Claude's CLAUDE.md
    (synthetic_env["claude_home"] / "CLAUDE.md").write_text(
        "# Standing Rules\n- Prefer uv over pip for packaging installs.\n",
        encoding="utf-8",
    )

    repo_a = synthetic_env["user_home"] / "Projects" / "repo-one"
    repo_b = synthetic_env["user_home"] / "Projects" / "repo-two"
    repo_a.mkdir(parents=True, exist_ok=True)
    repo_b.mkdir(parents=True, exist_ok=True)

    # 1. New short standing preference observed in Codex -> AGENTS.md (does not exist yet)
    for idx, cwd in enumerate((repo_a, repo_b)):
        write_jsonl(
            synthetic_env["codex00"] / "sessions" / "2026" / "11" / f"0{idx + 1}" / f"rollout-pref-{idx}.jsonl",
            [
                {"type": "session_meta", "timestamp": f"2026-11-0{idx + 1}T10:00:00Z", "payload": {"id": f"pref-{idx}", "cwd": str(cwd)}},
                {"type": "event_msg", "timestamp": f"2026-11-0{idx + 1}T10:00:01Z", "payload": {"type": "user_message", "message": "Install package."}},
                {"type": "event_msg", "timestamp": f"2026-11-0{idx + 1}T10:00:02Z", "payload": {"type": "user_message", "message": "Don't use mockrunner for now."}},
            ],
        )

    # 2. Existing standing preference observed in Claude + Antigravity -> CLAUDE.md, GEMINI.md (already exists!)
    write_jsonl(
        synthetic_env["claude_home"] / "projects" / "-synth" / "uv-pref.jsonl",
        [
            {"type": "user", "sessionId": "uv-cl", "cwd": str(repo_a), "timestamp": "2026-11-03T10:00:00Z", "message": {"role": "user", "content": "No, always prefer uv over pip for packaging installs."}},
        ],
    )
    write_jsonl(
        synthetic_env["agy00_home"] / ".gemini" / "antigravity-cli" / "brain" / "uv-agy" / ".system_generated" / "logs" / "transcript.jsonl",
        [
            {"type": "USER_INPUT", "source": "USER_EXPLICIT", "step_index": 0, "timestamp": "2026-11-04T10:00:00Z", "content": "<USER_REQUEST>Always prefer uv over pip for packaging installs.</USER_REQUEST>"},
        ],
    )

    cfg = load_skillgear_config(manifest_path=synthetic_env["manifest_path"])
    redactor = Redactor.from_config(cfg)
    report = run_index(cfg, redactor=redactor, use_cache=False)
    proposals = generate_proposals(report, redactor, min_recurrence=2)

    new_rule = next(p for p in proposals if "mockrunner" in p.title.lower())
    assert new_rule.kind == "rule-candidate"
    assert new_rule.tier == "rule-candidate"
    assert new_rule.target_rule_file == "AGENTS.md"
    assert new_rule.rule_already_exists is False

    existing_rule = next(p for p in proposals if "uv" in p.title.lower())
    assert existing_rule.kind == "rule-candidate"
    assert existing_rule.tier == "fold-into-existing"
    assert existing_rule.target_rule_file == "CLAUDE.md, GEMINI.md"
    assert existing_rule.rule_already_exists is True
    assert "CLAUDE.md" in existing_rule.existing_rule_match

    csv_out = tmp_path / "priv" / "review.csv"
    md_out = tmp_path / "priv" / "review.md"
    common = ["--manifest", str(synthetic_env["manifest_path"]), "--no-cache"]
    assert cli_main(["review-sheet", *common, "--format", "csv", "--output", str(csv_out)]) == 0
    assert cli_main(["review-sheet", *common, "--format", "markdown", "--output", str(md_out)]) == 0

    with csv_out.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    new_r = next(r for r in rows if "mockrunner" in r["proposal_title"].lower())
    assert new_r["rule_target"] == "AGENTS.md (new)"
    assert new_r["target_rule_file"] == "AGENTS.md"
    assert new_r["rule_already_exists"] == "False"

    ex_r = next(r for r in rows if "uv" in r["proposal_title"].lower())
    assert ex_r["rule_target"] == "CLAUDE.md, GEMINI.md (exists)"
    assert ex_r["rule_already_exists"] == "True"
    assert "already exists" in ex_r["overlap"]
