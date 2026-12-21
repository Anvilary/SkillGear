"""Command-line interface for SkillGear."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import load_skillgear_config
from .indexer import build_health_rows, render_health_report, run_index
from .inventory import build_inventory
from .proposals import (
    build_review_sheet_rows,
    generate_proposals,
    proposals_to_json,
    proposals_to_markdown,
    render_review_sheet_csv,
    render_review_sheet_markdown,
)
from .redact import Redactor


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="Path to SkillGear JSON/YAML/TOML config file.")
    parser.add_argument("--manifest", help="Path to Agent Hub manifest.yaml.")
    parser.add_argument("--user-home", help="Real OS user home for expanding `~` in manifest paths.")
    parser.add_argument("--no-manifest", action="store_true", help="Do not read ~/.config/agent-hub/manifest.yaml.")
    parser.add_argument("--no-default-pi", action="store_true", help="Do not auto-discover ~/.pi/agent.")
    parser.add_argument("--include-disabled", action="store_true", help="Include disabled profiles from manifest.")
    parser.add_argument("--claude-home", action="append", default=[], help="Extra Claude Code home directory.")
    parser.add_argument("--codex-home", action="append", default=[], help="Extra Codex config home directory.")
    parser.add_argument("--agy-home", action="append", default=[], help="Extra Antigravity CLI profile home.")
    parser.add_argument("--pi-home", action="append", default=[], help="Extra Pi agent directory.")
    parser.add_argument("--workspace", action="append", default=[], help="Workspace root for project skills/rules.")
    parser.add_argument("--hub-skills-dir", action="append", default=[], help="Canonical hub skills dir for origin timestamps.")
    parser.add_argument("--extra-skill-dir", action="append", default=[], help="Additional shared skill directory.")
    parser.add_argument("--extra-rule-file", action="append", default=[], help="Additional standing rule file.")
    parser.add_argument("--cache-dir", help="Private directory for incremental session index cache.")
    parser.add_argument("--no-cache", action="store_true", help="Bypass incremental session index cache.")


def _load_cfg_from_args(args: argparse.Namespace):
    return load_skillgear_config(
        config_path=args.config,
        manifest_path=args.manifest,
        use_manifest=not args.no_manifest,
        user_home=args.user_home,
        include_disabled=args.include_disabled,
        discover_default_pi=not args.no_default_pi,
        claude_homes=args.claude_home,
        codex_homes=args.codex_home,
        agy_homes=args.agy_home,
        pi_homes=args.pi_home,
        workspaces=args.workspace,
        hub_skills_dirs=args.hub_skills_dir,
        extra_skill_dirs=args.extra_skill_dir,
        extra_rule_files=args.extra_rule_file,
    )


def _write_or_print(text: str, output: str | None, *, private: bool = False) -> None:
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if private:
            try:
                import os
                os.chmod(out_path.parent, 0o700)
            except OSError:
                pass
        out_path.write_text(text, encoding="utf-8")
        if private:
            try:
                import os
                os.chmod(out_path, 0o600)
            except OSError:
                pass
    else:
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skillgear",
        description="Harness-aware, local-first session miner for Agent Skills.",
    )
    parser.add_argument("--version", action="version", version=f"skillgear {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    inv_p = sub.add_parser("inventory", help="List configured profiles, skills, and standing rules.")
    _add_common_args(inv_p)
    inv_p.add_argument("--format", choices=("text", "json"), default="text")

    idx_p = sub.add_parser("index", help="Run local deterministic session indexing and skill baselining.")
    _add_common_args(idx_p)
    idx_p.add_argument("--format", choices=("text", "json"), default="text")
    idx_p.add_argument("--output", help="Write sanitized JSON index output to this path.")

    prop_p = sub.add_parser("propose", help="Generate sanitized, overlap-checked skill proposals.")
    _add_common_args(prop_p)
    prop_p.add_argument("--min-recurrence", type=int, default=2)
    prop_p.add_argument("--max-proposals", type=int, default=20)
    prop_p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    prop_p.add_argument("--output", help="Write proposals to this path.")

    exp_p = sub.add_parser("export-bundle", help="Export a redaction-verified bundle safe for model synthesis.")
    _add_common_args(exp_p)
    exp_p.add_argument("--output", help="Write sanitized JSON bundle to this path.")

    doc_p = sub.add_parser("doctor", help="Inspect profile paths and manifest diagnostics without mining.")
    _add_common_args(doc_p)

    hlth_p = sub.add_parser("health", help="Show per-skill post-creation visibility and read health.")
    _add_common_args(hlth_p)
    hlth_p.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    hlth_p.add_argument("--hub-only", action="store_true", help="Restrict output to Agent Hub skills.")
    hlth_p.add_argument("--output", help="Write sanitized health report to this path.")

    rev_p = sub.add_parser("review-sheet", help="Write sanitized proposal review sheet (0600) to a private file.")
    _add_common_args(rev_p)
    rev_p.add_argument("--min-recurrence", type=int, default=2)
    rev_p.add_argument("--max-rows", type=int, default=30)
    rev_p.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    rev_p.add_argument("--output", required=True, help="Private file path (mode 0600) to write review sheet.")

    args = parser.parse_args(argv)
    cfg = _load_cfg_from_args(args)
    redactor = Redactor.from_config(cfg)

    if args.command == "doctor":
        payload = {
            "manifest_path": redactor.redact_path(str(cfg.manifest_path)) if cfg.manifest_path else None,
            "profiles": [
                {
                    "name": p.name,
                    "kind": p.kind,
                    "enabled": p.enabled,
                    "home": redactor.redact_path(str(p.home)),
                    "exists": p.home.exists(),
                }
                for p in cfg.profiles
            ],
            "warnings": [redactor.redact_text(w).text for w in cfg.warnings],
        }
        redactor.assert_safe_for_model(payload)
        _write_or_print(json.dumps(payload, indent=2), None)
        return 0

    if args.command == "inventory":
        inv = build_inventory(cfg, redactor=redactor)
        if args.format == "json":
            sanitized = {
                "profiles": [
                    {
                        "name": p.name,
                        "kind": p.kind,
                        "enabled": p.enabled,
                        "sanitized_home": redactor.redact_path(str(p.home)),
                    }
                    for p in inv.profiles
                ],
                "skills": [
                    {
                        "name": s.name,
                        "scope": s.scope,
                        "harness": s.harness,
                        "profile": s.profile,
                        "sanitized_path": s.sanitized_path,
                        "created_at": s.created_at,
                        "created_at_source": s.created_at_source,
                    }
                    for s in inv.skills
                ],
                "rules": [
                    {
                        "source_kind": r.source_kind,
                        "harness": r.harness,
                        "profile": r.profile,
                        "sanitized_path": r.sanitized_path,
                        "rule_count": len(r.rules),
                    }
                    for r in inv.rules
                ],
            }
            redactor.assert_safe_for_model(sanitized)
            _write_or_print(json.dumps(sanitized, indent=2), None)
        else:
            lines = [
                f"Profiles ({len(inv.profiles)}): " + ", ".join(f"{p.name}[{p.kind}]" for p in inv.profiles),
                f"Skills ({len(inv.skills)}):",
            ]
            for s in inv.skills:
                lines.append(f"  - {s.name} ({s.harness}/{s.profile}, {s.created_at_source})")
            lines.append(f"Standing rule files ({len(inv.rules)}):")
            for r in inv.rules:
                lines.append(f"  - {r.source_kind} ({r.harness}/{r.profile}, {len(r.rules)} rules)")
            _write_or_print("\n".join(lines), None)
        return 0

    if args.command == "index":
        report = run_index(
            cfg,
            redactor=redactor,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
        )
        bundle = report.build_model_bundle(redactor)
        if args.format == "json" or args.output:
            _write_or_print(json.dumps(bundle, indent=2), args.output)
        if args.format == "text":
            s = report.summary
            lines = [
                f"Scanned files: {s.total_files_scanned}",
                f"Active sessions: {s.active_sessions} (deduped duplicates: {s.duplicate_sessions_skipped}, resumed prefixes trimmed: {s.resumed_sessions_deduped}, unreadable: {s.unreadable_files})",
                f"Stripped noise: {s.catalog_blocks_stripped} catalog blocks, {s.compaction_events_stripped} compaction events",
                f"Harness-injected signals removed: {s.injected_signals_removed_by_pattern}",
                f"Signals: {s.total_corrections} corrections, {s.total_hard_requirements} hard requirements, {s.total_prompt_templates} prompt templates, {s.total_commands} commands",
                f"Visibility telemetry: {s.visibility_status_counts}",
                f"Read telemetry: {s.read_status_counts}",
            ]
            _write_or_print("\n".join(lines), None)
        return 0

    if args.command == "propose":
        report = run_index(
            cfg,
            redactor=redactor,
            min_command_recurrence=args.min_recurrence,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
        )
        proposals = generate_proposals(
            report,
            redactor,
            min_recurrence=args.min_recurrence,
            max_proposals=args.max_proposals,
        )
        rendered = (
            proposals_to_json(proposals)
            if args.format == "json"
            else proposals_to_markdown(proposals)
        )
        _write_or_print(rendered, args.output)
        return 0

    if args.command == "export-bundle":
        report = run_index(
            cfg,
            redactor=redactor,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
        )
        bundle = report.build_model_bundle(redactor)
        _write_or_print(json.dumps(bundle, indent=2), args.output)
        return 0

    if args.command == "health":
        report = run_index(
            cfg,
            redactor=redactor,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
        )
        rendered = render_health_report(report, redactor, fmt=args.format, hub_only=args.hub_only)
        _write_or_print(rendered, args.output, private=bool(args.output))
        return 0

    if args.command == "review-sheet":
        report = run_index(
            cfg,
            redactor=redactor,
            min_command_recurrence=args.min_recurrence,
            use_cache=not args.no_cache,
            cache_dir=args.cache_dir,
        )
        proposals = generate_proposals(report, redactor, min_recurrence=args.min_recurrence, max_proposals=500)
        rows = build_review_sheet_rows(proposals, redactor, max_rows=args.max_rows)
        hub_health_rows = redactor.sanitize_for_model(build_health_rows(report.skill_baselines, hub_only=True))
        rendered = (
            render_review_sheet_csv(rows)
            if args.format == "csv"
            else render_review_sheet_markdown(rows, health_rows=hub_health_rows)
        )
        redactor.assert_safe_for_model(rendered)
        _write_or_print(rendered, args.output, private=True)
        return 0

    return 1
