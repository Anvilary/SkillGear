"""Antigravity CLI (`agy`) profile session parser."""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..models import CommandEvent, ProfileConfig, SessionRecord, Turn
from ..noise import clean_prompt_text, extract_read_skills_from_text, is_compaction_text
from .common import (
    JsonlReadStats,
    command_reads_skill,
    file_mtime,
    iter_jsonl_records,
    normalize_command,
    parse_timestamp,
    safe_session_id,
)

_EXIT_RE = re.compile(r"Command exited with code (-?\d+)")
_CWD_META_RE = re.compile(r"(?:Command Working Directory|Active Workspaces):\s*\n?(?:- )?([^\n]+)")
_READ_TOOL_NAMES = frozenset({"read_file", "view_file", "grep_search", "find_by_name"})
_FILE_ARG_KEYS = ("Path", "AbsolutePath", "TargetFile", "file_path", "path", "SearchPath")


def discover_antigravity_logs(profile: ProfileConfig) -> list[Path]:
    """Return Antigravity conversation logs under `<home>/.gemini/antigravity-cli/brain/`.

    Prefers `transcript_full.jsonl` over `transcript.jsonl` per conversation folder.
    """
    brain_dir = profile.antigravity_root() / "brain"
    if not brain_dir.is_dir():
        return []
    out: list[Path] = []
    try:
        convs = sorted(brain_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for conv in convs:
        if not conv.is_dir() or conv.name.startswith("."):
            continue
        logs_dir = conv / ".system_generated" / "logs"
        if not logs_dir.is_dir():
            continue
        for fname in ("transcript_full.jsonl", "transcript.jsonl"):
            cand = logs_dir / fname
            if cand.is_file():
                out.append(cand)
                break
    return out


def _conv_id_from_path(path: Path) -> str:
    parts = path.parts
    if len(parts) >= 4 and parts[-2] == "logs" and parts[-3] == ".system_generated":
        return parts[-4]
    return path.stem


def _row_timestamp(row: dict[str, Any]) -> float | None:
    for key in ("timestamp", "created_at", "createdAt", "completed_at", "completedAt"):
        ts = parse_timestamp(row.get(key))
        if ts is not None:
            return ts
    return None


def parse_antigravity_session(path: Path, profile: ProfileConfig) -> SessionRecord:
    """Parse an Antigravity CLI `transcript_full.jsonl` or `transcript.jsonl` file."""
    conv_id = safe_session_id(_conv_id_from_path(path), path.stem)
    cwd: str | None = None
    started_at: float | None = None
    ended_at: float | None = None

    turns: list[Turn] = []
    commands: list[CommandEvent] = []
    tool_counts: Counter[str] = Counter()
    visible_skills: list[str] = []
    visible_observed = False
    read_skills: list[str] = []
    read_observed = False
    compaction_stripped = 0
    catalog_stripped = 0

    pending_calls: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []
    read_stats = JsonlReadStats()
    checkpoint_count = 0

    def _add_visible(names: list[str]) -> None:
        for n in names:
            if n and n not in visible_skills:
                visible_skills.append(n)

    def _add_read(names: list[str]) -> None:
        for n in names:
            if n and n not in read_skills:
                read_skills.append(n)

    def _flush_pending() -> None:
        nonlocal pending_calls, pending_results, cwd
        if not pending_calls:
            pending_results = []
            return
        by_id = {
            str(r.get("tool_call_id")): r
            for r in pending_results
            if r.get("tool_call_id")
        }
        ordered = iter(r for r in pending_results if not r.get("tool_call_id"))
        for spec in pending_calls:
            spec_id = spec.get("id") or spec.get("call_id")
            row = by_id.get(str(spec_id)) if spec_id else None
            if row is None:
                row = next(ordered, None)
            name = str(spec.get("name") or "unknown")
            args = spec.get("args") if isinstance(spec.get("args"), dict) else {}
            if cwd is None:
                for key in ("Cwd", "WorkingDirectory", "workdir", "cwd"):
                    val = args.get(key)
                    if isinstance(val, str) and val.strip():
                        cwd = val.strip()
                        break

            exit_code: int | None = None
            failed: bool | None = None
            if row is not None:
                raw_code = row.get("exit_code")
                if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                    exit_code = raw_code
                else:
                    content = str(row.get("content") or "")
                    m = _EXIT_RE.search(content[:600])
                    if m:
                        exit_code = int(m.group(1))
                status = str(row.get("status") or "").upper()
                if status in ("ERROR", "INVALID", "FAILED", "CANCELLED", "CANCELED", "TIMEOUT"):
                    failed = True
                elif exit_code is not None:
                    failed = exit_code != 0
                elif status in ("DONE", "COMPLETED", "SUCCESS"):
                    failed = False

            if name == "run_command":
                cmd = str(args.get("CommandLine") or args.get("command") or "").strip()
                if cmd:
                    commands.append(
                        CommandEvent(
                            tool_name="run_command",
                            command=cmd,
                            normalized_command=normalize_command(cmd),
                            exit_code=exit_code,
                            ok=(not failed) if failed is not None else None,
                            cwd=args.get("Cwd") or args.get("WorkingDirectory") or cwd,
                            timestamp=_row_timestamp(row) if row else None,
                        )
                    )
                    if command_reads_skill(cmd):
                        _add_read(extract_read_skills_from_text(cmd))
            elif name in _READ_TOOL_NAMES:
                for key in _FILE_ARG_KEYS:
                    val = args.get(key)
                    if isinstance(val, str):
                        _add_read(extract_read_skills_from_text(val))

        pending_calls = []
        pending_results = []

    for row in iter_jsonl_records(path, stats=read_stats):
        ts = _row_timestamp(row)
        if ts is not None:
            started_at = ts if started_at is None else min(started_at, ts)
            ended_at = ts if ended_at is None else max(ended_at, ts)

        rtype = str(row.get("type") or "")
        source = str(row.get("source") or "")

        if rtype == "CHECKPOINT":
            checkpoint_count += 1
            compaction_stripped += 1
            continue

        if rtype == "ERROR_MESSAGE":
            continue

        if rtype in ("SYSTEM", "SYSTEM_MESSAGE") or source in ("SYSTEM", "SYSTEM_SDK"):
            subtype = str(row.get("subtype") or row.get("system_type") or "").upper()
            content = str(row.get("content") or "")
            if "COMPACT" in subtype or "SUMMARY" in subtype or is_compaction_text(content):
                compaction_stripped += 1
            else:
                cleaned = clean_prompt_text(content)
                if cleaned.catalog_detected:
                    visible_observed = True
                    _add_visible(cleaned.visible_skills)
                catalog_stripped += cleaned.catalog_blocks_stripped
            continue

        if rtype == "USER_INPUT":
            _flush_pending()
            content = str(row.get("content") or "")
            if cwd is None:
                m_cwd = _CWD_META_RE.search(content)
                if m_cwd:
                    cand = m_cwd.group(1).strip()
                    if cand.startswith("/"):
                        cwd = cand
            cleaned = clean_prompt_text(content)
            if cleaned.catalog_detected:
                visible_observed = True
                _add_visible(cleaned.visible_skills)
            catalog_stripped += cleaned.catalog_blocks_stripped
            if cleaned.is_compaction:
                compaction_stripped += 1
                continue
            if cleaned.text and not is_compaction_text(cleaned.text):
                turns.append(
                    Turn(
                        index=len(turns),
                        role="user",
                        text=cleaned.text,
                        timestamp=ts,
                        event_id=str(row.get("step_index")) if row.get("step_index") is not None else None,
                    )
                )
            continue

        if rtype == "PLANNER_RESPONSE":
            _flush_pending()
            calls = row.get("tool_calls")
            if path.name == "transcript_full.jsonl" or (isinstance(calls, list) and len(calls) > 0):
                read_observed = True
            if isinstance(calls, list):
                for c in calls:
                    if not isinstance(c, dict):
                        continue
                    cname = str(c.get("name") or "")
                    if not cname or cname == "finish":
                        continue
                    tool_counts[cname] += 1
                    pending_calls.append(c)
            reply = str(row.get("response") or row.get("content") or "")
            if reply:
                cleaned = clean_prompt_text(reply)
                catalog_stripped += cleaned.catalog_blocks_stripped
                if cleaned.text:
                    turns.append(
                        Turn(
                            index=len(turns),
                            role="assistant",
                            text=cleaned.text,
                            timestamp=ts,
                            event_id=str(row.get("step_index")) if row.get("step_index") is not None else None,
                        )
                    )
            continue

        if source == "MODEL" and rtype not in ("PLANNER_RESPONSE", "FINISH") and pending_calls:
            read_observed = True
            pending_results.append(row)

    _flush_pending()

    ts_source = "transcript"
    if started_at is None:
        mtime = file_mtime(path)
        if mtime is not None:
            started_at = mtime
            ended_at = mtime
            ts_source = "file_mtime"
        else:
            ts_source = "unknown"

    meta: dict[str, Any] = {
        "realpath": os.path.realpath(path),
        "has_user_input": any(t.role == "user" for t in turns),
    }
    if checkpoint_count:
        meta["checkpoint_count"] = checkpoint_count
    if read_stats.oversized_lines_skipped:
        meta["oversized_lines_skipped"] = read_stats.oversized_lines_skipped

    return SessionRecord(
        session_id=conv_id,
        canonical_key=f"antigravity-cli:{conv_id}",
        harness="antigravity-cli",
        profile=profile.name,
        source_path=str(path),
        cwd=cwd,
        started_at=started_at,
        ended_at=ended_at,
        timestamp_source=ts_source,
        turns=turns,
        commands=commands,
        tool_counts=dict(tool_counts),
        visible_skills=visible_skills,
        visible_skills_status="observed" if visible_observed else "unknown",
        read_skills=read_skills,
        read_skills_status="observed" if read_observed else "unknown",
        compaction_events_stripped=compaction_stripped,
        catalog_blocks_stripped=catalog_stripped,
        metadata=meta,
    )
