"""Claude Code JSONL session transcript parser."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

from ..models import CommandEvent, ProfileConfig, SessionRecord, Turn
from ..noise import (
    clean_prompt_text,
    extract_command_skill_name,
    extract_read_skills_from_text,
    is_compaction_text,
)
from .common import (
    JsonlReadStats,
    command_reads_skill,
    file_mtime,
    iter_jsonl_records,
    normalize_command,
    parse_timestamp,
    safe_session_id,
    text_from_content,
)

_BUILTIN_CLAUDE_COMMANDS = frozenset({
    "clear", "compact", "config", "context", "cost", "doctor", "exit", "help",
    "init", "login", "logout", "memory", "model", "permissions", "plan",
    "resume", "review", "status", "terminal-setup", "usage", "vim",
})
_READ_TOOL_NAMES = frozenset({"read", "read_file", "view_file", "grep", "glob"})


def discover_claude_logs(profile: ProfileConfig) -> list[Path]:
    """Return top-level Claude Code session JSONL files for `profile`."""
    projects_dir = profile.home / "projects"
    if not projects_dir.is_dir():
        return []
    out: list[Path] = []
    try:
        folders = sorted(projects_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for folder in folders:
        if not folder.is_dir():
            continue
        try:
            entries = sorted(folder.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            if (
                entry.is_file()
                and entry.suffix == ".jsonl"
                and not entry.name.startswith("agent-")
            ):
                out.append(entry)
    return out


def _subagent_files_for(main_path: Path) -> list[Path]:
    sub_dir = main_path.with_suffix("") / "subagents"
    if not sub_dir.is_dir():
        return []
    try:
        return sorted(
            (p for p in sub_dir.iterdir() if p.is_file() and p.suffix == ".jsonl"),
            key=lambda p: p.name,
        )
    except OSError:
        return []


def parse_claude_session(path: Path, profile: ProfileConfig) -> SessionRecord:
    """Parse a Claude Code session file (and any `<session>/subagents/*.jsonl`)."""
    session_id = safe_session_id(path.stem, path.stem)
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

    pending_calls: dict[str, tuple[str, dict, str | None, float | None]] = {}
    call_order: list[str] = []
    call_results: dict[str, tuple[bool | None, int | None]] = {}
    seen_call_ids: set[str] = set()
    caveat_uuids: set[str] = set()
    continued_in_ids: list[str] = []
    derived_from_ids: list[str] = []
    read_stats = JsonlReadStats()

    def _add_visible(names: list[str]) -> None:
        for n in names:
            if n and n not in visible_skills:
                visible_skills.append(n)

    def _add_read(name: str) -> None:
        cleaned = (name or "").strip()
        if cleaned and cleaned not in read_skills:
            read_skills.append(cleaned)

    def _process_file(file_path: Path, *, is_subagent: bool) -> None:
        nonlocal session_id, cwd, started_at, ended_at, visible_observed, read_observed
        nonlocal compaction_stripped, catalog_stripped

        for ev in iter_jsonl_records(file_path, stats=read_stats):
            ev_type = ev.get("type")
            if ev_type in (
                "api-request-blob",
                "api-request",
                "progress",
                "file-history-snapshot",
                "file-history-delta",
                "data-flow-records",
                "attachment",
                "last-prompt",
                "atis-latch",
                "session-owner",
                "mode",
                "ai-title",
                "permission-mode",
                "cost-state",
                "queue-operation",
            ):
                continue

            ts = parse_timestamp(ev.get("timestamp"))
            if ts is not None:
                started_at = ts if started_at is None else min(started_at, ts)
                ended_at = ts if ended_at is None else max(ended_at, ts)

            if not is_subagent:
                sid = ev.get("sessionId") or ev.get("session_id")
                if isinstance(sid, str) and sid.strip():
                    session_id = safe_session_id(sid, session_id)
                if cwd is None and isinstance(ev.get("cwd"), str) and ev["cwd"].strip():
                    cwd = ev["cwd"].strip()

                if ev_type == "continued-in":
                    target_sid = ev.get("continuedInSessionId")
                    if isinstance(target_sid, str) and target_sid.strip():
                        safe_target = safe_session_id(target_sid, target_sid)
                        if safe_target not in continued_in_ids:
                            continued_in_ids.append(safe_target)
                    continue

                if ev_type == "derived-from":
                    raw_parents = ev.get("sessions")
                    if isinstance(raw_parents, list):
                        for item in raw_parents:
                            pid = item if isinstance(item, str) else (
                                (item.get("sessionId") or item.get("id")) if isinstance(item, dict) else None
                            )
                            if isinstance(pid, str) and pid.strip():
                                safe_pid = safe_session_id(pid, pid)
                                if safe_pid not in derived_from_ids:
                                    derived_from_ids.append(safe_pid)
                    continue

            if ev_type == "summary":
                compaction_stripped += 1
                continue

            if ev_type == "system":
                subtype = str(ev.get("subtype") or "").lower()
                if "compact" in subtype:
                    compaction_stripped += 1
                # Claude stream-json init / system events may explicitly list skills.
                for key in ("skills", "available_skills"):
                    raw_sk = ev.get(key)
                    if isinstance(raw_sk, list):
                        visible_observed = True
                        for item in raw_sk:
                            if isinstance(item, str):
                                _add_visible([item])
                            elif isinstance(item, dict) and isinstance(item.get("name"), str):
                                _add_visible([item["name"]])
                continue

            if ev_type not in ("user", "assistant"):
                continue

            if not is_subagent and ev.get("isSidechain"):
                continue

            msg = ev.get("message") or {}
            content = msg.get("content")

            if ev_type == "user":
                if ev.get("isCompactSummary"):
                    compaction_stripped += 1
                    continue

                if isinstance(content, list):
                    has_tool_result = False
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            has_tool_result = True
                            tid = block.get("tool_use_id")
                            if isinstance(tid, str):
                                ok = not bool(block.get("is_error", False))
                                code = block.get("exit_code")
                                exit_code = code if isinstance(code, int) and not isinstance(code, bool) else None
                                call_results[tid] = (ok, exit_code)
                    if has_tool_result:
                        continue

                raw_text = text_from_content(content)
                if ev.get("isMeta"):
                    if raw_text.startswith("<local-command-caveat>") and isinstance(ev.get("uuid"), str):
                        caveat_uuids.add(ev["uuid"])
                    cmd_skill = extract_command_skill_name(raw_text)
                    if cmd_skill and cmd_skill.lower() not in _BUILTIN_CLAUDE_COMMANDS:
                        read_observed = True
                        _add_read(cmd_skill)
                    continue

                if isinstance(ev.get("parentUuid"), str) and ev["parentUuid"] in caveat_uuids:
                    continue
                origin = ev.get("origin")
                if isinstance(origin, dict) and origin.get("kind") == "task-notification":
                    continue
                if raw_text.startswith(("<local-command", "[Request interrupted")):
                    continue

                cleaned = clean_prompt_text(raw_text)
                if cleaned.catalog_detected:
                    visible_observed = True
                    _add_visible(cleaned.visible_skills)
                catalog_stripped += cleaned.catalog_blocks_stripped
                if cleaned.is_compaction:
                    compaction_stripped += 1
                if not is_subagent and cleaned.text and not is_compaction_text(cleaned.text):
                    ev_id = ev.get("uuid") if isinstance(ev.get("uuid"), str) else None
                    turns.append(
                        Turn(
                            index=len(turns),
                            role="user",
                            text=cleaned.text,
                            timestamp=ts,
                            event_id=ev_id,
                        )
                    )

            elif ev_type == "assistant":
                read_observed = True
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "tool_use":
                            tid = str(block.get("id") or f"call-{len(call_order)}")
                            if tid in seen_call_ids:
                                continue
                            seen_call_ids.add(tid)
                            tname = str(block.get("name") or "unknown")
                            tinput = block.get("input") if isinstance(block.get("input"), dict) else {}
                            tool_counts[tname] += 1
                            call_cwd = ev.get("cwd") if isinstance(ev.get("cwd"), str) else cwd
                            pending_calls[tid] = (tname, tinput, call_cwd, ts)
                            call_order.append(tid)

                            if tname.lower() == "skill":
                                sname = tinput.get("skill") or tinput.get("name")
                                if isinstance(sname, str):
                                    _add_read(sname)
                            elif tname.lower() in _READ_TOOL_NAMES:
                                for key in ("file_path", "path", "TargetFile", "AbsolutePath", "Path"):
                                    val = tinput.get(key)
                                    if isinstance(val, str):
                                        for sname in extract_read_skills_from_text(val):
                                            _add_read(sname)
                            elif tname.lower() in ("bash", "shell"):
                                cmd = tinput.get("command")
                                if isinstance(cmd, str) and command_reads_skill(cmd):
                                    for sname in extract_read_skills_from_text(cmd):
                                        _add_read(sname)
                if not is_subagent:
                    raw_asst = text_from_content(content)
                    cleaned_asst = clean_prompt_text(raw_asst)
                    catalog_stripped += cleaned_asst.catalog_blocks_stripped
                    if cleaned_asst.text:
                        ev_id = ev.get("uuid") if isinstance(ev.get("uuid"), str) else None
                        turns.append(
                            Turn(
                                index=len(turns),
                                role="assistant",
                                text=cleaned_asst.text,
                                timestamp=ts,
                                event_id=ev_id,
                            )
                        )

    _process_file(path, is_subagent=False)
    subagents = _subagent_files_for(path)
    for sub_path in subagents:
        _process_file(sub_path, is_subagent=True)

    for tid in call_order:
        tname, tinput, call_cwd, cts = pending_calls[tid]
        if tname.lower() in ("bash", "shell"):
            cmd = str(tinput.get("command") or "").strip()
            if cmd:
                ok, code = call_results.get(tid, (None, None))
                commands.append(
                    CommandEvent(
                        tool_name=tname,
                        command=cmd,
                        normalized_command=normalize_command(cmd),
                        exit_code=code,
                        ok=ok,
                        cwd=call_cwd,
                        timestamp=cts,
                    )
                )

    ts_source = "transcript"
    if started_at is None:
        mtime = file_mtime(path)
        if mtime is not None:
            started_at = mtime
            ended_at = mtime
            ts_source = "file_mtime"
        else:
            ts_source = "unknown"

    meta: dict[str, Any] = {"realpath": os.path.realpath(path)}
    if continued_in_ids:
        meta["continued_in"] = continued_in_ids
    if derived_from_ids:
        meta["derived_from"] = derived_from_ids
    if read_stats.oversized_lines_skipped:
        meta["oversized_lines_skipped"] = read_stats.oversized_lines_skipped

    return SessionRecord(
        session_id=session_id,
        canonical_key=f"claude:{session_id}",
        harness="claude",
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
        subagent_files_merged=len(subagents),
        metadata=meta,
    )
