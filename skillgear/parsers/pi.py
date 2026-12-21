"""Pi session tree JSONL parser (follows active branch from leaf to root)."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

from ..models import CommandEvent, ProfileConfig, SessionRecord, Turn
from ..noise import clean_prompt_text, extract_read_skills_from_text, is_compaction_text
from .common import (
    command_reads_skill,
    file_mtime,
    iter_jsonl_records,
    normalize_command,
    parse_timestamp,
    safe_session_id,
    text_from_content,
)

_PI_SHELL_TOOLS = frozenset({"bash", "shell"})
_PI_READ_TOOLS = frozenset({"read", "view", "read_file", "view_file"})


def discover_pi_logs(profile: ProfileConfig) -> list[Path]:
    """Return Pi session JSONL files under `<pi_agent_dir>/sessions/`."""
    sessions_dir = profile.pi_agent_dir() / "sessions"
    if not sessions_dir.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(sessions_dir):
        dirnames.sort()
        for fname in sorted(filenames):
            if fname.endswith(".jsonl"):
                found.append(Path(dirpath) / fname)
    return found


def _active_branch(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trace the active branch from the final tree entry back to root."""
    tree = [e for e in entries if e.get("id")]
    if not tree:
        return entries
    by_id = {e["id"]: e for e in tree}
    cur: dict[str, Any] | None = tree[-1]
    seen: set[str] = set()
    branch: list[dict[str, Any]] = []
    while cur is not None:
        cid = str(cur.get("id"))
        if cid in seen:
            break
        seen.add(cid)
        branch.append(cur)
        parent_id = cur.get("parentId")
        cur = by_id.get(parent_id) if parent_id else None
    branch.reverse()
    return branch


def parse_pi_session(path: Path, profile: ProfileConfig) -> SessionRecord:
    """Parse a Pi session JSONL file along its active branch."""
    entries = list(iter_jsonl_records(path))
    header = entries[0] if entries and entries[0].get("type") == "session" else {}

    session_id = safe_session_id(header.get("id"), path.stem)
    cwd = header.get("cwd") if isinstance(header.get("cwd"), str) and header.get("cwd").strip() else None
    started_at = parse_timestamp(header.get("timestamp"))
    ended_at = started_at

    turns: list[Turn] = []
    commands: list[CommandEvent] = []
    tool_counts: Counter[str] = Counter()
    visible_skills: list[str] = []
    visible_observed = False
    read_skills: list[str] = []
    read_observed = False
    compaction_stripped = 0
    catalog_stripped = 0

    pending_calls: dict[str, tuple[str, dict[str, Any], float | None]] = {}
    call_order: list[str] = []
    call_results: dict[str, bool] = {}

    def _add_visible(names: list[str]) -> None:
        for n in names:
            if n and n not in visible_skills:
                visible_skills.append(n)

    def _add_read(names: list[str]) -> None:
        for n in names:
            if n and n not in read_skills:
                read_skills.append(n)

    active = _active_branch(entries)
    for entry in active:
        ts = parse_timestamp(entry.get("timestamp"))
        if ts is not None:
            started_at = ts if started_at is None else min(started_at, ts)
            ended_at = ts if ended_at is None else max(ended_at, ts)

        etype = entry.get("type")
        if etype == "compaction":
            compaction_stripped += 1
            continue
        if etype != "message":
            continue

        msg = entry.get("message") if isinstance(entry.get("message"), dict) else {}
        role = msg.get("role")
        content = msg.get("content")

        if role == "system":
            cleaned = clean_prompt_text(text_from_content(content))
            if cleaned.catalog_detected:
                visible_observed = True
                _add_visible(cleaned.visible_skills)
            catalog_stripped += cleaned.catalog_blocks_stripped
        elif role == "user":
            raw = text_from_content(content)
            cleaned = clean_prompt_text(raw)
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
                        event_id=str(entry.get("id")) if entry.get("id") else None,
                    )
                )
        elif role == "assistant":
            read_observed = True
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "toolCall":
                        tid = str(block.get("id") or f"pi-call-{len(call_order)}")
                        tname = str(block.get("name") or "unknown")
                        args = block.get("arguments") if isinstance(block.get("arguments"), dict) else {}
                        tool_counts[tname] += 1
                        pending_calls[tid] = (tname, args, ts)
                        call_order.append(tid)
                        if tname.lower() in _PI_READ_TOOLS:
                            for key in ("path", "file_path"):
                                val = args.get(key)
                                if isinstance(val, str):
                                    _add_read(extract_read_skills_from_text(val))
                        elif tname.lower() in _PI_SHELL_TOOLS:
                            cmd = str(args.get("command") or "")
                            if command_reads_skill(cmd):
                                _add_read(extract_read_skills_from_text(cmd))
            raw_asst = text_from_content(content)
            cleaned_asst = clean_prompt_text(raw_asst)
            catalog_stripped += cleaned_asst.catalog_blocks_stripped
            if cleaned_asst.text:
                turns.append(
                    Turn(
                        index=len(turns),
                        role="assistant",
                        text=cleaned_asst.text,
                        timestamp=ts,
                        event_id=str(entry.get("id")) if entry.get("id") else None,
                    )
                )
        elif role == "toolResult":
            tcid = msg.get("toolCallId")
            if isinstance(tcid, str):
                call_results[tcid] = not bool(msg.get("isError"))

    for tid in call_order:
        tname, args, cts = pending_calls[tid]
        if tname.lower() in _PI_SHELL_TOOLS:
            cmd = str(args.get("command") or "").strip()
            if cmd:
                ok = call_results.get(tid)
                commands.append(
                    CommandEvent(
                        tool_name=tname,
                        command=cmd,
                        normalized_command=normalize_command(cmd),
                        exit_code=0 if ok is True else (1 if ok is False else None),
                        ok=ok,
                        cwd=cwd,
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

    return SessionRecord(
        session_id=session_id,
        canonical_key=f"pi:{session_id}",
        harness="pi",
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
        metadata={"realpath": os.path.realpath(path)},
    )
