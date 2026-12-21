"""Codex CLI session parser (rollout-*.jsonl, compressed .zst marker, and exec --json)."""

from __future__ import annotations

import json
import os
import re
import shlex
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
    text_from_content,
)

_SHELL_CALL_NAMES = frozenset({
    "bash", "shell", "exec_command", "local_shell", "unified_exec", "container.exec",
})
_READ_CALL_NAMES = frozenset({"read_file", "view_file", "open_file", "read"})
_INCOMPLETE_STATUSES = frozenset({"in_progress", "running", "pending", "queued"})
_RESP_EXIT_RE = re.compile(
    r"(?im)^(?:exit code|process exited with code|command exited with code)[:\s]+(-?\d+)"
)


def discover_codex_logs(profile: ProfileConfig) -> list[Path]:
    """Return Codex session logs (`rollout-*.jsonl`, `*.jsonl`, `.jsonl.zst`) under `sessions/`."""
    sessions_dir = profile.home / "sessions"
    if not sessions_dir.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(sessions_dir):
        dirnames.sort()
        for fname in sorted(filenames):
            if fname.endswith(".jsonl") or fname.endswith(".jsonl.zst"):
                found.append(Path(dirpath) / fname)
    return found


def _cmd_to_str(command: Any) -> str:
    if isinstance(command, list):
        return shlex.join(str(x) for x in command)
    return str(command or "").strip()


def _parse_exit_code(out_text: str) -> int | None:
    if not out_text:
        return None
    stripped = out_text.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            meta = obj.get("metadata") if isinstance(obj, dict) else None
            if isinstance(meta, dict) and isinstance(meta.get("exit_code"), int):
                return int(meta["exit_code"])
        except ValueError:
            pass
    m = _RESP_EXIT_RE.search(out_text[:1000]) or _RESP_EXIT_RE.search(out_text[-1000:])
    if m:
        return int(m.group(1))
    return None


def parse_codex_session(path: Path, profile: ProfileConfig) -> SessionRecord:
    """Parse a Codex CLI rollout JSONL or `codex exec --json` stream."""
    if path.name.endswith(".zst"):
        mtime = file_mtime(path)
        sid = safe_session_id(path.name.replace(".jsonl.zst", ""), path.stem)
        return SessionRecord(
            session_id=sid,
            canonical_key=f"codex:{sid}",
            harness="codex",
            profile=profile.name,
            source_path=str(path),
            cwd=None,
            started_at=mtime,
            ended_at=mtime,
            timestamp_source="file_mtime" if mtime is not None else "unknown",
            visible_skills_status="unknown",
            read_skills_status="unknown",
            unreadable_reason="compressed_zst_unsupported",
            metadata={"realpath": os.path.realpath(path)},
        )

    session_id = safe_session_id(path.stem, path.stem)
    cwd: str | None = None
    forked_from: str | None = None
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

    seen_user_prompts: set[str] = set()
    completed_cmd_ids: set[str] = set()
    seen_response_call_ids: set[str] = set()
    pending_calls: dict[str, tuple[str, str, dict[str, Any], str | None, float | None]] = {}
    call_order: list[str] = []
    outputs: dict[str, str] = {}
    read_stats = JsonlReadStats()

    def _add_visible(names: list[str]) -> None:
        for n in names:
            if n and n not in visible_skills:
                visible_skills.append(n)

    def _add_read(names: list[str]) -> None:
        for n in names:
            if n and n not in read_skills:
                read_skills.append(n)

    def _record_prompt(role: str, raw_text: str, ts: float | None, event_id: str | None) -> None:
        nonlocal visible_observed, compaction_stripped, catalog_stripped
        cleaned = clean_prompt_text(raw_text)
        if cleaned.catalog_detected:
            visible_observed = True
            _add_visible(cleaned.visible_skills)
        catalog_stripped += cleaned.catalog_blocks_stripped
        if cleaned.is_compaction:
            compaction_stripped += 1
            return
        if not cleaned.text or is_compaction_text(cleaned.text):
            return
        if role == "user":
            norm_key = " ".join(cleaned.text.split())
            if norm_key in seen_user_prompts:
                return
            seen_user_prompts.add(norm_key)
        turns.append(
            Turn(
                index=len(turns),
                role="user" if role == "user" else "assistant",
                text=cleaned.text,
                timestamp=ts,
                event_id=event_id,
            )
        )

    for ev in iter_jsonl_records(path, stats=read_stats):
        ts = parse_timestamp(ev.get("timestamp"))
        if ts is not None:
            started_at = ts if started_at is None else min(started_at, ts)
            ended_at = ts if ended_at is None else max(ended_at, ts)

        kind = ev.get("type")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}

        if kind == "compacted":
            compaction_stripped += 1
            continue

        if kind == "thread.started":
            tid = ev.get("thread_id")
            if isinstance(tid, str) and tid.strip():
                session_id = safe_session_id(tid, session_id)
            continue

        if kind in ("session_meta", "turn_context"):
            if isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
                cwd = payload["cwd"].strip()
            if kind == "session_meta":
                psid = payload.get("id") or payload.get("session_id")
                if isinstance(psid, str) and psid.strip():
                    session_id = safe_session_id(psid, session_id)
                if isinstance(payload.get("forked_from_id"), str) and payload["forked_from_id"].strip():
                    forked_from = payload["forked_from_id"].strip()
                pts = parse_timestamp(payload.get("timestamp"))
                if pts is not None:
                    started_at = pts if started_at is None else min(started_at, pts)
                    ended_at = pts if ended_at is None else max(ended_at, pts)
            continue

        if kind == "item.completed":
            read_observed = True
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            itype = item.get("type")
            cid = str(item.get("call_id") or item.get("id") or f"exec-{len(commands)}")
            if cid in completed_cmd_ids:
                continue
            if itype == "command_execution":
                status = str(item.get("status") or "").lower()
                if status in _INCOMPLETE_STATUSES:
                    continue
                completed_cmd_ids.add(cid)
                cmd = _cmd_to_str(item.get("command"))
                tool_counts["shell"] += 1
                code = item.get("exit_code")
                exit_code = int(code) if isinstance(code, int) and not isinstance(code, bool) else None
                ok = exit_code == 0 if exit_code is not None else None
                if cmd:
                    commands.append(
                        CommandEvent(
                            tool_name="shell",
                            command=cmd[:16384],
                            normalized_command=normalize_command(cmd),
                            exit_code=exit_code,
                            ok=ok,
                            cwd=item.get("cwd") or item.get("workdir") or cwd,
                            timestamp=ts,
                        )
                    )
                    if command_reads_skill(cmd):
                        _add_read(extract_read_skills_from_text(cmd))
            elif itype == "file_change":
                completed_cmd_ids.add(cid)
                tool_counts["apply_patch"] += 1
            elif itype == "mcp_tool_call":
                completed_cmd_ids.add(cid)
                tname = str(item.get("name") or "mcp")
                tool_counts[tname] += 1
            elif itype == "agent_message":
                msg_txt = text_from_content(item.get("text") or item.get("content"))
                _record_prompt("assistant", msg_txt, ts, cid)
            continue

        if kind == "event_msg":
            ptype = str(payload.get("type") or "")
            if ptype == "context_compacted":
                compaction_stripped += 1
                continue
            if ptype == "user_message":
                raw = payload.get("message") or payload.get("text") or ""
                if isinstance(raw, str):
                    _record_prompt("user", raw, ts, None)
                continue
            if ptype == "agent_message":
                read_observed = True
                raw = payload.get("message") or payload.get("text") or ""
                if isinstance(raw, str):
                    _record_prompt("assistant", raw, ts, None)
                continue
            if ptype == "item_completed":
                read_observed = True
                item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
                itype = item.get("type")
                cid = str(item.get("call_id") or item.get("id") or f"item-{len(commands)}")
                if cid in completed_cmd_ids:
                    continue
                if itype == "CommandExecution":
                    status = str(item.get("status") or "").lower()
                    if status in _INCOMPLETE_STATUSES:
                        continue
                    completed_cmd_ids.add(cid)
                    cmd = _cmd_to_str(item.get("command"))
                    tool_counts["shell"] += 1
                    code = item.get("exit_code")
                    exit_code = int(code) if isinstance(code, int) and not isinstance(code, bool) else None
                    ok = exit_code == 0 if exit_code is not None else None
                    if cmd:
                        commands.append(
                            CommandEvent(
                                tool_name="shell",
                                command=cmd[:16384],
                                normalized_command=normalize_command(cmd),
                                exit_code=exit_code,
                                ok=ok,
                                cwd=cwd,
                                timestamp=ts,
                            )
                        )
                        if command_reads_skill(cmd):
                            _add_read(extract_read_skills_from_text(cmd))
                elif itype == "FileChange":
                    completed_cmd_ids.add(cid)
                    tool_counts["apply_patch"] += 1
                elif itype == "McpToolCall":
                    completed_cmd_ids.add(cid)
                    tool_counts[str(item.get("name") or "mcp")] += 1
            continue

        if kind == "response_item":
            ptype = str(payload.get("type") or "")
            if ptype == "message":
                role = str(payload.get("role") or "")
                raw = text_from_content(payload.get("content"))
                if role in ("developer", "system"):
                    cleaned = clean_prompt_text(raw)
                    if cleaned.catalog_detected:
                        visible_observed = True
                        _add_visible(cleaned.visible_skills)
                    catalog_stripped += cleaned.catalog_blocks_stripped
                elif role in ("user", "assistant"):
                    if role == "assistant":
                        read_observed = True
                    _record_prompt(role, raw, ts, payload.get("id"))
            elif ptype == "agent_message":
                read_observed = True
                raw = text_from_content(payload.get("content") or payload.get("text"))
                _record_prompt("assistant", raw, ts, payload.get("id"))
            elif ptype in ("function_call", "custom_tool_call"):
                read_observed = True
                cid = str(payload.get("call_id") or payload.get("id") or f"call-{len(call_order)}")
                if cid in seen_response_call_ids:
                    continue
                seen_response_call_ids.add(cid)
                name = str(payload.get("name") or "unknown")
                tool_counts[name] += 1
                raw_args = payload.get("arguments") if ptype == "function_call" else payload.get("input")
                if ptype == "custom_tool_call" and name.lower() == "exec":
                    # Code-mode JS wrappers emit underlying CommandExecution events via item_completed;
                    # inspect only for direct SKILL.md references and never record as a shell command.
                    if isinstance(raw_args, str) and "SKILL.md" in raw_args:
                        _add_read(extract_read_skills_from_text(raw_args))
                    continue
                args: dict[str, Any] = {}
                if isinstance(raw_args, dict):
                    args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        if isinstance(parsed, dict):
                            args = parsed
                    except ValueError:
                        args = {"input": raw_args}
                pending_calls[cid] = (ptype, name, args, cwd, ts)
                call_order.append(cid)
            elif ptype in ("function_call_output", "custom_tool_call_output"):
                cid = str(payload.get("call_id") or payload.get("id") or "")
                if cid:
                    outputs[cid] = text_from_content(payload.get("output"))

    # Emit completed fallback shell calls from response_item only when not already accounted
    # for by authoritative item_completed / item.completed records.
    for cid in call_order:
        if cid in completed_cmd_ids:
            continue
        _, name, args, call_cwd, cts = pending_calls[cid]
        lname = name.lower()
        if lname in _SHELL_CALL_NAMES:
            if cid not in outputs:
                continue
            cmd = _cmd_to_str(args.get("command") or args.get("cmd") or args.get("input") or "")
            if cmd:
                out_text = outputs[cid]
                code = _parse_exit_code(out_text)
                ok = code == 0 if code is not None else None
                commands.append(
                    CommandEvent(
                        tool_name=name,
                        command=cmd[:16384],
                        normalized_command=normalize_command(cmd),
                        exit_code=code,
                        ok=ok,
                        cwd=args.get("workdir") or args.get("cwd") or call_cwd,
                        timestamp=cts,
                    )
                )
                if command_reads_skill(cmd):
                    _add_read(extract_read_skills_from_text(cmd))
        elif lname in _READ_CALL_NAMES:
            for key in ("path", "file_path", "target_file", "TargetFile"):
                val = args.get(key)
                if isinstance(val, str):
                    _add_read(extract_read_skills_from_text(val))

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
    if forked_from:
        meta["forked_from_id"] = forked_from
    if read_stats.oversized_lines_skipped:
        meta["oversized_lines_skipped"] = read_stats.oversized_lines_skipped

    return SessionRecord(
        session_id=session_id,
        canonical_key=f"codex:{session_id}",
        harness="codex",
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
