"""Incremental local SQLite cache for parsed `SessionRecord` objects."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .models import CommandEvent, ProfileConfig, SessionRecord, Turn

PARSER_SCHEMA_VERSION = 5


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _subagent_fingerprint(session_path: Path, harness: str) -> str:
    if harness != "claude":
        return ""
    sub_dir = session_path.with_suffix("") / "subagents"
    if not sub_dir.is_dir():
        return ""
    parts: list[str] = []
    try:
        for entry in sorted(sub_dir.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.suffix == ".jsonl":
                st = entry.stat()
                parts.append(f"{entry.name}:{st.st_mtime_ns}:{st.st_size}")
    except OSError:
        return "err"
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16] if parts else ""


def file_fingerprint(session_path: Path, profile: ProfileConfig) -> tuple[str, int, int, str] | None:
    """Return `(realpath, mtime_ns, size, subagent_fp)` or None if stat fails."""
    try:
        real = os.path.realpath(session_path)
        st = os.stat(real)
        sub_fp = _subagent_fingerprint(session_path, profile.kind)
        return real, st.st_mtime_ns, st.st_size, sub_fp
    except OSError:
        return None


def _session_to_json(rec: SessionRecord) -> str:
    return json.dumps(rec.to_dict(), ensure_ascii=False)


def _session_from_json(payload: str) -> SessionRecord:
    raw: dict[str, Any] = json.loads(payload)
    turns = [
        Turn(
            index=int(t["index"]),
            role=t["role"],
            text=str(t["text"]),
            timestamp=t.get("timestamp"),
            event_id=t.get("event_id"),
        )
        for t in (raw.get("turns") or [])
    ]
    commands = [
        CommandEvent(
            tool_name=str(c["tool_name"]),
            command=str(c["command"]),
            normalized_command=str(c["normalized_command"]),
            exit_code=c.get("exit_code"),
            ok=c.get("ok"),
            cwd=c.get("cwd"),
            timestamp=c.get("timestamp"),
        )
        for c in (raw.get("commands") or [])
    ]
    return SessionRecord(
        session_id=str(raw["session_id"]),
        canonical_key=str(raw["canonical_key"]),
        harness=raw["harness"],
        profile=str(raw["profile"]),
        source_path=str(raw["source_path"]),
        cwd=raw.get("cwd"),
        started_at=raw.get("started_at"),
        ended_at=raw.get("ended_at"),
        timestamp_source=raw.get("timestamp_source", "unknown"),
        turns=turns,
        commands=commands,
        tool_counts=dict(raw.get("tool_counts") or {}),
        visible_skills=list(raw.get("visible_skills") or []),
        visible_skills_status=raw.get("visible_skills_status", "unknown"),
        read_skills=list(raw.get("read_skills") or []),
        read_skills_status=raw.get("read_skills_status", "unknown"),
        compaction_events_stripped=int(raw.get("compaction_events_stripped") or 0),
        catalog_blocks_stripped=int(raw.get("catalog_blocks_stripped") or 0),
        subagent_files_merged=int(raw.get("subagent_files_merged") or 0),
        resumed_from=None,
        deduped_turns=0,
        is_duplicate=False,
        unreadable_reason=raw.get("unreadable_reason"),
        metadata=dict(raw.get("metadata") or {}),
    )


class SessionCache:
    """SQLite-backed cache of parsed pre-dedupe `SessionRecord` entries."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        _ensure_private_dir(self.cache_dir)
        self.db_path = self.cache_dir / "sessions.sqlite"
        self._conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_cache (
                cache_key TEXT PRIMARY KEY,
                realpath TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                size INTEGER NOT NULL,
                subagent_fp TEXT NOT NULL,
                schema_version INTEGER NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SessionCache:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @staticmethod
    def _key(realpath: str, profile_name: str) -> str:
        return f"{profile_name}::{realpath}"

    def get(
        self,
        session_path: Path,
        profile: ProfileConfig,
        *,
        schema_version: int = PARSER_SCHEMA_VERSION,
    ) -> SessionRecord | None:
        fp = file_fingerprint(session_path, profile)
        if fp is None:
            return None
        real, mtime_ns, size, sub_fp = fp
        row = self._conn.execute(
            """
            SELECT payload FROM session_cache
            WHERE cache_key = ?
              AND mtime_ns = ?
              AND size = ?
              AND subagent_fp = ?
              AND schema_version = ?
            """,
            (self._key(real, profile.name), mtime_ns, size, sub_fp, schema_version),
        ).fetchone()
        if not row:
            return None
        try:
            rec = _session_from_json(row[0])
            rec.source_path = str(session_path)
            return rec
        except (ValueError, KeyError, TypeError):
            return None

    def put(
        self,
        session_path: Path,
        profile: ProfileConfig,
        record: SessionRecord,
        *,
        schema_version: int = PARSER_SCHEMA_VERSION,
    ) -> None:
        fp = file_fingerprint(session_path, profile)
        if fp is None:
            return
        real, mtime_ns, size, sub_fp = fp
        self._conn.execute(
            """
            INSERT OR REPLACE INTO session_cache (
                cache_key, realpath, profile_name, mtime_ns, size, subagent_fp, schema_version, payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self._key(real, profile.name),
                real,
                profile.name,
                mtime_ns,
                size,
                sub_fp,
                schema_version,
                _session_to_json(record),
            ),
        )

    def commit(self) -> None:
        self._conn.commit()
