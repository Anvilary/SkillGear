"""Deduplicate exact session aliases and resumed/forked conversation prefixes."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .models import SessionRecord, Turn


@dataclass(frozen=True)
class DedupeStats:
    """Aggregate counts from session deduplication."""

    duplicate_sessions_skipped: int
    resumed_sessions_deduped: int


def _turn_fingerprint(turn: Turn) -> str:
    normalized = " ".join(turn.text.lower().split())
    payload = f"{turn.role}:{normalized}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def _user_fingerprints(session: SessionRecord) -> list[str]:
    return [_turn_fingerprint(t) for t in session.turns if t.role == "user"]


def _session_richness(session: SessionRecord) -> tuple[int, int, int, float]:
    return (
        len([t for t in session.turns if t.role == "user"]),
        len(session.commands),
        len(session.turns),
        session.ended_at or session.started_at or 0.0,
    )


def _turns_match_origin(parent: SessionRecord, child: SessionRecord) -> bool:
    """Check whether turn 0 carries copied origin identity (non-numeric UUID or exact timestamp)."""
    p_users = [t for t in parent.turns if t.role == "user"]
    c_users = [t for t in child.turns if t.role == "user"]
    if not p_users or not c_users:
        return False
    p0, c0 = p_users[0], c_users[0]
    if p0.timestamp is not None and c0.timestamp is not None:
        if abs(p0.timestamp - c0.timestamp) < 1e-3:
            return True
        # Distinct non-matching turn-0 timestamps prove separate runs unless explicitly linked.
        return False
    if p0.event_id and c0.event_id and not p0.event_id.isdigit() and p0.event_id == c0.event_id:
        return True
    return False


def _is_plausible_resume_prefix(parent: SessionRecord, child: SessionRecord, prefix_len: int) -> bool:
    """Require origin-turn linkage rather than colliding on reused template prompts in same cwd."""
    if parent.harness == "antigravity-cli":
        # Antigravity resumes within the same brain/<conv_id>; distinct conv_ids are separate runs
        # unless they share exact turn-0 timestamp or event ID (e.g., copied transcript).
        return _turns_match_origin(parent, child)

    if _turns_match_origin(parent, child):
        return True

    if prefix_len >= 2:
        p_users = [t for t in parent.turns if t.role == "user"]
        c_users = [t for t in child.turns if t.role == "user"]
        # If both carry distinct turn-0 timestamps, they are independent runs of a repeated script.
        if p_users and c_users and p_users[0].timestamp is not None and c_users[0].timestamp is not None:
            return False
        return True

    return False


def _explicit_parent_ids(session: SessionRecord) -> list[str]:
    out: list[str] = []
    fork_id = session.metadata.get("forked_from_id")
    if isinstance(fork_id, str) and fork_id.strip():
        out.append(fork_id.strip())
    derived = session.metadata.get("derived_from")
    if isinstance(derived, list):
        for item in derived:
            if isinstance(item, str) and item.strip() and item.strip() not in out:
                out.append(item.strip())
    return out


def _trim_resumed_prefix(
    session: SessionRecord,
    prefix_user_count: int,
    parent_session: SessionRecord,
) -> None:
    """Keep only delta turns and delta commands beyond a resumed prefix."""
    user_seen = 0
    cut_turn_idx = len(session.turns)
    cut_ts: float | None = None

    for idx, turn in enumerate(session.turns):
        if turn.role == "user":
            if user_seen == prefix_user_count:
                cut_turn_idx = idx
                cut_ts = turn.timestamp
                break
            user_seen += 1

    if cut_turn_idx >= len(session.turns):
        session.is_duplicate = True
        session.resumed_from = parent_session.session_id
        session.deduped_turns = prefix_user_count
        return

    session.resumed_from = parent_session.session_id
    session.deduped_turns = prefix_user_count
    session.turns = [
        Turn(
            index=new_i,
            role=t.role,
            text=t.text,
            timestamp=t.timestamp,
            event_id=t.event_id,
        )
        for new_i, t in enumerate(session.turns[cut_turn_idx:])
    ]

    if cut_ts is not None:
        session.commands = [
            c for c in session.commands if c.timestamp is None or c.timestamp >= cut_ts
        ]
    elif len(parent_session.commands) > 0 and len(session.commands) >= len(parent_session.commands):
        p_cmds = [c.normalized_command for c in parent_session.commands]
        s_cmds = [c.normalized_command for c in session.commands]
        if s_cmds[: len(p_cmds)] == p_cmds:
            session.commands = session.commands[len(p_cmds) :]


def deduplicate_sessions(sessions: list[SessionRecord]) -> tuple[list[SessionRecord], DedupeStats]:
    """Deduplicate identical files, same-ID aliases, and resumed/forked turn prefixes.

    Returns `(processed_sessions, stats)` where skipped sessions have `is_duplicate=True`
    and resumed continuations have their shared prefix trimmed so signals and commands are
    counted once.
    """
    # 1. Deduplicate identical realpaths (symlinks / duplicate profile mounts).
    by_realpath: dict[str, SessionRecord] = {}
    for sess in sessions:
        rp = str(sess.metadata.get("realpath") or os.path.realpath(sess.source_path))
        existing = by_realpath.get(rp)
        if existing is None:
            by_realpath[rp] = sess
        else:
            if _session_richness(sess) > _session_richness(existing):
                existing.is_duplicate = True
                by_realpath[rp] = sess
            else:
                sess.is_duplicate = True

    # 2. Deduplicate identical (harness, session_id) keeping the richest record.
    by_canonical: dict[str, SessionRecord] = {}
    for sess in sessions:
        if sess.is_duplicate:
            continue
        existing = by_canonical.get(sess.canonical_key)
        if existing is None:
            by_canonical[sess.canonical_key] = sess
        else:
            if _session_richness(sess) > _session_richness(existing):
                existing.is_duplicate = True
                by_canonical[sess.canonical_key] = sess
            else:
                sess.is_duplicate = True

    # 3. Sort remaining unique-ID sessions chronologically and detect resumed continuations.
    active = [s for s in sessions if not s.is_duplicate]
    active.sort(
        key=lambda s: (
            s.started_at if s.started_at is not None else float("inf"),
            len(_user_fingerprints(s)),
            s.session_id,
        )
    )

    by_id = {s.session_id: s for s in active}
    reverse_continued: dict[str, list[SessionRecord]] = {}
    for s in active:
        cont = s.metadata.get("continued_in")
        if isinstance(cont, list):
            for child_id in cont:
                if isinstance(child_id, str):
                    reverse_continued.setdefault(child_id, []).append(s)

    user_fps_map: dict[str, list[str]] = {s.canonical_key: _user_fingerprints(s) for s in active}
    resumed_count = 0

    for i, sess in enumerate(active):
        if sess.is_duplicate:
            continue
        fps = user_fps_map[sess.canonical_key]
        if not fps:
            continue

        best_parent: SessionRecord | None = None
        best_prefix_len = 0

        explicit_parents: list[SessionRecord] = []
        for pid in _explicit_parent_ids(sess):
            cand = by_id.get(pid)
            if cand is not None and cand is not sess and not cand.is_duplicate:
                explicit_parents.append(cand)
        for cand in reverse_continued.get(sess.session_id, ()):
            if cand is not sess and not cand.is_duplicate and cand not in explicit_parents:
                explicit_parents.append(cand)

        for parent in explicit_parents:
            p_fps = user_fps_map[parent.canonical_key]
            if p_fps and len(p_fps) <= len(fps) and fps[: len(p_fps)] == p_fps:
                if len(p_fps) > best_prefix_len:
                    best_parent = parent
                    best_prefix_len = len(p_fps)

        if best_parent is None:
            for prev in active[:i]:
                if prev.is_duplicate or prev.harness != sess.harness:
                    continue
                p_fps = user_fps_map[prev.canonical_key]
                if not p_fps or len(p_fps) > len(fps):
                    continue
                if (
                    fps[: len(p_fps)] == p_fps
                    and len(p_fps) > best_prefix_len
                    and _is_plausible_resume_prefix(prev, sess, len(p_fps))
                ):
                    best_parent = prev
                    best_prefix_len = len(p_fps)

        if best_parent is not None and best_prefix_len > 0:
            _trim_resumed_prefix(sess, best_prefix_len, best_parent)
            if not sess.is_duplicate:
                resumed_count += 1

    duplicate_skipped = sum(1 for s in sessions if s.is_duplicate)
    return sessions, DedupeStats(
        duplicate_sessions_skipped=duplicate_skipped,
        resumed_sessions_deduped=resumed_count,
    )
