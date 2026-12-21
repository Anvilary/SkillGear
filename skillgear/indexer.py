"""Local deterministic session indexer, skill-usage telemetry, and post-creation baselining."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._text import jaccard_similarity, stemmed_tokens
from .cache import SessionCache
from .dedupe import deduplicate_sessions
from .inventory import build_inventory
from .models import (
    IndexSummary,
    Inventory,
    SessionRecord,
    SignalMatch,
    SkillBaseline,
    SkillGearConfig,
)
from .noise import compile_harness_patterns, strip_harness_injected_text
from .parsers import discover_profile_logs, parse_profile_session
from .redact import Redactor
from .signals import (
    extract_session_signals,
    format_date,
    is_recurring_template_candidate,
    normalize_template_fingerprint,
)


@dataclass
class IndexReport:
    """Complete local index output along with sanitized summaries for model handoff."""

    summary: IndexSummary
    inventory: Inventory
    sessions: list[SessionRecord]
    sanitized_sessions: list[dict[str, Any]]
    signals: list[SignalMatch]
    skill_baselines: dict[str, SkillBaseline]

    def build_model_bundle(self, redactor: Redactor) -> dict[str, Any]:
        """Construct and verify a redaction-safe payload suitable for downstream model synthesis."""
        bundle = {
            "summary": self.summary.to_dict(),
            "existing_skills": [
                {
                    "name": s.name,
                    "description": s.description,
                    "harness": s.harness,
                    "scope": s.scope,
                    "created_at": format_date(s.created_at),
                }
                for s in self.inventory.skills
            ],
            "standing_rules": [
                {
                    "source_kind": r.source_kind,
                    "harness": r.harness,
                    "sanitized_path": r.sanitized_path,
                    "rules": list(r.rules),
                }
                for r in self.inventory.rules
            ],
            "skill_baselines": {k: v.to_dict() for k, v in self.skill_baselines.items()},
            "sessions": self.sanitized_sessions,
            "signals": [sig.to_dict() for sig in self.signals],
        }
        return redactor.sanitize_for_model(bundle)

    def to_sanitized_dict(self, redactor: Redactor) -> dict[str, Any]:
        """Alias returning a redaction-verified JSON-serializable report."""
        return self.build_model_bundle(redactor)


def _sanitized_session_ref(session: SessionRecord) -> str:
    digest = hashlib.sha256(f"{session.harness}:{session.session_id}".encode("utf-8")).hexdigest()[:10]
    return f"{session.harness}-{digest}"


def _sanitize_session(
    session: SessionRecord,
    redactor: Redactor,
    compiled_patterns=None,
) -> dict[str, Any]:
    first_prompt = ""
    user_turns = session.user_turns()
    for ut in user_turns:
        cleaned, _ = strip_harness_injected_text(ut.text, session.harness, compiled_patterns)
        if cleaned:
            first_prompt = redactor.redact_text(cleaned[:180]).text
            break

    cmd_hist = Counter(redactor.redact_text(c.normalized_command).text for c in session.commands if c.normalized_command)
    return {
        "session_ref": _sanitized_session_ref(session),
        "harness": session.harness,
        "profile": session.profile,
        "date": format_date(session.started_at),
        "started_at": session.started_at,
        "timestamp_source": session.timestamp_source,
        "cwd": redactor.redact_path(session.cwd) if session.cwd else None,
        "user_turn_count": len(user_turns),
        "first_user_prompt": first_prompt,
        "tool_counts": dict(session.tool_counts),
        "top_commands": dict(cmd_hist.most_common(12)),
        "visible_skills": list(session.visible_skills),
        "visible_skills_status": session.visible_skills_status,
        "read_skills": list(session.read_skills),
        "read_skills_status": session.read_skills_status,
        "compaction_events_stripped": session.compaction_events_stripped,
        "catalog_blocks_stripped": session.catalog_blocks_stripped,
        "subagent_files_merged": session.subagent_files_merged,
        "resumed_from": _sanitized_session_ref(
            SessionRecord(
                session_id=session.resumed_from,
                canonical_key="",
                harness=session.harness,
                profile=session.profile,
                source_path="",
                cwd=None,
                started_at=None,
                ended_at=None,
            )
        )
        if session.resumed_from
        else None,
        "deduped_turns": session.deduped_turns,
    }


def _aggregate_evidence_status(observed_count: int, unknown_count: int) -> str:
    if observed_count == 0:
        return "unknown"
    if unknown_count == 0:
        return "observed"
    return "partial"


RELEVANT_SESSION_MATCH_RULE = (
    "Estimated post-creation non-excluded sessions whose user turns or cwd context mention the "
    "skill name, share >=2 distinct stemmed name/description tokens, or read the skill."
)


def _signal_matches_skill(signal: SignalMatch, skill_name: str, skill_keywords: set[str]) -> bool:
    haystack = f"{signal.title} {signal.excerpt} {signal.command or ''}".lower()
    if skill_name.lower() in haystack:
        return True
    if not skill_keywords:
        return False
    sig_tokens = stemmed_tokens(haystack)
    overlap = len(skill_keywords & sig_tokens)
    return overlap >= 2


def _session_relevance_context(sess: SessionRecord) -> tuple[set[str], str]:
    turn_text = " ".join(t.text[:400] for t in sess.user_turns()[:6])
    cwd_tail = " ".join(Path(sess.cwd).parts[-3:]) if sess.cwd else ""
    combined = f"{turn_text} {cwd_tail}".strip()
    return stemmed_tokens(combined), combined.lower()


def compute_skill_baselines(
    sessions: list[SessionRecord],
    inventory: Inventory,
    signals: list[SignalMatch],
) -> dict[str, SkillBaseline]:
    """Baseline each existing skill strictly against sessions after it existed."""
    skill_keywords: dict[str, set[str]] = {}
    skill_desc_keywords: dict[str, set[str]] = {}
    hub_skill_names: set[str] = set()
    for sk in sorted(inventory.skills, key=lambda s: (not s.is_hub_skill, s.scope != "hub", s.name)):
        kws = skill_keywords.setdefault(sk.name, set())
        kws.update(sk.keywords)
        if sk.name not in skill_desc_keywords:
            d_kws = (
                set(sk.description_keywords)
                if sk.description_keywords
                else stemmed_tokens(f"{sk.name.replace('-', ' ')} {sk.description}")
            )
            skill_desc_keywords[sk.name] = d_kws
        if sk.is_hub_skill or sk.scope == "hub":
            hub_skill_names.add(sk.name)

    excluded_by_skill: dict[str, set[str]] = {}
    for target_harness, ex_list in (inventory.target_exclusions or {}).items():
        for sk_name in ex_list:
            excluded_by_skill.setdefault(sk_name, set()).add(target_harness)

    corrections_by_session: dict[tuple[str, str], list[SignalMatch]] = {}
    for sig in signals:
        if sig.signal_type == "correction":
            corrections_by_session.setdefault((sig.harness, sig.session_id), []).append(sig)

    baselines: dict[str, SkillBaseline] = {}
    active_sessions = [s for s in sessions if not s.is_duplicate and not s.unreadable_reason]
    session_ctx_cache = {id(sess): _session_relevance_context(sess) for sess in active_sessions}

    for skill_name in sorted({s.name for s in inventory.skills}):
        created_at = inventory.earliest_skill_created_at.get(skill_name)
        created_src = inventory.skill_created_at_source.get(skill_name, "unknown")
        kws = skill_keywords.get(skill_name, set())
        desc_kws = skill_desc_keywords.get(skill_name, kws)
        excluded_harnesses = sorted(excluded_by_skill.get(skill_name, ()))
        excluded_set = set(excluded_harnesses)

        # If creation timestamp came only from heuristic filesystem mtime, clamp down to the
        # earliest transcript session that already observed or read this skill.
        if created_at is not None and created_src in ("mtime", "hub:mtime"):
            observed_times = [
                sess.started_at
                for sess in active_sessions
                if sess.started_at is not None
                and sess.timestamp_source != "unknown"
                and (
                    (sess.visible_skills_status == "observed" and skill_name in sess.visible_skills)
                    or (sess.read_skills_status == "observed" and skill_name in sess.read_skills)
                )
            ]
            if observed_times:
                earliest_obs = min(observed_times)
                if earliest_obs < created_at:
                    created_at = earliest_obs
                    created_src = f"{created_src}+observed_floor"

        eligible = 0
        manifest_excluded = 0
        non_excluded_eligible = 0
        pre_excluded = 0
        unknown_ts_excluded = 0
        vis_obs = 0
        vis_unk = 0
        vis_cnt = 0
        read_obs = 0
        read_unk = 0
        read_cnt = 0
        vis_and_read = 0
        vis_unread = 0
        corr_before = 0
        corr_after = 0
        rel_sessions = 0
        rel_read_obs = 0
        rel_read_cnt = 0
        by_harness: dict[str, dict[str, Any]] = {}
        skill_lower = skill_name.lower()

        for sess in active_sessions:
            sess_corrs = corrections_by_session.get((sess.harness, sess.session_id), [])
            matching_corrs = sum(
                1 for c in sess_corrs if _signal_matches_skill(c, skill_name, kws)
            )

            if created_at is None or sess.started_at is None or sess.timestamp_source == "unknown":
                unknown_ts_excluded += 1
                continue

            if sess.started_at < created_at:
                pre_excluded += 1
                corr_before += matching_corrs
                continue

            eligible += 1
            corr_after += matching_corrs
            is_manifest_excluded = sess.harness in excluded_set
            hb = by_harness.setdefault(
                sess.harness,
                {
                    "eligible": 0,
                    "vis_obs": 0,
                    "vis_unk": 0,
                    "vis_cnt": 0,
                    "read_obs": 0,
                    "read_unk": 0,
                    "read_cnt": 0,
                    "excluded_by_manifest": False,
                },
            )
            hb["eligible"] += 1
            if is_manifest_excluded:
                manifest_excluded += 1
                hb["excluded_by_manifest"] = True
                continue

            non_excluded_eligible += 1

            is_visible: bool | None = None
            if sess.visible_skills_status == "observed":
                vis_obs += 1
                hb["vis_obs"] += 1
                is_visible = skill_name in sess.visible_skills
                if is_visible:
                    vis_cnt += 1
                    hb["vis_cnt"] += 1
            else:
                vis_unk += 1
                hb["vis_unk"] += 1

            is_read: bool | None = None
            if sess.read_skills_status == "observed":
                read_obs += 1
                hb["read_obs"] += 1
                is_read = skill_name in sess.read_skills
                if is_read:
                    read_cnt += 1
                    hb["read_cnt"] += 1
            else:
                read_unk += 1
                hb["read_unk"] += 1

            if is_visible is True and is_read is True:
                vis_and_read += 1
            elif is_visible is True and is_read is False:
                vis_unread += 1

            ctx_tokens, ctx_lower = session_ctx_cache[id(sess)]
            is_relevant = (
                is_read is True
                or skill_lower in ctx_lower
                or (bool(desc_kws) and len(desc_kws & ctx_tokens) >= 2)
            )
            if is_relevant:
                rel_sessions += 1
                if sess.read_skills_status == "observed":
                    rel_read_obs += 1
                    if is_read is True:
                        rel_read_cnt += 1

        harness_telemetry: dict[str, dict[str, Any]] = {}
        for hname in sorted(by_harness):
            hb = by_harness[hname]
            h_elig = int(hb["eligible"])
            if hb["excluded_by_manifest"]:
                harness_telemetry[hname] = {
                    "eligible_sessions": h_elig,
                    "excluded_by_manifest": True,
                    "visible_count": 0,
                    "visibility_observed": 0,
                    "visibility_unknown": 0,
                    "visibility_unknown_share": None,
                    "read_count": 0,
                    "read_observed": 0,
                    "read_unknown": 0,
                    "read_unknown_share": None,
                }
            else:
                harness_telemetry[hname] = {
                    "eligible_sessions": h_elig,
                    "excluded_by_manifest": False,
                    "visible_count": int(hb["vis_cnt"]),
                    "visibility_observed": int(hb["vis_obs"]),
                    "visibility_unknown": int(hb["vis_unk"]),
                    "visibility_unknown_share": round(int(hb["vis_unk"]) / h_elig, 3) if h_elig > 0 else 0.0,
                    "read_count": int(hb["read_cnt"]),
                    "read_observed": int(hb["read_obs"]),
                    "read_unknown": int(hb["read_unk"]),
                    "read_unknown_share": round(int(hb["read_unk"]) / h_elig, 3) if h_elig > 0 else 0.0,
                }

        all_excluded = eligible > 0 and non_excluded_eligible == 0
        baselines[skill_name] = SkillBaseline(
            skill_name=skill_name,
            created_at=created_at,
            created_at_source=created_src,
            eligible_sessions_after_creation=eligible,
            pre_existence_sessions_excluded=pre_excluded,
            unknown_timestamp_sessions_excluded=unknown_ts_excluded,
            visibility_observed_sessions=vis_obs,
            visibility_unknown_sessions=vis_unk,
            visible_count=vis_cnt,
            read_observed_sessions=read_obs,
            read_unknown_sessions=read_unk,
            read_count=read_cnt,
            visible_and_read_count=vis_and_read,
            visible_but_unread_count=vis_unread,
            corrections_before_skill=corr_before,
            corrections_after_skill=corr_after,
            visibility_evidence_status="excluded" if all_excluded else _aggregate_evidence_status(vis_obs, vis_unk),
            read_evidence_status="excluded" if all_excluded else _aggregate_evidence_status(read_obs, read_unk),
            is_hub_skill=skill_name in hub_skill_names,
            never_read_since_creation=(non_excluded_eligible > 0 and read_cnt == 0),
            harness_telemetry=harness_telemetry,
            relevant_sessions_estimate=rel_sessions,
            relevant_read_observed_sessions=rel_read_obs,
            relevant_read_count=rel_read_cnt,
            relevant_matching_rule=RELEVANT_SESSION_MATCH_RULE,
            excluded_harnesses=excluded_harnesses,
            manifest_excluded_sessions=manifest_excluded,
            non_excluded_eligible_sessions=non_excluded_eligible,
        )

    return baselines


def build_health_rows(
    baselines: dict[str, SkillBaseline],
    *,
    hub_only: bool = False,
) -> list[dict[str, Any]]:
    """Build per-skill health report dictionaries preserving unknown denominators honestly."""
    rows: list[dict[str, Any]] = []
    for b in sorted(
        baselines.values(),
        key=lambda x: (not x.is_hub_skill, -x.eligible_sessions_after_creation, -x.read_count, x.skill_name),
    ):
        if hub_only and not b.is_hub_skill:
            continue
        vis_rate = (
            round(b.visible_count / b.visibility_observed_sessions, 3)
            if b.visibility_observed_sessions > 0
            else None
        )
        read_rate = (
            round(b.read_count / b.read_observed_sessions, 3)
            if b.read_observed_sessions > 0
            else None
        )
        rel_read_rate = (
            round(b.relevant_read_count / b.relevant_read_observed_sessions, 3)
            if b.relevant_read_observed_sessions > 0
            else None
        )
        if b.eligible_sessions_after_creation > 0 and b.non_excluded_eligible_sessions == 0:
            never_read_note = ""
        elif b.non_excluded_eligible_sessions > 0 and b.read_count == 0:
            never_read_note = (
                "NEVER READ (0 observed reads)"
                if b.read_observed_sessions > 0
                else "NEVER READ (read telemetry unknown)"
            )
        else:
            never_read_note = ""
        rows.append(
            {
                "skill_name": b.skill_name,
                "is_hub_skill": b.is_hub_skill,
                "created_at": format_date(b.created_at),
                "created_at_source": b.created_at_source,
                "eligible_sessions": b.eligible_sessions_after_creation,
                "manifest_excluded_sessions": b.manifest_excluded_sessions,
                "non_excluded_eligible_sessions": b.non_excluded_eligible_sessions,
                "pre_existence_excluded": b.pre_existence_sessions_excluded,
                "unknown_timestamp_excluded": b.unknown_timestamp_sessions_excluded,
                "visible_count": b.visible_count,
                "visibility_observed": b.visibility_observed_sessions,
                "visibility_unknown": b.visibility_unknown_sessions,
                "visible_rate": vis_rate,
                "visibility_status": b.visibility_evidence_status,
                "read_count": b.read_count,
                "read_observed": b.read_observed_sessions,
                "read_unknown": b.read_unknown_sessions,
                "read_rate": read_rate,
                "all_sessions_read_rate": read_rate,
                "relevant_sessions_estimate": b.relevant_sessions_estimate,
                "relevant_read_observed": b.relevant_read_observed_sessions,
                "relevant_read_count": b.relevant_read_count,
                "relevant_read_rate_estimate": rel_read_rate,
                "relevant_matching_rule": b.relevant_matching_rule or RELEVANT_SESSION_MATCH_RULE,
                "excluded_harnesses": list(b.excluded_harnesses),
                "read_status": b.read_evidence_status,
                "never_read_since_creation": b.never_read_since_creation,
                "never_read_note": never_read_note,
                "visible_but_unread": b.visible_but_unread_count,
                "corrections_before": b.corrections_before_skill,
                "corrections_after": b.corrections_after_skill,
                "harness_telemetry": dict(b.harness_telemetry),
            }
        )
    return rows


def _format_harness_unknown_summary(harness_telemetry: dict[str, dict[str, Any]]) -> str:
    if not harness_telemetry:
        return "none"
    parts: list[str] = []
    for hname in sorted(harness_telemetry):
        ht = harness_telemetry[hname]
        elig = int(ht.get("eligible_sessions", 0))
        if ht.get("excluded_by_manifest"):
            parts.append(f"{hname}(n={elig}, excluded: N/A)")
            continue
        v_share = float(ht.get("visibility_unknown_share") or 0.0)
        r_share = float(ht.get("read_unknown_share") or 0.0)
        parts.append(f"{hname}(n={elig}, vis_unk={v_share:.0%}, read_unk={r_share:.0%})")
    return "; ".join(parts)


def _format_health_display_cells(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    excluded = row.get("excluded_harnesses") or []
    excl_sessions = int(row.get("manifest_excluded_sessions", 0))
    non_excl_sessions = int(row.get("non_excluded_eligible_sessions", row.get("eligible_sessions", 0)))

    if row["visible_rate"] is not None:
        vis_str = f"{row['visible_count']}/{row['visibility_observed']} ({row['visible_rate']:.1%})"
    elif excl_sessions > 0:
        vis_str = (
            f"N/A (excluded; unk={row['visibility_unknown']})"
            if row["visibility_unknown"] > 0
            else "N/A"
        )
    else:
        vis_str = f"unknown (obs=0, unk={row['visibility_unknown']})"

    if row["read_rate"] is not None:
        read_str = f"{row['read_count']}/{row['read_observed']} ({row['read_rate']:.1%})"
    elif excl_sessions > 0 and non_excl_sessions == 0:
        read_str = "N/A"
    else:
        read_str = f"unknown (obs=0, unk={row['read_unknown']})"

    rel_cnt_est = int(row.get("relevant_sessions_estimate", 0))
    if excl_sessions > 0 and non_excl_sessions == 0:
        rel_sess_str = "N/A"
    else:
        rel_sess_str = f"{rel_cnt_est} (est.)"

    rel_obs = int(row.get("relevant_read_observed", 0))
    rel_cnt = int(row.get("relevant_read_count", 0))
    rel_rate = row.get("relevant_read_rate_estimate")
    if rel_rate is not None:
        rel_read_str = f"{rel_cnt}/{rel_obs} ({rel_rate:.1%}, est.)"
    elif excl_sessions > 0 and (non_excl_sessions == 0 or rel_cnt_est == 0):
        rel_read_str = "N/A"
    else:
        rel_read_str = f"unknown (obs=0, rel={rel_cnt_est} est.)"

    if row["eligible_sessions"] == 0:
        marker = "no post-creation sessions"
    elif non_excl_sessions == 0 and excl_sessions > 0:
        marker = f"N/A [excluded: {','.join(excluded)}]"
    else:
        marker = row.get("never_read_note") or "active"
        if excluded:
            marker = f"{marker} [excluded: {','.join(excluded)}]"
    return vis_str, read_str, rel_sess_str, rel_read_str, marker


def render_health_markdown_section(
    rows: list[dict[str, Any]],
    *,
    heading: str = "## Hub Skill Health (Aggregate)",
) -> str:
    """Render an aggregate Markdown table of per-skill visibility, reads, and unknown telemetry share."""
    if not rows:
        return f"{heading}\n\nNo skills inventoried.\n"
    rule = rows[0].get("relevant_matching_rule") or RELEVANT_SESSION_MATCH_RULE
    lines = [
        heading,
        "",
        f"Note: `relevant_sessions (est.)` and `read_relevant (est.)` are estimates. Matching rule: {rule}",
        "",
        "| skill | since | post_sessions | relevant_sessions (est.) | visible | read_all | read_relevant (est.) | never_read_status | unknown_telemetry_share_by_harness |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        vis_str, read_str, rel_sess_str, rel_read_str, marker = _format_health_display_cells(row)
        unk_summary = _format_harness_unknown_summary(row.get("harness_telemetry") or {}).replace("|", "/")
        lines.append(
            f"| {row['skill_name']} | {row['created_at']} ({row['created_at_source']}) | "
            f"{row['eligible_sessions']} | {rel_sess_str} | "
            f"{vis_str} | {read_str} | {rel_read_str} | {marker} | {unk_summary} |"
        )
    return "\n".join(lines) + "\n"


def render_health_report(
    report: IndexReport,
    redactor: Redactor,
    *,
    fmt: str = "text",
    hub_only: bool = False,
) -> str:
    """Render a sanitized per-skill health report as text, Markdown, or JSON."""
    rows = redactor.sanitize_for_model(build_health_rows(report.skill_baselines, hub_only=hub_only))
    if fmt == "json":
        return json.dumps({"relevant_matching_rule": RELEVANT_SESSION_MATCH_RULE, "skills": rows}, indent=2)
    if fmt == "markdown":
        heading = "# SkillGear Hub Skill Health Report" if hub_only else "# SkillGear Health Report"
        return render_health_markdown_section(rows, heading=heading)

    if not rows:
        return "SkillGear Health Report\nNo skills inventoried.\n"

    lines = [
        "SkillGear Health Report",
        f"Estimate rule for relevant_sessions: {RELEVANT_SESSION_MATCH_RULE}",
        "",
    ]
    for row in rows:
        vis_str, read_str, _rel_sess_str, rel_str, _marker = _format_health_display_cells(row)
        hub_tag = " [HUB]" if row.get("is_hub_skill") else ""
        never_tag = f" [{row['never_read_note']}]" if row.get("never_read_note") else ""
        ex_tag = f" [excluded={','.join(row['excluded_harnesses'])}]" if row.get("excluded_harnesses") else ""
        unk_str = _format_harness_unknown_summary(row.get("harness_telemetry") or {})
        lines.append(
            f"- {row['skill_name']}{hub_tag}{never_tag}{ex_tag} [since {row['created_at']} via {row['created_at_source']}]: "
            f"eligible={row['eligible_sessions']} (pre={row['pre_existence_excluded']}), "
            f"relevant_est={row['relevant_sessions_estimate']}, "
            f"visible={vis_str} [{row['visibility_status']}], "
            f"read_all={read_str}, read_relevant_est={rel_str} [{row['read_status']}], "
            f"visible_unread={row['visible_but_unread']}, "
            f"corr={row['corrections_before']}->{row['corrections_after']}, "
            f"harness_unknown={unk_str}"
        )
    return "\n".join(lines)


def _detect_recurring_template_turns(
    active_sessions: list[SessionRecord],
    redactor: Redactor,
    compiled_patterns,
) -> set[tuple[str, str, int]]:
    """Identify long user prompts repeated identically or near-identically across distinct sessions."""
    candidates: list[tuple[str, str, int, str, set[str]]] = []
    by_fp: dict[str, list[tuple[str, str, int]]] = {}

    for sess in active_sessions:
        for turn in sess.user_turns():
            cleaned, _ = strip_harness_injected_text(turn.text, sess.harness, compiled_patterns)
            if not is_recurring_template_candidate(cleaned, turn.index):
                continue
            red_text = redactor.redact_text(cleaned).text
            if not is_recurring_template_candidate(red_text, turn.index):
                continue
            fp = normalize_template_fingerprint(red_text)
            stems = stemmed_tokens(red_text)
            key = (sess.harness, sess.session_id, turn.index)
            by_fp.setdefault(fp, []).append(key)
            if len(stems) >= 8:
                candidates.append((sess.harness, sess.session_id, turn.index, fp, stems))

    recurring: set[tuple[str, str, int]] = set()
    for keys in by_fp.values():
        if len({(k[0], k[1]) for k in keys}) >= 2:
            recurring.update(keys)

    # Secondary fuzzy match on un-matched long prompts sharing >= 0.72 stem Jaccard.
    stem_df: Counter[str] = Counter()
    for _, _, _, _, stems in candidates:
        stem_df.update(stems)
    inv_index: dict[str, list[int]] = {}
    for idx, (_h, _sid, _ti, _fp, stems) in enumerate(candidates):
        if (_h, _sid, _ti) in recurring:
            continue
        rare_anchor_stems = sorted(stems, key=lambda st: (stem_df[st], st))[:4]
        for st in rare_anchor_stems:
            inv_index.setdefault(st, []).append(idx)

    for idx, (h, sid, ti, _fp, stems) in enumerate(candidates):
        key = (h, sid, ti)
        if key in recurring:
            continue
        rare_probe = sorted(stems, key=lambda st: (stem_df[st], st))[:4]
        peer_hits: Counter[int] = Counter()
        for st in rare_probe:
            for peer_idx in inv_index.get(st, ()):
                if peer_idx > idx:
                    peer_hits[peer_idx] += 1
        for peer_idx, shared_rare in peer_hits.items():
            if shared_rare < 2:
                continue
            ph, psid, pti, _pfp, pstems = candidates[peer_idx]
            if (ph, psid) == (h, sid):
                continue
            if jaccard_similarity(stems, pstems) >= 0.72:
                recurring.add(key)
                recurring.add((ph, psid, pti))

    return recurring


def run_index(
    config: SkillGearConfig,
    *,
    redactor: Redactor | None = None,
    min_command_recurrence: int = 2,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
) -> IndexReport:
    """Run deterministic local indexing across all configured enabled profiles."""
    red = redactor or Redactor.from_config(config)
    inventory = build_inventory(config, redactor=red)

    resolved_cache_dir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (config.user_home / ".cache" / "skillgear")
    )
    cache_ctx = SessionCache(resolved_cache_dir) if use_cache else nullcontext(None)

    raw_sessions: list[SessionRecord] = []
    total_files = 0
    with cache_ctx as cache:
        for profile in config.profiles:
            if not profile.enabled:
                continue
            paths = discover_profile_logs(profile)
            total_files += len(paths)
            for path in paths:
                cached = cache.get(path, profile) if cache is not None else None
                if cached is not None:
                    raw_sessions.append(cached)
                    continue
                parsed = parse_profile_session(path, profile)
                if cache is not None:
                    cache.put(path, profile, parsed)
                raw_sessions.append(parsed)
        if cache is not None:
            cache.commit()

    sessions, dedupe_stats = deduplicate_sessions(raw_sessions)

    active_sessions = [s for s in sessions if not s.is_duplicate and not s.unreadable_reason]
    unreadable_count = sum(1 for s in sessions if s.unreadable_reason)

    compiled_patterns = compile_harness_patterns(
        config.harness_injected_patterns or None,
        warnings=config.warnings,
    )
    recurring_template_turns = _detect_recurring_template_turns(
        active_sessions,
        red,
        compiled_patterns,
    )
    injected_signals_removed: Counter[str] = Counter()
    injected_turns_matched: Counter[str] = Counter()
    raw_signals: list[SignalMatch] = []
    for sess in active_sessions:
        raw_signals.extend(
            extract_session_signals(
                sess,
                red,
                compiled_injected_patterns=compiled_patterns,
                injected_signals_removed=injected_signals_removed,
                injected_turns_matched=injected_turns_matched,
                recurring_template_turns=recurring_template_turns,
            )
        )

    # Filter singleton repeated_command noise across sessions before persisting signals.
    cmd_sessions: dict[str, set[tuple[str, str]]] = {}
    for sig in raw_signals:
        if sig.signal_type == "repeated_command" and sig.command:
            cmd_sessions.setdefault(sig.command, set()).add((sig.harness, sig.session_id))

    signals: list[SignalMatch] = [
        sig
        for sig in raw_signals
        if sig.signal_type != "repeated_command"
        or (sig.command is not None and len(cmd_sessions.get(sig.command, ())) >= min_command_recurrence)
    ]

    baselines = compute_skill_baselines(sessions, inventory, signals)
    sanitized_sessions = [_sanitize_session(s, red, compiled_patterns) for s in active_sessions]

    by_harness: Counter[str] = Counter(s.harness for s in active_sessions)
    vis_status: Counter[str] = Counter(s.visible_skills_status for s in active_sessions)
    read_status: Counter[str] = Counter(s.read_skills_status for s in active_sessions)

    summary = IndexSummary(
        total_files_scanned=total_files,
        active_sessions=len(active_sessions),
        duplicate_sessions_skipped=dedupe_stats.duplicate_sessions_skipped,
        resumed_sessions_deduped=dedupe_stats.resumed_sessions_deduped,
        unreadable_files=unreadable_count,
        compaction_events_stripped=sum(s.compaction_events_stripped for s in active_sessions),
        catalog_blocks_stripped=sum(s.catalog_blocks_stripped for s in active_sessions),
        subagent_files_merged=sum(s.subagent_files_merged for s in active_sessions),
        total_corrections=sum(1 for sig in signals if sig.signal_type == "correction"),
        total_hard_requirements=sum(1 for sig in signals if sig.signal_type == "hard_requirement"),
        total_commands=sum(len(s.commands) for s in active_sessions),
        sessions_by_harness=dict(by_harness),
        visibility_status_counts=dict(vis_status),
        read_status_counts=dict(read_status),
        injected_signals_removed_by_pattern=dict(sorted(injected_signals_removed.items())),
        injected_turns_matched_by_pattern=dict(sorted(injected_turns_matched.items())),
        total_prompt_templates=sum(1 for sig in signals if sig.signal_type in ("prompt_template", "handoff")),
    )

    return IndexReport(
        summary=summary,
        inventory=inventory,
        sessions=sessions,
        sanitized_sessions=sanitized_sessions,
        signals=signals,
        skill_baselines=baselines,
    )
