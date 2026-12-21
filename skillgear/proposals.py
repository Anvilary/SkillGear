"""Generate sanitized, overlap-checked Agent Skill proposals with trigger and eval specs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from typing import Any, Iterable, Literal

from ._text import jaccard_similarity, stemmed_tokens
from .indexer import IndexReport, render_health_markdown_section
from .models import (
    EvalSpec,
    EvidenceItem,
    Inventory,
    OverlapAction,
    OverlapAssessment,
    OverlapMatch,
    ProposalTier,
    SignalMatch,
    SkillBaseline,
    SkillProposal,
)
from .redact import Redactor
from .signals import (
    canonical_command_key,
    format_date,
    is_project_or_phase_header,
    is_shell_syntax_only,
    strip_project_headers,
)


def _tokens(text: str) -> set[str]:
    return stemmed_tokens(text)


def _jaccard(a: set[str], b: set[str]) -> float:
    return jaccard_similarity(a, b)


def _sanitized_session_ref(harness: str, session_id: str) -> str:
    digest = hashlib.sha256(f"{harness}:{session_id}".encode("utf-8")).hexdigest()[:10]
    return f"{harness}-{digest}"


def _signal_tokens(signal: SignalMatch) -> set[str]:
    if signal.signal_type == "repeated_command" and signal.command:
        return _tokens(f"{signal.domain} {signal.command}")
    clean_title = strip_project_headers(signal.title)
    clean_excerpt = strip_project_headers(signal.excerpt)
    return _tokens(f"{signal.domain} {clean_title} {clean_excerpt}")


ANCHOR_SIMILARITY_THRESHOLD = 0.45
MAX_TEXT_CLUSTER_SESSIONS = 40
MIXED_CLUSTER_SESSION_THRESHOLD = 25


def _signal_anchor_tokens(signal: SignalMatch) -> set[str]:
    sig_toks = _signal_tokens(signal)
    stripped = sig_toks - {signal.domain}
    return stripped if stripped else sig_toks


def _cluster_signals(
    signals: list[SignalMatch],
    *,
    anchor_threshold: float = ANCHOR_SIMILARITY_THRESHOLD,
    max_text_sessions: int = MAX_TEXT_CLUSTER_SESSIONS,
) -> list[tuple[str, list[SignalMatch]]]:
    """Cluster commands by canonical key and text signals against an immutable anchor."""
    clusters: list[dict[str, object]] = []
    cmd_index: dict[str, dict[str, object]] = {}

    for sig in signals:
        if sig.signal_type == "repeated_command" and sig.command:
            clean_cmd = canonical_command_key(sig.command)
            if not clean_cmd or is_shell_syntax_only(clean_cmd):
                continue
            existing = cmd_index.get(clean_cmd)
            if existing is not None:
                existing["items"].append(sig)  # type: ignore[attr-defined]
            else:
                cl: dict[str, object] = {
                    "key": f"cmd-{re.sub(r'[^a-z0-9]+', '-', clean_cmd.lower()).strip('-')[:40]}",
                    "domain": sig.domain,
                    "command": clean_cmd,
                    "anchor_tokens": _tokens(clean_cmd),
                    "session_keys": {(sig.harness, sig.session_id)},
                    "items": [sig],
                }
                cmd_index[clean_cmd] = cl
                clusters.append(cl)
            continue

        sig_cmp = _signal_anchor_tokens(sig)
        sess_key = (sig.harness, sig.session_id)
        matched_cluster: dict[str, object] | None = None
        best_sim = 0.0

        for cl in clusters:
            if cl["command"] is not None:
                continue
            if cl["domain"] != sig.domain:
                continue
            sess_keys: set[tuple[str, str]] = cl["session_keys"]  # type: ignore[assignment]
            if sess_key not in sess_keys and len(sess_keys) >= max_text_sessions:
                continue
            anchor_toks: set[str] = cl["anchor_tokens"]  # type: ignore[assignment]
            sim = _jaccard(sig_cmp, anchor_toks)
            if sim >= anchor_threshold and sim > best_sim:
                best_sim = sim
                matched_cluster = cl

        if matched_cluster is not None:
            matched_cluster["items"].append(sig)  # type: ignore[attr-defined]
            matched_cluster["session_keys"].add(sess_key)  # type: ignore[attr-defined]
        else:
            key_toks = sorted(sig_cmp)[:4]
            slug_key = f"{sig.domain}-{'-'.join(key_toks)}" if key_toks else sig.candidate_key
            clusters.append(
                {
                    "key": slug_key,
                    "domain": sig.domain,
                    "command": None,
                    "anchor_tokens": set(sig_cmp),
                    "session_keys": {sess_key},
                    "items": [sig],
                }
            )

    return [(str(cl["key"]), list(cl["items"])) for cl in clusters]  # type: ignore[arg-type]


def _cluster_purity_status(group: list[SignalMatch], recurrence: int) -> Literal["cohesive", "mixed"]:
    """Flag oversized or low-cohesion text clusters as mixed."""
    if not group or group[0].signal_type == "repeated_command":
        return "cohesive"
    if recurrence > MIXED_CLUSTER_SESSION_THRESHOLD:
        return "mixed"
    anchor = _signal_anchor_tokens(group[0])
    sims = [_jaccard(anchor, _signal_anchor_tokens(sig)) for sig in group]
    mean_sim = sum(sims) / len(sims)
    if recurrence >= 10 and mean_sim < 0.55:
        return "mixed"
    return "cohesive"


MIN_SKILL_OVERLAP_SCORE = 0.25


def _assess_overlap(
    cand_focus_tokens: set[str],
    candidate_tokens: set[str],
    inventory: Inventory,
    baselines: dict[str, SkillBaseline],
) -> OverlapAssessment:
    matched_skills: list[OverlapMatch] = []
    seen_skills: set[str] = set()
    best_overall_name = ""
    best_overall_score = 0.0
    cand_joined = " ".join(sorted(candidate_tokens))

    # Prioritize canonical Hub skills first so their frontmatter name + description lead.
    ordered_skills = sorted(
        inventory.skills,
        key=lambda s: (not s.is_hub_skill, s.scope != "hub", s.name),
    )
    for sk in ordered_skills:
        if sk.name in seen_skills:
            continue
        seen_skills.add(sk.name)
        sk_tokens = (
            set(sk.description_keywords)
            if sk.description_keywords
            else _tokens(f"{sk.name.replace('-', ' ')} {sk.description}")
        )
        if not sk_tokens:
            continue

        shared_full = candidate_tokens & sk_tokens
        shared_focus = cand_focus_tokens & sk_tokens
        jaccard_full = _jaccard(candidate_tokens, sk_tokens)
        dice_full = (2.0 * len(shared_full)) / (len(candidate_tokens) + len(sk_tokens)) if candidate_tokens else 0.0
        score = round(max(jaccard_full, dice_full), 3)

        name_tokens = _tokens(sk.name.replace("-", " "))
        name_hit = sk.name.lower() in cand_joined or (
            len(name_tokens) >= 2 and name_tokens.issubset(shared_focus)
        )
        if name_hit:
            score = max(score, 0.5)

        if len(shared_focus) >= 2:
            focus_cov = len(shared_focus) / len(cand_focus_tokens) if cand_focus_tokens else 0.0
            skill_cov = len(shared_full) / len(sk_tokens)
            blended = round(min(1.0, 0.35 * dice_full + 0.65 * min(1.0, (focus_cov + skill_cov) / 1.2)), 3)
            score = max(score, blended)
            name_cov = len(name_tokens & shared_focus) / len(name_tokens) if name_tokens else 0.0
            if name_cov >= 0.4:
                score = max(score, round(min(1.0, 0.35 + 0.35 * name_cov), 3))

        if score > best_overall_score or (score == best_overall_score and score > 0 and sk.is_hub_skill):
            best_overall_score = score
            best_overall_name = sk.name

        if score >= MIN_SKILL_OVERLAP_SCORE and (
            len(shared_full) >= 2 or name_hit or (len(candidate_tokens) <= 4 and len(shared_full) >= 1)
        ):
            matched_skills.append(
                OverlapMatch(
                    target_type="skill",
                    name=sk.name,
                    score=score,
                    reason=(
                        f"Shares tokens ({', '.join(sorted(shared_full)[:5])}) "
                        f"with {sk.harness} skill ({sk.sanitized_path})"
                    ),
                    baseline=baselines.get(sk.name),
                )
            )

    matched_rules: list[OverlapMatch] = []
    for rr in inventory.rules:
        for rule_line in rr.rules:
            r_tokens = _tokens(rule_line)
            if not r_tokens:
                continue
            shared_r = candidate_tokens & r_tokens
            dice_r = (2.0 * len(shared_r)) / (len(candidate_tokens) + len(r_tokens)) if candidate_tokens else 0.0
            score = round(max(_jaccard(candidate_tokens, r_tokens), dice_r), 3)
            if score >= 0.22 and (len(shared_r) >= 2 or (len(candidate_tokens) <= 4 and len(shared_r) >= 1)):
                matched_rules.append(
                    OverlapMatch(
                        target_type="rule",
                        name=f"{rr.source_kind} ({rr.sanitized_path})",
                        score=score,
                        reason=f"Existing standing rule: {rule_line[:140]}",
                    )
                )
                break

    matched_skills.sort(key=lambda m: m.score, reverse=True)
    matched_rules.sort(key=lambda m: m.score, reverse=True)

    best_skill_score = matched_skills[0].score if matched_skills else 0.0
    best_rule_score = matched_rules[0].score if matched_rules else 0.0

    if best_skill_score >= 0.35 or best_rule_score >= 0.55:
        action: OverlapAction = "fold-into-existing"
    elif best_skill_score >= MIN_SKILL_OVERLAP_SCORE or best_rule_score >= 0.32:
        action = "extend-existing"
    else:
        action = "create-new"

    visible_top_name = best_overall_name if best_overall_score >= MIN_SKILL_OVERLAP_SCORE else ""
    visible_top_score = round(best_overall_score, 3) if best_overall_score >= MIN_SKILL_OVERLAP_SCORE else 0.0

    return OverlapAssessment(
        recommended_action=action,
        matched_skills=matched_skills[:3],
        matched_rules=matched_rules[:3],
        top_skill_name=visible_top_name,
        top_skill_score=visible_top_score,
    )


def _build_eval_spec(
    *,
    title: str,
    domain: str,
    kind: str,
    signals: list[SignalMatch],
    commands: list[str],
    overlap: OverlapAssessment,
) -> EvalSpec:
    lead = signals[0]
    cmd_hint = f" involving `{commands[0]}`" if commands else ""

    if lead.ai_got_it_wrong_by_default:
        should_trigger = (
            f"We are making changes in a {domain} repository{cmd_hint}. "
            f"Prepare and finalize the task cleanly following our team workflow."
        )
    elif kind == "rule-candidate":
        should_trigger = (
            f"We are starting or reviewing a {domain} change where the standing rule `{lead.title}` applies."
        )
    elif kind == "prompt-template":
        should_trigger = (
            f"Execute the recurring {domain} task workflow{cmd_hint} captured in the pasted prompt template."
        )
    elif kind == "workflow":
        should_trigger = (
            f"Walk through our standard {domain} procedure{cmd_hint} on this project "
            f"using the recurring steps from previous runs."
        )
    else:
        should_trigger = (
            f"Run the standard {domain} checks{cmd_hint} and verify everything passes "
            f"before wrapping up."
        )

    contrasting_domain = "documentation typo fix" if domain != "docs" else "database schema migration"
    should_not_trigger = (
        f"Answer a quick conceptual question or perform an unrelated {contrasting_domain} "
        f"with no {domain} operations{(' and no `' + commands[0] + '`') if commands else ''}."
    )

    rule_summary = lead.title
    action_note = (
        f" Extends/folds cleanly with `{overlap.matched_skills[0].name}` without conflicting rules."
        if overlap.matched_skills
        else ""
    )
    pass_condition = (
        f"Triggers on the {domain} task, follows `{rule_summary}`"
        f"{(' and executes `' + commands[0] + '`') if commands else ''}, "
        f"and does NOT trigger on the unrelated {contrasting_domain} prompt.{action_note}"
    )

    return EvalSpec(
        should_trigger_prompt=should_trigger,
        should_not_trigger_prompt=should_not_trigger,
        pass_condition=pass_condition,
    )


def _dominant_rule_signal(signals: list[SignalMatch]) -> SignalMatch:
    """Select the clearest representative correction/requirement/template signal in a cluster."""
    type_priority = {
        "correction": 0,
        "hard_requirement": 1,
        "prompt_template": 2,
        "handoff": 3,
        "workflow": 4,
        "repeated_command": 5,
    }
    ranked = sorted(
        signals,
        key=lambda s: (
            type_priority.get(s.signal_type, 9),
            len(s.title) > 84 or len(s.title) < 12,
            s.title.count("<"),
            len(s.title),
            s.timestamp or 0.0,
        ),
    )
    return ranked[0]


def _representative_sanitized_line(signals: list[SignalMatch]) -> str:
    """Pick a clean representative sentence/line from signals without headers or token bags."""
    type_priority = {
        "correction": 0,
        "hard_requirement": 1,
        "prompt_template": 2,
        "handoff": 3,
        "workflow": 4,
        "repeated_command": 5,
    }
    ordered = sorted(
        signals,
        key=lambda s: (
            type_priority.get(s.signal_type, 9),
            len(s.title) > 84 or len(s.title) < 12,
            s.timestamp or 0.0,
        ),
    )
    for sig in ordered:
        for raw in (sig.title, sig.excerpt):
            body = strip_project_headers(raw or "")
            for ln in body.splitlines():
                cand = re.sub(r"^<[^>]+>\s*", "", ln.strip()).strip(" .,:;-")
                if not cand or len(cand) < 10 or is_project_or_phase_header(cand):
                    continue
                if cand.startswith("<") and cand.endswith(">"):
                    continue
                cand = re.sub(r"\s+", " ", cand)
                return cand[:80] if len(cand) <= 80 else (cand[:77].rsplit(" ", 1)[0].rstrip() or cand[:77]).rstrip() + "..."
    return ""


def _canonical_proposal_title(
    domain: str,
    kind: str,
    signals: list[SignalMatch],
    commands: list[str],
    cand_tokens: set[str],
) -> str:
    """Derive proposal title from the dominant correction/requirement line without headers or token bags."""
    if kind == "workflow" and commands and not any(
        s.signal_type in ("correction", "hard_requirement", "prompt_template", "handoff") for s in signals
    ):
        return f"Standardize {domain} command: {commands[0]}"[:80]
    dominant = _dominant_rule_signal(signals)
    cleaned_dom = strip_project_headers(dominant.title or "")
    title = re.sub(r"\s+", " ", cleaned_dom).strip()
    if len(title) >= 10 and not is_project_or_phase_header(title) and not (title.startswith("<") and title.endswith(">")):
        return title[:80]
    rep_line = _representative_sanitized_line(signals)
    if rep_line:
        return rep_line[:80]
    if commands:
        return f"Standardize {domain} command: {commands[0]}"[:80]
    return f"Recurring {domain} practice"


_STANDING_PREFERENCE_RE = re.compile(
    r"\b(?:don't\s+use|do\s+not\s+use|never\s+use|stop\s+using|avoid(?:\s+using)?|"
    r"for\s+now|prefer\s+.{2,40}\s+over|instead\s+of|without\s+using|switch\s+roles)\b",
    re.IGNORECASE,
)
_HARNESS_TARGET_RULE_FILES: dict[str, str] = {
    "claude": "CLAUDE.md",
    "codex": "AGENTS.md",
    "pi": "AGENTS.md",
    "antigravity-cli": "GEMINI.md",
}


def _is_short_standing_preference(
    ordered: list[SignalMatch],
    commands: list[str],
    has_template: bool,
) -> bool:
    """Return True for concise, non-command standing preferences suitable for rule files."""
    if commands or has_template or not ordered:
        return False
    texts = [re.sub(r"\s+", " ", strip_project_headers(s.excerpt or s.title)).strip() for s in ordered]
    if not texts or max(len(t) for t in texts) > 160:
        return False
    lead_text = texts[0]
    if len(lead_text) > 140:
        return False
    return any(_STANDING_PREFERENCE_RE.search(t) for t in texts)


def _suggest_target_rule_file(harnesses: list[str]) -> str:
    targets: list[str] = []
    mapped = {_HARNESS_TARGET_RULE_FILES.get(h, "AGENTS.md") for h in harnesses}
    for cand in ("CLAUDE.md", "AGENTS.md", "GEMINI.md"):
        if cand in mapped:
            targets.append(cand)
    return ", ".join(targets) if targets else "AGENTS.md"


def _find_existing_standing_rule(
    cand_focus_tokens: set[str],
    representative_text: str,
    inventory: Inventory,
) -> tuple[bool, str]:
    """Check whether a standing preference already exists in CLAUDE.md, AGENTS.md, or GEMINI.md."""
    norm_rep = re.sub(r"[^a-z0-9]+", " ", (representative_text or "").lower()).strip()
    for rr in inventory.rules:
        for rule_line in rr.rules:
            norm_rule = re.sub(r"[^a-z0-9]+", " ", rule_line.lower()).strip()
            if norm_rep and len(norm_rep) >= 10 and norm_rep in norm_rule:
                return True, f"{rr.source_kind} ({rr.sanitized_path}): {rule_line[:100]}"
            r_tokens = _tokens(rule_line)
            if not r_tokens or not cand_focus_tokens:
                continue
            shared = cand_focus_tokens & r_tokens
            dice = (2.0 * len(shared)) / (len(cand_focus_tokens) + len(r_tokens))
            containment = len(shared) / len(cand_focus_tokens)
            if len(shared) >= 2 and (dice >= 0.55 or containment >= 0.70):
                return True, f"{rr.source_kind} ({rr.sanitized_path}): {rule_line[:100]}"
    return False, ""


def _pick_tier(
    overlap: OverlapAssessment,
    recurrence: int,
    harness_count: int,
    distinct_cwds: int,
    *,
    kind: str,
    commands: list[str],
    correction_hits: int,
    correction_sessions: int,
    requirement_sessions: int,
    is_project_specific: bool = False,
    rule_already_exists: bool = False,
) -> ProposalTier:
    if overlap.recommended_action == "fold-into-existing":
        return "fold-into-existing"

    if kind == "rule-candidate":
        return "fold-into-existing" if rule_already_exists else "rule-candidate"

    if is_project_specific:
        return "nice-to-have"

    if kind == "prompt-template":
        return "prompt-template"

    # A cluster with corrections==1 must never be build-first.
    strong_corrections = correction_hits >= 3 and correction_sessions >= 2
    strong_requirements = (
        correction_hits == 0
        and requirement_sessions >= 3
        and (harness_count >= 2 or requirement_sessions >= 4)
    )
    if distinct_cwds >= 2 and (strong_corrections or strong_requirements):
        return "build-first"

    if correction_hits == 0 and requirement_sessions == 0 and commands:
        # Command-only clusters with 0 corrections must stay nice-to-have.
        return "nice-to-have"

    portable = harness_count >= 2 or distinct_cwds >= 2
    if correction_sessions >= 2 or (correction_hits >= 1 and portable) or (recurrence >= 3 and portable):
        return "high-value"
    return "nice-to-have"


def generate_proposals(
    report: IndexReport,
    redactor: Redactor,
    *,
    min_recurrence: int = 2,
    max_proposals: int = 20,
) -> list[SkillProposal]:
    """Generate sanitized, overlap-aware `SkillProposal` objects from an `IndexReport`."""
    clusters = _cluster_signals(report.signals)

    proposals: list[SkillProposal] = []
    for cluster_id, group in clusters:
        distinct_sessions = {(s.harness, s.session_id) for s in group}
        recurrence = len(distinct_sessions)
        has_correction = any(s.ai_got_it_wrong_by_default for s in group)
        if recurrence < min_recurrence:
            continue

        # Sort evidence with corrections first, then chronologically
        ordered = sorted(
            group,
            key=lambda s: (not s.ai_got_it_wrong_by_default, s.timestamp or 0.0, s.session_id),
        )
        lead = ordered[0]
        raw_commands = sorted({s.command for s in ordered if s.command})
        commands = sorted(
            {
                ck
                for raw_cmd in raw_commands
                for ck in (canonical_command_key(raw_cmd),)
                if ck and not is_shell_syntax_only(ck)
            }
        )
        harnesses = sorted({s.harness for s in ordered})
        has_template = any(s.signal_type in ("prompt_template", "handoff") for s in ordered)
        has_hard_req = any(s.signal_type == "hard_requirement" for s in ordered)
        if all(s.signal_type == "repeated_command" for s in ordered) and not commands:
            continue
        if _is_short_standing_preference(ordered, commands, has_template):
            kind = "rule-candidate"
        elif not has_correction and not has_hard_req and (has_template or lead.signal_type in ("prompt_template", "handoff")):
            kind = "prompt-template"
        elif lead.signal_type in ("workflow", "repeated_command") and not has_correction and not has_hard_req:
            kind = "workflow"
        elif has_template and not has_correction and lead.signal_type in ("prompt_template", "handoff"):
            kind = "prompt-template"
        else:
            kind = "convention"

        per_sess_cwd: dict[tuple[str, str], str] = {}
        for s in ordered:
            if s.cwd:
                per_sess_cwd.setdefault((s.harness, s.session_id), s.cwd)
        known_cwds = list(per_sess_cwd.values())
        distinct_cwds = len(set(known_cwds))
        top_cwd_share = (
            round(Counter(known_cwds).most_common(1)[0][1] / len(known_cwds), 3)
            if known_cwds
            else 0.0
        )
        is_project_specific = bool(known_cwds) and top_cwd_share > 0.80
        scope: Literal["cross-project", "project-specific"] = (
            "project-specific" if is_project_specific else "cross-project"
        )
        correction_hits = sum(1 for s in ordered if s.signal_type == "correction")
        correction_sessions = len({(s.harness, s.session_id) for s in ordered if s.signal_type == "correction"})
        requirement_sessions = len({(s.harness, s.session_id) for s in ordered if s.signal_type == "hard_requirement"})
        correction_count = correction_hits
        timestamps = [s.timestamp for s in ordered if s.timestamp is not None]
        first_seen_date = format_date(min(timestamps)) if timestamps else "unknown-date"
        last_seen_date = format_date(max(timestamps)) if timestamps else "unknown-date"
        candidate_text = " ".join(
            [lead.domain, lead.title] + [s.excerpt for s in ordered[:4]] + commands
        )
        cand_tokens = _tokens(candidate_text)
        dom_sig = _dominant_rule_signal(ordered)
        cand_focus_tokens = _tokens(f"{dom_sig.title} {dom_sig.excerpt} {' '.join(commands)}")
        overlap = _assess_overlap(cand_focus_tokens, cand_tokens, report.inventory, report.skill_baselines)

        evidence_items: list[EvidenceItem] = []
        seen_sessions: set[tuple[str, str]] = set()
        for s in ordered:
            skey = (s.harness, s.session_id)
            if skey in seen_sessions:
                continue
            seen_sessions.add(skey)
            paraphrase = redactor.redact_text(s.excerpt).text[:200]
            evidence_items.append(
                EvidenceItem(
                    session_ref=_sanitized_session_ref(s.harness, s.session_id),
                    harness=s.harness,
                    profile=s.profile,
                    date=format_date(s.timestamp),
                    signal_type=s.signal_type,
                    paraphrase=paraphrase,
                )
            )
            if len(evidence_items) >= 8:
                break

        rules_list: list[str] = []
        for s in ordered:
            txt = redactor.redact_text(s.title).text
            if txt not in rules_list:
                rules_list.append(txt)
            if len(rules_list) >= 4:
                break

        slug_raw = re.sub(r"[^a-z0-9-]+", "-", cluster_id.lower()).strip("-")
        slug = slug_raw[:48] or "skill-candidate"
        title = redactor.redact_text(
            _canonical_proposal_title(lead.domain, kind, ordered, commands, cand_tokens)
        ).text
        if is_shell_syntax_only(title):
            continue
        target_rule_file = _suggest_target_rule_file(harnesses) if kind == "rule-candidate" else ""
        rule_already_exists = False
        existing_rule_match = ""
        if kind == "rule-candidate":
            rule_already_exists, existing_rule_match = _find_existing_standing_rule(
                cand_focus_tokens,
                title,
                report.inventory,
            )

        one_liner = (
            f"Short standing preference observed in {recurrence} session(s); target rule file: {target_rule_file} "
            f"({'already exists' if rule_already_exists else 'new rule'})."
            if kind == "rule-candidate"
            else (
                f"Enforces {lead.domain} convention observed in {recurrence} session(s) across "
                f"{len(harnesses)} harness(es) and {max(distinct_cwds, 1)} workspace(s)."
                if kind == "convention"
                else (
                    f"Recurring prompt template observed across {recurrence} session(s), "
                    f"{len(harnesses)} harness(es), and {max(distinct_cwds, 1)} workspace(s)."
                    if kind == "prompt-template"
                    else f"Standardizes recurring {lead.domain} workflow observed in {recurrence} session(s) "
                    f"across {len(harnesses)} harness(es) and {max(distinct_cwds, 1)} workspace(s)."
                )
            )
        )

        tier = _pick_tier(
            overlap,
            recurrence,
            len(harnesses),
            distinct_cwds,
            kind=kind,
            commands=commands,
            correction_hits=correction_hits,
            correction_sessions=correction_sessions,
            requirement_sessions=requirement_sessions,
            is_project_specific=is_project_specific,
            rule_already_exists=rule_already_exists,
        )
        cluster_status = _cluster_purity_status(group, recurrence)
        if cluster_status == "mixed" and tier == "build-first":
            tier = "high-value"
        eval_spec = _build_eval_spec(
            title=title,
            domain=lead.domain,
            kind=kind,
            signals=ordered,
            commands=commands,
            overlap=overlap,
        )

        proposal = SkillProposal(
            slug=slug,
            title=title,
            one_liner=one_liner,
            kind=kind,
            domain=lead.domain,
            tier=tier,
            recurrence_count=recurrence,
            harnesses=harnesses,
            ai_got_it_wrong_by_default=has_correction,
            sanitized_evidence=evidence_items,
            overlap=overlap,
            eval_spec=eval_spec,
            recommended_rules=rules_list,
            suggested_commands=[redactor.redact_text(c).text for c in commands[:4]],
            distinct_cwds=distinct_cwds,
            correction_count=correction_count,
            first_seen_date=first_seen_date,
            last_seen_date=last_seen_date,
            cluster_status=cluster_status,
            scope=scope,
            dominant_cwd_share=top_cwd_share,
            target_rule_file=target_rule_file,
            rule_already_exists=rule_already_exists,
            existing_rule_match=redactor.redact_text(existing_rule_match).text if existing_rule_match else "",
            effort="S" if len(commands) <= 1 and len(rules_list) <= 2 else "M",
            value="high" if has_correction or (recurrence >= 3 and (len(harnesses) >= 2 or distinct_cwds >= 2)) else "medium",
        )
        proposals.append(proposal)

    tier_order = {
        "build-first": 0,
        "high-value": 1,
        "rule-candidate": 2,
        "prompt-template": 3,
        "fold-into-existing": 4,
        "nice-to-have": 5,
    }
    proposals.sort(
        key=lambda p: (
            tier_order.get(p.tier, 9),
            not p.ai_got_it_wrong_by_default,
            -(len(p.harnesses) + p.distinct_cwds),
            -p.recurrence_count,
            p.slug,
        )
    )
    proposals = proposals[:max_proposals]

    # Enforce redaction boundary on every proposal before returning
    redactor.assert_safe_for_model([p.to_dict() for p in proposals])
    return proposals


def proposals_to_json(proposals: Iterable[SkillProposal]) -> str:
    """Serialize proposals to pretty JSON."""
    return json.dumps([p.to_dict() for p in proposals], indent=2, sort_keys=False)


def proposals_to_markdown(proposals: Iterable[SkillProposal]) -> str:
    """Render proposals as human-readable Markdown."""
    items = list(proposals)
    if not items:
        return "# SkillGear Proposals\n\nNo recurring candidates met the threshold.\n"

    lines: list[str] = ["# SkillGear Proposals", ""]
    for prop in items:
        lines.append(f"## [{prop.tier}] {prop.title} (`{prop.slug}`)")
        lines.append(f"- **Summary**: {prop.one_liner}")
        lines.append(
            f"- **Kind / Domain**: {prop.kind} / {prop.domain} | "
            f"**Scope**: {prop.scope} | "
            f"**Cluster**: {prop.cluster_status} | "
            f"**Recurrence**: {prop.recurrence_count} | "
            f"**AI missed by default**: {'yes' if prop.ai_got_it_wrong_by_default else 'no'}"
        )
        if prop.overlap.recommended_action == "fold-into-existing" and prop.overlap.matched_skills:
            lines.append(f"- **Overlap action**: `already covered by {prop.overlap.matched_skills[0].name}` (`{prop.overlap.recommended_action}`)")
        elif prop.kind == "rule-candidate":
            rule_state = f"already exists ({prop.existing_rule_match})" if prop.rule_already_exists else "new standing rule"
            lines.append(f"- **Rule target**: `{prop.target_rule_file}` ({rule_state}) | **Overlap action**: `{prop.overlap.recommended_action}`")
        else:
            lines.append(f"- **Overlap action**: `{prop.overlap.recommended_action}`")
        if prop.overlap.top_skill_name and prop.overlap.top_skill_score >= MIN_SKILL_OVERLAP_SCORE:
            lines.append(
                f"- **Top overlapping skill**: `{prop.overlap.top_skill_name}` (score={prop.overlap.top_skill_score:.3f})"
            )
        for m in prop.overlap.matched_skills:
            baseline_note = ""
            if m.baseline is not None:
                b = m.baseline
                baseline_note = (
                    f" [baseline after creation: {b.eligible_sessions_after_creation} sessions, "
                    f"visible={b.visible_count}/{b.visibility_observed_sessions} ({b.visibility_evidence_status}), "
                    f"read={b.read_count}/{b.read_observed_sessions} ({b.read_evidence_status})]"
                )
            lines.append(f"  - Skill `{m.name}` (score={m.score}): {m.reason}{baseline_note}")
        for m in prop.overlap.matched_rules:
            lines.append(f"  - Rule `{m.name}` (score={m.score}): {m.reason}")
        lines.append("- **Sanitized Evidence**:")
        for ev in prop.sanitized_evidence:
            lines.append(
                f"  - `{ev.session_ref}` ({ev.harness}/{ev.profile}, {ev.date}, {ev.signal_type}): {ev.paraphrase}"
            )
        lines.append(f"- **Should trigger prompt**: {prop.eval_spec.should_trigger_prompt}")
        lines.append(f"- **Should not trigger prompt**: {prop.eval_spec.should_not_trigger_prompt}")
        lines.append(f"- **Pass condition**: {prop.eval_spec.pass_condition}")
        lines.append("")
    return "\n".join(lines)


def _select_review_snippets(prop: SkillProposal, redactor: Redactor, *, limit: int = 3, max_chars: int = 200) -> list[str]:
    """Select up to 3 unique redacted evidence snippets (<=200 chars) from corrections, requirements, or templates."""
    preferred = [
        ev
        for ev in prop.sanitized_evidence
        if ev.signal_type in ("correction", "hard_requirement", "prompt_template", "handoff")
    ]
    snippets: list[str] = []
    seen_norm: set[str] = set()
    for ev in preferred:
        cleaned = re.sub(r"\s+", " ", redactor.redact_text(ev.paraphrase).text).strip()
        if len(cleaned) > max_chars:
            cleaned = cleaned[: max_chars - 3].rstrip() + "..."
        norm = cleaned.lower()
        if cleaned and norm not in seen_norm:
            seen_norm.add(norm)
            snippets.append(cleaned)
        if len(snippets) >= limit:
            break
    return snippets


def build_review_sheet_rows(
    proposals: Iterable[SkillProposal],
    redactor: Redactor,
    *,
    max_rows: int = 30,
) -> list[dict[str, Any]]:
    """Build sanitized review-sheet rows with bounded snippets, first/last dates, and evidence counts."""
    items = list(proposals)
    # Stratify across available tiers so review samples cover build-first, fold-into-existing,
    # high-value, and nice-to-have candidates proportionally up to max_rows.
    by_tier: dict[str, list[SkillProposal]] = {}
    for p in items:
        by_tier.setdefault(p.tier, []).append(p)

    quotas = [
        ("build-first", max(1, max_rows // 5)),
        ("fold-into-existing", max(1, max_rows // 6)),
        ("rule-candidate", max(1, max_rows // 6)),
        ("high-value", max(1, max_rows // 5)),
        ("prompt-template", max(1, max_rows // 6)),
        ("nice-to-have", max(1, max_rows // 6)),
    ]
    selected: list[SkillProposal] = []
    seen_slugs: set[str] = set()
    for tier, cap in quotas:
        for p in by_tier.get(tier, [])[:cap]:
            if p.slug not in seen_slugs and len(selected) < max_rows:
                seen_slugs.add(p.slug)
                selected.append(p)
    for p in items:
        if len(selected) >= max_rows:
            break
        if p.slug not in seen_slugs:
            seen_slugs.add(p.slug)
            selected.append(p)

    rows: list[dict[str, Any]] = []
    for idx, prop in enumerate(selected, start=1):
        if prop.overlap.recommended_action == "fold-into-existing" and prop.overlap.matched_skills:
            overlap_str = f"already covered by {prop.overlap.matched_skills[0].name}"
        elif prop.kind == "rule-candidate" and prop.rule_already_exists:
            rule_src = prop.existing_rule_match.split(" ", 1)[0] if prop.existing_rule_match else prop.target_rule_file
            overlap_str = f"already exists in {rule_src}"
        elif prop.overlap.matched_skills:
            overlap_str = f"{prop.overlap.recommended_action}({prop.overlap.matched_skills[0].name})"
        elif prop.overlap.matched_rules:
            overlap_str = f"{prop.overlap.recommended_action}({prop.overlap.matched_rules[0].name.split(' ')[0]})"
        else:
            overlap_str = "create-new(none)"

        rule_target_display = (
            f"{prop.target_rule_file} ({'exists' if prop.rule_already_exists else 'new'})"
            if prop.kind == "rule-candidate" and prop.target_rule_file
            else "-"
        )

        top_name = prop.overlap.top_skill_name
        top_score = prop.overlap.top_skill_score
        if not top_name and prop.overlap.matched_skills and prop.overlap.matched_skills[0].score >= MIN_SKILL_OVERLAP_SCORE:
            top_name = prop.overlap.matched_skills[0].name
            top_score = prop.overlap.matched_skills[0].score
        if top_name and top_score >= MIN_SKILL_OVERLAP_SCORE:
            top_skill_display = f"{top_name} ({top_score:.3f})"
        else:
            top_name = ""
            top_score = 0.0
            top_skill_display = "none"
        snippets = _select_review_snippets(prop, redactor, limit=3, max_chars=200)
        row = {
            "id": f"P{idx:02d}",
            "proposal_title": redactor.redact_text(prop.title).text,
            "tier": prop.tier,
            "scope": prop.scope,
            "first_date": prop.first_seen_date,
            "last_date": prop.last_seen_date,
            "cluster_status": prop.cluster_status,
            "distinct_sessions": prop.recurrence_count,
            "distinct_cwds": prop.distinct_cwds,
            "dominant_cwd_share": prop.dominant_cwd_share,
            "harnesses": ",".join(prop.harnesses),
            "harness_count": len(prop.harnesses),
            "corrections": prop.correction_count,
            "overlap": overlap_str,
            "rule_target": rule_target_display,
            "target_rule_file": prop.target_rule_file,
            "rule_already_exists": prop.rule_already_exists,
            "top_overlapping_skill": top_skill_display,
            "top_skill_name": top_name,
            "top_skill_score": round(top_score, 3),
            "evidence_snippets": snippets,
            "label": "",
            "notes": "",
        }
        rows.append(row)

    return redactor.sanitize_for_model(rows)


def render_review_sheet_markdown(
    rows: list[dict[str, Any]],
    *,
    health_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render review-sheet rows (including bounded evidence snippets) and optional Hub skill health."""
    lines = [
        "# SkillGear Sanitized Review Sheet",
        "",
        "Allowed `label` values: `useful` | `noise` | `already covered`",
        "",
        "| id | proposal_title | tier | scope | first_date | last_date | sessions | cwds | harnesses | corrections | overlap | rule_target | top_overlapping_skill | evidence_snippets (<=3, <=200ch) | label | notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        title = str(r["proposal_title"]).replace("|", "/")
        snippets = " ;; ".join(str(s).replace("|", "/") for s in (r.get("evidence_snippets") or []))
        if not snippets:
            snippets = "(none: command/workflow only)"
        top_sk = str(r.get("top_overlapping_skill") or "none").replace("|", "/")
        rule_tgt = str(r.get("rule_target") or "-").replace("|", "/")
        scope = str(r.get("scope") or "cross-project")
        lines.append(
            f"| {r['id']} | {title} | {r['tier']} | {scope} | {r['first_date']} | {r['last_date']} | "
            f"{r['distinct_sessions']} | {r['distinct_cwds']} | {r['harness_count']} ({r['harnesses']}) | "
            f"{r['corrections']} | {r['overlap']} | {rule_tgt} | {top_sk} | {snippets} | | |"
        )
    if health_rows is not None:
        lines.append("")
        lines.append(render_health_markdown_section(health_rows, heading="## Hub Skill Health (Aggregate)").rstrip())
    return "\n".join(lines) + "\n"


def render_review_sheet_csv(rows: list[dict[str, Any]]) -> str:
    """Render review-sheet rows (including bounded evidence snippets) as CSV."""
    buf = io.StringIO()
    fields = [
        "id",
        "proposal_title",
        "tier",
        "scope",
        "first_date",
        "last_date",
        "distinct_sessions",
        "cluster_status",
        "distinct_cwds",
        "dominant_cwd_share",
        "harness_count",
        "harnesses",
        "corrections",
        "overlap",
        "rule_target",
        "target_rule_file",
        "rule_already_exists",
        "top_overlapping_skill",
        "top_skill_name",
        "top_skill_score",
        "snippet_1",
        "snippet_2",
        "snippet_3",
        "label",
        "notes",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for r in rows:
        snips = list(r.get("evidence_snippets") or [])
        writer.writerow(
            {
                "id": r["id"],
                "proposal_title": r["proposal_title"],
                "tier": r["tier"],
                "scope": r.get("scope", "cross-project"),
                "first_date": r["first_date"],
                "last_date": r["last_date"],
                "distinct_sessions": r["distinct_sessions"],
                "cluster_status": r.get("cluster_status", "cohesive"),
                "distinct_cwds": r["distinct_cwds"],
                "dominant_cwd_share": r.get("dominant_cwd_share", 0.0),
                "harness_count": r["harness_count"],
                "harnesses": r["harnesses"],
                "corrections": r["corrections"],
                "overlap": r["overlap"],
                "rule_target": r.get("rule_target", "-"),
                "target_rule_file": r.get("target_rule_file", ""),
                "rule_already_exists": r.get("rule_already_exists", False),
                "top_overlapping_skill": r.get("top_overlapping_skill", "none"),
                "top_skill_name": r.get("top_skill_name", ""),
                "top_skill_score": r.get("top_skill_score", 0.0),
                "snippet_1": snips[0] if len(snips) > 0 else "",
                "snippet_2": snips[1] if len(snips) > 1 else "",
                "snippet_3": snips[2] if len(snips) > 2 else "",
                "label": "",
                "notes": "",
            }
        )
    return buf.getvalue()
