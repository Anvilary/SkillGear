"""Core data models for SkillGear indexing, baselining, and skill proposals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

HarnessKind = Literal["claude", "codex", "antigravity-cli", "pi"]
EvidenceStatus = Literal["observed", "unknown"]
TimestampSource = Literal["transcript", "file_mtime", "unknown"]
OverlapAction = Literal["create-new", "extend-existing", "fold-into-existing"]
ProposalTier = Literal[
    "build-first",
    "high-value",
    "rule-candidate",
    "prompt-template",
    "fold-into-existing",
    "nice-to-have",
]


@dataclass(frozen=True)
class InjectedPatternRule:
    """Configurable per-harness regex rule for excluding harness-injected non-user text."""

    name: str
    pattern: str
    mode: Literal["drop_turn", "strip_block"] = "strip_block"
    description: str = ""
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProfileConfig:
    """Normalized configuration for a single coding-agent profile home."""

    name: str
    kind: HarnessKind
    home: Path
    enabled: bool = True
    source: str = "manifest"
    mcp_config: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def antigravity_root(self) -> Path:
        """Return the resolved `.gemini/antigravity-cli` directory for Antigravity profiles."""
        if self.home.name == "antigravity-cli" or (self.home / "brain").is_dir():
            return self.home
        return self.home / ".gemini" / "antigravity-cli"

    def pi_agent_dir(self) -> Path:
        """Return the resolved Pi agent directory (`~/.pi/agent`)."""
        if self.home.name == "agent" or (self.home / "sessions").is_dir():
            return self.home
        nested = self.home / "agent"
        if nested.is_dir():
            return nested
        return nested

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "home": str(self.home),
            "enabled": self.enabled,
            "source": self.source,
            "mcp_config": str(self.mcp_config) if self.mcp_config else None,
            "metadata": dict(self.metadata),
        }


@dataclass
class ManifestConfig:
    """Parsed profile map and skill policy from an Agent Hub manifest."""

    version: int | None = None
    name: str | None = None
    skills: list[str] = field(default_factory=list)
    target_exclusions: dict[str, list[str]] = field(default_factory=dict)
    profiles: list[ProfileConfig] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SkillGearConfig:
    """Resolved runtime configuration for SkillGear."""

    user_home: Path
    manifest_path: Path | None
    profiles: list[ProfileConfig] = field(default_factory=list)
    workspaces: list[Path] = field(default_factory=list)
    hub_skills_dirs: list[Path] = field(default_factory=list)
    extra_skill_dirs: list[Path] = field(default_factory=list)
    extra_rule_files: list[Path] = field(default_factory=list)
    private_path_prefixes: list[tuple[str, str]] = field(default_factory=list)
    skill_baseline_overrides: dict[str, float] = field(default_factory=dict)
    harness_injected_patterns: dict[str, list[InjectedPatternRule]] = field(default_factory=dict)
    manifest: ManifestConfig = field(default_factory=ManifestConfig)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SkillRecord:
    """An existing Agent Skill discovered during Phase 0 inventory."""

    name: str
    description: str
    path: str
    sanitized_path: str
    scope: str
    harness: str
    profile: str
    created_at: float | None
    created_at_source: str
    keywords: list[str] = field(default_factory=list)
    description_keywords: list[str] = field(default_factory=list)
    is_hub_skill: bool = False
    in_manifest_whitelist: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RuleRecord:
    """Standing instructions extracted from CLAUDE.md, AGENTS.md, or GEMINI.md."""

    source_kind: str
    harness: str
    profile: str
    path: str
    sanitized_path: str
    rules: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Inventory:
    """Phase 0 inventory of profiles, installed skills, and standing rules."""

    profiles: list[ProfileConfig] = field(default_factory=list)
    skills: list[SkillRecord] = field(default_factory=list)
    rules: list[RuleRecord] = field(default_factory=list)
    earliest_skill_created_at: dict[str, float] = field(default_factory=dict)
    skill_created_at_source: dict[str, str] = field(default_factory=dict)
    target_exclusions: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profiles": [p.to_dict() for p in self.profiles],
            "skills": [s.to_dict() for s in self.skills],
            "rules": [r.to_dict() for r in self.rules],
            "earliest_skill_created_at": dict(self.earliest_skill_created_at),
            "skill_created_at_source": dict(self.skill_created_at_source),
            "target_exclusions": {k: list(v) for k, v in self.target_exclusions.items()},
        }


@dataclass
class Turn:
    """A single cleaned conversation turn with injected catalogs/compaction stripped."""

    index: int
    role: Literal["user", "assistant", "system"]
    text: str
    timestamp: float | None = None
    event_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommandEvent:
    """A shell command invoked during a session."""

    tool_name: str
    command: str
    normalized_command: str
    exit_code: int | None = None
    ok: bool | None = None
    cwd: str | None = None
    timestamp: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SessionRecord:
    """Normalized local index record for one coding-agent session."""

    session_id: str
    canonical_key: str
    harness: HarnessKind
    profile: str
    source_path: str
    cwd: str | None
    started_at: float | None
    ended_at: float | None
    timestamp_source: TimestampSource = "unknown"
    turns: list[Turn] = field(default_factory=list)
    commands: list[CommandEvent] = field(default_factory=list)
    tool_counts: dict[str, int] = field(default_factory=dict)
    visible_skills: list[str] = field(default_factory=list)
    visible_skills_status: EvidenceStatus = "unknown"
    read_skills: list[str] = field(default_factory=list)
    read_skills_status: EvidenceStatus = "unknown"
    compaction_events_stripped: int = 0
    catalog_blocks_stripped: int = 0
    subagent_files_merged: int = 0
    resumed_from: str | None = None
    deduped_turns: int = 0
    is_duplicate: bool = False
    unreadable_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "user"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SignalMatch:
    """A single deterministic signal detected within a session."""

    signal_type: Literal[
        "correction",
        "hard_requirement",
        "repeated_command",
        "prompt_template",
        "handoff",
        "workflow",
    ]
    candidate_key: str
    title: str
    domain: str
    harness: str
    profile: str
    session_id: str
    timestamp: float | None
    excerpt: str
    ai_got_it_wrong_by_default: bool = False
    command: str | None = None
    cwd: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SkillBaseline:
    """Usage and correction baseline for an existing skill strictly after it existed."""

    skill_name: str
    created_at: float | None
    created_at_source: str
    eligible_sessions_after_creation: int
    pre_existence_sessions_excluded: int
    unknown_timestamp_sessions_excluded: int
    visibility_observed_sessions: int
    visibility_unknown_sessions: int
    visible_count: int
    read_observed_sessions: int
    read_unknown_sessions: int
    read_count: int
    visible_and_read_count: int
    visible_but_unread_count: int
    corrections_before_skill: int
    corrections_after_skill: int
    visibility_evidence_status: str
    read_evidence_status: str
    is_hub_skill: bool = False
    never_read_since_creation: bool = False
    harness_telemetry: dict[str, dict[str, Any]] = field(default_factory=dict)
    relevant_sessions_estimate: int = 0
    relevant_read_observed_sessions: int = 0
    relevant_read_count: int = 0
    relevant_matching_rule: str = ""
    excluded_harnesses: list[str] = field(default_factory=list)
    manifest_excluded_sessions: int = 0
    non_excluded_eligible_sessions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceItem:
    """Sanitized session evidence supporting a skill proposal."""

    session_ref: str
    harness: str
    profile: str
    date: str
    signal_type: str
    paraphrase: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverlapMatch:
    """Overlap between a proposal candidate and an existing skill or rule."""

    target_type: Literal["skill", "rule"]
    name: str
    score: float
    reason: str
    baseline: SkillBaseline | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class OverlapAssessment:
    """Summary of overlap against inventoried skills and standing instructions."""

    recommended_action: OverlapAction
    matched_skills: list[OverlapMatch] = field(default_factory=list)
    matched_rules: list[OverlapMatch] = field(default_factory=list)
    top_skill_name: str = ""
    top_skill_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_action": self.recommended_action,
            "matched_skills": [m.to_dict() for m in self.matched_skills],
            "matched_rules": [m.to_dict() for m in self.matched_rules],
            "top_skill_name": self.top_skill_name,
            "top_skill_score": self.top_skill_score,
        }


@dataclass
class EvalSpec:
    """Evaluation prompts and verifiable pass condition for a proposed skill."""

    should_trigger_prompt: str
    should_not_trigger_prompt: str
    pass_condition: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SkillProposal:
    """An evidence-backed, sanitized Agent Skill proposal."""

    slug: str
    title: str
    one_liner: str
    kind: Literal["convention", "workflow", "prompt-template", "rule-candidate"]
    domain: str
    tier: ProposalTier
    recurrence_count: int
    harnesses: list[str]
    ai_got_it_wrong_by_default: bool
    sanitized_evidence: list[EvidenceItem]
    overlap: OverlapAssessment
    eval_spec: EvalSpec
    recommended_rules: list[str] = field(default_factory=list)
    suggested_commands: list[str] = field(default_factory=list)
    distinct_cwds: int = 0
    correction_count: int = 0
    first_seen_date: str = "unknown-date"
    last_seen_date: str = "unknown-date"
    cluster_status: Literal["cohesive", "mixed"] = "cohesive"
    scope: Literal["cross-project", "project-specific"] = "cross-project"
    dominant_cwd_share: float = 0.0
    target_rule_file: str = ""
    rule_already_exists: bool = False
    existing_rule_match: str = ""
    effort: Literal["S", "M", "L"] = "S"
    value: Literal["high", "medium", "low"] = "high"

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.title,
            "one_liner": self.one_liner,
            "kind": self.kind,
            "domain": self.domain,
            "tier": self.tier,
            "recurrence_count": self.recurrence_count,
            "harnesses": list(self.harnesses),
            "distinct_cwds": self.distinct_cwds,
            "correction_count": self.correction_count,
            "first_seen_date": self.first_seen_date,
            "last_seen_date": self.last_seen_date,
            "cluster_status": self.cluster_status,
            "scope": self.scope,
            "dominant_cwd_share": self.dominant_cwd_share,
            "target_rule_file": self.target_rule_file,
            "rule_already_exists": self.rule_already_exists,
            "existing_rule_match": self.existing_rule_match,
            "ai_got_it_wrong_by_default": self.ai_got_it_wrong_by_default,
            "sanitized_evidence": [e.to_dict() for e in self.sanitized_evidence],
            "overlap": self.overlap.to_dict(),
            "eval_spec": self.eval_spec.to_dict(),
            "recommended_rules": list(self.recommended_rules),
            "suggested_commands": list(self.suggested_commands),
            "effort": self.effort,
            "value": self.value,
        }


@dataclass
class IndexSummary:
    """Summary metrics from a deterministic local indexing pass."""

    total_files_scanned: int
    active_sessions: int
    duplicate_sessions_skipped: int
    resumed_sessions_deduped: int
    unreadable_files: int
    compaction_events_stripped: int
    catalog_blocks_stripped: int
    subagent_files_merged: int
    total_corrections: int
    total_hard_requirements: int
    total_commands: int
    sessions_by_harness: dict[str, int] = field(default_factory=dict)
    visibility_status_counts: dict[str, int] = field(default_factory=dict)
    read_status_counts: dict[str, int] = field(default_factory=dict)
    injected_signals_removed_by_pattern: dict[str, int] = field(default_factory=dict)
    injected_turns_matched_by_pattern: dict[str, int] = field(default_factory=dict)
    total_prompt_templates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
