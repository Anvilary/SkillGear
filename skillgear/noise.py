"""Strip injected skill catalogs, harness wrappers, and compaction noise from transcripts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import InjectedPatternRule

# XML-like system/prompt injection tags emitted by Claude Code, Codex, Antigravity, and Pi.
_STRIP_BLOCKS: tuple[str, ...] = (
    "skills",
    "available_skills",
    "skills_instructions",
    "user_rules",
    "system-reminder",
    "identity",
    "artifacts",
    "conversation_transcript",
    "guidelines",
    "communication_style",
    "slash_commands",
    "messaging",
    "mcp_servers",
    "subagents",
    "cli_overrides",
    "user_information",
    "environment_context",
    "INSTRUCTIONS",
    "permissions instructions",
    "collaboration_mode",
    "available-deferred-tools",
    "local-command-caveat",
    "local-command-stdout",
    "task-notification",
    "ADDITIONAL_METADATA",
    "compaction_summary",
    "compact-summary",
    "conversation_summary",
)

_SKILL_CATALOG_TAGS = frozenset({"skills", "available_skills", "skills_instructions"})

_BLOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        tag,
        re.compile(
            rf"<{re.escape(tag)}(?:\s[^>]*)?>[\s\S]*?</{re.escape(tag)}>",
            re.IGNORECASE,
        ),
    )
    for tag in _STRIP_BLOCKS
)

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*([\s\S]*?)\s*</USER_REQUEST>", re.IGNORECASE)
_PASTED_CONTENT_TAG_RE = re.compile(r"</?pasted_content(?:\s[^>]*)?>", re.IGNORECASE)
_COMMAND_NAME_RE = re.compile(r"<command-name>\s*/?([A-Za-z0-9_.:-]+)\s*</command-name>")
_SKILL_XML_NAME_RE = re.compile(r"<skill\b[^>]*>[\s\S]*?<name>\s*([A-Za-z0-9_.:-]+)\s*</name>", re.IGNORECASE)
_SKILL_BULLET_RE = re.compile(
    r"^\s*[-*]\s+`?([A-Za-z0-9_.:-]+)`?\s*(?:\([^)]*SKILL\.md\)|:|\s-\s)",
    re.MULTILINE,
)
_SKILL_FILE_LINE_RE = re.compile(
    r"^\s*[-*]\s+([A-Za-z0-9_.:-]+)\s*[:(].*?(?:SKILL\.md|/skills/)",
    re.MULTILINE,
)
_SKILL_PATH_RE = re.compile(
    r"(?:^|[\s'\"`(=:])(?:[^\s'\"`]+/)?(?:skills|builtin/skills)/([A-Za-z0-9_.:-]+)/SKILL\.md\b"
)

_AGENTS_BLOCK_RE = re.compile(
    r"(?ms)^#\s*AGENTS\.md instructions for .*?(?=\n(?:#[^#]|\Z)|\Z)"
)
_COMPACTION_PREFIXES: tuple[str, ...] = (
    "this session is being continued from a previous conversation",
    "summary of previous conversation",
    "compact summary:",
    "conversation compacted:",
    "context compacted:",
)
_AVAILABLE_SKILLS_HEADER_RE = re.compile(
    r"(?ms)^(?:#{1,3}\s*(?:Available skills|Skills)\b|The following skills are available[^\n]*:)\n"
    r"(?:[ \t]*[-*][^\n]*(?:\n|$))+",
    re.IGNORECASE,
)


def default_harness_injected_patterns() -> dict[str, list[InjectedPatternRule]]:
    """Return built-in configurable non-user wrapper rules per harness."""
    return {
        "codex": [
            InjectedPatternRule(
                name="codex_approval_history",
                pattern=r"(?is)\A\s*The following is the Codex agent history\b",
                mode="drop_turn",
                description="Codex Guardian approval-history review prompt injected as a user message.",
            ),
            InjectedPatternRule(
                name="codex_internal_context",
                pattern=r"(?is)<codex_internal_context(?:\s[^>]*)?>[\s\S]*?(?:</codex_internal_context>|\Z)",
                mode="strip_block",
                description="Codex internal orchestration context block.",
            ),
            InjectedPatternRule(
                name="codex_apply_patch_warning",
                pattern=r"(?im)^\s*Warning:\s*apply_patch\s+was\s+requested\s+via\s+(?:exec_command|shell_command|shell)\b[^\n]*(?:\n|$)",
                mode="strip_block",
                description="Codex apply_patch via exec_command/shell_command harness warning.",
            ),
            InjectedPatternRule(
                name="codex_turn_aborted",
                pattern=r"(?is)<turn_aborted(?:\s[^>]*)?>[\s\S]*?(?:</turn_aborted>|\Z)",
                mode="strip_block",
                description="Codex turn-interrupted notification wrapper.",
            ),
            InjectedPatternRule(
                name="codex_recommended_plugins",
                pattern=r"(?is)<recommended_plugins(?:\s[^>]*)?>[\s\S]*?(?:</recommended_plugins>|\Z)",
                mode="strip_block",
                description="Codex recommended plugins injection block.",
            ),
            InjectedPatternRule(
                name="codex_subagent_notification",
                pattern=r"(?is)<subagent_notification(?:\s[^>]*)?>[\s\S]*?(?:</subagent_notification>|\Z)",
                mode="strip_block",
                description="Codex subagent notification payload wrapper.",
            ),
            InjectedPatternRule(
                name="codex_skill_wrapper",
                pattern=r"(?is)<skill(?:\s[^>]*)?>[\s\S]*?(?:</skill>|\Z)",
                mode="strip_block",
                description="Codex injected skill definition block.",
            ),
            InjectedPatternRule(
                name="codex_user_action_wrapper",
                pattern=r"(?is)<user_action(?:\s[^>]*)?>[\s\S]*?(?:</user_action>|\Z)",
                mode="strip_block",
                description="Codex harness user_action event wrapper.",
            ),
            InjectedPatternRule(
                name="codex_command_wrapper",
                pattern=r"(?is)<command-(?:message|name)(?:\s[^>]*)?>[\s\S]*?</command-(?:message|name)>",
                mode="strip_block",
                description="Codex slash-command wrapper tags.",
            ),
        ],
        "claude": [
            InjectedPatternRule(
                name="claude_command_wrapper",
                pattern=r"(?is)<command-(?:message|name)(?:\s[^>]*)?>[\s\S]*?</command-(?:message|name)>",
                mode="strip_block",
                description="Claude slash-command invocation wrapper tags.",
            ),
            InjectedPatternRule(
                name="claude_system_interrupt",
                pattern=r"(?im)^\s*\[Request interrupted by user[^\]]*\][^\n]*(?:\n|$)",
                mode="strip_block",
                description="Claude harness interrupt marker.",
            ),
        ],
        "antigravity-cli": [
            InjectedPatternRule(
                name="agy_tool_result_wrapper",
                pattern=r"(?is)<freehand_tool_result(?:\s[^>]*)?>[\s\S]*?</freehand_tool_result>",
                mode="strip_block",
                description="Antigravity tool-result wrapper inside turn text.",
            ),
        ],
        "pi": [],
    }


def compile_harness_patterns(
    patterns_by_harness: dict[str, list[InjectedPatternRule]] | None = None,
    *,
    warnings: list[str] | None = None,
) -> dict[str, list[tuple[InjectedPatternRule, re.Pattern[str]]]]:
    """Compile enabled per-harness injected-content regex rules."""
    source = default_harness_injected_patterns() if patterns_by_harness is None else patterns_by_harness
    compiled: dict[str, list[tuple[InjectedPatternRule, re.Pattern[str]]]] = {}
    for harness, rules in source.items():
        bucket: list[tuple[InjectedPatternRule, re.Pattern[str]]] = []
        for rule in rules:
            if not rule.enabled or not rule.pattern:
                continue
            try:
                bucket.append((rule, re.compile(rule.pattern)))
            except re.error as exc:
                if warnings is not None:
                    warnings.append(f"Invalid harness_injected_patterns regex '{rule.name}' for '{harness}': {exc}")
        compiled[harness] = bucket
    return compiled


def strip_harness_injected_text(
    text: str,
    harness: str,
    compiled_patterns: dict[str, list[tuple[InjectedPatternRule, re.Pattern[str]]]] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Strip configurable harness-injected wrappers from `text` before mining.

    Returns `(cleaned_text, step_snapshots)` where each matched step records
    `(pattern_id, text_after_this_step)` as `(f"{harness}:{rule.name}", working_text)`.
    """
    if not text:
        return "", []
    text = _PASTED_CONTENT_TAG_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return "", []
    compiled = compile_harness_patterns() if compiled_patterns is None else compiled_patterns
    rules = list(compiled.get(harness, ())) + list(compiled.get("*", ())) + list(compiled.get("all", ()))
    if not rules:
        return text, []

    working = text
    matched: list[tuple[str, str]] = []
    for rule, pat in rules:
        if not working:
            break
        if rule.mode == "drop_turn":
            if pat.search(working):
                matched.append((f"{harness}:{rule.name}", ""))
                return "", matched
            continue
        updated, count = pat.subn("", working)
        if count > 0:
            working = re.sub(r"\n{3,}", "\n\n", updated).strip()
            matched.append((f"{harness}:{rule.name}", working))
    return working, matched


@dataclass(frozen=True)
class CleanPromptResult:
    """Cleaned prompt text along with catalog visibility and stripped-noise counters."""

    text: str
    visible_skills: list[str]
    catalog_detected: bool
    catalog_blocks_stripped: int
    is_compaction: bool


def extract_visible_skills_from_text(text: str) -> tuple[list[str], bool]:
    """Detect and parse an injected skill catalog block inside raw text.

    Returns `(skill_names, catalog_detected)`.
    """
    if not text:
        return [], False

    found: list[str] = []
    detected = False

    def _add(name: str) -> None:
        cleaned = name.strip().rstrip(":")
        if cleaned and cleaned not in found:
            found.append(cleaned)

    for tag in _SKILL_CATALOG_TAGS:
        pat = re.compile(
            rf"<{re.escape(tag)}(?:\s[^>]*)?>([\s\S]*?)</{re.escape(tag)}>",
            re.IGNORECASE,
        )
        for m in pat.finditer(text):
            detected = True
            block = m.group(1)
            for xm in _SKILL_XML_NAME_RE.finditer(block):
                _add(xm.group(1))
            for bm in _SKILL_BULLET_RE.finditer(block):
                _add(bm.group(1))
            for pm in _SKILL_PATH_RE.finditer(block):
                _add(pm.group(1))

    # Also check <system-reminder> or markdown headings listing available skills
    for rem in re.finditer(r"<system-reminder>([\s\S]*?)</system-reminder>", text, re.IGNORECASE):
        body = rem.group(1)
        if re.search(r"available\s+skills|skills\s+are\s+available|SKILL\.md", body, re.IGNORECASE):
            detected = True
            for bm in _SKILL_BULLET_RE.finditer(body):
                _add(bm.group(1))
            for pm in _SKILL_PATH_RE.finditer(body):
                _add(pm.group(1))

    for hdr in _AVAILABLE_SKILLS_HEADER_RE.finditer(text):
        detected = True
        block = hdr.group(0)
        for bm in _SKILL_BULLET_RE.finditer(block):
            _add(bm.group(1))
        for fm in _SKILL_FILE_LINE_RE.finditer(block):
            _add(fm.group(1))
        for pm in _SKILL_PATH_RE.finditer(block):
            _add(pm.group(1))

    return found, detected


def extract_read_skills_from_text(text: str) -> list[str]:
    """Extract skill names whose `SKILL.md` path appears in `text`."""
    if not text:
        return []
    out: list[str] = []
    for m in _SKILL_PATH_RE.finditer(text):
        name = m.group(1).strip()
        if name and name not in out:
            out.append(name)
    return out


def extract_command_skill_name(text: str) -> str | None:
    """Extract `<command-name>` skill invocation name when present."""
    m = _COMMAND_NAME_RE.search(text or "")
    return m.group(1).strip() if m else None


def is_compaction_text(text: str) -> bool:
    """Return True if `text` is a harness compaction summary or continuation preamble."""
    if not text:
        return False
    stripped = text.strip()
    lower = stripped.lower()
    if any(lower.startswith(prefix) for prefix in _COMPACTION_PREFIXES):
        return True
    if "<compaction_summary>" in lower or "<compact-summary>" in lower or "<conversation_summary>" in lower:
        return True
    return False


def clean_prompt_text(raw_text: str) -> CleanPromptResult:
    """Extract visible skills, strip injected catalogs/wrappers/compaction, return clean text."""
    if not raw_text:
        return CleanPromptResult(
            text="",
            visible_skills=[],
            catalog_detected=False,
            catalog_blocks_stripped=0,
            is_compaction=False,
        )

    visible_skills, catalog_detected = extract_visible_skills_from_text(raw_text)
    is_compaction = is_compaction_text(raw_text)

    # Strip injected catalogs/wrappers on the full payload first so outer blocks are counted,
    # while preserving `<USER_REQUEST>` content for extraction right afterwards.
    working = raw_text
    catalog_blocks_stripped = 0
    for tag, pat in _BLOCK_PATTERNS:
        working, n = pat.subn("", working)
        if n and (tag in _SKILL_CATALOG_TAGS or tag in ("system-reminder", "user_rules", "INSTRUCTIONS")):
            catalog_blocks_stripped += n

    req_match = _USER_REQUEST_RE.search(working)
    if req_match:
        working = req_match.group(1)

    working, n_hdr = _AVAILABLE_SKILLS_HEADER_RE.subn("", working)
    catalog_blocks_stripped += n_hdr

    working, n_agents = _AGENTS_BLOCK_RE.subn("", working)
    catalog_blocks_stripped += n_agents

    working = _PASTED_CONTENT_TAG_RE.sub("", working)

    # Collapse excess blank lines left behind after stripping injected blocks
    cleaned = re.sub(r"\n{3,}", "\n\n", working).strip()

    if is_compaction_text(cleaned):
        is_compaction = True
        cleaned = ""

    return CleanPromptResult(
        text=cleaned,
        visible_skills=visible_skills,
        catalog_detected=catalog_detected,
        catalog_blocks_stripped=catalog_blocks_stripped,
        is_compaction=is_compaction,
    )
