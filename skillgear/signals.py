"""Deterministic signal extraction from cleaned, deduplicated sessions."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timezone

from ._text import stemmed_tokens
from .models import InjectedPatternRule, SessionRecord, SignalMatch
from .noise import compile_harness_patterns, strip_harness_injected_text
from .parsers.common import (
    SHELL_CONTROL_TOKENS,
    split_shell_segments,
    strip_shell_grouping_and_controls,
)
from .redact import Redactor

_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bno[,.]?\s+(?:we|you|always|never|don't|do not|use|run)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:you should have|why didn't you|that should have been|instead of\b|"
        r"don't use|do not use|never use|stop using|wrong branch|not like that|"
        r"we always|we never|you forgot to|always run)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:actually,?\s+(?:always|never|we|use|run)|please don't|never push)\b", re.IGNORECASE),
)

_HARD_REQ_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:never|always|must|required before|do not)\s+[a-z0-9_/`.-]{3,}", re.IGNORECASE),
)

_TRIVIAL_COMMANDS = frozenset({
    "ls", "pwd", "cd", "cat", "head", "tail", "echo", "which", "whoami", "id",
    "git status", "git diff", "git log", "git branch", "git add", "git show",
    "git rev-parse", "git remote", "git fetch", "git checkout", "git switch",
    "true", "false", "clear", "env",
})
_TRIVIAL_FIRST_WORDS = frozenset({
    "ls", "pwd", "cd", "cat", "head", "tail", "nl", "less", "more", "echo",
    "printf", "which", "type", "whoami", "id", "stat", "wc", "mkdir", "rm",
    "cp", "mv", "touch", "sleep", "true", "false", "clear", "env", "export",
    "grep", "rg", "find", "fd", "sed", "awk", "xargs", "sort", "uniq",
    "chmod", "chown", "ln", "basename", "dirname", "realpath", "readlink",
    "tee", "cut", "tr",
})
_SUBCOMMAND_REQUIRED_TOOLS = frozenset({"git", "gh", "docker", "kubectl", "cargo", "npm", "pnpm", "yarn", "uv", "pip"})
_GIT_GLOBAL_FLAG_TAKES_ARG = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace"})
_INLINE_INTERPRETERS = frozenset({"python", "python3", "node", "ruby", "perl", "bash", "sh", "zsh"})
_COMMAND_TWO_WORD_SUBS = frozenset({
    "git", "ruff", "cargo", "npm", "pnpm", "yarn", "uv", "pip", "docker", "kubectl", "gh", "make",
})

_DOMAIN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("git", re.compile(r"\b(?:git|commit|sign|gpg|ssh|branch|rebase|merge|pr|pull request|push)\b", re.I)),
    ("testing", re.compile(r"\b(?:pytest|unittest|test|tests|vitest|jest|tox|coverage)\b", re.I)),
    ("lint-build", re.compile(r"\b(?:ruff|flake8|mypy|eslint|lint|format|make|build|cargo|compile)\b", re.I)),
    ("deploy", re.compile(r"\b(?:deploy|release|docker|k8s|kubectl|helm|terraform|prod|staging)\b", re.I)),
    ("security", re.compile(r"\b(?:secret|token|key|auth|credential|redact|permission|sandbox)\b", re.I)),
    ("packaging", re.compile(r"\b(?:pip|uv|venv|pyproject|wheel|npm|pnpm|yarn)\b", re.I)),
)


def classify_domain(text: str) -> str:
    """Classify text into a concise operational domain."""
    for domain, pat in _DOMAIN_RULES:
        if pat.search(text):
            return domain
    return "workflow"


def _slug_from_text(text: str, prefix: str) -> str:
    tokens = sorted(stemmed_tokens(text))
    if not tokens:
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8]
        return f"{prefix}-{digest}"
    return f"{prefix}-" + "-".join(tokens[:4])


_HEADER_KEYWORD_RE = re.compile(
    r"^(?:phase|wave|stage|step|sprint|milestone|mission|task|checkpoint|harness|"
    r"roadmap|gate|remediation|reconciliation|final\b|corrective\b|demo\s+freeze)",
    re.IGNORECASE,
)
_HEADER_CODE_RE = re.compile(r"\b(?:v\d+(?:\.\d+)?|op-\d+[a-z]?|th-\d+|w\d+-[a-z]|pr\s*#\d+)\b", re.IGNORECASE)
_DIRECTIVE_CLAUSE_RE = re.compile(
    r"\b(?:always|never|must|do not|don't|prefer|avoid|instead of|make sure|verify|"
    r"remember to|stop using|should have|required before)\b",
    re.IGNORECASE,
)
_PASTED_WRAPPER_RE = re.compile(r"</?pasted_content(?:\s[^>]*)?>", re.IGNORECASE)


def is_project_or_phase_header(line: str) -> bool:
    """Return True if `line` looks like a standalone project/phase/mission header rather than a rule."""
    cleaned = re.sub(r"\s+", " ", (line or "").lstrip("#*>- ").strip()).strip()
    if not cleaned:
        return False
    if any(pat.search(cleaned) for pat in _CORRECTION_PATTERNS) or any(pat.search(cleaned) for pat in _HARD_REQ_PATTERNS):
        return False
    if _DIRECTIVE_CLAUSE_RE.search(cleaned):
        return False

    words = cleaned.split()
    letters = [ch for ch in cleaned if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0
    if len(letters) >= 4 and len(words) <= 12 and upper_ratio >= 0.72:
        return True
    if _HEADER_KEYWORD_RE.match(cleaned) and len(words) <= 12 and not cleaned.endswith("."):
        return True
    if len(words) <= 10 and (":" in cleaned or " - " in cleaned or f" {chr(0x2014)} " in cleaned or "--" in cleaned) and _HEADER_CODE_RE.search(cleaned):
        return True
    if len(words) <= 8 and ":" in cleaned and not cleaned.endswith("."):
        head = cleaned.split(":", 1)[0].strip()
        if head and len(head.split()) <= 3:
            return True
    return False


def strip_project_headers(text: str) -> str:
    """Remove `<pasted_content>` tags and leading project/phase headers when body lines exist."""
    unwrapped = _PASTED_WRAPPER_RE.sub("", text or "")
    lines = [ln.rstrip() for ln in unwrapped.splitlines()]
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return ""
    idx = 0
    while idx < len(non_empty) and is_project_or_phase_header(non_empty[idx]):
        idx += 1
    remaining = non_empty[idx:] if idx < len(non_empty) else [ln for ln in non_empty if not is_project_or_phase_header(ln)]
    if remaining:
        return "\n".join(remaining).strip()
    return "\n".join(non_empty).strip()


def _normalize_rule_sentence(raw: str, max_len: int = 80) -> str:
    first = re.sub(r"\s+", " ", raw.lstrip("#*- ").strip()).strip()
    sentence = re.split(r"(?<=[.!?])\s+", first, maxsplit=1)[0].strip()
    sentence = re.sub(r"^(?:no|actually|wait)[,:\s]+(?:we\s+)?", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"^(?:you\s+should\s+have|why\s+didn't\s+you|that\s+should\s+have\s+been)\s+", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"^(?:please\s+)?(?:remember|make\s+sure)\s+to\s+", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"<[A-Z0-9_]+(?::[^>\s]+)?>", "<target>", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip(" .,:;-")
    if not sentence:
        sentence = first
    if sentence:
        sentence = sentence[0].upper() + sentence[1:]
    if len(sentence) <= max_len:
        return sentence
    cut = sentence[: max_len - 3].rsplit(" ", 1)[0].rstrip()
    return (cut or sentence[: max_len - 3]).rstrip() + "..."


def _clean_title(text: str, max_len: int = 80) -> str:
    core = strip_project_headers(text)
    lines = [ln.strip() for ln in core.splitlines() if ln.strip()]
    if not lines:
        return "Operational convention"

    # Prefer the dominant correction or hard-requirement line over introductory/project headers.
    non_headers = [ln for ln in lines if not is_project_or_phase_header(ln)] or lines
    for ln in non_headers:
        for seg in re.split(r"(?<=[.!?])\s+", ln):
            if any(pat.search(seg) for pat in _CORRECTION_PATTERNS) or any(pat.search(seg) for pat in _HARD_REQ_PATTERNS):
                cleaned = _normalize_rule_sentence(seg, max_len=max_len)
                if len(cleaned) >= 8:
                    return cleaned

    return _normalize_rule_sentence(non_headers[0], max_len=max_len)


_INTERACTIVE_CORRECTION_LEAD_RE = re.compile(
    r"^\s*(?:no[,.]?\s+(?:we|you|always|never|don't|do not|use|run)\b|"
    r"actually[,.]?\s|you\s+should\s+have\b|why\s+didn't\s+you\b|"
    r"that\s+should\s+have\s+been\b|not\s+like\s+that\b|stop\s+using\b)",
    re.IGNORECASE,
)

_TEMPLATE_LEAD_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:you\s+are\b|act\s+as\b|role\s*:|mission\s*:|goal\s*:|"
    r"objective\s*:|your\s+task\s+is\b|instructions\s*:|context\s*:)",
    re.IGNORECASE,
)


def _is_prompt_template(text: str, turn_index: int) -> bool:
    """Return True if a turn looks like a pasted task/role prompt template rather than a correction."""
    if turn_index != 0 or len(text) < 180:
        return False
    if _INTERACTIVE_CORRECTION_LEAD_RE.match(text):
        return False
    if _TEMPLATE_LEAD_RE.match(text):
        return True
    headings = len(re.findall(r"(?m)^#{1,4}\s+\S+", text))
    bullets = len(re.findall(r"(?m)^(?:[-*]|\d+\.)\s+\S+", text))
    has_keywords = bool(
        re.search(
            r"\b(?:handoff|role|checklist|workflow|procedure|instructions|runbook|mission|goal|audit)\b",
            text,
            re.I,
        )
    )
    if (headings >= 2 and bullets >= 2) or (has_keywords and (headings >= 1 or bullets >= 2)):
        return True
    return len(text) >= 350 and (text.count("\n") >= 2 or bullets >= 2)


def is_recurring_template_candidate(text: str, turn_index: int) -> bool:
    """Return True if a cleaned user turn is eligible for cross-session template matching."""
    stripped = (text or "").strip()
    if len(stripped) < 160:
        return False
    if _INTERACTIVE_CORRECTION_LEAD_RE.match(stripped) and turn_index > 0:
        return False
    return turn_index == 0 or len(stripped) >= 240


def normalize_template_fingerprint(text: str) -> str:
    """Compute a normalized fingerprint ignoring formatting whitespace and placeholders."""
    cleaned = re.sub(r"<[A-Z0-9_]+(?::[^>\s]+)?>", "<T>", (text or "").lower())
    cleaned = re.sub(r"\b\d+\b", "N", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return hashlib.sha256(cleaned.encode("utf-8", errors="replace")).hexdigest()[:16]


_CMD_TITLE_PREFIX_RE = re.compile(
    r"^(?:standardize\s+[a-z0-9-]+\s+command|run\s+standard\s+command)\s*:\s*",
    re.IGNORECASE,
)


def _split_normalized_steps(norm_cmd: str) -> list[list[str]]:
    """Split a normalized command string on `->` and shell separators into clean token lists."""
    steps: list[list[str]] = []
    for chunk in re.split(r"\s*->\s*", norm_cmd or ""):
        for seg in split_shell_segments(chunk):
            stripped = strip_shell_grouping_and_controls(seg)
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split() if p.strip()]
            while parts and parts[0].lower() in ("do", "then", "else", "elif", "if", "while", "until", "!", "(", "{"):
                parts.pop(0)
            while parts and parts[-1].lower() in ("done", "fi", "esac", "&&", "||", "|", ";", ")", "}", "-", "--"):
                parts.pop()
            if not parts:
                continue
            first_low = parts[0].lower()
            if first_low in SHELL_CONTROL_TOKENS or parts[0][0] in "-&|;<>()[]{}'\"$":
                continue
            steps.append(parts)
    return steps


def is_shell_syntax_only(text: str) -> bool:
    """Return True when a command or title contains only shell control keywords/operators."""
    body = _CMD_TITLE_PREFIX_RE.sub("", (text or "").strip())
    if not body:
        return True
    toks = [
        tok.strip("()[]{}.,;:'\"")
        for tok in re.split(r"\s+", body)
        if tok.strip("()[]{}.,;:'\"")
    ]
    if not toks:
        return True
    non_syntax = [
        tok
        for tok in toks
        if tok.lower() not in SHELL_CONTROL_TOKENS and tok.lower() not in ("cd", "export", "set", "eval", "source")
    ]
    return len(non_syntax) == 0


def _extract_tool_step_key(parts: list[str]) -> str:
    """Extract canonical `tool [subcommand]` step key, returning '' for plumbing or syntax."""
    if not parts:
        return ""
    first = parts[0].lower()
    if (
        first in _TRIVIAL_FIRST_WORDS
        or first in SHELL_CONTROL_TOKENS
        or first.startswith(("<", "[", "{", "\"", "'", "-", "$"))
    ):
        return ""
    if first in _INLINE_INTERPRETERS and (len(parts) == 1 or parts[1] in ("-", "-c", "-e")):
        return ""

    if first == "git":
        sub = ""
        idx = 1
        while idx < len(parts):
            tok = parts[idx]
            if tok in _GIT_GLOBAL_FLAG_TAKES_ARG and idx + 1 < len(parts):
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            sub = tok.lower()
            break
        if not sub or sub in SHELL_CONTROL_TOKENS or f"git {sub}" in _TRIVIAL_COMMANDS:
            return ""
        step_key = f"git {sub}"
        if sub == "commit" and "-S" in parts[idx + 1:]:
            step_key = f"{step_key} -S"
        return step_key

    if first in ("python", "python3") and len(parts) >= 3 and parts[1] == "-m":
        mod = parts[2]
        if mod in ("pytest", "ruff") and len(parts) >= 4 and parts[3] in ("-ra", "-q", "check"):
            return f"{mod} {parts[3]}"
        return mod

    if first in _COMMAND_TWO_WORD_SUBS:
        if len(parts) >= 2 and not parts[1].startswith("-") and parts[1].lower() not in SHELL_CONTROL_TOKENS:
            return f"{parts[0]} {parts[1]}"
        if first in _SUBCOMMAND_REQUIRED_TOOLS:
            return ""

    if len(parts) >= 2 and parts[1] in ("-ra", "-q", "-v", "check", "test", "build", "lint"):
        return f"{parts[0]} {parts[1]}"
    return parts[0]


def is_plumbing_command(norm_cmd: str) -> bool:
    """Return True if `norm_cmd` is plumbing, shell syntax only, an interpreter heredoc, or inline script noise."""
    cleaned = (norm_cmd or "").strip()
    if not cleaned or cleaned == "__HEREDOC_NON_SKILL__" or "<<" in cleaned:
        return True
    if is_shell_syntax_only(cleaned):
        return True

    steps = _split_normalized_steps(cleaned)
    if not steps:
        return True

    meaningful = 0
    for parts in steps:
        first = parts[0].lower()
        lower = " ".join(p.lower() for p in parts)
        if lower in _TRIVIAL_COMMANDS or first in _TRIVIAL_FIRST_WORDS or first in SHELL_CONTROL_TOKENS:
            continue
        if first in _INLINE_INTERPRETERS and (len(parts) == 1 or parts[1] in ("-", "-c", "-e")):
            return True
        if not _extract_tool_step_key(parts):
            continue
        meaningful += 1
    return meaningful == 0


def canonical_command_key(norm_cmd: str) -> str:
    """Reduce a normalized command or sequence to clean `tool [subcommand]` step keys joined by ` -> `."""
    cleaned = (norm_cmd or "").strip()
    if not cleaned or cleaned == "__HEREDOC_NON_SKILL__" or "<<" in cleaned:
        return ""
    step_keys: list[str] = []
    for parts in _split_normalized_steps(cleaned):
        step_key = _extract_tool_step_key(parts)
        if step_key and step_key not in step_keys:
            step_keys.append(step_key)
    return " -> ".join(step_keys[:4])


def _extract_turn_text_signals(
    redacted_turn: str,
    turn_index: int,
    turn_timestamp: float | None,
    session: SessionRecord,
    redacted_cwd: str | None,
    *,
    force_prompt_template: bool = False,
) -> list[SignalMatch]:
    cleaned_body = strip_project_headers(redacted_turn)
    if not cleaned_body:
        return []
    out: list[SignalMatch] = []

    if force_prompt_template or _is_prompt_template(cleaned_body, turn_index):
        domain = classify_domain(cleaned_body)
        key = _slug_from_text(cleaned_body, f"tpl-{domain}")
        out.append(
            SignalMatch(
                signal_type="prompt_template",
                candidate_key=key,
                title=_clean_title(cleaned_body),
                domain=domain,
                harness=session.harness,
                profile=session.profile,
                session_id=session.session_id,
                timestamp=turn_timestamp or session.started_at,
                excerpt=cleaned_body[:220],
                ai_got_it_wrong_by_default=False,
                cwd=redacted_cwd,
            )
        )
        return out

    if any(pat.search(cleaned_body) for pat in _CORRECTION_PATTERNS):
        domain = classify_domain(cleaned_body)
        key = _slug_from_text(cleaned_body, f"corr-{domain}")
        out.append(
            SignalMatch(
                signal_type="correction",
                candidate_key=key,
                title=_clean_title(cleaned_body),
                domain=domain,
                harness=session.harness,
                profile=session.profile,
                session_id=session.session_id,
                timestamp=turn_timestamp or session.started_at,
                excerpt=cleaned_body[:220],
                ai_got_it_wrong_by_default=True,
                cwd=redacted_cwd,
            )
        )
        return out

    if any(pat.search(cleaned_body) for pat in _HARD_REQ_PATTERNS):
        domain = classify_domain(cleaned_body)
        key = _slug_from_text(cleaned_body, f"req-{domain}")
        out.append(
            SignalMatch(
                signal_type="hard_requirement",
                candidate_key=key,
                title=_clean_title(cleaned_body),
                domain=domain,
                harness=session.harness,
                profile=session.profile,
                session_id=session.session_id,
                timestamp=turn_timestamp or session.started_at,
                excerpt=cleaned_body[:220],
                ai_got_it_wrong_by_default=False,
                cwd=redacted_cwd,
            )
        )
    return out


def extract_session_signals(
    session: SessionRecord,
    redactor: Redactor,
    *,
    min_command_repeat_in_session: int = 1,
    compiled_injected_patterns: dict[str, list[tuple[InjectedPatternRule, re.Pattern[str]]]] | None = None,
    injected_signals_removed: Counter[str] | None = None,
    injected_turns_matched: Counter[str] | None = None,
    recurring_template_turns: set[tuple[str, str, int]] | None = None,
) -> list[SignalMatch]:
    """Extract sanitized deterministic signals from a single active `SessionRecord`."""
    if session.is_duplicate or session.unreadable_reason:
        return []

    compiled = (
        compile_harness_patterns()
        if compiled_injected_patterns is None
        else compiled_injected_patterns
    )
    signals: list[SignalMatch] = []
    seen_keys: set[tuple[str, str]] = set()
    redacted_cwd = redactor.redact_path(session.cwd) if session.cwd else None

    for turn in session.user_turns():
        force_tpl = (
            recurring_template_turns is not None
            and (session.harness, session.session_id, turn.index) in recurring_template_turns
        )
        cleaned_raw, matched_steps = strip_harness_injected_text(turn.text, session.harness, compiled)
        if matched_steps:
            prev_raw = turn.text
            for pattern_id, after_raw in matched_steps:
                if injected_turns_matched is not None:
                    injected_turns_matched[pattern_id] += 1
                if injected_signals_removed is not None:
                    before_sigs = _extract_turn_text_signals(
                        redactor.redact_text(prev_raw).text,
                        turn.index,
                        turn.timestamp,
                        session,
                        redacted_cwd,
                        force_prompt_template=force_tpl,
                    )
                    after_sigs = _extract_turn_text_signals(
                        redactor.redact_text(after_raw).text,
                        turn.index,
                        turn.timestamp,
                        session,
                        redacted_cwd,
                        force_prompt_template=force_tpl,
                    )
                    before_pairs = {(s.signal_type, s.candidate_key) for s in before_sigs}
                    after_pairs = {(s.signal_type, s.candidate_key) for s in after_sigs}
                    removed_n = len(before_pairs - after_pairs)
                    if removed_n > 0:
                        injected_signals_removed[pattern_id] += removed_n
                prev_raw = after_raw

        redacted_turn = redactor.redact_text(cleaned_raw).text
        if not redacted_turn:
            continue

        for sig in _extract_turn_text_signals(
            redacted_turn,
            turn.index,
            turn.timestamp,
            session,
            redacted_cwd,
            force_prompt_template=force_tpl,
        ):
            pair = (sig.signal_type, sig.candidate_key)
            if pair not in seen_keys:
                seen_keys.add(pair)
                signals.append(sig)

    cmd_counts: Counter[str] = Counter()
    cmd_sample: dict[str, str] = {}
    for ce in session.commands:
        norm = ce.normalized_command.strip()
        if is_plumbing_command(norm):
            continue
        cmd_key = canonical_command_key(norm)
        if not cmd_key or is_plumbing_command(cmd_key):
            continue
        cmd_key_red = redactor.redact_text(cmd_key).text
        cmd_counts[cmd_key_red] += 1
        cmd_sample.setdefault(cmd_key_red, redactor.redact_text(cmd_key).text[:160])

    for cmd_key_red, count in cmd_counts.items():
        if count < min_command_repeat_in_session:
            continue
        domain = classify_domain(cmd_key_red)
        key = _slug_from_text(cmd_key_red, f"cmd-{domain}")
        if ("repeated_command", key) not in seen_keys:
            seen_keys.add(("repeated_command", key))
            signals.append(
                SignalMatch(
                    signal_type="repeated_command",
                    candidate_key=key,
                    title=f"Run standard command: {cmd_key_red}",
                    domain=domain,
                    harness=session.harness,
                    profile=session.profile,
                    session_id=session.session_id,
                    timestamp=session.started_at,
                    excerpt=f"Executed `{cmd_sample[cmd_key_red]}` ({count}x in session)",
                    ai_got_it_wrong_by_default=False,
                    command=cmd_key_red,
                    cwd=redacted_cwd,
                )
            )

    return signals


def format_date(ts: float | None) -> str:
    """Format epoch seconds as `YYYY-MM-DD`, or `unknown-date` when missing."""
    if ts is None:
        return "unknown-date"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
