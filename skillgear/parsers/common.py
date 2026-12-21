"""Shared streaming JSONL helpers, command normalization, and timestamp utilities."""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

# Allow multi-MB completed command records while bounding single-line allocation.
MAX_LINE_BYTES = 32 * 1024 * 1024
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_ENV_PREFIX_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"[^\"]*\"|\S+)\s+)+")
_CD_PREFIX_RE = re.compile(r"^(?:cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*(?:&&|;)\s*)+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SKILL_READ_CMD_RE = re.compile(
    r"\b(?:cat|head|tail|less|more|sed|awk|bat|nl|grep|rg|python3?)\b"
)


@dataclass
class JsonlReadStats:
    """Counts lines skipped during bounded streaming JSONL parsing."""

    oversized_lines_skipped: int = 0
    invalid_json_lines_skipped: int = 0


def iter_jsonl_records(
    path: Path,
    *,
    max_line_bytes: int = MAX_LINE_BYTES,
    stats: JsonlReadStats | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream valid JSON object rows from a JSONL file without loading the whole file."""
    try:
        with path.open("rb") as fh:
            while True:
                raw = fh.readline(max_line_bytes + 1)
                if not raw:
                    break
                if len(raw) > max_line_bytes and not raw.endswith(b"\n"):
                    # Drain oversized snapshot/blob line without allocating unbounded memory.
                    if stats is not None:
                        stats.oversized_lines_skipped += 1
                    while True:
                        chunk = fh.read(65536)
                        if not chunk or b"\n" in chunk:
                            break
                    continue
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    if stats is not None:
                        stats.invalid_json_lines_skipped += 1
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError:
        return


def parse_timestamp(value: Any) -> float | None:
    """Parse ISO-8601 strings or epoch seconds/milliseconds into Unix epoch seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if num > 1e12:
            return num / 1000.0
        return num if num > 0 else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.isdigit():
            return parse_timestamp(int(raw))
        try:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            return datetime.fromisoformat(iso).timestamp()
        except ValueError:
            return None
    return None


def safe_session_id(candidate: Any, fallback: str) -> str:
    """Return a safe session identifier string."""
    if isinstance(candidate, str):
        cleaned = candidate.strip()
        if _SAFE_ID_RE.match(cleaned):
            return cleaned
    return re.sub(r"[^A-Za-z0-9_.-]", "_", fallback)[:128] or "session"


def text_from_content(content: Any) -> str:
    """Extract concatenated text from string or block-list message payloads."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                btype = item.get("type")
                if btype in (None, "text", "input_text", "output_text"):
                    txt = item.get("text")
                    if isinstance(txt, str) and txt:
                        parts.append(txt)
            elif isinstance(item, str) and item:
                parts.append(item)
        return "\n".join(parts)
    return ""


_SHELL_WRAPPERS = frozenset({"bash", "sh", "zsh", "dash"})
_HEREDOC_INTERPRETER_RE = re.compile(
    r"(?:^|[;&|\s])(?:[^\s;&|]+/)?(?:python[0-9.]*|node|ruby|perl|bash|sh|zsh|cat|tee)\b[^;\n]*<<\s*['\"]?[A-Za-z0-9_]+"
)
_SHELL_CONTROL_PREFIX_WORDS = frozenset({"do", "then", "else", "elif", "if", "while", "until"})
_SHELL_LOOP_HEADER_RE = re.compile(r"^(?:for\s+[A-Za-z_][A-Za-z0-9_]*\b(?:\s+in\b.*)?|case\s+.+\s+in)\s*$", re.IGNORECASE)
SHELL_CONTROL_TOKENS = frozenset({
    "for", "in", "do", "done", "if", "then", "else", "elif", "fi",
    "while", "until", "case", "esac", "select", "function", "coproc",
    "[", "[[", "]", "]]", "test", "read", "!", "(", ")", "{", "}", ";;",
    "&&", "||", "|", ";", "&", "-", "--", "->",
})


def split_shell_segments(text: str) -> list[str]:
    return _split_shell_segments(text)


def strip_shell_grouping_and_controls(seg: str) -> str:
    return _strip_shell_grouping_and_controls(seg)
_REDIR_ONLY_RE = re.compile(r"^(?:\d*[<>]+(?:&\d+|&-)?|&\d+)$")


def _split_shell_segments(text: str) -> list[str]:
    """Split shell statements on top-level `&&`, `||`, `;`, `|`, and newlines without breaking quotes."""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and quote != "'":
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch in ("'", '"'):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            buf.append(ch)
            i += 1
            continue
        if quote is None:
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 1
                continue
            if ch == "&" and i + 1 < n and text[i + 1] == "&":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 2
                continue
            if ch == "|":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf.clear()
                i += 2 if (i + 1 < n and text[i + 1] == "|") else 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _strip_shell_grouping_and_controls(seg: str) -> str:
    """Strip subshell parens/braces and leading shell control keywords from a segment."""
    cur = seg.strip()
    for _ in range(6):
        prev = cur
        while cur and cur[0] in ("(", "{", "!"):
            cur = cur[1:].strip()
        while cur and cur[-1] in (")", "}", ";"):
            # Trim unmatched closing parens/braces left behind by split subshells.
            if cur[-1] == ")" and cur.count(")") > cur.count("("):
                cur = cur[:-1].strip()
            elif cur[-1] == "}" and cur.count("}") > cur.count("{"):
                cur = cur[:-1].strip()
            elif cur[-1] == ";":
                cur = cur[:-1].strip()
            else:
                break
        if _SHELL_LOOP_HEADER_RE.match(cur):
            return ""
        parts = cur.split(None, 1)
        if parts and parts[0].lower() in _SHELL_CONTROL_PREFIX_WORDS:
            cur = parts[1].strip() if len(parts) > 1 else ""
        if cur == prev:
            break
    return cur


def _unwrap_shell_command(cmd: str) -> str:
    """Recursively unwrap `env ...` and `bash/sh/zsh -lc '...'` wrappers."""
    current = (cmd or "").strip()
    for _ in range(4):
        if not current:
            break
        current = _CD_PREFIX_RE.sub("", current).strip()
        current = _ENV_PREFIX_RE.sub("", current).strip()
        try:
            tokens = shlex.split(current)
        except ValueError:
            break
        if not tokens:
            break

        exe = os.path.basename(tokens[0]).lower()
        if exe == "env":
            idx = 1
            while idx < len(tokens) and (tokens[idx].startswith("-") or "=" in tokens[idx]):
                if tokens[idx] in ("-u", "-C", "-S") and idx + 1 < len(tokens):
                    idx += 2
                else:
                    idx += 1
            if idx < len(tokens):
                current = shlex.join(tokens[idx:])
                continue
            break

        if exe in _SHELL_WRAPPERS and len(tokens) >= 3:
            # Handle `bash -lc '...'`, `bash -l -c '...'`, `sh -c '...'`
            idx = 1
            saw_c = False
            while idx < len(tokens) and tokens[idx].startswith("-"):
                flag = tokens[idx]
                if "c" in flag[1:]:
                    saw_c = True
                    idx += 1
                    break
                if flag == "-o" and idx + 1 < len(tokens):
                    idx += 2
                    continue
                idx += 1
            if saw_c and idx < len(tokens):
                current = tokens[idx].strip()
                continue
        break
    return current


def _is_setup_segment(seg: str) -> bool:
    low = seg.strip().lower()
    if not low:
        return True
    if low in ("cd", "pushd", "popd", "true", "false", ":"):
        return True
    if low.startswith(("cd ", "pushd ", "popd ", "set -", "set +", "umask ", "export ", "unset ", "source ", ". ")):
        return True
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", low):
        return True
    return False


def _normalize_single_segment(seg: str) -> str:
    seg = _strip_shell_grouping_and_controls(seg)
    seg = _CD_PREFIX_RE.sub("", seg.strip())
    seg = _ENV_PREFIX_RE.sub("", seg)
    seg = _strip_shell_grouping_and_controls(seg)
    seg = _MULTI_SPACE_RE.sub(" ", seg).strip()
    if not seg or _is_setup_segment(seg):
        return ""
    if _HEREDOC_INTERPRETER_RE.search(seg):
        return "__HEREDOC_NON_SKILL__"
    try:
        tokens = shlex.split(seg)
    except ValueError:
        tokens = seg.split()
    if not tokens:
        return ""

    exe = tokens[0].lstrip("({!")
    exe_low = exe.lower()
    if not exe or exe_low in SHELL_CONTROL_TOKENS or exe[0] in "-&|;<>()[]{}'\"$":
        return ""
    if "/" in exe:
        base = os.path.basename(exe)
        if base in ("pytest", "ruff", "mypy", "python", "python3", "uv", "pip", "make", "git", "npm", "pnpm", "cargo", "docker", "kubectl"):
            exe = base
        elif exe.startswith(("/home/", "/Users/", "/tmp/", ".venv/", "venv/")):
            exe = base
    exe_low = exe.lower()
    if not exe or exe_low in SHELL_CONTROL_TOKENS or exe[0] in "-&|;<>()[]{}'\"$":
        return ""
    tokens[0] = exe

    # Keep tool + subcommand + short structural flags; drop path/target arguments,
    # redirections, shell syntax tokens, and variable expansions.
    kept: list[str] = [tokens[0]]
    skip_next = False
    for tok in tokens[1:]:
        if skip_next:
            skip_next = False
            continue
        cleaned_tok = tok.rstrip(")}") if tok.endswith((")", "}")) and "(" not in tok and "{" not in tok else tok
        if not cleaned_tok:
            continue
        if cleaned_tok in (">", ">>", "<", "<<<", "1>", "1>>", "2>", "2>>", "&>", "&>>"):
            skip_next = True
            continue
        if exe_low in ("git", "make") and cleaned_tok == "-C":
            skip_next = True
            continue
        if _REDIR_ONLY_RE.match(cleaned_tok) or cleaned_tok.lower() in SHELL_CONTROL_TOKENS:
            continue
        if cleaned_tok.startswith(("/home/", "/Users/", "/tmp/", "./", "../", "$")) or "/" in cleaned_tok:
            continue
        if cleaned_tok.startswith("<") and cleaned_tok.endswith(">"):
            continue
        kept.append(cleaned_tok)
        if len(kept) >= 5:
            break
    return " ".join(kept)


def normalize_command(command: str) -> str:
    """Canonicalize a shell command by unwrapping shell wrappers and extracting tool/subcommand steps.

    - Unwraps `bash/sh/zsh -lc '...'` and `env ...` prefixes.
    - Marks inline interpreter heredocs (`python3 - <<PY`, `node <<EOF`, etc.) as non-skill.
    - Strips shell control words/operators and preserves multi-tool sequences as `step1 -> step2`.
    """
    cmd = (command or "").strip()
    if not cmd:
        return ""
    if _HEREDOC_INTERPRETER_RE.search(cmd):
        return "__HEREDOC_NON_SKILL__"

    unwrapped = _unwrap_shell_command(cmd)
    if not unwrapped:
        return ""
    if _HEREDOC_INTERPRETER_RE.search(unwrapped):
        return "__HEREDOC_NON_SKILL__"

    collapsed = re.sub(r"\\\r?\n\s*", " ", unwrapped)
    lines = [ln.strip() for ln in collapsed.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return ""
    joined = " ; ".join(lines[:6])
    raw_segments = [s for s in _split_shell_segments(joined) if s.strip()]

    norm_steps: list[str] = []
    for seg in raw_segments:
        norm = _normalize_single_segment(seg)
        if norm == "__HEREDOC_NON_SKILL__":
            return "__HEREDOC_NON_SKILL__"
        if norm and norm not in norm_steps:
            norm_steps.append(norm)
        if len(norm_steps) >= 4:
            break

    return " -> ".join(norm_steps)


def command_reads_skill(command: str) -> bool:
    """Return True if a shell command looks like an inspection of a `SKILL.md` file."""
    if not command or "SKILL.md" not in command:
        return False
    return bool(_SKILL_READ_CMD_RE.search(command)) or "SKILL.md" in command


def file_mtime(path: Path) -> float | None:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return None
