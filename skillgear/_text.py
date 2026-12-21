"""Shared lightweight tokenization, stemming, and similarity helpers."""

from __future__ import annotations

import re

# Keep meaningful 2-char domain acronyms (`pr`, `ci`, `cd`, `qa`, `ui`, `ux`, `db`, `gh`)
# while excluding pure numbers, hex hashes, and short alphanumeric IDs.
_WORD_RE = re.compile(r"[a-z][a-z0-9]+")
_SHORT_TECHNICAL_TOKENS = frozenset({"pr", "ci", "cd", "qa", "ui", "ux", "db", "gh"})
_CANONICAL_STEMS = {
    "auditor": "audit",
    "auditors": "audit",
    "auditing": "audit",
    "audits": "audit",
    "reviewer": "review",
    "reviewers": "review",
    "reviewing": "review",
    "reviews": "review",
    "prs": "pr",
}
_PLACEHOLDER_RE = re.compile(r"<[A-Z0-9_]+(?::[^>\s]+)?>")
_HEX_HASH_RE = re.compile(r"^(?=.*\d)[0-9a-f]{7,}$")
_LONG_DIGITS_RE = re.compile(r"\d{4,}")
_SHORT_ID_RE = re.compile(r"^[a-z]{1,4}\d{2,}$")
_DATE_STAMP_RE = re.compile(r"^(?:19|20)\d{6}(?:t\d{4,6}z?)?$")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
    "your", "you", "use", "using", "used", "agent", "skill", "skills", "file", "files",
    "only", "all", "any", "not", "are", "can", "should", "must", "will", "task",
    "have", "don", "didn", "always", "never", "instead", "please", "actually",
    "here", "why", "been", "wrong", "like", "make", "sure", "run", "before",
    "after", "just", "required", "standard", "command", "session", "rules", "follow",
    "workflow", "no", "we", "in", "on", "at", "to", "of", "is", "it", "by", "or",
    "as", "be", "so", "if", "an", "our", "us", "they", "them", "do", "does", "did",
    "also", "another", "below", "above", "other", "something", "someone", "anything",
    "everything", "already", "still", "even", "well", "really", "right", "though",
    "because", "there", "these", "those", "could", "would", "what", "which", "who",
    "home", "user", "host", "target", "workspace", "redacted", "repo", "local",
})


def is_noise_token(tok: str) -> bool:
    """Return True for numeric, hash, date, ID, or filler tokens."""
    if not tok or tok in _STOPWORDS:
        return True
    if len(tok) < 3 and tok not in _SHORT_TECHNICAL_TOKENS:
        return True
    if tok[0].isdigit():
        return True
    if tok.startswith("redacted"):
        return True
    if _HEX_HASH_RE.match(tok) or _LONG_DIGITS_RE.search(tok) or _SHORT_ID_RE.match(tok):
        return True
    if _DATE_STAMP_RE.match(tok):
        return True
    return False


def stem_token(tok: str) -> str:
    """Apply lightweight deterministic suffix stripping for matching across inflections."""
    if tok in _CANONICAL_STEMS:
        return _CANONICAL_STEMS[tok]
    if tok.endswith("ied") and len(tok) > 4:
        return tok[:-3] + "y"
    for suffix in ("ings", "ing", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 4 and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def stemmed_tokens(text: str) -> set[str]:
    """Extract normalized stemmed tokens from `text`, excluding placeholders, IDs, and stopwords."""
    cleaned = _PLACEHOLDER_RE.sub(" ", text or "")
    out: set[str] = set()
    for raw in _WORD_RE.findall(cleaned.lower()):
        if is_noise_token(raw):
            continue
        stemmed = stem_token(raw)
        if not is_noise_token(stemmed):
            out.add(stemmed)
    # Normalize "pull request(s)" to include "pr" alongside constituent stems.
    if "pull" in out and "request" in out:
        out.add("pr")
    return out


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    """Compute Jaccard overlap between two token sets."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_similarity(a: set[str], b: set[str]) -> float:
    """Compute overlap coefficient `|a & b| / min(|a|, |b|)`."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))
