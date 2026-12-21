"""Deterministic secret, private-path, and machine-identifier redaction with pre-model verification."""

from __future__ import annotations

import os
import platform
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import SkillGearConfig

try:
    import pwd
except ImportError:  # pragma: no cover - non-POSIX fallback
    pwd = None


class RedactionError(RuntimeError):
    """Raised when unredacted secrets, machine identifiers, or private paths reach a model boundary."""


@dataclass(frozen=True)
class RedactionResult:
    """Result of redacting text, including counts by redaction category."""

    text: str
    secrets_redacted: int = 0
    paths_redacted: int = 0


_SECRET_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:PRIVATE_KEY]",
    ),
    (
        "URL_CREDENTIALS",
        re.compile(
            r"\b(https?|ftp|ssh|postgres(?:ql)?|mysql|redis|amqp)://"
            r"(?!\[REDACTED:)[^/\s:@]+:(?!\[REDACTED:)[^/\s@]+@"
        ),
        r"\1://[REDACTED:CREDENTIALS]@",
    ),
    (
        "GITHUB_TOKEN",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED:GITHUB_TOKEN]",
    ),
    (
        "API_KEY",
        re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"),
        "[REDACTED:API_KEY]",
    ),
    (
        "AWS_ACCESS_KEY",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED:AWS_ACCESS_KEY]",
    ),
    (
        "GOOGLE_TOKEN",
        re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|ya29\.[0-9A-Za-z_.-]{20,})\b"),
        "[REDACTED:GOOGLE_TOKEN]",
    ),
    (
        "SLACK_TOKEN",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        "[REDACTED:SLACK_TOKEN]",
    ),
    (
        "JWT",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED:JWT]",
    ),
    (
        "AUTH_HEADER",
        re.compile(r"\b(Bearer|Basic)\s+(?!\[REDACTED:)[A-Za-z0-9._~+/=-]{12,}"),
        r"\1 [REDACTED:AUTH_TOKEN]",
    ),
    (
        "KV_SECRET",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|"
            r"PRIVATE_KEY|AUTH_KEY|CLIENT_SECRET))\s*([:=])\s*(['\"]?)"
            r"(?!\[REDACTED:)([^\s'\"`,;}\n]{6,})\3"
        ),
        r"\1\2[REDACTED:SECRET]",
    ),
    (
        "CLI_SECRET_FLAG",
        re.compile(
            r"(?i)(?:^|(?<=[\s'\"`(\[{,;]))(--?(?:token|api-key|secret|password|passwd|auth))[ \t]+"
            r"(?!\[REDACTED:|\\n)([^\s'\"\\]{6,})"
        ),
        r"\1 [REDACTED:SECRET]",
    ),
    (
        "PRIVATE_IP",
        re.compile(
            r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
            r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
        "<PRIVATE_IP>",
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_GENERIC_HOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/home/[A-Za-z0-9._-]+(?=/|\s|['\":;,)\]}]|$)"),
    re.compile(r"/Users/[A-Za-z0-9._-]+(?=/|\s|['\":;,)\]}]|$)"),
    re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+(?=\\|\s|['\":;,)\]}]|$)"),
    re.compile(r"/tmp/pytest-of-[A-Za-z0-9._-]+(?=/|\s|['\":;,)\]}]|$)"),
    re.compile(r"/run/user/[0-9]+(?=/|\s|['\":;,)\]}]|$)"),
)
_COMMON_SAFE_TOKENS = frozenset({
    "root", "user", "home", "admin", "guest", "nobody", "localhost", "local",
    "test", "tests", "tmp", "work", "dev", "prod", "main", "ubuntu", "linux",
    "synthetic-user",
})


def detect_machine_identifiers(user_home: Path | None = None) -> tuple[list[str], list[str], list[str]]:
    """Detect current OS usernames, hostnames, and machine IDs without hardcoding values."""
    usernames: list[str] = []
    hostnames: list[str] = []
    machine_ids: list[str] = []

    def _add_ident(target: list[str], val: str | None) -> None:
        if not val:
            return
        cleaned = val.strip()
        if len(cleaned) < 4 or cleaned.lower() in _COMMON_SAFE_TOKENS:
            return
        if cleaned not in target:
            target.append(cleaned)

    if pwd is not None:
        try:
            pw = pwd.getpwuid(os.getuid())
            _add_ident(usernames, pw.pw_name)
            gecos_name = (pw.pw_gecos or "").split(",", 1)[0].strip()
            if gecos_name and len(gecos_name) >= 5:
                _add_ident(usernames, gecos_name)
                for part in gecos_name.split():
                    if len(part) >= 5 and part.isalpha():
                        _add_ident(usernames, part)
        except KeyError:
            pass

    for env_key in ("USER", "LOGNAME", "SUDO_USER"):
        _add_ident(usernames, os.environ.get(env_key))

    if user_home is not None and user_home.parent.name in ("home", "Users"):
        _add_ident(usernames, user_home.name)

    for raw_host in (socket.gethostname(), platform.node()):
        _add_ident(hostnames, raw_host)
        if raw_host and "." in raw_host:
            _add_ident(hostnames, raw_host.split(".", 1)[0])

    for mid_path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            raw_mid = Path(mid_path).read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[0-9a-fA-F]{32}", raw_mid):
                machine_ids.append(raw_mid)
        except OSError:
            continue

    # Deduplicate machine_ids preserving order
    unique_mids = list(dict.fromkeys(machine_ids))
    return usernames, hostnames, unique_mids


def _compile_ident_patterns(values: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for val in sorted(values, key=len, reverse=True):
        cleaned = (val or "").strip()
        if len(cleaned) < 4 or cleaned.lower() in _COMMON_SAFE_TOKENS:
            continue
        low = cleaned.lower()
        if low in seen:
            continue
        seen.add(low)
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(cleaned)}(?![A-Za-z0-9])", re.IGNORECASE)
        compiled.append((cleaned, pat))
    return compiled


@dataclass
class Redactor:
    """Redacts private paths, OS usernames, hostnames, machine IDs, secrets, and emails."""

    path_prefixes: list[tuple[str, str]] = field(default_factory=list)
    usernames: list[str] = field(default_factory=list)
    hostnames: list[str] = field(default_factory=list)
    machine_ids: list[str] = field(default_factory=list)
    extra_secret_patterns: list[re.Pattern[str]] = field(default_factory=list)
    redact_emails: bool = True

    def __post_init__(self) -> None:
        self._username_patterns = _compile_ident_patterns(self.usernames)
        self._hostname_patterns = _compile_ident_patterns(self.hostnames)
        self._machine_id_patterns = [
            (mid, re.compile(re.escape(mid), re.IGNORECASE))
            for mid in dict.fromkeys(m for m in self.machine_ids if len(m) >= 16)
        ]

    @classmethod
    def from_config(
        cls,
        config: SkillGearConfig,
        *,
        redact_emails: bool = True,
        extra_secret_patterns: list[str] | None = None,
        usernames: list[str] | None = None,
        hostnames: list[str] | None = None,
        machine_ids: list[str] | None = None,
        detect_runtime_ids: bool = True,
    ) -> Redactor:
        compiled = [re.compile(p) for p in (extra_secret_patterns or ())]
        det_users, det_hosts, det_mids = (
            detect_machine_identifiers(config.user_home)
            if detect_runtime_ids
            else ([], [], [])
        )
        all_users = list(dict.fromkeys(det_users + list(usernames or ())))
        all_hosts = list(dict.fromkeys(det_hosts + list(hostnames or ())))
        all_mids = list(dict.fromkeys(det_mids + list(machine_ids or ())))
        return cls(
            path_prefixes=list(config.private_path_prefixes),
            usernames=all_users,
            hostnames=all_hosts,
            machine_ids=all_mids,
            extra_secret_patterns=compiled,
            redact_emails=redact_emails,
        )

    def redact_path(self, path_text: str) -> str:
        """Redact a filesystem path string using configured prefixes and generic patterns."""
        return self.redact_text(path_text).text

    def redact_text(self, text: str) -> RedactionResult:
        """Redact paths, secrets, usernames, hostnames, machine IDs, and emails from `text`."""
        if not text:
            return RedactionResult(text="")

        out = text
        secrets_count = 0
        paths_count = 0

        # 1. Replace longest known path prefixes first (profile homes, workspaces, user home).
        for prefix, placeholder in sorted(self.path_prefixes, key=lambda kv: len(kv[0]), reverse=True):
            if not prefix or prefix == "/":
                continue
            if prefix in out:
                occurrences = out.count(prefix)
                out = out.replace(prefix, placeholder)
                paths_count += occurrences

        # 2. Catch any remaining OS home/temp paths with real usernames.
        for pat in _GENERIC_HOME_PATTERNS:
            out, n = pat.subn("<HOME>", out)
            paths_count += n

        # 3. Redact secrets and private network literals.
        for _, rule_pat, repl in _SECRET_RULES:
            out, n = rule_pat.subn(repl, out)
            secrets_count += n

        for extra_pat in self.extra_secret_patterns:
            out, n = extra_pat.subn("[REDACTED:CUSTOM_SECRET]", out)
            secrets_count += n

        if self.redact_emails:
            out, n = _EMAIL_RE.subn("<EMAIL>", out)
            secrets_count += n

        # 4. Redact machine IDs, hostnames, and plain-text OS usernames.
        for _, mid_pat in self._machine_id_patterns:
            out, n = mid_pat.subn("[REDACTED:MACHINE_ID]", out)
            secrets_count += n

        for _, host_pat in self._hostname_patterns:
            out, n = host_pat.subn("<HOST>", out)
            paths_count += n

        for _, user_pat in self._username_patterns:
            out, n = user_pat.subn("<USER>", out)
            paths_count += n

        return RedactionResult(text=out, secrets_redacted=secrets_count, paths_redacted=paths_count)

    def redact_value(self, value: Any) -> Any:
        """Recursively redact strings inside dicts, lists, and tuples."""
        if isinstance(value, str):
            return self.redact_text(value).text
        if isinstance(value, list):
            return [self.redact_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(v) for v in value)
        if isinstance(value, dict):
            return {
                (self.redact_text(k).text if isinstance(k, str) else k): self.redact_value(v)
                for k, v in value.items()
            }
        return value

    def find_violations(self, value: Any, *, field_path: str = "$") -> list[str]:
        """Return unredacted secret, path, or machine-identifier violation labels (no raw values)."""
        violations: list[str] = []
        if isinstance(value, str):
            for prefix, _ in self.path_prefixes:
                if prefix and prefix != "/" and prefix in value:
                    violations.append(f"{field_path}: unredacted private path prefix")
                    break
            for pat in _GENERIC_HOME_PATTERNS:
                if pat.search(value):
                    violations.append(f"{field_path}: unredacted OS home path")
                    break
            for label, rule_pat, _ in _SECRET_RULES:
                if rule_pat.search(value):
                    violations.append(f"{field_path}: unredacted {label}")
            for extra_pat in self.extra_secret_patterns:
                if extra_pat.search(value):
                    violations.append(f"{field_path}: unredacted CUSTOM_SECRET")
            if self.redact_emails and _EMAIL_RE.search(value):
                violations.append(f"{field_path}: unredacted EMAIL")
            for _, mid_pat in self._machine_id_patterns:
                if mid_pat.search(value):
                    violations.append(f"{field_path}: unredacted MACHINE_ID")
                    break
            for _, host_pat in self._hostname_patterns:
                if host_pat.search(value):
                    violations.append(f"{field_path}: unredacted HOSTNAME")
                    break
            for _, user_pat in self._username_patterns:
                if user_pat.search(value):
                    violations.append(f"{field_path}: unredacted USERNAME")
                    break
        elif isinstance(value, (list, tuple)):
            for idx, item in enumerate(value):
                violations.extend(self.find_violations(item, field_path=f"{field_path}[{idx}]"))
        elif isinstance(value, dict):
            for k, v in value.items():
                violations.extend(self.find_violations(k, field_path=f"{field_path}.<key>"))
                violations.extend(self.find_violations(v, field_path=f"{field_path}.{k}"))
        return violations

    def assert_safe_for_model(self, payload: Any) -> None:
        """Raise `RedactionError` if `payload` contains any unredacted secret, path, or machine ID."""
        violations = self.find_violations(payload)
        if violations:
            preview = "; ".join(violations[:5])
            raise RedactionError(
                f"Blocked model-bound payload due to {len(violations)} redaction violation(s): {preview}"
            )

    def sanitize_for_model(self, payload: Any) -> Any:
        """Redact `payload` recursively and assert zero residual violations before model handoff."""
        cleaned = self.redact_value(payload)
        self.assert_safe_for_model(cleaned)
        return cleaned
