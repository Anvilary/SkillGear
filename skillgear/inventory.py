"""Phase 0 inventory: discover existing Agent Skills, creation dates, and standing rules."""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Iterable

from ._text import stemmed_tokens
from .config import load_yaml_text
from .models import Inventory, ProfileConfig, RuleRecord, SkillGearConfig, SkillRecord
from .redact import Redactor

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_HEADING_OR_BULLET_RE = re.compile(r"^(?:#{1,4}\s+|[-*]\s+|\d+\.\s+)(.+)$")
_IMPERATIVE_RE = re.compile(
    r"\b(?:never|always|must|required|do not|don't|prefer|avoid|use|keep|verify|run|enforce)\b",
    re.IGNORECASE,
)


def _parse_iso_timestamp(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw).timestamp()
        except ValueError:
            return None
    return None


def _git_created_timestamp(file_path: Path) -> float | None:
    """Return earliest git commit timestamp for `file_path`, or None if outside git."""
    resolved = file_path.resolve()
    parent = resolved.parent
    try:
        top = subprocess.run(
            ["git", "-C", str(parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if top.returncode != 0:
            return None
        repo_root = Path(top.stdout.strip()).resolve()
        rel = resolved.relative_to(repo_root)
        # First check explicit addition commit; fall back to oldest commit touching the path.
        for args in (
            ["git", "-C", str(repo_root), "log", "--follow", "--diff-filter=A", "--format=%at", "-n", "1", "--", str(rel)],
            ["git", "-C", str(repo_root), "log", "--follow", "--format=%at", "--reverse", "--", str(rel)],
        ):
            proc = subprocess.run(args, capture_output=True, text=True, timeout=4, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0].strip()
                if first_line.isdigit():
                    return float(int(first_line))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return None


def _resolve_skill_created_at(
    skill_md: Path,
    frontmatter: dict,
    skill_name: str,
    overrides: dict[str, float],
    hub_skills_dirs: list[Path] | None = None,
    git_cache: dict[Path, float | None] | None = None,
) -> tuple[float | None, str]:
    if skill_name in overrides:
        return overrides[skill_name], "config_override"
    for key in ("created_at", "baseline_after", "created"):
        parsed = _parse_iso_timestamp(frontmatter.get(key))
        if parsed is not None:
            return parsed, "frontmatter"

    def _cached_git_ts(target: Path) -> float | None:
        resolved = target.resolve()
        if git_cache is not None and resolved in git_cache:
            return git_cache[resolved]
        ts = _git_created_timestamp(resolved)
        if git_cache is not None:
            git_cache[resolved] = ts
        return ts

    git_ts = _cached_git_ts(skill_md)
    if git_ts is not None:
        return git_ts, "git"

    # Check canonical hub skill origins (git first, then earliest hub file/dir mtime).
    hub_candidates: list[Path] = []
    folder_name = skill_md.parent.name
    for hdir in hub_skills_dirs or ():
        for cand_name in (folder_name, skill_name):
            cand = hdir / cand_name / "SKILL.md"
            if cand.is_file() and cand not in hub_candidates:
                hub_candidates.append(cand)

    for cand in hub_candidates:
        h_git = _cached_git_ts(cand)
        if h_git is not None:
            return h_git, "git:hub"

    best_hub_mtime: float | None = None
    for cand in hub_candidates:
        try:
            cand_m = float(cand.stat().st_mtime)
            dir_m = float(cand.parent.stat().st_mtime)
            earliest_cand = min(cand_m, dir_m)
            if best_hub_mtime is None or earliest_cand < best_hub_mtime:
                best_hub_mtime = earliest_cand
        except OSError:
            continue
    if best_hub_mtime is not None:
        return best_hub_mtime, "hub:mtime"

    try:
        file_m = float(skill_md.stat().st_mtime)
        dir_m = float(skill_md.parent.stat().st_mtime)
        return min(file_m, dir_m), "mtime"
    except OSError:
        return None, "unknown"


def _parse_skill_md(skill_md: Path) -> tuple[str, str, dict, list[str], list[str]]:
    try:
        text = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return skill_md.parent.name, "", {}, [], []
    fm: dict = {}
    body = text
    match = _FRONTMATTER_RE.match(text)
    if match:
        body = text[match.end() :]
        loaded = load_yaml_text(match.group(1))
        if isinstance(loaded, dict):
            fm = loaded

    name = str(fm.get("name") or skill_md.parent.name).strip()
    description = str(fm.get("description") or "").strip()
    if not description:
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                description = s[:240]
                break

    desc_tokens = stemmed_tokens(f"{name.replace('-', ' ')} {name} {description}")
    keyword_text = f"{name.replace('-', ' ')} {name} {description} " + " ".join(
        line.lstrip("# ").strip()
        for line in body.splitlines()[:60]
        if line.lstrip().startswith("#")
    )
    keywords = sorted(stemmed_tokens(keyword_text))
    return name, description, fm, keywords, sorted(desc_tokens)


def _iter_skill_files(root: Path, *, recursive: bool = False) -> Iterable[Path]:
    if not root.is_dir():
        return
    if not recursive:
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in entries:
            if child.name.startswith(".") and child.name != ".system":
                continue
            cand = child / "SKILL.md"
            if cand.is_file():
                yield cand
            elif child.name == ".system" and child.is_dir():
                yield from _iter_skill_files(child, recursive=False)
        return

    skip_dirs = {".git", "node_modules", ".venv", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        if "SKILL.md" in filenames:
            yield Path(dirpath) / "SKILL.md"


def _extract_rule_lines(rule_file: Path, redactor: Redactor, max_lines: int = 80) -> list[str]:
    try:
        raw = rule_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        m = _HEADING_OR_BULLET_RE.match(s)
        candidate = m.group(1).strip() if m else s
        if len(candidate) < 12:
            continue
        if m is not None or _IMPERATIVE_RE.search(candidate):
            cleaned = redactor.redact_text(candidate[:240]).text
            if cleaned not in out:
                out.append(cleaned)
        if len(out) >= max_lines:
            break
    return out


def _profile_skill_locations(profile: ProfileConfig) -> list[tuple[Path, str, bool]]:
    """Return `(dir_path, scope, recursive)` tuples for a profile."""
    if profile.kind == "claude":
        return [
            (profile.home / "skills", "user", False),
            (profile.home / "plugins", "plugin", True),
        ]
    if profile.kind == "codex":
        return [
            (profile.home / "skills", "user", False),
        ]
    if profile.kind == "antigravity-cli":
        agy_root = profile.antigravity_root()
        locs = [
            (agy_root / "skills", "user", False),
            (agy_root / "builtin" / "skills", "builtin", False),
        ]
        # Isolated profile homes may also maintain a local `.claude/skills`
        if (profile.home / ".claude" / "skills").is_dir():
            locs.append((profile.home / ".claude" / "skills", "user", False))
        return locs
    if profile.kind == "pi":
        pi_dir = profile.pi_agent_dir()
        return [
            (pi_dir / "skills", "user", False),
        ]
    return []


def _profile_rule_locations(profile: ProfileConfig) -> list[tuple[Path, str]]:
    if profile.kind == "claude":
        return [(profile.home / "CLAUDE.md", "CLAUDE.md")]
    if profile.kind == "codex":
        return [(profile.home / "AGENTS.md", "AGENTS.md")]
    if profile.kind == "antigravity-cli":
        agy_root = profile.antigravity_root()
        return [
            (agy_root / "GEMINI.md", "GEMINI.md"),
            (agy_root.parent / "GEMINI.md", "GEMINI.md"),
            (profile.home / ".claude" / "CLAUDE.md", "CLAUDE.md"),
        ]
    if profile.kind == "pi":
        pi_dir = profile.pi_agent_dir()
        return [
            (pi_dir / "AGENTS.md", "AGENTS.md"),
            (pi_dir / "CLAUDE.md", "CLAUDE.md"),
        ]
    return []


def build_inventory(config: SkillGearConfig, redactor: Redactor | None = None) -> Inventory:
    """Discover existing skills, creation timestamps, and standing rules across profiles."""
    red = redactor or Redactor.from_config(config)
    skills: list[SkillRecord] = []
    rules: list[RuleRecord] = []
    seen_skill_files: set[Path] = set()
    seen_rule_files: set[Path] = set()
    git_cache: dict[Path, float | None] = {}

    whitelist = {str(s).strip() for s in (config.manifest.skills or ()) if str(s).strip()}

    def record_skill(
        skill_md: Path,
        scope: str,
        harness: str,
        profile_name: str,
        *,
        is_hub: bool = False,
        require_whitelist: bool = False,
    ) -> None:
        resolved = skill_md.resolve()
        if resolved in seen_skill_files:
            return
        name, desc, fm, keywords, desc_keywords = _parse_skill_md(skill_md)
        folder_name = skill_md.parent.name
        in_whitelist = (not whitelist) or (name in whitelist) or (folder_name in whitelist)
        if require_whitelist and whitelist and not in_whitelist:
            return
        seen_skill_files.add(resolved)
        created_at, created_src = _resolve_skill_created_at(
            skill_md,
            fm,
            name,
            config.skill_baseline_overrides,
            hub_skills_dirs=config.hub_skills_dirs,
            git_cache=git_cache,
        )
        sanitized_desc = red.redact_text(desc).text
        sanitized_path = red.redact_path(str(skill_md))
        skills.append(
            SkillRecord(
                name=name,
                description=sanitized_desc,
                path=str(skill_md),
                sanitized_path=sanitized_path,
                scope=scope,
                harness=harness,
                profile=profile_name,
                created_at=created_at,
                created_at_source=created_src,
                keywords=keywords,
                description_keywords=desc_keywords,
                is_hub_skill=is_hub or (bool(whitelist) and in_whitelist),
                in_manifest_whitelist=in_whitelist,
            )
        )

    def record_rule(rule_path: Path, source_kind: str, harness: str, profile_name: str) -> None:
        if not rule_path.is_file():
            return
        resolved = rule_path.resolve()
        if resolved in seen_rule_files:
            return
        seen_rule_files.add(resolved)
        extracted = _extract_rule_lines(rule_path, red)
        if not extracted:
            return
        rules.append(
            RuleRecord(
                source_kind=source_kind,
                harness=harness,
                profile=profile_name,
                path=str(rule_path),
                sanitized_path=red.redact_path(str(rule_path)),
                rules=extracted,
            )
        )

    # Scan canonical Hub skills first (filtering to manifest whitelist when specified).
    for hdir in config.hub_skills_dirs:
        for skill_md in _iter_skill_files(hdir, recursive=False):
            record_skill(
                skill_md,
                "hub",
                "hub",
                "agent-hub",
                is_hub=True,
                require_whitelist=bool(whitelist),
            )

    for profile in config.profiles:
        if not profile.enabled:
            continue
        for sdir, scope, recursive in _profile_skill_locations(profile):
            for skill_md in _iter_skill_files(sdir, recursive=recursive):
                record_skill(skill_md, scope, profile.kind, profile.name)
        for rpath, rkind in _profile_rule_locations(profile):
            record_rule(rpath, rkind, profile.kind, profile.name)

    for extra_dir in config.extra_skill_dirs:
        for skill_md in _iter_skill_files(extra_dir, recursive=False):
            record_skill(skill_md, "extra", "shared", "extra")

    for extra_rule in config.extra_rule_files:
        record_rule(extra_rule, extra_rule.name, "shared", "extra")

    for ws in config.workspaces:
        for rel, scope, harness in (
            (".claude/skills", "project", "claude"),
            (".codex/skills", "project", "codex"),
            (".gemini/skills", "project", "antigravity-cli"),
            (".agents/skills", "project", "shared"),
            (".pi/skills", "project", "pi"),
        ):
            for skill_md in _iter_skill_files(ws / rel, recursive=False):
                record_skill(skill_md, scope, harness, f"workspace:{ws.name}")
        for rname in ("CLAUDE.md", "AGENTS.md", "GEMINI.md"):
            record_rule(ws / rname, rname, "project", f"workspace:{ws.name}")

    earliest: dict[str, float] = {}
    sources: dict[str, str] = {}
    for sk in skills:
        if sk.created_at is None:
            continue
        if sk.name not in earliest or sk.created_at < earliest[sk.name]:
            earliest[sk.name] = sk.created_at
            sources[sk.name] = sk.created_at_source

    return Inventory(
        profiles=list(config.profiles),
        skills=skills,
        rules=rules,
        earliest_skill_created_at=earliest,
        skill_created_at_source=sources,
        target_exclusions={k: list(v) for k, v in config.manifest.target_exclusions.items()},
    )
