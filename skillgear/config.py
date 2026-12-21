"""Configuration and Agent Hub manifest loading for SkillGear."""

from __future__ import annotations

import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from .models import HarnessKind, InjectedPatternRule, ManifestConfig, ProfileConfig, SkillGearConfig
from .noise import default_harness_injected_patterns

try:
    import pwd
except ImportError:  # pragma: no cover - non-POSIX fallback
    pwd = None

_KIND_ALIASES: dict[str, HarnessKind] = {
    "claude": "claude",
    "claude-code": "claude",
    "codex": "codex",
    "codex-cli": "codex",
    "antigravity": "antigravity-cli",
    "antigravity-cli": "antigravity-cli",
    "agy": "antigravity-cli",
    "pi": "pi",
}

_INT_RE = re.compile(r"^-?[0-9]+$")
_FLOAT_RE = re.compile(r"^-?[0-9]+\.[0-9]+$")


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "" or text in ("null", "~", "Null", "NULL"):
        return None
    if text in ("true", "True", "TRUE"):
        return True
    if text in ("false", "False", "FALSE"):
        return False
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return bytes(text[1:-1], "utf-8").decode("unicode_escape")
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if text == "[]":
        return []
    if text == "{}":
        return {}
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part) for part in _split_inline_csv(inner)]
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in _split_inline_csv(inner):
            if ":" in part:
                k, v = part.split(":", 1)
                out[str(_parse_yaml_scalar(k))] = _parse_yaml_scalar(v)
        return out
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text


def _split_inline_csv(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    depth = 0
    for ch in text:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_key_value(body: str) -> tuple[str, str] | None:
    in_single = False
    in_double = False
    for idx, ch in enumerate(body):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(body) or body[idx + 1].isspace():
                return body[:idx].strip(), body[idx + 1 :].strip()
    return None


def minimal_yaml_load(text: str) -> Any:
    """Parse a clean subset of YAML using only the Python standard library.

    Supports indentation-based mappings, sequences, inline collections, scalars,
    and `#` comments used by Agent Hub manifests and SKILL.md frontmatter.
    """
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return {}

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return {}, idx
        first_indent, first_body = tokens[idx]
        if first_body.startswith("- ") or first_body == "-":
            return parse_list(idx, first_indent)
        return parse_dict(idx, first_indent)

    def parse_list(idx: int, list_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while idx < len(tokens):
            indent, body = tokens[idx]
            if indent < list_indent or not (body.startswith("- ") or body == "-"):
                break
            if indent > list_indent:
                break
            rest = body[1:].strip()
            idx += 1
            if not rest:
                if idx < len(tokens) and tokens[idx][0] > list_indent:
                    val, idx = parse_block(idx, tokens[idx][0])
                    items.append(val)
                else:
                    items.append(None)
                continue
            kv = _split_key_value(rest)
            if kv is not None:
                key_raw, val_raw = kv
                entry: dict[str, Any] = {}
                key = str(_parse_yaml_scalar(key_raw))
                if val_raw:
                    entry[key] = _parse_yaml_scalar(val_raw)
                elif idx < len(tokens) and tokens[idx][0] > list_indent:
                    entry[key], idx = parse_block(idx, tokens[idx][0])
                else:
                    entry[key] = None
                if idx < len(tokens) and tokens[idx][0] > list_indent:
                    extra, idx = parse_dict(idx, tokens[idx][0])
                    entry.update(extra)
                items.append(entry)
            else:
                items.append(_parse_yaml_scalar(rest))
        return items, idx

    def parse_dict(idx: int, dict_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            indent, body = tokens[idx]
            if indent < dict_indent:
                break
            if indent > dict_indent or body.startswith("- ") or body == "-":
                break
            kv = _split_key_value(body)
            if kv is None:
                idx += 1
                continue
            key_raw, val_raw = kv
            key = str(_parse_yaml_scalar(key_raw))
            idx += 1
            if val_raw:
                mapping[key] = _parse_yaml_scalar(val_raw)
            elif idx < len(tokens) and tokens[idx][0] > dict_indent:
                mapping[key], idx = parse_block(idx, tokens[idx][0])
            else:
                mapping[key] = {}
        return mapping, idx

    result, _ = parse_block(0, tokens[0][0])
    return result


def load_yaml_text(text: str, *, force_stdlib: bool = False) -> Any:
    """Load YAML text via PyYAML when installed, falling back to `minimal_yaml_load`."""
    if not force_stdlib:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(text)
            return {} if loaded is None else loaded
        except ImportError:
            pass
    return minimal_yaml_load(text)


def load_yaml_file(path: Path, *, force_stdlib: bool = False) -> Any:
    """Load YAML content from `path`."""
    return load_yaml_text(path.read_text(encoding="utf-8"), force_stdlib=force_stdlib)


def resolve_user_home(
    user_home: str | Path | None = None,
    manifest_path: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    """Resolve the real OS user home even when running inside an isolated profile `$HOME`.

    Resolution precedence:
    1. Explicit `user_home`
    2. `SKILLGEAR_USER_HOME` environment variable
    3. Ancestor implied by `<root>/.config/agent-hub/manifest.yaml`
    4. POSIX passwd database entry for the current UID
    5. `Path.home()` fallback
    """
    env_map = os.environ if env is None else env
    if user_home is not None:
        return Path(user_home).expanduser().resolve()

    env_home = env_map.get("SKILLGEAR_USER_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    if manifest_path is not None:
        mp = Path(manifest_path).resolve()
        if mp.name == "manifest.yaml" and mp.parent.name == "agent-hub" and mp.parent.parent.name == ".config":
            return mp.parent.parent.parent

    if pwd is not None:
        try:
            pw_dir = pwd.getpwuid(os.getuid()).pw_dir
            if pw_dir:
                return Path(pw_dir).resolve()
        except KeyError:
            pass

    return Path.home().resolve()


def expand_user_path(raw_path: str | Path, user_home: Path, env: dict[str, str] | None = None) -> Path:
    """Expand `~` against `user_home` (never an isolated profile `$HOME`) and expand env vars."""
    text = str(raw_path).strip()
    env_map = os.environ if env is None else env
    if text == "~":
        return user_home
    if text.startswith("~/") or text.startswith("~\\"):
        return (user_home / text[2:]).resolve()
    expanded = os.path.expandvars(text) if env is None else _expand_vars(text, env_map)
    p = Path(expanded)
    if not p.is_absolute():
        return (user_home / p).resolve()
    return p.resolve()


def _expand_vars(text: str, env_map: dict[str, str]) -> str:
    def _repl(match: re.Match[str]) -> str:
        key = match.group(1) or match.group(2)
        return env_map.get(key, match.group(0))

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)", _repl, text)


def normalize_harness_kind(raw_kind: str) -> HarnessKind | None:
    """Normalize a manifest or config harness kind string."""
    return _KIND_ALIASES.get(str(raw_kind or "").strip().lower())


def load_manifest(
    manifest_path: Path,
    user_home: Path,
    *,
    include_disabled: bool = False,
    env: dict[str, str] | None = None,
) -> ManifestConfig:
    """Parse an Agent Hub `manifest.yaml` into a `ManifestConfig`."""
    data = load_yaml_file(manifest_path)
    if not isinstance(data, dict):
        return ManifestConfig(warnings=[f"Manifest at {manifest_path} did not parse into a mapping."])

    warnings: list[str] = []
    skills = [str(s) for s in (data.get("skills") or []) if isinstance(s, (str, int, float))]

    target_exclusions: dict[str, list[str]] = {}
    raw_targets = data.get("targets")
    if isinstance(raw_targets, dict):
        for target_name, target_cfg in raw_targets.items():
            if isinstance(target_cfg, dict) and isinstance(target_cfg.get("exclude"), list):
                target_exclusions[str(target_name)] = [str(x) for x in target_cfg["exclude"]]

    profiles: list[ProfileConfig] = []
    raw_profiles = data.get("profiles")
    if isinstance(raw_profiles, dict):
        for prof_name, entry in raw_profiles.items():
            if not isinstance(entry, dict):
                warnings.append(f"Skipping non-mapping profile '{prof_name}' in manifest.")
                continue
            enabled = bool(entry.get("enabled", True))
            if not enabled and not include_disabled:
                continue
            raw_kind = str(entry.get("kind") or "")
            kind = normalize_harness_kind(raw_kind)
            if kind is None:
                warnings.append(f"Skipping unsupported profile kind '{raw_kind}' for '{prof_name}'.")
                continue
            raw_home = entry.get("config_home") or entry.get("agent_dir") or entry.get("home")
            if not raw_home:
                warnings.append(f"Skipping profile '{prof_name}' without home/config_home path.")
                continue
            resolved_home = expand_user_path(str(raw_home), user_home, env=env)
            raw_mcp = entry.get("mcp_config")
            mcp_path = expand_user_path(str(raw_mcp), user_home, env=env) if raw_mcp else None
            meta = {
                k: v
                for k, v in entry.items()
                if k not in ("kind", "home", "config_home", "agent_dir", "mcp_config", "enabled")
            }
            profiles.append(
                ProfileConfig(
                    name=str(prof_name),
                    kind=kind,
                    home=resolved_home,
                    enabled=enabled,
                    source="manifest",
                    mcp_config=mcp_path,
                    metadata=meta,
                )
            )

    version_val = data.get("version")
    version = int(version_val) if isinstance(version_val, int) else None
    name = str(data["name"]) if data.get("name") is not None else None
    return ManifestConfig(
        version=version,
        name=name,
        skills=skills,
        target_exclusions=target_exclusions,
        profiles=profiles,
        warnings=warnings,
    )


def _read_config_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        parsed = json.loads(text)
    elif suffix == ".toml":
        parsed = tomllib.loads(text)
    else:
        parsed = load_yaml_text(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"SkillGear config {path} must decode to a mapping.")
    return parsed


def _dedupe_profiles(profiles: list[ProfileConfig]) -> list[ProfileConfig]:
    out: list[ProfileConfig] = []
    seen: set[tuple[str, Path]] = set()
    for prof in profiles:
        key = (prof.kind, prof.home.resolve())
        if key in seen:
            continue
        seen.add(key)
        out.append(prof)
    return out


def _parse_timestamp_override(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        from datetime import datetime

        raw = val.strip()
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw).timestamp()
        except ValueError:
            return None
    return None


def load_skillgear_config(
    *,
    config_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    use_manifest: bool = True,
    user_home: str | Path | None = None,
    include_disabled: bool = False,
    discover_default_pi: bool = True,
    claude_homes: list[str | Path] | None = None,
    codex_homes: list[str | Path] | None = None,
    agy_homes: list[str | Path] | None = None,
    pi_homes: list[str | Path] | None = None,
    workspaces: list[str | Path] | None = None,
    hub_skills_dirs: list[str | Path] | None = None,
    extra_skill_dirs: list[str | Path] | None = None,
    extra_rule_files: list[str | Path] | None = None,
    env: dict[str, str] | None = None,
) -> SkillGearConfig:
    """Resolve configuration, manifest profiles, CLI overrides, and private path prefixes."""
    env_map = os.environ if env is None else env
    warnings: list[str] = []

    raw_cfg_path = config_path or env_map.get("SKILLGEAR_CONFIG")
    cfg_data: dict[str, Any] = {}
    if raw_cfg_path:
        cfg_file = Path(raw_cfg_path).expanduser().resolve()
        cfg_data = _read_config_file(cfg_file)
    else:
        for candidate_name in (".skillgear.yaml", ".skillgear.yml", ".skillgear.json", ".skillgear.toml"):
            cand = Path.cwd() / candidate_name
            if cand.is_file():
                cfg_data = _read_config_file(cand)
                break

    cfg_user_home = user_home if user_home is not None else cfg_data.get("user_home")
    raw_manifest = manifest_path or env_map.get("SKILLGEAR_MANIFEST") or cfg_data.get("manifest_path")

    resolved_home = resolve_user_home(
        user_home=cfg_user_home,
        manifest_path=raw_manifest,
        env=env_map,
    )

    resolved_manifest_path: Path | None = None
    if use_manifest:
        if raw_manifest:
            resolved_manifest_path = expand_user_path(str(raw_manifest), resolved_home, env=env_map)
        else:
            default_manifest = resolved_home / ".config" / "agent-hub" / "manifest.yaml"
            if default_manifest.is_file():
                resolved_manifest_path = default_manifest

    manifest_cfg = ManifestConfig()
    profiles: list[ProfileConfig] = []
    if resolved_manifest_path is not None:
        if resolved_manifest_path.is_file():
            manifest_cfg = load_manifest(
                resolved_manifest_path,
                resolved_home,
                include_disabled=include_disabled,
                env=env_map,
            )
            profiles.extend(manifest_cfg.profiles)
            warnings.extend(manifest_cfg.warnings)
        elif raw_manifest:
            warnings.append(f"Configured manifest not found: {resolved_manifest_path}")

    # Merge explicit profiles from config file
    raw_extra_profiles = cfg_data.get("profiles") or []
    if isinstance(raw_extra_profiles, dict):
        items = [{"name": k, **v} for k, v in raw_extra_profiles.items() if isinstance(v, dict)]
    elif isinstance(raw_extra_profiles, list):
        items = [v for v in raw_extra_profiles if isinstance(v, dict)]
    else:
        items = []

    for item in items:
        kind = normalize_harness_kind(str(item.get("kind") or ""))
        raw_p = item.get("config_home") or item.get("agent_dir") or item.get("home")
        if kind is None or not raw_p:
            warnings.append(f"Ignoring invalid config profile entry: {item.get('name', '<unnamed>')}")
            continue
        enabled = bool(item.get("enabled", True))
        if not enabled and not include_disabled:
            continue
        profiles.append(
            ProfileConfig(
                name=str(item.get("name") or f"{kind}-{len(profiles)}"),
                kind=kind,
                home=expand_user_path(str(raw_p), resolved_home, env=env_map),
                enabled=enabled,
                source="config",
            )
        )

    # Merge CLI-specified harness homes
    cli_groups: tuple[tuple[HarnessKind, list[str | Path] | None], ...] = (
        ("claude", claude_homes),
        ("codex", codex_homes),
        ("antigravity-cli", agy_homes),
        ("pi", pi_homes),
    )
    for kind, paths in cli_groups:
        for idx, raw_p in enumerate(paths or ()):
            p = expand_user_path(raw_p, resolved_home, env=env_map)
            profiles.append(
                ProfileConfig(
                    name=f"{kind}-cli-{idx}" if idx else f"{kind}-cli",
                    kind=kind,
                    home=p,
                    enabled=True,
                    source="cli",
                )
            )

    # Discover default Pi agent directory if no Pi profile is configured and it exists
    has_pi = any(p.kind == "pi" for p in profiles)
    if discover_default_pi and not has_pi:
        default_pi = resolved_home / ".pi" / "agent"
        if default_pi.is_dir():
            profiles.append(
                ProfileConfig(
                    name="pi",
                    kind="pi",
                    home=default_pi,
                    enabled=True,
                    source="default",
                )
            )

    profiles = _dedupe_profiles(profiles)

    ws_raw = list(cfg_data.get("workspaces") or []) + list(workspaces or [])
    resolved_workspaces = [expand_user_path(w, resolved_home, env=env_map) for w in ws_raw]

    hub_raw = list(cfg_data.get("hub_skills_dirs") or []) + list(hub_skills_dirs or [])
    if cfg_data.get("hub_skills_dir"):
        hub_raw.insert(0, cfg_data["hub_skills_dir"])
    resolved_hub_dirs = [expand_user_path(h, resolved_home, env=env_map) for h in hub_raw]
    if resolved_manifest_path is not None:
        inferred_hub = (resolved_manifest_path.parent / "skills").resolve()
        if inferred_hub.is_dir() and inferred_hub not in resolved_hub_dirs:
            resolved_hub_dirs.append(inferred_hub)

    skill_dirs_raw = list(cfg_data.get("extra_skill_dirs") or []) + list(extra_skill_dirs or [])
    resolved_skill_dirs = [expand_user_path(d, resolved_home, env=env_map) for d in skill_dirs_raw]

    rule_files_raw = list(cfg_data.get("extra_rule_files") or []) + list(extra_rule_files or [])
    resolved_rule_files = [expand_user_path(f, resolved_home, env=env_map) for f in rule_files_raw]

    # Build private path replacement map (longest prefix first during redaction)
    prefix_pairs: list[tuple[str, str]] = []
    for prof in profiles:
        if prof.kind == "antigravity-cli":
            agy_root = prof.antigravity_root()
            if prof.home != resolved_home:
                prefix_pairs.append((str(agy_root), f"<AGY_HOME:{prof.name}>"))
                prefix_pairs.append((str(prof.home), f"<PROFILE_HOME:{prof.name}>"))
            else:
                prefix_pairs.append((str(agy_root), "<AGY_HOME>"))
        elif prof.kind == "pi":
            prefix_pairs.append((str(prof.pi_agent_dir()), f"<PI_HOME:{prof.name}>"))
        else:
            prefix_pairs.append((str(prof.home), f"<PROFILE_HOME:{prof.name}>"))

    for ws in resolved_workspaces:
        prefix_pairs.append((str(ws), f"<WORKSPACE:{ws.name}>"))

    for hdir in resolved_hub_dirs:
        prefix_pairs.append((str(hdir), "<HUB_SKILLS>"))

    for raw_priv in cfg_data.get("private_paths") or []:
        if isinstance(raw_priv, str) and raw_priv.strip():
            expanded_priv = expand_user_path(raw_priv, resolved_home, env=env_map)
            prefix_pairs.append((str(expanded_priv), "<PRIVATE_PATH>"))

    prefix_pairs.append((str(resolved_home), "<HOME>"))

    # Deduplicate prefixes keeping longest prefixes first
    seen_prefixes: set[str] = set()
    ordered_prefixes: list[tuple[str, str]] = []
    for path_str, token in sorted(prefix_pairs, key=lambda kv: len(kv[0]), reverse=True):
        if path_str and path_str not in seen_prefixes:
            seen_prefixes.add(path_str)
            ordered_prefixes.append((path_str, token))

    baseline_overrides: dict[str, float] = {}
    raw_baselines = cfg_data.get("skill_baselines")
    if isinstance(raw_baselines, dict):
        for sname, sval in raw_baselines.items():
            ts = _parse_timestamp_override(sval)
            if ts is not None:
                baseline_overrides[str(sname)] = ts

    harness_patterns = _load_harness_injected_patterns(cfg_data.get("harness_injected_patterns"), warnings)

    return SkillGearConfig(
        user_home=resolved_home,
        manifest_path=resolved_manifest_path,
        profiles=profiles,
        workspaces=resolved_workspaces,
        hub_skills_dirs=resolved_hub_dirs,
        extra_skill_dirs=resolved_skill_dirs,
        extra_rule_files=resolved_rule_files,
        private_path_prefixes=ordered_prefixes,
        skill_baseline_overrides=baseline_overrides,
        harness_injected_patterns=harness_patterns,
        manifest=manifest_cfg,
        warnings=warnings,
    )


def _load_harness_injected_patterns(
    raw_cfg: Any,
    warnings: list[str],
) -> dict[str, list[InjectedPatternRule]]:
    patterns = default_harness_injected_patterns()
    if raw_cfg is None:
        return patterns
    if not isinstance(raw_cfg, dict):
        warnings.append("Ignoring non-mapping 'harness_injected_patterns' in config.")
        return patterns

    for raw_harness, raw_spec in raw_cfg.items():
        raw_name = str(raw_harness or "").strip()
        if raw_name in ("*", "all"):
            harness_key = "*"
        else:
            norm = normalize_harness_kind(raw_name)
            if norm is None:
                warnings.append(f"Ignoring unknown harness '{raw_harness}' in harness_injected_patterns.")
                continue
            harness_key = norm

        replace = False
        entries: Any = raw_spec
        if isinstance(raw_spec, dict):
            replace = bool(raw_spec.get("replace", False))
            entries = raw_spec.get("rules") or []
        if not isinstance(entries, list):
            warnings.append(f"Ignoring invalid rules list for '{harness_key}' in harness_injected_patterns.")
            continue

        existing = [] if replace else list(patterns.get(harness_key, []))
        by_name = {r.name: idx for idx, r in enumerate(existing)}
        for idx, item in enumerate(entries):
            if isinstance(item, str):
                rule_name = f"custom_{idx}"
                pat_str = item
                mode_val = "strip_block"
                desc = ""
                enabled = True
            elif isinstance(item, dict):
                rule_name = str(item.get("name") or f"custom_{idx}").strip()
                pat_str = str(item.get("pattern") or "")
                raw_mode = str(item.get("mode") or "strip_block").strip()
                mode_val = raw_mode if raw_mode in ("drop_turn", "strip_block") else "strip_block"
                desc = str(item.get("description") or "").strip()
                enabled = bool(item.get("enabled", True))
            else:
                warnings.append(f"Ignoring invalid pattern entry for '{harness_key}'.")
                continue

            if enabled and pat_str:
                try:
                    re.compile(pat_str)
                except re.error as exc:
                    warnings.append(f"Invalid regex for '{harness_key}.{rule_name}': {exc}")
                    continue

            rule = InjectedPatternRule(
                name=rule_name,
                pattern=pat_str,
                mode=mode_val,  # type: ignore[arg-type]
                description=desc,
                enabled=enabled,
            )
            if rule_name in by_name:
                existing[by_name[rule_name]] = rule
            else:
                by_name[rule_name] = len(existing)
                existing.append(rule)
        patterns[harness_key] = existing
    return patterns
