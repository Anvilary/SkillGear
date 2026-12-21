# SkillGear

**Harness-aware, local-first session mining for Agent Skills.**

Part of the Anvilary Tools **Gear Series**. SkillGear indexes local coding-agent session histories across Claude Code, isolated Codex CLI homes, Antigravity CLI profile homes, and Pi to produce sanitized, evidence-backed Agent Skill proposals.

## Core Design

- **Manifest-driven multi-profile discovery**: Reads an Agent Hub profile map (`~/.config/agent-hub/manifest.yaml` by default, configurable via CLI/env/config) or explicit per-harness paths without hardcoding user directories.
- **Deterministic local indexer**: Streams JSONL session transcripts, deduplicates resumed or forked sessions, strips injected skill catalogs and compaction summaries, and extracts mid-flow corrections, hard requirements, repeated commands, and pasted handoff workflows.
- **Honest skill-usage evidence**: Separately tracks which skills were *visible* to the agent versus *actually read* via `SKILL.md` reads or skill invocations, explicitly reporting `unknown` where a harness log format does not expose that telemetry.
- **Post-creation baselining**: Evaluates each existing skill only against sessions dated on or after that skill's creation timestamp.
- **Pre-model privacy gate**: Deterministically redacts secrets, tokens, private keys, and private filesystem paths before any digest or proposal can reach an external model or leave the local index.
- **Actionable skill proposals**: Generates proposals containing sanitized evidence, overlap checks against existing skills and standing rules (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`), a `should_trigger` prompt, a `should_not_trigger` prompt, and an explicit pass condition.

## Upstream Attribution and Changes

SkillGear's multi-phase mining workflow and signal taxonomy are adapted from [Sagart-cactus/skill-miner](https://github.com/Sagart-cactus/skill-miner) (MIT License, Copyright (c) 2026 Sagar Trivedi; see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

SkillGear is an independent implementation with the following changes from upstream:

1. **Deterministic local indexing engine**: Replaces manual/prompt-only ad-hoc digestion with a repeatable Python package and CLI that parse native transcript formats directly.
2. **Multi-profile and Antigravity CLI support**: Adds profile-map ingestion (`~/.config/agent-hub/manifest.yaml`), isolated Codex CLI homes, Antigravity CLI profile homes (`<home>/.gemini/antigravity-cli/`), Claude Code, and Pi, while removing upstream badges, marketplace install links, and external telemetry references.
3. **Resume deduplication and noise stripping**: Deduplicates resumed/forked turn prefixes and filters out injected skill catalogs, system wrappers, and compaction summaries before signal scoring.
4. **Visible vs. read skill telemetry and baselining**: Distinguishes skill visibility from actual `SKILL.md` reads, labels missing harness telemetry as `unknown`, and baselines existing skills strictly on sessions after each skill existed.
5. **Strict redaction boundary and eval specs**: Enforces secret and private-path redaction prior to any model-bound export and attaches overlap assessments, trigger/non-trigger prompts, and pass conditions to every proposal.

## Supported Harnesses and Configurable Paths

All paths are configurable via CLI flags, environment variables, or a JSON/YAML config file:

- **Agent Hub Manifest**: `--manifest` or `SKILLGEAR_MANIFEST` (defaults to `<user-home>/.config/agent-hub/manifest.yaml`)
- **User Home Root**: `--user-home` or `SKILLGEAR_USER_HOME` (prevents isolated profile `$HOME` values from breaking `~` expansion in manifest entries)
- **Claude Code**: `<claude_home>/projects/<project-dir>/*.jsonl` (plus `<session>/subagents/*.jsonl`)
- **Codex CLI**: `<codex_config_home>/sessions/**/rollout-*.jsonl` (and `codex exec --json` streams)
- **Antigravity CLI**: `<profile_home>/.gemini/antigravity-cli/brain/<conversation_id>/.system_generated/logs/transcript_full.jsonl` (falling back to `transcript.jsonl`)
- **Pi**: `<pi_agent_home>/sessions/**/*.jsonl` (active branch from leaf to root)

## CLI Overview

Requires Python 3.11 or later (uses stdlib `tomllib` for TOML configuration). Once installed in a virtual environment (`pip install -e .`), the `skillgear` CLI (or `python3 -m skillgear`) provides:

- `skillgear inventory` - List configured profiles, existing skills (with creation timestamps), and standing rules.
- `skillgear index` - Run local deterministic indexing, resume deduplication, noise stripping, signal extraction, and skill-usage baselining.
- `skillgear health` - Show per-skill post-creation visibility/read rates, `unknown` telemetry shares, estimated relevant-session denominators, and before/after corrections.
- `skillgear propose` - Generate sanitized, overlap-aware skill proposals with trigger prompts and pass conditions.
- `skillgear review-sheet` - Write a private (`0600`) review sheet with bounded snippets, overlap scores, rule-candidate targets, and Hub skill health.
- `skillgear export-bundle` - Produce a redaction-verified bundle safe to pass to an external model for optional synthesis.

## Example Output (Synthetic Data)

The following example illustrates the Markdown output produced from synthetic multi-harness transcripts across three fictional workspaces (`acme-api`, `acme-web`, `acme-cli`). All counts, dates, skill names, and snippets below are synthetic.

### Example `skillgear health --hub-only --format markdown`

```markdown
# SkillGear Hub Skill Health Report

Note: `relevant_sessions (est.)` and `read_relevant (est.)` are estimates. Matching rule: Estimated post-creation non-excluded sessions whose user turns or cwd context mention the skill name, share >=2 distinct stemmed name/description tokens, or read the skill.

| skill | since | post_sessions | relevant_sessions (est.) | visible | read_all | read_relevant (est.) | never_read_status | unknown_telemetry_share_by_harness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| commit-sign | 2026-03-10 (git:hub) | 40 | 14 (est.) | 18/20 (90.0%) | 6/35 (17.1%) | 6/12 (50.0%, est.) | active | antigravity-cli(n=12, vis_unk=100%, read_unk=8%); claude(n=8, vis_unk=100%, read_unk=25%); codex(n=20, vis_unk=0%, read_unk=10%) |
| ui-layout-qa | 2026-04-01 (hub:mtime) | 18 | 5 (est.) | 8/8 (100.0%) | 0/16 (0.0%) | 0/5 (0.0%, est.) | NEVER READ (0 observed reads) | antigravity-cli(n=6, vis_unk=100%, read_unk=0%); claude(n=4, vis_unk=100%, read_unk=0%); codex(n=8, vis_unk=0%, read_unk=25%) |
```

### Example `skillgear review-sheet --format markdown`

```markdown
# SkillGear Sanitized Review Sheet

Allowed `label` values: `useful` | `noise` | `already covered`

| id | proposal_title | tier | scope | first_date | last_date | sessions | cwds | harnesses | corrections | overlap | rule_target | top_overlapping_skill | evidence_snippets (<=3, <=200ch) | label | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | Verify database migrations before tagging releases | build-first | cross-project | 2026-04-02 | 2026-04-18 | 6 | 3 | 2 (claude,codex) | 4 | create-new(none) | - | none | No, always verify database migration dry runs before tagging releases. ;; You should have run the migration check before tagging. | | |
| P02 | Don't use legacy-mock for now | rule-candidate | cross-project | 2026-04-05 | 2026-04-14 | 3 | 2 | 1 (codex) | 3 | create-new(none) | AGENTS.md (new) | none | Don't use legacy-mock for now; use fake-transport instead. | | |
| P03 | Inspect failing endpoint handlers and verify status codes | prompt-template | cross-project | 2026-04-04 | 2026-04-16 | 4 | 3 | 1 (claude) | 0 | create-new(none) | - | none | Inspect failing endpoint handlers, verify status codes, and never skip schema validation. | | |
| P04 | Review pull request diffs for policy compliance | fold-into-existing | cross-project | 2026-04-06 | 2026-04-19 | 5 | 2 | 2 (claude,codex) | 2 | already covered by pr-check | - | pr-check (0.640) | Review open pull request diffs and policy compliance before merge. | | |
| P05 | Regenerate synthetic-widget protobuf stubs | nice-to-have | project-specific | 2026-04-08 | 2026-04-15 | 5 | 1 | 1 (codex) | 2 | create-new(none) | - | none | Always regenerate synthetic-widget protobuf stubs after editing proto files. | | |
```

## Limitations

- **Heuristic relevance estimate**: Opportunity-aware `relevant_sessions (est.)` and `read_relevant (est.)` denominators rely on deterministic lexical matching against a skill's name, stemmed description tokens, and working-directory path tails (plus observed reads). Generic description terms can inflate estimated relevant sessions with false positives, while terse user turns can be missed; treat relevant-session read rates as directional estimates alongside all-session denominators.
- **Harness telemetry gaps**: Not every harness exposes full skill-lifecycle telemetry. Where transcripts omit injected skill catalogs (`visible`) or `SKILL.md` read events (`read`), SkillGear preserves `unknown` denominators and per-harness unknown shares rather than inferring zeroes. Manifest-excluded harnesses are omitted from both visible and relevant denominators and reported as `N/A`.
- **No model pass (deterministic extraction)**: Transcript parsing, noise stripping, fixed-anchor clustering, overlap scoring, redaction, and review-sheet generation run strictly locally and deterministically without LLM calls. Subtle semantic paraphrases of the same workflow across differently worded prompts may remain split until an explicitly authorized downstream model pass is run on a redaction-verified `skillgear export-bundle`.

## Licensing

- Original SkillGear code is Copyright 2026 Anvilary Tools and distributed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
- Third-party upstream attribution and MIT license text for `Sagart-cactus/skill-miner` (`b88bdb712806053c73a12d206608f72126f2a759`) are recorded in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
