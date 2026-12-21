"""Repository hygiene tests: ensure no real transcripts, secrets, em dashes, or private paths."""

from __future__ import annotations

import os
import pwd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _repo_text_files() -> list[Path]:
    out: list[Path] = []
    for base in (REPO_ROOT / "skillgear", REPO_ROOT / "tests"):
        for p in base.rglob("*.py"):
            out.append(p)
    for top in ("README.md", "THIRD_PARTY_LICENSES", "pyproject.toml"):
        cand = REPO_ROOT / top
        if cand.is_file():
            out.append(cand)
    return out


def test_repo_contains_no_real_transcripts_or_em_dashes_or_upstream_badges() -> None:
    jsonl_files = list(REPO_ROOT.rglob("*.jsonl")) + list(REPO_ROOT.rglob("*.jsonl.zst"))
    assert jsonl_files == []

    real_user = pwd.getpwuid(os.getuid()).pw_name
    forbidden_fragments = [
        chr(0x2014),
        "/home/" + real_user,
        "skills" + ".sh",
        "npx " + "skills add",
        "Co-" + "Authored-By",
    ]
    for fpath in _repo_text_files():
        text = fpath.read_text(encoding="utf-8")
        for frag in forbidden_fragments:
            assert frag not in text, f"Forbidden fragment {frag!r} found in {fpath}"
