"""Small text utilities shared by lint, collide (TF-IDF fallback) and the mock model."""

from __future__ import annotations

import math
import re

_WORD = re.compile(r"[a-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SLUG = re.compile(r"(?<![\w./~-])[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(?:#\d+)?(?![\w/])")

STOP = set(
    "a an the and or of to in on for with by from at as is are be this that it its into your you me my "
    "i we our can will would should please do does what which who how any all some there their then "
    "than so if not no".split()
)

SYNONYMS = {
    "repository": "repo", "repositories": "repo", "repos": "repo",
    "pr": "pull", "prs": "pull",
    "ticket": "issue", "tickets": "issue", "issues": "issue",
    "folder": "directory", "folders": "directory", "dir": "directory", "directories": "directory",
    "msg": "message", "messages": "message",
}


def stem(w: str) -> str:
    """Tiny suffix stripper: create/creates/created -> creat, issue/issues -> issu."""
    w = SYNONYMS.get(w, w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def split_identifier(name: str) -> list[str]:
    return [p.lower() for p in re.split(r"[_\-\s./]+", _CAMEL.sub(" ", name)) if p]


def tokens(text: str, *, keep_stop: bool = False) -> list[str]:
    out = [stem(w) for w in _WORD.findall(_CAMEL.sub(" ", text).lower())]
    return out if keep_stop else [w for w in out if w not in STOP]


def repo_slugs(text: str) -> list[str]:
    """owner/repo looking strings (not local paths like ./src or /var/log)."""
    return [m.rstrip(".-") for m in _SLUG.findall(text) if not m.startswith((".", "/", "~"))]


def approx_tokens(text: str) -> int:
    """Rough LLM token count (≈4 chars/token); good enough to compare description overhead."""
    return max(1, math.ceil(len(text) / 4)) if text else 0
