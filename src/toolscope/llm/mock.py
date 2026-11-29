"""``mock:lexical`` — a deterministic, offline stand-in for an LLM tool selector.

It is NOT a model and its numbers are NOT findings. It exists so that the whole pipeline (eval,
cache, diff gate, fixer, report, GitHub Action) can run in CI and in tests without API keys,
while still behaving like a selector that only sees descriptions:

* each tool is scored against the query with BM25 over its name + description;
* scores become probabilities via a softmax, plus a small bonus for tools listed earlier
  (position bias); one tool is sampled with a seeded RNG;
* "no tool" is chosen when nothing scores above a threshold.

Because IDF and the softmax are computed over the whole catalog, adding a server whose tools
share vocabulary with existing ones genuinely splits probability mass — the same interference
mechanism ToolScope measures in real models.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from typing import Any

from ..text import repo_slugs, split_identifier, stem, tokens
from . import Selection

K1, B = 1.2, 0.3
TEMPERATURE = 0.2
POSITION_BONUS = 0.3
NONE_THRESHOLD = 2.2
NAME_WEIGHT = 2


def _doc_tokens(fn: dict[str, Any]) -> list[str]:
    name_toks = [stem(t) for t in split_identifier(fn["name"])]
    params = list((fn.get("parameters") or {}).get("properties", {}).keys())
    param_toks = [stem(t) for p in params for t in split_identifier(p)]
    return name_toks * NAME_WEIGHT + tokens(fn.get("description") or "") + param_toks


# A real model knows that "file a bug" means create and "close #42" means update. This tiny intent
# map stands in for that understanding so the simulation is not dominated by verb mismatches.
INTENTS = {
    "create": "open file log raise report new make write start put track add set up cut".split(),
    "list": "show list enumerate backlog which what".split(),
    "search": "find search look hunt query anywhere across locate".split(),
    "update": "close rename change edit assign reopen mark move remove bump retitle".split(),
    "comment": "comment reply note respond tell leave ask drop".split(),
    "get": "fetch read detail summary status who".split(),
    "post": "send post announce".split(),
}
_INTENT_OF = {stem(w): k for k, ws in INTENTS.items() for w in ws}


def _query_tokens(query: str) -> list[str]:
    toks = tokens(query)
    toks += [_INTENT_OF[t] for t in toks if t in _INTENT_OF]
    if repo_slugs(query):  # a model knows "acme/storefront" names a repository
        toks += ["repo", "owner"]
    return toks


class MockBackend:
    def __init__(self, spec: str = "mock:lexical"):
        self.spec = spec

    def scores(self, query: str, tools: list[dict[str, Any]]) -> list[float]:
        docs = [_doc_tokens(t["function"]) for t in tools]
        n = len(docs)
        avgdl = sum(len(d) for d in docs) / max(n, 1)
        df = Counter(w for d in docs for w in set(d))
        q = _query_tokens(query)
        out = []
        for d in docs:
            tf = Counter(d)
            s = 0.0
            for w in set(q):
                if w not in tf:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * len(d) / avgdl))
            out.append(s)
        return out

    def select(self, system: str, query: str, tools: list[dict[str, Any]], *, seed: int,
               temperature: float) -> Selection:  # noqa: ARG002
        rng = random.Random(int(hashlib.sha256(f"{seed}|{query}".encode()).hexdigest()[:12], 16))
        raw = self.scores(query, tools)
        if not tools or max(raw) < NONE_THRESHOLD:
            return Selection(tool=None, prompt_tokens=None)
        n = len(tools)
        logits = [s / TEMPERATURE + POSITION_BONUS * (1 - i / max(n - 1, 1)) for i, s in enumerate(raw)]
        m = max(logits)
        w = [math.exp(x - m) for x in logits]
        r = rng.random() * sum(w)
        acc = 0.0
        idx = n - 1
        for i, wi in enumerate(w):
            acc += wi
            if r <= acc:
                idx = i
                break
        fn = tools[idx]["function"]
        return Selection(tool=fn["name"], arguments=fill_arguments(fn.get("parameters") or {}, query))

    def complete(self, prompt: str, *, seed: int = 0, temperature: float = 0.0, max_tokens: int = 800) -> str:
        raise NotImplementedError("mock backend has no free-text completion; the fixer uses a heuristic")


# -- argument filling -----------------------------------------------------------------------------
_NUM = re.compile(r"(?:#|\bissue\s+(?:number\s+)?|\bpr\s+#?|\bpull request\s+#?|\bnumber\s+)(\d+)", re.I)
_PATH = re.compile(r"(?:^|\s)((?:\.{0,2}/|~/)?[\w.-]+(?:/[\w.*-]+)*\.\w+|\.{1,2}/[\w./-]*|/[\w./-]+)")


def _default(prop: dict[str, Any]) -> Any:
    t = prop.get("type")
    if "enum" in prop:
        return prop["enum"][0]
    return {"string": "x", "number": 1, "integer": 1, "boolean": False, "array": [], "object": {}}.get(t, "x")


def fill_arguments(schema: dict[str, Any], query: str) -> dict[str, Any]:
    props: dict[str, Any] = schema.get("properties", {})
    args: dict[str, Any] = {}
    slugs = repo_slugs(query)
    owner, repo = (slugs[0].split("#")[0].split("/", 1) if slugs else (None, None))
    num = _NUM.search(query)
    path = _PATH.search(query)
    for name in schema.get("required", []):
        prop = props.get(name, {})
        low = name.lower()
        if low == "owner" and owner:
            args[name] = owner
        elif low == "repo" and repo:
            args[name] = repo
        elif low.endswith("number") and num:
            args[name] = int(num.group(1))
        elif low in ("path", "source") and path:
            args[name] = path.group(1).strip()
        elif low in ("channel_id",) and (m := re.search(r"\bC[0-9A-Z]{6,}\b", query)):
            args[name] = m.group(0)
        elif low in ("user_id",) and (m := re.search(r"\bU[0-9A-Z]{6,}\b", query)):
            args[name] = m.group(0)
        elif low in ("thread_ts", "timestamp") and (m := re.search(r"\b\d{10}\.\d{6}\b", query)):
            args[name] = m.group(0)
        elif low == "teamid" and (m := re.search(r"\bteam\s+([A-Z]{2,})\b", query)):
            args[name] = m.group(1)
        elif low in ("id", "issueid") and (m := re.search(r"\b[A-Z]{2,}-\d+\b", query)):
            args[name] = m.group(0)
        elif prop.get("type") == "string" and low in ("title", "body", "text", "message", "content", "q", "query", "name"):
            args[name] = query[:80]
        else:
            args[name] = _default(prop)
    return args
