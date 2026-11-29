"""Stage 1 — Snapshot: pull tools/list from each server and write a lockfile with a hash per tool."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anyio

from .config import Config, ServerSpec
from .models import Catalog, Tool, canonical_json, sha256

LOCKFILE_VERSION = 1


def parse_tools_list(data: Any) -> list[dict[str, Any]]:
    """Accept a raw tools/list result, a JSON-RPC envelope around it, or a bare list of tools."""
    if isinstance(data, dict) and "result" in data:
        data = data["result"]
    if isinstance(data, dict) and "tools" in data:
        data = data["tools"]
    if not isinstance(data, list):
        raise ValueError("expected a tools/list result: {'tools': [...]}")
    return data


def _tool_from_raw(server: str, raw: dict[str, Any]) -> Tool:
    schema = raw.get("inputSchema") or raw.get("input_schema") or {"type": "object", "properties": {}}
    return Tool(server=server, name=raw["name"], description=raw.get("description") or "", input_schema=schema)


async def _fetch_live(spec: ServerSpec) -> list[dict[str, Any]]:
    from mcp import Client, StdioServerParameters

    if spec.command:
        target: Any = StdioServerParameters(
            command=spec.command[0], args=spec.command[1:], env={**os.environ, **spec.env}
        )
    else:
        target = spec.url
        if spec.headers:
            import httpx2  # bundled with mcp>=2
            from mcp.client.streamable_http import streamable_http_client

            target = streamable_http_client(spec.url, http_client=httpx2.AsyncClient(headers=spec.headers))
    tools: list[dict[str, Any]] = []
    async with Client(target) as client:
        cursor: str | None = None
        while True:
            result = await client.list_tools(cursor=cursor)
            tools += [t.model_dump(by_alias=True, exclude_none=True, mode="json") for t in result.tools]
            cursor = result.next_cursor
            if not cursor:
                break
    return tools


def fetch_server_tools(name: str, spec: ServerSpec, base_dir: Path) -> list[Tool]:
    if spec.fixture:
        path = Path(spec.fixture)
        path = path if path.is_absolute() else base_dir / path
        raw = parse_tools_list(json.loads(path.read_text()))
    else:
        raw = anyio.run(_fetch_live, spec)
    return [_tool_from_raw(name, r) for r in raw]


def source_label(spec: ServerSpec) -> str:
    if spec.fixture:
        return f"fixture:{spec.fixture}"
    if spec.command:
        return "stdio:" + " ".join(spec.command)
    return f"http:{spec.url}"


def build_lock(catalog: Catalog, sources: dict[str, str]) -> dict[str, Any]:
    servers: dict[str, Any] = {}
    for t in catalog.tools:
        entry = servers.setdefault(t.server, {"source": sources.get(t.server, "unknown"), "tools": []})
        entry["tools"].append({"name": t.name, "hash": t.hash, "description": t.description,
                               "inputSchema": t.input_schema})
    for entry in servers.values():
        entry["tools"].sort(key=lambda x: x["name"])
    return {
        "lockfile_version": LOCKFILE_VERSION,
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "catalog_hash": catalog.hash,
        "servers": dict(sorted(servers.items())),
    }


def snapshot(cfg: Config, only: list[str] | None = None) -> tuple[Catalog, dict[str, Any]]:
    tools: list[Tool] = []
    sources: dict[str, str] = {}
    for name, spec in cfg.servers.items():
        if only and name not in only:
            continue
        tools += fetch_server_tools(name, spec, cfg.base_dir)
        sources[name] = source_label(spec)
    catalog = Catalog(tools=tools)
    return catalog, build_lock(catalog, sources)


def write_lock(lock: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")


def load_lock(path: str | Path) -> Catalog:
    data = json.loads(Path(path).read_text())
    tools: list[Tool] = []
    for server, entry in data["servers"].items():
        for raw in entry["tools"]:
            t = _tool_from_raw(server, raw)
            if raw.get("hash") and raw["hash"] != t.hash:
                raise ValueError(f"lockfile hash mismatch for {t.id}: edited by hand? re-run snapshot")
            tools.append(t)
    return Catalog(tools=tools)


def diff_catalogs(old: Catalog, new: Catalog) -> dict[str, list[str]]:
    """Which tool ids were added, removed or had their name/description/schema changed."""
    o, n = old.by_id(), new.by_id()
    return {
        "added": sorted(set(n) - set(o)),
        "removed": sorted(set(o) - set(n)),
        "changed": sorted(i for i in set(o) & set(n) if o[i].hash != n[i].hash),
    }


def lock_fingerprint(path: Path) -> str:
    return sha256(canonical_json(json.loads(path.read_text())["servers"]))[:16]
