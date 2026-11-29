from __future__ import annotations

from pathlib import Path

import pytest

from toolscope.config import ServerSpec
from toolscope.models import Catalog, Task, Tool
from toolscope.snapshot import fetch_server_tools

ROOT = Path(__file__).resolve().parents[1]


def load_catalog(*servers: str) -> Catalog:
    return Catalog(tools=[t for s in servers for t in fetch_server_tools(s, ServerSpec(fixture=f"catalogs/{s}.json"), ROOT)])


@pytest.fixture(scope="session")
def base_catalog() -> Catalog:
    return load_catalog("github", "filesystem", "slack", "notion")


@pytest.fixture(scope="session")
def pr_catalog() -> Catalog:
    return load_catalog("github", "filesystem", "slack", "notion", "linear")


@pytest.fixture(scope="session")
def all_tasks():
    from toolscope.tasks import load_tasks

    return load_tasks([ROOT / "tasks"])


@pytest.fixture
def tiny_catalog() -> Catalog:
    schema = {"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"},
                                               "title": {"type": "string"}}, "required": ["owner", "repo", "title"]}
    return Catalog(tools=[
        Tool(server="gh", name="create_issue", description="Create a new issue in a GitHub repository", input_schema=schema),
        Tool(server="gh", name="list_issues", description="List issues in a GitHub repository",
             input_schema={"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}},
                           "required": ["owner", "repo"]}),
        Tool(server="fs", name="read_text_file", description="Read a local text file from disk",
             input_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
    ])


@pytest.fixture
def tiny_tasks() -> list[Task]:
    return [
        Task(id="t1", query="Open an issue in acme/web: login broken", accept=["gh/create_issue"], args={"owner": "acme"}),
        Task(id="t2", query="Show open issues in acme/web", accept=["gh/list_issues"]),
        Task(id="t3", query="Read ./notes/todo.md", accept=["fs/read_text_file"]),
        Task(id="t4", query="Write a haiku about rain", accept=["none"], kind="none"),
        Task(id="t5", query="Create a Linear ticket", accept=["linear/linear_create_issue"]),  # not eligible here
    ]
