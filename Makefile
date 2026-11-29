.PHONY: install test lint demo demo-groq clean

install:
	uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"

test:
	.venv/bin/pytest

lint:
	.venv/bin/ruff check src tests

demo:
	PATH=.venv/bin:$$PATH scripts/demo.sh mock:lexical

demo-groq:
	PATH=.venv/bin:$$PATH scripts/demo.sh groq:llama-3.1-8b-instant

clean:
	rm -rf .toolscope .pytest_cache .ruff_cache
