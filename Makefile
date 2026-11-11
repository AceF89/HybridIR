.PHONY: install lint fmt test eval-demo clean
PY := .venv/bin/python

install:
	uv pip install -e ".[dev]"

lint:
	.venv/bin/ruff check src tests
	.venv/bin/mypy src

fmt:
	.venv/bin/ruff format src tests
	.venv/bin/ruff check --fix src tests

test:
	.venv/bin/pytest -m "not heavy"

eval-demo:
	$(PY) -m hybridir.cli eval-demo

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache runs
