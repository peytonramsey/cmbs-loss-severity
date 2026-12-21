PY ?= python

.PHONY: install figures lint format test all

install:  ## Install runtime + dev dependencies and the local package
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e .

figures:  ## Rebuild every PNG in reports/figures/
	$(PY) scripts/make_figures.py
	$(PY) scripts/export_notebook_figures.py

lint:  ## Check style
	ruff check src scripts tests
	ruff format --check src scripts tests

format:  ## Auto-fix style
	ruff check --fix src scripts tests
	ruff format src scripts tests

test:  ## Run unit tests
	$(PY) -m pytest -q

all: lint test figures
