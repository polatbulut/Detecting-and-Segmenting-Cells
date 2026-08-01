PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help venv install run lint format typecheck test coverage check clean distclean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

venv: $(BIN)/python ## Create the virtual environment

install: venv ## Install the package with its development dependencies
	$(BIN)/python -m pip install -e ".[dev]"

run: ## Run the full pipeline over data/ and write to output/
	$(BIN)/cellseg

lint: ## Check formatting and lint rules
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: ## Apply formatting and auto-fixable lint rules
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

typecheck: ## Run static type checking
	$(BIN)/mypy

test: ## Run the test suite
	$(BIN)/pytest

coverage: ## Run the test suite with a coverage report
	$(BIN)/pytest --cov=cellseg --cov-report=term-missing

check: lint typecheck test ## Run every quality gate

clean: ## Remove generated outputs and caches
	rm -rf output .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +

distclean: clean ## Also remove the virtual environment
	rm -rf $(VENV)
