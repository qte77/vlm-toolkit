.SILENT:
.PHONY: setup validate setup_models check_links help
.DEFAULT_GOAL := help

# `dev` and `test` are extras in pyproject.toml, not dependency groups.
UV_RUN := uv run --extra dev --extra test

# Weight download location, and the models.toml keys to fetch (empty = all).
MODELS_DIR ?= $(HOME)/.cache/vlm-toolkit/models
MODELS ?=


setup: ## Install the package with dev + test extras
	uv sync --extra dev --extra test

validate: ## Format check, lint, type check, tests
	$(UV_RUN) ruff format --check .
	$(UV_RUN) ruff check .
	$(UV_RUN) pyright
	$(UV_RUN) pytest -q

setup_models: ## Download GGUF + YOLO weights (MODELS="moondream yolo26n", MODELS_DIR=path)
	uv run python -m vlm_toolkit.setup_models $(MODELS) --cache-dir "$(MODELS_DIR)"

check_links: ## Check links in README.md and docs/ (needs lychee)
	lychee README.md docs/

help: ## Show this help
	grep -E '^[a-z_]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/^([a-z_]+):.*## /  make \1\t/'
