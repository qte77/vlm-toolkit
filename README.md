# vlm-toolkit

Local GGUF VLM + small-object detector for headless robotics and CLI use.

- Two-stage pipeline: YOLO26 fast detector → GGUF VLM describer.
- Backends: in-process (`llama-cpp-python`) or HTTP (`llama-server`).
- Python `>=3.11,<3.13`. Apache-2.0.

**Status:** Draft / pre-`v0.1.0`. Public API is not yet stable.

## Development

- `make setup` installs the dev and test extras (needs [`uv`](https://docs.astral.sh/uv/)).
- `make validate` runs the format check, lint, type check and tests.
- `make setup_models` downloads the weights in `src/vlm_toolkit/models.toml` to `~/.cache/vlm-toolkit/models` (several GB for all; select with `MODELS="moondream yolo26n"`, move with `MODELS_DIR=path`). Without make: `uv run python -m vlm_toolkit.setup_models [KEY ...] [--cache-dir DIR]`, where each `KEY` is an entry in `models.toml` (default: all) and `DIR` defaults to `~/.cache/vlm-toolkit/models`.
- `make check_links` checks links with [`lychee`](https://github.com/lycheeverse/lychee).

**Background:** used as the *perceive* step of a [self-driving-lab agent loop](https://qte77.github.io/open-self-driving-lab-agent-loop/).

**Consumers (planned):**

- [qte77/agentic-cax-gauge](https://github.com/qte77/agentic-cax-gauge) — optional VLM annotation of CAx renders.
- [qte77/i3mega-pipettebot](https://github.com/qte77/i3mega-pipettebot) (archived) — overhead-cam pipetting anomaly detection; integration draft kept in [`docs/consumers.md`](docs/consumers.md).
- [qte77/so101-biolab-automation](https://github.com/qte77/so101-biolab-automation) (archived) — dual SO-101 robot-arm perception; integration draft kept in [`docs/consumers.md`](docs/consumers.md).

**Related:** [qte77/cc-senses-plugin](https://github.com/qte77/cc-senses-plugin) — the Claude Code plugin whose `cc_vlm` `processor.py`, `server_manager.py` and `models.toml` VLM entries were the starting point here; it keeps its own `cc_vlm/` (see [`docs/architecture.md`](docs/architecture.md)).

- [`docs/architecture.md`](docs/architecture.md) — scope, locked decisions, public API, branch protection.
- [`docs/UserStory.md`](docs/UserStory.md) — acceptance criteria for `v0.1.0`.
- [`docs/consumers.md`](docs/consumers.md) — integration drafts and ADR text for downstream repos.
