# CLAUDE.md

Guidance for agents and contributors working in this repository.

## Stack

- **Language:** Python 3.10+ (developed on 3.14).
- **Package manager:** pip + `pyproject.toml` (setuptools backend).
- **Test runner:** pytest (`python -m pytest`).
- **Core has zero runtime dependencies.** `qdrant-client` and `fastapi` are
  optional extras (`pip install brain-search[qdrant,http]`).

## Layout

See `STRUCTURE.md`. Only `src/`, `tests/`, and `docs/` are top-level folders;
never create a new one. Source lives under `src/brain_search/`.

## Commands

```bash
python -m pytest                                  # run the test suite
python -m pytest --cov=brain_search               # with coverage
python -m pytest tests/test_backend.py            # one module
```

## Coding standards

- Pure functions where possible; state is confined to the index/backend.
- Keep request handlers **stateless** so the service scales horizontally.
- **Paginate** any list endpoint; never return an unbounded collection.
- **Batch** writes and fetches — no N+1 round-trips.
- **Validate** inputs at the boundary (`models.py`, `service.py`) and raise
  the specific exception from `exceptions.py`.
- Optional dependencies are imported lazily and guarded with a clear
  `ConfigurationError` when absent.
- Lint with ruff (`line-length=100`, rules E/F/I/W/UP/B).

## Adding a new module

1. Place source under `src/<module>/` and tests under `tests/test_<module>.py`.
2. Export the public API from the package `__init__.py`.
3. Add a design record under `docs/`.
4. Update `STRUCTURE.md`'s "Current contents" section.
5. Ensure `python -m pytest` is green and coverage stays ≥ 90%.
