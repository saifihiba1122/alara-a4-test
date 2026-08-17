# Repository structure

This repository has a fixed top-level layout. **Never create a new top-level
folder.** Place every file inside one of the existing folders below.

| Folder  | Purpose                                                        |
|---------|---------------------------------------------------------------|
| `src/`  | Application source code. Packages live under `src/<pkg>/`.    |
| `tests/`| Automated tests (pytest), mirroring the source layout.        |
| `docs/` | Project documentation and design records.                     |

Root-level configuration files (`pyproject.toml`, `.gitignore`, `README.md`,
`STRUCTURE.md`, `CLAUDE.md`) are permitted at the repository root.

## Current contents

```
src/brain_search/        # SEARCH-001: search module
    __init__.py          #   public API
    __about__.py         #   version
    config.py            #   SearchConfig
    exceptions.py        #   error hierarchy
    models.py            #   SearchDocument / SearchQuery / SearchHit / SearchPage / IndexStats
    pipeline.py          #   normalize / tokenize
    embeddings.py        #   SparseVector, HashingEmbedder, TfidfEmbedder
    filters.py           #   metadata filter evaluation
    backend.py           #   SearchBackend ABC + InMemorySearchBackend
    qdrant_backend.py    #   QdrantSearchBackend (optional dep)
    index.py             #   SearchIndex facade
    service.py           #   SearchService (stateless handlers)
    factory.py           #   build_backend / build_service
    app.py               #   optional FastAPI layer
tests/                   # pytest suite (mirrors src)
docs/SEARCH-001.md       # design record for the search module
```

## Conventions

- **src layout.** Import packages as `import brain_search`; `pyproject.toml`
  configures `pythonpath = ["src"]` for tests.
- **One responsibility per module.** Backends, embedders, the index facade,
  and the service layer are kept separate so they can be tested and swapped
  independently.
- **Optional dependencies are guarded.** Importing `brain_search` never
  requires `qdrant-client` or `fastapi`; those are only needed when their
  backend / HTTP layer is actually used.
