# brain

Search and retrieval services for the brain repository.

## Modules

### `brain_search` (SEARCH-001)

A self-contained, horizontally-scalable search module providing hybrid
(semantic + lexical) retrieval. Pure-Python core with zero dependencies;
Qdrant and FastAPI are opt-in extras.

```python
from brain_search import build_service

service = build_service()

service.handle_index({"documents": [
    {"id": "1", "content": "The brain stores episodic memory",
     "metadata": {"source": "memory"}},
]})

service.handle_search({"query": "episodic memory", "mode": "hybrid"})
service.handle_stats()
service.handle_delete({"ids": ["1"]})
```

See [`docs/SEARCH-001.md`](docs/SEARCH-001.md) for the full design record and
[`STRUCTURE.md`](STRUCTURE.md) for the repository layout.

## Getting started

```bash
python -m pytest            # run the test suite (zero deps required)
pip install -e .[qdrant,http]  # optional production extras
```

## License

MIT.
