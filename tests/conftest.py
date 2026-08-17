"""Shared pytest fixtures for the brain_search test suite."""

from __future__ import annotations

import pytest

from brain_search import HashingEmbedder, SearchConfig, SearchDocument, build_service


@pytest.fixture()
def config() -> SearchConfig:
    # A small embedding dim keeps the test vectors cheap while still exercising
    # collision behaviour meaningfully.
    return SearchConfig(embedder_dim=256, batch_size=4, max_top_k=50, default_page_size=5)


@pytest.fixture()
def embedder(config: SearchConfig) -> HashingEmbedder:
    return HashingEmbedder(dim=config.embedder_dim)


@pytest.fixture()
def corpus() -> list[SearchDocument]:
    return [
        SearchDocument(
            id="mem-1",
            content="The hippocampus consolidates episodic memory during sleep",
            metadata={"source": "memory", "score": 0.9},
        ),
        SearchDocument(
            id="mem-2",
            content="Working memory holds information for short periods of time",
            metadata={"source": "memory", "score": 0.4},
        ),
        SearchDocument(
            id="agent-1",
            content="The agent plans actions using a reward-driven policy",
            metadata={"source": "agent", "score": 0.7},
        ),
        SearchDocument(
            id="agent-2",
            content="Reinforcement learning trains agents from delayed rewards",
            metadata={"source": "agent", "score": 0.8},
        ),
        SearchDocument(
            id="core-1",
            content="Vector embeddings capture semantic similarity between texts",
            metadata={"source": "core", "score": 0.6},
        ),
    ]


@pytest.fixture()
def service(config, corpus):
    svc = build_service(config)
    svc.handle_index({"documents": [d.as_dict() for d in corpus]})
    return svc
