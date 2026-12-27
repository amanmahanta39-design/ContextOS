"""Offline tests: no Groq key or model download needed.
Place beside contextos.py and run:  python -m pytest test_contextos.py -q
"""
import hashlib
import os
import sys
import tempfile
import types

import numpy as np
import pytest

os.environ["QDRANT_PATH"] = tempfile.mkdtemp()  # never touch real data


class FakeModel:
    """Bag-of-words vectors in place of the real embedding model."""
    def __init__(self, name):
        pass

    def get_sentence_embedding_dimension(self):
        return 64

    def _one(self, text):
        v = np.zeros(64)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode(self, x, **kw):
        return self._one(x) if isinstance(x, str) else np.array([self._one(t) for t in x])


sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=FakeModel)
import contextos as c  # noqa: E402


class FakeLLM:
    def complete_json(self, system, user, **kw):
        if "request-understanding" in system:
            return {"primary_intent": "task_execution", "confidence": 0.9,
                    "entities": [{"name": "login", "entity_type": "topic"}]}
        if "sufficiency" in system:
            return {"sufficient": False, "retrieval_request": {"topic": "login"}}
        return {}  # makes compression fail safely


@pytest.fixture(scope="module")
def system():
    s = c.ContextOS.__new__(c.ContextOS)
    s.llm = FakeLLM()
    s.embeddings = c.EmbeddingService()
    s.store = c.ContextStore(s.embeddings)
    s.understanding = c.UnderstandingModule(s.llm)
    s.sufficiency = c.ContextSufficiencyChecker(s.llm)
    s.retrieval = c.DynamicContextRetrieval(s.store)
    s.reranker = c.ContextReranker()
    s.compression = c.ContextCompression(s.llm, s.embeddings)
    s.assembly = c.ContextAssembly()
    s.rule = s.add_context("instructions", "Never change the public API.")
    s.cfg = s.add_context("documents", "SESSION_TTL is 30 seconds.")
    s.log = s.add_context("documents", "Login request timeout in auth service.",
                          depends_on=[s.cfg])
    s.add_context("documents", "Login request timeout in auth service.")
    return s


def ids(result):
    return [i["id"] for i in result["context_package"]["items"]]


def test_pipeline_keeps_constraint_and_dependency(system):
    r = system.process_request("fix the login timeout")
    assert r["status"] == "context_retrieved"
    assert {system.rule, system.cfg} <= set(ids(r))


def test_duplicate_is_removed(system):
    r = system.process_request("fix the login timeout")
    texts = [i["text"] for i in r["context_package"]["items"]]
    assert len(texts) == len(set(texts))


def test_tiny_budget_never_drops_constraint(system):
    r = system.process_request("fix the login timeout", token_budget=5)
    assert system.rule in ids(r)
    assert r["context_package"]["warnings"]


def test_update_and_rollback(system):
    store = system.store
    first = store.history(system.cfg)[0]["version"]
    store.update_context(system.cfg, "SESSION_TTL is 60 seconds.")
    store.rollback(system.cfg, first)
    assert "30" in store.get_point(system.cfg)["payload"]["content"]


def test_reranker_handles_cycles():
    cands = [c.ContextCandidate(id="a", text="login", payload={}, depends_on=["b"]),
             c.ContextCandidate(id="b", text="other", payload={}, depends_on=["a"])]
    out = c.ContextReranker().rerank(c.TaskSpec(query="login"), cands)
    assert sorted(x.id for x in out) == ["a", "b"]
