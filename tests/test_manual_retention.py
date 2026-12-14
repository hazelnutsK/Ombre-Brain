"""Explicit retention never needs a real vault, provider, or network."""

from unittest.mock import AsyncMock, Mock

import pytest

from bucket_manager import BucketManager
from decay_engine import DecayEngine
from ombrebrain.policy.surfacing import SurfacePolicyVM
import tools._runtime as rt
from tools.breath.search import _can_surface_search, surface_search
from tools.trace.core import trace_core
from utils import load_config
from web.event_preview import eligible
from web.hooks import _recall_visible


@pytest.fixture
def manual(test_config, fake_embedding_engine):
    cfg = dict(test_config, memory_retention="manual")
    manager = BucketManager(cfg, embedding_engine=fake_embedding_engine)
    return manager, DecayEngine(cfg, manager)


def test_existing_config_keeps_retention_default(tmp_path):
    path = tmp_path / "existing.yaml"
    path.write_text("decay:\n  lambda: 0.9\n  threshold: 100\n", encoding="utf-8")
    cfg = load_config(str(path))
    assert cfg["memory_retention"] == "manual"
    assert DecayEngine(cfg, None).manual_retention


@pytest.mark.parametrize("importance", [1, 4, 5, 10])
def test_no_expiration_even_for_missing_dates(manual, importance):
    manager, engine = manual
    meta = dict(type="dynamic", arousal=.65, importance=importance, activation_count=2)
    scores = {engine.calculate_score(dict(meta, created=stamp, last_active=stamp))
              for stamp in ("1970-01-01", "2001-01-01", "2100-12-01", "invalid", None)}
    assert len(scores) == 1 and min(scores) > 0
    assert manager.w_time == 0
    assert engine.calculate_score(dict(meta, importance=9)) > engine.calculate_score(dict(meta, importance=3))


@pytest.mark.asyncio
async def test_maintenance_repairs_without_auto_resolve_or_archive(manual, monkeypatch):
    manager, engine = manual
    old = {"id": "old", "content": "example", "metadata": {
        "type": "dynamic", "importance": 1, "last_active": "1980-01-01"}}
    monkeypatch.setattr(manager, "list_all", AsyncMock(return_value=[old]))
    monkeypatch.setattr(manager, "archive", AsyncMock())
    monkeypatch.setattr(manager, "update", AsyncMock())
    monkeypatch.setattr(engine, "_self_heal_embeddings", AsyncMock(return_value=1))
    engine.threshold = 9999
    result = await engine.run_decay_cycle()
    assert result["archived"] == result["auto_resolved"] == 0
    assert result["backfilled_embeddings"] == 1
    manager.archive.assert_not_awaited()
    manager.update.assert_not_awaited()
    engine._self_heal_embeddings.assert_awaited_once_with([old])


@pytest.mark.asyncio
async def test_search_age_is_neutral(manual, monkeypatch):
    manager, _ = manual
    buckets = [{"id": str(i), "content": "mango", "metadata": {
        "type": "dynamic", "name": "mango", "last_active": day, "importance": 6}}
        for i, day in enumerate(("1970-01-01", "2100-01-01"))]
    monkeypatch.setattr(manager, "list_all", AsyncMock(return_value=buckets))
    monkeypatch.setattr(manager, "_bm25", None)
    results = await manager.search("mango", vector_scores={})
    assert len(results) == 2
    assert results[0]["score"] == results[1]["score"]
    assert all(row["score_parts"]["time"] == 0 for row in results)


@pytest.mark.asyncio
async def test_explicit_reason_and_owner_recovery(manual, monkeypatch):
    manager, engine = manual
    for name, value in dict(bucket_mgr=manager, decay_engine=engine, config=manager.config,
                            logger=Mock(), mark_op=None, fire_webhook=None, embedding_engine=None).items():
        monkeypatch.setattr(rt, name, value)
    bid = await manager.create(content="mango orchard", importance=4)
    assert "delete_reason" in await trace_core(bid, dont_surface=1)
    assert not (await manager.get(bid))["metadata"].get("dont_surface")
    result = await trace_core(bid, dont_surface=1, delete_reason="superseded")
    assert "superseded" not in result
    hidden = await manager.get(bid)
    assert hidden["metadata"]["recall_exclusion"]["reason"] == "superseded"
    assert hidden["content"].strip() == "mango orchard"
    assert not eligible(hidden)
    assert not _can_surface_search(hidden)
    assert not _recall_visible(hidden)
    assert SurfacePolicyVM.default().evaluate_bucket(hidden, "search").allowed
    monkeypatch.setattr("tools.breath.search.random.random", lambda: 0.0)
    monkeypatch.setattr(engine, "calculate_score", lambda _: 0.0)
    for query in (bid, "mango"):
        result = await surface_search(query, 3, 500, "", -1, -1, [])
        assert "mango orchard" not in result
    assert "管理页" in await trace_core(bid, dont_surface=0)
    assert (await manager.get(bid))["metadata"]["dont_surface"]
    assert await manager.update(bid, dont_surface=False)
    restored = await manager.get(bid)
    assert "recall_exclusion" not in restored["metadata"]
    assert eligible(restored) and _can_surface_search(restored) and _recall_visible(restored)


@pytest.mark.asyncio
async def test_manual_archive_is_tagged_and_never_rewritten(manual):
    manager, _ = manual
    bid = await manager.create(content="park", importance=2)
    assert await manager.archive(bid)
    archived = await manager.get(bid)
    assert archived["metadata"]["archive_origin"] == "explicit"
    assert archived["metadata"]["archived_from"] == "dynamic"
    assert not _recall_visible(archived) and not eligible(archived)
    assert not await manager.update(bid, dont_surface=False)
    assert archived["content"].strip() == "park"
