"""Synthetic archive selection tests. No remote providers or production vault."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import archive_recall as archive
from web.event_preview import eligible, versions
from web.hooks import _recall_visible


async def old(manager, text="林间公园放风筝", **attributes):
    bid = await manager.create(content=text, importance=5)
    if attributes:
        await manager.update(bid, **attributes)
    assert await manager.archive(bid)
    return bid


def enable(manager):
    index = manager.archive_recall
    preview = index.preview(set())
    assert preview["ids"]
    assert index.commit(set(), preview["digest"], "enable") == len(preview["ids"])
    return preview


@pytest.mark.asyncio
async def test_admission_preserves_files_and_only_affects_reads(bucket_mgr):
    bid = await old(bucket_mgr, resolved=True, digested=True)
    path = Path(bucket_mgr._find_bucket_file(bid))
    before = path.read_bytes()
    index = bucket_mgr.archive_recall
    assert await index.rows([]) == []
    preview = enable(bucket_mgr)
    assert preview["ids"] == [hashlib.sha256(bid.encode()).hexdigest()]
    assert bid not in index.path.read_text(encoding="utf-8")
    copy, = await index.rows([])
    assert copy["id"] == bid and copy["recalled_archive"]
    assert _recall_visible(copy) and not eligible(copy)
    assert versions(await bucket_mgr.list_all())["items"] == []
    assert not await bucket_mgr.search(bid, vector_scores={})
    for query in (bid, "风筝"):
        match, = await archive.search(bucket_mgr, query, vector_scores={})
        assert match["id"] == bid
    await bucket_mgr.touch(bid)
    assert not await bucket_mgr.update(bid, pinned=True)
    assert path.read_bytes() == before
    assert (await bucket_mgr.get(bid))["metadata"]["type"] == "archived"
    assert await index.rows([{"id": bid}]) == []
    assert index.commit(set(), preview["digest"], "disable") == 0
    assert await index.rows([]) == []


@pytest.mark.parametrize("flags", [
    {"dont_surface": True}, {"recall_exclusion": {"via": "explicit"}},
    {"deleted_at": "x"}, {"tombstone": True}, {"erasure_mode": "tombstone_only"},
    {"type": "feel"}, {"provenance": {"kind": "test"}}, {"pinned": True},
    {"archived_from": "letter"}, {"archive_origin": "explicit"}, {"protected": True},
])
def test_exclusions(flags):
    assert archive.exclude({"id": "demo", "content": "text", "metadata": {"type": "archived", **flags}})


@pytest.mark.asyncio
async def test_consent_never_expands_or_follows_a_changed_version(bucket_mgr):
    first = await old(bucket_mgr)
    index = bucket_mgr.archive_recall
    early = index.preview(set())
    second = await old(bucket_mgr, "看海")
    assert index.commit(set(), early["digest"], "enable") is None
    enable(bucket_mgr)
    assert index.commit(set(), index.preview(set())["digest"], "enable") is None
    await old(bucket_mgr, "新增归档")
    path = Path(bucket_mgr._find_bucket_file(first))
    path.write_bytes(path.read_bytes() + b" changed")
    rows = await index.rows([])
    assert [r["id"] for r in rows] == [second]
    assert await bucket_mgr.delete(second)
    assert await index.rows([]) == []


@pytest.mark.asyncio
async def test_hidden_and_deleted_are_excluded_before_and_after_activation(bucket_mgr):
    bid = await old(bucket_mgr)
    await old(bucket_mgr, "隐藏", dont_surface=True)
    deleted = await bucket_mgr.create(content="删除")
    assert await bucket_mgr.delete(deleted)
    preview = enable(bucket_mgr)
    assert len(preview["ids"]) == 1
    assert preview["skipped"] == {"forgotten": 1, "deleted": 1}
    for _ in range(2):
        assert bucket_mgr.archive_recall.preview(set())["skipped"] == preview["skipped"]
    assert await bucket_mgr.update(bid, dont_surface=True)
    assert await bucket_mgr.archive_recall.rows([]) == []
    assert await bucket_mgr.update(bid, dont_surface=False)
    assert len(await bucket_mgr.archive_recall.rows([])) == 1


@pytest.mark.asyncio
async def test_private_routes_require_auth_confirmation_and_exact_snapshot(bucket_mgr):
    routes = {}
    def route(name, methods):
        def save(fn):
            routes[name] = fn
            return fn
        return save
    denied = object()
    shared = SimpleNamespace(bucket_mgr=bucket_mgr, _require_auth=lambda req: denied,
                             _read_json_object=AsyncMock(return_value={}))
    archive.register(SimpleNamespace(custom_route=route), shared)
    select = routes["/api/recall/archive-selection"]
    fetch = routes["/api/recall/archive-index"]
    req = SimpleNamespace(method="GET", headers={}, query_params={})
    assert await select(req) is denied
    assert await fetch(req) is denied
    shared._require_auth = lambda req: None
    await old(bucket_mgr)
    preview = await select(req)
    assert "风筝" not in preview.body.decode()
    req.method = "POST"
    assert (await select(req)).status_code == 403
    req.headers["x-archive-selection"] = "reviewed-versions-v1"
    assert (await select(req)).status_code == 409
    shared._read_json_object.return_value = dict(digest=json.loads(preview.body)["digest"], action="enable")
    assert json.loads((await select(req)).body) == {"selected": 1}
    req.method = "GET"
    response = await fetch(req)
    assert response.headers["Cache-Control"] == "no-store"
    data = json.loads(response.body)
    assert data["items"][0]["text"] == "林间公园放风筝"
    req.query_params["known"] = data["batch"]
    assert "items" not in json.loads((await fetch(req)).body)
