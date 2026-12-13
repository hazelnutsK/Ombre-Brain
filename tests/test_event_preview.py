from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import hashlib
import json

import pytest
from starlette.responses import JSONResponse

from web import event_preview as preview


class Routes:
    def custom_route(self, *args, **kwargs):
        def register(handler):
            self.handler = handler
            return handler
        return register


@pytest.mark.asyncio
async def test_preview_consent_revision_protection_and_repeated_requests(monkeypatch):
    body = "周日出门。\n\n---\n后来回家。"
    record = {"content": body, "metadata": {"type": "dynamic"}}
    shared = SimpleNamespace(
        _require_auth=lambda req: JSONResponse({}, status_code=401),
        _read_json_object=AsyncMock(return_value={
            "bucket_id": "fixture", "revision": "0" * 64, "start": True,
        }),
        bucket_mgr=SimpleNamespace(get=AsyncMock(return_value=record)),
        config={"embedding": {"base_url": preview.PROVIDER, "api_key": "fixture"}},
    )
    routes = Routes()
    preview.register(routes, shared)
    request = SimpleNamespace(headers={})
    generate = AsyncMock(return_value={"state": "ready"})
    monkeypatch.setattr(preview, "generate", generate)
    assert (await routes.handler(request)).status_code == 401
    shared._require_auth = lambda req: None
    assert (await routes.handler(request)).status_code == 403
    request.headers["x-event-preview"] = "siliconflow-glm-v1"
    assert (await routes.handler(request)).status_code == 409
    params = shared._read_json_object.return_value
    params["revision"] = hashlib.sha256(body.encode()).hexdigest()
    for field in ("protected", "pinned", "dont_surface", "deleted_at", "anchor", "resolved"):
        record["metadata"][field] = True
        assert (await routes.handler(request)).status_code == 404
        del record["metadata"][field]
    params["start"] = False
    assert (await routes.handler(request)).status_code == 404
    generate.assert_not_called()
    params["start"] = True
    assert (await routes.handler(request)).status_code == 202
    await asyncio.sleep(0)
    assert json.loads((await routes.handler(request)).body)["state"] == "ready"
    generate.assert_awaited_once_with(body, "fixture")
    record["content"] += "后来"
    assert (await routes.handler(request)).status_code == 409


def test_offsets_and_separators():
    text = "  春游。湖边放风筝！\n\n---\n  第二天归还。"
    pairs = preview.passages(text)
    assert [piece for _, piece in pairs] == ["春游。", "湖边放风筝！", "第二天归还。"]
    assert all(text.startswith(piece, offset) for offset, piece in pairs)


def test_versions_use_complete_display_text_and_skip_private_buckets():
    body = "日记" * 140
    def bucket(identifier, text, **flags):
        return {"id": identifier, "content": text, "metadata": {"type": "dynamic", **flags}}

    items = preview.versions([
        bucket("first", body + "甲"), bucket("second", body + "乙"),
        bucket("protected", body, protected=True), bucket("private", body, dont_surface=True),
        bucket("feel", body, type="feel"), bucket("archived", body, archived=True),
        bucket("test", body, provenance={"kind": "test"}), bucket("gone", body, deleted_at="prior"),
    ])["items"]
    assert [item["id"] for item in items] == ["first", "second"]
    assert items[0]["revision"] != items[1]["revision"]
    assert set(items[0]) == {"id", "revision", "length"}
    assert items[0]["length"] == len(body) + 1


@pytest.mark.asyncio
async def test_no_raw_provider_errors(monkeypatch):
    monkeypatch.setattr(preview, "extract", AsyncMock(side_effect=ValueError("sensitive")))
    assert await preview.generate("fixture", "fake") == {"state": "failed", "error": "ValueError"}


@pytest.mark.asyncio
async def test_stream_only_collects_visible_output_and_usage():
    async def lines():
        yield ": heartbeat"
        yield 'data: {"choices":[{"delta":{"content":"first"}}]}'
        yield 'data: {"choices":[{"delta":{"content":" second"}}]}'
        yield 'data: {"choices":[],"usage":{"completion_tokens":20}}'
        yield "data: [DONE]"

    text, usage = await preview.read_stream(SimpleNamespace(aiter_lines=lines))
    assert text == "first second"
    assert usage["completion_tokens"] == 20
