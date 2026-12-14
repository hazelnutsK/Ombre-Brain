"""Opt-in, revision-bound read access to previously archived ordinary memories."""

import asyncio
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading

from utils import atomic_write_text, strip_wikilinks

logger = logging.getLogger("ombre_brain.archive_recall")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def signature(bucket):
    return digest(bucket["id"] + "\0" + bucket["content"])


def exclude(bucket):
    meta = bucket.get("metadata") or {}
    if any(meta.get(k) for k in ("deleted_at", "tombstone", "tombstoned_at", "erasure_mode", "deleted")):
        return "deleted"
    if any(meta.get(k) for k in ("dont_surface", "recall_exclusion", "forgotten", "forgotten_at")):
        return "forgotten"
    if meta.get("type") != "archived" or meta.get("archive_origin") == "explicit":
        return "other"
    if meta.get("archived_from", "dynamic") != "dynamic" or any(
            meta.get(k) for k in ("pinned", "protected", "anchor", "test_data", "letter_date", "triggered_by")):
        return "special"
    provenance = meta.get("provenance") or {}
    if not isinstance(provenance, dict) or provenance.get("kind") == "test":
        return "test"
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(bucket.get("id") or "")):
        return "invalid"
    if not strip_wikilinks(bucket.get("content") or "").strip():
        return "empty"
    return ""


class ArchiveRecall:
    def __init__(self, manager):
        self.manager = manager
        self.path = Path(manager.base_dir) / "_recall" / "archive-selection.json"
        self._cache = {}
        self._guard = threading.Lock()

    def selected(self):
        if not self.path.is_file():
            return set()
        data = json.loads(self.path.read_bytes())
        if data.get("version") != 1 or not isinstance(data.get("selected"), list):
            raise ValueError("invalid archive selection")
        return set(data["selected"])

    def scan(self):
        # Stat on every use, parse only changed files. Never serve a previous
        # version when a file is moved, deleted, hidden or unreadable.
        with self._guard:
            rows, cache = [], {}
            for _, _, name in self.manager._iter_md_files([self.manager.archive_dir]):
                stat = os.stat(name, follow_symlinks=False)
                if os.path.islink(name):
                    continue
                stamp = (name, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                row = self._cache.get(stamp)
                if row is None:
                    row = self.manager._load_bucket(name)
                    if not row:
                        continue
                    reason = exclude(row)
                    if reason:
                        row = {"id": row["id"], "_skip": reason}
                cache[stamp] = row
                rows.append(row)
            self._cache = cache
            return rows

    def eligible(self, active_ids):
        rows = self.scan()
        ids = Counter(row["id"] for row in rows)
        counts = Counter()
        valid = {}
        for row in rows:
            reason = row.get("_skip")
            if not reason and (ids[row["id"]] != 1 or row["id"] in active_ids):
                reason = "duplicate"
            if reason:
                counts[reason] += 1
            else:
                valid[signature(row)] = row
        return valid, counts

    def preview(self, active_ids):
        valid, skipped = self.eligible(active_ids)
        selected = self.selected()
        return {
            "digest": digest("\n".join(sorted(valid))),
            "ids": sorted(digest(row["id"]) for row in valid.values()),
            "skipped": dict(skipped), "selected": len(valid.keys() & selected),
            "selection_digest": digest("\n".join(sorted(selected))),
        }

    def commit(self, active_ids, expected, action):
        valid, _ = self.eligible(active_ids)
        if action == "enable":
            if self.selected() or not valid or expected != digest("\n".join(sorted(valid))):
                return None
            signatures = sorted(valid)
        elif action == "disable":
            if expected != digest("\n".join(sorted(self.selected()))):
                return None
            signatures = []
        else:
            return None
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(str(self.path), json.dumps({"version": 1, "selected": signatures}))
        self.manager._invalidate_bm25()
        return len(signatures)

    def read(self, active_ids):
        approved = self.selected()
        if not approved:
            return []
        valid, _ = self.eligible(active_ids)
        # A projection only. Never change the archived type on disk or
        # pass these rows into maintenance, merging, or the paid preview.
        return [dict(row, metadata=dict(row["metadata"], type="dynamic", archived=False),
                     recalled_archive=True)
                for key, row in valid.items() if key in approved]

    async def rows(self, active):
        return await asyncio.to_thread(self.read, {b["id"] for b in active})


async def with_archive(manager, active):
    index = getattr(manager, "archive_recall", None)
    if not isinstance(index, ArchiveRecall):
        return active
    try:
        return active + await index.rows(active)
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("archive recall skipped: %s", type(exc).__name__)
        return active


async def search(manager, *args, **kwargs):
    if isinstance(getattr(manager, "archive_recall", None), ArchiveRecall):
        kwargs["for_recall"] = True
    return await manager.search(*args, **kwargs)


def snapshot(rows, known=""):
    items = []
    for row in sorted(rows, key=lambda r: r["id"]):
        text = strip_wikilinks(row["content"]).strip()
        items.append({"id": row["id"], "revision": digest(text), "text": text})
    batch = digest("\n".join(i["id"] + ":" + i["revision"] for i in items))
    result = {"version": 1, "batch": batch, "count": len(items)}
    if known != batch:
        result["items"] = items
    return result


def register(mcp, shared):
    from starlette.responses import JSONResponse
    from bucket_manager import _filesystem_turn

    def reply(data, status=200):
        return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})

    @mcp.custom_route("/api/recall/archive-selection", methods=["GET", "POST"])
    async def selection(request):
        error = shared._require_auth(request)
        if error:
            return error
        manager = shared.bucket_mgr
        index = manager.archive_recall
        if request.method == "GET":
            active = await manager.list_all(include_archive=False)
            return reply(await asyncio.to_thread(index.preview, {b["id"] for b in active}))
        if request.headers.get("x-archive-selection") != "reviewed-versions-v1":
            return reply({"error": "confirmation required"}, 403)
        try:
            body = await shared._read_json_object(request)
        except ValueError:
            return reply({"error": "invalid confirmation"}, 400)
        async with _filesystem_turn(str(manager.base_dir), "archive-selection"):
            active = await manager.list_all(include_archive=False)
            total = await asyncio.to_thread(index.commit, {b["id"] for b in active},
                                            body.get("digest"), body.get("action"))
        if total is None:
            return reply({"error": "check current selection"}, 409)
        return reply({"selected": total})

    @mcp.custom_route("/api/recall/archive-index", methods=["GET"])
    async def archive_index(request):
        error = shared._require_auth(request)
        if error:
            return error
        manager = shared.bucket_mgr
        active = await manager.list_all(include_archive=False)
        rows = await manager.archive_recall.rows(active)
        return reply(await asyncio.to_thread(snapshot, rows, request.query_params.get("known", "")))
