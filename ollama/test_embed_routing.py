#!/usr/bin/env python3
"""The gateway half of /v1/embeddings. No child, no network, no model.

Everything here is about the seam between a request and the embed child: which
names resolve, which requests are refused before anything is loaded, that the
caller's input order survives the two-array child response, and that a cooldown
cannot cut a call in flight.

The child's own behaviour is test_embed_child.py, which needs EMBED_PYTHON.

    python -m ollama.test_embed_routing
"""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

os.environ["AUTH_ENABLED"] = "0"          # test process only, before import
os.environ.setdefault("SC_TOKEN", "test")
os.environ["EXO_ENABLED"] = "0"

SPOOL = Path(tempfile.mkdtemp(prefix="embed-spool-test-"))
os.environ["EMBED_SPOOL_DIR"] = str(SPOOL)

from fastapi.testclient import TestClient

from . import capacity, config, manager, server
from .manager import (
    Backend, ManagedModel, ModelManager, EMBED_DEFAULT, EMBED_MODELS,
    match_embed_model,
)
from .samcloud import SamcloudClient
from .manager import EmbedBusy
from .embed_client import EmbedFailed, EmbedUnavailable

failures = []

# Stand-in vectors. Plain floats, like the whisper test — JSON-shape is what's
# asserted here, and numpy conversion is the child's job.
RESULT = {
    "paths": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
    "texts": [[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]],
}


def step(n, msg):
    print(f"\n{'='*60}\n  Step {n}: {msg}\n{'='*60}")


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        failures.append(msg)


def _managed(name=EMBED_DEFAULT, in_flight=0):
    return ManagedModel(
        name=name, backend=Backend.EMBED, memory_mb=4096, lease_id=None,
        port=config.EMBED_PORT, loaded_at=0.0, last_used=0.0,
        request_count=0, managed=True, in_flight=in_flight,
    )


def _no_registry(*a, **kw):
    raise RuntimeError("no registry in this test")


def _manager() -> ModelManager:
    mgr = ModelManager(sc=SamcloudClient(token="test"))
    mgr.ollama.list_models = lambda: []
    mgr.ollama.list_running = lambda: []
    mgr.llama.available_models = lambda: []
    mgr.sc.request_lease = _no_registry
    mgr.sc.release_lease = _no_registry
    return mgr


def _client(mgr, calls=None):
    server.mgr = mgr
    calls = calls if calls is not None else []

    def fake_load(model_id):
        calls.append(("load", model_id))
        mm = mgr.models.get(model_id) or _managed(model_id)
        mgr.models[model_id] = mm
        mm.request_count += 1
        return mm

    async def fake_embed(paths=None, texts=None, service_owned=False):
        calls.append(("embed", list(paths or []), list(texts or [])))
        return {
            "paths": [RESULT["paths"][i % 2] for i in range(len(paths or []))],
            "texts": [RESULT["texts"][i % 2] for i in range(len(texts or []))],
        }

    mgr.load_embed_model = fake_load
    mgr.embed.embed = fake_embed
    return TestClient(server.app, raise_server_exceptions=False), calls


def _spool_contents():
    return sorted(p.name for p in SPOOL.iterdir()) if SPOOL.exists() else []


def _patch_fetch(monkeypatched=None):
    """Stand in for the plane file read. Returns a list of (file_id) calls."""
    calls = []

    async def fake(file_id, auth):
        calls.append(("fetch", file_id, auth))
        return b"\x89PNG\r\n\x1a\n" + bytes([file_id % 256])

    server._fetch_file_raw = fake
    return calls


def main():
    step(1, "names resolve exactly, and only exactly")
    check(match_embed_model(EMBED_DEFAULT)[0] == EMBED_DEFAULT,
          "the default id resolves to itself")
    check(match_embed_model("  " + EMBED_DEFAULT.upper() + " ")[0] == EMBED_DEFAULT,
          "matching is case-insensitive and strips space")
    check(match_embed_model("")[0] == EMBED_DEFAULT,
          "an empty model resolves to the default")
    for wrong in ("siglip", "turbo", "qwen", "whisper-1", "siglip-base", "EMBED-1"):
        check(match_embed_model(wrong) is None,
              f"{wrong!r} does not resolve by substring")
    check(match_embed_model(EMBED_DEFAULT)[2] == EMBED_MODELS[EMBED_DEFAULT]["memory_mb"],
          "the matcher carries the measured memory cost")

    step(2, "[chat-cannot-reach-embed] the chat resolver cannot route to an encoder")
    mgr = _manager()
    server.mgr = mgr
    mgr.models[EMBED_DEFAULT] = _managed()
    check(asyncio.run(server._resolve_model(EMBED_DEFAULT)) is None,
          "an exact request for a resident embed model resolves to nothing")
    check(asyncio.run(server._resolve_model("siglip")) is None,
          "a substring that matches it resolves to nothing")

    step(3, "a request is refused before anything is loaded")
    mgr = _manager()
    client, calls = _client(mgr)
    _patch_fetch()

    r = client.post("/v1/embeddings", json={"model": EMBED_DEFAULT, "input": []})
    check(r.status_code == 422, f"an empty input list -> 422 (got {r.status_code})")

    r = client.post("/v1/embeddings", json={"model": EMBED_DEFAULT, "input": ["a"] * 17})
    check(r.status_code == 400, f"over the batch cap -> 400 (got {r.status_code})")
    check(r.json()["detail"]["error"] == "batch_too_large", "it names the reason")

    r = client.post("/v1/embeddings", json={
        "model": "qwen3.8:27b-mlx", "input": [{"text": "hi"}]})
    check(r.status_code == 400, f"a chat model on the embeddings route -> 400 (got {r.status_code})")
    check(r.json()["detail"]["error"] == "unknown_embedding_model", "it names the reason")

    r = client.post("/v1/embeddings", json={"model": EMBED_DEFAULT, "input": ["a", "b"]})
    check(r.status_code == 200, f"a bare text string is accepted (got {r.status_code})")
    check(len(r.json()["data"]) == 2, "two inputs -> two vectors")
    check(calls[-1][0] == "embed", "and the child was finally called")
    check(_spool_contents() == [], f"and the spool is empty: {_spool_contents()}")

    step(4, "the caller's order survives the child's two-array response")
    mgr = _manager()
    client, calls = _client(mgr)
    _patch_fetch()

    r = client.post("/v1/embeddings", json={
        "model": EMBED_DEFAULT,
        "input": [{"file_id": 7}, {"text": "hello"}, "plain string", {"file_id": 9}],
    }, headers={"Authorization": "Bearer test-token"})
    check(r.status_code == 200, f"mixed input accepted (got {r.status_code})")
    data = r.json()["data"]
    check([d["index"] for d in data] == [0, 1, 2, 3], "indexes follow the caller's order")
    # Paths and texts come from the two child arrays in caller order; the
    # assertion is that entry k carries the i-th array's i-th vector.
    check(data[0]["embedding"] == RESULT["paths"][0], "entry 0 is image 0 (file_id 7)")
    check(data[1]["embedding"] == RESULT["texts"][0], "entry 1 is text 0 ('hello')")
    check(data[2]["embedding"] == RESULT["texts"][1], "entry 2 is text 1 (plain string)")
    check(data[3]["embedding"] == RESULT["paths"][1], "entry 3 is image 1 (file_id 9)")
    check(_spool_contents() == [], f"and both spooled files were removed: {_spool_contents()}")

    step(5, "an unreadable file is a 4xx BEFORE any lease")
    mgr = _manager()
    client, calls = _client(mgr)

    async def refuse_fetch(file_id, auth):
        from fastapi import HTTPException as _HE
        raise _HE(status_code=404, detail={"error": "file_not_found",
                                           "message": "no such plane file"})

    server._fetch_file_raw = refuse_fetch

    r = client.post("/v1/embeddings", json={
        "model": EMBED_DEFAULT, "input": [{"file_id": 42}]},
        headers={"Authorization": "Bearer test-token"})
    check(r.status_code == 404, f"unreadable file -> 404 (got {r.status_code})")
    check(calls == [], f"no load and no embed happened: {calls}")
    check(_spool_contents() == [], f"nothing was spooled: {_spool_contents()}")
    check(EMBED_DEFAULT not in mgr.models, "and no model was loaded")

    step(6, "[swap-while-busy] a swap cannot kill a call that is running")
    # A second, fake catalogue entry: one encoder is a catalogue of one, so a
    # swap between two embed models cannot be exercised without inventing a
    # name and restoring the dict right after.
    fake_entry = "siglip-fake-b"
    original_catalogue = dict(manager.EMBED_MODELS)
    manager.EMBED_MODELS[fake_entry] = {
        "repo": "google/siglip-fake-b", "memory_mb": 4096,
    }
    try:
        mgr = _manager()
        client = TestClient(server.app, raise_server_exceptions=False)
        server.mgr = mgr
        _patch_fetch()
        busy = _managed(in_flight=1)
        mgr.models[EMBED_DEFAULT] = busy
        mgr.load_embed_model = ModelManager.load_embed_model.__get__(mgr)
        import subprocess as sp
        original_popen = sp.Popen

        def no_spawn(*a, **k):
            raise AssertionError("swapped the child while an embed was running")
        sp.Popen = no_spawn
        try:
            r = client.post("/v1/embeddings", json={
                "model": fake_entry, "input": [{"text": "hi"}]})
            check(r.status_code == 503, f"refused with 503 (got {r.status_code})")
            detail = r.json().get("detail", {})
            check(detail.get("error") == "embed_busy",
                  f"named as busy, not as a load failure: {detail}")
            check(detail.get("resident") == EMBED_DEFAULT, "and names what is resident")
            check(r.headers.get("retry-after") == "30", "with a Retry-After header")
            check(mgr.models[EMBED_DEFAULT] is busy, "the running model is untouched")
            check(busy.in_flight == 1, "and its in-flight count is unchanged")
            check(fake_entry not in mgr.models, "the asked-for model was not loaded")
        finally:
            sp.Popen = original_popen
    finally:
        manager.EMBED_MODELS.clear()
        manager.EMBED_MODELS.update(original_catalogue)

    step(7, "the cooldown loop leaves a call that is still running alone")
    mgr = _manager()
    mm = _managed(in_flight=1)
    mm.last_used = 0.0
    mgr.models[EMBED_DEFAULT] = mm
    check(mgr.check_cooldowns() == [],
          "a model with a request in flight is not unloaded")
    check(EMBED_DEFAULT in mgr.models, "and is still resident")
    mm.in_flight = 0
    results = mgr.check_cooldowns()
    check([r["status"] for r in results] == ["unloaded"],
          f"and is unloaded once the request finishes: {results}")
    check(EMBED_DEFAULT not in mgr.models, "and is gone from the registry")

    step(8, "a failure leaves nothing spooled and nothing in flight")
    mgr = _manager()
    client, calls = _client(mgr)
    _patch_fetch()

    async def child_failed(paths=None, texts=None, service_owned=False):
        raise EmbedFailed("could not decode image", 422)
    mgr.embed.embed = child_failed

    r = client.post("/v1/embeddings", json={
        "model": EMBED_DEFAULT, "input": [{"file_id": 5}, {"text": "hi"}]},
        headers={"Authorization": "Bearer test-token"})
    check(r.status_code == 400, f"the child's refusal maps to 400 (got {r.status_code})")
    check(r.json()["detail"]["error"] == "undecodable_input", "named as the caller's file")
    check(_spool_contents() == [], f"the file is gone: {_spool_contents()}")
    check(mgr.models[EMBED_DEFAULT].in_flight == 0, "and nothing is held in-flight")

    async def child_gone(paths=None, texts=None, service_owned=False):
        raise EmbedUnavailable("connection refused")
    mgr.embed.embed = child_gone

    r = client.post("/v1/embeddings", json={
        "model": EMBED_DEFAULT, "input": [{"text": "hi"}]})
    check(r.status_code == 503, f"an unreachable child is a 503 (got {r.status_code})")
    check(_spool_contents() == [], "and nothing is spooled")

    print(f"\n{'='*60}")
    if failures:
        print(f"  {len(failures)} FAILED:")
        for f in failures:
            print(f"    - {f}")
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())