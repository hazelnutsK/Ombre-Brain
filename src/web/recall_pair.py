"""Bounded, admin-only paired evaluation of preapproved synthetic recall fixtures."""

import asyncio
import hashlib
import json
import time

import httpx
from starlette.responses import JSONResponse


MODELS = ("Qwen/Qwen3.5-35B-A3B", "zai-org/GLM-5.3-Flash")
FIXTURES = (
    "f0f635e27e857ed2f003d9b443c25343c5edfb2e5f46d47074dde805e87c4b8e",
    "c888ae1857202e211717e4904bcc809cf9c04653bc9a9431f18b79ff5ac3625d",
    "bd7d1dd62bde51a5486d51490a57aeb6e8073d45636a35bb39076f3fe04d0c53",
    "bdaf582d3db12885f0d2338972e7d001b1ce63c53741d4f4da594c9089bbae85",
    "8fff72d1e7e62222566a25af09ff2c798fb95b9b55a1d67748e8f78eeb76bce4",
    "fbc9be0c0d78238abd68695b7242ad17b24e80d9fb7661a8b311318b272b0915",
    "085253da5f1b07928d2f37b54f759892821ac2567704b56bf3ec04a364ac635a",
    "fab29a31427895af8fac61680fd037c11331b6e0c3275793afb2fad4768ca0ff",
    "0ef553e4bb9159cbdf33bd9ce9eff14a0d6f5811b4c839289b79c44bb4dfbf67",
    "ef1bb669e3157e7a83ce1a4752a1023c8e1f16a210bbcfdbebd22ddb806eec65",
    "7ab3c3846e07eac5c2ab0169328eb6052300fcc64106c0807032f5ff373fc38d",
    "dd523b33d400e8ec2a8a26d52b1eca0ebaa8309582121ccce1ce75737521cdc1",
    "60ba870667dfe26f57765b2a265791213948e51434e3613fdf4c054496b9a3f7",
    "15109b288a601f86a64fb5d74c487e3febbcc958620d6690e8ab79e93c47e29b",
    "74c92b36643324240d4965fc0cd66fdf7caf6c2f0fed92611d8850efa53ad24c",
    "04025790eba7c77359df32e843ef3f44c2e7d9363e0a992d113d67f5cac310c3",
    "f337bf5ba6bbbc533cc9584c32d9b99856b7a33ca3586ee013c5322484e34a5f",
    "3a28f0a5a9320cd6695fd7c93e3edbd7d152c81e4b8c80e508446d7e8cb585cd",
    "3e15ab173b21b0eb5c99c2393e17d67c25f5fb5e2b440e01f9e90b1b7decec95",
    "9ab1df452110759baab04386d6060c6ee8532de67d26deba2d4d9590e2f87472",
)


async def measure(client, model, messages):
    start = time.monotonic()
    try:
        response = await client.post(
            "https://api.siliconflow.cn/v1/chat/completions",
            json={"model": model, "messages": messages, "temperature": 0, "max_tokens": 200,
                  "enable_thinking": False, "response_format": {"type": "json_object"}},
        )
        elapsed = round(1000 * (time.monotonic() - start))
        if response.status_code != 200:
            return {"status": response.status_code, "ms": elapsed}
        data = response.json()
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return {"status": 200, "ms": elapsed, "answer": str(message.get("content") or "")[:1200],
                "input": int(usage.get("prompt_tokens", 0)), "output": int(usage.get("completion_tokens", 0)),
                "cached": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))}
    except Exception as exc:
        return {"status": type(exc).__name__, "ms": round(1000 * (time.monotonic() - start))}


def register(mcp, shared):
    lock = asyncio.Lock()
    results = {}

    @mcp.custom_route("/api/test/recall-pair", methods=["POST"])
    async def recall_pair(request):
        error = shared._require_auth(request)
        if error:
            return error
        if request.headers.get("x-recall-evaluation") != "paired-v1":
            return JSONResponse({"error": "missing intent"}, status_code=403)
        try:
            payload = await shared._read_json_object(request)
            messages = payload["messages"]
            encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
            position = FIXTURES.index(hashlib.sha256(encoded).hexdigest())
        except (KeyError, TypeError, ValueError):
            return JSONResponse({"error": "unknown fixture"}, status_code=400)
        settings = shared.config.get("embedding", {})
        if (settings.get("base_url", "").rstrip("/") != "https://api.siliconflow.cn/v1"
                or not settings.get("api_key")):
            return JSONResponse({"error": "missing provider"}, status_code=409)
        if lock.locked():
            return JSONResponse({"error": "busy"}, status_code=429)
        async with lock:
            if position not in results:
                results[position] = {}
                async with httpx.AsyncClient(
                    timeout=12, trust_env=False, follow_redirects=False,
                    headers={"Authorization": "Bearer " + settings["api_key"]},
                ) as client:
                    order = MODELS if position % 2 == 0 else MODELS[::-1]
                    for model in order:
                        results[position][model] = await measure(client, model, messages)
            return JSONResponse(results[position], headers={"Cache-Control": "no-store"})
