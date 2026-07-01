from __future__ import annotations

import asyncio

import httpx

import app as gateway


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=gateway.app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def test_root_marks_puyuma_only():
    async def run() -> None:
        async with _client() as client:
            response = await client.get("/")
        assert response.status_code == 200
        body = response.json()
        assert body["ok"] is True
        assert body["puyuma_only"] is True
        assert body["supported_language"] == "pyu"

    asyncio.run(run())


def test_translate_rejects_non_puyuma_language():
    async def run() -> None:
        async with _client() as client:
            response = await client.post(
                "/v1/translate",
                json={"text": "hello", "lang": "ami"},
            )
        assert response.status_code == 422

    asyncio.run(run())


def test_translate_route_can_be_mocked(monkeypatch):
    async def fake_translate(request: gateway.TranslateRequest) -> dict[str, object]:
        return {
            "ok": True,
            "translation": "中文",
            "input_text": request.text,
        }

    monkeypatch.setattr(gateway, "_translate_text", fake_translate)

    async def run() -> None:
        async with _client() as client:
            response = await client.post(
                "/v1/translate",
                json={"text": "mənau kana ura.", "lang": "pyu"},
            )
        assert response.status_code == 200
        body = response.json()
        assert body["translation"] == "中文"
        assert body["supported_language"] == "pyu"

    asyncio.run(run())


def test_pipeline_combines_asr_and_translation(monkeypatch):
    async def fake_asr_upload(file: httpx.UploadFile) -> dict[str, object]:  # type: ignore[attr-defined]
        return {"ok": True, "text": "mənau kana ura."}

    async def fake_translate(request: gateway.TranslateRequest) -> dict[str, object]:
        return {"ok": True, "translation": "中文"}

    monkeypatch.setattr(gateway, "_asr_upload", fake_asr_upload)
    monkeypatch.setattr(gateway, "_translate_text", fake_translate)

    async def run() -> None:
        async with _client() as client:
            response = await client.post(
                "/v1/pipeline/asr-translate",
                files={"file": ("sample.wav", b"fake", "audio/wav")},
            )
        assert response.status_code == 200
        body = response.json()
        assert body["transcript"] == "mənau kana ura."
        assert body["translation"] == "中文"

    asyncio.run(run())


def test_health_aggregates_upstream_statuses(monkeypatch):
    async def fake_health(name: str, url: str) -> dict[str, object]:
        return {"name": name, "url": url, "ok": True, "status": "up"}

    monkeypatch.setattr(gateway, "_get_upstream_health", fake_health)

    async def run() -> None:
        async with _client() as client:
            response = await client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["ready"] is True
        assert len(body["upstreams"]) == 3

    asyncio.run(run())


def test_tts_returns_audio_response(monkeypatch):
    async def fake_tts(request: gateway.TTSRequest) -> bytes:
        return b"RIFFfakewav"

    monkeypatch.setattr(gateway, "_tts_synthesize", fake_tts)

    async def run() -> None:
        async with _client() as client:
            response = await client.post(
                "/v1/tts",
                json={"text": "mənau kana ura.", "lang": "pyu"},
            )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/wav")
        assert response.content == b"RIFFfakewav"

    asyncio.run(run())
