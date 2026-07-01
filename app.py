from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field


SUPPORTED_LANGUAGE = "pyu"
DEFAULT_ASR_MODEL_ID = "FormosanBank/xls-r-53-stage1-puyuma-asr"
DEFAULT_MT_MODEL_ID = "FormosanBank/nllb200-formosan-zh-spm8k"
DEFAULT_TTS_MODEL_ID = "ILRDF/f5-tts-formosan-all-finetune-v3"
DEFAULT_CORS_ORIGINS = (
    "https://pinuyumayan.tw",
    "https://www.pinuyumayan.tw",
    "https://api.pinuyumayan.tw",
    "http://localhost:3000",
    "http://localhost:5173",
)


def _env(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _parse_csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    values = tuple(item.strip() for item in raw.split(",") if item.strip())
    return values or default


def _normalize_base_url(value: str) -> str:
    return value.rstrip("/")


@dataclass(frozen=True)
class Settings:
    service_name: str
    asr_model_id: str
    mt_model_id: str
    tts_model_id: str
    asr_upstream_url: str
    mt_upstream_url: str
    tts_upstream_url: str
    cors_origins: tuple[str, ...]
    request_timeout_s: float
    tts_timeout_s: float
    max_audio_mb: int
    max_tts_chars: int


SETTINGS = Settings(
    service_name=_env("GATEWAY_SERVICE_NAME", "FormosanBank Puyuma Models Gateway"),
    asr_model_id=_env("ASR_MODEL_ID", DEFAULT_ASR_MODEL_ID),
    mt_model_id=_env("MT_MODEL_ID", DEFAULT_MT_MODEL_ID),
    tts_model_id=_env("TTS_MODEL_ID", DEFAULT_TTS_MODEL_ID),
    asr_upstream_url=_normalize_base_url(_env("ASR_UPSTREAM_URL", "http://127.0.0.1:8011")),
    mt_upstream_url=_normalize_base_url(_env("MT_UPSTREAM_URL", "http://127.0.0.1:8012")),
    tts_upstream_url=_normalize_base_url(_env("TTS_UPSTREAM_URL", "http://127.0.0.1:8013")),
    cors_origins=_parse_csv_env("CORS_ORIGINS", DEFAULT_CORS_ORIGINS),
    request_timeout_s=_env_float("REQUEST_TIMEOUT_S", 45.0),
    tts_timeout_s=_env_float("TTS_TIMEOUT_S", 600.0),
    max_audio_mb=_env_int("MAX_AUDIO_MB", 64),
    max_tts_chars=_env_int("MAX_TTS_CHARS", 240),
)


def _timeout(seconds: float) -> httpx.Timeout:
    return httpx.Timeout(connect=10.0, read=seconds, write=30.0, pool=10.0)


def _error_detail(response: httpx.Response) -> str:
    preview = response.text.strip()
    if not preview:
        return f"upstream returned HTTP {response.status_code}"
    return preview[:800]


def _base_app() -> FastAPI:
    app = FastAPI(
        title=SETTINGS.service_name,
        description="Puyuma-only gateway for ASR, MT, and TTS services used by pinuyumayan.tw.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(SETTINGS.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = _base_app()


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    lang: Literal["pyu"] = SUPPORTED_LANGUAGE
    source_bucket: str = Field(default="unknown", max_length=64)
    dialect: str = Field(default="default", max_length=64)
    max_new_tokens: int = Field(default=128, ge=1, le=256)
    num_beams: int = Field(default=4, ge=1, le=8)


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=SETTINGS.max_tts_chars)
    lang: Literal["pyu"] = SUPPORTED_LANGUAGE
    nfe_step: int = Field(default=2, ge=1, le=8)
    speed: float = Field(default=1.1, ge=0.6, le=1.6)
    cfg_strength: float = Field(default=2.0, ge=0.5, le=4.0)
    sway_sampling_coef: float = Field(default=-1.0, ge=-10.0, le=10.0)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


async def _get_json(url: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=_timeout(SETTINGS.request_timeout_s)) as client:
        response = await client.get(url)
    response.raise_for_status()
    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream returned invalid JSON from {url}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail=f"Upstream returned non-object JSON from {url}")
    return data


async def _post_json(url: str, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=_timeout(timeout_s or SETTINGS.request_timeout_s)) as client:
        response = await client.post(url, json=payload)
    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=_error_detail(response))
    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream returned invalid JSON from {url}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail=f"Upstream returned non-object JSON from {url}")
    return data


async def _post_file(url: str, file: UploadFile, timeout_s: float | None = None) -> dict[str, Any]:
    try:
        audio = await file.read()
        if len(audio) == 0:
            raise HTTPException(status_code=400, detail="audio file is empty")
        if len(audio) > SETTINGS.max_audio_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"Audio file exceeds {SETTINGS.max_audio_mb} MB limit")

        files = {
            "file": (
                file.filename or "audio.wav",
                audio,
                file.content_type or "application/octet-stream",
            )
        }

        async with httpx.AsyncClient(timeout=_timeout(timeout_s or SETTINGS.request_timeout_s)) as client:
            response = await client.post(url, files=files)
    finally:
        await file.close()

    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=_error_detail(response))

    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream returned invalid JSON from {url}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail=f"Upstream returned non-object JSON from {url}")
    return data


async def _get_upstream_health(name: str, base_url: str) -> dict[str, Any]:
    url = f"{base_url}/health"
    try:
        data = await _get_json(url)
        return {
            "name": name,
            "url": base_url,
            "ok": bool(data.get("ok", True)),
            "status": "up",
            "upstream": data,
        }
    except Exception as exc:  # pragma: no cover - health is operational
        return {
            "name": name,
            "url": base_url,
            "ok": False,
            "status": "down",
            "error": str(exc),
        }


async def _asr_upload(file: UploadFile) -> dict[str, Any]:
    return await _post_file(f"{SETTINGS.asr_upstream_url}/transcribe", file, timeout_s=SETTINGS.request_timeout_s)


async def _translate_text(request: TranslateRequest) -> dict[str, Any]:
    payload = request.model_dump()
    return await _post_json(f"{SETTINGS.mt_upstream_url}/translate", payload, timeout_s=SETTINGS.request_timeout_s)


async def _tts_synthesize(request: TTSRequest) -> bytes:
    payload = request.model_dump()
    async with httpx.AsyncClient(timeout=_timeout(SETTINGS.tts_timeout_s)) as client:
        response = await client.post(f"{SETTINGS.tts_upstream_url}/v1/tts", json=payload)

    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=_error_detail(response))
    if response.headers.get("content-type", "").split(";", 1)[0] != "audio/wav":
        raise HTTPException(status_code=502, detail="TTS upstream did not return audio/wav")
    return response.content


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "ok": True,
        "service": SETTINGS.service_name,
        "mode": "puyuma_only_gateway",
        "puyuma_only": True,
        "supported_language": SUPPORTED_LANGUAGE,
        "models": {
            "asr": {
                "model_id": SETTINGS.asr_model_id,
                "upstream": SETTINGS.asr_upstream_url,
                "route": "/v1/asr",
            },
            "translation": {
                "model_id": SETTINGS.mt_model_id,
                "upstream": SETTINGS.mt_upstream_url,
                "route": "/v1/translate",
            },
            "tts": {
                "model_id": SETTINGS.tts_model_id,
                "upstream": SETTINGS.tts_upstream_url,
                "route": "/v1/tts",
                "voice": "fixed_puyuma_nanwang",
            },
        },
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    upstreams = await asyncio.gather(
        _get_upstream_health("asr", SETTINGS.asr_upstream_url),
        _get_upstream_health("translation", SETTINGS.mt_upstream_url),
        _get_upstream_health("tts", SETTINGS.tts_upstream_url),
    )
    ready = all(item["ok"] for item in upstreams)
    return {
        "ok": True,
        "service": SETTINGS.service_name,
        "ready": ready,
        "puyuma_only": True,
        "supported_language": SUPPORTED_LANGUAGE,
        "upstreams": upstreams,
    }


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return await health()


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {
        "ok": True,
        "service": SETTINGS.service_name,
        "puyuma_only": True,
        "supported_language": SUPPORTED_LANGUAGE,
        "models": {
            "asr": {
                "model_id": SETTINGS.asr_model_id,
                "upstream": SETTINGS.asr_upstream_url,
                "input": "audio",
                "output": "text",
            },
            "translation": {
                "model_id": SETTINGS.mt_model_id,
                "upstream": SETTINGS.mt_upstream_url,
                "input": "puyuma_text",
                "output": "traditional_chinese",
            },
            "tts": {
                "model_id": SETTINGS.tts_model_id,
                "upstream": SETTINGS.tts_upstream_url,
                "input": "puyuma_text",
                "output": "audio/wav",
            },
        },
    }


@app.post("/v1/asr")
async def asr(file: UploadFile = File(...)) -> dict[str, Any]:
    result = await _asr_upload(file)
    result.setdefault("ok", True)
    result.setdefault("supported_language", SUPPORTED_LANGUAGE)
    return result


@app.post("/v1/stt")
async def stt(file: UploadFile = File(...)) -> dict[str, Any]:
    return await asr(file)


@app.post("/v1/translate")
async def translate(payload: TranslateRequest) -> dict[str, Any]:
    result = await _translate_text(payload)
    result.setdefault("ok", True)
    result.setdefault("supported_language", SUPPORTED_LANGUAGE)
    return result


@app.post("/v1/tts")
async def tts(payload: TTSRequest) -> Response:
    audio = await _tts_synthesize(payload)
    headers = {"Content-Disposition": 'inline; filename="puyuma.wav"'}
    return Response(content=audio, media_type="audio/wav", headers=headers)


@app.post("/v1/pipeline/asr-translate")
async def asr_translate(file: UploadFile = File(...)) -> dict[str, Any]:
    asr_result = await _asr_upload(file)
    transcript = str(asr_result.get("text", "")).strip()
    if not transcript:
        raise HTTPException(status_code=502, detail="ASR upstream returned an empty transcript")

    translation_request = TranslateRequest(
        text=transcript,
        lang=SUPPORTED_LANGUAGE,
        source_bucket="unknown",
        dialect="default",
    )
    translation_result = await _translate_text(translation_request)
    translation = str(translation_result.get("translation", "")).strip()

    return {
        "ok": True,
        "pipeline": "asr->translate",
        "supported_language": SUPPORTED_LANGUAGE,
        "transcript": transcript,
        "translation": translation,
        "asr": asr_result,
        "translation_result": translation_result,
    }


@app.get("/v1/ping")
async def ping() -> dict[str, Any]:
    return {
        "ok": True,
        "service": SETTINGS.service_name,
        "puyuma_only": True,
    }


def create_app() -> FastAPI:
    return app


def main() -> int:
    import uvicorn

    host = os.getenv("GATEWAY_HOST", "0.0.0.0")
    port = int(os.getenv("GATEWAY_PORT", "8014"))
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
