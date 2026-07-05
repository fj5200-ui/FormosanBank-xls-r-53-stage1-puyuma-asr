# FormosanBank Puyuma Models Gateway

This repository now provides a single FastAPI gateway for the Puyuma speech stack used by `pinuyumayan.tw`.

It fronts the three dedicated services already running on the VPS:

- ASR: `FormosanBank/xls-r-53-stage1-puyuma-asr`
- Translation: `FormosanBank/nllb200-formosan-zh-spm8k`
- TTS: `ILRDF/f5-tts-formosan-all-finetune-v3`

The gateway is Puyuma-only by design. It does not expose generic multilingual inputs.

## What it exposes

- `GET /`
- `GET /health`
- `GET /healthz`
- `GET /v1/models`
- `GET /v1/ping`
- `POST /v1/asr`
- `POST /v1/stt`
- `POST /v1/translate`
- `POST /v1/tts`
- `POST /v1/pipeline/asr-translate`

## Why a gateway

The VPS already runs the three heavy models as separate services on `8011`, `8012`, and `8013`.
The gateway keeps website integration simple without loading all model weights into one process.

## Local setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8014
```

## Website integration

The website can call the gateway with `fetch`.

### ASR / STT

```ts
const form = new FormData();
form.append("file", audioBlob, "recording.wav");

const res = await fetch("https://api.pinuyumayan.tw/v1/asr", {
  method: "POST",
  body: form,
});

const data = await res.json();
console.log(data.text);
```

### Translation

```ts
const res = await fetch("https://api.pinuyumayan.tw/v1/translate", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "mənau kana ura.",
    lang: "pyu",
    source_bucket: "unknown",
    dialect: "default",
  }),
});

const data = await res.json();
console.log(data.translation);
```

### TTS

```ts
const res = await fetch("https://api.pinuyumayan.tw/v1/tts", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "mənau kana ura.",
    lang: "pyu",
    nfe_step: 2,
    speed: 1.1,
  }),
});

const blob = await res.blob();
const url = URL.createObjectURL(blob);
audioEl.src = url;
```

### ASR + translation pipeline

```ts
const form = new FormData();
form.append("file", audioBlob, "recording.wav");

const res = await fetch("https://api.pinuyumayan.tw/v1/pipeline/asr-translate", {
  method: "POST",
  body: form,
});

const data = await res.json();
console.log(data.transcript, data.translation);
```

## Deployment note

The gateway expects the upstream services to be reachable at:

- `http://127.0.0.1:8011`
- `http://127.0.0.1:8012`
- `http://127.0.0.1:8013`

You can override them with environment variables if you deploy the gateway elsewhere.
