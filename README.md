---
title: BoliDesk
emoji: 🛺
colorFrom: green
colorTo: orange
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
license: mit
---

# BoliDesk inference service

Serve a Qwen3.5-2B adapter through FastAPI and llama.cpp. The service checks the pinned model files at startup and validates ten output fields for each message. Invalid model output returns HTTP 502.

[Training code](https://github.com/cyash24f3/setu) · [Release manifest](release/manifest.yaml) · [Model files](https://huggingface.co/cyash1204/setu-qwen35-2b-lora)

The [browser demo](https://bolidesk.onrender.com/) uses a smaller classifier for new messages and recorded Qwen outputs for comparison.

![BoliDesk message desk](docs/desk.png)

## Run locally

Install Python 3.12 and a Qwen3.5-compatible `llama-server`. Set `VAHAAN_LLAMA_BINARY` if it is outside your PATH.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make check
make run
```

The first model start downloads the pinned GGUF. Use fictional examples. The service processes one model request at a time.

## API

`POST /v1/analyze`

Request:

```json
{"message": "UPI se payment fail ho rahi hai, please help"}
```

Success responses contain the validated ten-field result and release metadata.
Operational endpoints:

- `/health/live`
- `/health/ready`
- `/v1/version`
- `/docs`
- `/metrics`
