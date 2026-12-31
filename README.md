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

# BoliDesk inference service (`vaahan`)

Serve the fine-tuned **Qwen3.5-2B Q8_0 + LoRA F16** Hinglish support extraction adapter through FastAPI and `llama.cpp` with **hierarchical GBNF constrained decoding**, **4-slot continuous batching**, SHA-256 artifact verification, and Prometheus `/metrics`.

[Training & benchmarks (`setu`)](https://github.com/cyash24f3/setu) · [Live browser desk](https://cyash24f3.github.io/setu/) · [Release manifest](release/manifest.yaml) · [Model files](https://huggingface.co/cyash1204/setu-qwen35-2b-lora)

![BoliDesk inference service UI](docs/vaahan-ui.png)

## Constrained decoding (GBNF grammar)

Without grammar constraints, Qwen3.5-2B rejects **109 of 800** messages on MLX (25/600 held-out test, 20/50 unfamiliar phrasing, 64/150 messy Hinglish) and **22/50** (unfamiliar phrasing) + **66/150** (messy Hinglish) on the Q8_0 GGUF runtime (`113/800` combined in the table below) by emitting near-miss enum strings such as `"payment_method":"none"` or `"issue_type":"product_warranty"`, causing HTTP 502 responses.

[`src/vaahan/grammar.py`](src/vaahan/grammar.py) compiles a hierarchical GBNF grammar directly from `SetuOutput` that enforces:

- Exact 10-field canonical JSON key order with zero whitespace overhead
- Valid `(intent, category, issue_type)` taxonomy routes across all 50 scenarios
- Strict enum domains for `urgency`, `sentiment`, `language_mix`, `payment_method`, and `resolution_requested`
- Null commerce entities (`order_id`, `product_name`, `payment_method`) on `spam` and `out_of_domain` messages
- Bounded string length (`1..80` chars) on extracted entity spans

| Evaluation split | Unconstrained valid | **GBNF valid** | Unconstrained intent | **GBNF intent** | **Product hits** |
|---|---:|---:|---:|---:|---:|
| Held-out test (`n=600`) | 95.8% (25 × 502) | **100.0% (0 × 502)** | 93.8% | **95.8%** | 113 / 113 (catalog) |
| Unfamiliar phrasing (`n=50`) | 56.0% (22 × 502) | **100.0% (0 × 502)** | 48.0% | **80.0%** | **11 / 12 (91.7%, unseen)** |
| Messy Hinglish (`n=150`) | 56.0% (66 × 502) | **100.0% (0 × 502)** | 46.0% | **82.0%** | **22 / 25 (88.0%, unseen)** |

Unconstrained figures for the 600-message test split come from the MLX rerun of the same adapter. The other two splits use the same Q8_0 GGUF without the grammar. Disable constrained decoding for ablation via `VAHAAN_CONSTRAINED_DECODING=false`.

## Serving throughput & latency under concurrency

Measured end-to-end through `POST /v1/analyze` (FastAPI + `llama-server`, Qwen3.5-2B Q8_0 + LoRA F16, `--cont-batching`) on Apple M5 Air (24 GB unified memory) across 12 mixed English/Hinglish/shorthand prompts using [`tools/benchmark_serving.py`](tools/benchmark_serving.py). Full raw data in [`reports/serving_benchmark.json`](reports/serving_benchmark.json).

| Configuration | Concurrency | HTTP 200 | HTTP 502 | Valid req/s | p50 (ms) | p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `parallel=1` + GBNF | 1 | 16 / 16 | 0 | 0.36 | 2,769.9 | 3,136.9 | 2,242.7 |
| `parallel=1` + GBNF | 2 | 16 / 16 | 0 | 0.35 | 5,618.8 | 6,048.4 | 2,242.7 |
| `parallel=1` + GBNF | 4 | 16 / 16 | 0 | 0.36 | 10,950.7 | 11,319.8 | 2,242.8 |
| `parallel=1` + GBNF | 8 | 32 / 32 | 0 | 0.37 | 21,385.2 | 22,808.4 | 2,243.0 |
| **`parallel=4` + GBNF** | **1** | **16 / 16** | **0** | **0.36** | **2,727.7** | **3,131.2** | **2,319.2** |
| **`parallel=4` + GBNF** | **2** | **16 / 16** | **0** | **0.54** | **3,646.6** | **4,184.1** | **2,387.7** |
| **`parallel=4` + GBNF** | **4** | **16 / 16** | **0** | **0.65** | **5,723.1** | **7,597.1** | **2,476.4** |
| **`parallel=4` + GBNF** | **8** | **32 / 32** | **0** | **0.69** | **11,456.7** | **12,795.6** | **2,599.3** |
| `parallel=4` unconstrained | 1 | 7 / 16 | 9 | 0.18 | 2,210.6 | 2,419.3 | 2,311.2 |
| `parallel=4` unconstrained | 4 | 7 / 16 | 9 | 0.33 | 5,267.9 | 5,450.2 | 2,425.0 |
| `parallel=4` unconstrained | 8 | 15 / 32 | 17 | 0.35 | 10,149.3 | 10,983.5 | 2,506.8 |

Key takeaways:
- **Zero schema failures**: GBNF eliminates a 55% HTTP 502 rate on mixed Hinglish traffic (`0/80` vs `44/80`), nearly **2× higher valid throughput** than unconstrained `parallel=4` (`0.69` vs `0.35` valid req/s at `c=8`).
- **Continuous batching scaling**: Moving from `parallel=1` to `parallel=4` (`--ctx-size 2048 --cont-batching`) boosts throughput **1.86×** (`0.37 → 0.69` req/s at `c=8`) and cuts p50/p95 queueing latency by **46%** (`21.4 s → 11.5 s` p50, `22.8 s → 12.8 s` p95) for **+356 MiB** RSS.

![BoliDesk message desk](docs/desk.png)

## Run locally

Install Python 3.12 and a Qwen3.5-compatible `llama-server`. Set `VAHAAN_LLAMA_BINARY` if it is outside your `PATH`.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
make check
make run
```

The first startup downloads and SHA-256-verifies the pinned GGUF. Runtime overrides: `VAHAAN_PARALLEL` (default `4`), `VAHAAN_CONTEXT_SIZE` (default `2048`), `VAHAAN_THREADS` (default `4`), `VAHAAN_CONSTRAINED_DECODING` (default `true`), `VAHAAN_QUEUE_TIMEOUT` (default `15.0`). Reproduce the serving benchmark with:

```sh
python tools/benchmark_serving.py --concurrencies 1,2,4,8 --requests 16
```

## API

`POST /v1/analyze`

```json
{"message": "UPI se payment fail ho rahi hai, please help"}
```

Operational endpoints: `/health/live`, `/health/ready`, `/v1/version`, `/docs`, `/metrics` (exports `vaahan_requests_total`, `vaahan_request_duration_seconds`, `vaahan_queue_wait_seconds`, `vaahan_inflight_requests`, `vaahan_parallel_slots`, `vaahan_constrained_decoding`).
