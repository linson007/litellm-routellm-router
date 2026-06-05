# Changes from public upstream repos

This file tracks changes made in this project relative to the public upstream
projects it composes. It is intentionally append-only by milestone so future
work can see why this repo differs from the upstream examples.

## Upstream references

- LiteLLM: https://github.com/BerriAI/litellm
- RouteLLM: https://github.com/lm-sys/RouteLLM

## 2026-06-05 — RouteLLM-inspired routing layer

### Source basis

This repository is still not a fork of RouteLLM. It implements a local routing
interface inspired by RouteLLM's public shape so the application can be tested
without requiring trained router weights or external benchmark data.

### Intentional differences from RouteLLM public repo

- Do not vendor or copy RouteLLM source code.
- Use a deterministic heuristic router instead of RouteLLM's trained matrix
  factorization/classifier routers.
- Keep all provider execution inside the existing LiteLLM adapter rather than
  replacing the LiteLLM gateway path.
- Add Azure Model Router-like modes: `quality`, `balanced`, and `cost`.
- Add `model_subset` support at request/config level to constrain eligible
  candidates.
- Return router metadata in the response body for local observability.
- Preserve direct model passthrough: any model other than `auto` bypasses the
  router and is sent directly to LiteLLM.

### Files introduced or changed

- `src/llm_router_gateway/routing.py` — prompt feature extraction, candidate
  model catalog, and cost/quality selection logic.
- `src/llm_router_gateway/types.py` — shared router mode enum.
- `src/llm_router_gateway/app.py` — calls the router for `model: "auto"` before
  invoking LiteLLM.
- `src/llm_router_gateway/schemas.py` — adds `routing_mode` and `model_subset`
  request fields.
- `src/llm_router_gateway/settings.py` — adds `ROUTING_MODE` and `MODEL_SUBSET`
  configuration.
- `tests/test_routing.py` — unit tests for cost, quality, reasoning, subset,
  and tool-feature behavior.

## 2026-06-05 — LiteLLM baseline gateway

### Source basis

This repository is not a fork of LiteLLM. It is a small application that uses
LiteLLM as a dependency and exposes one OpenAI-compatible FastAPI endpoint.

### Intentional differences from LiteLLM public repo

- Do not vendor or copy LiteLLM source code.
- Do not start with the full LiteLLM proxy server configuration surface.
- Add a very small FastAPI wrapper focused only on `/v1/chat/completions` so the
  routing layer can be introduced and tested incrementally.
- Keep request/response validation in local Pydantic models instead of exposing
  every LiteLLM option immediately.
- Make `model: "auto"` resolve to `DEFAULT_MODEL` in the baseline; this gives
  the next RouteLLM layer a stable hook without changing the public endpoint.

### Files introduced

- `pyproject.toml` — Python project metadata and dependencies.
- `src/llm_router_gateway/app.py` — FastAPI app and OpenAI-compatible route.
- `src/llm_router_gateway/litellm_client.py` — narrow LiteLLM adapter.
- `src/llm_router_gateway/settings.py` — environment-based configuration.
- `src/llm_router_gateway/schemas.py` — minimal request/response schemas.
- `tests/test_litellm_gateway.py` — baseline endpoint tests with LiteLLM mocked.
