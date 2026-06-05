# Changes from public upstream repos

This file tracks changes made in this project relative to the public upstream
projects it composes. It is intentionally append-only by milestone so future
work can see why this repo differs from the upstream examples.

## Upstream references

- LiteLLM: https://github.com/BerriAI/litellm
- RouteLLM: https://github.com/lm-sys/RouteLLM

## 2026-06-05 — Router observability endpoints

### Source basis

These endpoints are local gateway additions rather than features copied from
LiteLLM or RouteLLM.

### Intentional differences from public repos

- Add `GET /health/router` to expose router configuration and thresholds without
  loading heavyweight RouteLLM checkpoints.
- Add `POST /v1/router/preview` to return the exact router metadata that would
  be attached to a chat completion response, without making a provider call.
- Keep direct-model preview behavior consistent with the chat endpoint: explicit
  model names bypass routing.

### Files introduced or changed

- `src/llm_router_gateway/app.py` — router health and preview endpoints.
- `tests/test_litellm_gateway.py` — endpoint tests that verify no LiteLLM call is
  made by preview.
- `README.md` — production smoke-test examples for preview and router health.

## 2026-06-05 — Production RouteLLM MF backend

### Source basis

This project now depends on the public `routellm` package and integrates its
trained matrix-factorization router through a thin adapter. RouteLLM still owns
the trained router implementation and checkpoint loading; this repository owns
the FastAPI/LiteLLM gateway integration around it.

### Intentional differences from RouteLLM public repo

- Use RouteLLM only for model selection, then execute the selected model through
  the existing LiteLLM adapter.
- Keep the production routing pair configurable with `WEAK_MODEL` and
  `STRONG_MODEL` instead of hardcoding the README example pair.
- Add `ROUTER_BACKEND=routellm-mf` as the default production path and keep
  `ROUTER_BACKEND=heuristic` as an offline/fail-open fallback.
- Map gateway modes to RouteLLM MF thresholds:
  - `ROUTELLM_COST_THRESHOLD`
  - `ROUTELLM_BALANCED_THRESHOLD`
  - `ROUTELLM_QUALITY_THRESHOLD`
- Add `ROUTELLM_FAIL_OPEN` so production can choose between availability-first
  fallback behavior and strict failure when the MF router cannot initialize or
  route.
- Preserve direct model passthrough for non-`auto` requests.

### Files introduced or changed

- `pyproject.toml` / `uv.lock` — add `routellm[serve]` dependency.
- `src/llm_router_gateway/routellm_adapter.py` — lazy RouteLLM Controller
  adapter for the trained MF router.
- `src/llm_router_gateway/settings.py` — production router backend, model pair,
  thresholds, and fail-open config.
- `src/llm_router_gateway/types.py` — `RouterBackend` enum.
- `src/llm_router_gateway/app.py` — chooses RouteLLM MF by default for
  `model: "auto"`, with heuristic fail-open support.
- `src/llm_router_gateway/routing.py` — adds backend/threshold metadata to
  routing decisions for observability.
- `tests/test_routellm_adapter.py` — tests MF adapter threshold mapping,
  prompt extraction, and fail-open/fail-closed behavior with a mocked
  controller.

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
