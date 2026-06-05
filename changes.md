# Changes from public upstream repos

This file tracks changes made in this project relative to the public upstream
projects it composes. It is intentionally append-only by milestone so future
work can see why this repo differs from the upstream examples.

## Upstream references

- LiteLLM: https://github.com/BerriAI/litellm
- RouteLLM: https://github.com/lm-sys/RouteLLM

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
