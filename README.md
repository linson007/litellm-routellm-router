# LiteLLM + RouteLLM Router Gateway

This project starts with a minimal OpenAI-compatible gateway backed by
[LiteLLM](https://github.com/BerriAI/litellm). The next layer adds
RouteLLM-style cost/quality routing on top of the LiteLLM call path.

## Goals

- Keep a single OpenAI-compatible `/v1/chat/completions` endpoint.
- Use LiteLLM as the provider abstraction for OpenAI, Azure OpenAI, Anthropic,
  local OpenAI-compatible servers, and other providers.
- Track every intentional deviation from upstream public repos in `changes.md`.
- Add routing incrementally so the LiteLLM-only baseline remains easy to test.

## Quick start

```bash
uv sync --extra dev
uv run uvicorn llm_router_gateway.app:app --reload
```

Send a request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Explain model routing in one sentence"}]
  }'
```

## Configuration

Environment variables:

| Variable | Default | Meaning |
|---|---:|---|
| `DEFAULT_MODEL` | `gpt-4o-mini` | Fallback LiteLLM model when no router candidate is eligible. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Timeout passed to LiteLLM. |
| `ROUTING_MODE` | `balanced` | Router mode: `quality`, `balanced`, or `cost`. |
| `MODEL_SUBSET` | empty | Optional comma-separated model names that constrain router candidates. |

Provider credentials are the normal LiteLLM environment variables, for example
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or Azure OpenAI variables.

## Routing behavior

When a request uses `"model": "auto"`, the gateway runs a lightweight
RouteLLM-inspired router before calling LiteLLM. The current router is heuristic:
it estimates prompt length, reasoning markers, and tool use; filters candidates
by context/model subset; then selects according to the requested mode.

- `quality` picks the highest-quality eligible model.
- `balanced` picks the cheapest model within a narrow prompt-adjusted quality
  band.
- `cost` uses a wider quality band and therefore favors cheaper models more
  aggressively.

Explicit models, for example `"model": "anthropic/claude-3-haiku"`, bypass the
router and are passed directly to LiteLLM.

## Test

```bash
uv run pytest
```
