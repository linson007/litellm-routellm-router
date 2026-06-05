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
| `DEFAULT_MODEL` | `gpt-4o-mini` | LiteLLM model used by the baseline gateway. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Timeout passed to LiteLLM. |

Provider credentials are the normal LiteLLM environment variables, for example
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or Azure OpenAI variables.

## Test

```bash
uv run pytest
```
