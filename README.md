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
| `DEFAULT_MODEL` | `gpt-4o-mini` | Fail-open fallback LiteLLM model when no router path can select a model. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Timeout passed to LiteLLM. |
| `ROUTER_BACKEND` | `routellm-mf` | Router backend: `routellm-mf` for trained RouteLLM MF, or `heuristic` for local fallback. |
| `ROUTING_MODE` | `balanced` | Router mode: `quality`, `balanced`, or `cost`. |
| `WEAK_MODEL` | `gpt-4o-mini` | Cheap model in the RouteLLM two-model pair. |
| `STRONG_MODEL` | `gpt-4.1` | Strong model in the RouteLLM two-model pair. |
| `ROUTELLM_ROUTER_NAME` | `mf` | RouteLLM router name; production default is matrix factorization. |
| `ROUTELLM_COST_THRESHOLD` | `0.18` | MF threshold used for `routing_mode: "cost"`. Calibrate for your traffic. |
| `ROUTELLM_BALANCED_THRESHOLD` | `0.11593` | MF threshold used for `routing_mode: "balanced"`. |
| `ROUTELLM_QUALITY_THRESHOLD` | `0.05` | MF threshold used for `routing_mode: "quality"`. |
| `ROUTELLM_FAIL_OPEN` | `true` | If RouteLLM initialization/routing fails, fall back to heuristic routing instead of failing the request. |
| `MODEL_SUBSET` | empty | Optional comma-separated model names that constrain heuristic-router candidates. |

Provider credentials are the normal LiteLLM environment variables, for example
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or Azure OpenAI variables.

## Routing behavior

When a request uses `"model": "auto"`, the gateway uses `ROUTER_BACKEND`.
The production default is `routellm-mf`, which loads RouteLLM's trained matrix
factorization router and chooses between `WEAK_MODEL` and `STRONG_MODEL`.
The selected model is then called through LiteLLM.

`routing_mode` maps to three thresholds:

- `cost` uses `ROUTELLM_COST_THRESHOLD`; tune this to send less traffic to the
  strong model.
- `balanced` uses `ROUTELLM_BALANCED_THRESHOLD`.
- `quality` uses `ROUTELLM_QUALITY_THRESHOLD`; tune this to send more traffic to
  the strong model.

Thresholds should be calibrated on your own prompt distribution with RouteLLM's
calibration tools before production rollout.

If `ROUTER_BACKEND=heuristic`, the gateway uses the local fallback router. That
router estimates prompt length, reasoning markers, and tool use; filters
candidates by context/model subset; then selects according to the requested
mode. It is useful for offline tests and fail-open behavior, but it is not the
production path.

For the heuristic backend only:

- `quality` picks the highest-quality eligible model.
- `balanced` picks the cheapest model within a narrow prompt-adjusted quality
  band.
- `cost` uses a wider quality band and therefore favors cheaper models more
  aggressively.

Explicit models, for example `"model": "anthropic/claude-3-haiku"`, bypass the
router and are passed directly to LiteLLM.

### Production smoke test

```bash
export OPENAI_API_KEY="sk-..."
export ROUTER_BACKEND="routellm-mf"
export WEAK_MODEL="gpt-4o-mini"
export STRONG_MODEL="gpt-4.1"
uv run uvicorn llm_router_gateway.app:app --reload
```

The first request can be slow because RouteLLM lazily loads the MF checkpoint.
The response includes router metadata with `backend: "routellm-mf"`, the selected
model, and the threshold used.

To inspect routing without spending tokens on a provider call, use the preview
endpoint:

```bash
curl -s http://127.0.0.1:8000/v1/router/preview \
  -H 'content-type: application/json' \
  -d '{
    "model": "auto",
    "routing_mode": "balanced",
    "messages": [{"role": "user", "content": "Explain model routing briefly"}]
  }'
```

To verify router configuration without loading RouteLLM checkpoints:

```bash
curl -s http://127.0.0.1:8000/health/router
```

## Test

```bash
uv run pytest
```
