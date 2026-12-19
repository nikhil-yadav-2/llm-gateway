# LLM gateway

One OpenAI-compatible endpoint for all my apps. Each app gets a client key; the key decides
which models it may use and in which order. If a model times out, is rate limited, errors or
is offline, the gateway tries the next one.

```
App ──(Bearer gk-…)──> gateway :4000/v1 ──> groq/…  ──fails──> gemini/…  ──fails──> ollama/…
```

## Run

```
uv run python gateway.py            # http://0.0.0.0:4000, UI at /
```

As a service (starts on boot):

```
cp llm-gateway.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now llm-gateway
journalctl --user -u llm-gateway -f
```

## Configure

`.env` (not committed):

```
GATEWAY_ADMIN_KEY=...      # opens the UI and /admin API
GROQ_API_KEY=...           # free: console.groq.com
GEMINI_API_KEY=...         # free: aistudio.google.com
OPENROUTER_API_KEY=...     # optional
OLLAMA_URL=http://localhost:11434
```

Any other OpenAI-compatible API (OpenAI, xAI Grok, Mistral, DeepSeek, vLLM, LM Studio, llama.cpp…), one line each:

```
PROVIDER_OPENAI=https://api.openai.com/v1|sk-...
PROVIDER_XAI=https://api.x.ai/v1|xai-...
PROVIDER_MISTRAL=https://api.mistral.ai/v1|...
PROVIDER_LMSTUDIO=http://localhost:1234/v1          # local: no key needed
```

The name after `PROVIDER_` becomes the prefix: `openai/gpt-4.1`, `xai/grok-4`, `lmstudio/qwen3-8b`. Restart the gateway after editing `.env`.

Keys and models: open `http://<pc>:4000/`, enter the admin key, create a key per app and list its
models in fallback order, one per line, as `provider/model`:

```
groq/openai/gpt-oss-120b
gemini/gemini-2.5-flash
ollama/qwen3-4b-8k
```

## Claude (opt-in)

`claude/haiku`, `claude/sonnet`, `claude/opus` run Claude through the Claude Code CLI with its saved login
(no API key; counts toward your Claude plan). Only keys that list a `claude/...` model use it. It runs with
no tools of its own, no settings and no CLAUDE.md, and answers in OpenAI tool-call format, so tool calling
works like any other provider. About 5 s per model step; set `GATEWAY_CLAUDE_TIMEOUT` (120 s) and
`GATEWAY_CLAUDE_PARALLEL` (2) in `.env`.

## Use from any app

```python
from openai import OpenAI
llm = OpenAI(base_url="http://localhost:4000/v1", api_key="gk-…")
r = llm.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi"}])
print(r.model)   # which model answered
```

- `model: "auto"`: the key's list, in order, with fallback.
- `model: "gemini/gemini-2.5-flash"`: only that model (must be in the key's list).
- Tools / function calling pass through unchanged. Streaming is not supported yet (responses are complete).
- Response extra field `gateway.attempts` and header `X-Served-By` show what was tried.

## Admin API (header `X-Admin-Key`)

`GET/POST /admin/keys`, `DELETE /admin/keys/{name}`, `GET /admin/models` (what each provider offers),
`GET /admin/requests` (log), `GET /admin/stats` (per key/model success and latency, 7 days).

Rate limits (HTTP 429): the gateway waits the time the provider asks for (up to `GATEWAY_MAX_RATE_WAIT`, 30 s) and retries; longer waits fall back to the next model.
