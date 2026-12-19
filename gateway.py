"""LLM gateway: one OpenAI-compatible endpoint for all my apps.

Each app gets a client key. A key has an ordered list of models ("provider/model").
Request with model "auto" -> try the key's models in order; on timeout, rate limit,
server error or connection error, fall back to the next one. Every request is logged.

Providers speak the OpenAI chat format (Groq, Gemini, Ollama, OpenRouter, ...), so the
gateway only swaps the base URL, the API key and the model name.

  uv run python gateway.py          # http://localhost:4000  (UI at /); GATEWAY_HOST=0.0.0.0 to open it to the network
"""
import asyncio
import json
import os
import re
import secrets
import shutil
import sqlite3
import time
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).parent


def load_env(path=HERE / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
DB = Path(os.environ.get("GATEWAY_DB", HERE / "data" / "gateway.db"))
ADMIN_KEY = os.environ.get("GATEWAY_ADMIN_KEY", "")

# provider -> (base url, api key). A provider without a key is skipped (except local ones).
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", os.environ.get("GROQ_API_KEY")),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", os.environ.get("GEMINI_API_KEY")),
    "openrouter": ("https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_API_KEY")),
    "ollama": (os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/v1", "ollama"),
    # Claude through the Claude Code CLI and its saved login (no API key). Opt-in: only keys that list
    # claude/<model> use it. Models: claude/haiku, claude/sonnet, claude/opus.
    "claude": ("cli", "cli"),
}

def _extra_providers():
    """Any OpenAI-compatible API, from .env: PROVIDER_<NAME>=<base url>|<api key>  (key optional for local servers).
    e.g. PROVIDER_OPENAI=https://api.openai.com/v1|sk-…   PROVIDER_XAI=https://api.x.ai/v1|xai-…
         PROVIDER_MISTRAL=https://api.mistral.ai/v1|…     PROVIDER_LMSTUDIO=http://localhost:1234/v1
    Models are then "<name>/<model>", e.g. openai/gpt-4.1. A name already built in is replaced."""
    for k, v in os.environ.items():
        if k.startswith("PROVIDER_") and v.strip():
            name = k.removeprefix("PROVIDER_").lower().replace("_", "-")
            base, _, key = v.strip().partition("|")
            PROVIDERS[name] = (base.strip().rstrip("/"), key.strip() or "local")


_extra_providers()
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
CLAUDE_TIMEOUT = float(os.environ.get("GATEWAY_CLAUDE_TIMEOUT", "120"))  # per step, on top of the key's timeout
CLAUDE_SLOTS = asyncio.Semaphore(int(os.environ.get("GATEWAY_CLAUDE_PARALLEL", "2")))
COOLDOWN: dict[str, float] = {}  # model -> time until which it is skipped (after a rate limit)
MAX_WAIT = float(os.environ.get("GATEWAY_MAX_RATE_WAIT", "30"))  # wait this long for a rate limit to clear, then fall back


class RateLimited(RuntimeError):
    def __init__(self, msg: str, wait: float):
        super().__init__(msg)
        self.wait = wait


def retry_after(r: httpx.Response) -> float:
    """Seconds the provider asks us to wait: Retry-After header, or 'try again in 1.64s' / '1m2.5s' in the body."""
    try:
        return float(r.headers.get("retry-after") or "x")
    except ValueError:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", r.text)
    return (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 60.0

# ---------------------------------------------------------------- storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (
  name TEXT PRIMARY KEY, key TEXT UNIQUE NOT NULL,
  models TEXT NOT NULL DEFAULT '[]',     -- ordered JSON list of "provider/model"
  timeout_s REAL NOT NULL DEFAULT 60,    -- per model attempt
  enabled INTEGER NOT NULL DEFAULT 1, note TEXT DEFAULT '', created TEXT);
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY, ts TEXT, key_name TEXT, requested TEXT, served_by TEXT, ok INTEGER,
  latency_ms INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, attempts TEXT, error TEXT);
"""


def db():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    if "rate_limit" not in {r[1] for r in con.execute("PRAGMA table_info(keys)")}:
        # Per-app cap: at most rate_limit requests per rate_window_min (0 = no cap).
        con.execute("ALTER TABLE keys ADD COLUMN rate_limit INTEGER NOT NULL DEFAULT 0")
        con.execute("ALTER TABLE keys ADD COLUMN rate_window_min INTEGER NOT NULL DEFAULT 30")
    return con


def key_row(r):
    d = dict(r)
    d["models"] = json.loads(d["models"])
    return d


# ---------------------------------------------------------------- calling models

def split(model: str):
    provider, _, name = model.partition("/")
    if provider not in PROVIDERS or not name:
        raise ValueError(f"model must be 'provider/name' with provider in {list(PROVIDERS)}: {model!r}")
    return provider, name


# ---------------------------------------------------------------- Claude via Claude Code CLI

CLAUDE_SYSTEM = """You are the model behind an OpenAI-style chat API, used by an application. You have NO tools in this
session: never try to call or use anything directly. The only way to run a function is to list it in "tool_calls".
The application gives you a conversation and a list of functions it can run. Reply with JSON:
- To call functions: put them in "tool_calls" as {"name", "arguments"}; the application runs them and
  sends the results back to you in the next turn. Leave "content" empty or short.
- When you have what you need: put the final reply for the user in "content" and leave "tool_calls" empty.
Act on the user's request directly; never ask for confirmation unless the request is ambiguous.
Follow the application's own instructions (APPLICATION SYSTEM PROMPT) for behaviour and style."""

CLAUDE_SCHEMA = json.dumps({"type": "object", "required": ["content", "tool_calls"], "properties": {
    "content": {"type": "string"},
    "tool_calls": {"type": "array", "items": {"type": "object", "required": ["name", "arguments"],
                                              "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}}}}}})


def _text(c) -> str:
    if isinstance(c, list):  # OpenAI content parts
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def claude_prompt(body: dict) -> str:
    """Render an OpenAI chat request (messages + tools) as one prompt."""
    system, lines, names = [], [], {}
    for m in body.get("messages", []):
        role = m.get("role")
        if role == "system":
            system.append(_text(m.get("content")))
        elif role == "user":
            lines.append(f"[user] {_text(m.get('content'))}")
        elif role == "assistant":
            if _text(m.get("content")).strip():
                lines.append(f"[assistant] {_text(m.get('content'))}")
            for c in m.get("tool_calls") or []:
                f = c.get("function", {})
                names[c.get("id")] = f.get("name")
                lines.append(f"[assistant called] {f.get('name')}({f.get('arguments') or '{}'})")
        elif role == "tool":
            name = names.get(m.get("tool_call_id")) or m.get("name") or m.get("tool_name") or "tool"
            lines.append(f"[result of {name}] {_text(m.get('content'))}")
    tools = [t.get("function", t) for t in body.get("tools") or []]
    parts = []
    if system:
        parts.append("APPLICATION SYSTEM PROMPT:\n" + "\n".join(system))
    if tools:
        parts.append("FUNCTIONS:\n" + json.dumps(tools))
    else:
        parts.append("FUNCTIONS: none (always answer in content).")
    parts.append("CONVERSATION:\n" + "\n".join(lines))
    return "\n\n".join(parts)


async def call_claude(name: str, body: dict, timeout: float) -> dict:
    """One model step through `claude -p` (structured output). Returns an OpenAI chat completion."""
    cwd = DB.parent / "claude-cwd"  # empty dir: no project files or CLAUDE.md
    cwd.mkdir(parents=True, exist_ok=True)
    args = [CLAUDE_BIN, "-p", "--model", name, "--tools", "", "--strict-mcp-config", "--no-session-persistence",
            "--setting-sources", "", "--output-format", "json", "--system-prompt", CLAUDE_SYSTEM,
            "--json-schema", CLAUDE_SCHEMA]
    env = {**os.environ, "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"}
    async with CLAUDE_SLOTS:
        proc = await asyncio.create_subprocess_exec(*args, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(claude_prompt(body).encode()), min(timeout, CLAUDE_TIMEOUT))
        except asyncio.TimeoutError:
            raise TimeoutError(f"claude took over {min(timeout, CLAUDE_TIMEOUT):.0f}s")
        finally:  # timeout or cancelled request: never leave a claude process behind
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    try:
        d = json.loads(out)
    except ValueError:
        raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {(err or out).decode()[:300]}")
    so = d.get("structured_output")
    if d.get("is_error") or not isinstance(so, dict):
        raise RuntimeError(f"claude error: {str(d.get('result') or d.get('subtype'))[:300]}")
    calls = [{"id": f"call_{secrets.token_hex(6)}", "type": "function",
              "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
             for c in so.get("tool_calls") or []]
    msg = {"role": "assistant", "content": so.get("content") or ("" if calls else "(no answer)")}
    if calls:
        msg["tool_calls"] = calls
    u = d.get("usage") or {}
    prompt = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
    return {"id": d.get("session_id"), "object": "chat.completion", "created": int(time.time()),
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": u.get("output_tokens") or 0,
                      "total_tokens": prompt + (u.get("output_tokens") or 0)}}


async def call_model(client: httpx.AsyncClient, model: str, body: dict, timeout: float) -> dict:
    provider, name = split(model)
    if provider == "claude":
        return await call_claude(name, body, timeout)
    base, api_key = PROVIDERS[provider]
    if not api_key:
        raise RuntimeError(f"no API key for {provider} (set {provider.upper()}_API_KEY in .env)")
    r = await client.post(f"{base}/chat/completions", json={**body, "model": name, "stream": False},
                          headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout)
    if r.status_code == 429:
        wait = retry_after(r)
        COOLDOWN[model] = time.time() + min(wait, 3600)
        raise RateLimited(f"HTTP 429 (retry in {wait:.1f}s): {r.text[:200]}", wait)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


async def complete(key: dict, body: dict) -> tuple[dict, list[dict]]:
    """Try the key's models in order. Returns (response, attempts)."""
    wanted = body.get("model") or "auto"
    if wanted in ("auto", "default", ""):
        chain = key["models"]
    elif wanted in key["models"]:
        chain = [wanted]
    else:
        raise HTTPException(403, f"key '{key['name']}' may not use {wanted!r}; allowed: {key['models']}")
    attempts = []
    async with httpx.AsyncClient() as client:
        for model in chain:
            for _try in range(3):
                left = COOLDOWN.get(model, 0) - time.time()
                if left > MAX_WAIT:
                    attempts.append({"model": model, "ok": False, "ms": 0, "error": f"skipped: rate limited for {left:.0f}s"})
                    break
                if left > 0:  # short rate limit: waiting is cheaper than a worse model
                    await asyncio.sleep(left)
                t = time.perf_counter()
                try:
                    resp = await call_model(client, model, body, key["timeout_s"])
                    attempts.append({"model": model, "ok": True, "ms": int((time.perf_counter() - t) * 1000)})
                    resp["model"] = model
                    return resp, attempts
                except Exception as e:  # timeout, rate limit, 5xx, bad request for this model, offline...
                    msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    attempts.append({"model": model, "ok": False, "ms": int((time.perf_counter() - t) * 1000), "error": msg[:300]})
                    if not isinstance(e, RateLimited):
                        break
    raise HTTPException(502, {"message": "all models failed", "attempts": attempts})


# ---------------------------------------------------------------- API

async def json_object(request: Request) -> dict:
    """The request body as a JSON object, or HTTP 400."""
    try:
        b = await request.json()
    except ValueError:
        raise HTTPException(400, "body must be JSON")
    if not isinstance(b, dict):
        raise HTTPException(400, "body must be a JSON object")
    return b


def local_ts(seconds_ago: float = 0) -> str:
    """Timestamps are stored as local time 'YYYY-MM-DDTHH:MM:SS'; compare with the same format."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - seconds_ago))


INFLIGHT: dict[str, int] = {}  # key name -> requests running now (counted by the rate limit)
RATE_LOCK = asyncio.Lock()

app = FastAPI(title="LLM gateway")


def client_key(authorization: str = Header("")) -> dict:
    token = authorization.removeprefix("Bearer ").strip()
    with db() as con:
        r = con.execute("SELECT * FROM keys WHERE key=? AND enabled=1", (token,)).fetchone()
    if not r:
        raise HTTPException(401, "unknown or disabled key")
    return key_row(r)


def admin(x_admin_key: str = Header("")):
    if not ADMIN_KEY or not secrets.compare_digest(x_admin_key, ADMIN_KEY):
        raise HTTPException(401, "admin key required (GATEWAY_ADMIN_KEY in .env)")


@app.post("/v1/chat/completions")
async def chat(request: Request, key: dict = Depends(client_key)):
    body = await json_object(request)
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
        raise HTTPException(400, "messages must be a non-empty list of objects")  # the app's mistake: no model would help
    if not isinstance(body.get("model", "auto"), str):
        raise HTTPException(400, "model must be a string")
    async with RATE_LOCK:  # check and reserve together, so simultaneous requests can't slip past the limit
        if key.get("rate_limit"):
            with db() as con:
                used = con.execute("SELECT count(*) FROM requests WHERE key_name=? AND ts>=?",
                                   (key["name"], local_ts(key["rate_window_min"] * 60))).fetchone()[0]
            if used + INFLIGHT.get(key["name"], 0) >= key["rate_limit"]:
                raise HTTPException(429, f"rate limit for '{key['name']}': {key['rate_limit']} requests "
                                         f"per {key['rate_window_min']} min")
        INFLIGHT[key["name"]] = INFLIGHT.get(key["name"], 0) + 1
    t = time.perf_counter()
    resp, attempts, err = None, [], None
    try:
        resp, attempts = await complete(key, body)
    except HTTPException as e:
        err = e
        attempts = e.detail.get("attempts", []) if isinstance(e.detail, dict) else []
    finally:
        INFLIGHT[key["name"]] -= 1
    usage = (resp or {}).get("usage") or {}
    with db() as con:
        con.execute("INSERT INTO requests (ts,key_name,requested,served_by,ok,latency_ms,prompt_tokens,"
                    "completion_tokens,attempts,error) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (local_ts(), key["name"], body.get("model") or "auto",
                     resp and resp["model"], int(resp is not None), int((time.perf_counter() - t) * 1000),
                     usage.get("prompt_tokens"), usage.get("completion_tokens"), json.dumps(attempts),
                     err and json.dumps(err.detail, default=str)[:1000]))
    if err:
        raise err
    resp["gateway"] = {"attempts": attempts}
    return JSONResponse(resp, headers={"X-Served-By": resp["model"]})


@app.get("/v1/models")
def models(key: dict = Depends(client_key)):
    return {"object": "list", "data": [{"id": m, "object": "model"} for m in ["auto", *key["models"]]]}


# ---------------------------------------------------------------- admin (UI uses these)

@app.get("/admin/keys", dependencies=[Depends(admin)])
def list_keys():
    with db() as con:
        return [key_row(r) for r in con.execute("SELECT * FROM keys ORDER BY name")]


@app.post("/admin/keys", dependencies=[Depends(admin)])
async def save_key(request: Request):
    """Create or update a key: {name, models: [...], timeout_s?, enabled?, note?, rate_limit?, rate_window_min?}. New keys get a random secret."""
    b = await json_object(request)
    name = str(b.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name required")
    if not isinstance(b.get("models", []), list) or not all(isinstance(m, str) for m in b.get("models", [])):
        raise HTTPException(400, "models must be a list of 'provider/model' strings")
    try:  # numbers: reject junk with a 400 instead of failing later
        for f, lo in (("timeout_s", 1), ("rate_limit", 0), ("rate_window_min", 1)):
            if f in b:
                b[f] = float(b[f]) if f == "timeout_s" else int(b[f])
                if b[f] < lo:
                    raise ValueError(f"{f} must be at least {lo}")
    except (TypeError, ValueError) as e:
        raise HTTPException(400, f"bad number: {e}")
    for m in b.get("models", []):
        try:
            split(m)
        except ValueError as e:
            raise HTTPException(400, str(e))
    with db() as con:
        cur = con.execute("SELECT * FROM keys WHERE name=?", (name,)).fetchone()
        if cur:
            cur = key_row(cur)
            con.execute("UPDATE keys SET models=?, timeout_s=?, enabled=?, note=?, rate_limit=?, rate_window_min=? WHERE name=?",
                        (json.dumps(b.get("models", cur["models"])), b.get("timeout_s", cur["timeout_s"]),
                         int(b.get("enabled", cur["enabled"])), b.get("note", cur["note"]),
                         int(b.get("rate_limit", cur["rate_limit"])), int(b.get("rate_window_min", cur["rate_window_min"])), name))
        else:
            con.execute("INSERT INTO keys (name,key,models,timeout_s,note,created,rate_limit,rate_window_min) VALUES (?,?,?,?,?,?,?,?)",
                        (name, "gk-" + secrets.token_urlsafe(24), json.dumps(b.get("models", [])),
                         b.get("timeout_s", 60), b.get("note", ""), time.strftime("%Y-%m-%dT%H:%M"),
                         int(b.get("rate_limit", 0)), int(b.get("rate_window_min", 30))))
        return key_row(con.execute("SELECT * FROM keys WHERE name=?", (name,)).fetchone())


@app.delete("/admin/keys/{name}", dependencies=[Depends(admin)])
def delete_key(name: str):
    with db() as con:
        return {"deleted": con.execute("DELETE FROM keys WHERE name=?", (name,)).rowcount}


@app.get("/admin/models", dependencies=[Depends(admin)])
async def catalog():
    """Models each configured provider offers right now (for the UI picker)."""
    out = {}
    async with httpx.AsyncClient(timeout=10) as client:
        for p, (base, k) in PROVIDERS.items():
            if p == "claude":
                out[p] = ({"models": ["claude/haiku", "claude/sonnet", "claude/opus"]} if os.path.exists(CLAUDE_BIN)
                          else {"error": "claude CLI not found"})
                continue
            if not k:
                out[p] = {"error": "no API key"}
                continue
            try:
                r = await client.get(f"{base}/models", headers={"Authorization": f"Bearer {k}"})
                r.raise_for_status()
                out[p] = {"models": sorted(f"{p}/{m['id'].removeprefix('models/')}" for m in r.json()["data"])}
            except Exception as e:
                out[p] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


@app.get("/admin/requests", dependencies=[Depends(admin)])
def recent(limit: int = 100, key: str | None = None):
    sql, args = "SELECT * FROM requests", []
    if key:
        sql += " WHERE key_name=?"; args.append(key)
    with db() as con:
        rows = [dict(r) for r in con.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit))]
    for r in rows:
        r["attempts"] = json.loads(r["attempts"] or "[]")
    return rows


@app.get("/admin/stats", dependencies=[Depends(admin)])
def stats():
    """Per key and model: requests, success rate, average and p95 latency (last 7 days)."""
    with db() as con:
        rows = con.execute("SELECT key_name, served_by, ok, latency_ms FROM requests WHERE ts > ?", (local_ts(7 * 86400),)).fetchall()
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["key_name"], r["served_by"] or "(failed)"), []).append(r)
    out = []
    for (k, m), rs in sorted(groups.items()):
        lat = sorted(r["latency_ms"] for r in rs)
        out.append({"key": k, "model": m, "requests": len(rs), "ok": sum(r["ok"] for r in rs),
                    "avg_ms": sum(lat) // len(lat), "p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))]})
    return out


@app.get("/")
def ui():
    return FileResponse(HERE / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn
    # Default: this machine only. GATEWAY_HOST=0.0.0.0 in .env opens it to the network (plain HTTP: trusted networks only).
    uvicorn.run(app, host=os.environ.get("GATEWAY_HOST") or "127.0.0.1", port=int(os.environ.get("GATEWAY_PORT", "4000")))
