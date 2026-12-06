"""LLM gateway: one OpenAI-compatible endpoint for all my apps.

Each app gets a client key. A key has an ordered list of models ("provider/model").
Request with model "auto" -> try the key's models in order; on timeout, rate limit,
server error or connection error, fall back to the next one. Every request is logged.

Providers speak the OpenAI chat format (Groq, Gemini, Ollama, OpenRouter, ...), so the
gateway only swaps the base URL, the API key and the model name.

  uv run python gateway.py          # http://0.0.0.0:4000  (UI at /)
"""
import asyncio
import json
import os
import re
import secrets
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
}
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


async def call_model(client: httpx.AsyncClient, model: str, body: dict, timeout: float) -> dict:
    provider, name = split(model)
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
    body = await request.json()
    t = time.perf_counter()
    resp, attempts, err = None, [], None
    try:
        resp, attempts = await complete(key, body)
    except HTTPException as e:
        err = e
        attempts = e.detail.get("attempts", []) if isinstance(e.detail, dict) else []
    usage = (resp or {}).get("usage") or {}
    with db() as con:
        con.execute("INSERT INTO requests (ts,key_name,requested,served_by,ok,latency_ms,prompt_tokens,"
                    "completion_tokens,attempts,error) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (time.strftime("%Y-%m-%dT%H:%M:%S"), key["name"], body.get("model") or "auto",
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
    """Create or update a key: {name, models: [...], timeout_s?, enabled?, note?}. New keys get a random secret."""
    b = await request.json()
    name = (b.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name required")
    for m in b.get("models", []):
        try:
            split(m)
        except ValueError as e:
            raise HTTPException(400, str(e))
    with db() as con:
        cur = con.execute("SELECT * FROM keys WHERE name=?", (name,)).fetchone()
        if cur:
            cur = key_row(cur)
            con.execute("UPDATE keys SET models=?, timeout_s=?, enabled=?, note=? WHERE name=?",
                        (json.dumps(b.get("models", cur["models"])), b.get("timeout_s", cur["timeout_s"]),
                         int(b.get("enabled", cur["enabled"])), b.get("note", cur["note"]), name))
        else:
            con.execute("INSERT INTO keys (name,key,models,timeout_s,note,created) VALUES (?,?,?,?,?,?)",
                        (name, "gk-" + secrets.token_urlsafe(24), json.dumps(b.get("models", [])),
                         b.get("timeout_s", 60), b.get("note", ""), time.strftime("%Y-%m-%dT%H:%M")))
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
        rows = con.execute("SELECT key_name, served_by, ok, latency_ms FROM requests WHERE ts > datetime('now','-7 days')").fetchall()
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
    uvicorn.run(app, host=os.environ.get("GATEWAY_HOST", "0.0.0.0"), port=int(os.environ.get("GATEWAY_PORT", "4000")))
