"""
Gradio Live async tunnel for LM Studio — works with OpenAI's sync AND async
clients exactly like the real OpenAI API.

The proxy is fully asynchronous end-to-end (FastAPI + httpx.AsyncClient with
connection pooling), so many concurrent requests from AsyncOpenAI /
asyncio.gather are multiplexed to LM Studio without blocking each other.
Streaming (SSE) passes through untouched, so `stream=True` works in both
clients.

Client usage (sync):

    from openai import OpenAI
    client = OpenAI(base_url="https://xxxx.gradio.live/v1", api_key="lm-studio")
    resp = client.chat.completions.create(
        model="<model-id>",
        messages=[{"role": "user", "content": "Hello"}],
    )

Client usage (async, concurrent):

    import asyncio
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url="https://xxxx.gradio.live/v1", api_key="lm-studio")

    async def ask(q):
        resp = await client.chat.completions.create(
            model="<model-id>",
            messages=[{"role": "user", "content": q}],
        )
        return resp.choices[0].message.content

    async def main():
        answers = await asyncio.gather(
            ask("Hello"), ask("What is 2+2?"), ask("Name a color"),
        )
        print(answers)

    asyncio.run(main())

Async streaming also works:

    stream = await client.chat.completions.create(
        model="<model-id>", messages=[...], stream=True,
    )
    async for chunk in stream:
        print(chunk.choices[0].delta.content or "", end="")
"""

import httpx
import gradio as gr
from fastapi import Request
from fastapi.responses import StreamingResponse, JSONResponse
from starlette.background import BackgroundTask

LMSTUDIO_BASE = "http://127.0.0.1:1234"

# Pooled async client: many in-flight requests share keep-alive connections.
client = httpx.AsyncClient(
    base_url=LMSTUDIO_BASE,
    timeout=httpx.Timeout(None),
    limits=httpx.Limits(max_connections=50, max_keepalive_connections=10),
)

SKIP_REQ_HEADERS = {"host", "content-length", "connection", "accept-encoding"}
SKIP_RESP_HEADERS = {"content-length", "transfer-encoding", "content-encoding", "connection"}


async def _proxy(request: Request, upstream_path: str):
    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items() if k.lower() not in SKIP_REQ_HEADERS
    }
    upstream_req = client.build_request(
        request.method,
        upstream_path,
        headers=headers,
        params=request.query_params,
        content=body,
    )
    try:
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.ConnectError:
        return JSONResponse(
            status_code=502,
            content={
                "error": f"Cannot reach LM Studio at {LMSTUDIO_BASE}. "
                "Is the LM Studio server running on port 1234?"
            },
        )
    resp_headers = {
        k: v
        for k, v in upstream_resp.headers.items()
        if k.lower() not in SKIP_RESP_HEADERS
    }
    return StreamingResponse(
        upstream_resp.aiter_raw(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        background=BackgroundTask(upstream_resp.aclose),
    )


def register_proxy_routes(app):
    n = len(app.router.routes)
    methods = ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]

    @app.api_route("/v1/{path:path}", methods=methods)
    async def v1_proxy(request: Request, path: str):
        return await _proxy(request, f"/v1/{path}")

    @app.api_route("/api/v0/{path:path}", methods=methods)
    async def api_v0_proxy(request: Request, path: str):
        return await _proxy(request, f"/api/v0/{path}")

    app.router.routes = app.router.routes[n:] + app.router.routes[:n]


def check_lmstudio():
    try:
        r = httpx.get(f"{LMSTUDIO_BASE}/v1/models", timeout=5)
        r.raise_for_status()
        models = [m["id"] for m in r.json().get("data", [])]
        if not models:
            return "LM Studio is running, but no model is loaded."
        return "LM Studio is running. Available models:\n" + "\n".join(
            f"- {m}" for m in models
        )
    except Exception as e:
        return f"Cannot reach LM Studio at {LMSTUDIO_BASE} — {e}"


PUBLIC_BASE = ""


def show_base():
    if PUBLIC_BASE:
        return (
            f"**Public API base:** `{PUBLIC_BASE}/v1` — use with `OpenAI` or "
            f"`AsyncOpenAI` (`api_key` can be anything, e.g. `\"lm-studio\"`). "
            f"Concurrent async requests and `stream=True` are fully supported."
        )
    return "Share tunnel not available — check the console output."


with gr.Blocks(title="LM Studio Async Tunnel") as demo:
    gr.Markdown("# LM Studio → Gradio Live async tunnel")
    share_md = gr.Markdown("Starting share tunnel...")
    with gr.Row():
        btn = gr.Button("Check LM Studio", variant="primary")
    status = gr.Textbox(label="LM Studio status", lines=6, interactive=False)
    btn.click(check_lmstudio, outputs=status)
    demo.load(show_base, outputs=share_md)

if __name__ == "__main__":
    app, local_url, share_url = demo.launch(
        share=True, prevent_thread_lock=True, show_error=True
    )
    register_proxy_routes(app)

    base = (share_url or local_url).rstrip("/")
    PUBLIC_BASE = base
    print(f"""
Public OpenAI-compatible API base: {base}/v1

Works with both OpenAI clients:

    from openai import OpenAI
    client = OpenAI(base_url="{base}/v1", api_key="lm-studio")

    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="{base}/v1", api_key="lm-studio")

Concurrent async calls (asyncio.gather) and stream=True both work.
See the docstring at the top of app_async.py for full examples.
""")
    demo.block_thread()
