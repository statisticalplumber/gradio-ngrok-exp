"""
Gradio Live as an API tunnel for LM Studio (ngrok replacement).

Launches a Gradio app with share=True, then mounts reverse-proxy routes
(/v1/* and /api/v0/*) onto Gradio's underlying FastAPI server. Because the
gradio.live share link tunnels ALL HTTP traffic to this local server, the
share URL becomes a public OpenAI-compatible endpoint for LM Studio:

    https://xxxx.gradio.live/v1/chat/completions  ->  http://127.0.0.1:1234/v1/chat/completions
"""

import httpx
import gradio as gr
from fastapi import Request
from fastapi.responses import StreamingResponse, JSONResponse
from starlette.background import BackgroundTask

LMSTUDIO_BASE = "http://127.0.0.1:1234"

client = httpx.AsyncClient(base_url=LMSTUDIO_BASE, timeout=httpx.Timeout(None))

# Hop-by-hop / recomputed headers that must not be forwarded verbatim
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

    # Move our routes ahead of Gradio's so nothing shadows them
    app.router.routes = app.router.routes[n:] + app.router.routes[:n]


def check_lmstudio():
    """UI helper: verify LM Studio is up and list loaded models."""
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
        return f"**Public API base:** `{PUBLIC_BASE}/v1` (LM Studio native REST also at `{PUBLIC_BASE}/api/v0`)"
    return "Share tunnel not available — check the console output."


with gr.Blocks(title="LM Studio Tunnel") as demo:
    gr.Markdown("# LM Studio → Gradio Live tunnel")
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
    usage = f"""
Your public OpenAI-compatible API base URL:

    {base}/v1

Examples:
    curl {base}/v1/models
    curl {base}/v1/chat/completions -H "Content-Type: application/json" -d '{{"model":"<model-id>","messages":[{{"role":"user","content":"Hello"}}]}}'

Python (openai client):
    from openai import OpenAI
    client = OpenAI(base_url="{base}/v1", api_key="lm-studio")

LM Studio native REST API is also proxied at {base}/api/v0
"""
    print(usage)
    demo.block_thread()
