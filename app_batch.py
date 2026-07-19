"""
Gradio Live batch tunnel for LM Studio.

Like app.py, but built for batch / burst traffic:

1. All proxied /v1/* and /api/v0/* requests pass through a concurrency
   limiter (MAX_CONCURRENT), so a flood of incoming requests queues up
   instead of overwhelming LM Studio.

2. A dedicated batch endpoint accepts many prompts in ONE request:

       POST {share_url}/batch/chat/completions
       {
         "model": "<model-id>",           # optional, applied to every item
         "requests": [
           {"messages": [{"role": "user", "content": "Hi"}]},
           {"messages": [{"role": "user", "content": "Bye"}], "temperature": 0.2}
         ]
       }

   Response: {"results": [{"index": 0, "response": {...}}, ...]} in the
   same order as the input. Individual failures are reported per item
   without failing the whole batch.
"""

import asyncio

import httpx
import gradio as gr
from fastapi import Request
from fastapi.responses import StreamingResponse, JSONResponse
from starlette.background import BackgroundTask

LMSTUDIO_BASE = "http://127.0.0.1:1234"
MAX_CONCURRENT = 2  # simultaneous requests forwarded to LM Studio

client = httpx.AsyncClient(base_url=LMSTUDIO_BASE, timeout=httpx.Timeout(None))
semaphore = asyncio.Semaphore(MAX_CONCURRENT)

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
    await semaphore.acquire()
    try:
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.ConnectError:
        semaphore.release()
        return JSONResponse(
            status_code=502,
            content={
                "error": f"Cannot reach LM Studio at {LMSTUDIO_BASE}. "
                "Is the LM Studio server running on port 1234?"
            },
        )
    except BaseException:
        semaphore.release()
        raise
    resp_headers = {
        k: v
        for k, v in upstream_resp.headers.items()
        if k.lower() not in SKIP_RESP_HEADERS
    }

    async def _close():
        try:
            await upstream_resp.aclose()
        finally:
            semaphore.release()

    return StreamingResponse(
        upstream_resp.aiter_raw(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        background=BackgroundTask(_close),
    )


async def _one_completion(index: int, payload: dict):
    async with semaphore:
        try:
            r = await client.post("/v1/chat/completions", json=payload)
            body = r.json() if "json" in r.headers.get("content-type", "") else r.text
            return {"index": index, "status": r.status_code, "response": body}
        except Exception as e:
            return {"index": index, "status": 502, "error": str(e)}


def register_routes(app):
    n = len(app.router.routes)
    methods = ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]

    @app.post("/batch/chat/completions")
    async def batch_chat(request: Request):
        try:
            data = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})
        items = data.get("requests")
        if not isinstance(items, list) or not items:
            return JSONResponse(
                status_code=400,
                content={"error": "'requests' must be a non-empty list"},
            )
        default_model = data.get("model")
        payloads = []
        for item in items:
            payload = dict(item)
            payload.setdefault("model", default_model)
            payload["stream"] = False  # batch results are returned all at once
            payloads.append(payload)
        results = await asyncio.gather(
            *(_one_completion(i, p) for i, p in enumerate(payloads))
        )
        return {"results": list(results)}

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
            f"**Public API base:** `{PUBLIC_BASE}/v1`\n\n"
            f"**Batch endpoint:** `POST {PUBLIC_BASE}/batch/chat/completions` "
            f"(max {MAX_CONCURRENT} concurrent upstream requests)"
        )
    return "Share tunnel not available — check the console output."


with gr.Blocks(title="LM Studio Batch Tunnel") as demo:
    gr.Markdown("# LM Studio → Gradio Live batch tunnel")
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
    register_routes(app)

    base = (share_url or local_url).rstrip("/")
    PUBLIC_BASE = base
    print(f"""
Public OpenAI-compatible API base: {base}/v1
Batch endpoint:                    {base}/batch/chat/completions

Batch example:
    curl {base}/batch/chat/completions -H "Content-Type: application/json" -d '{{
      "model": "<model-id>",
      "requests": [
        {{"messages": [{{"role": "user", "content": "Hello"}}]}},
        {{"messages": [{{"role": "user", "content": "What is 2+2?"}}]}}
      ]
    }}'

All /v1/* traffic is also proxied, throttled to {MAX_CONCURRENT} concurrent
requests so bursts queue up instead of overloading LM Studio.
""")
    demo.block_thread()
