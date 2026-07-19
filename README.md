# LM Studio → Gradio Live Tunnel

Expose your local LM Studio server (running on `http://127.0.0.1:1234`) to the
internet via a `gradio.live` URL — no ngrok, no manual certificates needed.
Gradio Live automatically provisions a public **HTTPS** URL for you, so
there's no certificate setup on your end.

## Setup

A virtual environment already exists in this folder (`.venv`), with `gradio`
and `httpx` installed.

If you ever need to recreate it:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install gradio httpx
```

## Prerequisites

1. Open **LM Studio**, load a model, and start the local server (Developer tab
   → Start Server). By default it listens on port `1234`.

## Run the tunnel

```powershell
.\.venv\Scripts\python.exe app.py
```

On first run, Gradio downloads a small tunnel binary — this can take a
minute. When ready, the console prints something like:

```
Your public OpenAI-compatible API base URL:

    https://xxxxxxx.gradio.live/v1

Examples:
    curl https://xxxxxxx.gradio.live/v1/models
    curl https://xxxxxxx.gradio.live/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"<model-id>","messages":[{"role":"user","content":"Hello"}]}'
```

A small Gradio web UI also opens locally with a "Check LM Studio" button to
verify the connection and see loaded models.

## Using the URL

Point any OpenAI-compatible client at `https://xxxxxxx.gradio.live/v1`
instead of `http://127.0.0.1:1234/v1`. Example with the `openai` Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="https://xxxxxxx.gradio.live/v1", api_key="lm-studio")
response = client.chat.completions.create(
    model="<model-id>",
    messages=[{"role": "user", "content": "Hello"}],
)
```

LM Studio's native REST API (`/api/v0/...`) is also proxied, e.g.
`https://xxxxxxx.gradio.live/api/v0/models`.

## Notes

- The `gradio.live` link is temporary and expires after Gradio's share
  session ends (default ~72 hours, or when you stop `app.py`).
- Anyone with the link can use your LM Studio instance — there's no
  authentication layer. Don't share the URL publicly if that's a concern.
- Streaming responses (SSE) are proxied correctly, so chat streaming works.
