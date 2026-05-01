import os
import json
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from routing_config import PROVIDERS

app = FastAPI(title="Prefix Router Service", version="1.0.0")

DEFAULT_BASE_URL = os.getenv("DEFAULT_BASE_URL", "")
DEFAULT_API_KEY = os.getenv("DEFAULT_API_KEY", "")

def normalize_base_url(url: str) -> str:
    url = (url or "").rstrip("/")
    for suffix in ("/chat/completions", "/embeddings", "/models"):
        if url.endswith(suffix):
            return url[: -len(suffix)]
    return url

def build_chat_url(base_url: str) -> str:
    return f"{normalize_base_url(base_url)}/chat/completions"

def build_embeddings_url(base_url: str) -> str:
    return f"{normalize_base_url(base_url)}/embeddings"

def resolve_route(model: str):
    model = (model or "").strip()

    if "/" in model:
        prefix, real_model = model.split("/", 1)
        if prefix in PROVIDERS:
            base_env, key_env = PROVIDERS[prefix]
            return {
                "provider": prefix,
                "base_url": os.getenv(base_env, ""),
                "api_key": os.getenv(key_env, ""),
                "real_model": real_model,
            }

    if DEFAULT_BASE_URL and DEFAULT_API_KEY:
        return {
            "provider": "default",
            "base_url": DEFAULT_BASE_URL,
            "api_key": DEFAULT_API_KEY,
            "real_model": model,
        }

    return None

@app.get("/")
async def root():
    return {"status": "running", "service": "prefix-router-service"}

@app.get("/debug/route")
async def debug_route(model: str):
    route = resolve_route(model)
    if not route:
        return {"ok": False, "model": model}
    return {"ok": True, "model": model, "route": route}

@app.get("/v1/models")
async def list_models():
    data = []
    for prefix in PROVIDERS.keys():
        data.append({
            "id": f"{prefix}/<your-model-name>",
            "object": "model",
            "owned_by": "prefix-router-service"
        })
    return {"object": "list", "data": data}

@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    model = body.get("model", "")
    route = resolve_route(model)

    if not route:
        return JSONResponse(
            status_code=400,
            content={"error": f"无法路由 embedding 模型: {model}，请使用 prefix/model 格式"}
        )

    if not route["base_url"] or not route["api_key"]:
        return JSONResponse(
            status_code=500,
            content={"error": f"供应商 {route['provider']} 缺少 URL 或 API Key"}
        )

    body["model"] = route["real_model"]

    headers = {
        "Authorization": f"Bearer {route['api_key']}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(
            build_embeddings_url(route["base_url"]),
            headers=headers,
            json=body
        )

    try:
        content = resp.json()
    except Exception:
        content = {"error": resp.text}

    return JSONResponse(status_code=resp.status_code, content=content)

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = body.get("model", "")
    route = resolve_route(model)

    if not route:
        return JSONResponse(
            status_code=400,
            content={"error": f"无法路由聊天模型: {model}，请使用 prefix/model 格式"}
        )

    if not route["base_url"] or not route["api_key"]:
        return JSONResponse(
            status_code=500,
            content={"error": f"供应商 {route['provider']} 缺少 URL 或 API Key"}
        )

    body["model"] = route["real_model"]

    headers = {
        "Authorization": f"Bearer {route['api_key']}",
        "Content-Type": "application/json",
    }

    stream = body.get("stream", False)

    if stream:
        async def streamer():
            async with httpx.AsyncClient(timeout=300) as client:
                async with client.stream(
                    "POST",
                    build_chat_url(route["base_url"]),
                    headers=headers,
                    json=body
                ) as resp:
                    if resp.status_code != 200:
                        err = await resp.aread()
                        msg = err.decode("utf-8", errors="ignore")
                        yield f"data: {json.dumps({'error': msg}, ensure_ascii=False)}\n\n".encode()
                        yield b"data: [DONE]\n\n"
                        return

                    async for chunk in resp.aiter_bytes():
                        yield chunk

        return StreamingResponse(
            streamer(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )

    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(
            build_chat_url(route["base_url"]),
            headers=headers,
            json=body
        )

    try:
        content = resp.json()
    except Exception:
        content = {"error": resp.text}

    return JSONResponse(status_code=resp.status_code, content=content)
