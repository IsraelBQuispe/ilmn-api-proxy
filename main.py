import os
import base64
import urllib.parse
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
HF_KEY = os.getenv("HUGGINGFACE_API_KEY", "").strip()

PROVIDERS = [
    {
        "name": "Google Gemini",
        "url": "https://generativelanguage." + "googleapis.com" + "/v1beta/openai/chat/completions",
        "key": GEMINI_KEY,
        "model": "gemini-3.5-flash-lite",
    },
    {
        "name": "Groq",
        "url": "https://api." + "groq.com" + "/openai/v1/chat/completions",
        "key": GROQ_KEY,
        "model": "openai/gpt-oss-20b",
    },
    {
        "name": "OpenRouter",
        "url": "https://" + "openrouter.ai" + "/api/v1/chat/completions",
        "key": OPENROUTER_KEY,
        "model": "openrouter/free",
    },
]

@app.get("/")
async def root():
    return {"status": "online", "service": "ILMN API Proxy"}

@app.get("/v1/models")
async def list_models():
    return {"data": [{"id": "modelo-maestro"}, {"id": "generador-imagenes"}]}

@app.post("/v1/images/generations")
async def generate_image(request: Request):
    body = await request.json()
    prompt = body.get("prompt", "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Falta la descripción de la imagen.")

    # 1. Intento principal: Hugging Face FLUX.1-schnell
    if HF_KEY:
        hf_url = "https://router." + "huggingface.co" + "/hf-inference/models/black-forest-labs/FLUX.1-schnell"
        headers = {"Authorization": f"Bearer {HF_KEY}"}
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(hf_url, headers=headers, json={"inputs": prompt})
                if resp.status_code == 200 and resp.content:
                    b64 = base64.b64encode(resp.content).decode("utf-8")
                    return {"data": [{"b64_json": b64}]}
        except Exception:
            pass

    # 2. Respaldo gratuito automático: FLUX sin límite de cuota
    encoded_prompt = urllib.parse.quote(prompt)
    fallback_url = "https://image." + "pollinations.ai" + f"/prompt/{encoded_prompt}?width=1024&height=1024&model=flux&nologo=true"
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.get(fallback_url)
            if resp.status_code == 200 and resp.content:
                b64 = base64.b64encode(resp.content).decode("utf-8")
                return {"data": [{"b64_json": b64}]}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error generando imagen: {str(e)[:120]}")

    raise HTTPException(status_code=502, detail="No se pudo generar la imagen en este momento.")

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    errors = []

    for p in PROVIDERS:
        if not p["key"]:
            errors.append(f"{p['name']}: sin llave configurada")
            continue
        payload = {"model": p["model"], "messages": messages, "stream": stream}
        headers = {"Authorization": f"Bearer {p['key']}", "Content-Type": "application/json"}

        try:
            if stream:
                client = httpx.AsyncClient(timeout=60.0)
                req = client.build_request("POST", p["url"], json=payload, headers=headers)
                resp = await client.send(req, stream=True)
                if resp.status_code == 200:
                    async def event_generator():
                        try:
                            async for line in resp.aiter_lines():
                                if line:
                                    yield f"{line}\n\n"
                        finally:
                            await resp.aclose()
                            await client.aclose()
                    return StreamingResponse(event_generator(), media_type="text/event-stream")
                err_body = (await resp.aread()).decode("utf-8", errors="ignore")[:120]
                errors.append(f"{p['name']} ({resp.status_code}): {err_body}")
                await resp.aclose()
                await client.aclose()
            else:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(p["url"], json=payload, headers=headers)
                    if resp.status_code == 200:
                        return resp.json()
                    errors.append(f"{p['name']} ({resp.status_code}): {resp.text[:120]}")
        except Exception as e:
            errors.append(f"{p['name']}: {str(e)[:100]}")
            continue

    raise HTTPException(status_code=502, detail=" | ".join(errors))
