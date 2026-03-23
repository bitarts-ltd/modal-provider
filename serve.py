"""OpenAI-compatible LLM inference server on Modal using vLLM.

Deploys any HuggingFace model (or a pre-merged LoRA fine-tune) as a
full OpenAI-compatible API on Modal, powered by vLLM. You get streaming,
tool calling, proper token counts, concurrent requests, and more — all
handled by vLLM automatically.

Configuration is via local environment variables at deploy time (NOT
Modal secrets), because gpu=, scaledown_window=, and other decorator
parameters are evaluated when `modal deploy` parses the file, before
any container starts:

    MODEL_ID        — HuggingFace model ID or path on volume (required)
    MODEL_NAME      — name exposed via /v1/models (defaults to MODEL_ID)
    GPU_TYPE        — Modal GPU spec, e.g. "H100", "H200" (default "H100")
    GPU_COUNT       — number of GPUs for tensor parallelism (default 1)
    SCALEDOWN       — minutes before scale-to-zero (default 5)
    FAST_BOOT       — "true" to skip torch compile for faster cold starts (default "true")
    MODAL_AUTH_TOKEN — passed as vLLM --api-key for Bearer auth (optional)

Usage:
    MODEL_ID="meta-llama/Llama-3.1-8B-Instruct" MODEL_NAME="llama-3.1-8b" modal deploy serve.py
    MODEL_ID="meta-llama/Llama-3.1-8B-Instruct" MODEL_NAME="llama-3.1-8b" modal run serve.py
"""

import os
import modal

# ── Configuration ─────────────────────────────────────
# Read from local env vars at deploy time. Modal secrets are NOT available
# here — they're only injected into containers at runtime. These values
# are baked into the deployment when `modal deploy` runs.

MODEL_ID = os.environ.get("MODEL_ID", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "") or MODEL_ID
GPU_TYPE = os.environ.get("GPU_TYPE", "H100")
GPU_COUNT = int(os.environ.get("GPU_COUNT", "1"))
SCALEDOWN = int(os.environ.get("SCALEDOWN", "5"))
FAST_BOOT = os.environ.get("FAST_BOOT", "true").lower() == "true"

MINUTES = 60
VLLM_PORT = 8000

app = modal.App("llm-server")

# ── Image ─────────────────────────────────────────────

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.13.0",
        "huggingface-hub==0.36.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

# ── Volumes ───────────────────────────────────────────
# Cache HF model weights and vLLM compilation artifacts across restarts.

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

# ── Secrets ───────────────────────────────────────────

secrets = [
    modal.Secret.from_name("huggingface-secret"),
]

# ── Merge LoRA adapter (optional, run once) ───────────

merge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.45,<5",
        "peft",
        "accelerate",
        "huggingface_hub",
    )
)

MODEL_DIR = "/model"
model_vol = modal.Volume.from_name("model-store", create_if_missing=True)


@app.function(
    image=merge_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    volumes={MODEL_DIR: model_vol},
    secrets=secrets,
    timeout=60 * MINUTES,
)
def merge_adapter(adapter_path: str = ""):
    """Merge a LoRA adapter into its base model and save to a volume.

    Upload your adapter first:
        modal volume put model-store ./my-adapter /my-adapter

    Then merge:
        MODEL_ID="base-model-id" GPU_TYPE="H200" GPU_COUNT=2 \\
        modal run serve.py::merge_adapter --adapter-path /model/my-adapter

    The merged model is saved to the model-store volume at /model/merged.
    Set MODEL_ID=/model/merged when deploying to serve it.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download

    if not MODEL_ID:
        raise ValueError("MODEL_ID must be set as a local env var")

    adapter = adapter_path or os.environ.get("ADAPTER_PATH", "")
    if not adapter:
        raise ValueError("Provide --adapter-path or set ADAPTER_PATH")

    merged_dir = f"{MODEL_DIR}/merged"

    if os.path.exists(f"{merged_dir}/config.json"):
        print(f"Merged model already exists at {merged_dir}")
        model_vol.commit()
        return

    print(f"Downloading base model {MODEL_ID}...")
    base_path = snapshot_download(MODEL_ID, cache_dir="/tmp/hf_cache")

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=torch.bfloat16, device_map="auto",
    )

    print(f"Loading adapter from {adapter}...")
    model = PeftModel.from_pretrained(model, adapter)
    print("Merging...")
    model = model.merge_and_unload()

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_path)

    print(f"Saving merged model to {merged_dir}...")
    os.makedirs(merged_dir, exist_ok=True)
    model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    model_vol.commit()
    print(f"Done. Deploy with MODEL_ID=/model/merged to serve this model.")


# ── Inference server ──────────────────────────────────


@app.function(
    image=vllm_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    scaledown_window=SCALEDOWN * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
        MODEL_DIR: model_vol,
    },
    secrets=secrets,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    model_path = MODEL_ID
    # If a merged model exists on the volume, use it
    if os.path.exists(f"{MODEL_DIR}/merged/config.json"):
        model_path = f"{MODEL_DIR}/merged"

    cmd = [
        "vllm", "serve",
        model_path,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--uvicorn-log-level=info",
    ]

    if MODEL_NAME:
        cmd += ["--served-model-name", MODEL_NAME]

    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    cmd += ["--tensor-parallel-size", str(GPU_COUNT)]

    api_key = os.environ.get("MODAL_AUTH_TOKEN", "")
    if api_key:
        cmd += ["--api-key", api_key]

    print("Starting vLLM:", " ".join(cmd))
    subprocess.Popen(cmd)


# ── Smoke test ────────────────────────────────────────


@app.local_entrypoint()
async def test():
    import aiohttp
    import json

    url = await serve.get_web_url.aio()
    print(f"Server URL: {url}")

    async with aiohttp.ClientSession(base_url=url) as session:
        print("Waiting for health check...")
        async with session.get("/health", timeout=10 * MINUTES) as resp:
            assert resp.status == 200, f"Health check failed: {resp.status}"
        print("Server is healthy.")

        payload = {
            "model": MODEL_NAME or MODEL_ID,
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "max_tokens": 64,
            "stream": True,
        }
        headers = {"Content-Type": "application/json"}

        api_key = os.environ.get("MODAL_AUTH_TOKEN", "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        print("Sending test request...")
        async with session.post(
            "/v1/chat/completions", json=payload, headers=headers
        ) as resp:
            resp.raise_for_status()
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line or line == "data: [DONE]":
                    continue
                if line.startswith("data: "):
                    line = line[len("data: "):]
                chunk = json.loads(line)
                content = chunk["choices"][0]["delta"].get("content", "")
                print(content, end="", flush=True)
        print("\nDone.")
