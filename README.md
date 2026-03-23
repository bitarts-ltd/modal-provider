# modal-provider

A ready-to-deploy [Modal](https://modal.com) application that serves any HuggingFace LLM (or your own LoRA fine-tune) as a full OpenAI-compatible API, powered by [vLLM](https://docs.vllm.ai/). Use it as a custom AI provider in [Cogitae](https://cogitae.ai) or any tool that speaks the OpenAI format.

You get streaming, tool calling, concurrent request handling, proper token counts, and Swagger docs — all handled by vLLM automatically. Modal scales to zero when idle and spins up on demand, so you only pay for actual GPU time.

## Prerequisites

- A [Modal](https://modal.com) account
- The Modal CLI: `pip install modal && modal setup`
- A HuggingFace account (for gated models like Llama, Qwen, etc.)

## Quick start

### 1. Create the `huggingface-secret` (for gated models)

```bash
modal secret create huggingface-secret HF_TOKEN="hf_your_token_here"
```

### 2. Deploy

Configuration is done via **local environment variables** at deploy time. These control the GPU type, model, and other settings that Modal needs when building the deployment:

```bash
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct" \
MODEL_NAME="llama-3.1-8b" \
GPU_TYPE="H100" \
MODAL_AUTH_TOKEN="your-secret-token-here" \
modal deploy serve.py
```

| Variable | Required | Description |
|----------|----------|-------------|
| `MODEL_ID` | Yes | HuggingFace model ID (e.g. `meta-llama/Llama-3.1-8B-Instruct`) or path to a merged model on the volume (e.g. `/model/merged`) |
| `MODEL_NAME` | No | Name exposed via `/v1/models`. Defaults to `MODEL_ID` |
| `GPU_TYPE` | No | GPU type. Default `H100`. Options: `T4`, `A10G`, `A100`, `H100`, `H200` |
| `GPU_COUNT` | No | Number of GPUs for tensor parallelism. Default `1` |
| `SCALEDOWN` | No | Minutes of idle time before scaling to zero. Default `5` |
| `FAST_BOOT` | No | `true` (default) skips torch compile for faster cold starts. Set `false` for better throughput on long-running deployments |
| `MODAL_AUTH_TOKEN` | No | Bearer token for API authentication. Passed to vLLM's `--api-key`. If unset, the API is open |

Modal prints your endpoint URL:
```
https://<your-workspace>--llm-server-serve.modal.run
```

### 3. Test

Run the built-in smoke test (same env vars required):
```bash
MODEL_ID="meta-llama/Llama-3.1-8B-Instruct" \
MODEL_NAME="llama-3.1-8b" \
modal run serve.py
```

Or test manually:
```bash
curl https://<your-workspace>--llm-server-serve.modal.run/v1/chat/completions \
    -H "Authorization: Bearer your-secret-token-here" \
    -H "Content-Type: application/json" \
    -d '{"model": "llama-3.1-8b", "messages": [{"role": "user", "content": "hello"}]}'
```

Interactive API docs are available at `/docs` on your endpoint URL.

## Using a LoRA adapter

If you have a fine-tuned LoRA adapter, merge it into the base model first:

1. Upload the adapter to a Modal volume:
   ```bash
   modal volume put model-store ./my-adapter /my-adapter
   ```

2. Merge it (runs on a GPU in the cloud):
   ```bash
   MODEL_ID="huihui-ai/Qwen2.5-72B-Instruct-abliterated" \
   GPU_TYPE="H200" GPU_COUNT=2 \
   modal run serve.py::merge_adapter --adapter-path /model/my-adapter
   ```

3. Redeploy pointing at the merged model:
   ```bash
   MODEL_ID="/model/merged" \
   MODEL_NAME="my-fine-tune" \
   GPU_TYPE="H200" GPU_COUNT=2 \
   modal deploy serve.py
   ```

## Adding to Cogitae

Once deployed, add the Modal endpoint as a custom AI provider in Cogitae:

1. Open **Cogitae > Preferences > AI**
2. Click **Add AI Provider**
3. Set **Provider** to **Custom**
4. Fill in:
   - **Name**: whatever you like (e.g. "My Llama 3.1")
   - **Host**: your Modal endpoint URL (e.g. `https://your-workspace--llm-server-serve.modal.run`) — no trailing slash
   - **API Key**: the `MODAL_AUTH_TOKEN` value (leave blank if you didn't set one)
   - **Model**: the `MODEL_NAME` value (Cogitae will also auto-detect it from `/v1/models`)
5. Optionally fill in the **Custom Scoring** section (intelligence score, cost per million tokens, context window, speed) to help Cogitae's model selection rank your model appropriately.

### Using with Caesar sub-agents

You can route Cogitae's Caesar sub-agents to your Modal-hosted model by name. For example, if you set `MODEL_NAME="my-fine-tune"`, you can spawn a Caesar agent with `model: "my-fine-tune"` and it will route to your Modal endpoint. This is how the Enik blog pipeline uses a fine-tuned 72B model for voice-matched writing while other pipeline stages use general-purpose models.

## GPU sizing guide

| Model size | Quantization | Suggested GPU |
|------------|-------------|---------------|
| 7-8B | FP16/BF16 | `T4` or `A10G` |
| 7-8B | FP8 | `T4` or `A10G` |
| 13-14B | FP16/BF16 | `A10G` or `A100` |
| 30-35B | FP16/BF16 | `A100` or `H100` |
| 70-72B | FP8 | `H100:2` or `H200` |
| 70-72B | FP16/BF16 | `H100:2` or `H200:2` |

## Costs

Modal bills per-second of GPU time. The server scales to zero after the configured `SCALEDOWN` period (default 5 minutes). You pay nothing when idle. See [Modal pricing](https://modal.com/pricing) for current GPU rates.
