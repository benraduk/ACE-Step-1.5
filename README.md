# ACE-Step API Runtime

This fork is trimmed for ACE-Step inference behind a native async API. The
Gradio UI is kept for local Windows/CUDA validation, while the CUDA container
removes UI and training source during image build.

## Runtime

Use the API server entrypoint:

```bash
acestep-api
```

Or run the CUDA container:

```bash
docker build -f Dockerfile.cuda -t acestep-api-cuda .
docker run --gpus all --rm -p 8001:8001 \
  -v /srv/acestep/checkpoints:/models/acestep \
  -v /srv/acestep/tmp:/tmp/acestep \
  -v /srv/acestep/storage:/storage/acestep \
  acestep-api-cuda
```

## Local Gradio Validation

Use Gradio when you want to test generation locally before exercising the API:

```bash
acestep --port 7861
```

Open `http://127.0.0.1:7861`. Use a different port if another local UI is
already running.

If Simple mode appears stuck at the prompt expansion step, lower the local 5Hz
LM planner budget:

```env
ACESTEP_UNDERSTAND_MAX_TOKENS=800
```

The production API profile exposes:

- `GET /health`
- `GET /v1/stats`
- `GET /v1/models`
- `GET /v1/model_inventory`
- `POST /v1/init`
- `POST /v1/reinitialize`
- `GET /v1/audio`
- `POST /release_task`
- `POST /query_result`

## Key Environment Variables

```env
ACESTEP_API_PROFILE=platform
ACESTEP_DEVICE=cuda
ACESTEP_CHECKPOINTS_DIR=/models/acestep
ACESTEP_TMPDIR=/tmp/acestep
ACESTEP_STORAGE_BACKEND=local
ACESTEP_STORAGE_DIR=/storage/acestep
```

Optional Gemini sample planning:

```env
ACESTEP_SAMPLE_PLANNER=gemini
ACESTEP_GEMINI_API_KEY=your-key
ACESTEP_GEMINI_MODEL=gemini-3-flash
```

## Smoke Tests

```bash
python scripts/smoke_api_runtime.py --expect-cuda --check-routes
```
