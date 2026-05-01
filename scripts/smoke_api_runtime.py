"""Smoke checks for ACE-Step inference API runtime environments.

Examples:
    python scripts/smoke_api_runtime.py --expect-cuda --check-routes
    python scripts/smoke_api_runtime.py --server-url http://127.0.0.1:8001
    python scripts/smoke_api_runtime.py --server-url http://127.0.0.1:8001 --submit-prompt "short instrumental metal riff"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from urllib import request


def main() -> int:
    """Run runtime smoke checks."""

    parser = argparse.ArgumentParser(description="Smoke-test ACE-Step API runtime")
    parser.add_argument("--expect-cuda", action="store_true", help="Fail if torch CUDA is unavailable")
    parser.add_argument("--check-routes", action="store_true", help="Import API app and verify platform routes")
    parser.add_argument("--server-url", default="", help="Running API server base URL")
    parser.add_argument("--submit-prompt", default="", help="Optional prompt for live submit/poll test")
    parser.add_argument("--timeout", type=float, default=900.0, help="Live job timeout seconds")
    args = parser.parse_args()

    _check_torch(args.expect_cuda)
    if args.check_routes:
        _check_platform_routes()
    if args.server_url:
        _check_server(args.server_url.rstrip("/"), args.submit_prompt, args.timeout)
    print("smoke_api_runtime: ok")
    return 0


def _check_torch(expect_cuda: bool) -> None:
    """Verify torch import and optional CUDA availability."""

    import torch

    cuda_available = torch.cuda.is_available()
    print(f"torch={torch.__version__} cuda_available={cuda_available} cuda={torch.version.cuda}")
    if expect_cuda and not cuda_available:
        raise RuntimeError("Expected CUDA to be available, but torch.cuda.is_available() is false")


def _check_platform_routes() -> None:
    """Verify platform profile route exposure without starting a server."""

    os.environ["ACESTEP_API_PROFILE"] = "platform"
    from acestep.api_server import create_app

    app = create_app()
    routes = {route.path for route in app.routes}
    required = {"/health", "/v1/stats", "/v1/models", "/v1/init", "/v1/audio", "/release_task", "/query_result"}
    forbidden = {"/v1/chat/completions", "/v1/lora/status"}
    missing = sorted(required - routes)
    present_forbidden = sorted(forbidden & routes)
    if missing:
        raise RuntimeError(f"Missing platform routes: {missing}")
    if present_forbidden:
        raise RuntimeError(f"Unexpected non-platform routes: {present_forbidden}")
    print(f"platform_routes={sorted(required)}")


def _check_server(server_url: str, submit_prompt: str, timeout: float) -> None:
    """Verify a running server health endpoint and optional live generation."""

    health = _json_request("GET", f"{server_url}/health")
    print(f"health={health}")
    if not submit_prompt:
        return

    release = _json_request(
        "POST",
        f"{server_url}/release_task",
        {
            "prompt": submit_prompt,
            "lyrics": "[Instrumental]",
            "audio_duration": 10,
            "infer_method": "ode",
            "inference_steps": 8,
            "audio_format": "mp3",
        },
    )
    task_id = release.get("data", {}).get("task_id")
    if not task_id:
        raise RuntimeError(f"release_task did not return task_id: {release}")

    deadline = time.time() + timeout
    while time.time() < deadline:
        query = _json_request("POST", f"{server_url}/query_result", {"task_id_list": json.dumps([task_id])})
        item = (query.get("data") or [{}])[0]
        status = item.get("status")
        print(f"task_id={task_id} status={status} progress={item.get('progress')}")
        if status in {"succeeded", 2}:
            audio_paths = item.get("audio_paths") or []
            if not audio_paths:
                raise RuntimeError(f"Job succeeded without audio paths: {item}")
            return
        if status in {"failed", 3}:
            raise RuntimeError(f"Job failed: {item}")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for task {task_id}")


def _json_request(method: str, url: str, payload: dict | None = None) -> dict:
    """Send an HTTP request and decode a JSON response."""

    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    sys.exit(main())
