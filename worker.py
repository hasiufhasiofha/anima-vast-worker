#!/usr/bin/env python3
"""
Worker that serves Anima image generation through ComfyUI on a vast.ai instance.

The worker starts ComfyUI on a port that is only reachable from inside the container and exposes
a small HTTP API of its own:

    GET  /health    status of the worker, used to tell when it is ready for work
    POST /generate  generate an image for the posted ComfyUI workflow, returns the PNG
    POST /destroy   destroy this instance right away

Every endpoint requires the token from the `WORKER_TOKEN` environment variable to be passed as
`Authorization: Bearer <token>`, since the worker port is reachable from the whole internet.

The worker destroys the instance it runs on when no work has arrived for a while, so that an
instance never keeps costing money after the client that rented it went away. Destroying is done
with the per-instance API key that vast.ai puts into `CONTAINER_API_KEY`, which only works from
inside the instance itself.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

logger = logging.getLogger("worker")

COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/opt/ComfyUI"))
OUTPUT_DIR = Path(os.environ.get("COMFY_OUTPUT_DIR", "/tmp/comfy-output"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
WORKER_PORT = int(os.environ.get("WORKER_PORT", "8288"))
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")

# No work for this long and the instance destroys itself. The client destroys instances it does
# not need anymore as well, this is the fallback for the client going away without doing so.
IDLE_TIMEOUT_SECONDS = float(os.environ.get("IDLE_TIMEOUT_SECONDS", "300"))

# Never let an instance live longer than this, whatever happens. 0 disables the limit.
MAX_LIFETIME_SECONDS = float(os.environ.get("MAX_LIFETIME_SECONDS", "0"))

# Destroy the instance if ComfyUI does not become usable within this time
STARTUP_TIMEOUT_SECONDS = float(os.environ.get("STARTUP_TIMEOUT_SECONDS", "900"))

GENERATION_TIMEOUT_SECONDS = float(os.environ.get("GENERATION_TIMEOUT_SECONDS", "900"))

WARMUP = os.environ.get("WARMUP", "1") == "1"

VAST_API_URL = os.environ.get("VAST_API_URL", "https://console.vast.ai/api/v0")
CONTAINER_ID = os.environ.get("CONTAINER_ID", "")
CONTAINER_API_KEY = os.environ.get("CONTAINER_API_KEY", "")

_COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"


class State:
    """Everything the worker keeps track of while it runs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.started_at = time.monotonic()
        self.last_activity = time.monotonic()
        self.ready = False
        self.active_jobs = 0
        self.num_generated = 0
        self.num_failed = 0
        self.destroying = False

    def note_activity(self) -> None:
        with self.lock:
            self.last_activity = time.monotonic()

    def start_job(self) -> None:
        with self.lock:
            self.active_jobs += 1
            self.last_activity = time.monotonic()

    def finish_job(self, *, failed: bool) -> None:
        with self.lock:
            self.active_jobs -= 1
            self.last_activity = time.monotonic()
            if failed:
                self.num_failed += 1
            else:
                self.num_generated += 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            return {
                "ready": self.ready,
                "active_jobs": self.active_jobs,
                "num_generated": self.num_generated,
                "num_failed": self.num_failed,
                "idle_seconds": round(now - self.last_activity, 1),
                "uptime_seconds": round(now - self.started_at, 1),
                "idle_timeout_seconds": IDLE_TIMEOUT_SECONDS,
                "instance_id": CONTAINER_ID,
                "destroying": self.destroying,
            }


state = State()


class BadRequestError(Exception):
    """Raised for a request that cannot be fulfilled and should not be retried."""


def destroy_instance(reason: str) -> None:
    """Destroy the instance this worker runs on, retrying until it works."""
    with state.lock:
        if state.destroying:
            return
        state.destroying = True

    logger.warning("destroying this instance: %s", reason)

    if not CONTAINER_ID or not CONTAINER_API_KEY:
        logger.error("cannot destroy instance: CONTAINER_ID or CONTAINER_API_KEY is missing")
        return

    request = urllib.request.Request(
        f"{VAST_API_URL}/instances/{CONTAINER_ID}/",
        data=b"{}",
        method="DELETE",
        headers={
            "Authorization": f"Bearer {CONTAINER_API_KEY}",
            "Content-Type": "application/json",
        },
    )

    delay = 5.0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read())
            if body.get("success"):
                logger.warning("instance destruction requested successfully")
                return
            logger.error("instance destruction failed: %s", body)
        except Exception:
            logger.exception("instance destruction failed")

        time.sleep(delay)
        delay = min(2 * delay, 60.0)


def comfy_post(path: str, body: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    request = urllib.request.Request(
        _COMFY_URL + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        # ComfyUI answers with 400 for a workflow it cannot run, which says nothing about the
        # instance being usable, so the client must not treat it as a failed instance
        detail = error.read().decode(errors="replace")[:2000]
        if error.code == 400:
            raise BadRequestError(f"comfyui rejected the request: {detail}") from error
        raise RuntimeError(f"comfyui answered with {error.code}: {detail}") from error


def comfy_get(path: str, timeout: float = 60.0) -> bytes:
    with urllib.request.urlopen(_COMFY_URL + path, timeout=timeout) as response:
        return bytes(response.read())


def start_comfy() -> subprocess.Popen[bytes]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(COMFY_PORT),
        "--output-directory",
        str(OUTPUT_DIR),
        "--disable-auto-launch",
        "--disable-all-custom-nodes",
    ]
    logger.info("starting comfyui: %s", " ".join(command))
    return subprocess.Popen(command, cwd=COMFY_DIR)


def wait_for_comfy(process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"comfyui exited with code {process.returncode}")
        try:
            _ = comfy_get("/system_stats", timeout=5.0)
            logger.info("comfyui is up")
            return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("comfyui did not come up in time")


def generate(workflow: dict[str, Any], timeout: float) -> bytes:
    """Run a workflow through ComfyUI and return the PNG of the image it generated."""
    prompt_id_response = comfy_post(
        "/prompt",
        {
            "prompt": workflow,
            "client_id": uuid.uuid4().hex,
            # ComfyUI only stores the workflow in the PNG metadata if it is passed like this,
            # which is what makes the generation parameters readable from the image later on
            "extra_data": {"extra_pnginfo": {"workflow": workflow}},
        },
    )

    prompt_id = prompt_id_response.get("prompt_id")
    if not prompt_id:
        raise BadRequestError(f"comfyui rejected the workflow: {prompt_id_response}")

    deadline = time.monotonic() + timeout
    delay = 0.25
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError(f"generation did not finish within {timeout} seconds")

        history = json.loads(comfy_get(f"/history/{prompt_id}"))
        entry = history.get(prompt_id)
        if entry is not None:
            status = entry.get("status", {})
            if status.get("status_str") == "error" or status.get("completed") is False:
                raise RuntimeError(f"generation failed: {json.dumps(status)[:2000]}")
            if status.get("completed"):
                return read_output_image(entry)

        time.sleep(delay)
        delay = min(1.25 * delay, 2.0)


def read_output_image(history_entry: dict[str, Any]) -> bytes:
    images = [
        image
        for node_output in history_entry.get("outputs", {}).values()
        for image in node_output.get("images", [])
        if image.get("type") == "output"
    ]
    if not images:
        raise RuntimeError("generation produced no image")

    image = images[0]
    path = OUTPUT_DIR / image.get("subfolder", "") / image["filename"]
    try:
        data = path.read_bytes()
    except OSError:
        data = comfy_get(
            f"/view?filename={image['filename']}&subfolder={image.get('subfolder', '')}"
            f"&type={image['type']}"
        )

    # Nothing needs the image on the instance after it has been handed over
    for other_image in images:
        (OUTPUT_DIR / other_image.get("subfolder", "") / other_image["filename"]).unlink(
            missing_ok=True
        )

    return data


_WARMUP_WORKFLOW: dict[str, Any] = {
    "1": {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"},
    },
    "2": {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": "qwen_3_06b_base.safetensors",
            "type": "stable_diffusion",
            "device": "default",
        },
    },
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "warmup"}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
    "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 256, "height": 256, "batch_size": 1}},
    "8": {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["7", 0],
            "seed": 1,
            "steps": 1,
            "cfg": 4.0,
            "sampler_name": "er_sde",
            "scheduler": "simple",
            "denoise": 1.0,
        },
    },
    "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "warmup"}},
}


def warmup() -> None:
    """Generate a tiny image, so that the models are loaded before the first real request."""
    started_at = time.monotonic()
    _ = generate(copy.deepcopy(_WARMUP_WORKFLOW), timeout=STARTUP_TIMEOUT_SECONDS)
    logger.info("warmup generation took %.1f seconds", time.monotonic() - started_at)


def watchdog() -> None:
    while True:
        time.sleep(5.0)
        snapshot = state.snapshot()

        if MAX_LIFETIME_SECONDS and snapshot["uptime_seconds"] > MAX_LIFETIME_SECONDS:
            destroy_instance(f"maximum lifetime of {MAX_LIFETIME_SECONDS} seconds reached")
            return

        if not snapshot["ready"]:
            if snapshot["uptime_seconds"] > STARTUP_TIMEOUT_SECONDS:
                destroy_instance("comfyui did not become ready in time")
                return
            continue

        if (
            IDLE_TIMEOUT_SECONDS
            and snapshot["active_jobs"] == 0
            and snapshot["idle_seconds"] > IDLE_TIMEOUT_SECONDS
        ):
            destroy_instance(f"no work for {snapshot['idle_seconds']} seconds")
            return


def watch_comfy(process: subprocess.Popen[bytes]) -> None:
    return_code = process.wait()
    destroy_instance(f"comfyui exited with code {return_code}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "anima-vast-worker"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _authorized(self) -> bool:
        if not WORKER_TOKEN:
            return True
        header = self.headers.get("Authorization", "")
        token = header.removeprefix("Bearer ").strip()
        return hmac.compare_digest(token, WORKER_TOKEN)

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        _ = self.wfile.write(body)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        self._send(status, "application/json", json.dumps(body).encode())

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        if self.path.startswith("/health"):
            state.note_activity()
            self._send_json(200, state.snapshot())
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"})
            return

        if self.path.startswith("/destroy"):
            self._send_json(200, {"destroying": True})
            threading.Thread(
                target=destroy_instance, args=("client asked for it",), daemon=True
            ).start()
            return

        if not self.path.startswith("/generate"):
            self._send_json(404, {"error": "not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            request_body = json.loads(self.rfile.read(length))
            workflow = request_body["workflow"]
            timeout = float(request_body.get("timeout", GENERATION_TIMEOUT_SECONDS))
        except Exception as error:
            self._send_json(400, {"error": f"invalid request: {error}"})
            return

        if not state.snapshot()["ready"]:
            self._send_json(503, {"error": "worker is not ready yet"})
            return

        state.start_job()
        failed = True
        try:
            started_at = time.monotonic()
            image = generate(workflow, timeout)
            failed = False
            logger.info(
                "generated a %.2f MB image in %.1f seconds",
                len(image) / 1e6,
                time.monotonic() - started_at,
            )
        except BadRequestError as error:
            self._send_json(400, {"error": str(error)})
            return
        except Exception as error:
            logger.exception("generation failed")
            self._send_json(500, {"error": f"{type(error).__name__}: {error}"})
            return
        finally:
            state.finish_job(failed=failed)

        self._send(200, "image/png", image)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if not WORKER_TOKEN:
        logger.warning("WORKER_TOKEN is not set, the worker API is open to everyone")

    threading.Thread(target=watchdog, daemon=True).start()

    process = start_comfy()
    threading.Thread(target=watch_comfy, args=(process,), daemon=True).start()

    try:
        wait_for_comfy(process)
        if WARMUP:
            warmup()
    except Exception:
        logger.exception("comfyui failed to start up")
        destroy_instance("comfyui failed to start up")
        raise

    with state.lock:
        state.ready = True
        state.last_activity = time.monotonic()

    server = ThreadingHTTPServer(("0.0.0.0", WORKER_PORT), Handler)  # noqa: S104
    server.daemon_threads = True
    logger.info("worker is ready and listening on port %s", WORKER_PORT)
    server.serve_forever()


if __name__ == "__main__":
    main()
