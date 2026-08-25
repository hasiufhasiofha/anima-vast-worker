#!/usr/bin/env python3
"""
Worker that serves Anima image generation through ComfyUI on a vast.ai instance.

The worker starts ComfyUI on a port that is only reachable from inside the container and exposes
a small HTTP API of its own:

    GET    /health      status of the worker, used to tell when it is ready for work
    POST   /jobs        start generating an image for the posted ComfyUI workflow
    GET    /jobs/<id>   the PNG of a job once it is done, 202 while it is still running
    DELETE /jobs/<id>   forget a job, taking it off the ComfyUI queue if it has not started
    POST   /generate    generate an image within one request, for trying things out by hand
    POST   /destroy     destroy this instance right away

Every endpoint requires the token from the `WORKER_TOKEN` environment variable to be passed as
`Authorization: Bearer <token>`, since the worker port is reachable from the whole internet.

Generating an image is split into starting a job and picking up its result because a request that
waits for the image stays completely silent for as long as the generation takes, and a connection
that carries no data for minutes gets closed by NAT gateways, firewalls and port forwarders on
the way between the client and the instance. The client then sees the connection go away without
a response, and the image is lost even though the GPU did all the work. Every request of the job
API is answered right away instead, so nothing on the way has a reason to interfere, and a lost
connection only costs a retry: starting a job is idempotent in its `request_id`, and a result can
be picked up until `RESULT_TTL_SECONDS` after it became ready.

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
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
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

# How long the result of a job is kept for the client to pick up. This is what makes a connection
# that dies while the image is being handed over harmless, so it has to be comfortably longer
# than the client needs to notice the failure and retry.
RESULT_TTL_SECONDS = float(os.environ.get("RESULT_TTL_SECONDS", "600"))

# Upper bound on how many jobs are kept, so that a client that starts jobs without ever picking
# them up cannot fill the memory of the instance
MAX_NUM_JOBS = int(os.environ.get("MAX_NUM_JOBS", "64"))

# How long a single read or write on a client connection may take before it is given up on, which
# keeps connections that died without a notice from leaking a thread each. All requests are
# answered right away, so this never cuts a generation short.
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "120"))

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


def submit_workflow(workflow: dict[str, Any]) -> str:
    """Put a workflow on the ComfyUI queue and return the id it got."""
    response = comfy_post(
        "/prompt",
        {
            "prompt": workflow,
            "client_id": uuid.uuid4().hex,
            # ComfyUI only stores the workflow in the PNG metadata if it is passed like this,
            # which is what makes the generation parameters readable from the image later on
            "extra_data": {"extra_pnginfo": {"workflow": workflow}},
        },
    )

    prompt_id = response.get("prompt_id")
    if not prompt_id or not isinstance(prompt_id, str):
        raise BadRequestError(f"comfyui rejected the workflow: {response}")
    return prompt_id


def wait_for_image(prompt_id: str, timeout: float) -> bytes:
    """Wait until ComfyUI is done with a workflow and return the PNG of the image it made."""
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


def cancel_workflow(prompt_id: str) -> None:
    """Take a workflow off the ComfyUI queue, which does nothing once it is being worked on."""
    try:
        _ = comfy_post("/queue", {"delete": [prompt_id]}, timeout=10.0)
    except Exception:
        logger.exception("taking workflow %s off the queue failed", prompt_id)


def generate(workflow: dict[str, Any], timeout: float) -> bytes:
    """Run a workflow through ComfyUI and return the PNG of the image it generated."""
    return wait_for_image(submit_workflow(workflow), timeout)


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


class Job:
    """One image that is being generated, or that is done and waiting to be picked up."""

    def __init__(self, job_id: str, request_id: str, workflow: dict[str, Any], timeout: float):
        self.job_id = job_id
        self.request_id = request_id
        self.workflow = workflow
        self.timeout = timeout
        self.started_at = time.monotonic()
        self.finished_at: float | None = None
        self.prompt_id: str | None = None
        self.image: bytes | None = None
        self.error: str | None = None
        self.bad_request = False
        self.num_pickups = 0
        self.done = threading.Event()

    def state_name(self) -> str:
        if not self.done.is_set():
            return "running"
        return "failed" if self.image is None else "done"

    def status(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "state": self.state_name(),
            "running_seconds": round((self.finished_at or time.monotonic()) - self.started_at, 1),
        }


class JobRegistry:
    """The jobs of this worker, kept until they are picked up or expire."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.job_ids_by_request_id: dict[str, str] = {}

    def submit(self, request_id: str, workflow: dict[str, Any], timeout: float) -> tuple[Job, bool]:
        """
        Start a job, or return the one that this request id already started.

        Being idempotent in the request id is what makes retrying safe for the client: a request
        that got lost on the way back does not turn into a second generation on the GPU.
        """
        with self.lock:
            job_id = self.job_ids_by_request_id.get(request_id)
            if job_id is not None and job_id in self.jobs:
                return self.jobs[job_id], False

            if len(self.jobs) >= MAX_NUM_JOBS:
                raise RuntimeError(f"already keeping {len(self.jobs)} jobs")

            job = Job(uuid.uuid4().hex, request_id, workflow, timeout)
            self.jobs[job.job_id] = job
            self.job_ids_by_request_id[request_id] = job.job_id

        threading.Thread(target=run_job, args=(job,), daemon=True).start()
        return job, True

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def forget(self, job_id: str) -> Job | None:
        with self.lock:
            job = self.jobs.pop(job_id, None)
            if job is not None and self.job_ids_by_request_id.get(job.request_id) == job_id:
                del self.job_ids_by_request_id[job.request_id]
            return job

    def expired(self) -> list[Job]:
        """Return the jobs whose result nobody picked up in time."""
        now = time.monotonic()
        with self.lock:
            return [
                job
                for job in self.jobs.values()
                if job.finished_at is not None and now - job.finished_at > RESULT_TTL_SECONDS
            ]


jobs = JobRegistry()


def run_job(job: Job) -> None:
    """Generate the image of a job, keeping the result for the client to pick up."""
    state.start_job()
    failed = True
    try:
        job.prompt_id = submit_workflow(job.workflow)
        image = wait_for_image(job.prompt_id, job.timeout)
        failed = False
        job.image = image
        logger.info(
            "job %s generated a %.2f MB image in %.1f seconds",
            job.job_id,
            len(image) / 1e6,
            time.monotonic() - job.started_at,
        )
    except BadRequestError as error:
        job.bad_request = True
        job.error = str(error)
        logger.warning("job %s was rejected: %s", job.job_id, error)
    except Exception as error:
        job.error = f"{type(error).__name__}: {error}"
        logger.exception("job %s failed", job.job_id)
    finally:
        job.finished_at = time.monotonic()
        job.done.set()
        state.finish_job(failed=failed)


def drop_job(job: Job, reason: str) -> None:
    """Forget a job, taking its workflow off the ComfyUI queue if it has not started yet."""
    _ = jobs.forget(job.job_id)
    if not job.done.is_set():
        logger.info("dropping running job %s: %s", job.job_id, reason)
        if job.prompt_id is not None:
            cancel_workflow(job.prompt_id)
    # The thread of a running job carries on until ComfyUI is done with it, but its result is not
    # kept anymore, and freeing an image that was already generated is what matters for memory
    job.image = None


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

        for job in jobs.expired():
            # Worth a warning: the client asked for an image, the GPU made it, and nobody came
            # back for it, which is what a broken connection between the two looks like from here
            logger.warning(
                "nobody picked up job %s within %.0f seconds (%s)",
                job.job_id,
                RESULT_TTL_SECONDS,
                job.state_name(),
            )
            drop_job(job, "result expired")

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

    # Every response is sent right away, so a read or write that does not finish within this time
    # belongs to a connection that is gone, and the thread handling it should not wait forever
    timeout = REQUEST_TIMEOUT_SECONDS

    def setup(self) -> None:
        super().setup()
        # Keeps the flow alive in the connection tracking of everything on the way to the client,
        # and notices a client that vanished instead of holding the connection open forever
        connection: socket.socket = self.connection
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        for option, value in (
            (getattr(socket, "TCP_KEEPIDLE", None), 30),
            (getattr(socket, "TCP_KEEPINTVL", None), 15),
            (getattr(socket, "TCP_KEEPCNT", None), 4),
        ):
            if option is not None:
                connection.setsockopt(socket.IPPROTO_TCP, option, value)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _authorized(self) -> bool:
        if not WORKER_TOKEN:
            return True
        header = self.headers.get("Authorization", "")
        token = header.removeprefix("Bearer ").strip()
        return hmac.compare_digest(token, WORKER_TOKEN)

    def _send(self, status: int, content_type: str, body: bytes, *, close: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if close:
            # The request body was not read, so this connection cannot carry another request
            self.send_header("Connection", "close")
        self.end_headers()
        _ = self.wfile.write(body)

    def _send_json(self, status: int, body: dict[str, Any], *, close: bool = False) -> None:
        self._send(status, "application/json", json.dumps(body).encode(), close=close)

    def _read_json_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
        except Exception as error:
            raise BadRequestError(f"invalid request: {error}") from error
        if not isinstance(body, dict):
            raise BadRequestError("invalid request: the body is not an object")
        return body

    def _path(self) -> str:
        return urllib.parse.urlsplit(self.path).path.rstrip("/")

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"}, close=True)
            return
        state.note_activity()

        path = self._path()
        if path == "/health":
            self._send_json(200, state.snapshot())
            return
        if path.startswith("/jobs/"):
            self._send_job_result(path.removeprefix("/jobs/"))
            return

        self._send_json(404, {"error": "not found"})

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"}, close=True)
            return
        state.note_activity()

        path = self._path()
        if not path.startswith("/jobs/"):
            self._send_json(404, {"error": "not found"})
            return

        job = jobs.get(path.removeprefix("/jobs/"))
        if job is not None:
            drop_job(job, "the client dropped it")
        self._send_json(200, {"dropped": job is not None})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"error": "unauthorized"}, close=True)
            return
        state.note_activity()

        path = self._path()
        if path == "/destroy":
            self._send_json(200, {"destroying": True})
            threading.Thread(
                target=destroy_instance, args=("client asked for it",), daemon=True
            ).start()
            return

        try:
            if path == "/jobs":
                self._start_job()
                return
            if path == "/generate":
                self._generate_in_one_request()
                return
        except BadRequestError as error:
            self._send_json(400, {"error": str(error)})
            return

        self._send_json(404, {"error": "not found"})

    def _start_job(self) -> None:
        body = self._read_json_body()
        workflow = body.get("workflow")
        if not isinstance(workflow, dict):
            raise BadRequestError("invalid request: no workflow")
        timeout = float(body.get("timeout") or GENERATION_TIMEOUT_SECONDS)
        request_id = str(body.get("request_id") or uuid.uuid4().hex)

        if not state.snapshot()["ready"]:
            self._send_json(503, {"error": "worker is not ready yet"})
            return

        try:
            job, started = jobs.submit(request_id, workflow, timeout)
        except RuntimeError as error:
            self._send_json(503, {"error": str(error)})
            return

        if not started:
            logger.info("request %s is already running as job %s", request_id, job.job_id)
        self._send_json(202, job.status())

    def _send_job_result(self, job_id: str) -> None:
        job = jobs.get(job_id)
        if job is None:
            # The client has to start the job again, which is why the result is kept long enough
            # for this to only happen when something really went missing
            self._send_json(404, {"error": "unknown job"})
            return

        if not job.done.is_set():
            self._send_json(202, job.status())
            return

        image = job.image
        if image is not None:
            job.num_pickups += 1
            if job.num_pickups > 1:
                logger.info("job %s is being picked up again", job.job_id)
            self._send(200, "image/png", image)
            return

        status = 400 if job.bad_request else 500
        self._send_json(status, {"error": job.error or "generation failed"})

    def _generate_in_one_request(self) -> None:
        """
        Generate an image and answer with it in the same request.

        This keeps a connection open for the whole generation, which is exactly what the job API
        avoids, so it is only meant for trying the worker out by hand.
        """
        body = self._read_json_body()
        workflow = body.get("workflow")
        if not isinstance(workflow, dict):
            raise BadRequestError("invalid request: no workflow")
        timeout = float(body.get("timeout") or GENERATION_TIMEOUT_SECONDS)

        if not state.snapshot()["ready"]:
            self._send_json(503, {"error": "worker is not ready yet"})
            return

        job, _started = jobs.submit(uuid.uuid4().hex, workflow, timeout)
        _ = job.done.wait(timeout + 60.0)
        try:
            image = job.image
            if image is not None:
                self._send(200, "image/png", image)
            elif job.bad_request:
                self._send_json(400, {"error": job.error or "the workflow was rejected"})
            else:
                self._send_json(500, {"error": job.error or "generation failed"})
        finally:
            drop_job(job, "handed over in one request")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    # A few clients starting jobs and polling for results at the same time should never find the
    # listen queue full, since that turns into connection errors on their side
    request_queue_size = 128

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Log what went wrong with a request without the noise of a traceback per broken pipe."""
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionError, TimeoutError)):
            # The client went away before its answer was written, which is only worth knowing
            # about because it means an image had to be picked up again
            logger.warning("the connection to %s broke: %r", client_address, error)
            return
        logger.exception("handling a request from %s failed", client_address)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if not WORKER_TOKEN:
        logger.warning("WORKER_TOKEN is not set, the worker API is open to everyone")

    threading.Thread(target=watchdog, daemon=True).start()

    process = start_comfy()
    threading.Thread(target=watch_comfy, args=(process,), daemon=True).start()

    # The API is up before ComfyUI is, so that the client can watch the startup through /health
    # instead of having its connections refused, and so that an instance whose worker had to be
    # restarted is never silently unreachable
    server = Server(("0.0.0.0", WORKER_PORT), Handler)  # noqa: S104
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("worker api is listening on port %s", WORKER_PORT)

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
    logger.info("worker is ready for work")

    # Everything runs in its own thread from here on: the api, the watchdog, and one thread per
    # job. The main thread only has to stay alive, and it must not exit while the watchdog is
    # still trying to destroy the instance, since that would take the daemon threads with it.
    _ = threading.Event().wait()


if __name__ == "__main__":
    main()
