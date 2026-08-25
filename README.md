# anima-vast-worker

Image generation worker for [vast.ai](https://vast.ai) on-demand instances, running the
[Anima](https://huggingface.co/circlestone-labs/Anima) model in ComfyUI.

The models are baked into the image, so an instance is ready to generate right after the image
has been downloaded. vast.ai charges only storage while an instance is downloading its image, so
nothing is paid for the GPU until it can actually be used.

- `models/diffusion_models/anima-base-v1.0.safetensors`
- `models/text_encoders/qwen_3_06b_base.safetensors`
- `models/vae/qwen_image_vae.safetensors`

The image is built by GitHub Actions and published as
`ghcr.io/hasiufhasiofha/anima-vast-worker:latest`. It contains ComfyUI 0.33.1 with pytorch built
for CUDA 13, which ComfyUI wants for its optimized kernels, so instances have to run on a
machine with a driver that supports CUDA 13 (`cuda_max_good >= 13.0` when searching offers).

## API

ComfyUI itself only listens on localhost. The worker exposes its own API on port `8288`, with
every request authenticated by `Authorization: Bearer $WORKER_TOKEN`:

| Endpoint            | Description                                                          |
| ------------------- | -------------------------------------------------------------------- |
| `GET /health`       | Worker status, `ready` turns true once ComfyUI is warmed up           |
| `POST /jobs`        | `{"request_id": ..., "workflow": {...}, "timeout": ...}` in, `202` and `{"job_id": ...}` out |
| `GET /jobs/<id>`    | `200` and the PNG once the job is done, `202` while it still runs, `400`/`500` and `{"error": ...}` if it failed, `404` if the job is unknown |
| `DELETE /jobs/<id>` | Forget a job, taking it off the ComfyUI queue if it has not started   |
| `POST /generate`    | `{"workflow": {...}}` in, the generated PNG out, for trying things by hand |
| `POST /destroy`     | Destroy this instance right away                                     |

The workflow is passed to ComfyUI as `extra_data.extra_pnginfo.workflow`, so the generation
parameters end up in the metadata of the returned PNG.

### Why generating is split into two requests

A request that waits for its image sends nothing for as long as the generation takes, and a
connection that carries no data for minutes is closed by the NAT gateways, firewalls and port
forwarders between a client and a rented machine. The client then sees the connection go away
without a response — `httpx.RemoteProtocolError: Server disconnected without sending a response`,
or a reset, or a read timeout, depending on which device gave up and how — while the GPU finishes
an image that nobody can pick up anymore. Retrying makes it worse, because the abandoned
generation keeps the GPU busy and the queue grows.

So `POST /jobs` and `GET /jobs/<id>` both answer within moments, and nothing on the way has a
reason to interfere. A connection that breaks anyway costs one more request:

- `POST /jobs` is idempotent in its `request_id`: the same id never starts a second generation,
  it returns the job that is already running,
- a finished result can be picked up as often as needed until `RESULT_TTL_SECONDS` after it became
  ready, so an answer that is lost on the way back does not lose the image,
- `DELETE /jobs/<id>` frees a result as soon as the client has it, and takes a workflow that has
  not started yet off the ComfyUI queue.

The worker also enables TCP keepalive on every connection, so that the connection tracking of
devices on the way does not forget an idle flow, and it answers `/health` from the moment it
starts instead of only once ComfyUI is warmed up, so that a client can tell a worker that is
starting up apart from one that cannot be reached.

## Self-destruction

The worker destroys the instance it runs on when

- no request has arrived for `IDLE_TIMEOUT_SECONDS` (default 300),
- ComfyUI does not become ready within `STARTUP_TIMEOUT_SECONDS` (default 900),
- ComfyUI exits,
- `MAX_LIFETIME_SECONDS` is set and reached.

It uses the per-instance API key that vast.ai provides as `CONTAINER_API_KEY`, which only works
from inside the instance. This way an instance never keeps costing money after the client that
rented it has gone away, even if the client cannot destroy it anymore.

## Environment variables

| Variable                    | Default            | Description                            |
| --------------------------- | ------------------ | -------------------------------------- |
| `WORKER_TOKEN`              | -                  | Bearer token required for every request |
| `WORKER_PORT`               | `8288`             | Port the worker API listens on          |
| `IDLE_TIMEOUT_SECONDS`      | `300`              | Self-destruct after this much idle time, 0 disables |
| `MAX_LIFETIME_SECONDS`      | `0`                | Self-destruct after this much uptime, 0 disables |
| `STARTUP_TIMEOUT_SECONDS`   | `900`              | Self-destruct if ComfyUI is not ready by then |
| `GENERATION_TIMEOUT_SECONDS`| `900`              | Time a single generation may take       |
| `RESULT_TTL_SECONDS`        | `600`              | How long a finished image waits to be picked up |
| `MAX_NUM_JOBS`              | `64`               | How many jobs are kept at most, `503` beyond that |
| `REQUEST_TIMEOUT_SECONDS`   | `120`              | Timeout of a single read or write on a client connection |
| `WARMUP`                    | `1`                | Generate a tiny image before reporting ready |

## Running an instance

```
vastai create instance <offer id> \
  --image ghcr.io/hasiufhasiofha/anima-vast-worker:latest \
  --disk 40 --runtype args \
  --env '-p 8288:8288 -e WORKER_TOKEN=<token> -e IDLE_TIMEOUT_SECONDS=300'
```

Downloading the image takes about 8 minutes on a well connected machine, which vast.ai only
charges the disk of the instance for, and the worker is ready about 40 seconds after that.
An image of 1536x1536 pixels with 30 steps takes about 19 seconds on an RTX 5090 and about
28 seconds on an RTX 4090.

The client side of this lives in the `img` repository, in `img/generate/image/vast`.
