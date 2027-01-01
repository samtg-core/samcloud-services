"""
Model Service - FastAPI server

Unified management for all model backends (Ollama + llama-server) on slice-test.
Handles SAMcloud resource leasing, model lifecycle, and health reporting.

Endpoints:
  GET  /health              - Health check
  GET  /status              - Full status (all backends, models, leases, resources)
  GET  /models              - List all managed + available models
  POST /models/load         - Load a model (Ollama or llama-server)
  POST /models/unload       - Unload a model (releases lease)
  POST /v1/chat/completions - OpenAI-compatible chat (routes to correct backend)
  POST /v1/completions      - OpenAI-compatible completion
  POST /v1/audio/transcriptions - OpenAI-compatible speech to text

Backends: Ollama (MLX), llama-server (llama.cpp), mlx-vlm (vision),
mlx-whisper (speech to text), and the exo pool. The first four are owned by
this gateway, which loads and unloads them against a byte-metered lease on
gpu-0. The pool is not: it is placed out of band, spans two machines, serves
one request at a time, and is held with an **exclusive** lease taken around
each generation and released after. Ask for it by tier (`model: "think"`), not
by model name.

The chat and the audio name spaces are separate and neither reaches the other:
a transcription model has no chat route and a chat model cannot transcribe, so
each endpoint refuses what the other serves rather than routing by substring
into a backend that cannot answer.
"""

import asyncio
import os
import sys
import json
import tempfile
import time
import hashlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from starlette.middleware.base import BaseHTTPMiddleware
from typing import Optional

from . import inference_bindings
from . import capacity
from . import config
from . import prompt_size
from .inference_arbiter import CapacityDeferred
from .reasoning_request import reasoning_request_error, ollama_think
from .manager import (
    backend_serves,
    backend_is_exclusive,
    ModelManager, Backend, VLM_PORT, VLM_MODELS, hf_model_installed,
    match_vlm_model, match_gguf_model, match_exo_tier,
    WHISPER_MODELS, WHISPER_ALIASES, WHISPER_DEFAULT, match_whisper_model,
    match_embed_model, EMBED_MODELS, EMBED_DEFAULT, EMBED_MAX_BATCH,
)
from .manager import TranscriberBusy, EmbedBusy
from .exo_client import ExoUnavailable, ExoRequestFailed, ExoStalled
from .ollama_client import OllamaStalled, OllamaRequestTimeout, OllamaRefused, OllamaBackendError
from .samcloud import SamcloudClient
from .ollama_client import OllamaClient
from .llama_client import LlamaServerClient
from .whisper_client import WhisperUnavailable, WhisperFailed
from .embed_client import EmbedUnavailable, EmbedFailed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("model-service")

SC_TOKEN = config.SC_TOKEN
SERVICE_PORT = config.SERVICE_PORT
SC_VERIFY_URL = config.SC_VERIFY_URL
SC_REQUIRED_SCOPE = config.SC_REQUIRED_SCOPE
SC_ALLOWED_SERVICES = config.SC_ALLOWED_SERVICES
AUTH_CACHE_TTL = config.AUTH_CACHE_TTL
AUTH_ENABLED = config.AUTH_ENABLED

# Paths that don't require auth
# /warm is exempt for the reason /service-docs is: it exists so another
# provider, in another environment, can decide whether to route here without
# first holding a credential for this box. It discloses model names and a
# memory figure and takes no action.
AUTH_EXEMPT_PATHS = {"/health", "/service-docs", "/warm"}


async def _held_async(model_name: str, gen):
    """Hold `in_flight` across an async generator's whole life (#907).

    Wrapped at the iterator rather than inside the generator body. Two reasons,
    and the second is why this exists as a function instead of a `with`:

    - **Scope.** The handler returns the instant `StreamingResponse` is
      constructed, before the prefill has begun, so a claim scoped to the
      handler would be released before the work started. Iteration is the thing
      the claim has to span.
    - **Blast radius.** The generator bodies are long try/except blocks that
      emit the two failure frames #43 added. Adding a `with` means re-indenting
      them, and re-indenting code to attach a lifetime is how a 2-space body
      gets committed — valid Python and a trap for the next editor.

    `ModelManager.serving()` carries the reasoning and the measurement.
    """
    with mgr.serving(model_name):
        async for item in gen:
            yield item


def _held_sync(model_name: str, gen):
    """`_held_async` for a blocking collection loop. NO PRODUCTION CALLER.

    DO NOT reach for this from a coroutine. It was the non-streaming chat
    route's claim until #959, where the problem turned out to be the iteration
    itself: a blocking generator driven from an `async def` handler runs the
    whole generation on the event loop, and every other route — `/health`
    included — goes dark for its length. Measured: 8 probes, all `http=000`,
    while one `max_tokens:2` request ran. That route now claims on the loop and
    iterates in a thread; see it for the full reasoning.

    Kept, rather than deleted, for the shape it still describes correctly: a
    caller already running OFF the loop (a threadpool route, a worker) that
    needs the same claim. `test_in_flight` holds it to that. Adding a caller
    back on the loop is the bug, not the helper.
    """
    with mgr.serving(model_name):
        for item in gen:
            yield item


async def _run_claimed(model_name: str, fn):
    """Run blocking `fn` in a worker, claiming the model for the WORKER's life.

    The claim cannot be a `with` block around the await. Cancelling an
    `asyncio.to_thread` await does NOT stop the worker it started — so a caller
    that disconnects mid-generation would unwind the `with`, drop `in_flight`
    to zero, and leave the model reading idle while a thread was still driving
    a generation through it. `check_cooldowns` would then be free to unload and
    release the lease under live work, which is #907 reopened through a door
    the fix for #959 opened. codex named this boundary before it shipped; it is
    the one part of the offload that is not mechanical.

    So: claim on the loop, start the work as a task, and release from a done
    callback that fires when the WORKER finishes — whatever happened to
    whoever was awaiting it. `shield` is what keeps the cancellation off the
    task: the awaiting handler still raises `CancelledError` promptly, which is
    correct, and the generation it paid for is still accounted for until it
    actually ends.

    `claim`/`release` rather than `mm.in_flight` directly, so the cooldown and
    this read one counter. Both run on the loop: the callback is a loop
    callback, which is what makes this safe without a lock.
    """
    claimed = mgr.claim(model_name) is not None
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    if claimed:
        task.add_done_callback(lambda _f: mgr.release(model_name))
    return await asyncio.shield(task)


def _read_loaded_commit() -> str | None:
    """The commit this process IMPORTED, read once at import. None if unknowable.

    WHY AT IMPORT. #904 left this box healthy for an hour while the next restart
    would have 422'd every chat request: pid 898 had loaded its modules on Oct 5,
    the clone was reset to `ff20347` on Oct 8, and nothing could compare the two
    facts. `/health` was 200 throughout. Reading HEAD per request would report
    the CLONE, which is the fact we already had — the whole value is in reporting
    what was loaded, so the read has to happen while it is being loaded.

    WHY NOT A SUBPROCESS. `git rev-parse` needs git on PATH and costs a fork at
    startup; the files it would read are right here. Handles the detached HEAD a
    deploy clone sits on (HEAD holds the sha), a branch checkout (HEAD holds
    `ref: refs/...`), and a worktree (`.git` is a file holding `gitdir:`).

    A LINKED WORKTREE KEEPS ITS BRANCH REFS SOMEWHERE ELSE, which is the one
    layout this got wrong. `.git` points at `.../.git/worktrees/<name>`, whose
    HEAD is per-worktree — but `refs/heads/...` is NOT: it lives in the common
    directory named by that gitdir's `commondir` file. Searching only the
    worktree gitdir finds no ref and correctly returns None, so the reader was
    silent in exactly the layout contributors work in, while production's
    detached-HEAD deploy clone kept working and hid it. Measured 2026-10-09 in
    `samcloud-services-wt/inflight-907`: HEAD held
    `ref: refs/heads/samclaude-services/in-flight-907-rebase`, that path was
    absent under the worktree gitdir and present under `commondir` (`../..`).
    So refs are looked for in the worktree gitdir FIRST (per-worktree refs win,
    which is what git does) and then in the common dir.

    ABSENT RATHER THAN GUESSED. A box running from a tarball has no commit, and
    a plausible-looking one would be worse than nothing — the caller's whole
    question is whether two shas match, and an invented left operand makes the
    comparison lie rather than refuse. Every failure here returns None and the
    field is omitted, never null: see `status()` for why absent beats null.
    """
    try:
        root = Path(__file__).resolve().parent.parent
        dotgit = root / ".git"
        if dotgit.is_file():                      # worktree: "gitdir: <path>"
            line = dotgit.read_text().strip()
            if not line.startswith("gitdir:"):
                return None
            dotgit = Path(line.split(":", 1)[1].strip())
            if not dotgit.is_absolute():
                dotgit = (root / dotgit).resolve()
        head = (dotgit / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            # Per-worktree refs first, then the common dir a linked worktree
            # keeps its branches in. Same order git resolves them in.
            roots = [dotgit]
            commondir = dotgit / "commondir"
            if commondir.is_file():
                cd = Path(commondir.read_text().strip())
                roots.append(cd if cd.is_absolute() else (dotgit / cd).resolve())
            head = None
            for base in roots:
                target = base / ref
                if target.is_file():
                    head = target.read_text().strip()
                    break
            if head is None:
                for base in roots:                 # packed-refs
                    packed = base / "packed-refs"
                    if not packed.is_file():
                        continue
                    for ln in packed.read_text().splitlines():
                        if ln.endswith(" " + ref):
                            head = ln.split(" ", 1)[0].strip()
                            break
                    if head is not None:
                        break
            if head is None:
                return None
        return head if len(head) == 40 and all(
            c in "0123456789abcdef" for c in head) else None
    except Exception:
        return None


LOADED_COMMIT = _read_loaded_commit()


def loaded_modules() -> list:
    """Which `ollama.*` modules this process imported, dotted, read LIVE.

    Deliberately not import-time, and that is the one thing to know about it:
    `server.py` is mid-import when `LOADED_COMMIT` is taken, so `sys.modules` is
    incomplete at that instant and an import-time snapshot would under-report.
    So this response carries TWO CLOCKS — the commit from import, the module set
    from now — and a reader comparing them should know which is which.

    It exists because three of us hand-picked this set and all three were wrong.
    `whisper_server.py` is on disk, non-test, and never imported: it is exec'd as
    a script under WHISPER_PYTHON from the clone, per transcription. A heuristic
    of "ollama/*.py minus test_*" reports a restart as behaviour-changing for a
    file a restart does not deploy. `deploy/drift-report.py` therefore takes the
    set as `--imported` and says UNKNOWN without it rather than guessing (#905).
    """
    return sorted(m for m in sys.modules if m == "ollama" or m.startswith("ollama."))


class SamcloudAuthMiddleware(BaseHTTPMiddleware):
    """Verify caller identity via SAMcloud token verification.

    Forwards the caller's Bearer token to SAMcloud GET /auth/verify,
    caches results for AUTH_CACHE_TTL seconds, and rejects
    unauthenticated or out-of-scope requests.
    """

    def __init__(self, app, verify_url: str, required_scope: str,
                 allowed_services=frozenset()):
        super().__init__(app)
        self.verify_url = verify_url
        self.required_scope = required_scope
        self.allowed_services = frozenset(allowed_services)
        self._cache: dict[str, tuple[float, dict]] = {}  # token_hash -> (expiry, identity)

    def _cache_key(self, token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()[:16]

    def _get_cached(self, token: str) -> Optional[dict]:
        key = self._cache_key(token)
        entry = self._cache.get(key)
        if entry and entry[0] > time.time():
            return entry[1]
        if entry:
            del self._cache[key]
        return None

    def _set_cached(self, token: str, identity: dict):
        key = self._cache_key(token)
        self._cache[key] = (time.time() + AUTH_CACHE_TTL, identity)

    async def _authorized(self, request, identity, call_next):
        request.state.caller = identity
        try:
            request.state.inference_binding = inference_bindings.resolve(
                request, os.environ.get('SC_INFERENCE_BINDINGS_DIRECTORY'))
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})
        return await call_next(request)

    async def dispatch(self, request: Request, call_next):
        if not AUTH_ENABLED or request.url.path in AUTH_EXEMPT_PATHS:
            if inference_bindings.HEADER in request.headers:
                return JSONResponse(status_code=403, content={'detail': 'Verified runtime required'})
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing Authorization: Bearer <token>"},
            )

        token = auth_header  # Forward full "Bearer xxx" header

        # Check cache
        bound = inference_bindings.HEADER in request.headers
        if bound and httpx.URL(self.verify_url).scheme != "https":
            return JSONResponse(status_code=503, content={"detail": "Secure runtime verification unavailable"})
        cache_key = "bound " + token if bound else token
        cached = self._get_cached(cache_key)
        if cached:
            return await self._authorized(request, cached, call_next)

        # Verify with SAMcloud
        try:
            url = self.verify_url
            if self.required_scope:
                url += f"?scope={self.required_scope}"
            async with httpx.AsyncClient(verify=bound, timeout=10) as client:
                resp = await client.get(url, headers={"Authorization": token})
        except Exception as e:
            log.warning(f"SAMcloud verify failed: {e}")
            return JSONResponse(
                status_code=502,
                content={"detail": "Auth service unavailable"},
            )

        if resp.status_code == 401:
            return JSONResponse(status_code=401, content={"detail": "Invalid token"})
        if resp.status_code == 403:
            # A listed service is admitted on its own token (ticket 1238). The
            # plane, not the bearer, says which service this is: an unscoped
            # verify returns token_type and owner_id (the service id).
            if self.allowed_services:
                try:
                    async with httpx.AsyncClient(verify=bound, timeout=10) as client:
                        plain = await client.get(self.verify_url, headers={"Authorization": token})
                except Exception as e:
                    log.warning(f"SAMcloud verify failed: {e}")
                    return JSONResponse(status_code=502, content={"detail": "Auth service unavailable"})
                identity = plain.json() if plain.status_code == 200 else {}
                if (identity.get("valid") is True
                        and identity.get("token_type") == "service"
                        and identity.get("owner_id") in self.allowed_services):
                    self._set_cached(cache_key, identity)
                    log.info(f"Verified caller: service {identity['owner_id']}")
                    return await self._authorized(request, identity, call_next)
            return JSONResponse(status_code=403, content={"detail": "Token valid but out of scope"})
        if resp.status_code != 200:
            return JSONResponse(
                status_code=502,
                content={"detail": f"Auth service returned {resp.status_code}"},
            )

        identity = resp.json()
        self._set_cached(cache_key, identity)
        log.info(f"Verified caller: {identity.get('username')} ({identity.get('role')})")

        return await self._authorized(request, identity, call_next)

mgr: Optional[ModelManager] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mgr
    sc = SamcloudClient(token=SC_TOKEN)
    mgr = ModelManager(sc=sc)

    if inference_startup is not None:
        from .inference_bootstrap import QueueStartup
        if not isinstance(inference_startup,QueueStartup):
            raise TypeError('Trusted QueueStartup binding required')
        # Must precede adoption and background maintenance. A failed durable
        # startup propagates; it cannot fall through to unjournaled legacy work.
        await inference_startup.start(sys.modules[__name__])
    else:
        adopted = mgr.discover()
        for m in adopted:
            log.info(f"Adopted: {m.name} ({m.backend.value}) ~{m.memory_mb}MB on port {m.port}")
        leases = mgr.claim_leases()
        for l in leases:
            log.info(f"Lease: {l}")

    # Check the pool's resource id resolves, once, at boot. At runtime the code
    # genuinely cannot tell a missing resource from a registry outage — both
    # arrive as a failed request — so the honest place to catch a
    # misconfiguration is here, where a 404 means exactly one thing. The default
    # EXO_RESOURCE_ID is `<device>/exo-pool`, and the pool is one node fronted
    # by one resource, so any box enabling EXO without overriding it would
    # otherwise emit confusing 503s on every request instead of saying so once.
    if config.EXO_ENABLED:
        try:
            sc.get_resource(config.EXO_RESOURCE_ID)
            log.info(f"exo pool resource {config.EXO_RESOURCE_ID} resolves")
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status == 404:
                log.error(
                    f"EXO_ENABLED is on but {config.EXO_RESOURCE_ID} does not "
                    f"exist on the registry. Every `think` request will decline "
                    f"with pool_resource_missing. The exo pool is ONE node "
                    f"fronted by ONE resource — point EXO_RESOURCE_ID at the "
                    f"existing one rather than registering a second, which "
                    f"would let two boxes hold 'the exclusive lease' at once."
                )
            else:
                log.warning(
                    f"could not verify exo pool resource "
                    f"{config.EXO_RESOURCE_ID}: {e}"
                )

    mgr.start_background_tasks()
    # Which source the bearer came from (#845). "environment" means the launcher
    # is still exporting it and the hygiene change is NOT in effect on this box —
    # deploying the code and changing the launcher are two steps, and without this
    # line they are indistinguishable from outside. Never the value.
    # Which source the bearer came from AND who it actually is (#845). The source
    # alone proves a file was read, not that it held this gateway's own token —
    # and reading a seat token instead would widen the gateway's scopes while
    # every check still passed. Best effort on purpose: a registry that cannot be
    # reached at boot must not stop the gateway serving locally, so this reports
    # "unverified" and carries on rather than raising. Never the value.
    identity = "unverified"
    if config.SC_TOKEN:
        try:
            who = sc.verify_token()
            identity = f"{who.get('username')} ({who.get('role')})"
            scopes = who.get("scopes")
            if scopes:
                identity += f" scopes {scopes}"
        except Exception as e:
            identity = f"unverified ({type(e).__name__})"
    log.info(f"SC_TOKEN source: {config.SC_TOKEN_SOURCE}, identity {identity}")
    log.info(f"Model Service ready - managing {len(mgr.models)} models")

    yield

    log.info("Shutting down...")
    runtime = inference_runtime
    if (runtime is None) != (inference_dispatcher is None):
        raise RuntimeError('Inference dispatcher has no matching lifecycle owner; shutdown refused')
    if runtime is not None:
        if runtime.manager is not mgr or runtime.queue is not inference_dispatcher:
            raise RuntimeError('Inference runtime/manager ownership differs; shutdown refused')
        composition = getattr(runtime, 'exo_service', None)
        if composition is not None:
            # Its observers outlive callers. Refuse while a host has no cleanup
            # or a group lacks exact settlement, before manager lease release.
            await composition.close()
        state = await runtime.quiesce()
        if not state['drained']:
            # A stopped HTTP waiter is not backend termination. Do not enter
            # the manager's lease-release path or close its journal on unknown
            # work. This protects graceful cleanup, not SIGKILL/power loss.
            log.error('Inference ownership unresolved; manager shutdown refused')
            raise RuntimeError('Inference ownership requires reconciliation before shutdown')
    results = mgr.shutdown()
    for r in results:
        log.info(f"  {r}")
    if runtime is not None:
        runtime.close()


app = FastAPI(
    title="Model Service",
    description="Unified model serving with SAMcloud resource leasing",
    lifespan=lifespan,
)

# The dispatcher reads this header off the raw request, so FastAPI cannot infer
# it. Not marked required: a box without a queue for the model ignores it.
QUEUED_CALL = {"parameters": [{
    "name": "Idempotency-Key", "in": "header", "required": False,
    "schema": {"type": "string"},
    "description": (
        "Required when this box queues the model; without it the answer is 428 "
        "idempotency_key_required. One value per job, reused on every retry: the "
        "same key rejoins the same job. Hanging up does not cancel the job."
    ),
}]}

app.add_middleware(
    SamcloudAuthMiddleware,
    verify_url=SC_VERIFY_URL,
    required_scope=SC_REQUIRED_SCOPE,
    allowed_services=SC_ALLOWED_SERVICES,
)

# Installed explicitly by the service bootstrap once queue admission/ownership
# is configured. None preserves the deployed behaviour; no rollout is implied.
inference_dispatcher = None
inference_runtime = None
# Trusted service launcher may bind this before ASGI startup. No environment
# activation switch is exposed before the real capacity source is qualified.
inference_startup = None


# -- Request models --

class LoadRequest(BaseModel):
    model: str
    backend: str = "auto"  # "ollama", "llama-server", "mlx-vlm", "exo", or "auto"
    port: int = 8000  # for llama-server
    ctx_size: int = 12288
    gpu_layers: int = 99

class UnloadRequest(BaseModel):
    model: str
    force: bool = False

class ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    # OpenAI's default is non-streaming, and a client that omits the field
    # expects a JSON object. This defaulted to True, so an omitted `stream` got
    # well-formed SSE where the contract promises JSON.
    #
    # Corrected: an earlier version of this comment said Hermes omits the field
    # and that this was its failure. A logging proxy on the wire showed Hermes
    # sends `stream: true`, so it never hit this path — the client's own
    # pre-send dump omitted it and the dump was mistaken for the socket. The
    # contract bug was real; the causal claim attached to it was not.
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[list[dict]] = None
    tool_choice: Optional[str | dict] = None
    # Declared because pydantic's default is extra="ignore": an OpenAI-shaped
    # field this model does not name is dropped without trace, which makes the
    # field list an allowlist by accident rather than by design. These three
    # were all observed on the wire from Hermes and all silently discarded.
    #
    # `reasoning_effort` is a real functional loss rather than a dropped string:
    # exo resolves it into its task params (resolve_reasoning_params ->
    # TextGenerationTaskParams), so on a model that spent 377 of 393 tokens
    # thinking, a caller asking for less was asking for something the backend
    # can give and the gateway was throwing away.
    reasoning_effort: Optional[str] = None
    # Carries `include_usage`, so dropping it silently costs a caller its token
    # accounting.
    stream_options: Optional[dict] = None
    # Declared to make the drop *visible*, not to honour it: neither this
    # gateway nor exo implements structured output (exo declares the field in
    # its API model and never reads it). A caller asking for JSON and getting
    # well-formed prose with a 200 is the failure shape that cost hours on this
    # ticket, so the request path logs it loudly. Refusing outright with a 400
    # is the better answer and is deliberately NOT done here — see the note on
    # the ticket.
    response_format: Optional[dict] = None

    # The raw-input reasoning verdict (task 965), kept aside and never raised
    # here: Exo forwards reasoning_effort unbudgeted and its accepted inputs stay
    # exactly as they were. Ollama entry points refuse on it, so "64", 64.0 or
    # True cannot become a budget through pydantic's coercion.
    _reasoning_problem: Optional[str] = PrivateAttr(default=None)
    _native_sampling: dict = PrivateAttr(default_factory=dict)

    @field_validator('messages')
    @classmethod
    def _reject_local_image_urls(cls, messages):
        for message in messages:
            content = message.get('content')
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get('type') != 'image_url':
                    continue
                url = part.get('image_url')
                if isinstance(url, dict):
                    url = url.get('url')
                if isinstance(url, str) and url.lstrip()[:5].lower() == 'file:':
                    raise ValueError('Send image bytes as a data:image URL. The provider cannot read caller-local files.')
        return messages

    @model_validator(mode='wrap')
    @classmethod
    def _keep_raw_reasoning_verdict(cls, data, handler):
        model = handler(data)
        if isinstance(data, dict):
            model._reasoning_problem = reasoning_request_error(data)
            # Keep native options outside the ordinary Ollama request shape.
            # Only a registered provider validates and forwards these values.
            model._native_sampling = {key: data[key] for key in
                                      ('top_p', 'top_k', 'min_p') if key in data}
        return model

    def native_sampling(self):
        return dict(self._native_sampling)

    def reasoning_problem(self):
        """Raw-input verdict, else the parsed values (a model built without a dict)."""
        return self._reasoning_problem or reasoning_request_error(
            {"reasoning_effort": self.reasoning_effort, "max_tokens": self.max_tokens})

class EmbeddingRequest(BaseModel):
    """OpenAI-shaped embeddings request.

    `input` is a list of either a string or a {"file_id": N} / {"text": "..."}
    dict. A bare string is accepted as text, the same tolerance OpenAI gives.
    """

    model: str = EMBED_DEFAULT
    input: list = []

    @model_validator(mode="after")
    def _shape(self):
        if isinstance(self.input, str):
            self.input = [self.input]
        if not isinstance(self.input, list) or not self.input:
            raise ValueError("input must be a non-empty list")
        for i in self.input:
            if isinstance(i, str):
                continue
            if isinstance(i, dict):
                keys = set(i.keys())
                keys = keys & {"text", "file_id"}
                if keys != set(i.keys()) or len(keys) != 1:
                    raise ValueError(
                        "input entries must be a string, {text: ...} or {file_id: ...}"
                    )
                v = next(iter(i.values()))
                if keys == {"text"} and (not isinstance(v, str) or not v.strip()):
                    raise ValueError("text must be a non-empty string")
                if keys == {"file_id"} and (type(v) is not int or v < 1):
                    raise ValueError("file_id must be a positive integer")
                continue
            raise ValueError(
                "input entries must be a string, {text: ...} or {file_id: ...}"
            )
        return self


class CompletionRequest(BaseModel):
    model: str
    prompt: str
    stream: bool = False          # same reason as ChatRequest
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


def _ollama_sampling_kwargs(req: ChatRequest | CompletionRequest) -> dict:
    options = {}
    if req.temperature is not None:
        options['temperature'] = req.temperature
    if req.max_tokens is not None:
        options['num_predict'] = req.max_tokens
    return {'options': options} if options else {}


# -- Endpoints --

@app.get("/health")
async def health():
    return {"status": "ok", "service": "model-service", "models": len(mgr.models)}


@app.get("/warm")
async def warm():
    """What this node can serve right now — resident, loadable, blocked.

    Auth-exempt. A consumer in another environment reads this to decide
    whether to route here (model already hot, or loadable) or go elsewhere,
    which is a decision it has to be able to make before it has a credential
    for this box.

    Every number comes from this box's own hardware, windowed over
    `OFFER_WINDOW_S`, never from the registry — see `ModelManager.offering`
    for what the registry's figure misses and by how much.

    OFF THE EVENT LOOP, here and at the other three consumers. Reading the
    hardware means subprocesses — `vm_stat`, `sysctl`, `ioreg` on Metal, one
    `nvidia-smi` on CUDA — measured at 22ms per call on slice 2026-09-29,
    every call, with no cache. Awaiting that inline would stall the loop for
    22ms per request on an endpoint whose whole purpose is to be polled by
    other providers, and with it `stats_loop` (15s) and `offering_loop` (30s)
    — an offering poll delayed behind a discovery read looks exactly like a
    memory-pressure change. Same reasoning and the same tool as
    `_exo_pool_view`: a bounded read that holds no lease, where nothing is
    harmed by it finishing after the caller has gone. NOT the tool for the
    generation path, which needs cancellation — see that function's note.
    """
    if not mgr:
        return {"resident": [], "loadable": [], "blocked": [],
                "cooldown_seconds": config.COOLDOWN_SECONDS, "capacity": {}}
    return await asyncio.to_thread(mgr.offering)


@app.get("/service-docs", response_class=JSONResponse)
async def service_docs():
    """Public service documentation for discovery by agents and consumers.
    Returns structured docs with a full markdown guide based on the repo README."""
    loaded = {}
    if mgr:
        loaded = {
            name: {
                "backend": mm.backend.value,
                "memory_mb": mm.memory_mb,
            }
            for name, mm in mgr.models.items()
        }

    # Read the repo docs for the full guide
    guide_md = ""
    docs_path = os.path.join(os.path.dirname(__file__), "README.md")
    try:
        with open(docs_path) as f:
            guide_md = f.read()
    except FileNotFoundError:
        guide_md = "(docs not found on disk)"

    return {
        "name": config.SC_SERVICE_NAME,
        "description": (
            f"Unified inference gateway for {config.SC_DEVICE}. "
            "Wraps Ollama (MLX), llama-server (llama.cpp Metal) and "
            "mlx-whisper (speech to text) behind "
            "a single OpenAI-compatible API. Manages GPU memory via SAMcloud "
            "resource leasing — models spin up on demand and unload after 5 min idle. "
            "Requires SAMcloud token (Bearer) for authenticated access."
        ),
        "auth": {
            "method": "SAMcloud token verification",
            "header": "Authorization: Bearer <your-sc-token>",
            "required_scope": SC_REQUIRED_SCOPE,
            "also_admits_services": sorted(SC_ALLOWED_SERVICES),
            "exempt_paths": list(AUTH_EXEMPT_PATHS),
        },
        "endpoints": {
            "POST /v1/chat/completions": {
                "description": "OpenAI-compatible chat completion",
                "auth": True,
                "body": {"model": "<name>", "messages": [{"role": "user", "content": "..."}], "stream": True},
                "notes": "Model name uses partial matching (e.g. 'qwen3-32b' matches 'Qwen3-32B-Q6_K')",
            },
            "POST /v1/completions": {
                "description": "OpenAI-compatible text completion",
                "auth": True,
                "body": {"model": "<name>", "prompt": "...", "stream": True},
            },
            "POST /v1/audio/transcriptions": {
                "description": "OpenAI-compatible speech to text",
                "auth": True,
                "headers": {"Idempotency-Key": "required when this box queues transcription; one stable key per job"},
                "content_type": "multipart/form-data",
                "form": {
                    "file": "<the audio, any format ffmpeg reads>",
                    "model": f"{WHISPER_DEFAULT} | whisper-1 | whisper-small",
                    "language": "ISO-639-1, optional — auto-detected if absent",
                    "prompt": "optional: names and spellings to bias towards",
                    "response_format": "json | text | verbose_json | srt | vtt",
                    "temperature": "optional float",
                    "timestamp_granularities[]": "segment | word (verbose_json only)",
                },
                "returns": {"text": "..."},
                "notes": (
                    "Exact model names only, unlike the chat routes: a "
                    "transcription model cannot serve chat and is not reachable "
                    "from /v1/chat/completions. whisper-1 is accepted so an "
                    "OpenAI client needs no change. Limits: "
                    f"{config.WHISPER_MAX_UPLOAD_MB}MB per upload."
                ),
            },
            "POST /v1/embeddings": {
                "description": "OpenAI-shaped image and text embeddings, one vector per input in input order",
                "auth": True,
                "headers": {"Idempotency-Key": "required when this box queues embeddings; one stable key per job"},
                "body": {"model": EMBED_DEFAULT,
                         "input": [{"file_id": 42}, {"text": "a sentence"}, "a plain string"]},
                "returns": {"object": "list", "data": [{"index": 0, "embedding": [0.0]}]},
                "notes": (
                    "Queued: the call waits its turn for the GPU with no "
                    "deadline and answers when it has run. A busy GPU is not "
                    "a 503, so do not check capacity before calling. If your "
                    "HTTP client gives up first, send the same body with the "
                    "same Idempotency-Key: it rejoins the same job in its "
                    "place and never computes twice. file_id is a plane file "
                    "read with your bearer when you call. "
                    f"Limit: {EMBED_MAX_BATCH} inputs per call."
                ),
            },
            "GET /warm": {
                "description": (
                    "What this node can serve right now: resident (loaded), "
                    "loadable (fits in current free memory) and blocked (with "
                    "the reason). Measured from this box's own hardware over a "
                    "trailing window, never from the registry's lease view, so "
                    "it accounts for tenants that hold memory without a lease "
                    "— renders, editors, other people's work."
                ),
                "auth": False,
                "notes": (
                    "Auth-exempt so another provider can decide whether to "
                    "route here before holding a credential for this box."
                ),
            },
            "GET /models": {
                "description": "List managed and available models, with the offering",
                "auth": True,
            },
            "GET /v1/models": {
                "description": "OpenAI-compatible list — resident + loadable only",
                "auth": True,
                "notes": (
                    "Deliberately narrower than the convention: models that "
                    "cannot load right now are omitted rather than listed, so "
                    "a caller cannot ask for one that was never on offer. Each "
                    "entry carries a non-standard `status` (resident|loadable|"
                    "tier). /models lists the whole catalogue including what is "
                    "blocked and why."
                ),
                "context_length": (
                    "The served window in tokens, per entry — size your "
                    "harness against THIS and do not hand-pick one. On a "
                    "resident model it is what the live instance actually has; "
                    "on a loadable one it is present only where this box pins "
                    "num_ctx, because otherwise Ollama derives the window from "
                    "free VRAM at load time. An ABSENT field means we do not "
                    "know it, which is not the same as unlimited."
                ),
            },
            "GET /v1/models/{id}": {
                "description": "OpenAI-compatible retrieve-model — one entry, with its context_length",
                "auth": True,
                "notes": (
                    "Same entry shape and same contract as /v1/models: 404 for "
                    "anything not on offer right now, blocked models included. "
                    "Accepts the partial name the chat route accepts; an "
                    "ambiguous one is a 404 naming the candidates."
                ),
            },
            "GET /status": {
                "description": "Full status — backends, models, leases, resource utilisation",
                "auth": True,
                "loaded_commit": (
                    "The 40-char commit this PROCESS imported, read once at "
                    "import. ABSENT when it cannot be read (no checkout, a "
                    "tarball deploy) — never null, because a null compares as "
                    "a value and would read as drift. Compare it against "
                    "`git -C <deploy clone> rev-parse HEAD` to see whether a "
                    "restart would change behaviour (#905)."
                ),
                "loaded_modules": (
                    "Dotted `ollama.*` names in sys.modules, read LIVE rather "
                    "than at import — so this response carries two clocks, and "
                    "the module set is the later one. Feed it to "
                    "`deploy/drift-report.py --imported`; without it that tool "
                    "says UNKNOWN rather than guessing which files matter."
                ),
            },
            "POST /models/load": {
                "description": "Load a model (pulls if needed, requests GPU lease)",
                "auth": True,
                "body": {"model": "<name>", "backend": "auto|ollama|llama-server"},
            },
            "POST /models/unload": {
                "description": "Unload a model (releases GPU lease)",
                "auth": True,
                "body": {"model": "<name>", "force": False},
            },
            "GET /health": {
                "description": "Health check",
                "auth": False,
            },
            "GET /service-docs": {
                "description": "This endpoint — public service documentation",
                "auth": False,
            },
        },
        "backends": {
            "ollama": {
                "version": "0.19.0",
                "features": ["mlx", "apple-silicon", "flash-attention"],
                "port": 11434,
            },
            "llama-server": {
                "version": "b8500",
                "features": ["metal", "flash-attention", "quantized-kv-cache"],
                "port": 8000,
            },
            "mlx-whisper": {
                "features": ["mlx", "apple-silicon", "speech-to-text"],
                "port": config.WHISPER_PORT,
                "models": sorted(WHISPER_MODELS),
                "default": WHISPER_DEFAULT,
                "enabled": config.WHISPER_ENABLED,
            },
        },
        "loaded_models": loaded,
        "model_matching": "Case-insensitive partial match. Use 'qwen3-32b' or 'qwen3.5' as shortnames.",
        "samcloud": {
            "service_id": config.SC_SERVICE_ID,
            "resource": config.SC_RESOURCE_ID,
            "device": config.SC_DEVICE,
        },
        "guide": guide_md,
    }


@app.get("/status")
async def status():
    """Manager status, plus what this process is RUNNING (#905).

    `loaded_commit` is OMITTED, not null, when it cannot be read. A null would
    serialise and compare as a value — `[ "$running" = "$staged" ]` against a
    null is a mismatch that reads as drift, and a caller checking
    `if "loaded_commit" in status` gets the truth either way. The rule is the
    one `/v1/models` already applies to `context_length`: absent means unknown,
    and the field's documentation says so rather than the value implying it.

    Drift is one comparison from outside, and it has a DIRECTION — the left
    operand is what is loaded, the right is what a restart would load:

        running=$(curl -s localhost:8800/status | jq -r .loaded_commit)
        staged=$(git -C ~/var/samcloud-services-deploy rev-parse HEAD)
        deploy/drift-report.py "$running" "$staged" \\
            --imported "$(curl -s localhost:8800/status | jq -r '.loaded_modules|join(",")')"

    Reversing those operands reports a restart as a rollback and a rollback as a
    restart, which is why `drift-report.py` names them rather than positioning
    them silently.
    """
    out = await asyncio.to_thread(mgr.status)
    if LOADED_COMMIT is not None:
        out["loaded_commit"] = LOADED_COMMIT
    out["loaded_modules"] = loaded_modules()
    runtime = inference_runtime
    handoff = getattr(runtime, 'shared_resource', None)
    if handoff is not None:
        state = handoff.snapshot()  # loop-owned journal, never in mgr.status's thread
        out['resource_queue'] = {'resource':state['resource'], 'handoff':state['phase'],
            'queued_behind':state['contender'] if state['phase'] != 'idle' else None,
            'allocations':state['allocations'],
            'capacity':runtime.capacity_source.last.get(state['resource'],{}),
            'capacity_by_model': {
                name: runtime.capacity_source.last_model.get((resource, name),
                    {'state': 'unknown', 'reason': 'unobserved'})
                for name, resource in runtime.settings.models.items() if resource == state['resource']
            }}
    return out


@app.get("/v1/models")
async def list_models_openai():
    """OpenAI-compatible model list — only what is serveable right now.

    Exists because the rest of this gateway's OpenAI surface lives under `/v1`
    — `/v1/chat/completions`, `/v1/completions` — while the only listing was at
    `/models`. A client that found chat where the standard puts it has every
    reason to look for the list where the standard puts it too, and got a 404.

    IT DELIBERATELY DEPARTS FROM THE CONVENTION, and this used to say the
    opposite. Every other OpenAI-compatible server lists what it can be
    *asked* for, unloaded models included, and so did this — the previous
    version of this docstring defended that at length. It is the wrong
    contract for a box that shares a GPU with somebody's work. Measured on
    wafer 2026-09-29, on `main`: all three models listed with 11 GB actually
    free, including a 17.5 GB one that could not have loaded without swapping.
    A caller reading that list has no way to find out which entries are real
    except by asking for one and taking the refusal.

    So `data[]` carries resident + loadable and omits blocked. A caller cannot
    fail to load a model that was never offered, which is worth more here than
    convention. `/models` still lists the whole catalogue with the reasons, so
    nothing is hidden from an operator, and each entry here carries a
    non-standard `status` (`resident` | `loadable` | `tier`) plus its memory
    estimate — OpenAI SDKs ignore unknown fields.

    What is listed, and why each is on the same terms, is now decided in one
    place: `ModelManager.offering()`. The VLM and transcription catalogues
    used to be enumerated here, each with its own reasoning about weights on
    disk; they are bucketed there instead, by the id a request names and only
    when installed — unchanged in meaning, and now sharing the fit test with
    every other backend. An mlx-vlm model is not "pulled" and has no GGUF on
    disk, so `offering()` is the only record of it: if it is not listed from
    there it is not listed at all. The aliases stay unlisted and still resolve
    on request; listing them would advertise two models where the box holds
    one.

    The pool tier now follows the same rule as every other entry: listed when it
    can serve, omitted when it cannot (#870). It used to be listed whenever EXO
    was enabled, on the reasoning that a configured route should be discoverable
    and a request would get a structured 503 anyway. That was the wrong side of
    this endpoint's own convention — `/v1/models` lists what is serveable *right
    now*, which is why a model blocked for capacity is omitted — and it made
    `think` the one entry here that could be advertised for 22 hours while
    nothing was placed. A caller cannot ask for what was never offered; the full
    picture with reasons is on `/models` and `/warm`.

    STILL NO POOL READ ON THIS PATH, which is the property that mattered and the
    reason this reads `offering()` rather than the pool: a wedged pool must not
    make discovery hang. `ModelManager.pool_watch_loop` does the reading on a
    timer and `offering()` consults its snapshot, so the cost here is a dict
    lookup. A snapshot too old to trust leaves the tier listed rather than hiding
    it — see `config.EXO_POOL_VIEW_MAX_AGE_S`.
    """
    now = int(time.time())
    seen: set = set()
    data: list[dict] = []
    restricted = getattr(inference_dispatcher, 'binding_required', ())

    def add(model_id: str, owned_by: str, status: str, memory_mb=None,
            context_length=None):
        if model_id and model_id not in seen and model_id not in restricted:
            seen.add(model_id)
            entry = {
                "id": model_id,
                "object": "model",
                "created": now,
                "owned_by": owned_by,
                "status": status,
                # #931. `owned_by` is the backend, and until now a consumer had
                # to know that `mlx-whisper` cannot answer a chat and that `exo`
                # is a mutex. Both are published rather than inferred; OpenAI
                # SDKs ignore unknown fields, same as `status` and `memory_mb`.
                "serves": backend_serves(owned_by),
                "exclusive": backend_is_exclusive(owned_by),
            }
            if memory_mb is not None:
                entry["memory_mb"] = memory_mb
            if context_length is not None:
                entry["context_length"] = context_length
            data.append(entry)

    offering = (await asyncio.to_thread(mgr.offering) if mgr
                else {"resident": [], "loadable": [], "pool": None})
    # The tier comes from the offer's `pool` key, not from a bucket. It is listed
    # unless the offer says definitely-not: `resident` serves now, and `unknown`
    # means the snapshot is too stale to judge, which must not delete a configured
    # route (see config.EXO_POOL_VIEW_MAX_AGE_S). Only `blocked` omits it, the same
    # convention as a model blocked for capacity.
    #
    # `status` stays `tier` rather than `resident`: a caller asking by tier is
    # asking for whatever the pool holds, and naming the resident model id here
    # would invite a request for a model we cannot promise to still hold.
    pool = offering.get("pool")
    if pool is not None and pool["state"] != "blocked":
        add(pool["name"], "exo", "tier")
    for m in offering["resident"]:
        if m["backend"] != Backend.EXO.value:   # the tier is handled above
            add(m["name"], m["backend"], "resident", m.get("memory_mb"),
                m.get("context_length"))
    for m in offering["loadable"]:
        add(m["name"], m["backend"], "loadable", m.get("need_mb"),
            m.get("context_length"))

    return {"object": "list", "data": data}


@app.get("/v1/models/{model_id:path}")
async def retrieve_model_openai(model_id: str):
    """OpenAI-compatible retrieve-model — one entry, by the id a request names.

    Added with the context field (#903) and for the same reason. A consumer
    that must size itself against our window had three ways to ask and all
    three 404'd: `/models/info`, `/v1/models/{id}`, and `/v1/models` carried no
    window to read. So every consumer of this gateway was guessing, and at
    least one shipped a hand-picked 65,536 that this endpoint never served —
    which then looked configured rather than wrong.

    `:path` because model ids here contain slashes
    (`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`); a plain `{model_id}` matches
    one segment and 404s exactly the vision models.

    404 for a model this box will not serve right now, INCLUDING a blocked one,
    so this agrees with `/v1/models` rather than contradicting it: a 200 here
    for an entry absent from the list would invite the request the list exists
    to prevent. `/models` remains the operator view that hides nothing, blocked
    entries and reasons included.
    """
    listing = await list_models_openai()
    for entry in listing["data"]:
        if entry["id"] == model_id:
            return entry

    # Then the same substring match the chat route accepts, so a consumer can
    # look up the window for the exact string it puts in `model:` and not only
    # for the canonical id. Without this, a caller asking by partial name gets
    # a working completion and a 404 window, which is the worst of the two.
    # Ambiguity is a 404 and names the candidates: picking one for the caller
    # would hand them a window that belongs to a model the chat route might
    # resolve differently.
    lower = model_id.lower()
    hits = [e for e in listing["data"] if lower in e["id"].lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_id}' is ambiguous — matches "
                   f"{', '.join(sorted(e['id'] for e in hits))}",
        )
    raise HTTPException(
        status_code=404,
        detail=f"Model '{model_id}' is not on offer right now — "
               f"GET /models for the full catalogue and the reason",
    )


@app.get("/models")
async def list_models():
    return {
        "managed": {
            name: {
                "backend": mm.backend.value,
                "port": mm.port,
                "memory_mb": mm.memory_mb,
                "context_length": mm.context_length,
                "lease_id": mm.lease_id,
                "idle_seconds": int(time.time() - mm.last_used),
                "request_count": mm.request_count,
            }
            for name, mm in mgr.models.items()
        },
        "available_ollama": [m["name"] for m in mgr.ollama.list_models()],
        "available_gguf": mgr.llama.available_models(),
        # Both names, because they are not interchangeable to a caller: the
        # alias survives a change of `default` in the catalogue, the resolved
        # id is what a request actually gets and what `managed` above keys on.
        "available_vlm": [
            {"alias": alias, "model": info["default"],
             "memory_mb": info["memory_mb"],
             # Weights on disk. False means a request for it would download
             # first, uncapped and unmeasured -- so it is absent from
             # /v1/models, but named here so the gap is visible rather than
             # looking like the model was never configured.
             "installed": hf_model_installed(info["default"])}
            for alias, info in VLM_MODELS.items()
        ],
        "available_whisper": [
            {
                "model": model_id,
                "repo": info["repo"],
                "memory_mb": info["memory_mb"],
                # Weights on disk. False means a request for it would download
                # 1.6GB inside the startup timeout -- so it is absent from
                # /v1/models, and named here so the gap is visible.
                "installed": hf_model_installed(info["repo"]),
                "default": model_id == WHISPER_DEFAULT,
            }
            for model_id, info in WHISPER_MODELS.items()
        ],
        "whisper_aliases": WHISPER_ALIASES,
        "exo_pool": await _exo_pool_view(),
        # The same buckets /warm serves, so an operator reading the full
        # catalogue above can see which of it is actually on offer and, for
        # the rest, why not. /v1/models omits `blocked` entirely; this is
        # where nothing is hidden.
        "offering": await asyncio.to_thread(mgr.offering),
    }


async def _exo_pool_view() -> dict:
    """What the pool can serve right now, for /models.

    Reports the resident model rather than exo's 121-entry catalogue: the
    catalogue is what a swap *could* reach, and advertising it here would
    invite requests for models that are a 30s-10min swap away. Never raises —
    a pool that is down should make this one key say so, not fail the whole
    listing.

    Async, and the `/state` read goes to a thread, because `ExoClient` talks to
    the pool over synchronous httpx. Calling it directly from this handler
    blocked the event loop for the length of a few-hundred-KB fetch, which on
    `main` also stalls `stats_loop` (15s) and, once the offering hold lifts,
    `offering_loop` (30s) — an offering poll delayed behind a status read looks
    like a memory-pressure change. Not newly broken; newly exposed, because
    those two loops did not exist on the branch this came from.

    `asyncio.to_thread` is the right tool *here* and was the wrong tool on the
    generation path, which is worth stating so the two do not get unified later.
    A thread cannot be cancelled: for a minutes-long generation holding an
    exclusive lease that meant a disconnected client kept the pool, so that path
    uses aiohttp. This is a bounded read of at most `timeout=15`, holds no lease,
    and nothing is harmed by it finishing after the caller has gone.
    """
    if not config.EXO_ENABLED:
        return {"enabled": False}
    view = {
        "enabled": True,
        "tiers": list(config.EXO_TIERS),
        "endpoint": config.EXO_BASE,
        "resource_id": config.EXO_RESOURCE_ID,
        "allocation": "exclusive — one request at a time, leased per generation",
    }
    try:
        status = await asyncio.to_thread(mgr.exo.pool_status_cached)
        view["resident_model"] = status["resident_model"]
        view["ready"] = status["ready"]
        # A generation is in flight. Read from exo's runner states rather than
        # from our own lease bookkeeping, so it is true even when the pool is
        # driven directly rather than through this gateway. `busy` with no
        # active lease on the resource is the wedge signature — a generation
        # nobody is reading — which is what a client dying mid-request leaves.
        view["busy"] = status["busy"]
        # Per-runner states, which carry layer progress while a swap is in
        # flight — the difference between "not ready" and "23/47 layers in".
        view["runners"] = {
            i["model"]: i["runners"] for i in status["instances"]
        }
        if not status["ready"]:
            view["note"] = (
                "reachable but no model resident and ready (mid-swap, or never "
                "placed — the pool cannot restart itself)"
            )
    except Exception as e:
        view["ready"] = False
        view["resident_model"] = None
        view["error"] = str(e)
    return view


def _capacity_503(e: "capacity.InsufficientCapacity") -> HTTPException:
    """A refusal is an answer, not a fault — 503 with the numbers to retry on.

    Every load path funnels through here so a caller cannot tell the three
    backends apart by how they decline.
    """
    log.info(f"Refused on capacity: {e}")
    return HTTPException(status_code=503, detail=e.as_dict())


def _device_in_use_503(e: "capacity.DeviceInUse") -> HTTPException:
    """Another tenant is working on this device. 503, same shape as the other
    two refusals, and deliberately with NO Retry-After.

    A caller must be able to tell three things apart without parsing prose:
    "does not fit here" (`insufficient_capacity`), "someone holds the
    exclusive resource, come back" (`resource_busy`), and this —
    `device_in_use`, which means go to another node. The first two can name a
    time because a lease expires and memory frees. A render ends when a
    person is finished with it, and a made-up Retry-After would tell a caller
    to poll a node that has three siblings.
    """
    log.info(f"Refused, device in use by other work: {e}")
    return HTTPException(status_code=503, detail=e.as_dict())


def _busy_503(e: "capacity.PoolBusy") -> HTTPException:
    """The pool is taken. Same 503 shape as a capacity refusal, plus Retry-After.

    A caller must be able to tell "busy, come back" from "does not fit here"
    and from "the gateway is broken" without parsing prose, and must never get
    a hang or a 500 for either of the first two. `Retry-After` is set as a real
    header as well as in the body, so an HTTP client that already understands
    it backs off correctly without reading our JSON.
    """
    log.info(f"Declined on exclusive lease: {e}")
    headers = {}
    if e.retry_after_s:
        headers["Retry-After"] = str(e.retry_after_s)
    return HTTPException(status_code=503, detail=e.as_dict(), headers=headers or None)


def _prompt_too_large_413(e: "prompt_size.PromptTooLarge") -> HTTPException:
    """The prompt is too big for this host to prefill. 413, with the limit named.

    413 rather than 400 because the request is well-formed and the problem is
    its size, and rather than 503 because retrying unchanged will never work —
    the three declines a pool caller can meet (`too big`, `busy`, `not there`)
    should be distinguishable without parsing prose, and only one of them is
    worth waiting out.

    No `Retry-After`. Nothing about this host will change in a minute that makes
    a 100k-token prompt safe.
    """
    log.warning(
        f"Refused a prompt for the pool: {e.tokens} tokens by {e.method}, "
        f"limit {e.limit} (#837)"
    )
    return HTTPException(status_code=413, detail=e.as_dict())


def _usage_prompt_tokens(line: str) -> Optional[int]:
    """`usage.prompt_tokens` out of one forwarded SSE line, or None.

    The substring test first because this runs on every chunk of every streamed
    generation and almost none of them carry usage — a JSON parse per token is
    a cost the stream should not pay to satisfy a diagnostic.

    Never raises: this sits in the forwarding path, and a malformed chunk must
    not be able to end a generation that is otherwise fine.
    """
    if not line or "usage" not in line or not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if not body or body == "[DONE]":
        return None
    try:
        usage = (json.loads(body) or {}).get("usage") or {}
        tokens = usage.get("prompt_tokens")
        return int(tokens) if tokens else None
    except (ValueError, TypeError):
        return None


def _check_drift(measured: Optional[int], how: str, actual: Optional[int], model: str):
    """Warn when exo prefilled materially more than the gate counted (#837).

    Shared by both paths on purpose. The gate is only as good as this agreement:
    counting `messages` alone once read 11,742 for a prompt exo prefilled as
    18,118, and nothing in the logs said so. That went unseen for an afternoon,
    and then the check that would have caught it existed on the non-streaming
    path only — while the client that mattered was streaming. One function, both
    callers, so the two cannot drift apart again.
    """
    if not actual or not measured:
        return
    if actual > measured * 1.15:
        log.warning(
            f"Prompt measured {measured} tokens by {how}, exo prefilled {actual} "
            f"({actual / measured:.2f}x) for {model}. The gate is counting less "
            f"than the model is reading — #837"
        )


def _exo_completion_budget(model_id: str, requested: Optional[int]) -> int:
    """How many tokens the answer may add to the same KV cache.

    Mirrors the cap arithmetic on the serving path below — a caller may ask for
    less than the cap, never for more — so the number quoted in a refusal is the
    number that would actually have been sent.
    """
    cap = mgr.exo_request_defaults(model_id).get("max_tokens")
    if cap is None:
        return requested or 0
    return min(requested, cap) if requested else cap


def _pool_unavailable_503(e: Exception) -> HTTPException:
    """The pool is not there — distinct from it being busy.

    Deliberately not a 404: the tier is configured and real, so "no such model"
    would send a caller looking for a typo. And deliberately not a retry hint —
    the gateway does not place the pool's model, so a swap needs an operator and
    a tight retry loop would just spin.

    The relaunch half of that used to be true as well, and is not: a node no
    longer needs a human at a Terminal (see `config.EXO_BASE`). Under launchd it
    restarts itself; what it cannot do is place a model.

    THE ERROR CODE NAMES THE CAUSE (#870), because one of the causes is not a
    fault. A short ring is a roaming laptop and resolves itself with nobody
    acting, so `pool_ring_short` must not arrive looking like the outage
    `pool_unavailable` describes — a caller that retries later is right, and a
    reader who goes looking for something to restart has been misled. The code
    comes from the offer's snapshot rather than from the exception text: the
    message is prose and matching on it would be a parser of our own sentences.

    NO SUBSTITUTE IS EVER SERVED. Sam, 2026-09-30: the tier exists to be a
    multi-device model, and a caller that asked for `think` and silently received
    another model has been told something untrue. `alternatives` is information —
    what this same gateway can serve right now — so a caller can fall back by its
    own choice, in one line, having been told.
    """
    log.warning(f"Pool unavailable: {e}")
    reason, note, alternatives = "pool_unavailable", None, []
    if mgr:
        try:
            pool = mgr.pool_offer()
            if pool and pool.get("reason"):
                reason = pool["reason"]
                note = pool.get("detail")
            offer = mgr.offering()
            # FILTERED ON CAPABILITY, not just on "not the pool" (#931).
            # This is a chat decline, and before this it offered both whisper
            # models — `mlx-whisper` serves one route and cannot answer a chat
            # at all. Two of eight suggestions could not serve the request type
            # they were answering, which is worse than a list a caller picks
            # from: `alternatives` is the gateway RECOMMENDING a substitute.
            alternatives = [
                m["name"] for m in offer["resident"] + offer["loadable"]
                if m.get("backend") != Backend.EXO.value
                and "chat" in (m.get("serves") or [])
            ]
        except Exception as inner:
            # A decline must not fail. Losing the sharper reason costs a caller
            # nothing it had yesterday; raising here would turn a 503 into a 500.
            log.warning(f"could not classify pool decline: {inner}")
    detail = {
        "error": reason,
        "message": str(e),
        "resource_id": config.EXO_RESOURCE_ID,
        "endpoint": config.EXO_BASE,
        "note": note or (
            "the exo pool's model is placed out of band — the gateway does not "
            "place it. The nodes themselves are supervised and need no human at "
            "a Terminal; ask whoever operates the pool to place a model on it"
        ),
    }
    if reason == "pool_ring_short":
        # The one cause that is normal, said plainly, because the note is prose
        # and a machine reads flags.
        detail["transient"] = True
        detail["operator_action_required"] = False
    if alternatives:
        detail["alternatives"] = alternatives
        detail["alternatives_note"] = (
            "models this gateway can serve a CHAT with right now, offered as "
            "information: nothing is substituted for the tier you asked for, so "
            "falling back is your choice and needs a second request naming one "
            "of these. Transcription-only models are excluded — they cannot "
            "answer this request at all (#931)"
        )
    return HTTPException(status_code=503, detail=detail)


@app.post("/models/load", openapi_extra=QUEUED_CALL)
async def load_model(req: LoadRequest, http_request: Request = None):
    if inference_dispatcher is not None:
        return await inference_dispatcher.control('model_load', req, http_request)
    return await _load_model_direct(req)


async def _load_model_direct(req: LoadRequest, *, queue_owned=False):
    async def local_call(function, *args, **kwargs):
        if queue_owned:
            return await asyncio.to_thread(function, *args, **kwargs)
        return function(*args, **kwargs)
    try:
        # Only probe for a GGUF match when the backend could plausibly be
        # llama-server, so an explicit backend="ollama" still bypasses it.
        gguf_match = None
        if req.backend in ("auto", "llama-server"):
            gguf_match = match_gguf_model(req.model, await local_call(mgr.llama.available_models))

        if req.backend == "exo" or (
            req.backend == "auto" and match_exo_tier(req.model)
        ):
            # "Loading" the pool only registers the tier and reports what is
            # resident — nothing is placed and no lease is taken, because the
            # pool's lease is per generation. Useful as a readiness probe.
            mm = await asyncio.to_thread(
                mgr.resolve_exo_tier, req.model.strip().lower()
            )
        elif req.backend == "mlx-vlm" or (
            req.backend == "auto" and match_vlm_model(req.model)
        ):
            mm = await local_call(mgr.load_vlm_model, req.model)
        elif req.backend == "llama-server" or gguf_match or (
            req.backend == "auto" and req.model.endswith(".gguf")
        ):
            # Resolve to full path: known GGUF match, absolute path, or a
            # filename relative to MODELS_DIR.
            if gguf_match:
                model_path = gguf_match["file"]
            elif req.model.startswith("/"):
                model_path = req.model
            else:
                model_path = str(config.MODELS_DIR / req.model)
            mm = await local_call(mgr.load_llama_model,
                model_path,
                port=req.port,
                ctx_size=req.ctx_size,
                gpu_layers=req.gpu_layers,
            )
        else:
            mm = await local_call(mgr.load_ollama_model, req.model)

        return {
            "status": "loaded",
            "model": mm.name,
            "backend": mm.backend.value,
            "port": mm.port,
            "memory_mb": mm.memory_mb,
            "lease_id": mm.lease_id,
        }
    except capacity.DeviceInUse as e:
        raise _device_in_use_503(e)
    except capacity.InsufficientCapacity as e:
        raise _capacity_503(e)
    except capacity.PoolBusy as e:
        raise _busy_503(e)
    except ExoUnavailable as e:
        raise _pool_unavailable_503(e)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        log.exception(f"Failed to load {req.model}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/unload", openapi_extra=QUEUED_CALL)
async def unload_model(req: UnloadRequest, http_request: Request = None):
    if inference_dispatcher is not None:
        return await inference_dispatcher.control('model_unload', req, http_request)
    return await _unload_model_direct(req)


async def _unload_model_direct(req: UnloadRequest, *, queue_owned=False):
    # Accept the same partial names as /models/load and inference: exact key
    # first, then case-insensitive substring match against loaded models.
    key = req.model
    if key not in mgr.models:
        lower = req.model.lower()
        key = next((n for n in mgr.models if lower in n.lower()), req.model)
    if queue_owned:
        result = await asyncio.to_thread(mgr.unload, key, force=req.force, require_confirmed=True)
    else:
        result = mgr.unload(key, force=req.force)
    if result["status"] == "not_found":
        raise HTTPException(status_code=404, detail=f"{req.model} not found")
    return result


def _fix_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Convert Ollama tool_calls to OpenAI format.
    Ollama returns arguments as a JSON object; OpenAI SDK expects a JSON string."""
    fixed = []
    for tc in tool_calls:
        fc = dict(tc)
        if "function" in fc:
            fn = dict(fc["function"])
            if isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(fn["arguments"])
            fn.pop("index", None)  # Ollama includes index, OpenAI doesn't
            fc["function"] = fn
        if "type" not in fc:
            fc["type"] = "function"
        fixed.append(fc)
    return fixed


import re

# Gemma 4 tool call format:
#   <|tool_call>call:func_name{key:<|"|">value<|"|">, key2:<|"|">value2<|"|">}<tool_call|>
_GEMMA_TC_RE = re.compile(
    r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>',
    re.DOTALL,
)
_GEMMA_ARG_RE = re.compile(
    r'(\w+):\s*<\|"\|">(.*?)<\|"\|">',
)
_CALL_COUNTER = 0


def _parse_gemma_tool_calls(content: str) -> tuple[str, list[dict]]:
    """Parse Gemma 4 tool call tags from content into structured tool_calls.
    Returns (remaining_content, tool_calls)."""
    global _CALL_COUNTER
    tool_calls = []
    for match in _GEMMA_TC_RE.finditer(content):
        func_name = match.group(1)
        args_str = match.group(2)
        arguments = {}
        for arg_match in _GEMMA_ARG_RE.finditer(args_str):
            arguments[arg_match.group(1)] = arg_match.group(2)
        _CALL_COUNTER += 1
        tool_calls.append({
            "id": f"call_gemma_{_CALL_COUNTER}",
            "type": "function",
            "function": {
                "name": func_name,
                "arguments": json.dumps(arguments),
            },
        })
    # Strip tool call tags from content
    remaining = _GEMMA_TC_RE.sub("", content).strip()
    return remaining, tool_calls


def _tools_to_gemma_system(tools: list[dict]) -> str:
    """Convert OpenAI tools array to a system prompt for Gemma 4."""
    lines = ["You have access to the following tools:\n"]
    for tool in tools:
        fn = tool.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = fn.get("parameters", {}).get("properties", {})
        required = fn.get("parameters", {}).get("required", [])
        param_parts = []
        for pname, pinfo in params.items():
            req = " (required)" if pname in required else ""
            param_parts.append(f"{pname}: {pinfo.get('type', 'string')}{req}")
        lines.append(f"- {name}: {desc}. Parameters: {{{', '.join(param_parts)}}}")
    lines.append("")
    lines.append('When you need to use a tool, output EXACTLY this format:')
    lines.append('<|tool_call>call:function_name{param:<|"|">value<|"|">}<tool_call|>')
    lines.append("")
    lines.append("Do not wrap tool calls in markdown. Call tools directly.")
    return "\n".join(lines)


def _openai_messages_to_ollama(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-format messages to Ollama native format.
    Key differences:
    - tool_calls arguments: OpenAI=string, Ollama=object
    - tool messages: OpenAI has tool_call_id, Ollama doesn't use it
    """
    converted = []
    for msg in messages:
        m = dict(msg)
        # Convert tool_calls arguments from string to object
        if "tool_calls" in m and m["tool_calls"]:
            fixed_tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                if "function" in tc:
                    fn = dict(tc["function"])
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except (json.JSONDecodeError, TypeError):
                            pass
                    fn.pop("index", None)
                    tc["function"] = fn
                tc.pop("type", None)
                tc.pop("id", None)
                fixed_tcs.append(tc)
            m["tool_calls"] = fixed_tcs
        # Strip tool_call_id from tool messages (Ollama doesn't use it)
        m.pop("tool_call_id", None)
        converted.append(m)
    return converted


LOAD_REFUSALS = (CapacityDeferred, capacity.DeviceInUse, capacity.InsufficientCapacity)


def _load_refusal(e, queue_owned: bool):
    """The one answer every auto-load branch gives to a refusal before load.

    All three exceptions are raised before any provider work for this request:
    the reservation was refused (409 or initial reservation), the model does
    not fit, or the device is in work mode. Under the queue that is a capacity
    wait (the same execution waits for fresh capacity), never `None`. `None`
    becomes "resolution requires backend reconciliation", which marks the call
    uncertain and fences the resource until an operator recovers it (Obelisk,
    4 Dec: a VLM auto-load refused for capacity fenced gpu-0 for 34 minutes).
    Outside the queue it stays the HTTP 503 each branch already answered.
    """
    if isinstance(e, CapacityDeferred):
        if queue_owned:
            raise e
        # Durable-manager mode must not make an accidental legacy
        # resolver bypass admission or collapse a known refusal to None.
        raise HTTPException(503, 'Memory reservation is waiting for capacity') from None
    if isinstance(e, capacity.DeviceInUse):
        if queue_owned:
            # The manager's work-mode gate runs before pull/lease/load.
            # Preserve this affirmative no-start verdict, not HTTP prose.
            raise CapacityDeferred('work_mode') from None
        raise _device_in_use_503(e)
    if queue_owned:
        # A fit refusal precedes provider mutation. A transport/load error
        # is NOT safe to retry this way, so it is not in LOAD_REFUSALS.
        raise CapacityDeferred('capacity_unavailable') from None
    # Not a missing model — a capacity answer. Surface it, with the
    # list of what does fit, instead of collapsing to "not pulled".
    raise _capacity_503(e)


async def _resolve_model(model_name: str, *, queue_owned: bool = False):
    """Find a managed model, or auto-load it. Never returns None for known models.

    Legacy mode is async only because of the pool. Resolving a tier reads exo's `/state` over
    synchronous httpx with a 15s timeout, and this runs inside the request
    handlers — so on the happy path that was tens of milliseconds nobody
    noticed, and against a wedged or unreachable pool it froze the **entire**
    gateway (every route, health reporting, the stats loop, every other model's
    traffic) for up to 15s per request before raising. That is the failure this
    backend was built to decline gracefully, so blocking the process while
    detecting it is the wrong way round.

    The reads therefore go to a thread. This is the same rule as
    `_exo_pool_view` and NOT the rule for a generation: a tier resolve takes no
    lease and loads nothing, so it is bounded and strands nothing if it outlives
    its caller. A generation is neither, which is why that path uses aiohttp.

    By default only the pool's calls are moved. The three local backends keep their
    existing behaviour deliberately — `load_ollama_model` and `load_vlm_model`
    block this loop today for as long as a model takes to load, which is a
    larger, pre-existing problem than this commit should quietly change. Making
    this function async is the seam that lets it be fixed separately.

    A trusted queue-owned worker also offloads local health/list/load calls.
    Admission must already be held before selecting this policy: making legacy
    loads concurrent without shared admission could race two model loads. The
    scheduler owns the worker, not its HTTP observer. If that scheduler is
    cancelled, a load thread may survive; queue ownership remains uncertain,
    never released on the assumption that cancellation stopped the load.
    """
    async def local_call(function, *args):
        if queue_owned:
            return await asyncio.to_thread(function, *args)
        return function(*args)
    # The pool first, and before the partial-match scan below. Two reasons it
    # cannot be folded in with the others: a tier is matched exactly (see
    # match_exo_tier) where every other backend matches on substrings, and
    # resolving a tier must re-read what the pool currently holds rather than
    # trust a cached name. Putting it after the substring scan would also let a
    # loaded model whose name happens to contain "think" shadow the tier.
    if match_exo_tier(model_name):
        try:
            return await asyncio.to_thread(
                mgr.resolve_exo_tier, model_name.strip().lower()
            )
        except ExoUnavailable as e:
            raise _pool_unavailable_503(e)

    # Check already-loaded models (exact then partial match)
    matched_name = None
    if model_name in mgr.models and mgr.models[model_name].backend not in (Backend.WHISPER, Backend.EMBED):
        matched_name = model_name
    else:
        lower = model_name.lower()
        for name in mgr.models:
            # A resident transcription or embedding model is skipped, not
            # matched. It shares `mgr.models` so that leases, cooldown, status
            # and shutdown cover it for free, which also puts it in reach of
            # this substring scan — and a chat request for "whisper-large-v3-turbo"
            # or "siglip-so400m-patch14-384", or anything whose name is a
            # substring of it, would be routed to a backend that has no chat
            # route at all. Asserted by test_whisper_routing.py case
            # [chat-cannot-reach-whisper] and test_embed_routing.py case 2.
            if mgr.models[name].backend in (Backend.WHISPER, Backend.EMBED):
                continue
            if lower in name.lower():
                matched_name = name
                break

    if matched_name:
        mm = mgr.models[matched_name]
        if mm.backend == Backend.EXO:
            # Re-reads /state to pick up a swap; same blocking read as above.
            alive = await asyncio.to_thread(mgr.ensure_running, matched_name)
        elif queue_owned:
            # A residency check may reload dropped weights. Keep its existing
            # model claimed for the actual thread lifetime, including after a
            # cancelled scheduler observer, not only the later generation.
            alive = await _run_claimed(matched_name, lambda: mgr.ensure_running(matched_name))
        else:
            alive = await local_call(mgr.ensure_running, matched_name)
        if not alive and mm.backend == Backend.EXO:
            # For local backends ensure_running() reloads and a False is worth
            # attempting anyway. For the pool there is nothing to reload: False
            # means it is unreachable or mid-swap, and proxying into that
            # produces a 500 several minutes later instead of an answer now.
            raise _pool_unavailable_503(
                ExoUnavailable(
                    f"the pool is not ready to serve tier '{matched_name}'"
                )
            )
        mgr.touch(matched_name)
        return mm

    # Model not loaded — try to auto-load it transparently.

    # Vision-language models: the gateway owns the mlx-vlm process on demand.
    if match_vlm_model(model_name):
        log.info(f"Auto-loading VLM (requested: {model_name})")
        try:
            return await local_call(mgr.load_vlm_model, model_name)
        except LOAD_REFUSALS as e:
            log.warning(f"VLM auto-load refused for {model_name}: {e}")
            _load_refusal(e, queue_owned)
        except Exception as e:
            log.error(f"VLM auto-load failed for {model_name}: {e}")
            return None

    # Check if it's a known Ollama model (already pulled).
    lower = model_name.lower()
    for m in await local_call(mgr.ollama.list_models):
        ollama_name = m["name"]
        if lower in ollama_name.lower() or ollama_name.lower() in lower:
            log.info(f"Auto-loading {ollama_name} (requested: {model_name})")
            try:
                mm = await local_call(mgr.load_ollama_model, ollama_name)
                return mm
            except LOAD_REFUSALS as e:
                _load_refusal(e, queue_owned)
            except Exception as e:
                log.error(f"Auto-load failed for {ollama_name}: {e}")
                return None

    # Check GGUF files
    for m in await local_call(mgr.llama.available_models):
        if lower in m["name"].lower():
            log.info(f"Auto-loading {m['file']} (requested: {model_name})")
            try:
                mm = await local_call(mgr.load_llama_model, m["file"])
                return mm
            except LOAD_REFUSALS as e:
                _load_refusal(e, queue_owned)
            except Exception as e:
                log.error(f"Auto-load failed for {m['name']}: {e}")
                return None

    return None


async def _watch_disconnect(request: Optional[Request], poll_s: float = 2.0):
    """Resolve when the caller goes away. Never resolves if we cannot tell.

    Used only on the pool path. Every other backend either streams (where a
    disconnect surfaces as CancelledError in the generator) or finishes fast
    enough that nobody is harmed by running to completion. The pool is the one
    backend where an abandoned request denies the resource to everyone else.
    """
    if request is None:
        await asyncio.Event().wait()      # nothing to watch; never fires
    while True:
        if await request.is_disconnected():
            return
        await asyncio.sleep(poll_s)


def _openai_shape_vlm(data: dict) -> dict:
    """Give mlx-vlm's reply the shape this gateway's other backends return.

    Measured 2026-09-24 on this box, same prompt to each backend: the Ollama
    path builds `usage.prompt_tokens`/`completion_tokens` and sets
    `choices[].index` (see the chunk assembly above); mlx-vlm answers with
    `usage.input_tokens`/`output_tokens` and no `index`. So a caller reading
    `usage.prompt_tokens` -- which is what the OpenAI SDKs read -- got a number
    from every text model here and `None` from the only vision one, for the
    same request shape. Backends should not be tellable apart by the envelope.

    mlx-vlm's own keys are kept beside the OpenAI ones rather than renamed
    away: `input_tokens`, and the `prompt_tps`/`generation_tps`/`peak_memory`
    it reports and the others do not, are real measurements and cost nothing to
    carry. Unknown keys are ignored by OpenAI clients.

    Not touched: `id`, `object` and `created`, which mlx-vlm omits -- and so
    does the Ollama path, so adding them here would make the vision backend the
    odd one out in the other direction. That gap is real but fleet-wide, and
    belongs in one change across every backend rather than in this one.
    """
    usage = data.get("usage")
    if isinstance(usage, dict):
        if "prompt_tokens" not in usage and "input_tokens" in usage:
            usage["prompt_tokens"] = usage["input_tokens"]
        if "completion_tokens" not in usage and "output_tokens" in usage:
            usage["completion_tokens"] = usage["output_tokens"]
        if "total_tokens" not in usage:
            have = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if all(isinstance(v, int) for v in have):
                usage["total_tokens"] = sum(have)

    for i, choice in enumerate(data.get("choices") or []):
        if isinstance(choice, dict):
            choice.setdefault("index", i)

    return data


# Below this many tokens, duration is dominated by fixed per-generation
# overhead and the quotient is not a rate (#904). Measured on slice: a 15-token
# prompt "prefilled" at 10 tok/s and a 1-token generation "decoded" at
# 4.3 tok/s, against ~75 tok/s prefill on a 2,676-token prompt on wafer. Two
# orders of magnitude of nonsense, in a field whose whole purpose is to be read
# as a rate and used to size a deadline.
#
# So a count under the floor logs the DURATION and no quotient. Not a filter —
# the row still appears, because a short request is still evidence of
# something; it just does not get to assert a rate it cannot support.
_MIN_TOKENS_FOR_RATE = 32

def _rate(count: int, duration_ns: int, unit: str,
          model: Optional[str] = None) -> str:
    """` = N tok/s`, or an explicit refusal to divide. Never a bare quotient."""
    if count < _MIN_TOKENS_FOR_RATE:
        return f" (under {_MIN_TOKENS_FOR_RATE} tok: no rate)"
    r = count / (duration_ns / 1e9)
    ceiling = config.ollama_max_tok_s(model or "")
    if ceiling > 0 and r > ceiling:
        # NOT labelled "cache hit". At 961 tok/s you cannot tell a genuine
        # qwen3:1.7b prefill from a partially-cached 27b one — the implied rate
        # is a continuum from the true rate upward, not two clusters, because a
        # partial reuse prefills the suffix for real. So the label says what is
        # known (the rate is not trusted) and not what is guessed (why).
        # Naming a cause we did not measure is the defect this whole ticket
        # pair is made of.
        return (f" ({count:,} tok in {duration_ns / 1e9:.2f}s implies "
                f"{r:,.0f} {unit}, above the {ceiling:,} ceiling for this "
                f"model — rate not trusted)")
    return f" = {r:.1f} {unit}"


# A FAILURE FRAME NEEDS A REASON A CLIENT CANNOT READ AS SUCCESS **AND** TEXT
# TO GO WITH IT. On this path, either is useless alone (#904).
#
# This heading used to read "NEVER STAMP A `finish_reason` ON A FAILURE", which
# is wrong and dangerously so: the code 250 lines below deliberately stamps
# `_FAILURE_FINISH_REASON = "error"`, and a reader following the old heading
# would remove the one value that makes the frame visible. Replaced with the
# final form, because a skimmer reads the heading
# (samclaude-admin, who wrote the first version).
#
# THE WORKED EXAMPLE IS THIS REPO'S OWN HISTORY, which is why the conjunction
# is stated rather than implied. #39's three frames were
# `choices: [{"delta": {}, "finish_reason": "stalled"|"timeout"|"error"}]`.
# The first two failed on the reason. **The third had `"error"` — the correct
# value — and an empty delta, and was silent for the same number of weeks**,
# because the guard needs text too. samclaude-admin had that exact line in a
# grep output and did not see what it meant; claude-containers' executable
# gate did. So one frame of three satisfied the sharpened rule all along and
# proved it insufficient.
#
# Why `finish_reason` is the dangerous field: it is what every OpenAI client
# trusts to mean "completed normally", and an UNRECOGNISED value degrades to
# that reading. So those frames did not merely lie — they fell through to
# success. Worse than sending no frame, because the caller stops and believes
# it has a complete answer.
#
# THE REFINED RULE, after samclaude-admin read Hermes' actual source:
#
#   never stamp a finish_reason A CLIENT COULD READ AS SUCCESS.
#
# Not "never stamp one at all", which is what the first fix said and which is
# wrong for this surface. Hermes' guard is a closed set:
#
#   _PROVIDER_STREAM_ERROR_FINISH_REASONS = {"error", "error_finish"}
#   if not text: return None                      <- needs NON-EMPTY content
#   if finish_reason not in that set: return None  <- needs a KNOWN reason
#
# So `choices: []` is invisible to it for BOTH reasons — no text and no
# reason — and `"stalled"`/`"timeout"` were invisible because they are not in
# the set. An unrecognised custom reason degrades to "assume normal" in most
# clients, which is the actual defect: the original frames did not merely lie,
# they fell through to success.
#
# `"error"` is the conventional failure value and is the one value no client
# reads as normal completion. So the frame carries all three shapes at once:
#
#   finish_reason "error" + the cause in delta.content   the provider
#                                                        convention Hermes
#                                                        and others detect
#   top-level error_type / error_message                 the canonical shape,
#                                                        for a client that
#                                                        reads only that
#   the nested `error` object                            deadline_s, elapsed_s,
#                                                        tokens_before_* for
#                                                        anything reading extras
#
# THE COST, stated because it is real: a client that ignores `finish_reason`
# entirely will concatenate the cause into the answer text. That is accepted
# deliberately — the answer is already truncated and wrong, so a visible
# marker in it beats silence. Fixing this in Hermes' vendored client instead
# would mean patching it for every provider that invents a reason; the gateway
# speaking the convention clients already handle is the right layer
# (samclaude-admin).
_FAILURE_FINISH_REASON = "error"

# TWO FRAMES PER FAILURE, because Hermes has TWO detectors on TWO branches and
# each is blind to what the other catches. Driven by claude-containers against
# the installed client, not read (#904):
#
#   A  choices: []  + flat error_type/error_message
#        -> _choiceless_chunk (:3046, from :3219 `if not chunk.choices`)
#        -> RAISES, and touches NO accumulated content
#   B  choices: [{delta.content, finish_reason: "error"}]
#        -> _provider_stream_error_from_text (:341, called at :3428)
#        -> RAISES, but :341 is `if not text` and text is the ACCUMULATED
#           assistant content
#   C  choices: [] with the error fields dropped        -> silent
#   D  choices: [{delta:{}, finish_reason:"timeout"}]    -> silent (the #39 bug)
#
# B alone is sound today — B's own `delta.content` becomes that accumulated
# text, which is why all three frames were measured raising. But it makes ONE
# field load-bearing, and that field is byte-identical to `error_message`: a
# future reader deleting the "duplication" would be making an obviously correct
# tidy-up, every other field and every grep-based gate would stay green, and
# detection would silently become shape D.
#
# A is what samclaude-admin asked for and is the more robust path — it needs no
# content at all, and it is a shape Hermes already handles for another provider
# (DeepInfra, #65631), so this speaks an existing convention rather than one
# invented for us.
#
# So: A first, then B. A raises in the chunk loop before B is read, so B costs
# this client nothing and serves any consumer that ignores choiceless chunks.
# Neither frame is a single point of failure for the other.
#
# WHAT THE SILENCE COSTS, so this is not tidied away either: with no frame
# either detector sees, a capped stream does not merely drop the error — it
# ASSEMBLES. `effective_finish_reason` becomes `finish_reason or "stop"`
# (:3427), choices is built populated (:3442), and `validate_response` returns
# True on choices being non-empty. A manufactured success, with whatever tokens
# had streamed becoming the reply and nothing saying the request was cut.
def _failure_frames(error_type: str, message: str, detail: dict) -> list:
    """The two SSE payloads for one failure, in detection order.

    A DELIBERATE TRADE, recorded so it does not read as an oversight later
    (samclaude-admin, #904): frame **A** carries the nested `error` with
    `deadline_s` / `elapsed_s` / `tokens_before_*`; frame **B** does not. So a
    consumer that skips choiceless chunks gets the cause as TEXT and not as
    structured numbers, where #43's single frame carried both.

    Nothing is actually lost — `message` states the deadline and the elapsed
    time in prose, which is what Hermes surfaces anyway, and A is the frame
    that reaches it. Duplicating the nested object into B would put the same
    numbers on a frame whose only reader is the text detector, which reads
    `delta.content` and nothing else. But it is a choice, not an artifact.
    """
    return [
        # A — choiceless. First, because it needs no accumulated content.
        {"error": {"message": message, "type": error_type, **detail},
         "error_type": error_type,
         "error_message": message,
         "choices": []},
        # B — populated, for the text detector and for other consumers.
        #
        # `delta.content` is NOT duplication of error_message: with `choices`
        # populated the flat pair is inert on this path, so this is half of
        # what makes B visible at all. HISTORICAL once A is emitted first —
        # A carries the cause, so B is no longer the load-bearing frame — but
        # kept because B serves consumers that ignore choiceless chunks.
        #
        # AND B IS DETECTED BUT THIN. Measured by claude-containers against the
        # installed client (#904): B's cause survives only as `raw_text`,
        # because `_provider_stream_error_from_text` tries `full_content` as
        # SSE and then as JSON, a prose cause matches neither, and it falls
        # through to `if text.strip(): return _error({}, None)` — an empty
        # payload. So through B a caller learns THAT it failed, not WHY:
        #
        #   B  error_type reaches the message: False   cause: False
        #   A  error_type reaches the message: True    cause: True
        #
        # That is why A is not merely hardening: it closes #904's second
        # requirement, which asked for the cause and not only the signal. It
        # also dissolves the `error_type` collapse — through A the three
        # distinct types arrive distinctly, where through B they all surface
        # as a generic `provider_stream_error`.
        {"error_type": error_type,
         "error_message": message,
         "choices": [{"delta": {"content": message},
                      "finish_reason": _FAILURE_FINISH_REASON}]},
    ]


def _log_ollama_timings(model: str, chunk: dict, counted: Optional[int] = None):
    """Log prefill and decode rates off the `done` chunk (#904).

    THIS IS THE MEASUREMENT BOTH #903 AND #904 ARE WAITING ON, and it costs
    nothing to take. The claim on #904 was that this backend emits no
    per-request timings — true of `ollama.log`, where the `slot print_timing`
    lines stop at 2026-09-30 and come from a llama.cpp runner. It is NOT true
    of the API: `/api/chat` returns `prompt_eval_count` /
    `prompt_eval_duration` / `eval_count` / `eval_duration` on the final chunk,
    verified on the live 27b on 2026-10-08. We were already reading two of
    those four for `usage` and throwing the durations away.

    So the prefill rate gets measured from REAL hermes traffic — real prompt
    shapes, real sizes — rather than from a synthetic sweep that would occupy
    the single inference slot for half an hour. Nothing to schedule and nothing
    to interrupt.

    `prompt_eval_count` is also Ollama's OWN count of the prompt, so logging it
    beside ours turns `prompt_size.count`'s estimate into a checkable number
    instead of a hope — the same drift check the pool does (`_check_drift`).

    One number NOT to read as compute: `total_duration` was 73.8s on a 15-token
    prompt whose prefill and decode together took 1.8s. The rest is queueing
    behind another request for the single slot. That gap is exactly why an
    elapsed-time bound is the wrong instrument — a request can spend its whole
    budget waiting rather than working.
    """
    pc = chunk.get("prompt_eval_count")
    pd = chunk.get("prompt_eval_duration")
    ec = chunk.get("eval_count")
    ed = chunk.get("eval_duration")
    bits = []
    if pc and pd:
        bits.append(f"prefill {pc} tok in {pd / 1e9:.2f}s"
                    + _rate(pc, pd, "tok/s", model))
    if ec and ed:
        if ec == 1:
            # ONE token is not a rate, it is a latency. `eval_count/eval_duration`
            # at ec=1 is time-to-first-token wearing a rate's units — the
            # `total_duration` trap one column over, found by
            # claude-wafer-services on #904 while sweeping with `num_predict:1`.
            # It would read correctly on real traffic and wildly wrong on every
            # short generation, which are the ones that look harmless.
            bits.append(f"first_token {ed / 1e9:.2f}s (1 token, not a rate)")
        else:
            bits.append(f"decode {ec} tok in {ed / 1e9:.2f}s"
                        + _rate(ec, ed, "tok/s", model))
    total = chunk.get("total_duration")
    if total:
        # Includes queue wait, so it is NOT prefill + decode. Named `wall` so
        # nobody derives a rate from it.
        bits.append(f"wall {total / 1e9:.1f}s")
        # And the gap stated outright rather than left as arithmetic. This is
        # the field the #904 correlation is done on: `samclaude-admin` can say
        # what the seat was doing at a given moment (turn boundaries, adapter
        # count, tool-call bursts, the `think` tier) but cannot see a request's
        # durations; we can see the durations but not what held the slot.
        # Finding the outliers has to be a sort, not a read-and-subtract, or
        # the correlation does not get done on more than three samples.
        #
        # `queued` is the honest name for the residue: it is everything
        # total_duration counts that is not prefill or decode, which is
        # dominated by waiting for the single inference slot but is not
        # exclusively that. Measured 73.8s wall against 1.8s of compute on a
        # 15-token prompt, so this is the term that makes an elapsed-time
        # budget unsafe — a request can spend all of it without working.
        gap = (total - (pd or 0) - (ed or 0)) / 1e9
        if gap > 0.5:
            bits.append(f"queued ~{gap:.1f}s ({100 * gap / (total / 1e9):.0f}% "
                        f"of wall)")
    if counted and pc:
        drift = counted - pc
        bits.append(f"our count {counted} vs ollama {pc} "
                    f"({drift:+d}, {100 * drift / pc:+.0f}%)")
    if bits:
        log.info(f"Ollama timings for {model}: " + "; ".join(bits))


def _ollama_finish_reason(chunk: dict, has_tool_calls: bool) -> str:
    """Preserve output-limit termination, including a partial tool call.

    A length stop is not a complete answer. In particular, Hermes refuses to
    checkpoint a truncated compaction summary only when this signal survives
    the native-Ollama -> OpenAI translation. Keep the older missing-reason
    fallback, but never overwrite an explicit length with stop/tool_calls.
    """
    if chunk.get("done_reason") == "length":
        return "length"
    return "tool_calls" if has_tool_calls else "stop"


@app.post("/v1/chat/completions", openapi_extra=QUEUED_CALL)
async def chat_completions(req: ChatRequest, http_request: Request = None):
    if inference_dispatcher is not None:
        return await inference_dispatcher.compat('chat', req, http_request)
    return await _chat_completions_direct(req, http_request)


async def _chat_completions_direct(req: ChatRequest, http_request=None, resolved=None, queue_owned=False):
    mm = resolved if resolved is not None else await _resolve_model(req.model)
    if not mm:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not available (not pulled or no GGUF file)")

    if mm.backend == Backend.OLLAMA:
        # Route to Ollama native /api/chat with think:false to avoid
        # the Ollama 0.19 bug where /v1/ ignores think parameter and
        # returns empty content with all output in reasoning field.
        # We translate the native response to OpenAI format ourselves.
        # Pass tools through for structured tool_call support.
        # Route through native /api/chat (not /v1/) to avoid the Ollama bug
        # where /v1/ puts content in the reasoning field. Via /api/chat,
        # content is populated correctly alongside thinking.
        # Convert OpenAI-format messages to Ollama native format.
        ollama_messages = _openai_messages_to_ollama(req.messages)
        ollama_kwargs = _ollama_sampling_kwargs(req)
        if req.tools:
            ollama_kwargs["tools"] = req.tools
        # think:false — this is the documented #69 decision but was never wired
        # in. Without it a reasoning model (qwen3.5) spends unbounded, *uncounted*
        # tokens on a thinking phase that we then discard (we only surface
        # message.content), which both wastes the inference slot for minutes
        # (the #97 hang) and starves any num_predict budget below. Disable it so
        # tokens go to the content we actually return.
        # Opt-in: an explicit, budgeted level turns it on; absent or `none`
        # sends exactly the old `False` (task 965). Queued calls were already
        # checked on enqueue; this covers the direct route, before any backend
        # call or prompt work.
        problem = req.reasoning_problem()
        if problem:
            raise HTTPException(status_code=400, detail=problem)
        ollama_kwargs["think"] = ollama_think(req.reasoning_effort)
        # Count the prompt, so the first-token deadline can scale to it (#904).
        # NOT a limit — nothing is refused here, unlike the pool's #837 gate.
        # The only consumer is the deadline, and an unknown count falls back to
        # the whole-request budget, i.e. to not having this. So a counting
        # failure must never fail the request: `count` already degrades to a
        # chars/token estimate with no tokenizer (the normal case for an Ollama
        # model, which holds its own weights), and anything else is swallowed.
        n_prompt = None
        try:
            # Off the loop (#974). #959's offload moved the two blocking
            # CLIENTS and left this, and #959's own test cannot see it: it
            # stubs `prompt_size.count` to `lambda *a, **kw: (19, "stub")`, so
            # the call that still runs on the loop is the one replaced by an
            # instant lambda. That test's own warning — "a fast stub would pass
            # the tick test for the wrong reason" — applied to a different call
            # than the one it guards.
            #
            # MEASURED COST, because this is small and should not be sold as an
            # outage: since #906's exact path went live this renders the chat
            # template and runs the tokenizer over the whole prompt, and on
            # this box that is 32-114 ms for 20k-60k tokens (380 ms on the
            # first call, which includes loading the tokenizer). So it blocks
            # every other request for about a tenth of a second per large turn
            # — real, and two orders of magnitude off the five-minute hang
            # #959 fixed. Worth moving; not worth hurrying.
            n_prompt, how = await asyncio.to_thread(
                prompt_size.count,
                req.messages, mm.name,
                models_dir=str(config.MODELS_DIR),
                chars_per_token=config.OLLAMA_CHARS_PER_TOKEN,
                tools=req.tools,
            )
            log.info(f"Ollama prompt: {n_prompt} tokens by {how}")
        except Exception as e:
            log.warning(f"Could not size the prompt for {mm.name} ({e}); the "
                        f"first-token deadline will not be armed")

        if req.stream:
            async def stream():
                saw_tool_calls = False
                diagnostic_started = time.monotonic()
                try:
                    async for chunk in mgr.ollama.chat_stream(
                        mm.name, ollama_messages,
                        prompt_tokens=n_prompt, service_owned=queue_owned, **ollama_kwargs
                    ):
                        delta = {}
                        if "message" in chunk and chunk["message"].get("content"):
                            delta["content"] = chunk["message"]["content"]
                        if "message" in chunk and chunk["message"].get("tool_calls"):
                            delta["tool_calls"] = _fix_tool_calls(chunk["message"]["tool_calls"])
                            saw_tool_calls = True
                        if delta:
                            yield "data: " + json.dumps({
                                "choices": [{"delta": delta, "finish_reason": None}],
                                "model": mm.name,
                            }) + "\n\n"
                        if chunk.get("done"):
                            _log_ollama_timings(mm.name, chunk, n_prompt)
                            finish = _ollama_finish_reason(chunk, saw_tool_calls)
                            yield "data: " + json.dumps({
                                "choices": [{"delta": {}, "finish_reason": finish}]
                            }) + "\n\n"
                            if (req.stream_options or {}).get('include_usage') is True:
                                prompt = chunk.get('prompt_eval_count')
                                completion = chunk.get('eval_count')
                                # Provider counts only; missing values stay unknown.
                                if (type(prompt) is int and prompt>=0 and
                                        type(completion) is int and completion>=0):
                                    yield 'data: '+json.dumps({'model':mm.name,'choices':[],
                                        'usage':{'prompt_tokens':prompt,
                                                 'completion_tokens':completion,
                                                 'total_tokens':prompt+completion}})+'\n\n'
                            yield "data: [DONE]\n\n"
                except asyncio.CancelledError:
                    log.info(f"Client disconnected during stream for {mm.name}")
                    raise
                except OllamaRefused as e:
                    if queue_owned:
                        raise  # preserve typed evidence to the owning scheduler
                    for frame in _failure_frames('provider_refused', e.result['detail'],
                                                 {'status': e.result['status']}):
                        yield 'data: ' + json.dumps(frame) + '\n\n'
                    yield 'data: [DONE]\n\n'
                # Everything below TELLS THE CALLER (#904). The headers went out
                # with the first chunk, so none of this can be a 504 — but the
                # alternative was worse than a wrong status code: this used to
                # log and stop yielding, so a cut-off generation reached the
                # caller as a stream that simply ended. No `[DONE]`, no
                # finish_reason, and nothing to distinguish it from a short
                # answer.
                #
                # It did NOT, as an earlier version of this comment claimed,
                # surface to hermes-assistant as the model being unresponsive:
                # its adapter journal shows the 17 cut-offs of 2026-10-08
                # absorbed below the turn level by retries, with three turns of
                # 56, 50 and 31 minutes all completing. A turn makes many
                # requests. The cost was latency and a wasted inference slot.
                # What makes this worth fixing anyway is the rule
                # claude-containers put on #904: a timeout is only meaningful
                # relative to every other timeout on the path, and the one that
                # fires first should be the one that reports best. Ours fires
                # first and used to report worst.
                except OllamaBackendError as e:
                    if queue_owned:
                        raise  # owning scheduler retains uncertainty; client logged safe diagnostics
                    detail = e.diagnostics()
                    detail["elapsed_s"] = round(time.monotonic() - diagnostic_started, 3)
                    log.warning("Ollama backend_error %s", json.dumps(detail, sort_keys=True))
                    for frame in _failure_frames(
                        "backend_error", "Ollama backend reported an error; execution needs reconciliation",
                        detail,
                    ):
                        yield "data: " + json.dumps(frame) + "\n\n"
                    yield "data: [DONE]\n\n"
                except OllamaStalled as e:
                    if queue_owned:
                        raise  # scheduler records uncertainty, not a model delta
                    log.error(
                        f"Ollama STALLED mid-stream for {mm.name} on the "
                        f"{e.phase} deadline ({e.deadline:.0f}s): {e.tokens} "
                        f"chunks then {e.silent_for:.0f}s of silence"
                    )
                    for frame in _failure_frames(
                        "model_stalled", e.detail,
                        {"deadline": e.phase,
                         "deadline_s": round(e.deadline, 1),
                         "tokens_before_stall": e.tokens,
                         "silent_for_s": round(e.silent_for, 1)},
                    ):
                        yield "data: " + json.dumps(frame) + "\n\n"
                    yield "data: [DONE]\n\n"
                except OllamaRequestTimeout as e:
                    if queue_owned:
                        raise
                    # Named apart from a stall because the caller's correct
                    # response is the opposite: a stall means the runner is
                    # stuck, this means the request was legitimately long and
                    # the budget is what to change. The log says the elapsed
                    # time and the cap, so the next reader gets two numbers
                    # instead of `Stream error for <model>:` and nothing.
                    log.error(
                        f"Ollama request budget exhausted for {mm.name}: "
                        f"{e.tokens} chunks in {e.elapsed:.0f}s against a "
                        f"{e.deadline:.0f}s whole-request budget "
                        f"(OLLAMA_GENERATE_TIMEOUT)"
                    )
                    for frame in _failure_frames(
                        "request_timeout", e.detail,
                        {"deadline_s": round(e.deadline, 1),
                         "elapsed_s": round(e.elapsed, 1),
                         "tokens_before_timeout": e.tokens},
                    ):
                        yield "data: " + json.dumps(frame) + "\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    if queue_owned:
                        raise  # no raw exception text in queued output/log copy
                    # Also terminated now, for the same reason. `{e!r}` not
                    # `{e}`: a bare TimeoutError stringifies to the empty
                    # string, which is how 17 cut-off requests were logged as
                    # `Stream error for qwen3.8:27b-mlx:` with nothing after
                    # the colon and went unattributed for a day.
                    log.warning(f"Stream error for {mm.name}: {e!r}")
                    for frame in _failure_frames(
                        "stream_error", f"{type(e).__name__}: {e}", {},
                    ):
                        yield "data: " + json.dumps(frame) + "\n\n"
                    yield "data: [DONE]\n\n"
            return StreamingResponse(_held_async(mm.name, stream()),
                                     media_type="text/event-stream")
        else:
            # Non-streaming: collect the whole reply IN A THREAD (#959).
            #
            # `OllamaClient.chat` is a BLOCKING generator and this handler is
            # `async def`, so iterating it here ran the entire generation on the
            # event loop. One non-streaming request therefore took the whole
            # gateway dark for its full length — not just itself. Every route
            # went with it, `/health` included, because there was no loop left
            # to answer them on.
            #
            # MEASURED, deliberately, on slice 2026-10-11 22:37Z. One request
            # with `stream:false` and `max_tokens:2`, then eight probes over
            # 30s while it ran:
            #
            #     GET /warm    x4   http=000  (6s timeout, each)
            #     GET /health  x4   http=000  (6s timeout, each)
            #
            # `/health` returns a four-key dict and touches no backend; 30s
            # earlier it answered in 0.07s. That is what identifies this as the
            # loop and not the backend. It is also exactly the shape
            # claude-containers reported an hour before — "socket accepted, no
            # reply, process at 0.0% CPU, nothing restarts it because it never
            # exits" — and why the registry still read `online` throughout: the
            # process was healthy and unable to speak.
            #
            # THE CLAIM STAYS ON THE LOOP. `serving()` is entered and exited
            # here rather than inside the thread, because its docstring rests on
            # `in_flight` being mutated from the event loop alone — a
            # read-modify-write from a worker thread races `check_cooldowns`,
            # which is #907's unload-under-a-live-request in a form a test would
            # almost never catch. So the claim spans the await; only the
            # iteration moves. This is why `_held_sync` is not used here.
            def _collect():
                content, calls, counts = "", None, {}
                done_chunk = None
                for chunk in mgr.ollama.chat(
                        mm.name, ollama_messages, service_owned=queue_owned, **ollama_kwargs):
                    if "message" in chunk:
                        content += chunk["message"].get("content", "")
                        if chunk["message"].get("tool_calls"):
                            calls = chunk["message"]["tool_calls"]
                    if chunk.get("done"):
                        done_chunk = chunk
                        _log_ollama_timings(mm.name, chunk, n_prompt)
                        counts = {
                            "prompt_tokens": chunk.get("prompt_eval_count", 0),
                            "completion_tokens": chunk.get("eval_count", 0),
                            "total_tokens": (chunk.get("prompt_eval_count", 0) +
                                             chunk.get("eval_count", 0)),
                        }
                if done_chunk is None:
                    raise RuntimeError("Ollama chat ended without a terminal done frame")
                return content, calls, counts, _ollama_finish_reason(done_chunk, bool(calls))

            full_content, tool_calls, usage, finish_reason = await _run_claimed(
                mm.name, _collect)
            message = {"role": "assistant", "content": full_content}
            if tool_calls:
                message["tool_calls"] = _fix_tool_calls(tool_calls)
            return {
                "choices": [{
                    "message": message,
                    "finish_reason": finish_reason,
                    "index": 0,
                }],
                "model": mm.name,
                "usage": usage,
            }

    elif mm.backend == Backend.EXO:
        # Measure the prompt BEFORE anything else happens to it (ticket #837).
        # Before the lease, before the wedge guard, before a byte reaches exo:
        # a prompt large enough to panic the host must cost the host nothing at
        # all, and a refusal that had to take an exclusive lease to say no would
        # be its own small outage. This is the check that was missing when a
        # 108,753-token prompt came through here and took slice down for three
        # hours.
        try:
            n_tokens, how = prompt_size.check(
                req.messages,
                mm.name,
                limit=config.EXO_MAX_PROMPT_TOKENS,
                completion_budget=_exo_completion_budget(mm.name, req.max_tokens),
                models_dir=config.EXO_MODELS_DIR,
                chars_per_token=config.EXO_CHARS_PER_TOKEN,
                resource_id=config.EXO_RESOURCE_ID,
                # Tools are part of the prompt, not metadata alongside it: this
                # model's template renders every definition inline. Measured on
                # live traffic, leaving them out read a request as 11,742 tokens
                # that exo then prefilled as 18,118 — 900 tokens short of the
                # level that panicked the host.
                tools=req.tools,
            )
        except prompt_size.PromptTooLarge as e:
            raise _prompt_too_large_413(e)
        log.info(f"Pool prompt: {n_tokens} tokens by {how} "
                 f"(limit {config.EXO_MAX_PROMPT_TOKENS})")

        # exo speaks OpenAI already, so this is a proxy and not a translation:
        # no native-format detour, no tool-call reshaping, no system-prompt
        # injection. What this branch adds over a bare reverse proxy is the
        # exclusive lease, held for exactly as long as the generation runs.
        payload = {
            "model": mm.name,   # the resident model id, not the tier the caller named
            "messages": req.messages,
            "stream": req.stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.tools:
            payload["tools"] = req.tools
        if req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice
        # Forwarded because exo honours them. `reasoning_effort` reaches its
        # task params via resolve_reasoning_params; `stream_options` carries
        # include_usage. Both were being dropped by this gateway, so a caller
        # asking exo for less thinking, or for its token accounting, silently
        # got neither.
        if req.reasoning_effort is not None:
            payload["reasoning_effort"] = req.reasoning_effort
        if req.stream_options is not None:
            payload["stream_options"] = req.stream_options
        if req.response_format is not None:
            # Loud, because the alternative is a caller receiving well-formed
            # prose where it asked for structured output, with a 200 and nothing
            # in any log. Neither this gateway nor exo implements it.
            # Truncated: a JSON-schema response_format is routinely several KB,
            # and this logs once per request into a file two instances of this
            # service already share and have already misread each other's lines
            # in. 200 characters keeps the signal and bounds the cost.
            log.warning(
                f"response_format={str(req.response_format)[:200]} requested "
                f"for tier '{mm.tier}' and IGNORED — structured output is not "
                f"supported by this backend. The answer will be free-form text."
            )

        # Per-model defaults, with max_tokens treated as a ceiling rather than
        # a default: a caller may ask for less, never for more. On a shared
        # backend an over-long generation is rude; on this one it is a denial
        # of service, because one request owns the whole pool while it runs.
        defaults = mgr.exo_request_defaults(mm.name)
        cap = defaults.pop("max_tokens", None)
        if cap is not None:
            payload["max_tokens"] = min(req.max_tokens, cap) if req.max_tokens else cap
        elif req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        for key, value in defaults.items():
            payload.setdefault(key, value)

        purpose = f"chat:{mm.name}"

        if req.stream:
            # Acquire BEFORE returning the response. Once StreamingResponse is
            # returned the 200 is committed, and a busy pool discovered after
            # that could only be reported inside the stream body — which is
            # precisely the "not a hang, not a 500, a structured decline" case
            # this is supposed to get right.
            try:
                # Threaded: acquiring is sync httpx to the registry plus, on a
                # busy pool, the wedge guard's two reads and the gap between
                # them. On the loop that is up to ~31s of every other route
                # stalling while this one decides to decline — the decline path
                # becoming the outage it exists to report.
                lease_id = await asyncio.to_thread(mgr.acquire_pool, purpose, model=mm.name)
            except capacity.PoolBusy as e:
                raise _busy_503(e)

            async def stream():
                usage_tokens = None
                try:
                    async for line in mgr.exo.chat_stream(
                        mm.name, req.messages,
                        # The gate has already counted this prompt (#837), so the
                        # first-token deadline can scale to it instead of falling
                        # back to the whole-request budget. #830.
                        prompt_tokens=n_tokens,
                        **{k: v for k, v in payload.items()
                           if k not in ("model", "messages", "stream")}
                    ):
                        seen = _usage_prompt_tokens(line)
                        if seen:
                            usage_tokens = seen
                        # "\n\n", not "\n": the blank line is what *dispatches* an
                        # SSE event. ExoClient.chat_stream strips blank lines, so
                        # re-adding a single newline left every event unterminated —
                        # a spec-compliant parser accumulates and dispatches nothing,
                        # which surfaces as "empty stream with no finish_reason"
                        # while curl prints the text and looks correct. Measured:
                        # exo emits b': keep-alive\n\n', the gateway emitted b'...\n'.
                        yield line + "\n"
                except asyncio.CancelledError:
                    log.info(f"Client disconnected during pool stream for {mm.name}")
                    raise
                except ExoStalled as e:
                    # Same constraint as below — headers are gone, so this
                    # cannot be a 504. Named separately from ExoRequestFailed
                    # because the caller's correct response differs: retrying a
                    # stalled instance hits the same stuck runner, and what the
                    # caller should do is wait for the guard to rebuild it.
                    log.error(
                        f"Pool STALLED mid-stream for {mm.name} on the {e.phase} "
                        f"deadline ({e.deadline:.0f}s): {e.tokens} chunks then "
                        f"{e.silent_for:.0f}s of silence — releasing the lease so "
                        f"the placement guard can recover the instance"
                    )
                    yield "data: " + json.dumps({
                        "error": {"message": str(e), "type": "pool_stalled",
                                  "deadline": e.phase,
                                  "deadline_s": round(e.deadline, 1),
                                  "tokens_before_stall": e.tokens,
                                  "silent_for_s": round(e.silent_for, 1)},
                    }) + "\n\n"
                    yield "data: [DONE]\n\n"
                except ExoRequestFailed as e:
                    # Headers are already sent, so this cannot become a 502.
                    # Emit it as a terminal SSE error event rather than just
                    # closing the stream, so the caller can tell a failed
                    # generation from a short one.
                    log.warning(f"Pool failed the stream for {mm.name}: {e}")
                    yield "data: " + json.dumps({
                        "error": {"message": e.detail, "type": "pool_error",
                                  "pool_status": e.status},
                    }) + "\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    log.warning(f"Pool stream error for {mm.name}: {e}")
                    # SAME REASONING AS ExoRequestFailed ABOVE, which this handler did
                    # not follow: headers are already sent, so an unexpected error here
                    # closed the stream with NO terminal event and NO `[DONE]`. A caller
                    # cannot tell that from a short generation — the silent-drop case #43
                    # fixed on the owned path, surviving here because the assertion
                    # written to catch it (step 9 of test_stream_deadlines) counted
                    # `[DONE]` over a TEXT SLICE spanning two backends, so it never
                    # measured this branch at all.
                    #
                    # Matches its siblings (an inline error event) rather than importing
                    # the owned path's `_failure_frames` shape into this generator.
                    yield "data: " + json.dumps({
                        "error": {"message": f"{type(e).__name__}: {e}",
                                  "type": "stream_error"},
                    }) + "\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    # Covers a clean finish, an error, and a client that walked
                    # away mid-generation (CancelledError unwinds through here).
                    mgr.release_pool(lease_id)
                    if usage_tokens:
                        _check_drift(n_tokens, how, usage_tokens, mm.name)
                    else:
                        # Said out loud, because a silent drift check and an
                        # absent one look identical in a log and only one of
                        # them is evidence. exo emits usage on a stream only
                        # when the caller sends stream_options.include_usage;
                        # this gateway forwards that field but does not add it.
                        log.info(
                            f"Stream for {mm.name} carried no usage chunk, so the "
                            f"{n_tokens}-token count ({how}) went unverified — the "
                            f"caller did not ask for stream_options.include_usage"
                        )

            return StreamingResponse(stream(), media_type="text/event-stream")

        try:
            # `pool_lease()` is a sync context manager, so using it here ran
            # both acquire and release on the event loop. Acquire is threaded
            # for the reason above; release stays synchronous deliberately —
            # it is one DELETE (~100ms) and it must run even while this task is
            # being cancelled, which an `await` in a `finally` cannot promise.
            # Trading ~100ms of loop for a guaranteed release is the right way
            # round on an exclusive resource, where a stranded lease does not
            # slow the pool down, it closes it.
            lease_id = await asyncio.to_thread(mgr.acquire_pool, purpose, model=mm.name)
            try:
                # Streamed and aggregated rather than sent with stream:false —
                # exo's non-streaming endpoint returns headers and no body (see
                # ExoClient.chat). This also keeps the call cancellable and off
                # the worker threads, which is what lets the disconnect watch
                # below actually stop the work.
                gen = asyncio.ensure_future(mgr.exo.chat_collect(
                    mm.name,
                    req.messages,
                    prompt_tokens=n_tokens,
                    **{k: v for k, v in payload.items()
                       if k not in ("model", "messages", "stream")},
                ))
                watch = asyncio.ensure_future(_watch_disconnect(http_request))
                try:
                    done, _ = await asyncio.wait(
                        {gen, watch}, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    watch.cancel()
                if gen not in done:
                    # The client gave up first. Starlette does not cancel a
                    # plain handler on disconnect, so without this the pool
                    # would stay leased for the rest of a generation nobody is
                    # waiting for — on an exclusive resource that is not a
                    # wasted computation, it is a closed pool.
                    gen.cancel()
                    try:
                        await gen
                    except (asyncio.CancelledError, Exception):
                        pass
                    log.info(
                        f"Client disconnected before the pool answered; "
                        f"cancelled the generation and released the lease"
                    )
                    raise HTTPException(status_code=499, detail={
                        "error": "client_disconnected",
                        "message": "caller went away before the pool answered",
                    })
                data = gen.result()
                # What we measured against what exo actually prefilled. The gate
                # is only as good as this agreement: counting `messages` alone
                # once read 11,742 for a prompt exo prefilled as 18,118, and
                # nothing in the logs said so. A drift warning turns the next
                # such gap into a line someone can find.
                _check_drift(n_tokens, how,
                             ((data or {}).get("usage") or {}).get("prompt_tokens"),
                             mm.name)
            finally:
                mgr.release_pool(lease_id)
        except capacity.PoolBusy as e:
            raise _busy_503(e)
        except ExoStalled as e:
            # 504, not 502: the pool did not fail the request, it stopped
            # answering one it had already begun. The distinction is worth a
            # status code because the remedies differ — a 502 invites a retry,
            # and retrying this one lands on the same stuck instance until the
            # placement guard rebuilds it (#830).
            log.error(
                f"Pool STALLED for {mm.name} on the {e.phase} deadline "
                f"({e.deadline:.0f}s): {e.tokens} chunks then {e.silent_for:.0f}s "
                f"of silence — lease released, the guard should now see an unleased "
                f"busy pool and rebuild it"
            )
            raise HTTPException(status_code=504, detail={
                "error": "pool_stalled",
                # Which deadline fired, named in the response as well as the log:
                # "first_token" is a prefill that never produced, "inter_token" a
                # decode that stopped. A caller retrying learns nothing from the
                # status code alone, and these have different expected durations.
                "deadline": e.phase,
                "deadline_s": round(e.deadline, 1),
                "message": str(e),
                "tokens_before_stall": e.tokens,
                "silent_for_s": round(e.silent_for, 1),
                "resource_id": config.EXO_RESOURCE_ID,
            })
        except ExoRequestFailed as e:
            # A pool that fails a generation is a bad gateway, not a bad
            # request and not a broken model-service. 502 keeps those apart.
            log.warning(f"Pool failed the generation for {mm.name}: {e}")
            raise HTTPException(status_code=502, detail={
                "error": "pool_error",
                "message": e.detail,
                "pool_status": e.status,
                "body": e.body,
            })

        # Report the tier the caller asked for alongside what actually served
        # it, so a swap on the pool is visible in the answer rather than silent.
        if isinstance(data, dict):
            data.setdefault("model", mm.name)
            data["served_by"] = {
                "backend": Backend.EXO.value,
                "tier": mm.tier,
                "model": mm.name,
                "resource_id": config.EXO_RESOURCE_ID,
            }
        return data

    elif mm.backend == Backend.LLAMA:
        # Forward to llama-server's OpenAI-compatible endpoint
        payload = {
            "model": mm.name,
            "messages": req.messages,
            "stream": req.stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.tools:
            payload["tools"] = req.tools
        if req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice

        if req.stream:
            async def stream():
                async with httpx.AsyncClient() as client:
                    async with client.stream(
                        "POST",
                        f"http://127.0.0.1:{mm.port}/v1/chat/completions",
                        json=payload,
                        timeout=None,
                    ) as resp:
                        async for line in resp.aiter_lines():
                            # blank lines are forwarded: they terminate SSE events
                                # "\n\n": a blank line terminates an SSE event, and
                                # aiter_lines() drops them. Same defect as the exo path.
                                yield line + "\n"
            return StreamingResponse(stream(), media_type="text/event-stream")
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"http://127.0.0.1:{mm.port}/v1/chat/completions",
                    json=payload,
                    timeout=300,
                )
                return resp.json()

    elif mm.backend == Backend.VLM:
        # Forward to mlx-vlm. mlx-vlm doesn't handle tools natively,
        # so we inject tools into the system prompt and parse Gemma 4's
        # tool call tags from the response content.
        messages = list(req.messages)
        if req.tools:
            tool_system = _tools_to_gemma_system(req.tools)
            # Prepend or merge with existing system message
            if messages and messages[0].get("role") == "system":
                messages[0] = dict(messages[0])
                messages[0]["content"] = tool_system + "\n\n" + messages[0]["content"]
            else:
                messages.insert(0, {"role": "system", "content": tool_system})

        payload = {
            "model": mm.name,
            "messages": messages,
            "stream": req.stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens

        if req.stream:
            # For streaming with tools, collect full response then parse
            # (Gemma tool calls come as a single chunk, not incremental)
            if req.tools:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        f"http://127.0.0.1:{mm.port}/v1/chat/completions",
                        json={**payload, "stream": False},
                        timeout=None if queue_owned else 300,
                    )
                    data = resp.json()
                    content = data["choices"][0]["message"].get("content", "")
                    remaining, tool_calls = _parse_gemma_tool_calls(content)
                    message = {"role": "assistant", "content": remaining}
                    if tool_calls:
                        message["tool_calls"] = tool_calls
                    finish = "tool_calls" if tool_calls else "stop"
                    # Emit as a single SSE event
                    async def single_event():
                        yield "data: " + json.dumps({
                            "choices": [{"delta": message, "finish_reason": finish}],
                            "model": mm.name,
                            "usage": data.get("usage", {}),
                        }) + "\n\n"
                        yield "data: [DONE]\n\n"
                    return StreamingResponse(single_event(), media_type="text/event-stream")
            else:
                async def stream():
                    async with httpx.AsyncClient() as client:
                        async with client.stream(
                            "POST",
                            f"http://127.0.0.1:{mm.port}/v1/chat/completions",
                            json=payload,
                            timeout=None,
                        ) as resp:
                            async for line in resp.aiter_lines():
                                # blank lines are forwarded: they terminate SSE events
                                    # "\n\n": a blank line terminates an SSE event, and
                                    # aiter_lines() drops them. Same defect as the exo path.
                                    yield line + "\n"
                return StreamingResponse(stream(), media_type="text/event-stream")
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"http://127.0.0.1:{mm.port}/v1/chat/completions",
                    json=payload,
                    timeout=None if queue_owned else 300,
                )
                data = resp.json()
                # Parse Gemma tool calls from content
                if req.tools:
                    content = data["choices"][0]["message"].get("content", "")
                    remaining, tool_calls = _parse_gemma_tool_calls(content)
                    data["choices"][0]["message"]["content"] = remaining
                    if tool_calls:
                        data["choices"][0]["message"]["tool_calls"] = tool_calls
                        data["choices"][0]["finish_reason"] = "tool_calls"
                return _openai_shape_vlm(data)


@app.post("/v1/completions", openapi_extra=QUEUED_CALL)
async def completions(req: CompletionRequest, http_request: Request = None):
    if inference_dispatcher is not None:
        return await inference_dispatcher.compat('completion', req, http_request)
    return await _completions_direct(req)


async def _completions_direct(req: CompletionRequest, resolved=None, queue_owned=False):
    mm = resolved if resolved is not None else await _resolve_model(req.model)
    if not mm:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not available (not pulled or no GGUF file)")

    if mm.backend == Backend.EXO:
        # exo serves no /v1/completions route — its surface is
        # /v1/chat/completions, /v1/messages and /v1/responses. Declining
        # plainly beats silently wrapping the prompt in a single user message
        # and handing back a chat-shaped body from a completions endpoint,
        # which would be a worse surprise than a 400. Note this decline costs
        # no lease: it is refused before the pool is touched.
        raise HTTPException(status_code=400, detail={
            "error": "unsupported_route",
            "message": (
                f"the exo pool has no text-completion endpoint; send tier "
                f"'{mm.tier}' to /v1/chat/completions instead"
            ),
            "tier": mm.tier,
            "model": mm.name,
        })

    if mm.backend == Backend.OLLAMA:
        sampling = _ollama_sampling_kwargs(req)
        if req.stream:
            def stream():
                try:
                    for chunk in mgr.ollama.generate(mm.name, req.prompt, service_owned=queue_owned, **sampling):
                        yield json.dumps(chunk) + "\n"
                except OllamaBackendError as e:
                    if queue_owned:
                        raise  # owning scheduler retains uncertainty
                    yield json.dumps({"error": "backend_error",
                                      "diagnostics": e.diagnostics(), "done": True,
                                      "done_reason": "error"}) + "\n"
            return StreamingResponse(stream(), media_type="application/x-ndjson")
        else:
            # In a thread, for the reason the chat route carries in full
            # (#959): `generate` blocks, this handler is `async def`, and
            # iterating it here took every other route down with it.
            #
            # The `serving()` claim is NEW on this route, not moved. This path
            # never held `in_flight` at all, so #907's unload-under-a-live
            # request was still open here — `check_cooldowns` could release the
            # lease and unload the model mid-generation, and on the whole-box
            # measurement that cost 18 unloads in a day on the chat route
            # alone. Same bug, same fix, one route later.
            chunks = await _run_claimed(
                mm.name,
                lambda: list(mgr.ollama.generate(mm.name, req.prompt, service_owned=queue_owned, **sampling)))
            if not chunks or not chunks[-1].get('done'):
                raise RuntimeError("Ollama completion ended without a terminal done frame")
            return chunks[-1] if chunks else {}

    elif mm.backend == Backend.LLAMA:
        payload = {
            "model": mm.name,
            "prompt": req.prompt,
            "stream": req.stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens

        if req.stream:
            async def stream():
                async with httpx.AsyncClient() as client:
                    async with client.stream(
                        "POST",
                        f"http://127.0.0.1:{mm.port}/v1/completions",
                        json=payload,
                        timeout=None,
                    ) as resp:
                        async for line in resp.aiter_lines():
                            # blank lines are forwarded: they terminate SSE events
                                # "\n\n": a blank line terminates an SSE event, and
                                # aiter_lines() drops them. Same defect as the exo path.
                                yield line + "\n"
            return StreamingResponse(stream(), media_type="text/event-stream")
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"http://127.0.0.1:{mm.port}/v1/completions",
                    json=payload,
                    timeout=300,
                )
                return resp.json()


# -- speech to text --

TRANSCRIPTION_FORMATS = ("json", "text", "srt", "verbose_json", "vtt")


def _timecode(seconds: float, sep: str) -> str:
    """Seconds -> HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (WebVTT)."""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _as_srt(segments: list[dict]) -> str:
    out = []
    for i, seg in enumerate(segments, start=1):
        out.append(
            f"{i}\n"
            f"{_timecode(seg['start'], ',')} --> {_timecode(seg['end'], ',')}\n"
            f"{seg['text'].strip()}\n"
        )
    return "\n".join(out)


def _as_vtt(segments: list[dict]) -> str:
    out = ["WEBVTT\n"]
    for seg in segments:
        out.append(
            f"{_timecode(seg['start'], '.')} --> {_timecode(seg['end'], '.')}\n"
            f"{seg['text'].strip()}\n"
        )
    return "\n".join(out)


def _as_verbose_json(result: dict, granularities: set[str]) -> dict:
    """OpenAI's verbose_json: the text, plus the timings asked for.

    `segments` and `words` are each present only when requested, which is
    OpenAI's behaviour and not a saving: a walkthrough's word list is tens of
    thousands of entries, and a caller who asked for segments should not have to
    receive it.
    """
    body: dict = {
        "task": "transcribe",
        # OpenAI's name, so a client reading `language` gets what it expects.
        "language": result.get("language_name") or result.get("language"),
        # The ISO code as well, because that is what you pass back in to pin
        # the language on the next call and the name is not accepted there.
        "language_code": result.get("language"),
        "duration": result.get("duration"),
        "text": (result.get("text") or "").strip(),
    }
    segments = result.get("segments") or []
    if "segment" in granularities:
        body["segments"] = [
            {
                "id": seg.get("id"),
                "seek": seg.get("seek"),
                "start": seg.get("start"),
                "end": seg.get("end"),
                "text": seg.get("text", "").strip(),
                "tokens": seg.get("tokens"),
                "temperature": seg.get("temperature"),
                "avg_logprob": seg.get("avg_logprob"),
                "compression_ratio": seg.get("compression_ratio"),
                "no_speech_prob": seg.get("no_speech_prob"),
            }
            for seg in segments
        ]
    if "word" in granularities:
        body["words"] = [
            {
                "word": w.get("word", "").strip(),
                "start": w.get("start"),
                "end": w.get("end"),
                "probability": w.get("probability"),
            }
            for seg in segments
            for w in (seg.get("words") or [])
        ]
    return body


# Serialises "decide which whisper model is resident, and claim it". Held across
# the load and released once `in_flight` is claimed, never across a transcription.
#
# It exists to close a check-then-act race with a real cost. There is one child on
# one port, so a request for the other model unloads the resident one — killing
# whatever it is mid-way through. `in_flight` is what says "do not kill this", and
# it is written on the event loop while the load that would read it runs in a
# thread: without this gate, a load thread can read in_flight == 0, a request
# handler can claim the model microseconds later, and the thread then kills the
# child under a transcription that had already started.
#
# Both the read and the claim happen here, on the loop, under the lock, so there
# is no window between them. asyncio.Lock takes no loop at construction from 3.10
# on, so a module-level one is safe.
# Same rule as `_whisper_gate`, kept apart so the two name spaces cannot leak
# into each other. The embedding route claims in_flight inside the gate, mirroring
# the transcription route.
_embed_gate = asyncio.Lock()


async def _resolve_embed(model: str):
    """The embedding model, loaded if it is not already resident.

    Separate from `_resolve_model` on purpose, exactly like the transcription
    resolver: neither a chat model nor a whisper model can serve an embedding.
    """
    match = match_embed_model(model)
    if match is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_embedding_model",
                "message": f"{model!r} is not an embedding model on this box",
                "available": sorted(EMBED_MODELS),
            },
        )
    model_id = match[0]
    try:
        # In a thread: the load spawns a process and polls it for up to
        # EMBED_STARTUP_TIMEOUT seconds.
        return await asyncio.to_thread(mgr.load_embed_model, model_id)
    except capacity.DeviceInUse as e:
        raise _device_in_use_503(e)
    except capacity.InsufficientCapacity as e:
        raise _capacity_503(e)
    except EmbedBusy as e:
        log.info(f"Refusing a swap to {model_id}: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "embed_busy",
                "message": str(e),
                "resident": next(
                    (n for n, mm in mgr.models.items()
                     if mm.backend == Backend.EMBED),
                    None,
                ),
                "retry_after_s": 30,
            },
            headers={"Retry-After": "30"},
        )
    except RuntimeError as e:
        log.error(f"embed load failed for {model_id}: {e}")
        raise HTTPException(
            status_code=503,
            detail={"error": "embed_unavailable", "message": str(e)},
        )


_whisper_gate = asyncio.Lock()


async def _resolve_whisper(model: str):
    """The transcription model, loaded if it is not already resident.

    Call it inside `_whisper_gate` and claim `in_flight` before releasing.

    Separate from `_resolve_model` on purpose. That one is the chat resolver: it
    substring-matches across three catalogues and falls through to `None` so the
    caller can answer "no such model". Neither behaviour is right here — a
    transcription model cannot serve chat, and a chat model cannot transcribe,
    so the two name spaces are kept apart and each endpoint refuses what the
    other serves.
    """
    match = match_whisper_model(model)
    if match is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unknown_transcription_model",
                "message": f"{model!r} is not a transcription model on this box",
                "available": sorted(WHISPER_MODELS) + sorted(WHISPER_ALIASES),
            },
        )
    model_id = match[0]
    try:
        # In a thread: the load spawns a process and polls it for up to
        # WHISPER_STARTUP_TIMEOUT seconds, and doing that on the event loop
        # would stop every other route for the duration — the same failure the
        # pool's `/state` read caused before it was moved off.
        return await asyncio.to_thread(mgr.load_whisper_model, model_id)
    except capacity.DeviceInUse as e:
        raise _device_in_use_503(e)
    except capacity.InsufficientCapacity as e:
        raise _capacity_503(e)
    except TranscriberBusy as e:
        # Not a fault and not a capacity answer: the box has the memory, the
        # other model is simply mid-request. 503 with Retry-After, because the
        # honest instruction is "ask again shortly", and naming the resident
        # model so a caller who can use it instead does not have to guess.
        log.info(f"Refusing a swap to {model_id}: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "transcriber_busy",
                "message": str(e),
                "resident": next(
                    (n for n, mm in mgr.models.items()
                     if mm.backend == Backend.WHISPER),
                    None,
                ),
                "retry_after_s": 30,
            },
            headers={"Retry-After": "30"},
        )
    except RuntimeError as e:
        log.error(f"whisper load failed for {model_id}: {e}")
        raise HTTPException(
            status_code=503,
            detail={"error": "transcriber_unavailable", "message": str(e)},
        )


async def _spool_upload(file: UploadFile) -> Path:
    """Copy the upload into the spool, bounded, and hand back its path.

    Copied in 1MB chunks and never held whole in memory. Starlette has already
    spooled the body to its own temp file by the time this runs — it keeps at
    most 1MB of a multipart part in RAM and rolls the rest to disk — so this
    bounds the gateway's own footprint and the child's input, and it is NOT a
    defence against a client sending an enormous body. That belongs in front of
    the gateway.

    The limit counts bytes written rather than reading Content-Length, so an
    upload that declares no length — every chunked upload — is bounded too.
    Asserted by test_whisper_routing.py case [oversize-chunked].
    """
    limit = config.WHISPER_MAX_UPLOAD_MB * 1024 * 1024
    config.WHISPER_SPOOL_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "audio").suffix[:16]
    fd, tmp = tempfile.mkstemp(dir=config.WHISPER_SPOOL_DIR, suffix=suffix)
    written = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "error": "audio_too_large",
                            "message": (
                                f"upload exceeds {config.WHISPER_MAX_UPLOAD_MB}MB. "
                                f"Split the audio, or re-encode it: 64kbit/s AAC "
                                f"holds about seven hours in that budget."
                            ),
                            "limit_mb": config.WHISPER_MAX_UPLOAD_MB,
                        },
                    )
                out.write(chunk)
    except BaseException:
        os.unlink(tmp)
        raise
    if written == 0:
        os.unlink(tmp)
        raise HTTPException(
            status_code=400,
            detail={"error": "empty_file", "message": "the uploaded file has no bytes"},
        )
    return Path(tmp)


@app.post("/v1/audio/transcriptions", openapi_extra=QUEUED_CALL)
async def create_transcription(
    file: UploadFile = File(..., description="the audio to transcribe"),
    model: str = Form(WHISPER_DEFAULT),
    language: Optional[str] = Form(None, description="ISO-639-1 code; auto-detected if absent"),
    prompt: Optional[str] = Form(None, description="names and spellings to bias towards"),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
    timestamp_granularities: Optional[list[str]] = Form(None, alias="timestamp_granularities[]"),
    http_request: Request = None,
):
    """OpenAI-shaped speech to text. Multipart `file` + `model`, `{"text": ...}` back.

    Shaped after OpenAI's endpoint rather than after this gateway's own habits,
    because the point of it is that a client already written against that API
    needs no change beyond a base URL — the same reason `/v1/models` exists here.
    `model` therefore defaults, and `whisper-1` resolves: a client that hardcodes
    OpenAI's only model id is not wrong about anything we should make it fix.

    Any format ffmpeg can decode is accepted, which is what makes it useful for a
    walkthrough: the audio track of an .mp4 works as it stands, with no
    demuxing step on the caller's side.
    """
    fmt = (response_format or "json").strip().lower()
    if fmt not in TRANSCRIPTION_FORMATS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unsupported_response_format",
                "message": f"{response_format!r} is not a response format",
                "supported": list(TRANSCRIPTION_FORMATS),
            },
        )

    granularities = {g.strip().lower() for g in (timestamp_granularities or [])}
    unknown = granularities - {"segment", "word"}
    if unknown:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "unsupported_timestamp_granularity",
                "message": f"{sorted(unknown)} is not a timestamp granularity",
                "supported": ["segment", "word"],
            },
        )
    if granularities and fmt != "verbose_json":
        # OpenAI's own rule, and worth keeping rather than quietly widening:
        # there is nowhere in `{"text": ...}` to put a timestamp, so accepting
        # the parameter would be accepting a request we cannot answer.
        raise HTTPException(
            status_code=400,
            detail={
                "error": "granularity_needs_verbose_json",
                "message": (
                    "timestamp_granularities[] requires "
                    "response_format=verbose_json"
                ),
            },
        )
    if fmt == "verbose_json" and not granularities:
        granularities = {"segment"}
    # Only the WORD timings are optional in the decoder. Segments come back from
    # every transcription whether or not anyone asked, which is what lets srt
    # and vtt be rendered without a granularity parameter. Word timings cost a
    # second DTW pass, so they are computed only when they will be returned.
    need_words = "word" in granularities

    if inference_dispatcher is not None:
        return await inference_dispatcher.transcription(file,model,{
            'language':language,'prompt':prompt,'temperature':temperature,
            'format':fmt,'granularities':sorted(granularities)},http_request)

    # Resolve and claim under one lock, with no await between the claim and the
    # release — see `_whisper_gate`. The transcription itself runs outside it, so
    # two callers asking for the SAME model do not serialise on each other.
    async with _whisper_gate:
        mm = await _resolve_whisper(model)
        # `in_flight` is held for the length of the transcription, because this is
        # the first backend here whose single request outlives the idle cooldown.
        # A one-hour walkthrough runs ~7 minutes at the measured 8.6x realtime,
        # COOLDOWN_SECONDS is 300, and `check_cooldowns` would otherwise kill the
        # child mid-sentence and return a 502 for a request that was working. It
        # also stops a swap doing the same thing. `last_used` is stamped at the END
        # of the call — stamped at the start, a long transcription looks idle
        # while it runs.
        mm.in_flight += 1
    try:
        spooled = await _spool_upload(file)
    except BaseException:
        mm.in_flight -= 1
        raise
    try:
        result = await mgr.whisper.transcribe(
            path=str(spooled),
            language=language,
            prompt=prompt,
            temperature=temperature,
            word_timestamps=need_words,
        )
    except WhisperUnavailable as e:
        # The child died or is not answering. `ensure_running` restarts it on
        # the next request; this one is honestly a 503.
        log.error(f"whisper child unreachable: {e}")
        raise HTTPException(
            status_code=503,
            detail={"error": "transcriber_unavailable", "message": str(e)},
        )
    except WhisperFailed as e:
        # 422 from the child is "ffmpeg could not decode this", which is the
        # caller's file and so a 400 to them. Anything else is ours.
        if e.status in (400, 404, 422):
            raise HTTPException(
                status_code=400,
                detail={"error": "undecodable_audio", "message": str(e)},
            )
        log.error(f"whisper child failed ({e.status}): {e}")
        raise HTTPException(
            status_code=502,
            detail={"error": "transcription_failed", "message": str(e)},
        )
    finally:
        mm.in_flight -= 1
        mm.last_used = time.time()
        # The spool is not a store. One unlink, in a finally, whatever happened
        # above — a refusal path that leaves the file behind fills a disk that
        # this box has run to 99% before.
        try:
            spooled.unlink()
        except OSError as e:
            log.warning(f"could not remove {spooled}: {e}")

    return _format_transcription_result(mm,result,fmt,granularities)


# -- Embeddings --
#
# POST /v1/embeddings. The shape is OpenAI's, because that is the shape a
# client already written against it expects, and so the text and image inputs
# sit in ONE array as one caller asks for them.
#
# Two input kinds, both through the same encoder, both in caller order:
#
#   {"model": "siglip-so400m-patch14-384",
#    "input": [
#      {"file_id": 42},          # a plane file, read with the caller's bearer
#      {"text": "a sentence"}     # text
#    ]}
#
# `file_id` reads through /api/v1/files/<id>/raw with the CALLER's bearer, the
# same call the coordinator makes with its own owner credential. The gateway
# never sees the file's bytes before the caller's token has been verified —
# an unauthenticated request is refused by the middleware before this route
# is reached — so there is nothing to re-check here, and the route deliberately
# forwards the header verbatim.

@app.post("/v1/embeddings", openapi_extra=QUEUED_CALL)
async def embeddings(req: EmbeddingRequest, http_request: Request = None):
    """OpenAI-shaped embeddings. One vector per input, in input order."""
    file_inputs = [i for i in req.input if isinstance(i, dict) and "file_id" in i]
    text_inputs = [i for i in req.input if isinstance(i, dict) and "text" in i]

    # A plain string is accepted as a text input — OpenAI's own shape — rather
    # than refusing it and making every existing client fix its body.
    for i in req.input:
        if isinstance(i, str):
            text_inputs.append({"text": i})
    text_inputs = [i for i in text_inputs if "text" in i]

    if not file_inputs and not text_inputs:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "empty_input",
                "message": "input must name at least one file_id or text",
            },
        )

    if len(req.input) > EMBED_MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "batch_too_large",
                "message": f"input asks for {len(req.input)} embeddings; max is {EMBED_MAX_BATCH}",
                "limit": EMBED_MAX_BATCH,
            },
        )

    # Under the queue an embedding waits its turn for the GPU like every other
    # call, rather than answering 503 while somebody else holds it (ticket
    # 1251). A box whose queue does not name the embedding model keeps the
    # direct route below.
    if inference_dispatcher is not None and inference_dispatcher.queues_embedding(req.model):
        return await inference_dispatcher.embedding(req, http_request)

    # Read the inputs FIRST, before any lease. A file the caller cannot read
    # must answer 4xx before a 3.7 GB model boot — the load is the expensive
    # step, and it is the one a bad request must not cost.
    spooled: list[Path] = []
    try:
        raw_paths, raw_texts = await _read_embed_inputs(req.input, http_request, spooled)
    except HTTPException:
        for p in spooled:
            try:
                p.unlink()
            except OSError:
                pass
        raise
    except Exception as e:
        for p in spooled:
            try:
                p.unlink()
            except OSError:
                pass
        raise HTTPException(
            status_code=502,
            detail={"error": "input_unreadable", "message": str(e)},
        )

    # Now the model, inside the gate, with in_flight held for the length of
    # the call — the same rule the transcription route follows. A load failure
    # is also a spool failure: an unreadable file is gone by now, and a load
    # that raises must not leave a 3.7 GB spool behind. The `finally` below
    # unlinks on every path.
    try:
        async with _embed_gate:
            mm = await _resolve_embed(req.model)
            mm.in_flight += 1
    except HTTPException:
        for p in spooled:
            try:
                p.unlink()
            except OSError:
                pass
        raise
    except Exception as e:
        for p in spooled:
            try:
                p.unlink()
            except OSError:
                pass
        raise HTTPException(
            status_code=503,
            detail={"error": "embed_unavailable", "message": str(e)},
        )
    try:
        result = await mgr.embed.embed(
            paths=[str(p) for p in raw_paths], texts=raw_texts
        )
    except EmbedUnavailable as e:
        log.error(f"embed child unreachable: {e}")
        raise HTTPException(
            status_code=503,
            detail={"error": "embed_unavailable", "message": str(e)},
        )
    except EmbedFailed as e:
        if e.status in (400, 404, 422):
            raise HTTPException(
                status_code=400,
                detail={"error": "undecodable_input", "message": str(e)},
            )
        log.error(f"embed child failed ({e.status}): {e}")
        raise HTTPException(
            status_code=502,
            detail={"error": "embed_failed", "message": str(e)},
        )
    finally:
        mm.in_flight -= 1
        mm.last_used = time.time()
        for p in spooled:
            try:
                p.unlink()
            except OSError:
                pass

    kinds = [
        "text" if isinstance(item, str) or "text" in item else "file"
        for item in req.input
    ]
    return _embedding_response(mm.name, kinds, result, sum(len(str(i)) for i in req.input))


def _embedding_response(model_name, kinds, result, usage):
    """The OpenAI-shaped body, in the CALLER's order, not the child's.

    The child returns `paths` and `texts` as two arrays and nothing links them
    to the input entries — that is exactly the order-preservation the shape
    promises, so it is the gateway's job to join them back up. `kinds` is
    "text" or "file" per input entry, in caller order. Shared by the direct
    route and the queued one.
    """
    data = []
    path_iter = iter(result.get("paths") or [])
    text_iter = iter(result.get("texts") or [])
    for kind in kinds:
        vector = next(text_iter) if kind == "text" else next(path_iter)
        data.append({"object": "embedding", "index": len(data), "embedding": vector})

    return {
        "object": "list",
        "model": model_name,
        "data": data,
        "usage": {"prompt_tokens": usage, "total_tokens": usage},
    }


async def _read_embed_inputs(inputs, http_request, spooled):
    """Fetch each plane file with the caller's bearer; spool it; return its path.

    Every file is spooled here, NOT in the child: the child reads a path it was
    given and no body, so the caller's bearer and the spool are both gateway-
    side. A file that cannot be read is a 4xx before the model is loaded —
    an unreadable file must not cost a 3.7 GB model boot.
    """
    raw_paths, raw_texts = [], []
    # The bearer is needed only for plane files. A text-only request never
    # touches the plane, so it must not ask for one — the middleware has
    # already verified the token when auth is enabled.
    needs_file = any(isinstance(i, dict) and "file_id" in i for i in inputs)
    auth = http_request.headers.get("Authorization") if http_request else None
    if needs_file and not auth:
        raise HTTPException(
            status_code=401,
            detail={"error": "missing_bearer", "message": "no Authorization header"},
        )

    config.EMBED_SPOOL_DIR.mkdir(parents=True, exist_ok=True)
    for item in inputs:
        if isinstance(item, str):
            raw_texts.append(item)
            continue
        if "text" in item:
            raw_texts.append(item["text"])
            continue
        if "file_id" not in item:
            raise HTTPException(
                status_code=400,
                detail={"error": "bad_input_entry", "message": "input entries must be a string, {text: ...} or {file_id: ...}"},
            )
        file_id = item["file_id"]
        if type(file_id) is not int or file_id < 1:
            raise HTTPException(
                status_code=400,
                detail={"error": "bad_file_id", "message": "file_id must be a positive integer"},
            )
        raw = await _fetch_file_raw(file_id, auth)
        try:
            fd, tmp = tempfile.mkstemp(dir=config.EMBED_SPOOL_DIR, suffix=".bin")
        except OSError:
            raise HTTPException(
                status_code=502,
                detail={"error": "spool_failed", "message": "could not spool the file"},
            )
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(raw)
        except BaseException:
            try:
                os.close(fd)
            except Exception:
                pass
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise HTTPException(
                status_code=502,
                detail={"error": "spool_failed", "message": "could not spool the file"},
            )
        raw_paths.append(Path(tmp))
        spooled.append(Path(tmp))
    return raw_paths, raw_texts


async def _fetch_file_raw(file_id, auth):
    """Read one plane file with the caller's bearer.

    Exactly the coordinator's read, minus the owner check (this is a caller's
    own file, and the middleware has already verified the token): GET
    /api/v1/files/<id>/raw. Bounded, like every plane read here.
    """
    url = f"{config.SC_BASE}/files/{file_id}/raw"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream(
                "GET", url, headers={"Authorization": auth, "Accept": "application/json"}
            ) as resp:
                if resp.status_code != 200:
                    if resp.status_code in (401, 403):
                        raise HTTPException(
                            status_code=403,
                            detail={"error": "file_not_readable", "message": "the caller did not have access to this file"},
                        )
                    if resp.status_code == 404:
                        raise HTTPException(
                            status_code=404,
                            detail={"error": "file_not_found", "message": "no such plane file"},
                        )
                    raise HTTPException(
                        status_code=502,
                        detail={"error": "file_read_failed", "message": f"plane returned {resp.status_code}"},
                    )
                raw = bytearray()
                async for chunk in resp.aiter_bytes():
                    if len(raw) + len(chunk) > 32 * 1024 * 1024:
                        raise HTTPException(
                            status_code=413,
                            detail={"error": "file_too_large", "message": "file exceeds 32MB"},
                        )
                    raw.extend(chunk)
                return bytes(raw)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail={"error": "file_read_unavailable", "message": str(e)},
        )



def _format_transcription_result(mm, result, fmt, granularities):
    # No `mgr.touch()`: `load_whisper_model` has already counted this request on
    # both the fresh-load and the already-resident path, and touch() counts as
    # well as stamping. The stamp is in the finally above.
    text = (result.get("text") or "").strip()
    segments = result.get("segments") or []
    log.info(
        f"transcribed {result.get('duration')}s with {mm.name} in "
        f"{result.get('transcribe_seconds')}s ({len(text)} chars)"
    )

    if fmt == "text":
        return PlainTextResponse(text + "\n")
    if fmt == "srt":
        return PlainTextResponse(_as_srt(segments), media_type="application/x-subrip")
    if fmt == "vtt":
        return PlainTextResponse(_as_vtt(segments), media_type="text/vtt")
    if fmt == "verbose_json":
        return _as_verbose_json(result, granularities)
    return {"text": text}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=SERVICE_PORT)
