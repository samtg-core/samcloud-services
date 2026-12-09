"""Native oMLX chat transport for the service-owned loopback worker."""
import asyncio
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
import logging
import os
import signal
import socket
import subprocess
import time

import httpx

log = logging.getLogger(__name__)


class PrefillMemoryRejected(Exception):
    """The local worker explicitly rejected this request before generation."""


class ContextLengthRejected(Exception):
    """The local worker rejected a prompt above its context ceiling."""


class ModelMemoryRejected(Exception):
    """oMLX refused to load or schedule the model for lack of memory."""


async def raise_known_rejection(response, protocol='omlx'):
    content_type = response.headers.get('content-type', '').split(';', 1)[0]
    if protocol == 'omlx' and response.status_code == 507 and content_type == 'application/json':
        # oMLX answers 507 only before scheduling: ModelTooLargeError and
        # InsufficientMemoryError from engine_pool.get_engine, or a memory-
        # pressure abort "before scheduling". Nothing was generated.
        raise ModelMemoryRejected()
    if response.status_code != 400 or content_type != 'application/json':
        return
    raw = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=4096):
        if len(raw) + len(chunk) > 8192:
            return
        raw.extend(chunk)
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError):
        return
    if not isinstance(payload, dict):
        return
    error = payload.get('error')
    message = error.get('message') if isinstance(error, dict) else payload.get('detail')
    if not isinstance(message, str):
        return
    if message.startswith('oMLX prefill memory guard rejected this prompt: Prefill would require '):
        raise PrefillMemoryRejected()
    if (isinstance(error, dict) and error.get('code') == 'context_length_exceeded'
            and message == 'prompt exceeds the context window'):
        raise ContextLengthRejected()  # Splash (server/errors.py ContextLengthError)
    match = re.fullmatch(r'Prompt is too long: ([0-9]+) tokens > ([0-9]+) maximum context length', message)
    if match and int(match[1]) > int(match[2]) > 0:
        raise ContextLengthRejected()


@dataclass(frozen=True)
class WorkerBinding:
    """Service-owned worker address and exact inventory identity."""

    port: int
    api_key: str = field(repr=False)
    model: str
    protocol: str = 'omlx'

    def __post_init__(self):
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError('Missing local oMLX worker port')
        if self.protocol not in ('omlx', 'mlx-serve', 'splash'):
            raise ValueError('Unknown local worker protocol')
        if not self.api_key or not self.model:
            raise ValueError('Missing oMLX worker credential or model')


async def model_status(port, api_key, model, *, transport=None):
    """Read this private worker's exact model entry before configuring its chats."""
    if type(port) is not int or not 1 <= port <= 65535 or not api_key:
        raise ValueError('Missing local oMLX backend binding')
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=10) as client:
        response = await client.get(f'http://127.0.0.1:{port}/v1/models/status',
                                    headers={'Authorization': 'Bearer ' + api_key})
        response.raise_for_status()
        rows = [row for row in response.json()['models'] if row['id'] == model]
    if len(rows) != 1:
        raise ValueError('Expected one exact oMLX model in worker inventory')
    return rows[0]


async def worker_status(binding, *, transport=None):
    if binding.protocol == 'omlx':
        return await model_status(binding.port, binding.api_key, binding.model, transport=transport)
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=10) as client:
        response = await client.get(f'http://127.0.0.1:{binding.port}/v1/models',
                                    headers={'Authorization': 'Bearer ' + binding.api_key})
        response.raise_for_status()
    rows = response.json()['data']
    if len(rows) != 1 or rows[0]['id'] != binding.model:
        raise ValueError(f'Expected the configured {binding.protocol} worker model')
    return rows[0]


@asynccontextmanager
async def chat(port, api_key, model, request, *, transport=None, reasoning_levels=None, protocol='omlx'):
    """Keep the backend connection owned until the gateway finishes consuming it."""
    if type(port) is not int or not 1 <= port <= 65535 or not api_key:
        raise ValueError('Missing local oMLX backend binding')
    body = dict(request, model=model)
    if protocol == 'omlx':
        effort = body.pop('reasoning_effort', None)
        template = dict(body.get('chat_template_kwargs') or {})
        if effort is not None:
            if 'reasoning_effort' in template and template['reasoning_effort'] != effort:
                raise ValueError('Conflicting reasoning_effort values')
            template['reasoning_effort'] = effort
            body['chat_template_kwargs'] = template
        effort = template.get('reasoning_effort')
        # oMLX advertises the supported levels in its private model inventory.
        if effort is not None:
            if effort != 'none' and (type(body.get('max_tokens')) is not int or body['max_tokens'] <= 0):
                raise ValueError('reasoning_effort requires a positive integer max_tokens')
            if reasoning_levels is None:
                status = await model_status(port, api_key, model, transport=transport)
                reasoning_levels = status.get('reasoning_levels') or []
            if not isinstance(effort, str) or effort not in reasoning_levels:
                raise ValueError('Unsupported oMLX reasoning_effort')
    elif protocol == 'splash':
        effort = body.pop('reasoning_effort', None)
        if effort is not None:
            template = dict(body.get('chat_template_kwargs') or {})
            if 'reasoning_effort' in template and template['reasoning_effort'] != effort:
                raise ValueError('Conflicting reasoning_effort values')
            template['reasoning_effort'] = effort
            body['chat_template_kwargs'] = template
    elif protocol != 'mlx-serve':
        raise ValueError('Unknown local worker protocol')
    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=None) as client:
        async with client.stream('POST', f'http://127.0.0.1:{port}/v1/chat/completions',
                                 headers={'Authorization': 'Bearer ' + api_key}, json=body) as response:
            await raise_known_rejection(response, protocol)
            response.raise_for_status()
            yield response


async def capture_chat(binding, request, journal, execution_id, *, transport=None):
    """Record one admitted native chat without claiming ownership of its worker.

    The queue caller owns the worker and its lease. An exception here leaves
    completion unconfirmed so that the caller can reconcile worker state.
    """
    from .inference_gateway import StreamCapture

    if not request.get('stream'):
        async with chat(binding.port, binding.api_key, binding.model, dict(request, stream=False),
                        transport=transport, protocol=binding.protocol) as response:
            await response.aread()
            body = response.json()
        choices = body.get('choices') if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices or any(
                not isinstance(choice, dict) or not isinstance(choice.get('message'), dict)
                or choice.get('finish_reason') is None for choice in choices):
            raise RuntimeError('oMLX JSON completion is unconfirmed')
        return {'kind': 'json', 'body': body}

    media_type = 'text/event-stream'
    capture = StreamCapture(journal, execution_id, media_type)
    body = dict(request, stream=True)
    async with chat(binding.port, binding.api_key, binding.model, body,
                    transport=transport, protocol=binding.protocol) as response:
        if response.headers.get('content-type', '').split(';', 1)[0].strip() != media_type:
            raise RuntimeError('Expected an oMLX event stream')
        async for chunk in response.aiter_bytes():
            capture.feed(chunk)
        capture.finish()
        if not capture.saw_done:
            raise RuntimeError('oMLX stream ended before its done marker')
    return {'kind': 'stream', 'event_count': capture.count, 'media_type': media_type}


class QueuedWorker:
    """Serve queued calls using a service-owned worker and its lease manager.

    The lifecycle owns lease acquisition, worker start, and cleanup. It returns
    a WorkerBinding only after admission and must preserve unknown state when
    cleanup cannot be confirmed.
    """

    def __init__(self, model, journal, lifecycle):
        if not model or journal is None or lifecycle is None:
            raise ValueError('Exact model, queue journal and worker lifecycle required')
        self.model = model
        self.journal = journal
        self.lifecycle = lifecycle

    def normalize_request(self, body, native_sampling):
        request = {key: value for key, value in body.items() if value is not None}
        request.update({key: value for key, value in native_sampling.items() if value is not None})
        return request

    async def execute(self, grant, call):
        if grant.get('model') != self.model or not grant.get('active_execution'):
            raise ValueError('Queued execution does not match the worker')
        if call.get('operation') != 'chat' or not isinstance(call.get('body'), dict):
            raise ValueError('oMLX worker requires a chat request')
        execution_id = grant['active_execution']
        binding = await self.lifecycle.acquire(grant)
        if not isinstance(binding, WorkerBinding):
            raise RuntimeError('Worker admission is unconfirmed')
        try:
            result = await capture_chat(binding, call['body'], self.journal, execution_id)
        except (PrefillMemoryRejected, ContextLengthRejected, ModelMemoryRejected) as error:
            from .inference_supervisor import BackendEnded

            await self.lifecycle.finish(grant, binding)
            if isinstance(error, ContextLengthRejected):
                code, detail = 'context_length_exceeded', 'oMLX rejected a prompt above its context limit'
            elif isinstance(error, ModelMemoryRejected):
                code, detail = 'model_memory_rejected', 'oMLX could not load the model in the memory available'
            else:
                code, detail = 'prefill_memory_rejected', 'oMLX rejected prefill because available memory was too low'
            raise BackendEnded({'kind': 'error', 'status': 400, 'code': code, 'detail': detail}) from None
        await self.lifecycle.finish(grant, binding, keep=True)
        return result


@dataclass
class ResidentWorker:
    """A started worker between executions, still owning its exact lease."""

    execution: str
    lease: str
    binding: WorkerBinding
    deadline: float


class ReservedWorkerLifecycle:
    """Keep the exact initial reservation until the worker has stopped.

    keep_alive_seconds=0 starts and stops the worker for every execution. A
    positive value keeps it resident between executions, as an Ollama model
    stays loaded until its cooldown: the next execution for this model, from any
    grant, reuses the same process and lease. The worker is released through the
    same stop -> absent -> reconcile_absent path when it has been idle for
    keep_alive_seconds, when its lease can no longer be renewed, or when the
    capacity source or quiescence asks for it. A resident worker is always in
    exactly one of `active` or `resident`, so the capacity source never sees
    an unowned live process.
    """

    RENEW_RETRY_SECONDS = 30

    def __init__(self, reservations, worker, *, model, resource, service_id,
                 memory_mb, ttl_seconds, keep_alive_seconds=0, renewal=None,
                 renew_margin_seconds=None, clock=time.time, slots=1):
        if (not model or not resource or not service_id or
                type(memory_mb) is not int or memory_mb <= 0 or
                type(ttl_seconds) is not int or ttl_seconds <= 0):
            raise ValueError('A configured model, resource, service and lease size are required')
        if type(keep_alive_seconds) is not int or keep_alive_seconds < 0:
            raise ValueError('keep_alive_seconds must be a non-negative integer')
        if type(slots) is not int or slots < 1:
            raise ValueError('slots must be a positive integer')
        if renew_margin_seconds is None:
            renew_margin_seconds = max(2, ttl_seconds // 4)
        if type(renew_margin_seconds) is not int or not 2 <= renew_margin_seconds < ttl_seconds:
            raise ValueError('renew_margin_seconds must be an integer below the lease TTL')
        self.reservations = reservations
        self.worker = worker
        self.model = model
        self.resource = resource
        self.service_id = service_id
        self.memory_mb = memory_mb
        self.ttl_seconds = ttl_seconds
        self.keep_alive_seconds = keep_alive_seconds
        # Doc 1205 I-3: up to this many executions share the one running
        # process and its one lease. The process stays owned by one of them
        # (worker.execution) while any runs; the last to finish decides
        # whether it stays resident.
        self.slots = slots
        self._stop_wanted = False
        self.renewal = renewal
        self.renew_margin = renew_margin_seconds
        # An execution never starts on a reused worker with less lease left.
        self.reuse_runway = renew_margin_seconds // 2
        self.clock = clock
        self.active = {}
        self.resident = None
        self.initial_lease = None
        self.lease_expiry = None
        self.renewable = False
        self.retry_at = 0.0
        self.lock = asyncio.Lock()
        self.maintenance = None
        self.release_task = None
        self.turn_held = None  # bound to the journal for this worker at startup
        self.on_resident = None  # capacity source hint, bound at startup
        self._wake = None

    def resident_ready(self):
        return self.resident is not None and self._reusable(self.resident, self.clock())

    def _keep_resident(self, resident, now):
        return now < resident.deadline or (self.turn_held is not None and self.turn_held())

    def _reusable(self, resident, now):
        return (self._keep_resident(resident, now) and self.lease_expiry is not None
                and self.lease_expiry - now > self.reuse_runway
                and self.worker.running(resident.execution))

    def joinable(self):
        """A running call's live worker has a free slot for another call (doc 1205 I-3).

        Same process, same lease: the owner's entry must name the live
        process, the lease must have the runway a reused worker needs, and
        fewer than `slots` executions may share it.
        """
        if self.slots < 2 or not self.active or len(self.active) >= self.slots or self.resident is not None:
            return False
        owner = self.worker.execution
        lease, binding = self.active.get(owner, (None, None))
        return (lease is not None and binding is not None and binding is self.worker.binding
                and self.worker.running(owner) and self.lease_expiry is not None
                and self.lease_expiry - self.clock() > self.reuse_runway)

    async def acquire(self, grant):
        execution = grant['active_execution']
        if execution in self.active:
            raise RuntimeError('Execution already owns an oMLX worker')
        async with self.lock:
            if execution in self.active:
                raise RuntimeError('Execution already owns an oMLX worker')
            if self.active and self.slots > 1:
                if not self.joinable():
                    # Before any provider call: the call waits for a fresh
                    # capacity observation, it is not lost or replayed.
                    from .inference_arbiter import CapacityDeferred
                    raise CapacityDeferred('capacity_unavailable')
                # Another slot of the running worker; no start, no new lease.
                self.active[execution] = self.active[self.worker.execution]
                return self.active[execution][1]
            resident, self.resident = self.resident, None
            if resident is not None:
                if self._reusable(resident, self.clock()):
                    # Ownership moves synchronously, before any await.
                    self.worker.transfer(resident.execution, execution)
                    self.active[execution] = (resident.lease, resident.binding)
                    if await self.worker.responsive(execution):
                        self._poke()
                        return resident.binding
                    log.warning('Resident native worker unresponsive model=%s; restarting', self.model)
                    await self._settle(execution, resident.lease, resident.binding)
                else:
                    self.active[resident.execution] = (resident.lease, resident.binding)
                    await self._settle(resident.execution, resident.lease, resident.binding)
            lease = await asyncio.to_thread(
                self.reservations.reserve, self.model, resource=self.resource,
                service_id=self.service_id, memory_mb=self.memory_mb,
                ttl_seconds=self.ttl_seconds)
            if not isinstance(lease, str) or not lease:
                raise RuntimeError('Physical lease admission is unconfirmed')
            self.initial_lease, self.lease_expiry, self.renewable = lease, None, False
            self._stop_wanted = False
            self.active[execution] = (lease, None)
            binding = await self.worker.start(execution, lease)
            if not isinstance(binding, WorkerBinding) or binding is not self.worker.binding:
                raise RuntimeError('Worker startup is unconfirmed')
            self.active[execution] = (lease, binding)
            if self.keep_alive_seconds:
                await self._track(lease)
                self._poke()
            return binding

    async def _track(self, lease):
        """Learn the exact lease expiry; without it the worker is not kept."""
        if self.renewal is not None:
            try:
                self.lease_expiry = await self.renewal.register(lease)
                self.renewable = True
                return
            except Exception:
                log.warning('Native residency renewal unavailable model=%s; '
                            'worker is kept only within its first lease', self.model)
        try:
            row = await asyncio.to_thread(self.reservations.snapshot, self.model)
            if row['lease_id'] != lease or row['state'] != 'handed_off':
                raise ValueError('initial reservation differs from worker lease')
            expiry = datetime.fromisoformat(row['expires_at'].replace('Z', '+00:00'))
            if expiry.tzinfo is None:
                raise ValueError('lease expiry must be timezone-aware')
            self.lease_expiry = expiry.timestamp()
        except Exception:
            self.lease_expiry = None

    async def finish(self, grant, binding, *, keep=False):
        """Stop the worker, or with keep=True leave it resident for reuse.

        Only a confirmed successful completion passes keep=True. Rejections
        and failures keep today's stop -> reconcile behaviour.
        """
        execution = grant['active_execution']
        async with self.lock:
            lease, owned_binding = self.active[execution]
            if owned_binding is not binding:
                raise RuntimeError('Worker identity changed before cleanup')
            if len(self.active) > 1:
                # Other calls still run in the worker's other slots: leave it
                # to them. A stop this call wanted waits for the last one.
                del self.active[execution]
                if self.worker.execution == execution and self.worker.running(execution):
                    self.worker.transfer(execution, next(iter(self.active)))
                self._stop_wanted = self._stop_wanted or not keep
                return
            keep, self._stop_wanted = keep and not self._stop_wanted, False
            now = self.clock()
            if (keep and self.keep_alive_seconds and self.lease_expiry is not None
                    and self.lease_expiry - now > self.reuse_runway
                    and self.worker.running(execution)):
                del self.active[execution]
                self.resident = ResidentWorker(execution, lease, binding, now + self.keep_alive_seconds)
                self._poke()
                if self.on_resident is not None:
                    try:
                        self.on_resident()
                    except Exception:
                        log.warning('Native residency publication incomplete model=%s', self.model)
                return
            await self._settle(execution, lease, binding)

    async def _settle(self, execution, lease, binding):
        await self.worker.stop(execution, binding)
        if await self.worker.absent(execution, binding) is not True:
            raise RuntimeError('Worker cleanup is unconfirmed')
        initial = self.initial_lease if self.initial_lease is not None else lease
        result = await asyncio.to_thread(
            self.reservations.reconcile_absent, self.model,
            confirm_absent=lambda model: model == self.model and self.worker.confirm_absent(binding.model))
        if result.get('lease_id') != initial or result.get('state') != 'retired':
            raise RuntimeError('Exact lease settlement is unconfirmed')
        if self.renewable:
            # A rolled-over successor is not the initial intent's lease.
            await self.renewal.retire(
                lease, confirm_absent=lambda: self.worker.confirm_absent(binding.model))
        del self.active[execution]
        self.initial_lease, self.lease_expiry, self.renewable = None, None, False
        if isinstance(self.worker, LocalWorkerProcess):
            self.worker.settled(execution)

    def _poke(self):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._wake is None:
            self._wake = asyncio.Event()
        self._wake.set()
        if self.maintenance is None or self.maintenance.done():
            self.maintenance = asyncio.create_task(self._maintain())

    def _next_wake(self):
        if self.resident is None and not (self.renewable and self.active):
            return None
        times = []
        if self.resident is not None:
            deadline = self.resident.deadline
            now = self.clock()
            # Once keep-alive elapses, recheck turn ownership without spinning.
            if now >= deadline and self._keep_resident(self.resident, now):
                deadline = now + 1
            times.append(deadline)
        if self.lease_expiry is not None:
            if self.renewable:
                times.append(max(self.lease_expiry - self.renew_margin, self.retry_at))
            elif self.resident is not None:
                times.append(self.lease_expiry - self.reuse_runway)
        return min(times) if times else None

    async def _maintain(self):
        while (wake := self._next_wake()) is not None:
            self._wake.clear()
            delay = wake - self.clock()
            if delay > 0:
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=delay)
                    continue  # state changed; recompute
                except TimeoutError:
                    pass
            try:
                await self.tick()
            except Exception:
                # A failed release leaves the worker owned in `active` and the
                # resource fail-closed; it needs reconciliation, not a retry loop.
                log.warning('Native worker maintenance incomplete model=%s', self.model)
                if self.resident is None:
                    return
                self.retry_at = self.clock() + self.RENEW_RETRY_SECONDS
                await asyncio.sleep(self.RENEW_RETRY_SECONDS)

    async def tick(self):
        """Renew the lease near expiry; release an expired or dead resident worker."""
        async with self.lock:
            now = self.clock()
            resident = self.resident
            if (self.renewable and self.lease_expiry is not None and now >= self.retry_at
                    and self.lease_expiry - now <= self.renew_margin
                    and (resident is None or self._keep_resident(resident, now))):
                await self._renew(now)
                now = self.clock()
            if self.resident is not None and not self._reusable(self.resident, now):
                reason = 'keep_alive' if now >= self.resident.deadline else 'lease_or_process'
                await self._release_resident(reason)

    async def _renew(self, now):
        if self.resident is not None:
            owner, lease, binding = (self.resident.execution, self.resident.lease,
                                     self.resident.binding)
        elif len(self.active) == 1:
            owner, (lease, binding) = next(iter(self.active.items()))
        elif self.active and self.worker.execution in self.active:
            # Executions sharing the worker share its one lease.
            owner = self.worker.execution
            lease, binding = self.active[owner]
        else:
            owner = binding = None
        # Any outcome but success waits before the next attempt.
        self.retry_at = now + self.RENEW_RETRY_SECONDS
        if binding is None or not self.worker.running(owner):
            return
        try:
            successor, expiry = await self.renewal.renew(lease)
        except Exception:
            log.warning('Native residency renewal unconfirmed model=%s; will retry', self.model)
            return
        self.retry_at = 0.0
        self.lease_expiry = expiry
        if self.resident is not None and self.resident.execution == owner:
            self.resident.lease = successor
        elif owner in self.active:
            for execution, (held, shared) in list(self.active.items()):
                if held == lease:
                    self.active[execution] = (successor, shared)

    async def _release_resident(self, reason):
        resident, self.resident = self.resident, None
        # Visible as owned for the whole stop/reconcile, exactly like finish().
        self.active[resident.execution] = (resident.lease, resident.binding)
        log.info('Releasing resident native worker model=%s reason=%s', self.model, reason)
        await self._settle(resident.execution, resident.lease, resident.binding)

    async def release_resident(self, reason):
        """Stop an idle resident worker now. Returns True if one was released."""
        async with self.lock:
            if self.resident is None:
                return False
            try:
                await self._release_resident(reason)
            finally:
                self._poke()
            return True

    def request_release(self, reason):
        """Capacity-source hint: another model needs this room. Never blocks."""
        if self.resident is None or (self.release_task is not None and not self.release_task.done()):
            return self.release_task
        self.release_task = asyncio.create_task(self.release_resident(reason))
        def finished(done):
            if not done.cancelled() and done.exception() is not None:
                log.warning('Resident native worker release unconfirmed model=%s', self.model)
        self.release_task.add_done_callback(finished)
        return self.release_task


class LocalWorkerProcess:
    """Run one service-configured foreground process and track its exact exit."""

    def __init__(self, binding, command, *, env, output, keep_alive_seconds=None):
        if not isinstance(binding, WorkerBinding) or not command:
            raise ValueError('Exact worker binding and launch command required')
        if keep_alive_seconds is not None and (type(keep_alive_seconds) is not int or keep_alive_seconds < 0):
            raise ValueError('keep_alive_seconds must be a non-negative integer')
        # None: the service default chosen at startup. 0: stop after every call.
        self.keep_alive_seconds = keep_alive_seconds
        self.binding = binding
        self.command = tuple(command)
        self.env = dict(env)
        self.output = output
        self.execution = None
        self.process = None

    def inference_profile(self):
        """Compare model, engine and launch options independently of replica location."""
        args = iter(self.command)
        profile = []
        for arg in args:
            profile.append(arg)
            if arg in ('--port', '--cache-dir'):
                if next(args, None) is None:
                    raise ValueError('worker launch option requires a value')
        return self.binding.protocol, self.binding.model, tuple(profile)

    async def start(self, execution, lease):
        if not lease or self.execution is not None:
            raise RuntimeError('Worker already owned or lease missing')
        self.execution = execution
        self.process = await asyncio.create_subprocess_exec(
            *self.command, env=self.env, stdin=asyncio.subprocess.DEVNULL,
            stdout=self.output, stderr=asyncio.subprocess.STDOUT,
            start_new_session=self.binding.protocol == 'splash')
        for _ in range(120):
            if self.process.returncode is not None:
                raise RuntimeError('oMLX worker exited during startup')
            try:
                await worker_status(self.binding)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                await asyncio.sleep(0.5)
                continue
            if self.process.returncode is None:
                return self.binding
            raise RuntimeError('oMLX worker exited during inventory check')
        raise RuntimeError('oMLX worker readiness unconfirmed')

    def running(self, execution):
        return (execution is not None and execution == self.execution
                and self.process is not None and self.process.returncode is None)

    async def responsive(self, execution):
        """A resident worker answers its exact inventory before it is reused."""
        if not self.running(execution):
            return False
        try:
            await worker_status(self.binding)
        except Exception:
            return False
        return self.running(execution)

    def transfer(self, previous, execution):
        """Hand a live resident worker to the next execution, without a restart."""
        if not execution or not self.running(previous):
            raise RuntimeError('Only a live resident worker can change owner')
        self.execution = execution

    async def stop(self, execution, binding):
        if execution != self.execution or binding is not self.binding or self.process is None:
            raise RuntimeError('Worker identity changed before stop')
        if self.process.returncode is None:
            try:
                if binding.protocol == 'splash':
                    os.killpg(self.process.pid, signal.SIGTERM)
                else:
                    self.process.terminate()
            except ProcessLookupError:
                pass
        await self.process.wait()

    async def absent(self, execution, binding):
        return execution == self.execution and binding is self.binding and self.confirm_absent(binding.model)

    def confirm_absent(self, model):
        if model != self.binding.model:
            return False
        if self.process is None and self.execution is None:
            return self.observed_absent()
        if self.process is None or self.process.returncode is None:
            return False
        if self.binding.protocol != 'splash':
            return True
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def observed_absent(self):
        """Absence of a worker this process never started (after a restart or crash).

        With no process handle there is no exit status to read, so absence is
        observed: nothing listens on the worker's port and no process runs the
        worker's executable. Any error, a listener or a matching process is
        "not confirmed", which keeps the model and its saved lease fail-closed.
        """
        try:
            with socket.create_connection(('127.0.0.1', self.binding.port), timeout=1):
                return False
        except ConnectionRefusedError:
            pass
        except OSError:
            return False
        try:
            listed = subprocess.run(['ps', '-axww', '-o', 'command='], capture_output=True, text=True,
                                    timeout=10, check=True).stdout
        except Exception:
            return False
        executable = self.command[0]
        return not any(line.strip().startswith(executable) for line in listed.splitlines())

    def settled(self, execution):
        if execution != self.execution or not self.confirm_absent(self.binding.model):
            raise RuntimeError('Cannot forget a live or unidentified worker')
        self.execution = None
        self.process = None
