"""Native oMLX chat transport for the service-owned loopback worker."""
import asyncio
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
import signal

import httpx


class PrefillMemoryRejected(Exception):
    """The local worker explicitly rejected this request before generation."""


class ContextLengthRejected(Exception):
    """The local worker rejected a prompt above its context ceiling."""


async def raise_known_rejection(response):
    if response.status_code != 400 or response.headers.get('content-type', '').split(';', 1)[0] != 'application/json':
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
            await raise_known_rejection(response)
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
        except (PrefillMemoryRejected, ContextLengthRejected) as error:
            from .inference_supervisor import BackendEnded

            await self.lifecycle.finish(grant, binding)
            if isinstance(error, ContextLengthRejected):
                code, detail = 'context_length_exceeded', 'oMLX rejected a prompt above its context limit'
            else:
                code, detail = 'prefill_memory_rejected', 'oMLX rejected prefill because available memory was too low'
            raise BackendEnded({'kind': 'error', 'status': 400, 'code': code, 'detail': detail}) from None
        await self.lifecycle.finish(grant, binding)
        return result


class ReservedWorkerLifecycle:
    """Keep the exact initial reservation until the worker has stopped."""

    def __init__(self, reservations, worker, *, model, resource, service_id,
                 memory_mb, ttl_seconds):
        if (not model or not resource or not service_id or
                type(memory_mb) is not int or memory_mb <= 0 or
                type(ttl_seconds) is not int or ttl_seconds <= 0):
            raise ValueError('A configured model, resource, service and lease size are required')
        self.reservations = reservations
        self.worker = worker
        self.model = model
        self.resource = resource
        self.service_id = service_id
        self.memory_mb = memory_mb
        self.ttl_seconds = ttl_seconds
        self.active = {}

    async def acquire(self, grant):
        execution = grant['active_execution']
        if execution in self.active:
            raise RuntimeError('Execution already owns an oMLX worker')
        lease = await asyncio.to_thread(
            self.reservations.reserve, self.model, resource=self.resource,
            service_id=self.service_id, memory_mb=self.memory_mb,
            ttl_seconds=self.ttl_seconds)
        if not isinstance(lease, str) or not lease:
            raise RuntimeError('Physical lease admission is unconfirmed')
        self.active[execution] = (lease, None)
        binding = await self.worker.start(execution, lease)
        if not isinstance(binding, WorkerBinding) or binding is not self.worker.binding:
            raise RuntimeError('Worker startup is unconfirmed')
        self.active[execution] = (lease, binding)
        return binding

    async def finish(self, grant, binding):
        execution = grant['active_execution']
        lease, owned_binding = self.active[execution]
        if owned_binding is not binding:
            raise RuntimeError('Worker identity changed before cleanup')
        await self.worker.stop(execution, binding)
        if await self.worker.absent(execution, binding) is not True:
            raise RuntimeError('Worker cleanup is unconfirmed')
        result = await asyncio.to_thread(
            self.reservations.reconcile_absent, self.model,
            confirm_absent=lambda model: model == self.model and self.worker.confirm_absent(binding.model))
        if result.get('lease_id') != lease or result.get('state') != 'retired':
            raise RuntimeError('Exact lease settlement is unconfirmed')
        del self.active[execution]
        if isinstance(self.worker, LocalWorkerProcess):
            self.worker.settled(execution)


class LocalWorkerProcess:
    """Run one service-configured foreground process and track its exact exit."""

    def __init__(self, binding, command, *, env, output):
        if not isinstance(binding, WorkerBinding) or not command:
            raise ValueError('Exact worker binding and launch command required')
        self.binding = binding
        self.command = tuple(command)
        self.env = dict(env)
        self.output = output
        self.execution = None
        self.process = None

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
        if model != self.binding.model or self.process is None or self.process.returncode is None:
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

    def settled(self, execution):
        if execution != self.execution or not self.confirm_absent(self.binding.model):
            raise RuntimeError('Cannot forget a live or unidentified worker')
        self.execution = None
        self.process = None
