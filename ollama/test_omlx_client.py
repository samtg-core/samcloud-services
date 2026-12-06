import json
import unittest

import httpx

from ollama.omlx_client import chat


class NativeTransportTest(unittest.IsolatedAsyncioTestCase):
    async def test_non_streaming_completion_keeps_json_result_mode(self):
        from ollama.omlx_client import WorkerBinding, capture_chat

        binding = WorkerBinding(port=15123, api_key='fixture', model='inkling')
        payload = {'choices': [{'message': {'role': 'assistant', 'content': 'summary'},
                                'finish_reason': 'stop'}]}

        def handle(request):
            self.assertIs(json.loads(request.content)['stream'], False)
            return httpx.Response(200, json=payload if confirmed else {'choices': []})

        for confirmed in (True, False):
            call = capture_chat(binding, {'stream': False}, None, 'execution',
                                transport=httpx.MockTransport(handle))
            if confirmed:
                self.assertEqual(await call, {'kind': 'json', 'body': payload})
            else:
                with self.assertRaisesRegex(RuntimeError, 'JSON completion is unconfirmed'):
                    await call

    async def test_non_streaming_completion_uses_bound_worker_protocol(self):
        from ollama.omlx_client import WorkerBinding, capture_chat

        payload = {'choices': [{'message': {'role': 'assistant', 'content': 'summary'},
                                'finish_reason': 'stop'}]}
        for protocol in ('splash', 'mlx-serve'):
            with self.subTest(protocol=protocol):
                binding = WorkerBinding(port=15123, api_key='fixture', model='inkling',
                                        protocol=protocol)

                def handle(request):
                    self.assertEqual((request.method, request.url.path),
                                     ('POST', '/v1/chat/completions'))
                    expected = {'model': 'inkling', 'stream': False}
                    if protocol == 'splash':
                        expected['chat_template_kwargs'] = {'reasoning_effort': 'low'}
                    else:
                        expected['reasoning_effort'] = 'low'
                    self.assertEqual(json.loads(request.content), expected)
                    return httpx.Response(200, json=payload)

                result = await capture_chat(
                    binding, {'stream': False, 'reasoning_effort': 'low'}, None, 'execution',
                    transport=httpx.MockTransport(handle))
                self.assertEqual(result, {'kind': 'json', 'body': payload})

    async def test_worker_distinguishes_prefill_rejection_from_ambiguous_failure(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from ollama.inference_supervisor import BackendEnded
        from ollama.omlx_client import (ContextLengthRejected, ModelMemoryRejected, PrefillMemoryRejected,
                                         QueuedWorker, WorkerBinding)

        message = 'oMLX prefill memory guard rejected this prompt: Prefill would require more memory'
        for response_status, error, exc in ((400, message, PrefillMemoryRejected),
                                            (400, 'Prompt is too long: 66205 tokens > 65536 maximum context length', ContextLengthRejected),
                                            (400, 'Unknown error', httpx.HTTPStatusError),
                                            (507, "Model 'Inkling-2-Mini-oQ4e-mtp' (16.47GB) does not fit under the dynamic memory ceiling (12.47GB)", ModelMemoryRejected),
                                            (500, message, httpx.HTTPStatusError)):
            with self.subTest(response_status=response_status, error=error):
                def handle(_):
                    return httpx.Response(response_status, json={'detail': error})

                with self.assertRaises(exc):
                    async with chat(15123, 'fixture', 'inkling', {},
                                    transport=httpx.MockTransport(handle)):
                        self.fail('Rejected request opened a stream')

        # Splash answers in OpenAI's error dialect; only its exact refusal is settled.
        splash = {'message': 'prompt exceeds the context window', 'type': 'invalid_request_error',
                  'code': 'context_length_exceeded'}
        for body, exc in (({'error': splash}, ContextLengthRejected),
                          ({'error': dict(splash, code='invalid_request_error')}, httpx.HTTPStatusError),
                          ({'error': dict(splash, message='other')}, httpx.HTTPStatusError)):
            with self.subTest(splash=body):
                def handle(_, body=body):
                    return httpx.Response(400, json=body)

                with self.assertRaises(exc):
                    async with chat(15123, 'fixture', 'inkling', {}, protocol='splash',
                                    transport=httpx.MockTransport(handle)):
                        self.fail('Rejected request opened a stream')

        # Only oMLX's 507 is a known pre-scheduling refusal; another protocol's stays unknown.
        def insufficient(_):
            return httpx.Response(507, json={'detail': 'out of memory'})
        for protocol, exc in (('omlx', ModelMemoryRejected), ('splash', httpx.HTTPStatusError),
                              ('mlx-serve', httpx.HTTPStatusError)):
            with self.subTest(protocol=protocol):
                with self.assertRaises(exc):
                    async with chat(15123, 'fixture', 'inkling', {}, protocol=protocol,
                                    transport=httpx.MockTransport(insufficient)):
                        self.fail('Rejected request opened a stream')

        binding = WorkerBinding(port=15123, api_key='fixture', model='inkling')
        lifecycle = SimpleNamespace(acquire=AsyncMock(return_value=binding), finish=AsyncMock())
        worker = QueuedWorker('inkling', object(), lifecycle)
        grant = {'model': 'inkling', 'active_execution': 'execution'}
        with patch('ollama.omlx_client.capture_chat', side_effect=PrefillMemoryRejected):
            with self.assertRaises(BackendEnded) as raised:
                await worker.execute(grant, {'operation': 'chat', 'body': {}})
        self.assertEqual(raised.exception.result['code'], 'prefill_memory_rejected')
        lifecycle.finish.assert_awaited_once_with(grant, binding)

        # A load refusal ends the call and retires the worker, as Wafer's
        # 1 Dec 507 should have (task 1799), instead of leaving it uncertain.
        lifecycle.finish.reset_mock()
        with patch('ollama.omlx_client.capture_chat', side_effect=ModelMemoryRejected):
            with self.assertRaises(BackendEnded) as raised:
                await worker.execute(grant, {'operation': 'chat', 'body': {}})
        self.assertEqual(raised.exception.result['code'], 'model_memory_rejected')
        self.assertEqual(raised.exception.result['status'], 400)
        lifecycle.finish.assert_awaited_once_with(grant, binding)
        lifecycle.finish.reset_mock()
        with patch('ollama.omlx_client.capture_chat', side_effect=ContextLengthRejected):
            with self.assertRaises(BackendEnded) as raised:
                await worker.execute(grant, {'operation': 'chat', 'body': {}})
        self.assertEqual(raised.exception.result['code'], 'context_length_exceeded')
        lifecycle.finish.assert_awaited_once_with(grant, binding)

    async def test_tool_result_and_stream_pass_through(self):
        body = dict(model='offering', messages=[dict(role='tool', tool_call_id='call1', content='ok')],
                    tools=[dict(type='function', function=dict(name='read'))],
                    stream=True, stream_options={'include_usage': True},
                    reasoning_effort='medium', max_tokens=8192)
        frames = b'data: {"choices":[{"delta":{"reasoning_content":"a"}}]}\n\ndata: [DONE]\n\n'

        def handle(request):
            if request.method == 'GET':
                self.assertEqual(request.url.path, '/v1/models/status')
                return httpx.Response(200, json={'models': [{'id': 'bound-model', 'reasoning_levels': ['medium']}]})
            self.assertEqual(str(request.url), 'http://127.0.0.1:15123/v1/chat/completions')
            self.assertEqual(request.headers['authorization'], 'Bearer private')
            payload = json.loads(request.content)
            expected = dict(body, model='bound-model', chat_template_kwargs={'reasoning_effort': 'medium'})
            del expected['reasoning_effort']
            self.assertEqual(payload, expected)
            return httpx.Response(200, content=frames)

        async with chat(15123, 'private', 'bound-model', body,
                        transport=httpx.MockTransport(handle)) as response:
            self.assertEqual(await response.aread(), frames)
        self.assertTrue(response.is_closed)
        self.assertNotIn('chat_template_kwargs', body)

    async def test_mlx_serve_uses_exact_inventory_and_top_level_effort(self):
        from ollama.omlx_client import WorkerBinding, worker_status

        binding = WorkerBinding(15123, 'private', 'bound-model', 'mlx-serve')
        paths = []

        def handle(request):
            paths.append(request.url.path)
            self.assertEqual(request.headers['authorization'], 'Bearer private')
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [{'id': 'bound-model'}]})
            self.assertEqual(json.loads(request.content), {
                'model': 'bound-model', 'reasoning_effort': 'medium', 'max_tokens': 16384,
            })
            return httpx.Response(200, content=b'data: [DONE]\n\n')

        transport = httpx.MockTransport(handle)
        self.assertEqual(await worker_status(binding, transport=transport), {'id': 'bound-model'})
        async with chat(15123, 'private', 'bound-model',
                        {'reasoning_effort': 'medium', 'max_tokens': 16384},
                        transport=transport, protocol='mlx-serve') as response:
            self.assertIn(b'[DONE]', await response.aread())
        self.assertEqual(paths, ['/v1/models', '/v1/chat/completions'])
        mismatch = httpx.MockTransport(lambda _: httpx.Response(200, json={'data': [{'id': 'wrong'}]}))
        with self.assertRaisesRegex(ValueError, 'configured mlx-serve worker'):
            await worker_status(binding, transport=mismatch)

    async def test_template_effort_requires_budget_too(self):
        with self.assertRaisesRegex(ValueError, 'positive integer max_tokens'):
            async with chat(15123, 'private', 'bound-model',
                            dict(chat_template_kwargs={'reasoning_effort': 'medium'})):
                self.fail('Invalid request reached backend')

    async def test_native_model_advertised_reasoning_levels(self):
        captured = []
        def handle(request):
            captured.append(json.loads(request.content)['chat_template_kwargs'])
            return httpx.Response(200, json={})

        levels = ['low', 'medium', 'high', 'xhigh', 'max']
        async with chat(15123, 'private', 'inkling', dict(reasoning_effort='max', max_tokens=8192),
                        reasoning_levels=levels, transport=httpx.MockTransport(handle)):
            pass
        self.assertEqual(captured, [{'reasoning_effort': 'max'}])
        for budget in (None, True, 0, '8192'):
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                async with chat(15123, 'private', 'inkling', dict(reasoning_effort='max', max_tokens=budget),
                                reasoning_levels=levels):
                    self.fail('Invalid budget reached backend')
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            async with chat(15123, 'private', 'other', dict(reasoning_effort='max', max_tokens=8192),
                            reasoning_levels=['low', 'high']):
                self.fail('Unadvertised level reached backend')

    async def test_capture_requires_finish_frame_and_done_marker(self):
        from types import SimpleNamespace

        from ollama.omlx_client import WorkerBinding, capture_chat

        binding = WorkerBinding(port=15123, api_key='fixture', model='inkling')
        tool_finish = 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        done = 'data: [DONE]\n\n'

        for wire, error in [(tool_finish + done, None), (tool_finish, 'done marker'),
                            (done, 'no terminal completion')]:
            with self.subTest(error=error):
                events = []
                journal = SimpleNamespace(
                    append_event=lambda execution, frame, terminal:
                    events.append((execution, frame, terminal)))
                transport = httpx.MockTransport(lambda _: httpx.Response(
                    200, headers={'content-type': 'text/event-stream'},
                    content=wire.encode()))
                call = capture_chat(binding, {'stream': True}, journal, 'execution', transport=transport)
                if error:
                    with self.assertRaisesRegex(RuntimeError, error):
                        await call
                else:
                    result = await call
                    self.assertEqual(result['event_count'], 2)
                self.assertTrue(all(execution == 'execution' and terminal
                                    for execution, _, terminal in events))
                self.assertEqual(''.join(frame for _, frame, _ in events), wire)

    async def test_worker_uses_admitted_lease_and_releases_only_after_exit(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock

        from ollama.omlx_client import ReservedWorkerLifecycle, WorkerBinding

        binding = WorkerBinding(port=15123, api_key='fixture', model='inventory-model')
        worker = SimpleNamespace(
            binding=binding, start=AsyncMock(return_value=binding),
            stop=AsyncMock(), absent=AsyncMock(return_value=False),
            confirm_absent=Mock(return_value=False))
        reservations = SimpleNamespace(
            reserve=Mock(return_value='exact-lease'),
            reconcile_absent=Mock(return_value={'lease_id': 'exact-lease', 'state': 'retired'}))
        lifecycle = ReservedWorkerLifecycle(
            reservations, worker, model='public-offering', resource='gpu',
            service_id='model-service', memory_mb=61440, ttl_seconds=600)
        grant = {'active_execution': 'execution'}
        self.assertIs(await lifecycle.acquire(grant), binding)
        worker.start.assert_awaited_once_with('execution', 'exact-lease')
        with self.assertRaisesRegex(RuntimeError, 'cleanup is unconfirmed'):
            await lifecycle.finish(grant, binding)
        reservations.reconcile_absent.assert_not_called()
        worker.absent.return_value = True
        await lifecycle.finish(grant, binding)
        reservations.reconcile_absent.assert_called_once()
        self.assertEqual(lifecycle.active, {})


class FakeNativeWorker:
    """Records starts/stops; a live 'process' until stopped."""

    def __init__(self, binding):
        from types import SimpleNamespace
        self.binding, self.execution, self.calls = binding, None, []
        self.process = None
        self._ns = SimpleNamespace

    async def start(self, execution, lease):
        self.calls.append(('start', execution, lease))
        self.execution, self.process = execution, self._ns(returncode=None, pid=4242)
        return self.binding

    async def stop(self, execution, binding):
        self.calls.append(('stop', execution))
        self.process.returncode = -15

    async def absent(self, execution, binding):
        return execution == self.execution and self.confirm_absent(binding.model)

    def confirm_absent(self, model):
        return self.process is not None and self.process.returncode is not None

    def running(self, execution):
        return (execution is not None and execution == self.execution
                and self.process is not None and self.process.returncode is None)

    async def responsive(self, execution):
        return self.running(execution)

    def transfer(self, previous, execution):
        assert self.running(previous)
        self.calls.append(('transfer', previous, execution))
        self.execution = execution

    def starts(self):
        return [call for call in self.calls if call[0] == 'start']

    def stops(self):
        return [call for call in self.calls if call[0] == 'stop']


class NativeResidencyTest(unittest.IsolatedAsyncioTestCase):
    def lifecycle(self, keep_alive=300, renewal=None, ttl=3600):
        from datetime import datetime, timezone
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ollama.omlx_client import ReservedWorkerLifecycle, WorkerBinding

        self.now = 1_000_000.0
        self.binding = WorkerBinding(port=15123, api_key='fixture', model='inventory', protocol='splash')
        self.worker = FakeNativeWorker(self.binding)
        self.leases = iter(f'lease-{n}' for n in range(1, 10))
        self.order = []
        self.current = None

        def reserve(*args, **kwargs):
            self.current = next(self.leases)
            self.expires = self.now + ttl
            return self.current

        def snapshot(model):
            return {'lease_id': self.current, 'state': 'handed_off',
                    'expires_at': datetime.fromtimestamp(self.expires, timezone.utc).isoformat()}

        def reconcile(model, *, confirm_absent):
            self.order.append(('reconcile', self.worker.process.returncode))
            assert confirm_absent(model) is True
            return {'lease_id': self.current, 'state': 'retired'}

        self.reservations = SimpleNamespace(reserve=Mock(side_effect=reserve),
                                            snapshot=Mock(side_effect=snapshot),
                                            reconcile_absent=Mock(side_effect=reconcile))
        lifecycle = ReservedWorkerLifecycle(
            self.reservations, self.worker, model='splash-offering', resource='gpu',
            service_id='model-service', memory_mb=61440, ttl_seconds=ttl,
            keep_alive_seconds=keep_alive, renewal=renewal, clock=lambda: self.now)
        self.addAsyncCleanup(self.stop_maintenance, lifecycle)
        return lifecycle

    async def stop_maintenance(self, lifecycle):
        if lifecycle.maintenance is not None and not lifecycle.maintenance.done():
            lifecycle.maintenance.cancel()

    async def call(self, lifecycle, execution, *, keep=True):
        grant = {'active_execution': execution}
        binding = await lifecycle.acquire(grant)
        self.now += 20  # inference
        await lifecycle.finish(grant, binding, keep=keep)
        self.now += 8   # tool round

    async def test_keep_alive_zero_starts_and_stops_every_execution(self):
        lifecycle = self.lifecycle(keep_alive=0)
        await self.call(lifecycle, 'one')
        await self.call(lifecycle, 'two')
        self.assertEqual(self.reservations.reserve.call_count, 2)
        self.assertEqual(len(self.worker.starts()), 2)
        self.assertEqual(len(self.worker.stops()), 2)
        self.assertIsNone(lifecycle.resident)

    async def test_executions_from_different_grants_reuse_one_resident_worker(self):
        lifecycle = self.lifecycle()
        for execution in ('turn-a-1', 'turn-b-1', 'turn-a-2'):
            await self.call(lifecycle, execution)
        self.assertEqual(self.reservations.reserve.call_count, 1)
        self.assertEqual(self.worker.starts(), [('start', 'turn-a-1', 'lease-1')])
        self.assertEqual(self.worker.stops(), [])
        self.assertEqual((lifecycle.resident.execution, lifecycle.resident.lease), ('turn-a-2', 'lease-1'))
        self.reservations.reconcile_absent.assert_not_called()

    async def test_keep_alive_idle_stops_then_settles_the_exact_lease(self):
        lifecycle = self.lifecycle(keep_alive=300)
        await self.call(lifecycle, 'one')
        await lifecycle.tick()
        self.assertIsNotNone(lifecycle.resident)  # still inside keep-alive
        self.now += 300
        await lifecycle.tick()
        self.assertIsNone(lifecycle.resident)
        self.assertEqual(lifecycle.active, {})
        self.assertEqual(self.worker.stops(), [('stop', 'one')])
        # reconcile_absent ran only after the process had exited
        self.assertEqual(self.order, [('reconcile', -15)])

    async def test_slow_tool_holds_worker_through_keep_alive_and_lease_renewal(self):
        from unittest.mock import AsyncMock
        renewal = AsyncMock()
        lifecycle = self.lifecycle(renewal=renewal, ttl=600)
        renewal.register.side_effect = lambda lease: self.now + 600
        renewal.renew.side_effect = lambda lease: ('lease-1b', self.now + 600)
        lifecycle.turn_held = lambda: True
        await self.call(lifecycle, 'first')
        self.now += 480
        self.assertTrue(lifecycle.resident_ready())
        await lifecycle.tick()
        renewal.renew.assert_awaited_once_with('lease-1')
        self.assertGreater(lifecycle._next_wake(), self.now)
        await self.call(lifecycle, 'continuation')
        self.assertEqual(len(self.worker.starts()), 1)
        self.now += 480
        lifecycle.turn_held = lambda: False
        await lifecycle.tick()
        self.assertIsNone(lifecycle.resident)
        self.assertEqual(len(self.worker.stops()), 1)

    async def test_rejection_and_failure_paths_still_stop(self):
        from unittest.mock import patch
        from ollama.inference_supervisor import BackendEnded
        from ollama.omlx_client import PrefillMemoryRejected, QueuedWorker

        lifecycle = self.lifecycle()
        queued = QueuedWorker('splash-offering', object(), lifecycle)
        grant = {'model': 'splash-offering', 'active_execution': 'rejected'}
        with patch('ollama.omlx_client.capture_chat', side_effect=PrefillMemoryRejected):
            with self.assertRaises(BackendEnded):
                await queued.execute(grant, {'operation': 'chat', 'body': {}})
        self.assertEqual(self.worker.stops(), [('stop', 'rejected')])
        self.assertIsNone(lifecycle.resident)
        # A dead resident worker is never reused: it is settled and restarted.
        await self.call(lifecycle, 'one')
        self.worker.process.returncode = 1
        await self.call(lifecycle, 'two')
        self.assertEqual([call[1] for call in self.worker.starts()], ['rejected', 'one', 'two'])

    async def test_no_reuse_when_the_unrenewable_lease_nears_expiry(self):
        lifecycle = self.lifecycle(ttl=3600)
        await self.call(lifecycle, 'one')
        self.now = self.expires - lifecycle.reuse_runway  # within keep-alive? push deadline too
        lifecycle.resident.deadline = self.now + 300
        await self.call(lifecycle, 'two')
        self.assertEqual([call[1:] for call in self.worker.starts()],
                         [('one', 'lease-1'), ('two', 'lease-2')])
        self.assertEqual(self.worker.stops(), [('stop', 'one')])

    async def test_renewal_keeps_a_busy_worker_past_its_original_ttl(self):
        from unittest.mock import AsyncMock
        renewal = AsyncMock()
        lifecycle = self.lifecycle(ttl=600, renewal=renewal)
        renewal.register.side_effect = lambda lease: self.now + 600
        renewal.renew.side_effect = lambda lease: ('lease-1b', self.now + 600)
        grant = {'active_execution': 'long'}
        binding = await lifecycle.acquire(grant)
        original = self.now + 600
        self.now = original - lifecycle.renew_margin + 1  # mid-execution, near expiry
        await lifecycle.tick()
        renewal.renew.assert_awaited_once_with('lease-1')
        self.assertEqual(lifecycle.active['long'], ('lease-1b', self.binding))
        self.now = original + 60  # past the first lease
        await lifecycle.finish(grant, binding, keep=True)
        self.assertEqual(lifecycle.resident.lease, 'lease-1b')
        await self.call(lifecycle, 'next')
        self.assertEqual(len(self.worker.starts()), 1)
        self.assertEqual(self.worker.stops(), [])
        self.now += 400
        await lifecycle.tick()
        renewal.retire.assert_awaited_once()
        self.assertEqual(renewal.retire.await_args.args, ('lease-1b',))

    async def test_resident_worker_is_released_on_request_and_quiesce(self):
        lifecycle = self.lifecycle()
        await self.call(lifecycle, 'one')
        await lifecycle.request_release('capacity_for_other_model')
        self.assertIsNone(lifecycle.resident)
        self.assertEqual(self.worker.stops(), [('stop', 'one')])
        self.assertFalse(await lifecycle.release_resident('quiesce'))


class NativeProcessGroupTest(unittest.IsolatedAsyncioTestCase):
    async def test_keep_alive_retirement_exits_the_real_process_group_before_settlement(self):
        from datetime import datetime, timezone
        import os
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock, patch
        from ollama.omlx_client import LocalWorkerProcess, ReservedWorkerLifecycle, WorkerBinding

        now = [1_000_000.0]
        binding = WorkerBinding(port=15123, api_key='fixture', model='inventory', protocol='splash')
        worker = LocalWorkerProcess(binding, ['/bin/sleep', '60'], env={}, output=None)
        seen = []

        def reconcile(model, *, confirm_absent):
            pid = worker.process.pid
            with self.assertRaises(ProcessLookupError):
                os.killpg(pid, 0)
            seen.append(confirm_absent(model))
            return {'lease_id': 'lease-1', 'state': 'retired'}

        reservations = SimpleNamespace(
            reserve=Mock(return_value='lease-1'),
            snapshot=Mock(return_value={'lease_id': 'lease-1', 'state': 'handed_off',
                'expires_at': datetime.fromtimestamp(now[0] + 3600, timezone.utc).isoformat()}),
            reconcile_absent=Mock(side_effect=reconcile))
        lifecycle = ReservedWorkerLifecycle(
            reservations, worker, model='splash-offering', resource='gpu', service_id='svc',
            memory_mb=1024, ttl_seconds=3600, keep_alive_seconds=300, clock=lambda: now[0])
        with patch('ollama.omlx_client.worker_status', AsyncMock(return_value={'id': 'inventory'})):
            for execution in ('one', 'two'):
                grant = {'active_execution': execution}
                await lifecycle.acquire(grant)
                pid = worker.process.pid
                await lifecycle.finish(grant, binding, keep=True)
            self.assertEqual(reservations.reserve.call_count, 1)
            self.assertEqual(worker.process.pid, pid)
            os.killpg(pid, 0)  # group still alive while resident
            now[0] += 301
            await lifecycle.tick()
        if lifecycle.maintenance is not None:
            lifecycle.maintenance.cancel()
        self.assertEqual(seen, [True])
        self.assertIsNone(worker.process)
        self.assertIsNone(lifecycle.resident)


class RestartAbsenceTest(unittest.TestCase):
    """A fresh gateway has no handle on a worker an earlier generation started."""

    def worker(self, port, command):
        from ollama.omlx_client import LocalWorkerProcess, WorkerBinding
        binding = WorkerBinding(port=port, api_key='fixture', model='inventory', protocol='splash')
        return LocalWorkerProcess(binding, command, env={}, output=None)

    def free_port(self):
        import socket
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            return probe.getsockname()[1]

    def test_absent_only_when_no_listener_and_no_worker_process(self):
        import socket
        import subprocess
        port = self.free_port()
        worker = self.worker(port, ['/nonexistent/samcloud-worker-bin', 'serve'])
        self.assertTrue(worker.confirm_absent('inventory'))
        self.assertFalse(worker.confirm_absent('other-model'))

        with socket.socket() as listener:
            listener.bind(('127.0.0.1', port))
            listener.listen()
            self.assertFalse(worker.confirm_absent('inventory'))

        sleeper = subprocess.Popen(['/bin/sleep', '30'])
        try:
            self.assertFalse(self.worker(port, ['/bin/sleep', '60']).confirm_absent('inventory'))
        finally:
            sleeper.kill()
            sleeper.wait()

    def test_an_owned_execution_without_a_process_is_never_observed_absent(self):
        worker = self.worker(self.free_port(), ['/nonexistent/samcloud-worker-bin'])
        worker.execution = 'starting'
        self.assertFalse(worker.confirm_absent('inventory'))
