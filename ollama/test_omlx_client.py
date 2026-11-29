import json
import unittest

import httpx

from ollama.omlx_client import chat


class NativeTransportTest(unittest.IsolatedAsyncioTestCase):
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
                call = capture_chat(binding, {}, journal, 'execution', transport=transport)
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

    async def test_startup_failure_is_terminal_only_after_exact_lease_settlement(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, Mock

        from ollama.inference_supervisor import BackendEnded
        from ollama.omlx_client import ReservedWorkerLifecycle, WorkerBinding, WorkerStartupFailed

        binding = WorkerBinding(port=15123, api_key='fixture', model='inventory-model')
        for settled in (True, False):
            with self.subTest(settled=settled):
                worker = SimpleNamespace(
                    binding=binding, start=AsyncMock(side_effect=WorkerStartupFailed),
                    stop=AsyncMock(), absent=AsyncMock(return_value=True),
                    confirm_absent=Mock(return_value=True))
                reservations = SimpleNamespace(
                    reserve=Mock(return_value='exact-lease'),
                    reconcile_absent=Mock(return_value={'lease_id': 'exact-lease' if settled else 'other',
                                                       'state': 'retired'}))
                lifecycle = ReservedWorkerLifecycle(
                    reservations, worker, model='public-offering', resource='gpu',
                    service_id='model-service', memory_mb=61440, ttl_seconds=600)
                with self.assertRaises(BackendEnded if settled else RuntimeError):
                    await lifecycle.acquire({'active_execution': 'execution'})
                worker.stop.assert_awaited_once_with('execution', binding)
                reservations.reconcile_absent.assert_called_once()
                self.assertEqual(bool(lifecycle.active), not settled)

    async def test_context_rejection_settles_worker_before_terminal_failure(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from ollama.inference_supervisor import BackendEnded
        from ollama.omlx_client import ContextRejected, QueuedWorker, WorkerBinding

        binding = WorkerBinding(port=15123, api_key='fixture', model='inventory-model')
        response = httpx.MockTransport(lambda _: httpx.Response(
            400, json={'error': {'message': 'Prompt is too long: 68457 tokens > 65536 maximum context length'}}))
        with self.assertRaises(ContextRejected):
            async with chat(binding.port, binding.api_key, binding.model, {}, transport=response):
                self.fail('A rejected prompt must not enter a stream')
        lifecycle = SimpleNamespace(acquire=AsyncMock(return_value=binding), finish=AsyncMock())
        worker = QueuedWorker('public-offering', object(), lifecycle)
        grant = {'active_execution': 'execution', 'model': 'public-offering'}
        call = {'operation': 'chat', 'body': {}}
        with patch('ollama.omlx_client.capture_chat', side_effect=ContextRejected):
            with self.assertRaises(BackendEnded) as caught:
                await worker.execute(grant, call)
            self.assertEqual(caught.exception.result['code'], 'context_length_exceeded')
            lifecycle.finish.assert_awaited_once_with(grant, binding)
            lifecycle.finish.side_effect = RuntimeError('cleanup unconfirmed')
            with self.assertRaisesRegex(RuntimeError, 'cleanup unconfirmed'):
                await worker.execute(grant, call)

    async def test_other_http_failures_do_not_settle_worker(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from ollama.omlx_client import QueuedWorker, WorkerBinding, capture_chat

        binding = WorkerBinding(port=15123, api_key='fixture', model='inventory-model')
        lifecycle = SimpleNamespace(acquire=AsyncMock(return_value=binding), finish=AsyncMock())
        worker = QueuedWorker('public-offering', object(), lifecycle)
        grant = {'active_execution': 'execution', 'model': 'public-offering'}
        call = {'operation': 'chat', 'body': {}}

        for code, detail in ((400, 'Unsupported request'), (502, 'Bad gateway')):
            with self.subTest(code=code):
                def refuse(_):
                    return httpx.Response(code, json={'error': {'message': detail}})

                async def reject(*args):
                    return await capture_chat(*args, transport=httpx.MockTransport(refuse))

                with patch('ollama.omlx_client.capture_chat', side_effect=reject):
                    with self.assertRaises(httpx.HTTPStatusError):
                        await worker.execute(grant, call)
                lifecycle.finish.assert_not_awaited()
