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
        from ollama.omlx_client import ContextLengthRejected, PrefillMemoryRejected, QueuedWorker, WorkerBinding

        message = 'oMLX prefill memory guard rejected this prompt: Prefill would require more memory'
        for response_status, error, exc in ((400, message, PrefillMemoryRejected),
                                            (400, 'Prompt is too long: 66205 tokens > 65536 maximum context length', ContextLengthRejected),
                                            (400, 'Unknown error', httpx.HTTPStatusError),
                                            (500, message, httpx.HTTPStatusError)):
            with self.subTest(response_status=response_status, error=error):
                def handle(_):
                    return httpx.Response(response_status, json={'detail': error})

                with self.assertRaises(exc):
                    async with chat(15123, 'fixture', 'inkling', {},
                                    transport=httpx.MockTransport(handle)):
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
