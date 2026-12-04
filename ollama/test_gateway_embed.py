"""Queued /v1/embeddings (ticket 1251). Synthetic data; no model, child or registry.

    python -m unittest -v ollama.test_gateway_embed
"""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from starlette.requests import Request

from . import server
from . import test_gateway_queue as fixture
from .inference_arbiter import CapacityDeferred
from .embed_client import EmbedFailed
from .manager import Backend

FILES = {41: b'synthetic image one', 42: b'synthetic image two'}


class GatewayEmbed(unittest.IsolatedAsyncioTestCase):
    call = fixture.GatewayLifetime.call
    wait_for = fixture.GatewayLifetime.wait_for

    async def asyncSetUp(self):
        await fixture.GatewayLifetime.asyncSetUp(self)
        self.spool = tempfile.TemporaryDirectory()
        self.queue.models[server.EMBED_DEFAULT] = 'gpu'
        self.embed_gate = asyncio.Event()
        self.embed_calls, self.loads, self.fetches = [], [], []
        self.embed_error = None
        self.refusal = None
        self.embed_model = SimpleNamespace(name=server.EMBED_DEFAULT, backend=Backend.EMBED,
                                           in_flight=0, last_used=0, request_count=0)
        def load(name):
            self.loads.append(name)
            if self.refusal is not None:
                raise self.refusal
            self.manager.models[name] = self.embed_model
            return self.embed_model
        async def fetch(file_id, auth):
            self.fetches.append((file_id, auth))
            return FILES[file_id]
        async def embed(paths=None, texts=None, service_owned=False):
            self.embed_calls.append({'paths': paths, 'texts': texts})
            self.assertTrue(service_owned)
            self.assertEqual(self.embed_model.in_flight, 1)
            for path in paths:
                self.assertTrue(Path(path).is_relative_to(Path(self.spool.name)))
            self.seen = [Path(p).read_bytes() for p in paths]
            await self.embed_gate.wait()
            if self.embed_error:
                raise self.embed_error
            return {'paths': [[float(i)] for i in range(len(paths))],
                    'texts': [[10. + i] for i in range(len(texts))]}
        self.embed_patches = [
            patch.object(self.manager, 'load_embed_model', load, create=True),
            patch.object(self.manager, 'embed', SimpleNamespace(embed=embed), create=True),
            patch.object(server, '_fetch_file_raw', fetch),
            patch.object(server.config, 'EMBED_SPOOL_DIR', Path(self.spool.name)),
        ]
        for p in self.embed_patches:
            p.start()

    async def asyncTearDown(self):
        self.embed_gate.set()
        await fixture.GatewayLifetime.asyncTearDown(self)
        for p in reversed(self.embed_patches):
            p.stop()
        self.spool.cleanup()

    def request(self, owner='creative', key='one'):
        headers = [(b'authorization', b'Bearer caller')]
        if key is not None:
            headers.append((b'idempotency-key', key.encode()))
        return Request({'type': 'http', 'headers': headers,
                        'state': {'caller': {'username': owner}}})

    async def embeddings(self, inputs=None, *, key='embed', model=None):
        req = server.EmbeddingRequest(model=model or server.EMBED_DEFAULT,
            input=inputs if inputs is not None else ['a sentence', {'file_id': 41}, {'text': 'b'}, {'file_id': 42}])
        return await server.embeddings(req, self.request('hermes', key))

    def executions(self):
        return self.queue.supervisor.journal.db.execute('SELECT * FROM executions').fetchall()

    async def test_embedding_waits_behind_running_work_then_answers_in_caller_order(self):
        jobs = [asyncio.create_task(self.call())]
        try:
            await self.wait_for(lambda: self.backend.entered == ['creative'])
            jobs.append(asyncio.create_task(self.embeddings()))
            await self.wait_for(lambda: len(self.executions()) == 2)
            await asyncio.sleep(.03)
            self.assertFalse(jobs[1].done(), 'the embedding waits; it is not refused')
            self.assertEqual(self.loads, [], 'nothing loads before the turn is granted')
            self.assertEqual(self.fetches, [(41, 'Bearer caller'), (42, 'Bearer caller')])
            self.backend.gate.set()
            await self.wait_for(lambda: len(self.embed_calls) == 1)
            self.assertEqual(self.seen, [FILES[41], FILES[42]])
            self.assertEqual(self.embed_calls[0]['texts'], ['a sentence', 'b'])
            self.embed_gate.set()
            body = await asyncio.wait_for(jobs[1], 2)
            self.assertEqual([d['embedding'] for d in body['data']], [[10.], [0.], [11.], [1.]])
            self.assertEqual([d['index'] for d in body['data']], [0, 1, 2, 3])
            self.assertEqual(body['model'], server.EMBED_DEFAULT)
            self.assertEqual(self.embed_model.in_flight, 0)
            self.assertGreater(self.embed_model.last_used, 0)
            replay = await self.embeddings()
            self.assertEqual(replay, body)
            self.assertEqual(len(self.embed_calls), 1, 'a replayed key does not recompute')
            await self.wait_for(lambda: not list(self.queue.inputs.root.rglob('*.audio')))
            self.assertEqual(list(Path(self.spool.name).iterdir()), [])
        finally:
            self.backend.gate.set()
            self.embed_gate.set()
            await asyncio.gather(*jobs, return_exceptions=True)

    async def check_capacity_wait(self, refusal, reason):
        self.refusal = refusal
        self.embed_gate.set()
        observer = asyncio.create_task(self.embeddings())
        try:
            await self.wait_for(lambda: self.queue.supervisor.journal.db.execute(
                'SELECT COUNT(*) FROM executions WHERE wait_reason=?', (reason,)).fetchone()[0] == 1)
            execution_id = self.executions()[0]['id']
            self.assertEqual(self.executions()[0]['state'], 'queued')
            await asyncio.sleep(.03)
            self.assertFalse(observer.done(), 'a busy GPU is a wait, never a 503')
            self.assertEqual(self.embed_calls, [])
            self.assertEqual(list(Path(self.spool.name).iterdir()), [])
            self.refusal = None
            self.queue.supervisor.capacity_available('gpu')
            body = await asyncio.wait_for(observer, 2)
            self.assertEqual(len(body['data']), 4)
            rows = self.executions()
            self.assertEqual([(r['id'], r['state']) for r in rows], [(execution_id, 'complete')])
            self.assertEqual(len(self.loads), 2)
        finally:
            if not observer.done():
                observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)

    async def test_reservation_conflict_waits_in_queue(self):
        await self.check_capacity_wait(CapacityDeferred('capacity_unavailable'), 'capacity_unavailable')

    async def test_fit_refusal_waits_in_queue(self):
        await self.check_capacity_wait(server.capacity.InsufficientCapacity('synthetic fit'),
                                       'capacity_unavailable')

    async def test_work_mode_refusal_waits_in_queue(self):
        await self.check_capacity_wait(server.capacity.DeviceInUse('synthetic work mode'), 'work_mode')

    async def test_undecodable_input_is_a_saved_400_and_inputs_retire(self):
        self.embed_error = EmbedFailed('PRIVATE decoder detail', 422)
        self.embed_gate.set()
        with self.assertRaises(HTTPException) as caught:
            await self.embeddings()
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.detail['code'], 'undecodable_input')
        self.assertNotIn('PRIVATE', str(caught.exception.detail))
        self.assertEqual(self.embed_model.in_flight, 0)
        self.assertFalse(list(self.queue.inputs.root.rglob('*.audio')))
        self.assertEqual(list(Path(self.spool.name).iterdir()), [])

    async def test_queued_embedding_needs_an_idempotency_key(self):
        with self.assertRaises(HTTPException) as caught:
            await self.embeddings(key=None)
        self.assertEqual(caught.exception.status_code, 428)
        self.assertEqual(self.executions(), [])

    async def test_file_input_without_bearer_is_refused_before_queueing(self):
        req = server.EmbeddingRequest(model=server.EMBED_DEFAULT, input=[{'file_id': 41}])
        request = Request({'type': 'http', 'headers': [(b'idempotency-key', b'k')],
                           'state': {'caller': {'username': 'hermes'}}})
        with self.assertRaises(HTTPException) as caught:
            await server.embeddings(req, request)
        self.assertEqual(caught.exception.status_code, 401)
        self.assertEqual(self.executions(), [])

    async def test_unreadable_file_discards_inputs_already_staged(self):
        with self.assertRaises(KeyError):  # the stand-in fetch has no file 99
            await self.embeddings([{'file_id': 41}, {'file_id': 99}])
        self.assertEqual(self.executions(), [])
        self.assertEqual([p for p in self.queue.inputs.root.iterdir()], [])

    async def test_unconfigured_embedding_model_keeps_direct_route(self):
        del self.queue.models[server.EMBED_DEFAULT]
        self.assertFalse(self.queue.queues_embedding(server.EMBED_DEFAULT))
        sentinel = HTTPException(599, 'direct route')
        async def direct(*args, **kwargs):
            raise sentinel
        with patch.object(server, '_read_embed_inputs', direct):
            with self.assertRaises(HTTPException) as caught:
                await self.embeddings()
        self.assertIs(caught.exception, sentinel)
        self.assertEqual(self.executions(), [])


if __name__ == '__main__':
    unittest.main()
