"""Admission contract for independent callers of one public model offering."""
import tempfile
import unittest
from pathlib import Path

from .inference_arbiter import Arbiter, StintPolicy


class OfferingWorkers(unittest.TestCase):
    def test_replica_profile_ignores_address_but_preserves_weights_and_context(self):
        from .omlx_client import LocalWorkerProcess, WorkerBinding

        def profile(port, weights='revision-a', context='128000'):
            command = ['engine', weights, '--port', str(port), '--cache-dir',
                       f'/cache/{port}', '--max-context', context]
            binding = WorkerBinding(port, 'test-key', 'inventory', 'splash')
            worker = LocalWorkerProcess(binding, command, env={}, output=None)
            return worker.inference_profile()

        self.assertEqual(profile(1001), profile(1002))
        self.assertNotEqual(profile(1001), profile(1002, 'revision-b'))
        self.assertNotEqual(profile(1001), profile(1002, context='32000'))

    def test_worker_cannot_belong_to_competing_offerings(self):
        with self.assertRaises(ValueError):
            StintPolicy(capacity_parallel=True,
                        worker_groups={'first': ['first', 'shared'], 'second': ['second', 'shared']})

    def test_two_resumed_member_clients_share_the_offering_and_keep_their_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queue.sqlite'
            policy = StintPolicy(capacity_parallel=True, worker_groups={'main': ['main', 'replica']})
            journal = Arbiter(path, stint_policy=policy)
            ids = []
            allowed = dict(permitted_model=lambda *_: True, permitted_pair=lambda *_: True)
            for owner, expected in [('producer', 'main'), ('creative', 'replica')]:
                grant = journal.submit(owner, 'turn', 'gpu', 'replica', member_offering='main')
                ids.append(grant['id'])
                call = journal.enqueue(grant['id'], owner, 'first', {'operation': 'chat'})
                running = journal.dispatch_next('gpu', **allowed)
                self.assertEqual(running['grant']['model'], expected)
                journal.finish(call['id'], {'choices': [{'finish_reason': 'tool_calls'}]})
            journal.close()
            journal = Arbiter(path, stint_policy=policy)
            self.addCleanup(journal.close)
            for owner, gid, expected in zip(('producer', 'creative'), ids, ('main', 'replica')):
                grant = journal.submit(owner, 'turn', 'gpu', 'replica', member_offering='main')
                self.assertEqual((grant['id'], grant['model'], grant['requested_model']), (gid, expected, 'replica'))
                journal.enqueue(gid, owner, 'after-tool', {'operation': 'chat'})
                self.assertEqual(journal.dispatch_next('gpu', **allowed)['grant']['model'], expected)

    def test_parked_worker_keeps_turn_while_ready_sibling_serves_oldest_compatible_call(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = StintPolicy(capacity_parallel=True, worker_groups={'main': ['main', 'replica']})
            journal = Arbiter(Path(directory) / 'queue.sqlite', stint_policy=policy)
            self.addCleanup(journal.close)
            def enqueue(owner, model):
                grant = journal.submit(owner, 'turn', 'gpu', model)
                call = journal.enqueue(grant['id'], owner, 'first', {'operation': 'chat'})
                return grant, call

            creative, first = enqueue('creative', 'replica')
            journal.dispatch_next('gpu')
            journal.finish(first['id'], {'choices': [{'finish_reason': 'tool_calls'}]})
            parked = journal.yield_by_key('creative', 'turn', 'first')
            journal.dispatch_next('gpu', permitted_model=lambda *_: False)
            _, pinned = enqueue('old-client', 'replica')
            _, oldest = enqueue('producer', 'main')
            _, later = enqueue('samcloud', 'main')
            self.assertIsNone(journal.dispatch_next('gpu', permitted_model=lambda *_: False))
            item = journal.dispatch_next('gpu', permitted_model=lambda *_: True)
            self.assertEqual((item['execution']['id'], item['grant']['model']), (oldest['id'], 'main'))
            self.assertIsNone(journal.dispatch_next('gpu', permitted_pair=lambda *_: True))
            saved = journal.get(creative['id'], 'creative')
            self.assertEqual((saved['queue_order'], saved['handoff_reason']),
                             (parked['queue_order'], 'external_wait'))
            resumed = journal.enqueue(creative['id'], 'creative', 'resumed', {'operation': 'chat'})
            item = journal.dispatch_next('gpu', permitted_pair=lambda *_: True)
            self.assertEqual((item['execution']['id'], item['grant']['model']), (resumed['id'], 'replica'))
            for owner, call in [('old-client', pinned), ('samcloud', later)]:
                self.assertEqual(journal.execution(call['id'], owner)['state'], 'queued')

    def test_earliest_turn_uses_third_worker_when_second_cannot_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = StintPolicy(capacity_parallel=True,
                                 worker_groups={'dflash': ['dflash', 'second', 'third']})
            journal = Arbiter(Path(directory) / 'queue.sqlite', stint_policy=policy)
            self.addCleanup(journal.close)
            for owner in ['first-owner', 'second-owner', 'later-owner']:
                grant = journal.submit(owner, 'turn', 'gpu-0', 'dflash')
                journal.enqueue(grant['id'], owner, 'call', {'operation': 'chat'})
            def dispatch():
                return journal.dispatch_next('gpu-0', permitted_model=lambda *_: True,
                                             permitted_pair=lambda resource, a, b: b == 'third')
            self.assertEqual(dispatch()['grant']['owner'], 'first-owner')
            next_grant = dispatch()['grant']
            self.assertEqual((next_grant['owner'], next_grant['model']), ('second-owner', 'third'))

    def test_second_workers_child_and_parent_keep_affinity_through_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queue.sqlite'
            policy = StintPolicy(capacity_parallel=True, worker_groups={'dflash': ['dflash', 'second']})
            journal = Arbiter(path, stint_policy=policy)

            def start(owner, key, *, child=False):
                grant = journal.submit(owner, key, 'gpu-0', 'dflash',
                                       lifetime='execution' if child else 'work_session')
                call = journal.enqueue(grant['id'], owner, key, {'operation': 'chat'},
                                       yield_grant_keys=('parent',) if child else ())
                return grant, call

            def dispatch():
                return journal.dispatch_next('gpu-0', permitted_model=lambda *_: True,
                                             permitted_pair=lambda *_: True)

            peer, first = start('peer', 'one')
            dispatch()
            parent, second = start('producer', 'parent')
            self.assertEqual(dispatch()['grant']['model'], 'second')
            for call in (first, second):
                journal.finish(call['id'], {'choices': [{'finish_reason': 'tool_calls'}]})
            child, expected = start('producer', 'tool', child=True)
            self.assertEqual(journal.pending_models('gpu-0'), ['second'])
            self.assertEqual(journal.dependency_models('gpu-0'), ['second'])
            dispatched = dispatch()
            self.assertIsNotNone(dispatched)
            self.assertEqual(dispatched['execution']['id'], expected['id'])
            self.assertEqual(dispatched['grant']['model'], 'second')
            journal.finish(expected['id'], {'answer': 'ok'})
            resumed = journal.enqueue(parent['id'], 'producer', 'resume', {'operation': 'chat'})
            item = dispatch()
            self.assertEqual(item['execution']['id'], resumed['id'])
            self.assertEqual(item['grant']['model'], 'second')
            journal.close()
            journal = Arbiter(path, stint_policy=policy)
            self.addCleanup(journal.close)
            journal.quarantine_running()
            self.assertEqual(journal.get(child['id'], 'producer')['state'], 'released')
            saved = journal.get(parent['id'], 'producer')
            self.assertEqual((saved['state'], saved['model'], saved['offering']),
                             ('uncertain', 'second', 'dflash'))
            self.assertEqual(journal.get(peer['id'], 'peer')['state'], 'granted')
            start('later', 'later')
            self.assertIsNone(dispatch())

    def test_pooled_compaction_follows_explicit_replica_parent_across_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queue.sqlite'
            policy = StintPolicy(capacity_parallel=True, worker_groups={'main': ['main', 'replica']})
            journal = Arbiter(path, stint_policy=policy)
            allowed = dict(permitted_model=lambda *_: True, permitted_pair=lambda *_: True)
            peer = journal.submit('first', 'peer', 'gpu', 'main')
            peer_call = journal.enqueue(peer['id'], 'first', 'peer', {'operation': 'chat'})
            journal.dispatch_next('gpu', **allowed)
            parent = journal.submit('producer', 'parent', 'gpu', 'replica')
            first = journal.enqueue(parent['id'], 'producer', 'first', {'operation': 'chat'})
            journal.dispatch_next('gpu', **allowed)
            journal.finish(first['id'], {'choices': [{'finish_reason': 'tool_calls'}]})
            child = journal.submit('producer', 'compact', 'gpu', 'main', lifetime='execution')
            call = journal.enqueue(child['id'], 'producer', 'compact', {'operation': 'chat'},
                                   yield_grant_keys=('parent',))
            self.assertEqual(journal.get(child['id'], 'producer')['model'], 'replica')
            # A queued dependency persisted by the previous service has no worker assignment.
            self.assertIsNone(journal.dispatch_next('gpu', permitted_pair=lambda *_: False))
            journal.db.execute("UPDATE grants SET model='main',worker_assigned=0 WHERE id=?", (child['id'],))
            journal.close()
            journal = Arbiter(path, stint_policy=policy)
            self.addCleanup(journal.close)
            # A whole-device caller arrived while this turn owned the worker.
            journal.set_registry_head('gpu', None, foreign_at=journal.execution(first['id'], 'producer')['created'])
            self.assertIsNone(journal.dispatch_next('gpu', permitted_pair=lambda *_: False))
            item = journal.dispatch_next('gpu', **allowed)
            self.assertEqual((item['execution']['id'], item['grant']['model']), (call['id'], 'replica'))
            journal.finish(call['id'], {'answer': 'summary'})
            resumed = journal.enqueue(parent['id'], 'producer', 'next', {'operation': 'chat'})
            self.assertEqual(journal.dispatch_next('gpu', **allowed)['execution']['id'], resumed['id'])
            self.assertEqual(journal.execution(peer_call['id'], 'first')['state'], 'running')

            journal.finish(resumed['id'], {'answer': 'done'})
            journal.yield_by_key('producer', 'parent', 'next', terminal_turn=True)
            fresh = journal.enqueue(parent['id'], 'producer', 'fresh', {'operation': 'chat'})
            self.assertIsNone(journal.dispatch_next('gpu', **allowed))
            self.assertEqual(journal.execution(fresh['id'], 'producer')['state'], 'queued')

    def test_queued_request_survives_disabling_pool_before_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'queue.sqlite'
            policy = StintPolicy(capacity_parallel=True, worker_groups={'dflash': ['dflash', 'second']})
            journal = Arbiter(path, stint_policy=policy)
            grant = journal.submit('producer', 'turn', 'gpu-0', 'dflash')
            original = journal.enqueue(grant['id'], 'producer', 'first', {'operation': 'chat'})
            journal.close()
            restored = Arbiter(path, stint_policy=StintPolicy(capacity_parallel=True))
            self.addCleanup(restored.close)
            self.assertEqual(restored.pending_models('gpu-0'), ['dflash'])
            result = restored.dispatch_next('gpu-0', permitted_model=lambda *_: True)
            self.assertIsNotNone(result)
            self.assertEqual((result['execution']['id'], result['grant']['model']), (original['id'], 'dflash'))

    def test_second_owner_runs_while_first_owners_tool_keeps_its_grant(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Arbiter(Path(directory) / 'queue.sqlite',
                              stint_policy=StintPolicy(capacity_parallel=True,
                                                       worker_groups={'dflash': ['dflash', 'replica-2']}))
            self.addCleanup(journal.close)

            def request(owner):
                grant = journal.submit(owner, 'turn', 'gpu-0', 'dflash')
                call = journal.enqueue(grant['id'], owner, 'first', {'operation': 'chat'})
                return grant['id'], call['id']

            def dispatch():
                return journal.dispatch_next('gpu-0', permitted_model=lambda *_: True,
                                             permitted_pair=lambda *_: True)

            original, first = request('samcloud')
            self.assertEqual(dispatch()['execution']['id'], first)
            journal.finish(first, {'choices': [{'finish_reason': 'tool_calls'}]})
            _, second = request('producer')
            self.assertEqual(journal.pending_models('gpu-0'), ['replica-2'])
            self.assertTrue(journal.registry_head_first('gpu-0', 'replica-2', []))
            journal.memory_wait('gpu-0', 'replica-2', 61440)
            self.assertIn('61440 MB', journal.execution(second, 'producer')['wait_reason'])
            assignment = dispatch()
            self.assertIsNotNone(assignment, 'a second qualified worker is available for this offering')
            self.assertEqual(assignment['execution']['id'], second)
            self.assertEqual(assignment['grant']['model'], 'replica-2')
            self.assertEqual(assignment['grant']['offering'], 'dflash')
            retry = journal.submit('producer', 'turn', 'gpu-0', 'dflash')
            from .inference_api import public_grant
            self.assertEqual(retry['id'], assignment['grant']['id'])
            self.assertEqual(public_grant(retry)['model'], 'dflash')
            self.assertNotIn('worker_assigned', public_grant(retry))
            self.assertEqual(retry['model'], 'replica-2')
            follow = journal.enqueue(original, 'samcloud', 'follow', {'operation': 'chat'})
            resumed = dispatch()
            self.assertEqual(resumed['grant']['id'], original)
            self.assertEqual(resumed['execution']['id'], follow['id'])
            self.assertEqual(journal.execution(second, 'producer')['state'], 'running')


class WorkerTransport(unittest.IsolatedAsyncioTestCase):
    async def test_offering_request_reaches_assigned_worker_port_and_inventory(self):
        import json
        from functools import partial
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        import httpx

        from .inference_gateway import GatewayQueue
        from .omlx_client import QueuedWorker, WorkerBinding, capture_chat

        received = []

        def backend(request):
            received.append((request.url.port, json.loads(request.content)['model']))
            return httpx.Response(200, json={'choices': [
                {'message': {'content': 'worker two'}, 'finish_reason': 'stop'}]})

        binding = WorkerBinding(18964, 'test-key', 'inventory-dflash', 'splash')
        lifecycle = SimpleNamespace(acquire=AsyncMock(return_value=binding), finish=AsyncMock())
        worker = QueuedWorker('replica-2', object(), lifecycle)
        gateway = SimpleNamespace(providers={'replica-2': worker})
        grant = {'model': 'replica-2', 'offering': 'dflash', 'active_execution': 'second-call'}
        call = {'operation': 'chat', 'body': {'model': 'dflash', 'messages': []}}
        capture = partial(capture_chat, transport=httpx.MockTransport(backend))
        with patch('ollama.omlx_client.capture_chat', capture):
            result = await GatewayQueue.execute(gateway, grant, call)
        self.assertEqual(received, [(18964, 'inventory-dflash')])
        self.assertEqual(result['body']['choices'][0]['message']['content'], 'worker two')
        self.assertEqual(call['body']['model'], 'dflash')
        lifecycle.finish.assert_awaited_once_with(grant, binding, keep=True)
