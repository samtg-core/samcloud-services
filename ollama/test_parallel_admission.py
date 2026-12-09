"""Two accepted calls still belong to the same physical resource and journal."""
from pathlib import Path
import tempfile
import unittest

from .inference_arbiter import Arbiter, StintPolicy


class ParallelAdmission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'queue.sqlite'
        self.policy = StintPolicy(parallel_models=('qwen','inkling'))
        self.journal = Arbiter(self.path, stint_policy=self.policy)
        self.addCleanup(lambda: self.journal.close())

    def enqueue(self, model, key=None, operation='chat'):
        grant = self.journal.submit('seat', key or model, 'gpu-0', model)
        execution = self.journal.enqueue(grant['id'], 'seat', 'call', {'operation':operation})
        return grant['id'],execution['id']

    def dispatch(self, permission=True):
        return self.journal.dispatch_next('gpu-0', permitted_model=lambda *_: True,
                                          permitted_pair=lambda *_: permission)

    def test_pair_runs_only_with_confirmed_permission_and_cleans_up_both_orders(self):
        for primary_first in (True,False):
            with self.subTest(primary_first=primary_first):
                a,ax = self.enqueue('qwen', 'q'+str(primary_first))
                b,bx = self.enqueue('inkling','i'+str(primary_first))
                self.assertEqual(ax, self.dispatch()['execution']['id'])
                self.assertIsNone(self.dispatch(False))
                self.assertIsNone(self.dispatch(None))
                self.assertEqual(bx, self.dispatch()['execution']['id'])
                self.assertIsNone(self.dispatch())
                for gid,eid in ([(a,ax),(b,bx)] if primary_first else [(b,bx),(a,ax)]):
                    self.journal.finish(eid,{'ok':True})
                    self.journal.request_release(gid,'seat')
                    self.assertEqual(self.journal.get(gid,'seat')['state'], 'released')

    def test_surviving_owner_can_pair_again_after_primary_releases(self):
        first, x = self.enqueue('qwen')
        survivor, y = self.enqueue('inkling')
        self.dispatch()
        self.dispatch()
        self.journal.request_release(first, 'seat')
        self.journal.finish(x, {'ok': True})
        peer, z = self.enqueue('qwen', 'next-turn')
        self.assertIsNone(self.dispatch(None))
        self.assertEqual(self.journal.get(survivor, 'seat')['parallel_slot'], 1)
        self.assertEqual(self.dispatch()['execution']['id'], z)
        self.assertEqual(self.journal.execution(y, 'seat')['state'], 'running')
        self.assertEqual(self.journal.get(survivor, 'seat')['parallel_slot'], 0)
        self.assertEqual(self.journal.get(peer, 'seat')['parallel_slot'], 1)
        for gid, eid in ((survivor, y), (peer, z)):
            self.journal.request_release(gid, 'seat')
            self.journal.finish(eid, {'ok': True})
            self.assertEqual(self.journal.get(gid, 'seat')['state'], 'released')

    def test_primary_followup_rechecks_permission_and_preserves_fifo(self):
        for waiting in (False, True):
            with self.subTest(waiting=waiting):
                primary, x = self.enqueue('qwen', f'q-{waiting}')
                peer, y = self.enqueue('inkling', f'i-{waiting}')
                self.dispatch()
                self.dispatch()
                self.journal.finish(x, {'ok': True})
                z = self.journal.enqueue(primary, 'seat', 'next', {'operation': 'chat'})['id']
                self.assertIsNone(self.dispatch(None))
                if waiting:
                    third, third_call = self.enqueue('large')
                    self.assertIsNone(self.dispatch())
                else:
                    self.assertEqual(self.dispatch()['execution']['id'], z)
                    self.assertEqual(self.journal.execution(y, 'seat')['state'], 'running')
                    self.journal.finish(z, {'ok': True})
                self.journal.finish(y, {'ok': True})
                if waiting:
                    self.assertEqual(self.dispatch()['execution']['id'], z)
                    self.journal.finish(z, {'ok': True})
                self.journal.request_release(primary, 'seat')
                self.journal.request_release(peer, 'seat')
                if waiting:
                    self.assertEqual(self.dispatch()['execution']['id'], third_call)
                    self.journal.finish(third_call, {'ok': True})
                    self.journal.request_release(third, 'seat')

    def test_fifo_head_cannot_be_skipped(self):
        self.enqueue('qwen')
        self.enqueue('large')
        self.enqueue('inkling')
        self.dispatch()
        self.assertIsNone(self.dispatch())

    def test_model_lifecycle_operation_cannot_share(self):
        self.enqueue('qwen')
        self.enqueue('inkling',operation='model_unload')
        self.dispatch()
        self.assertIsNone(self.dispatch())

    def test_restart_preserves_both_uncertain_owners(self):
        a,ax = self.enqueue('qwen')
        b,bx = self.enqueue('inkling')
        self.dispatch()
        self.dispatch()
        self.journal.close()
        self.journal = Arbiter(self.path, stint_policy=self.policy)
        self.journal.quarantine_running()
        self.enqueue('inkling','later')
        self.assertIsNone(self.dispatch())
        for gid,eid in ((a,ax),(b,bx)):
            self.assertEqual(self.journal.get(gid,'seat')['state'], 'uncertain')
            self.assertEqual(self.journal.execution(eid,'seat')['state'], 'uncertain')


class CapacityAdmission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.journal = Arbiter(Path(temp.name) / "queue.sqlite", stint_policy=StintPolicy(capacity_parallel=True))
        self.addCleanup(self.journal.close)

    enqueue = ParallelAdmission.enqueue
    dispatch = ParallelAdmission.dispatch

    def test_tool_wait_on_primary_allows_independent_ready_lane(self):
        a, first = self.enqueue('a', 'a-turn')
        self.dispatch()
        self.journal.finish(first, {'choices': [{'finish_reason': 'tool_calls'}]})
        _, same_lane = self.enqueue('a', 'waiting-for-a')
        _, independent = self.enqueue('b', 'b-turn')
        self.assertIsNone(self.dispatch(None))
        item = self.dispatch()
        self.assertIsNotNone(item)
        self.assertEqual(item['execution']['id'], independent)
        self.assertEqual(self.journal.get(a, 'seat')['state'], 'granted')
        self.assertEqual(self.journal.execution(same_lane, 'seat')['state'], 'queued')

    def test_second_lane_keeps_turn_and_runs_continuation_past_same_lane_waiter(self):
        _, first = self.enqueue('a', 'a-turn')
        self.dispatch()
        b, second = self.enqueue('b', 'b-turn')
        self.dispatch()
        _, waiting = self.enqueue('b', 'waiting-for-b')
        self.journal.finish(second, {'choices': [{'finish_reason': 'tool_calls'}]})
        self.assertEqual(self.journal.get(b, 'seat')['state'], 'granted')
        self.assertIsNone(self.dispatch())
        follow = self.journal.enqueue(b, 'seat', 'follow', {'operation': 'chat'})
        self.assertEqual(self.dispatch()['execution']['id'], follow['id'])
        self.assertEqual(self.journal.execution(first, 'seat')['state'], 'running')
        self.assertEqual(self.journal.execution(waiting, 'seat')['state'], 'queued')

    def test_tool_continuation_with_idle_peer_after_ordinary_stop(self):
        a, first = self.enqueue('a', 'primary')
        self.dispatch()
        b, second = self.enqueue('b', 'secondary')
        self.dispatch()
        _, waiting = self.enqueue('a', 'earlier-a-waiter')
        self.journal.finish(first, {'choices': [{'finish_reason': 'stop'}]})
        self.journal.finish(second, {'choices': [{'finish_reason': 'tool_calls'}]})
        self.journal.enqueue(a, 'seat', 'next-turn', {'operation': 'chat'})
        follow = self.journal.enqueue(b, 'seat', 'tool-result', {'operation': 'chat'})
        self.assertIsNone(self.dispatch(None))
        item = self.dispatch()
        self.assertIsNotNone(item)
        self.assertEqual(item['execution']['id'], follow['id'])
        self.assertEqual(self.journal.execution(waiting, 'seat')['state'], 'queued')
        self.assertEqual(self.journal.get(a, 'seat')['state'], 'granted')

    def test_registry_head_stops_new_lane_during_tool_wait(self):
        a, first = self.enqueue('a', 'held')
        self.dispatch()
        self.journal.finish(first, {'choices': [{'finish_reason': 'tool_calls'}]})
        self.enqueue('whole-device', 'head')
        self.enqueue('b', 'later')
        self.journal.set_registry_head('gpu-0', 'whole-device')
        permit = lambda _, a, b: b != 'whole-device'
        self.assertIsNone(self.journal.dispatch_next('gpu-0', permitted_pair=permit))
        self.assertEqual(self.journal.get(a, 'seat')['state'], 'granted')

    def test_terminal_event_releases_exact_tool_borrower_for_waiter(self):
        self.enqueue('a', 'a-turn')
        self.dispatch()
        b, second = self.enqueue('b', 'b-turn')
        self.dispatch()
        _, waiting = self.enqueue('b', 'later')
        self.journal.finish(second, {'choices': [{'finish_reason': 'tool_calls'}]})
        parked = self.journal.yield_by_key('seat', 'b-turn', 'call')
        self.assertEqual(parked['state'], 'granted')
        self.assertIsNone(self.dispatch())
        self.journal.yield_by_key('seat', 'b-turn', 'call', terminal_turn=True)
        self.assertEqual(self.dispatch()['execution']['id'], waiting)

    def test_same_offering_child_can_run_beside_held_peer(self):
        parent, first = self.enqueue('a', 'parent')
        peer, other = self.enqueue('b', 'peer')
        _, waiting = self.enqueue('a', 'waiter')
        self.dispatch()
        self.dispatch()
        tools = {'choices': [{'finish_reason': 'tool_calls'}]}
        self.journal.finish(first, tools)
        self.journal.finish(other, tools)
        child = self.journal.submit('seat', 'child', 'gpu-0', 'a', lifetime='execution')
        call = self.journal.enqueue(child['id'], 'seat', 'child-call', {'operation':'chat'},
                                    yield_grant_keys=('parent',))
        self.assertIsNone(self.dispatch(None))
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        self.assertEqual(self.journal.get(peer, 'seat')['state'], 'granted')
        self.assertEqual(self.journal.execution(waiting, 'seat')['state'], 'queued')
        follow = self.journal.enqueue(peer, 'seat', 'peer-follow', {'operation':'chat'})
        self.assertEqual(self.dispatch()['execution']['id'], follow['id'])
        self.journal.finish(call['id'], {'answer':'done'})
        self.assertEqual(self.journal.get(child['id'], 'seat')['state'], 'released')
        self.assertEqual(self.journal.get(parent, 'seat')['handoff_reason'], 'dependency_return')

    def test_same_worker_dependency_returns_before_unrelated_borrower(self):
        self.enqueue('a', 'active-peer')
        self.dispatch()
        parent, first = self.enqueue('b', 'parent')
        self.dispatch()
        self.journal.finish(first, {'choices': [{'finish_reason': 'tool_calls'}]})
        _, waiting = self.enqueue('b', 'later')
        child = self.journal.submit('seat', 'child', 'gpu-0', 'b', lifetime='execution')
        call = self.journal.enqueue(child['id'], 'seat', 'child-call', {'operation': 'chat'},
                                    yield_grant_keys=('parent',))
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        self.journal.finish(call['id'], {'answer': 'done'})
        self.assertIsNone(self.dispatch())  # parent has not sent its next POST yet
        follow = self.journal.enqueue(parent, 'seat', 'resume', {'operation': 'chat'})
        self.assertIsNone(self.dispatch(None))  # capacity still needs confirmation
        self.assertEqual(self.dispatch()['execution']['id'], follow['id'])
        self.journal.finish(follow['id'], {'answer': 'done'})
        self.assertEqual(self.dispatch()['execution']['id'], waiting)

    def test_returned_worker_is_free_when_parent_yields_without_another_post(self):
        parent, first = self.enqueue('a', 'parent')
        self.dispatch()
        self.enqueue('b', 'active-peer')
        self.dispatch()
        self.journal.finish(first, {'choices': [{'finish_reason': 'tool_calls'}]})
        _, waiting = self.enqueue('a', 'later')
        child = self.journal.submit('seat', 'child', 'gpu-0', 'a', lifetime='execution')
        call = self.journal.enqueue(child['id'], 'seat', 'child-call', {'operation': 'chat'},
                                    yield_grant_keys=('parent',))
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        self.journal.finish(call['id'], {'answer': 'done'})
        self.assertIsNone(self.dispatch())
        self.journal.request_yield(parent, 'seat')
        self.assertEqual(self.dispatch()['execution']['id'], waiting)

    def test_different_model_child_waits_without_pair_permission(self):
        _, first = self.enqueue('a', 'parent')
        peer, other = self.enqueue('b', 'peer')
        self.dispatch()
        self.dispatch()
        for call in (first, other):
            self.journal.finish(call, {'choices': [{'finish_reason': 'tool_calls'}]})
        child = self.journal.submit('seat', 'child', 'gpu-0', 'vision', lifetime='execution')
        call = self.journal.enqueue(child['id'], 'seat', 'vision', {'operation':'chat'},
                                    yield_grant_keys=('parent',))
        self.assertIsNone(self.dispatch(False))
        self.assertIsNone(self.dispatch(None))
        self.journal.request_release(peer, 'seat')
        self.assertEqual(self.dispatch(False)['execution']['id'], call['id'])

    def test_held_turns_vision_child_runs_while_peer_turn_dispatches(self):
        # 9 Dec 09:52-10:06 UTC, Obelisk (task 1925): Creative's turn on B
        # called vision while Obelisk's turn held A. The vision call waited
        # 829 s and B sat idle, with two pinned B calls queued behind it.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        journal = Arbiter(Path(temp.name) / 'pooled.sqlite', stint_policy=StintPolicy(
            capacity_parallel=True, worker_groups={'eng': ['eng', 'eng-b']}))
        self.addCleanup(journal.close)
        tools = {'choices': [{'finish_reason': 'tool_calls'}]}

        def start(owner, key):
            grant = journal.submit(owner, key, 'gpu-0', 'eng')
            return grant, journal.enqueue(grant['id'], owner, key, {'operation': 'chat'})

        def dispatch():
            return journal.dispatch_next('gpu-0', permitted_model=lambda *_: True,
                                         permitted_pair=lambda *_: True)

        peer, peer_call = start('obelisk', 'peer-turn')
        self.assertEqual(dispatch()['grant']['model'], 'eng')
        parent, parent_call = start('creative', 'parent-turn')
        self.assertEqual(dispatch()['grant']['model'], 'eng-b')
        _, waiter = start('producer', 'waiter')
        journal.finish(parent_call['id'], tools)
        child = journal.submit('creative', 'vision', 'gpu-0', 'vision', lifetime='execution')
        vision = journal.enqueue(child['id'], 'creative', 'vision', {'operation': 'chat'},
                                 yield_grant_keys=('parent-turn',))
        # The peer is mid-call on A; the child takes its parent's place at once.
        item = dispatch()
        self.assertEqual(item['execution']['id'], vision['id'])
        self.assertEqual(journal.execution(peer_call['id'], 'obelisk')['state'], 'running')
        # Tool waits still hold: the parent's worker is not lent to the waiter.
        journal.finish(peer_call['id'], tools)
        self.assertIsNone(dispatch())
        self.assertEqual(journal.execution(waiter['id'], 'producer')['state'], 'queued')
        # The child returns the parent's worker before an unrelated turn can borrow it.
        journal.finish(vision['id'], {'answer': 'roof is a hip'})
        self.assertIsNone(dispatch())
        saved = journal.get(parent['id'], 'creative')
        self.assertEqual((saved['state'], saved['model']), ('granted', 'eng-b'))
        resumed = journal.enqueue(parent['id'], 'creative', 'resume', {'operation': 'chat'})
        item = dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (resumed['id'], 'eng-b'))
        self.assertEqual(journal.execution(waiter['id'], 'producer')['state'], 'queued')

    def test_two_tool_dependencies_keep_each_parents_original_place(self):
        a, ax = self.enqueue('a', 'first')
        b, bx = self.enqueue('b', 'second')
        self.dispatch()
        self.dispatch()
        tools = {'choices': [{'finish_reason': 'tool_calls'}]}
        self.journal.finish(ax, tools)
        self.journal.finish(bx, tools)
        before = [self.journal.get(g, 'seat')['queue_order'] for g in (a, b)]
        children = {}
        for parent in ('second', 'first'):
            g = self.journal.submit('seat', parent+'-vision', 'gpu-0', 'vision', lifetime='execution')
            children[parent] = self.journal.enqueue(g['id'], 'seat', 'vision',
                {'operation':'chat'}, yield_grant_keys=(parent,))['id']
        self.assertIsNone(self.journal.dispatch_next('gpu-0', permitted_model=lambda *_: False))
        for index, (parent, gid) in enumerate((('first', a), ('second', b))):
            self.assertEqual(self.dispatch()['execution']['id'], children[parent])
            self.journal.finish(children[parent], {'answer':'vision'})
            saved = self.journal.get(gid, 'seat')
            self.assertEqual(saved['queue_order'], before[index])
            self.assertEqual(saved['handoff_reason'], 'dependency_return')
            resumed = self.journal.enqueue(gid, 'seat', 'resume', {'operation':'chat'})
            self.assertEqual(self.dispatch()['execution']['id'], resumed['id'])
            self.journal.finish(resumed['id'], {'answer':'done'})
            self.journal.request_release(gid, 'seat')

    def test_restart_keeps_tool_turn_and_quarantines_unsettled_peer(self):
        primary, first = self.enqueue('a', 'turn-a')
        peer, second = self.enqueue('b', 'turn-b')
        self.dispatch()
        self.dispatch()
        self.journal.finish(second, {'choices': [{'finish_reason': 'tool_calls'}]})
        follow = self.journal.enqueue(peer, 'seat', 'continue', {'operation':'chat'})
        path = self.journal.db.execute('PRAGMA database_list').fetchone()[2]
        self.journal.close()
        replacement = Arbiter(Path(path), stint_policy=StintPolicy(capacity_parallel=True))
        self.addCleanup(replacement.close)
        self.journal = replacement
        replacement.quarantine_running()
        self.assertIsNone(self.dispatch())
        self.assertEqual(replacement.get(primary, 'seat')['state'], 'uncertain')
        self.assertEqual(replacement.get(peer, 'seat')['state'], 'granted')
        self.assertEqual(replacement.execution(follow['id'], 'seat')['state'], 'queued')
        self.assertEqual(replacement.execution(first, 'seat')['state'], 'uncertain')

    def test_admits_three_then_refills_without_the_original_primary(self):
        a, ax = self.enqueue('a')
        _, bx = self.enqueue('b')
        _, cx = self.enqueue('c')
        _, dx = self.enqueue('d')
        self.assertEqual(ax, self.dispatch()['execution']['id'])
        self.assertEqual(bx, self.dispatch()['execution']['id'])
        self.assertEqual(cx, self.dispatch()['execution']['id'])
        self.assertIsNone(self.dispatch(False))
        self.journal.finish(ax, {'ok': True})
        self.journal.request_release(a, 'seat')
        self.assertEqual(dx, self.dispatch()['execution']['id'])

    def test_candidate_must_fit_with_every_owner_and_cannot_skip_head(self):
        self.enqueue('a')
        self.enqueue('b')
        self.enqueue('c')
        self.enqueue('d')
        self.dispatch()
        self.dispatch()
        self.assertIsNone(self.journal.dispatch_next(
            'gpu-0', permitted_pair=lambda _, active, candidate: (active, candidate) != ('b', 'c')))
        self.assertEqual('c', self.dispatch()['grant']['model'])

    def test_second_model_borrows_past_a_head_waiting_on_the_running_model(self):
        owner, ox = self.enqueue('a', 'owner')
        self.assertEqual(ox, self.dispatch()['execution']['id'])
        waiter, wx = self.enqueue('a', 'waiter')
        lane_b, bx = self.enqueue('b', 'lane-b')
        started = self.dispatch()
        self.assertEqual(bx, started['execution']['id'])
        self.assertEqual(1, self.journal.get(lane_b, 'seat')['parallel_slot'])
        self.assertEqual('running', self.journal.execution(ox, 'seat')['state'])
        self.assertEqual('queued', self.journal.execution(wx, 'seat')['state'])
        self.assertEqual('queued', self.journal.get(waiter, 'seat')['state'])

    def test_grants_on_one_model_never_overtake_each_other(self):
        owner, ox = self.enqueue('a', 'owner')
        self.dispatch()
        _, first_a = self.enqueue('a', 'a-first')
        b1, first_b = self.enqueue('b', 'b-first')
        _, second_b = self.enqueue('b', 'b-second')
        _, second_a = self.enqueue('a', 'a-second')
        self.assertEqual(first_b, self.dispatch()['execution']['id'])
        # b is running now, and a is running: neither queue may jump its own head.
        self.assertIsNone(self.dispatch())
        self.journal.finish(ox, {'ok': True})
        self.journal.request_release(owner, 'seat')
        self.assertEqual(first_a, self.dispatch()['execution']['id'])
        self.assertEqual('queued', self.journal.execution(second_a, 'seat')['state'])
        self.assertEqual('queued', self.journal.execution(second_b, 'seat')['state'])
        self.journal.finish(first_b, {'ok': True})
        self.journal.request_release(b1, 'seat')
        self.assertEqual(second_b, self.dispatch()['execution']['id'])
        self.assertEqual('queued', self.journal.execution(second_a, 'seat')['state'])

    def test_capacity_check_still_refuses_a_candidate_past_a_busy_head(self):
        self.enqueue('a', 'owner')
        self.dispatch()
        _, wx = self.enqueue('a', 'waiter')
        _, bx = self.enqueue('b', 'lane-b')
        _, cx = self.enqueue('c', 'after-b')
        # b does not fit beside a. It is refused, and c behind it does not skip it.
        self.assertIsNone(self.journal.dispatch_next(
            'gpu-0', permitted_pair=lambda _, active, candidate: candidate != 'b'))
        for eid in (wx, bx, cx):
            self.assertEqual('queued', self.journal.execution(eid, 'seat')['state'])
        self.assertIsNone(self.dispatch(False))
        self.assertEqual(bx, self.dispatch()['execution']['id'])


class ParallelWorkers(unittest.IsolatedAsyncioTestCase):
    async def test_one_wake_starts_both_workers_while_their_grants_remain_owned(self):
        import asyncio
        from .inference_supervisor import Supervisor

        entered = []
        both = asyncio.Event()
        finish = asyncio.Event()
        async def execute(grant, call):
            entered.append(grant['id'])
            if len(entered) == 2:
                both.set()
            await finish.wait()
            return {'ok': True}

        with tempfile.TemporaryDirectory() as tmp:
            s = Supervisor(Path(tmp)/'q', execute, lambda _: True,
                           stint_policy=StintPolicy(parallel_models=('a','b')))
            try:
                s.permitted_pair = lambda *_: True
                for name in ('a','b'):
                    g = s.journal.submit(name, name, 'gpu', name, lifetime='execution')
                    s.journal.enqueue(g['id'], name, 'ask', {'operation':'chat'})
                s.pump('gpu')
                await asyncio.wait_for(both.wait(),2)
                self.assertEqual(len(s.workers),2)
                self.assertEqual(len(set(entered)),2)
            finally:
                finish.set()
                await asyncio.gather(*list(s.workers.values()))
                s.close()


class PairCapacityEvidence(unittest.TestCase):
    def test_requires_two_current_residencies_distinct_leases_and_backends(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .inference_capacity_source import ManagerCapacitySource

        client = SimpleNamespace(_backend=lambda model: 'http://'+model)
        runtime = SimpleNamespace(manager=SimpleNamespace(ollama=client),capacity=SimpleNamespace())
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        a = ('qwen', SimpleNamespace(backend='ollama'), 'lease-1')
        b = ('inkling', SimpleNamespace(backend='ollama'), 'lease-2')
        source.observed_residency = {('gpu','qwen'):a, ('gpu','inkling'):b}
        allowed = lambda: source.permitted_pair('gpu','qwen','inkling')
        self.assertTrue(allowed())
        for bad in (('inkling',None,None), ('inkling',b[1],'lease-1'),
                    ('inkling',SimpleNamespace(backend='mlx-vlm'),'lease-2')):
            source.observed_residency['gpu','inkling'] = bad
            self.assertFalse(allowed())
        source.observed_residency['gpu','inkling'] = b
        source.permitted_model.return_value = None
        self.assertFalse(allowed())
        source.permitted_model.return_value = True
        client._backend = lambda _: 'http://same'
        self.assertFalse(allowed())

    def test_native_worker_runs_beside_a_resident_vision_model_on_its_own_lease(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from .inference_capacity_source import ManagerCapacitySource

        runtime = SimpleNamespace(capacity=SimpleNamespace())
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        vision = 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        engine = SimpleNamespace(name='engine')
        source.native_lifecycle = lambda model: engine if model == 'eng' else None
        source.native_leases['gpu', 'eng'] = ('lease-eng', time.time() + 120, 'exec-1')
        source.observed_residency['gpu', vision] = (vision, SimpleNamespace(backend='mlx-vlm'), 'lease-vlm')
        self.assertTrue(source.permitted_pair('gpu', 'eng', vision))
        self.assertTrue(source.permitted_pair('gpu', vision, 'eng'))
        source.permitted_model.return_value = None
        self.assertFalse(source.permitted_pair('gpu', 'eng', vision))
        source.permitted_model.return_value = True
        for bad in ((vision, None, None), (vision, SimpleNamespace(backend='mlx-vlm'), 'lease-eng')):
            source.observed_residency['gpu', vision] = bad
            self.assertFalse(source.permitted_pair('gpu', 'eng', vision))
        source.observed_residency['gpu', vision] = (vision, SimpleNamespace(backend='mlx-vlm'), 'lease-vlm')
        source.native_leases['gpu', 'eng'] = ('lease-eng', time.time() - 1, None)
        self.assertFalse(source.permitted_pair('gpu', 'eng', vision))
        source.native_leases.clear()
        self.assertFalse(source.permitted_pair('gpu', 'eng', vision))
        source.native_leases['gpu', 'eng'] = ('lease-eng', time.time() + 120, None)
        source.observed_residency['gpu', 'q6'] = ('q6', SimpleNamespace(backend='ollama'), 'lease-q6')
        self.assertFalse(source.permitted_pair('gpu', 'eng', 'q6'))
        source.paused = True
        self.assertFalse(source.permitted_pair('gpu', 'eng', vision))

    def test_cold_vision_model_with_a_current_claim_may_load_beside_native_workers(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .inference_capacity_source import ManagerCapacitySource

        vision = 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        initial = Mock()
        initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'lease-vlm'}
        runtime = SimpleNamespace(capacity=SimpleNamespace(),
                                  manager=SimpleNamespace(initial_reservations=initial))
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        source.native_lifecycle = lambda model: SimpleNamespace() if model == 'eng' else None
        source.native_leases['gpu', 'eng'] = ('lease-eng', time.time() + 120, 'exec-1')
        source.observed_residency['gpu', vision] = (vision, None, None)
        allowed = lambda: source.permitted_pair('gpu', 'eng', vision)
        self.assertFalse(allowed())  # cold with no staged claim
        source.observed_cold_reservations['gpu', vision] = ('lease-vlm', time.time() + 60)
        self.assertTrue(allowed())
        for snapshot in (None, {'state': 'queued', 'lease_id': 'lease-vlm'},
                         {'state': 'reserved', 'lease_id': 'other'}):
            initial.snapshot.return_value = snapshot
            self.assertFalse(allowed())
        initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'lease-vlm'}
        source.permitted_model.return_value = None
        self.assertFalse(allowed())
        source.permitted_model.return_value = True
        source.observed_cold_reservations['gpu', vision] = ('lease-vlm', time.time() - 1)
        self.assertFalse(allowed())
        source.observed_cold_reservations['gpu', vision] = ('lease-eng', time.time() + 60)
        initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'lease-eng'}
        self.assertFalse(allowed())

    def test_held_turn_loads_a_cold_vision_model_beside_both_engines_and_gets_its_worker_back(self):
        # Task 1925 c-10:40: the VLM idles out after 300 s. A held turn's
        # vision child must load it cold beside both held engines when the
        # cold-capacity check passed, not wait for a handoff.
        import tempfile, time
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .inference_arbiter import Arbiter, StintPolicy
        from .inference_capacity_source import ManagerCapacitySource

        vision = 'mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        initial = Mock()
        initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'lease-vlm'}
        source = ManagerCapacitySource(SimpleNamespace(capacity=SimpleNamespace(),
            manager=SimpleNamespace(initial_reservations=initial)), None)
        source.permitted_model = Mock(return_value=True)
        source.native_lifecycle = lambda model: SimpleNamespace() if model in ('eng', 'eng-b') else None
        expiry = time.time() + 120
        source.native_leases['gpu', 'eng'] = ('lease-a', expiry, None)
        source.native_leases['gpu', 'eng-b'] = ('lease-b', expiry, None)
        source.observed_residency['gpu', vision] = (vision, None, None)
        source.observed_cold_reservations['gpu', vision] = ('lease-vlm', time.time() + 60)
        # Two native engines never pair here: only the vision pair is under test.
        pair = lambda r, a, b: (source.permitted_pair(r, a, b)
                                if vision in (a, b) else True)

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        journal = Arbiter(Path(temp.name) / 'q.sqlite', stint_policy=StintPolicy(
            capacity_parallel=True, worker_groups={'eng': ['eng', 'eng-b']}))
        self.addCleanup(journal.close)
        dispatch = lambda: journal.dispatch_next('gpu', permitted_model=lambda *_: True,
                                                 permitted_pair=pair)
        tools = {'choices': [{'finish_reason': 'tool_calls'}]}

        def start(owner, key):
            grant = journal.submit(owner, key, 'gpu', 'eng')
            return grant, journal.enqueue(grant['id'], owner, key, {'operation': 'chat'})

        peer, peer_call = start('obelisk', 'peer-turn')
        dispatch()
        parent, parent_call = start('creative', 'parent-turn')
        self.assertEqual(dispatch()['grant']['model'], 'eng-b')
        _, waiter = start('producer', 'waiter')
        journal.finish(parent_call['id'], tools)
        child = journal.submit('creative', 'vision', 'gpu', vision, lifetime='execution')
        call = journal.enqueue(child['id'], 'creative', 'vision', {'operation': 'chat'},
                               yield_grant_keys=('parent-turn',))
        item = dispatch()
        self.assertEqual(item['execution']['id'], call['id'])  # loads cold, beside both engines
        self.assertEqual(journal.execution(peer_call['id'], 'obelisk')['state'], 'running')
        self.assertIsNone(dispatch())  # the parent's worker is not lent to the waiter
        journal.finish(call['id'], {'answer': 'ok'})
        saved = journal.get(parent['id'], 'creative')
        self.assertEqual((saved['state'], saved['model']), ('granted', 'eng-b'))
        resumed = journal.enqueue(parent['id'], 'creative', 'resume', {'operation': 'chat'})
        self.assertEqual(dispatch()['execution']['id'], resumed['id'])
        self.assertEqual(journal.execution(waiter['id'], 'producer')['state'], 'queued')

    def test_native_pair_requires_live_worker_and_distinct_staged_reservation(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .inference_capacity_source import ManagerCapacitySource

        runtime = SimpleNamespace(capacity=SimpleNamespace())
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        first = ('gpu', 'loop')
        second = ('gpu', 'dflash')
        source.last_model[first] = {'reason': 'native_worker_active'}
        expiry = time.time() + 120
        binding = SimpleNamespace(port=18961)
        process = SimpleNamespace(returncode=None)
        worker = SimpleNamespace(binding=binding, execution='exec-1', process=process)
        incumbent = SimpleNamespace(worker=worker, active={'exec-1': ('lease-1', binding)})
        candidate = SimpleNamespace(active={}, worker=SimpleNamespace(
            execution=None, binding=SimpleNamespace(port=18962)))
        source.native_leases[first] = ('lease-1', expiry, 'exec-1')
        source.native_leases[second] = ('lease-2', expiry, None)

        def allowed():
            return source.permitted_native_pair('gpu', 'loop', 'dflash', incumbent, candidate)

        self.assertTrue(allowed())
        for reservation in (('lease-1', expiry, None), ('lease-2', time.time() - 1, None),
                            ('lease-2', expiry, 'exec-2')):
            source.native_leases[second] = reservation
            self.assertFalse(allowed())
        source.native_leases[second] = ('lease-2', expiry, None)
        candidate.worker.binding.port = binding.port
        self.assertFalse(allowed())
        candidate.worker.binding.port = 18962
        process.returncode = 0
        self.assertFalse(allowed())

        # The owner may now be between calls on that same lease and worker.
        process.returncode = None
        incumbent.active.clear()
        incumbent.resident = SimpleNamespace(lease='lease-1', binding=binding, execution='exec-1')
        incumbent.resident_ready = lambda: True
        source.last_model[first] = {'reason': 'native_worker_resident'}
        source.native_leases[first] = ('lease-1', expiry, None)
        self.assertTrue(allowed())
        incumbent.resident.lease = 'replaced'
        self.assertFalse(allowed())
        incumbent.resident.lease = 'lease-1'
        incumbent.resident_ready = lambda: False
        self.assertFalse(allowed())

    def test_cold_native_turns_restart_only_on_exact_independent_reservations(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import Mock
        from .inference_capacity_source import ManagerCapacitySource

        journal = Mock()
        journal.has_active_model.return_value = False
        runtime = SimpleNamespace(capacity=SimpleNamespace(), queue=SimpleNamespace(
            supervisor=SimpleNamespace(journal=journal)))
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        expiry = time.time() + 60
        def cold(model, port):
            lease = 'lease-' + model
            key = ('gpu', model)
            source.last_model[key] = {'reason': 'cold_fit'}
            source.native_leases[key] = (lease, expiry, None)
            source.observed_cold_reservations[key] = (lease, expiry)
            reservations = Mock()
            reservations.snapshot.return_value = {'state': 'reserved', 'lease_id': lease}
            return SimpleNamespace(reservations=reservations, active={}, resident=None,
                                   worker=SimpleNamespace(binding=SimpleNamespace(port=port),
                                                          execution=None, process=None))
        a, b = cold('a', 1), cold('b', 2)
        def allowed():
            return source.permitted_native_pair('gpu', 'a', 'b', a, b)
        self.assertTrue(allowed())
        journal.has_active_model.return_value = True
        self.assertFalse(allowed())
        journal.has_active_model.return_value = False
        b.worker.process = object()
        self.assertFalse(allowed())
        b.worker.process = None
        b.reservations.snapshot.return_value['lease_id'] = 'replacement'
        self.assertFalse(allowed())
        b.reservations.snapshot.return_value['lease_id'] = 'lease-b'
        # After bootstrapping B, its next tool call can arrive while A is still cold.
        source.last_model['gpu', 'b'] = {'reason': 'native_worker_resident'}
        b.worker.execution = 'resident-call'
        b.worker.process = SimpleNamespace(returncode=None)
        b.resident = SimpleNamespace(lease='lease-b', binding=b.worker.binding,
                                     execution=b.worker.execution)
        b.resident_ready = lambda: True
        self.assertTrue(allowed())
        b.resident.lease = 'replaced'
        self.assertFalse(allowed())
        b.resident.lease = 'lease-b'
        b.resident_ready = lambda: False
        self.assertFalse(allowed())
        b.resident_ready = lambda: True
        source.observed_cold_reservations.clear()
        self.assertFalse(allowed())

    def test_capacity_mode_accepts_a_current_cold_reservation_on_an_independent_worker(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from .inference_capacity_source import ManagerCapacitySource

        client = SimpleNamespace(_backend=lambda model: 'http://' + model,
                                 _model_key=lambda model: model, model_backends={'cold': 'http://cold'})
        initial = Mock()
        initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'lease-2'}
        runtime = SimpleNamespace(manager=SimpleNamespace(ollama=client, initial_reservations=initial),
                                  capacity=SimpleNamespace(),
                                  settings=SimpleNamespace(stint_policy=StintPolicy(capacity_parallel=True)))
        source = ManagerCapacitySource(runtime, None)
        source.permitted_model = Mock(return_value=True)
        source.observed_residency = {
            ('gpu', 'warm'): ('warm', SimpleNamespace(backend='ollama'), 'lease-1'),
            ('gpu', 'cold'): ('cold', None, None),
        }
        source.observed_cold_reservations['gpu', 'cold'] = ('lease-2', time.time() + 60)
        with patch('ollama.config.AUTO_EVICT', False):
            self.assertTrue(source.permitted_pair('gpu', 'warm', 'cold'))
            initial.snapshot.return_value = {'state': 'reserved', 'lease_id': 'different-lease'}
            self.assertFalse(source.permitted_pair('gpu', 'warm', 'cold'))
