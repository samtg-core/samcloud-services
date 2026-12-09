"""A pooled turn keeps its worker within the turn and releases it at turn end.

Doc 1205 I-4, task 1928. On Obelisk (9 Dec, 10:53 UTC) calls of grants still
assigned to worker A after their turns had ended waited 20-27 min while worker
B was free: A was held by another seat's grant, idle in dependency_return.
"""
from pathlib import Path
import tempfile
import time
import unittest

from .inference_arbiter import Arbiter, StintPolicy

A, B = 'eng', 'eng-b'
TOOLS = {'choices': [{'finish_reason': 'tool_calls'}]}
ANSWER = {'choices': [{'finish_reason': 'stop'}]}


class TurnEndUnpin(unittest.TestCase):
    policy = StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]})

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'queue.sqlite'
        self.open()

    def open(self, policy=None):
        self.journal = Arbiter(self.path, stint_policy=policy or self.policy)
        self.addCleanup(self.journal.close)

    def reopen(self):
        self.journal.close()
        self.open()

    def turn(self, owner, key='turn', call='first'):
        grant = self.journal.submit(owner, key, 'gpu-0', A)
        return grant['id'], self.call(owner, grant['id'], call)

    def call(self, owner, grant_id, key, **kwargs):
        return self.journal.enqueue(grant_id, owner, key, {'operation': 'chat'}, **kwargs)['id']

    def dispatch(self, permitted=lambda *_: True):
        return self.journal.dispatch_next('gpu-0', permitted_model=permitted,
                                          permitted_pair=lambda *_: True)

    def assigned(self, owner, grant_id):
        row = self.journal.db.execute('SELECT model,worker_assigned FROM grants WHERE id=?',
                                      (grant_id,)).fetchone()
        return row['model'], row['worker_assigned']

    def running_on(self, owner, execution_id):
        self.assertEqual(self.journal.execution(execution_id, owner)['state'], 'running')
        grant = self.journal.execution(execution_id, owner)['grant_id']
        return self.journal.get(grant, owner)['model']

    def ended_turn_on_a(self):
        """X answers on A and its owner yields the turn."""
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('producer', 'turn', 'first')
        return x

    def held_by_dependency_return(self, owner='obelisk'):
        """Y runs on A, calls a vision tool, and is handed back A: idle in dependency_return."""
        y, first = self.turn(owner)
        self.assertEqual(self.dispatch()['grant']['model'], A)
        self.journal.finish(first, TOOLS)
        child = self.journal.submit(owner, 'vision', 'gpu-0', 'vision', lifetime='execution')
        vision = self.call(owner, child['id'], 'vision', yield_grant_keys=('turn',))
        self.assertEqual(self.dispatch()['execution']['id'], vision)
        self.journal.finish(vision, {'answer': 'a hip roof'})
        saved = self.journal.get(y, owner)
        self.assertEqual((saved['state'], saved['handoff_reason'], saved['model']),
                         ('granted', 'dependency_return', A))
        return y

    # 1. The measured shape.
    def test_ended_turn_runs_on_free_worker_while_its_last_worker_is_held(self):
        x = self.ended_turn_on_a()
        self.held_by_dependency_return()
        nxt = self.call('producer', x, 'next-turn')
        # The capacity source stages B for it, not A.
        self.assertEqual(self.journal.pending_models('gpu-0'), [B])
        item = self.dispatch()
        self.assertIsNotNone(item)
        self.assertEqual((item['execution']['id'], item['grant']['model']), (nxt, B))
        self.assertEqual(self.assigned('producer', x), (B, 1))

    # 2. Soft affinity.
    def test_ended_turn_prefers_its_last_worker_when_it_is_free(self):
        peer, peer_call = self.turn('obelisk')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.journal.finish(peer_call, ANSWER)
        self.journal.yield_by_key('obelisk', 'turn', 'first')
        nxt = self.call('producer', x, 'next-turn')
        _, fresh = self.turn('creative')
        self.assertEqual(self.journal.pending_models('gpu-0'), [B, A])
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), B)
        self.assertEqual(self.dispatch()['execution']['id'], fresh)
        self.assertEqual(self.running_on('creative', fresh), A)

    def test_ended_turn_takes_the_other_worker_when_its_last_one_is_busy(self):
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        _, peer_call = self.turn('obelisk')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(peer_call, ANSWER)  # B's lane hands off at once
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('producer', 'turn', 'first')
        _, holder_call = self.turn('creative')
        self.assertEqual(self.dispatch()['grant']['model'], A)  # placed first, takes A
        nxt = self.call('producer', x, 'next-turn')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), B)
        self.assertEqual(self.journal.execution(holder_call, 'creative')['state'], 'running')

    # 3. Within a turn the pin holds (unchanged).
    def test_tool_round_keeps_its_worker_while_the_other_is_free(self):
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        self.journal.finish(first, TOOLS)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'external_wait')
        # A goes unavailable: the tool turn is parked in its place, still on A.
        self.assertIsNone(self.dispatch(lambda _, model: model != A))
        self.assertEqual(self.journal.get(x, 'producer')['state'], 'queued')
        self.assertEqual(self.assigned('producer', x), (A, 1))
        nxt = self.call('producer', x, 'after-tool')
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'external_return')
        self.assertEqual(self.journal.pending_models('gpu-0'), [A])
        self.assertIsNone(self.dispatch(lambda _, model: model != A))
        self.assertEqual(self.journal.execution(nxt, 'producer')['state'], 'queued')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), A)

    def test_handoff_between_calls_keeps_the_worker_until_the_turn_ends(self):
        self.journal.close()
        self.open(StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}, fairness_seconds=60))
        x, first = self.turn('producer')
        self.dispatch()
        self.journal.finish(first, TOOLS)
        self.turn('obelisk')
        self.journal.db.execute('UPDATE grants SET stint_started=? WHERE id=?', (time.time() - 120, x))
        # The fairness bound hands A to the waiting turn between two calls of this one.
        self.journal.dispatch_next('gpu-0', permitted_model=lambda *_: True)
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'fair_share')
        self.assertEqual(self.assigned('producer', x), (A, 1))
        # The late lifecycle event of the tool-calling call does not end the turn.
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertEqual(self.assigned('producer', x), (A, 1))
        # Its terminal receipt does.
        self.journal.yield_by_key('producer', 'turn', 'first', terminal_turn=True)
        self.assertEqual(self.assigned('producer', x), (A, 0))

    # 4. Idle grace ends the turn.
    def test_idle_grace_releases_the_worker(self):
        self.journal.close()
        self.open(StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}, idle_grace_seconds=30))
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        self.journal.finish(first, ANSWER)
        self.journal.db.execute('UPDATE grants SET idle_since=? WHERE id=?', (time.time() - 60, x))
        _, waiting = self.turn('creative')
        self.assertEqual(self.dispatch()['execution']['id'], waiting)
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'idle_grace')
        self.assertEqual(self.assigned('producer', x), (A, 0))
        self.assertEqual(self.running_on('creative', waiting), A)
        nxt = self.call('producer', x, 'next-turn')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), B)

    def test_lapsed_tool_park_releases_the_worker(self):
        self.journal.close()
        self.open(StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}, idle_grace_seconds=30))
        x, first = self.turn('producer')
        self.dispatch()
        self.journal.finish(first, TOOLS)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertIsNone(self.dispatch(lambda _, model: model != A))  # parked, state queued
        self.journal.db.execute('UPDATE grants SET idle_since=? WHERE id=?', (time.time() - 60, x))
        self.assertIsNone(self.dispatch(lambda _, model: model != A))  # _expire_parked
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'idle_grace')
        self.assertEqual(self.assigned('producer', x), (A, 0))
        nxt = self.call('producer', x, 'late')
        self.assertEqual(self.dispatch(lambda _, model: model != A)['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), B)

    def test_late_return_from_a_tool_park_releases_the_worker(self):
        self.journal.close()
        self.open(StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}, idle_grace_seconds=30))
        x, first = self.turn('producer')
        self.dispatch()
        self.journal.finish(first, TOOLS)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertIsNone(self.dispatch(lambda _, model: model != A))
        self.journal.db.execute('UPDATE grants SET idle_since=? WHERE id=?', (time.time() - 60, x))
        self.call('producer', x, 'late')  # enqueue sees the lapsed grace first
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'idle_grace')
        self.assertEqual(self.assigned('producer', x), (A, 0))

    # 5. A dependency child of a pinned parent inherits its worker (unchanged).
    def test_dependency_child_inherits_its_parents_worker(self):
        self.turn('obelisk')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        parent, first = self.turn('producer', 'parent')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(first, TOOLS)
        child = self.journal.submit('producer', 'compact', 'gpu-0', A, lifetime='execution')
        call = self.call('producer', child['id'], 'compact', yield_grant_keys=('parent',))
        self.assertEqual(self.assigned('producer', child['id']), (B, 1))
        self.assertEqual(self.dispatch()['execution']['id'], call)
        self.assertEqual(self.running_on('producer', call), B)
        self.assertEqual(self.assigned('producer', parent), (B, 1))

    def test_yield_for_an_outstanding_dependency_keeps_the_worker(self):
        parent, first = self.turn('producer', 'parent')
        self.dispatch()
        self.journal.finish(first, TOOLS)
        helper = self.journal.submit('producer', 'helper', 'gpu-0', 'other')
        self.call('producer', helper['id'], 'helper', yield_grant_keys=('parent',))
        self.dispatch()
        saved = self.journal.get(parent, 'producer')
        self.assertEqual((saved['state'], saved['handoff_reason']), ('queued', 'explicit_yield'))
        self.assertEqual(self.assigned('producer', parent), (A, 1))

    # 6. The release is a journal column: it survives a restart.
    def test_released_worker_survives_restart(self):
        x = self.ended_turn_on_a()
        self.held_by_dependency_return()
        self.reopen()
        self.assertEqual(self.assigned('producer', x), (A, 0))
        nxt = self.call('producer', x, 'next-turn')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('producer', nxt), B)

    # Second-lane turn ends.
    def test_second_lane_final_answer_releases_and_failure_keeps(self):
        self.turn('obelisk')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        x, first = self.turn('producer')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(first, {'error': 'engine'}, failed=True)
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'parallel_call_ended')
        self.assertEqual(self.assigned('producer', x), (B, 1))
        # Its owner's lifecycle event ends the turn.
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertEqual(self.assigned('producer', x), (B, 0))
        y, second = self.turn('creative')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(second, ANSWER)
        self.assertEqual(self.journal.get(y, 'creative')['handoff_reason'], 'parallel_call_ended')
        self.assertEqual(self.assigned('creative', y), (B, 0))

    def test_owner_gone_releases_a_parked_worker(self):
        x, first = self.turn('producer')
        self.dispatch()
        self.journal.finish(first, TOOLS)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertIsNone(self.dispatch(lambda _, model: model != A))
        self.journal.yield_by_keys('producer', ['turn'])
        self.assertEqual(self.journal.get(x, 'producer')['handoff_reason'], 'explicit_yield')
        self.assertEqual(self.assigned('producer', x), (A, 0))

    def test_single_worker_offering_is_unchanged(self):
        self.journal.close()
        self.open(StintPolicy(capacity_parallel=True))
        x, first = self.turn('producer')
        self.dispatch()
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertEqual(self.assigned('producer', x), (A, 1))


if __name__ == '__main__':
    unittest.main()
