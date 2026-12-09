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


class Journal:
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


class TurnEndUnpin(Journal, unittest.TestCase):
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


class LegacyWorkerGrants(Journal, unittest.TestCase):
    """Grants opened on a worker's own name before worker groups have no offering.

    On Obelisk about half the live grants are like this, among them 8973b3c3
    from the 10:53 case (on A) and creative's grants on the -b engine.
    """

    def legacy(self, owner, model, key='turn', call='first'):
        grant = self.journal.submit(owner, key, 'gpu-0', model)
        # submit(model=A) opens a pooled grant today; before worker groups it did not.
        self.journal.db.execute('UPDATE grants SET offering=NULL,requested_model=NULL,worker_assigned=1 '
                                'WHERE id=?', (grant['id'],))
        self.assertEqual(self.saved(grant['id']), (None, None, model, 1))
        return grant['id'], self.call(owner, grant['id'], call)

    def saved(self, grant_id):
        return tuple(self.journal.db.execute(
            'SELECT offering,requested_model,model,worker_assigned FROM grants WHERE id=?',
            (grant_id,)).fetchone())

    def resubmit(self, owner, model, permitted_group=True):
        # The API passes member_offering only when the caller may use the group's name.
        member = A if permitted_group and model != A else None
        return self.journal.submit(owner, 'turn', 'gpu-0', model, member_offering=member)['id']

    def test_legacy_grant_on_a_ends_its_turn_and_runs_on_b(self):
        from .inference_api import public_grant
        x, first = self.legacy('obelisk', A)
        self.assertEqual(self.dispatch()['grant']['model'], A)
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('obelisk', 'turn', 'first')
        self.assertEqual(self.saved(x), (A, None, A, 0))
        self.assertEqual(public_grant(self.journal.get(x, 'obelisk'))['model'], A)
        self.assertEqual(self.resubmit('obelisk', A), x)
        self.held_by_dependency_return('producer')
        nxt = self.call('obelisk', x, 'next-turn')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('obelisk', nxt), B)

    def test_legacy_grant_on_b_ends_its_turn_and_runs_on_a(self):
        from .inference_api import public_grant
        holder, holder_call = self.turn('producer', 'holder')
        self.assertEqual(self.dispatch()['grant']['model'], A)
        x, first = self.legacy('creative', B)
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.finish(first, ANSWER)  # a second-lane final answer ends the turn
        self.assertEqual(self.saved(x), (None, None, B, 1))  # the journal cannot see permission
        # The owner's next submit carries it: the grant joins the group, free, as it was asked for.
        self.assertEqual(self.resubmit('creative', B), x)
        self.assertEqual(self.saved(x), (A, B, B, 0))
        self.assertEqual(public_grant(self.journal.get(x, 'creative'))['model'], B)
        self.assertEqual(self.resubmit('creative', B), x)
        # B is taken by another turn and A frees up: the next turn runs on A.
        _, b_holder = self.turn('samcloud', 'b-holder')
        self.assertEqual(self.dispatch()['grant']['model'], B)
        self.journal.request_release(holder, 'producer')
        self.journal.finish(holder_call, ANSWER)
        nxt = self.call('creative', x, 'next-turn')
        self.assertEqual(self.dispatch()['execution']['id'], nxt)
        self.assertEqual(self.running_on('creative', nxt), A)
        self.assertEqual(self.journal.execution(b_holder, 'samcloud')['state'], 'running')

    def test_legacy_grant_on_b_without_permission_for_the_group_stays_on_b(self):
        x, first = self.legacy('creative', B)
        self.dispatch()
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('creative', 'turn', 'first')
        self.assertEqual(self.resubmit('creative', B, permitted_group=False), x)
        self.assertEqual(self.saved(x), (None, None, B, 1))

    def test_grant_on_a_model_outside_every_group_is_untouched(self):
        x, first = self.legacy('producer', 'other')
        self.assertEqual(self.dispatch()['grant']['model'], 'other')
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('producer', 'turn', 'first')
        self.assertEqual(self.resubmit('producer', 'other'), x)
        self.assertEqual(self.saved(x), (None, None, 'other', 1))

    def test_legacy_grant_keeps_its_worker_within_a_turn(self):
        for model in (A, B):
            with self.subTest(model=model):
                owner = 'seat-' + model
                x, first = self.legacy(owner, model)
                self.assertEqual(self.dispatch()['grant']['model'], model)
                self.journal.finish(first, TOOLS)
                self.journal.yield_by_key(owner, 'turn', 'first')
                other = lambda _, name: name != model
                self.assertIsNone(self.dispatch(other))  # parked on its worker
                # The owner resubmits before its next call; the grant joins its group but keeps the worker.
                self.assertEqual(self.resubmit(owner, model), x)
                self.assertEqual(self.saved(x), (A, None if model == A else B, model, 1))
                nxt = self.call(owner, x, 'after-tool')
                self.assertIsNone(self.dispatch(other))
                self.assertEqual(self.journal.execution(nxt, owner)['state'], 'queued')
                self.assertEqual(self.dispatch()['execution']['id'], nxt)
                self.assertEqual(self.running_on(owner, nxt), model)
                self.journal.finish(nxt, ANSWER)
                self.journal.yield_by_key(owner, 'turn', 'after-tool')
                self.assertEqual(self.saved(x), (A, None if model == A else B, model, 0))

    def test_restart_releases_turns_that_ended_before_the_change(self):
        legacy, first = self.legacy('obelisk', A)
        self.dispatch()
        self.journal.finish(first, ANSWER)
        self.journal.yield_by_key('obelisk', 'turn', 'first')
        pooled, second = self.turn('producer', 'pooled')
        self.dispatch()
        self.journal.finish(second, ANSWER)
        self.journal.yield_by_key('producer', 'pooled', 'first')
        parked, third = self.turn('creative', 'parked')
        self.dispatch()
        self.journal.finish(third, TOOLS)
        self.journal.yield_by_key('creative', 'parked', 'first')
        self.dispatch(lambda _, model: False)
        # As the live journal held them on 9 Dec, before this change.
        self.journal.db.execute('UPDATE grants SET offering=NULL WHERE id=?', (legacy,))
        self.journal.db.execute('UPDATE grants SET worker_assigned=1')
        self.reopen()
        self.assertEqual(self.saved(legacy), (A, None, A, 0))
        self.assertEqual(self.saved(pooled)[3], 0)
        saved = self.journal.get(parked, 'creative')
        self.assertEqual((saved['handoff_reason'], saved['worker_assigned']), ('external_wait', 1))

if __name__ == '__main__':
    unittest.main()
