"""Head-of-line bound (ticket 1242): a capacity-blocked call is not passed forever.

Obelisk, 4 Dec 2026: lane B (dflash2-128k-b) had back-to-back turns from two
owners; lane A (dflash2-128k) could not fit beside it, so every handoff picked
the next lane-B turn and lane A's calls waited from 12:29 on.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .inference_arbiter import Arbiter, StintPolicy

A, B, LOW = 'lane-a', 'lane-b', 'qwen4'


class HeadWait(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = 1000.0
        self.clock = patch('ollama.inference_arbiter.time.time', side_effect=lambda: self.now)
        self.clock.start()
        self.resident = B  # the model whose worker holds the device

    def tearDown(self):
        self.a.close()
        self.clock.stop()
        self.temp.cleanup()

    def arbiter(self, **policy):
        self.a = Arbiter(Path(self.temp.name) / 'queue.sqlite',
                         stint_policy=StintPolicy(capacity_parallel=True, **policy))

    def permitted(self, resource, model):
        return model == self.resident

    def dispatch(self):
        return self.a.dispatch_next('gpu', permitted_model=self.permitted,
                                    permitted_pair=lambda *_: True)

    def call(self, owner, model, key, scope=None):
        grant = self.a.submit(owner, scope or f'{owner}/{model}', 'gpu', model)
        return grant, self.a.enqueue(grant['id'], owner, key, {'operation': 'chat'})

    def turn(self, owner, key):
        """One lane-B turn: dispatch, finish, yield. Returns the model it ran."""
        item = self.dispatch()
        if item is None:
            return None
        self.a.finish(item['execution']['id'], {'answer': 'done'})
        self.a.request_yield(item['grant']['id'], item['grant']['owner'])
        return item['grant']['model']

    def busy_lane_b(self, rounds, step=60):
        ran = []
        for i in range(rounds):
            for owner in ('creative', 'producer'):
                self.call(owner, B, f'{owner}-{i}', scope=f'{owner}/{i}')  # one turn each
            self.now += step
            ran.append(self.turn('creative', i))
            ran.append(self.turn('producer', i))
        return ran

    def test_without_the_bound_lane_b_passes_lane_a_forever(self):
        self.arbiter()
        _, waiting = self.call('obelisk', A, 'a1')
        ran = self.busy_lane_b(30)  # 30 minutes of back-to-back lane-B turns
        self.assertEqual(set(ran), {B})
        self.assertEqual(self.a.execution(waiting['id'], 'obelisk')['state'], 'queued')

    def test_bound_stops_other_models_passing_and_leaves_the_device_idle(self):
        self.arbiter(head_wait_seconds=600)
        _, waiting = self.call('obelisk', A, 'a1')
        ran = self.busy_lane_b(30)
        # Lane B runs until lane A's call has waited 600 s, then nothing passes it.
        self.assertIn(None, ran)
        first_stop = ran.index(None)
        self.assertTrue(all(model is None for model in ran[first_stop:]))
        self.assertLessEqual(first_stop, 2 * (600 // 60) + 2)
        self.assertFalse(self.a.turn_held('gpu'))  # the resident can now be evicted
        self.resident = A  # idle eviction made room; lane A loads
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], waiting['id'])

    def test_incumbent_turn_that_began_after_the_head_hands_off_between_calls(self):
        self.arbiter(head_wait_seconds=600)
        _, waiting = self.call('obelisk', A, 'a1')
        self.now += 5
        grant, first = self.call('creative', B, 'c1')
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], first['id'])
        self.a.finish(first['id'], {'answer': 'tool round'})
        self.now += 700  # a long tool loop; lane A has waited past the bound
        follow = self.a.enqueue(grant['id'], 'creative', 'c2', {'operation': 'chat'})
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.a.get(grant['id'], 'creative')['handoff_reason'], 'head_wait')
        self.assertEqual(self.a.execution(follow['id'], 'creative')['state'], 'queued')
        self.assertFalse(self.a.turn_held('gpu'))

    def test_a_turn_already_running_when_the_head_arrived_still_hands_off_between_calls(self):
        self.arbiter(head_wait_seconds=600)
        grant, first = self.call('creative', B, 'c1')
        self.dispatch()
        self.a.finish(first['id'], {'answer': 'tool round'})
        self.now += 5
        _, waiting = self.call('obelisk', A, 'a1')
        self.now += 300  # inside the bound: the turn keeps its affinity
        follow = self.a.enqueue(grant['id'], 'creative', 'c2', {'operation': 'chat'})
        self.assertEqual(self.dispatch()['execution']['id'], follow['id'])
        self.a.finish(follow['id'], {'answer': 'tool round'})
        self.now += 400  # lane A has now waited 700 s
        self.a.enqueue(grant['id'], 'creative', 'c3', {'operation': 'chat'})
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.a.get(grant['id'], 'creative')['handoff_reason'], 'head_wait')
        self.resident = A
        self.assertEqual(self.dispatch()['execution']['id'], waiting['id'])

    def test_a_long_turn_yields_to_a_same_model_waiter_past_the_bound(self):
        # Obelisk 4 Dec: creative's 90-minute turn kept producer (same lane) waiting 87 min.
        self.arbiter(head_wait_seconds=600)
        grant, first = self.call('creative', B, 'c1')
        self.dispatch()
        _, other = self.call('producer', B, 'p1')
        for i in range(2, 30):
            self.a.finish(first['id'], {'answer': 'tool round'})
            self.now += 60
            first = self.a.enqueue(grant['id'], 'creative', f'c{i}', {'operation': 'chat'})
            item = self.dispatch()
            if item['execution']['id'] == other['id']:
                break
        self.assertEqual(item['execution']['id'], other['id'])
        self.assertLessEqual(self.now - 1000, 600 + 60)
        self.assertEqual(self.a.get(grant['id'], 'creative')['handoff_reason'], 'head_wait')

    def test_a_normal_turn_ignores_a_waiting_low_priority_call(self):
        self.arbiter(head_wait_seconds=600, priority={LOW: 'low'})
        grant, first = self.call('creative', B, 'c1')
        self.dispatch()
        self.call('ladder', LOW, 'q1')
        self.a.finish(first['id'], {'answer': 'tool round'})
        self.now += 5000
        follow = self.a.enqueue(grant['id'], 'creative', 'c2', {'operation': 'chat'})
        self.assertEqual(self.dispatch()['execution']['id'], follow['id'])

    def test_low_priority_head_never_holds_back_normal_work(self):
        self.arbiter(head_wait_seconds=600, priority={LOW: 'low'})
        _, low = self.call('ladder', LOW, 'q1')
        ran = self.busy_lane_b(30)
        self.assertEqual(set(ran), {B})
        self.assertEqual(self.a.execution(low['id'], 'ladder')['state'], 'queued')

    def test_normal_head_behind_a_low_one_is_still_protected(self):
        self.arbiter(head_wait_seconds=600, priority={LOW: 'low'})
        self.call('ladder', LOW, 'q1')
        _, waiting = self.call('obelisk', A, 'a1')
        ran = self.busy_lane_b(30)
        self.assertIn(None, ran)
        self.resident = A
        self.assertEqual(self.dispatch()['execution']['id'], waiting['id'])

    def test_same_model_order_is_unchanged(self):
        self.arbiter(head_wait_seconds=600)
        self.now -= 10_000
        _, old = self.call('creative', B, 'old')
        self.now += 10_000
        _, new = self.call('producer', B, 'new')
        self.assertEqual(self.dispatch()['execution']['id'], old['id'])

    def test_policy_validation(self):
        self.a = Arbiter(Path(self.temp.name) / 'q.sqlite')
        for bad in (0, -1, float('inf'), True):
            with self.assertRaises(ValueError):
                StintPolicy(head_wait_seconds=bad)
        with self.assertRaises(ValueError):
            StintPolicy(priority={'m': 'urgent'})
        policy = StintPolicy(head_wait_seconds=600, priority={'b': 'low', 'a': 'high'})
        self.assertEqual(policy.priority, (('a', 'high'), ('b', 'low')))
        self.assertEqual((policy.rank('b'), policy.rank('x'), policy.rank('a')), (0, 1, 2))


if __name__ == '__main__':
    unittest.main()
