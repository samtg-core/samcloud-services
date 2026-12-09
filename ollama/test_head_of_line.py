"""A head that cannot start keeps first claim on new memory, and blocks nothing else.

claude-producer's decision on task 1931 (10 Dec 2026): a call that needs no new
memory may pass a head that cannot start. That is a call joining a running
engine's free slot, or one whose turn already holds a slot on its engine.
Anything that needs a new reservation still waits behind the head, in order,
so the head gets the next free memory first. Refined on the #258 review: only
a head the capacity check refuses can be passed. An aged, registry-first or
foreign head gets its memory by the device draining, so nothing passes it
(test_head_of_line_review).

On 9 Dec from 18:56 to 23:03 UTC, a vision call that could not start headed
Obelisk's queue. Every pooled turn behind it waited, up to 3.6 h, while
engine A ran one call. The #251 review scenarios rv5, rv6 and rv7 are the
same gap with engine slots; rv7 is decided the other way (drain).

    python -m unittest -v ollama.test_head_of_line
"""
import time
import unittest

from . import test_engine_slots as slots
from . import test_per_worker_lend as lend

A, B, VLM = slots.A, slots.B, 'vlm'
NO_VLM = dict(permitted=lambda _, model: model != VLM, pair=lambda _, first, second: second != VLM)
NO_B = dict(permitted=lambda _, model: model != B, pair=lambda _, first, second: second != B)


class HeadOfLine(slots.Journal):
    """The real journal, 4 slots per engine."""

    def handed_off(self, owner, grant_id):
        """The turn loses its place between calls (capacity_changed), as the producer's did at 18:56:29."""
        with self.journal.transaction():
            row = self.journal._owned(grant_id, owner)
            self.journal._handoff(dict(row), 'capacity_changed', time.time())
        self.assertEqual(self.grant(owner, grant_id)['state'], 'queued')

    def test_replay_9_dec_pooled_turns_join_a_free_slot_past_a_vision_call_that_cannot_start(self):
        # samcloud's turn runs on A. The producer's turn ran beside it, asked for a
        # tool, and was handed off before its vision call was enqueued, so the call
        # has no continuation. Vision does not fit. obelisk, creative and the
        # producer's next turn queue behind it.
        samcloud, samcloud_call = self.turn('samcloud')
        self.started('samcloud', samcloud_call, A)
        producer, producer_call = self.turn('producer')
        self.started('producer', producer_call, B)
        self.journal.finish(producer_call, slots.TOOLS)
        self.handed_off('producer', producer)
        child = self.journal.submit('producer', 'vision', 'gpu-0', VLM, lifetime='execution')
        vision = self.call('producer', child['id'], 'v1', yield_grant_keys=('turn',))
        behind = self.waiters(3, start=1)
        started = self.drain(**NO_VLM)
        self.assertEqual(sorted(started), [('w1', A), ('w2', A), ('w3', A)],
                         'the pooled turns could join A with no new memory')
        self.assertEqual(self.state('producer', vision), 'queued')
        self.assertEqual(self.state('samcloud', samcloud_call), 'running')
        # Once vision fits, it starts next.
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (vision, VLM))
        self.assertEqual(len(behind), 3)

    def test_a_big_memory_head_gets_the_next_free_memory_first(self):
        # 'pinned' needs B, which has no memory yet. w1 can join A's free slot and
        # passes. 'late' also needs B, so it needs new memory and stays behind.
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        pinned = self.journal.submit('pinned', 'turn', 'gpu-0', B)
        pinned_call = self.call('pinned', pinned['id'], 'first')
        (_, _, w1_call), = self.waiters(1)
        late = self.journal.submit('late', 'turn', 'gpu-0', B)
        late_call = self.call('late', late['id'], 'first')
        self.assertEqual(self.drain(**NO_B), [('w1', A)])
        self.assertEqual((self.state('pinned', pinned_call), self.state('late', late_call)), ('queued', 'queued'))
        # Memory frees for B: the head takes it before the later call that needs it.
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (pinned_call, B))
        self.assertEqual(self.state('w1', w1_call), 'running')

    def test_a_pass_never_joins_the_worker_the_heads_parent_may_lend(self):
        # 'one' on A waits on its own vision child, which does not fit: A is the
        # worker rule 3b would lend it. A later turn joins B, where 'two' runs, not A.
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        two, two_call = self.turn('two')
        self.started('two', two_call, B)
        self.journal.finish(one_call, slots.TOOLS)
        child = self.journal.submit('one', 'vision', 'gpu-0', VLM, lifetime='execution')
        self.call('one', child['id'], 'v1', yield_grant_keys=('turn',))
        self.assertIsNone(self.dispatch(**NO_VLM))  # parks 'one'; the child heads the queue
        self.waiters(2)
        self.assertEqual(self.drain(**NO_VLM), [('w1', B), ('w2', B)])
        self.assertEqual(self.holders(A), 1)

    # -- #251 review, rv5 and rv6 (claude-producer) ---------------------------
    def test_rv5_a_cold_pinned_head_blocks_joins_to_a_running_engine(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        pinned = self.journal.submit('pinned', 'turn', 'gpu-0', B)
        self.call('pinned', pinned['id'], 'first')
        (_, _, later), = self.waiters(1)
        item = self.dispatch(**NO_B)
        self.assertIsNotNone(item, 'a later waiter cannot join A while a cold head waits for B')

    def test_rv6_a_vision_child_waiting_for_memory_blocks_every_slot_join(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        two, two_call = self.turn('two')
        self.started('two', two_call, B)
        self.journal.finish(one_call, slots.TOOLS)
        child = self.journal.submit('one', 'vision', 'gpu-0', VLM, lifetime='execution')
        self.call('one', child['id'], 'v1', yield_grant_keys=('turn',))
        self.assertIsNone(self.dispatch(**NO_VLM))
        (_, _, later), = self.waiters(1)
        item = self.dispatch(**NO_VLM)
        self.assertIsNotNone(item, 'a new turn cannot join A or B while a vision child waits for memory')


class OneSlot(slots.Journal):
    """One call per engine (Obelisk's main config): a pass needs a free slot, so nothing changes."""

    slots = 1

    def test_a_turn_that_needs_a_new_reservation_still_waits_behind_the_head(self):
        one, one_call = self.turn('one')
        self.started('one', one_call, A)
        producer, producer_call = self.turn('producer')
        self.started('producer', producer_call, B)
        self.journal.finish(producer_call, slots.TOOLS)
        with self.journal.transaction():
            row = self.journal._owned(producer, 'producer')
            self.journal._handoff(dict(row), 'capacity_changed', time.time())
        child = self.journal.submit('producer', 'vision', 'gpu-0', VLM, lifetime='execution')
        self.call('producer', child['id'], 'v1', yield_grant_keys=('turn',))
        self.waiters(1)
        self.assertEqual(self.drain(**dict(NO_VLM, pair=lambda _, first, second: second not in (VLM, B))), [])


class ForeignHead(slots.SlotsWithRuleThreeB):
    """#251 review rv7, decided on the #258 review: a foreign lease that does not fit gets the drain."""

    async def test_rv7_an_image_lease_that_does_not_fit_holds_new_turns_so_the_device_drains(self):
        await self.engines_busy()
        await self.join(self.turn('guest', 'g-turn'), 'g1', lend.B)
        self.journal.yield_by_key('creative', 'b-turn', 'b1')
        image = self.service('image', lend.IMAGE_MB)
        await self.refresh()
        await self.settled()
        self.assertEqual(image['status'], 'queued')
        self.assertIsNotNone(self.journal.foreign_head_arrivals.get('gpu'))
        fresh = self.turn('new', 'n-turn')
        self.journal.enqueue(fresh['id'], 'new', 'n1', {'operation': 'chat'})
        self.assertIsNone(self.dispatch(), 'a turn placed after the queued image lease started')


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for case in (HeadOfLine, OneSlot):
        suite.addTests(case(name) for name in loader.getTestCaseNames(case) if name.startswith('test_'))
    # ForeignHead inherits the rule 3b suite; only its own scenario runs here.
    suite.addTest(ForeignHead('test_rv7_an_image_lease_that_does_not_fit_holds_new_turns_so_the_device_drains'))
    return suite


if __name__ == '__main__':
    unittest.main()
