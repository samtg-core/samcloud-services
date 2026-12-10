"""A turn that answered and was never yielded keeps its place and blocks nothing.

Task 1931, Obelisk 10 Dec 2026. hermes-obelisk's turn ran a call on engine A
that ended with a final answer at 08:06:12 UTC (execution f87febf3, finish
`stop`). The seat did not yield the turn, so the grant stayed granted and idle
until its next call at 10:30:42. Obelisk sets no idle grace (Sam, ticket 1206:
no clock on a turn in use), so nothing handed it off, and it was the only
owner. A call joined beside the owners only when each owner held a tool call,
not an answer. creative's vision call, producer's call on A, and producer's
and samcloud's turns on B queued behind it for 2 h 24 min, while both engines
released their weights and the capacity source read them as available.

An idle owner's completed call now counts as its call whether it asked for
tools or answered. Others join beside it, and its own next call resumes in its
place, after any held tool turn's continuation.

    python -m unittest -v ollama.test_answered_owner
"""
import unittest

from . import test_engine_slots as slots

A, B, VLM = slots.A, slots.B, 'vlm'
NO_VLM = dict(permitted=lambda _, model: model != VLM, pair=lambda _, first, second: second != VLM)


class AnsweredOwner(slots.Journal):
    """The real journal, 4 slots per engine (Obelisk since 10 Dec 05:40 UTC)."""

    def answered_on_a(self, owner='obelisk'):
        grant, call = self.turn(owner)
        self.started(owner, call, A)
        self.journal.finish(call, slots.ANSWER)
        saved = self.grant(owner, grant)
        self.assertEqual((saved['state'], saved['active_execution'], saved['yield_requested']),
                         ('granted', None, 0), 'the answered turn stays the owner')
        return grant

    def ten_dec_queue(self):
        """08:06 UTC: obelisk's turn answered on A; creative's turn on B waits on its vision child."""
        obelisk, obelisk_call = self.turn('obelisk')
        self.started('obelisk', obelisk_call, A)
        creative = self.journal.submit('creative', 'turn', 'gpu-0', B)
        creative_call = self.call('creative', creative['id'], 'first')
        self.started('creative', creative_call, B)
        self.journal.finish(creative_call, slots.TOOLS)
        child = self.journal.submit('creative', 'vision', 'gpu-0', VLM, lifetime='execution')
        vision = self.call('creative', child['id'], 'v1', yield_grant_keys=('turn',))
        self.journal.finish(obelisk_call, slots.ANSWER)
        self.assertIsNone(self.dispatch(**NO_VLM))  # parks creative behind its child
        aux = self.journal.submit('producer', 'aux', 'gpu-0', A, lifetime='execution')
        self.call('producer', aux['id'], 'p1')
        producer = self.journal.submit('producer', 'turn', 'gpu-0', B)
        self.call('producer', producer['id'], 'pt1')
        samcloud = self.journal.submit('samcloud', 'turn', 'gpu-0', B)
        self.call('samcloud', samcloud['id'], 's1')
        owners = self.journal.db.execute("SELECT owner FROM grants WHERE state IN ('granted','uncertain')").fetchall()
        self.assertEqual([row['owner'] for row in owners], ['obelisk'])
        return obelisk, vision

    def test_replay_10_dec_calls_run_beside_a_turn_that_answered(self):
        obelisk, vision = self.ten_dec_queue()
        started = self.drain()
        self.assertEqual(sorted(started), [('creative', VLM), ('producer', A), ('producer', B), ('samcloud', B)],
                         'on main these four waited until obelisk called again (10:30:42)')
        self.assertEqual(self.state('creative', vision), 'running')
        saved = self.grant('obelisk', obelisk)
        self.assertEqual((saved['state'], saved['handoff_reason']), ('granted', None), 'obelisk keeps its place')
        # 10:30:42: obelisk's next call resumes on A beside them.
        follow = self.call('obelisk', obelisk, 'second')
        self.started('obelisk', follow, A)

    def test_replay_10_dec_a_vision_call_that_cannot_start_keeps_first_claim_on_new_memory(self):
        # The head-of-line rule (#258) still holds beside an answered owner:
        # producer's call joins A, where the owner is, with no new memory. The
        # turns for cold B need a new reservation and wait behind the vision head.
        _, vision = self.ten_dec_queue()
        self.assertEqual(self.drain(**NO_VLM), [('producer', A)])
        self.assertEqual(self.state('creative', vision), 'queued')
        item = self.dispatch()  # memory frees for the VLM
        self.assertEqual((item['execution']['id'], item['grant']['model']), (vision, VLM))
        self.assertEqual(sorted(self.drain()), [('producer', B), ('samcloud', B)])

    def test_a_new_turn_runs_beside_an_answered_owner_on_its_engine(self):
        self.answered_on_a()
        (_, _, call), = self.waiters(1)
        item = self.dispatch()
        self.assertIsNotNone(item, 'a new turn waited on an idle owner that had answered')
        self.assertEqual(item['execution']['id'], call)

    def test_the_answered_owners_next_call_takes_its_slot_ahead_of_waiters(self):
        owner = self.answered_on_a()
        self.assertEqual(len(self.drain()), 0)
        self.waiters(7)
        self.assertEqual(len(self.drain()), 7, 'three join A beside the owner, four take B')
        self.assertEqual((self.holders(A), self.holders(B)), (4, 4))
        late = self.waiters(1, start=8)
        follow = self.call('obelisk', owner, 'second')
        self.started('obelisk', follow, A)
        self.assertEqual(self.state('w8', late[0][2]), 'queued')

    def test_a_held_tool_turns_continuation_goes_before_an_answered_turns_next_call(self):
        answered = self.answered_on_a('one')
        tool, tool_call = self.turn('two')
        self.started('two', tool_call, B)  # the empty engine before a shared slot
        self.journal.finish(tool_call, slots.TOOLS)
        next_turn = self.call('one', answered, 'second')
        result = self.call('two', tool, 'tool-result')
        self.assertEqual([self.dispatch()['execution']['id'] for _ in range(2)], [result, next_turn])


class OneSlot(slots.Journal):
    """One call per engine: the answered owner keeps its engine; others take the other one."""

    slots = 1

    def test_an_answered_owner_keeps_a_and_a_waiter_takes_b(self):
        owner = AnsweredOwner.answered_on_a(self)
        (_, _, first), (_, _, second) = self.waiters(2)
        self.assertEqual(self.drain(), [('w1', B)])
        self.assertEqual(self.state('w2', second), 'queued', 'A is still the answered turn\'s place')
        follow = self.call('obelisk', owner, 'second')
        self.started('obelisk', follow, A)


if __name__ == '__main__':
    unittest.main()
