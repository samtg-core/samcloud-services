"""#258 review scenarios (claude-producer, 10 Dec), kept as tests.

Each asserts what the refined rule asks for: no pass past an aged, registry-first
or foreign head, no younger call past a held head, joins still possible when a
turn on the running engine is in a tool round, and the own-slot pass placed
after the head.

    python -m unittest -v ollama.test_head_of_line_review
"""
import time
import unittest

from . import test_engine_slots as slots
from .inference_arbiter import StintPolicy

A, B, VLM = slots.A, slots.B, 'vlm'
NO_VLM = dict(permitted=lambda _, model: model != VLM, pair=lambda _, first, second: second != VLM)
UNKNOWN = dict(permitted=lambda *_: None, pair=lambda *_: None)


class Base(slots.Journal):
    head_wait = None
    priority = ()

    def open(self, policy=None):
        super().open(policy or StintPolicy(
            capacity_parallel=True, worker_groups={A: [A, B]}, slots_per_worker=4,
            head_wait_seconds=self.head_wait, priority=self.priority))

    def vision(self, owner='v'):
        grant = self.journal.submit(owner, 'turn', 'gpu-0', VLM)
        return self.call(owner, grant['id'], 'v1')

    def end_turn(self, owner, call_id):
        self.journal.finish(call_id, slots.ANSWER)
        self.journal.yield_by_key(owner, 'turn', 'first', terminal_turn=True)

    def stream(self, rounds, running=('x', None)):
        """New turns keep arriving; each dispatch, the oldest running turn then ends."""
        started, held = [], []
        owner, call = running
        for n in range(1, rounds + 1):
            self.turn(f's{n}')
            item = self.dispatch(**NO_VLM)
            if item is not None:
                started.append(item['grant']['owner'])
            self.end_turn(owner, call)
            held.append(self.journal.turn_held('gpu-0'))
            if item is None:
                break
            owner, call = item['grant']['owner'], item['execution']['id']
        return started, held


class AgedHead(Base):
    """Ticket 1242: once the head has waited head_wait_seconds, no other model's turn starts past it."""
    head_wait = 0.05

    def test_an_aged_vision_head_still_drains_the_device(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        vision = self.vision()
        time.sleep(0.1)
        started, held = self.stream(5, ('x', x_call))
        self.assertEqual(started, [], 'turns joined A past the aged head, so A never goes idle')
        self.assertEqual(held, [False])
        self.assertEqual(self.state('v', vision), 'queued')


class AgedHoldOrder(Base):
    """A head held by the aged head (not refused) is skipped; a younger call passes it."""
    head_wait = 0.05
    priority = ((VLM, 'high'),)

    def test_a_younger_call_never_passes_the_held_head(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        _, h_call = self.turn('h')            # older, needs no memory either
        self.assertIsNone(self.dispatch(**UNKNOWN))   # observation gap: nothing starts
        self.vision()                         # high priority, will age
        self.assertIsNone(self.dispatch(**UNKNOWN))
        time.sleep(0.1)
        _, w_call = self.turn('w')            # younger
        item = self.dispatch(**NO_VLM)
        if item is not None:
            self.assertEqual(item['grant']['owner'], 'h', 'w joined A while older h waits')
        self.assertEqual(self.state('w', w_call), 'queued')


class RegistryHead(Base):
    """Ticket 1876: no other model's turn starts past our own registry head; the device drains."""

    def test_a_registry_head_still_drains_the_device(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        vision = self.vision()
        self.journal.set_registry_head('gpu-0', VLM)
        started, held = self.stream(5, ('x', x_call))
        self.assertEqual(started, [], 'turns joined A past the registry head, so A never goes idle')
        self.assertEqual(held, [False])
        self.assertEqual(self.state('v', vision), 'queued')


class ToolRoundOnTheRunningEngine(Base):
    """9 Dec shape, plus one more turn on A in a tool round (no service lease is queued)."""

    def test_pooled_turns_still_join_a_when_a_turn_there_is_in_a_tool_round(self):
        _, s_call = self.turn('samcloud')
        self.started('samcloud', s_call, A)
        producer, p_call = self.turn('producer')
        self.started('producer', p_call, B)
        _, t_call = self.turn('tooler')
        self.started('tooler', t_call, A)
        self.tool_round('tooler', t_call)     # parked on its own tool, A still runs samcloud
        self.assertTrue(self.journal.shares_worker('gpu-0', A))  # so A is not lendable now
        self.journal.finish(p_call, slots.TOOLS)
        with self.journal.transaction():
            self.journal._handoff(dict(self.journal._owned(producer, 'producer')), 'capacity_changed', time.time())
        child = self.journal.submit('producer', 'vision', 'gpu-0', VLM, lifetime='execution')
        self.call('producer', child['id'], 'v1', yield_grant_keys=('turn',))
        self.waiters(2)
        self.assertNotEqual(self.drain(**NO_VLM), [], 'the 9 Dec freeze recurs')


class OwnSlotAfterTheHead(Base):
    """The branch the PR could not reach: a turn holding its slot, placed after the refused head."""

    def setup_parked_after_head(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        _, y_call = self.turn('y')
        self.started('y', y_call, B)
        vision = self.vision()                # refused head
        t, t_call = self.turn('t')            # placed after the head; joins A
        self.assertEqual(self.dispatch(**NO_VLM)['grant']['owner'], 't')
        self.tool_round('t', t_call)
        with self.journal.transaction():     # 18:56:29 shape: handed off while on its tool
            self.journal._handoff(dict(self.journal._owned(t, 't')), 'capacity_changed', time.time())
        self.end_turn('x', x_call)            # A now has no owner; t keeps its slot there
        self.assertNotIn(A, {g['model'] for g in self.journal.db.execute(
            "SELECT model FROM grants WHERE state='granted'")})
        self.assertGreater(self.grant('t', t)['queue_order'],
                           self.journal.db.execute("SELECT queue_order FROM grants WHERE owner='v'").fetchone()[0])
        return t, vision

    def test_a_turn_resumes_on_its_own_slot_past_a_refused_head(self):
        t, vision = self.setup_parked_after_head()
        _, w_call = self.turn('w')
        t_next = self.call('t', t, 'second')
        first = self.dispatch(**NO_VLM)
        self.assertEqual((first['grant']['owner'], first['grant']['model']), ('t', A))
        second = self.dispatch(**NO_VLM)      # A runs again (t), so w may join it
        self.assertEqual(second['grant']['owner'], 'w')
        self.assertEqual(self.state('v', vision), 'queued')

    def test_another_turn_never_takes_the_idle_engine_its_slot_holder_keeps(self):
        self.setup_parked_after_head()
        self.waiters(3, start=1)
        self.assertEqual(sorted(set(model for _, model in self.drain(**NO_VLM))), [B])

    def test_after_a_foreign_head_the_own_slot_waits(self):
        t, _ = self.setup_parked_after_head()
        self.journal.set_registry_head('gpu-0', None, foreign_at=time.time())
        time.sleep(0.01)
        self.call('t', t, 'second')
        self.assertIsNone(self.dispatch(**NO_VLM))


class ForeignHeadStream(Base):
    """A foreign lease queued first: the rule lets later turns join a running worker.

    On main nothing placed after it starts, so the device drains for it. Here a
    stream of later turns keeps A running; this documents the rule's own cost.
    """

    def test_a_foreign_head_still_gets_the_device(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        self.journal.set_registry_head('gpu-0', None, foreign_at=time.time())
        time.sleep(0.01)
        started, held = self.stream(5, ('x', x_call))
        self.assertEqual(started, [], 'turns placed after the foreign head keep A running')
        self.assertEqual(self.journal.turn_held('gpu-0', for_service=True), False)


class OneSlotUnchanged(Base):
    """1 slot: the aged and registry scenarios behave as on main (nothing passes)."""
    slots_per_worker = 1

    def open(self, policy=None):
        super(Base, self).open(policy or StintPolicy(
            capacity_parallel=True, worker_groups={A: [A, B]}, slots_per_worker=1))

    def test_one_slot_refused_vision_head_blocks_the_second_lane(self):
        _, x_call = self.turn('x')
        self.started('x', x_call, A)
        self.vision()
        self.waiters(2)
        self.assertEqual(self.drain(**dict(NO_VLM, pair=lambda _, first, second: second not in (VLM, B))), [])


if __name__ == '__main__':
    unittest.main()

