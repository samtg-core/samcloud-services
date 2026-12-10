"""A turn handed off by capacity_changed may take an idle peer of its offering (task 1931).

On Obelisk on 9 Dec, from 18:47 to 18:56 UTC, the producer's turn was pinned to
engine A. A served samcloud's work, and the producer's turn was handed off
capacity_changed three times while engine B stood resident and idle. #250 kept
the pin across in-turn handoffs. For capacity_changed it kept the turn on a
worker it could not use. The handoff now releases the pin as a turn end does:
the turn's last worker stays its first preference (its cache), and it pays a
cold prefill on the peer rather than wait. A turn parked on its own job
(external_wait) keeps its worker and its KV cache.

    python -m unittest -v ollama.test_capacity_changed_unpin
"""
import time
import unittest

from . import test_engine_slots as slots

A, B = slots.A, slots.B
A_BUSY = dict(permitted=lambda _, model: model != A, pair=lambda _, first, second: second != A)


class CapacityChangedUnpins(slots.Journal):
    """One call per engine, Obelisk's main config."""

    slots = 1

    def handed_off(self, owner, grant_id):
        """The turn's worker reads unavailable between its calls (capacity_changed)."""
        with self.journal.transaction():
            self.journal._handoff(dict(self.journal._owned(grant_id, owner)), 'capacity_changed', time.time())

    def test_replay_9_dec_the_turn_takes_the_idle_peer_instead_of_waiting_for_its_busy_worker(self):
        producer, first = self.turn('producer')
        self.started('producer', first, A)
        self.journal.finish(first, slots.TOOLS)
        self.handed_off('producer', producer)
        saved = self.grant('producer', producer)
        self.assertEqual((saved['state'], saved['handoff_reason'], saved['worker_assigned'], saved['model']),
                         ('queued', 'capacity_changed', 0, A))
        samcloud, s_call = self.turn('samcloud')
        self.started('samcloud', s_call, A)  # A now serves samcloud
        second = self.call('producer', producer, 'second')
        self.started('producer', second, B, **A_BUSY)  # B is idle: on main this returned None

    def test_the_turn_returns_to_its_own_worker_when_it_is_free(self):
        producer, first = self.turn('producer')
        self.started('producer', first, A)
        self.journal.finish(first, slots.TOOLS)
        self.handed_off('producer', producer)
        second = self.call('producer', producer, 'second')
        self.started('producer', second, A)  # A first: its prefix cache is there

    def test_a_turn_parked_on_its_own_job_keeps_its_worker(self):
        producer, first = self.turn('producer')
        self.started('producer', first, A)
        self.tool_round('producer', first)  # external_wait: its own tool runs
        self.handed_off('producer', producer)
        saved = self.grant('producer', producer)
        self.assertEqual((saved['handoff_reason'], saved['worker_assigned']), ('external_wait', 1))
        second = self.call('producer', producer, 'second')
        self.assertIsNone(self.dispatch(**A_BUSY), 'a parked turn left its worker and KV cache')


if __name__ == '__main__':
    unittest.main()
