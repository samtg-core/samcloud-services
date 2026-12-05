"""Registry order decides who passes whom (ticket 1242), without a timer.

Obelisk, 5 Dec 2026: the Qwen 4 BF16 exclusive for eval E1 was first in the
registry queue from 03:33 UTC. Lane B (dflash2-128k-b) held a lease granted
before that, rolled it over at 04:15, and later lane-B turns (journal order
6929, behind E1's 6912) kept starting, so the worker never went idle and the
device never freed. head_wait_seconds is off there since aae2a3d: its timer
refused a reservation the registry had already granted and deadlocked.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .inference_arbiter import Arbiter, StintPolicy
from types import SimpleNamespace

from .inference_capacity_source import ManagerCapacitySource, registry_head

E1, B, A = 'qwen4-bf16', 'lane-b', 'lane-a'
SVC, OWNER = 'obelisk-services/model-service', 'user:79'


def lease(id, *, service=SVC, owner=OWNER, mb=61440, exclusive=False, status='active'):
    return {'id': id, 'service_id': service, 'agent_id': owner, 'memory_mb': None if exclusive else mb,
            'exclusive': int(exclusive), 'status': status}


def view(leases, queue, available=19632):
    return {'leases': leases, 'queue': queue, 'available_memory_mb': available}


def queued(lease_id, position, *, service=SVC, owner=OWNER, mb=None, exclusive=True):
    return {'lease_id': lease_id, 'position': position, 'service_id': service, 'agent_id': owner,
            'memory_mb': mb, 'exclusive': exclusive}


PUMPKIN = lease('lease_pumpkin', service='obelisk-services/compute-jobs', owner='user:12', mb=50000)
LANE_B = lease('lease_b')
RESERVATIONS = {E1: {'lease_id': 'lease_e1', 'state': 'queued'},
                B: {'lease_id': 'lease_b', 'state': 'handed_off'},
                A: {'lease_id': 'lease_a', 'state': 'queued'}}
QUEUE = [queued('lease_e1', 1), queued('lease_a', 2, mb=61440, exclusive=False)]


def head(registry, reservations=RESERVATIONS, natives=frozenset({'lease_b'})):
    return registry_head(registry, service=SVC, owner=OWNER, reservations=reservations,
                         native_leases=natives)


class RegistryHeadObservation(unittest.TestCase):
    def test_a_foreign_holder_still_blocks_so_backfill_continues(self):
        self.assertIsNone(head(view([PUMPKIN, LANE_B], QUEUE)))

    def test_only_our_native_worker_blocks_the_exclusive_head(self):
        self.assertEqual(head(view([LANE_B], QUEUE)), E1)

    def test_a_blocker_the_idle_release_cannot_free_is_not_reported(self):
        # Our own Ollama-resident lease is not a native worker's.
        self.assertIsNone(head(view([LANE_B, lease('lease_ollama', mb=8192)], QUEUE)))

    def test_a_granted_reservation_runs_first(self):
        # The 4 Dec deadlock: the registry had granted the exclusive; it must not be refused.
        granted = dict(RESERVATIONS, **{E1: {'lease_id': 'lease_e1', 'state': 'reserved'}})
        self.assertIsNone(head(view([lease('lease_e1', exclusive=True)], [queued('lease_a', 1, mb=61440,
                                     exclusive=False)]), granted))

    def test_foreign_or_unknown_heads_are_not_ours(self):
        self.assertIsNone(head(view([LANE_B], [queued('lease_x', 1, service='other/svc')])))
        self.assertIsNone(head(view([LANE_B], [queued('lease_unknown', 1)])))
        self.assertIsNone(head(view([LANE_B], [])))
        self.assertIsNone(head(None))

    def test_a_sized_head_only_when_freeing_our_workers_makes_room(self):
        sized = [queued('lease_a', 1, mb=61440, exclusive=False)]
        self.assertEqual(head(view([LANE_B], sized, available=0)), A)
        self.assertIsNone(head(view([LANE_B, PUMPKIN], sized, available=-50000)))


class PublishRegistryHead(unittest.TestCase):
    """The capacity source hands the arbiter the head from its latest registry view."""

    def source(self, registry, *, resident='lease_b', active=()):
        journal = SimpleNamespace(registry_heads={}, set_registry_head=lambda r, m: (
            journal.registry_heads.__setitem__(r, m) if m else journal.registry_heads.pop(r, None)))
        initial = SimpleNamespace(service=SVC, owner=OWNER, snapshot=RESERVATIONS.get)
        lifecycle = SimpleNamespace(resident=SimpleNamespace(lease=resident) if resident else None,
                                    active={x: (x, None) for x in active})
        runtime = SimpleNamespace(queue=SimpleNamespace(supervisor=SimpleNamespace(journal=journal)),
                                  manager=SimpleNamespace(initial_reservations=initial),
                                  settings=SimpleNamespace(models={E1: 'gpu', B: 'gpu', A: 'gpu'}))
        return SimpleNamespace(runtime=runtime, registry_views={'gpu': registry} if registry else {},
                               native_lifecycles=lambda resource: [(B, lifecycle)]), journal

    def publish(self, fake):
        ManagerCapacitySource.publish_registry_head(fake, 'gpu')

    def test_resident_or_mid_turn_native_lease_counts(self):
        fake, journal = self.source(view([LANE_B], QUEUE))
        self.publish(fake)
        self.assertEqual(journal.registry_heads, {'gpu': E1})
        fake, journal = self.source(view([LANE_B], QUEUE), resident=None, active=('lease_b',))
        self.publish(fake)
        self.assertEqual(journal.registry_heads, {'gpu': E1})

    def test_no_view_or_a_foreign_holder_clears_it(self):
        fake, journal = self.source(view([LANE_B, PUMPKIN], QUEUE))
        journal.registry_heads['gpu'] = E1
        self.publish(fake)
        self.assertEqual(journal.registry_heads, {})
        fake, journal = self.source(None)
        journal.registry_heads['gpu'] = E1
        self.publish(fake)
        self.assertEqual(journal.registry_heads, {})


class RegistryHeadOrder(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = 1000.0
        self.clock = patch('ollama.inference_arbiter.time.time', side_effect=lambda: self.now)
        self.clock.start()
        self.resident = B  # lane B's worker holds the device
        # Obelisk's live policy: capacity_parallel, no head_wait.
        self.a = Arbiter(Path(self.temp.name) / 'queue.sqlite',
                         stint_policy=StintPolicy(capacity_parallel=True))

    def tearDown(self):
        self.a.close()
        self.clock.stop()
        self.temp.cleanup()

    def permitted(self, resource, model):
        return model == self.resident

    def dispatch(self):
        return self.a.dispatch_next('gpu', permitted_model=self.permitted, permitted_pair=lambda *_: True)

    def call(self, owner, model, key, scope=None):
        grant = self.a.submit(owner, scope or f'{owner}/{model}', 'gpu', model)
        return grant, self.a.enqueue(grant['id'], owner, key, {'operation': 'chat'})

    def test_without_a_registry_head_lane_b_keeps_passing(self):
        _, e1 = self.call('eval', E1, 'e1')
        for i in range(20):
            grant, call = self.call('creative', B, f'c{i}', scope=f'creative/{i}')
            item = self.dispatch()
            self.assertEqual(item['execution']['id'], call['id'])
            self.a.finish(call['id'], {'answer': 'done'})
            self.a.request_yield(grant['id'], 'creative')
            self.now += 60
        self.assertEqual(self.a.execution(e1['id'], 'eval')['state'], 'queued')

    def test_turn_in_tool_wait_finishes_then_the_registry_head_gets_the_device(self):
        # E1 queues first; lane B's turn is mid-tool-loop; a newer lane-B turn queues behind E1.
        _, e1 = self.call('eval', E1, 'e1')
        self.now += 5
        grant, first = self.call('creative', B, 'c1')
        self.assertEqual(self.dispatch()['execution']['id'], first['id'])
        self.a.finish(first['id'], {'answer': 'tool call'})  # waiting on a tool result
        self.now += 5
        newer, later = self.call('producer', B, 'p1')

        # Pumpkin releases: the capacity source now proves E1 is the registry head.
        self.assertIsNone(head(view([PUMPKIN, LANE_B], QUEUE)))
        self.a.set_registry_head('gpu', head(view([LANE_B], QUEUE)))

        # The tool result returns: the continuation completes on its existing grant.
        follow = self.a.enqueue(grant['id'], 'creative', 'c2', {'operation': 'chat'})
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], follow['id'])
        self.assertEqual(item['grant']['id'], grant['id'])
        self.assertTrue(self.a.turn_held('gpu'))
        self.a.finish(follow['id'], {'answer': 'done'})
        self.a.request_yield(grant['id'], 'creative')

        # Turn end: the newer lane-B turn may not start past E1, so nothing holds the device.
        self.assertIsNone(self.dispatch())
        self.assertFalse(self.a.turn_held('gpu'))
        self.assertEqual(self.a.execution(later['id'], 'producer')['state'], 'queued')

        # Lane B's idle worker is released and the registry grants E1 the device.
        self.resident = E1
        self.a.set_registry_head('gpu', None)
        self.assertEqual(self.dispatch()['execution']['id'], e1['id'])
        self.assertEqual(self.a.execution(later['id'], 'producer')['state'], 'queued')

    def test_a_registry_head_without_a_queued_call_holds_nothing_back(self):
        self.a.set_registry_head('gpu', E1)
        _, call = self.call('creative', B, 'c1')
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])

    def test_clearing_the_head_restores_backfill(self):
        self.call('eval', E1, 'e1')
        self.a.set_registry_head('gpu', E1)
        _, call = self.call('creative', B, 'c1')
        self.assertIsNone(self.dispatch())
        self.a.set_registry_head('gpu', None)  # e.g. a foreign lease arrived ahead of it
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])

    def test_the_head_model_itself_and_same_model_order_are_untouched(self):
        self.resident = E1
        _, first = self.call('eval', E1, 'e1')
        self.call('eval2', E1, 'e2')
        self.a.set_registry_head('gpu', E1)
        self.assertEqual(self.dispatch()['execution']['id'], first['id'])

    def test_a_higher_priority_model_may_still_pass(self):
        self.a.close()
        self.a = Arbiter(Path(self.temp.name) / 'q2.sqlite',
                         stint_policy=StintPolicy(capacity_parallel=True, priority={E1: 'low'}))
        self.call('eval', E1, 'e1')
        self.a.set_registry_head('gpu', E1)
        _, call = self.call('creative', B, 'c1')
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])


if __name__ == '__main__':
    unittest.main()
