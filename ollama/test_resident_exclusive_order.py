"""Our Ollama-resident exclusive does not keep our own registry head out (task 1876).

Obelisk, 5 Dec 2026, 05:28-05:56 UTC: Qwen 4 BF16 (exclusive, null size) was
resident and held the whole device. Our own lane models (native Splash
workers, 61440 MB leases from the same service and agent) had queued registry
leases at positions 1 and 2 and queued journal grants from 02:45. Each new
BF16 eval case arrived as a new grant, placed after the lane calls, before
Ollama's 300 s keep-alive lapsed, so BF16 kept starting new turns and never
released. The registry's available_memory_mb read 131072 beside our active
exclusive: a null-size exclusive is not charged there.

Rule (Sam): linear queue, first come first served, no time outs. The fix
refuses new turns placed after our registry head, and once no turn holds the
device it releases the Ollama residency through the tested ResourceHandoff
path. A reservation the registry already granted is never refused (aae2a3d).
"""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .inference_arbiter import Arbiter, CapacityDeferred, StintPolicy
from .inference_bootstrap import CapacityEvents
from .inference_capacity_source import ManagerCapacitySource, registry_head
from .inference_reservation import InitialReservations
from .inference_shared_resource import ResourceHandoff

BF16, LANE, LANE2 = ('qwen4:35b-a3b-bf16', 'inkling-2-mini:26b-splash-dflash2-128k',
                     'inkling-2-mini:26b-splash-dflash2-128k-b')
MANAGED, NATIVE = 'qwen4:35b-a3b-q8', 'inkling-2-mini:26b-splash-dflash2-128k-c'
SVC, OWNER = 'obelisk-services/model-service', 'user:79'
POOL = 131072


def lease(id, *, service=SVC, owner=OWNER, mb=61440, exclusive=False, status='active'):
    return {'id': id, 'resource_id': 'gpu', 'service_id': service, 'agent_id': owner,
            'memory_mb': None if exclusive else mb, 'exclusive': int(exclusive), 'status': status,
            'expires_at': '2099-01-01T00:00:00Z'}


def queued(lease_id, position, *, service=SVC, owner=OWNER, mb=61440, exclusive=False):
    return {'lease_id': lease_id, 'position': position, 'service_id': service, 'agent_id': owner,
            'memory_mb': None if exclusive else mb, 'exclusive': exclusive}


def view(leases, queue, available=POOL, unsettled=()):
    return {'id': 'gpu', 'allocation_mode': 'shared', 'expiry_policy': 'hold', 'leases': leases,
            'queue': queue, 'available_memory_mb': available, 'unsettled': list(unsettled)}


BF16_LEASE = lease('lease_bf16', exclusive=True)
RESERVATIONS = {BF16: {'lease_id': 'lease_bf16', 'state': 'handed_off'},
                LANE: {'lease_id': 'lease_lane', 'state': 'queued'},
                LANE2: {'lease_id': 'lease_lane2', 'state': 'queued'}}
QUEUE = [queued('lease_lane', 1), queued('lease_lane2', 2)]
INCIDENT = view([BF16_LEASE, lease('lease_lane', status='queued'), lease('lease_lane2', status='queued')],
                QUEUE)


def head(registry, reservations=RESERVATIONS, releasable=frozenset({'lease_bf16'})):
    return registry_head(registry, service=SVC, owner=OWNER, reservations=reservations,
                         releasable_leases=releasable)


class ResidentRegistryHead(unittest.TestCase):
    def test_our_resident_null_size_exclusive_leaves_the_sized_lane_head_provable(self):
        self.assertEqual(head(INCIDENT), LANE)

    def test_an_own_lease_we_cannot_free_is_not_proof(self):
        self.assertIsNone(head(INCIDENT, releasable=frozenset()))
        unknown = view([BF16_LEASE, lease('lease_unknown', mb=8192)], QUEUE)
        self.assertIsNone(head(unknown))

    def test_a_granted_reservation_runs_first(self):
        # The 4 Dec deadlock (aae2a3d): never refuse what the registry granted.
        granted = dict(RESERVATIONS, **{LANE2: {'lease_id': 'lease_lane2', 'state': 'reserved'}})
        self.assertIsNone(head(INCIDENT, granted))

    def test_a_foreign_active_exclusive_blocks(self):
        foreign = lease('lease_unity', service='unity-service', owner='user:5', exclusive=True)
        self.assertIsNone(head(view([BF16_LEASE, foreign], QUEUE)))
        # also beside only our native worker, where available may not charge it
        self.assertIsNone(head(view([lease('lease_native'), foreign], QUEUE),
                               releasable=frozenset({'lease_native'})))

    def test_a_sized_head_that_would_not_fit_after_release(self):
        # The null-size exclusive frees nothing more than available already shows.
        self.assertIsNone(head(view([BF16_LEASE], QUEUE, available=0)))
        # A sized exclusive is not proved charged or uncharged.
        sized_exclusive = dict(BF16_LEASE, memory_mb=65536)
        self.assertIsNone(head(view([sized_exclusive], QUEUE)))
        # A shared resident lease is charged, so releasing it counts.
        shared = lease('lease_bf16', mb=69632)
        self.assertEqual(head(view([shared], QUEUE, available=POOL - 69632)), LANE)
        self.assertIsNone(head(view([shared], QUEUE, available=-20000)))

    def test_an_exclusive_head_with_only_our_resident_lease(self):
        reservations = {BF16: {'lease_id': 'lease_bf16_next', 'state': 'queued'},
                        LANE: {'lease_id': 'lease_lane_ollama', 'state': 'handed_off'}}
        resident = lease('lease_lane_ollama', mb=8192)
        exclusive_head = view([resident], [queued('lease_bf16_next', 1, exclusive=True)], available=POOL - 8192)
        self.assertEqual(head(exclusive_head, reservations, frozenset({'lease_lane_ollama'})), BF16)
        foreign = lease('lease_pumpkin', service='compute-jobs', owner='user:12', mb=4096)
        self.assertIsNone(head(dict(exclusive_head, leases=[resident, foreign]), reservations,
                               frozenset({'lease_lane_ollama'})))


class IncidentOrder(unittest.TestCase):
    """The arbiter side of 05:28-05:56: new BF16 cases do not pass the lane head."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = 1000.0
        self.clock = patch('ollama.inference_arbiter.time.time', side_effect=lambda: self.now)
        self.clock.start()
        self.a = Arbiter(Path(self.temp.name) / 'queue.sqlite',
                         stint_policy=StintPolicy(capacity_parallel=True))

    def tearDown(self):
        self.a.close()
        self.clock.stop()
        self.temp.cleanup()

    def dispatch(self):
        # BF16 is resident and holds the device; the lane waits in the registry.
        return self.a.dispatch_next('gpu', permitted_model=lambda r, m: m == BF16,
                                    permitted_pair=lambda *_: True)

    def call(self, owner, model, key):
        grant = self.a.submit(owner, f'{owner}/{key}', 'gpu', model)
        self.now += 1
        return grant, self.a.enqueue(grant['id'], owner, key, {'operation': 'chat'})

    def test_a_later_bf16_case_does_not_start_while_the_lane_head_is_published(self):
        _, lane = self.call('lane', LANE, 'lane-1')          # 02:45, order N
        self.a.set_registry_head('gpu', head(INCIDENT))
        _, case = self.call('eval', BF16, 'case-41')          # 05:29, order > N
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.a.execution(case['id'], 'eval')['state'], 'queued')
        self.assertFalse(self.a.turn_held('gpu'))             # the device is free for the handoff
        self.a.set_registry_head('gpu', None)                 # the registry granted the lane
        self.assertEqual(self.dispatch()['execution']['id'], case['id'])
        self.assertEqual(self.a.execution(lane['id'], 'lane')['state'], 'queued')

    def test_a_bf16_tool_continuation_in_a_held_turn_still_runs(self):
        self.call('lane', LANE, 'lane-1')
        grant, first = self.call('eval', BF16, 'case-40')     # started before the head was proved
        self.assertEqual(self.dispatch()['execution']['id'], first['id'])
        self.a.finish(first['id'], {'answer': 'tool call'})
        self.a.set_registry_head('gpu', head(INCIDENT))
        _, later = self.call('eval2', BF16, 'case-41')
        follow = self.a.enqueue(grant['id'], 'eval', 'case-40-tool', {'operation': 'chat'})
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], follow['id'])
        self.assertEqual(item['grant']['id'], grant['id'])
        self.a.finish(follow['id'], {'answer': 'done'})
        self.a.request_yield(grant['id'], 'eval')
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.a.execution(later['id'], 'eval2')['state'], 'queued')

    def test_a_bf16_case_placed_before_the_lane_head_still_starts(self):
        _, early = self.call('eval', BF16, 'case-39')         # order < N
        self.call('lane', LANE, 'lane-1')
        self.a.set_registry_head('gpu', head(INCIDENT))
        self.assertEqual(self.dispatch()['execution']['id'], early['id'])


class ResidentRelease(unittest.IsolatedAsyncioTestCase):
    """Head published, BF16 resident, nothing holds the device -> the handoff frees BF16."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = [lease('lease_bf16', exclusive=True), lease('lease_lane', status='queued')]
        self.available = POOL
        self.client = SimpleNamespace(get_resource=self.view, list_leases=self.list_rows,
                                      request_lease=Mock(side_effect=self.request),
                                      release_lease=Mock(side_effect=self.release))
        self.initial = InitialReservations(self.root / 'initial.sqlite', self.client,
            registry_owner=OWNER, service_id=SVC, models={BF16: 'gpu', LANE: 'gpu'},
            budgets={BF16: POOL}, exclusive_models=[BF16])
        self.initial.reserve(BF16, resource='gpu', service_id=SVC, memory_mb=100, ttl_seconds=3600)
        with self.assertRaises(CapacityDeferred):
            self.initial.stage(LANE, resource='gpu', service_id=SVC, memory_mb=61440, ttl_seconds=3600)
        self.assertEqual(self.initial.snapshot(LANE)['state'], 'queued')
        self.running = [{'name': BF16}]
        self.models = {BF16: SimpleNamespace(name=BF16, lease_id='lease_bf16', in_flight=0)}
        self.manager = SimpleNamespace(sc=self.client, models=self.models, initial_reservations=self.initial,
            ollama=SimpleNamespace(list_running=lambda: self.running), unload=Mock(side_effect=self.unload),
            residency_renewal=SimpleNamespace(resume=Mock()))
        self.journal = Arbiter(self.root / 'queue.sqlite')
        self.capacity = CapacityEvents({'gpu'})
        self.during_quiesce = lambda: None

        async def quiesce(**kwargs):
            self.during_quiesce()
            return {'drained': True}
        self.runtime = SimpleNamespace(manager=self.manager, settings=SimpleNamespace(models={BF16: 'gpu', LANE: 'gpu'}),
            capacity=self.capacity, capacity_source=None,
            queue=SimpleNamespace(supervisor=SimpleNamespace(journal=self.journal), held_claims={}),
            residency_actor=None, quiesce=quiesce, resume=Mock(side_effect=self.capacity.resume))
        self.source = self.runtime.capacity_source = ManagerCapacitySource(self.runtime, None, work_permitted=True)
        self.handoff = self.runtime.shared_resource = ResourceHandoff(self.runtime)

    async def asyncTearDown(self):
        if self.handoff.task is not None:
            await self.handoff.task
        self.journal.close()
        self.tmp.cleanup()

    def view(self, resource='gpu'):
        return view([dict(r) for r in self.rows if r['status'] in ('active', 'queued')],
                    [queued(r['id'], n + 1) for n, r in enumerate(
                        r for r in self.rows if r['status'] == 'queued')], available=self.available)

    def list_rows(self, **filters):
        return [dict(r) for r in self.rows]

    def request(self, **body):
        if body.get('exclusive'):
            return {'status_code': 200, 'lease_id': 'lease_bf16', 'status': 'active',
                    'expires_at': '2099-01-01T00:00:00Z'}
        return {'status_code': 202, 'lease_id': 'lease_lane', 'status': 'queued'}

    def release(self, lease_id):
        self.assertEqual(lease_id, 'lease_bf16')
        self.assertEqual(self.running, [])
        next(r for r in self.rows if r['id'] == lease_id)['status'] = 'released'
        return {'status': 'released'}

    def unload(self, model, *, require_confirmed):
        self.assertTrue(require_confirmed)
        self.models.pop(model)
        self.running = []

    def call(self, owner, model, key):
        grant = self.journal.submit(owner, f'{owner}/{key}', 'gpu', model)
        return grant, self.journal.enqueue(grant['id'], owner, key, {'operation': 'chat'})

    def refresh(self):
        """The tail of a capacity refresh: publish the head, then the release check."""
        self.source.registry_views = {'gpu': self.view()}
        self.source.publish_registry_head('gpu')
        return self.source.release_resident_for_registry_head('gpu')

    def contenders(self):
        return [row['reason'] for row in self.journal.db.execute(
            "SELECT reason FROM metadata_events WHERE kind='service_handoff' AND state='unloading'")]

    def assert_untouched(self):
        self.assertIsNone(self.handoff.task)
        self.manager.unload.assert_not_called()
        self.client.release_lease.assert_not_called()
        self.assertIn(BF16, self.models)

    async def test_no_turn_held_and_no_older_bf16_call_releases_bf16_and_keeps_the_lane_queued(self):
        _, lane = self.call('lane', LANE, 'lane-1')
        _, case = self.call('eval', BF16, 'case-41')  # placed after the lane: does not count
        self.assertTrue(self.refresh())
        self.assertEqual(self.journal.registry_heads, {'gpu': LANE})
        self.assertFalse(self.capacity.permitted('gpu'))  # dispatch withdrawn before any await
        self.assertIs(self.refresh(), False)  # a running handoff is left to finish; no second one
        self.assertEqual((await self.handoff.task)['phase'], 'idle')
        self.manager.unload.assert_called_once_with(BF16, require_confirmed=True)
        self.client.release_lease.assert_called_once_with('lease_bf16')
        self.assertEqual(self.initial.snapshot(BF16)['state'], 'retired')
        # The queued head keeps its registry place and its journal call.
        self.assertEqual(next(r for r in self.rows if r['id'] == 'lease_lane')['status'], 'queued')
        self.assertEqual(self.initial.snapshot(LANE)['state'], 'queued')
        self.assertEqual(self.initial.snapshot(LANE)['lease_id'], 'lease_lane')
        self.assertEqual(self.journal.execution(lane['id'], 'lane')['state'], 'queued')
        self.assertEqual(self.journal.execution(case['id'], 'eval')['state'], 'queued')
        self.assertEqual(self.contenders(), ['lease_lane'])
        # With nothing resident there is nothing to release again: no loop.
        self.assertIs(self.refresh(), False)
        # The registry grants the lane; the granted reservation lifts the fence.
        next(r for r in self.rows if r['id'] == 'lease_lane')['status'] = 'active'
        self.initial.stage(LANE, resource='gpu', service_id=SVC, memory_mb=61440, ttl_seconds=3600)
        self.assertEqual(self.initial.snapshot(LANE)['state'], 'reserved')
        self.refresh()
        self.assertEqual(self.journal.registry_heads, {})

    async def test_a_held_turn_keeps_bf16(self):
        self.call('lane', LANE, 'lane-1')
        grant, case = self.call('eval', BF16, 'case-40')
        self.assertEqual(self.journal.dispatch_next('gpu', permitted_model=lambda r, m: m == BF16)['execution']['id'], case['id'])
        self.assertIs(self.refresh(), False)  # mid-call
        self.journal.finish(case['id'], {'answer': 'tool call'})
        self.assertIs(self.refresh(), False)  # waiting on its tool result: the turn holds
        self.assertEqual(self.journal.registry_heads, {'gpu': LANE})
        self.models[BF16].in_flight = 1       # a direct call in flight holds too
        self.journal.request_yield(grant['id'], 'eval')
        self.assertIs(self.refresh(), False)
        self.assert_untouched()
        self.models[BF16].in_flight = 0
        self.assertTrue(self.refresh())       # the turn ended: release now, no timer

    async def test_external_head_rechecks_earlier_resident_work_before_and_after_drain(self):
        from datetime import datetime, timezone

        external = lease('whole-device', service=None, owner='user:2', exclusive=True, status='queued')
        self.rows.append(external)
        self.rows[1]['status'] = 'cancelled'
        def current():
            return view([dict(r) for r in self.rows],
                        [dict(queued('whole-device', 1, service=None, owner='user:2', exclusive=True),
                              queued_at=stamp)])
        self.client.get_resource = lambda _: current()
        grant, execution = self.call('producer', BF16, 'existing-turn')
        stamp = datetime.now(timezone.utc).isoformat()
        self.assertIsNone(self.handoff._foreign(current()))
        self.assertEqual(self.journal.dispatch_next('gpu')['execution']['id'], execution['id'])
        self.journal.finish(execution['id'], {'answer': 'done'})
        self.journal.request_yield(grant['id'], 'producer')
        self.assertEqual(self.handoff._foreign(current())['id'], 'whole-device')

        # Replace the head during drain with a later external arrival. The
        # local work queued in between is now earlier than the new head.
        def replace_waiter():
            nonlocal stamp
            self.call('creative', BF16, 'arrived-before-replacement')
            stamp = datetime.now(timezone.utc).isoformat()
            external['id'] = 'replacement'
            self.client.get_resource = lambda _: view([dict(r) for r in self.rows], [
                dict(queued('replacement', 1, service=None, owner='user:2', exclusive=True), queued_at=stamp)])
        self.during_quiesce = replace_waiter
        await self.handoff.begin()
        self.manager.unload.assert_not_called()
        self.client.release_lease.assert_not_called()
        self.assertEqual(self.handoff.snapshot()['phase'], 'idle')

    async def test_external_holder_releases_once_at_boundary_and_keeps_new_call_queued(self):
        self.rows.append(lease('external', service=None, owner='user:2', exclusive=True, status='queued'))
        outside = dict(queued('external', 1, service=None, owner='user:2', exclusive=True),
                       queued_at='2026-12-01T00:00:00Z')
        snapshot = view(self.rows, [outside, queued('lease_lane', 2)])
        self.client.get_resource = lambda _: snapshot
        self.source.registry_views = {'gpu': snapshot}
        self.source.publish_registry_head('gpu')
        self.call('crew', LANE, 'later-queued-lane-demand')
        _, fresh = self.call('eval', BF16, 'late-turn')
        self.assertIsNone(self.journal.dispatch_next('gpu'))
        self.assertEqual(self.handoff._foreign(snapshot)['id'], 'external')
        result = await self.handoff.begin()
        self.assertEqual(result['phase'], 'idle')
        self.manager.unload.assert_called_once_with(BF16, require_confirmed=True)
        self.client.release_lease.assert_called_once_with('lease_bf16')
        self.assertEqual(self.journal.execution(fresh['id'], 'eval')['state'], 'queued')

    async def test_an_older_bf16_call_keeps_bf16(self):
        _, early = self.call('eval', BF16, 'case-39')  # placed before the lane head
        self.call('lane', LANE, 'lane-1')
        self.assertIs(self.refresh(), False)
        self.assertEqual(self.journal.registry_heads, {'gpu': LANE})  # the fence is up
        self.assert_untouched()

    async def test_an_unprovable_head_keeps_bf16(self):
        self.call('lane', LANE, 'lane-1')
        self.available = 0  # the lane would not fit even after BF16 goes
        self.assertIs(self.refresh(), False)
        self.assertEqual(self.journal.registry_heads, {})
        self.available = POOL
        self.rows.append(lease('lease_unity', service='unity-service', owner='user:5', exclusive=True))
        self.assertIs(self.refresh(), False)
        self.assertEqual(self.journal.registry_heads, {})
        self.assert_untouched()

    async def test_without_a_queued_lane_call_bf16_stays(self):
        self.call('eval', BF16, 'case-41')
        self.assertIs(self.refresh(), False)
        self.assert_untouched()

    async def test_the_handoff_rechecks_after_quiesce_and_finishes_without_unloading(self):
        self.call('lane', LANE, 'lane-1')

        def bf16_turn_holds():
            # Seen only after the drain: a BF16 turn waiting on its tool result
            # holds the device, so the residency stays.
            # (Restored to a place before the lane head, so the fence lets it start.)
            grant = self.journal.submit('eval', 'eval/case-40', 'gpu', BF16)
            with self.journal.transaction():
                self.journal.db.execute('UPDATE grants SET queue_order=0 WHERE id=?', (grant['id'],))
            call = self.journal.enqueue(grant['id'], 'eval', 'case-40', {'operation': 'chat'})
            self.assertEqual(self.journal.dispatch_next('gpu', permitted_model=lambda r, m: m == BF16)['execution']['id'], call['id'])
            self.journal.finish(call['id'], {'answer': 'tool call'})
        self.during_quiesce = bf16_turn_holds
        self.assertTrue(self.refresh())
        self.assertEqual((await self.handoff.task)['phase'], 'idle')
        self.manager.unload.assert_not_called()
        self.client.release_lease.assert_not_called()
        self.assertEqual(self.contenders(), [])
        self.runtime.resume.assert_called_once()

    async def test_the_handoff_finishes_when_the_registry_view_changed(self):
        self.call('lane', LANE, 'lane-1')

        def foreign_exclusive_arrives():
            self.rows.append(lease('lease_unity', service='unity-service', owner='user:5', exclusive=True))
        self.during_quiesce = foreign_exclusive_arrives
        self.assertTrue(self.refresh())
        self.assertEqual((await self.handoff.task)['phase'], 'idle')
        self.manager.unload.assert_not_called()
        self.client.release_lease.assert_not_called()



class ResidentReleaseBesideNative(unittest.IsolatedAsyncioTestCase):
    """Order is checked against every model the handoff retires (codex review, PR 213).

    Shared residency: our Ollama model M and our native worker B each hold a
    sized 61440 MiB shared lease on the 131072 MiB pool, 8192 free; lane A
    waits at registry position 1 for 61440. Freeing M and B lets A in, and
    the handoff retires B as well as M (`ResourceHandoff._retire_natives`),
    so an earlier queued B turn must keep its place exactly as an M turn would.
    """

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = [lease('lease_m'), lease('lease_b'), lease('lease_lane', status='queued')]
        self.client = SimpleNamespace(get_resource=self.view, list_leases=lambda **_: [dict(r) for r in self.rows],
                                      request_lease=Mock(side_effect=self.request), release_lease=Mock())
        models = {MANAGED: 'gpu', NATIVE: 'gpu', LANE: 'gpu'}
        self.initial = InitialReservations(self.root / 'initial.sqlite', self.client,
            registry_owner=OWNER, service_id=SVC, models=models)
        with self.assertRaises(CapacityDeferred):
            self.initial.stage(LANE, resource='gpu', service_id=SVC, memory_mb=61440, ttl_seconds=3600)
        self.assertEqual(self.initial.snapshot(LANE)['state'], 'queued')
        self.models = {MANAGED: SimpleNamespace(name=MANAGED, lease_id='lease_m', in_flight=0)}
        self.manager = SimpleNamespace(sc=self.client, models=self.models, initial_reservations=self.initial,
            ollama=SimpleNamespace(list_running=lambda: [{'name': MANAGED}]), unload=Mock(),
            residency_renewal=SimpleNamespace(resume=Mock()))
        self.journal = Arbiter(self.root / 'queue.sqlite')
        self.capacity = CapacityEvents({'gpu'})
        self.during_quiesce = lambda: None

        async def quiesce(**kwargs):
            self.during_quiesce()
            return {'drained': True}
        self.runtime = SimpleNamespace(manager=self.manager, settings=SimpleNamespace(models=models),
            capacity=self.capacity, capacity_source=None,
            queue=SimpleNamespace(supervisor=SimpleNamespace(journal=self.journal), held_claims={}),
            residency_actor=None, quiesce=quiesce, resume=Mock(side_effect=self.capacity.resume))
        self.source = self.runtime.capacity_source = ManagerCapacitySource(self.runtime, None, work_permitted=True)
        self.handoff = self.runtime.shared_resource = ResourceHandoff(self.runtime)
        # Native worker B: idle-resident on its own sized lease.
        self.native = SimpleNamespace(resident=SimpleNamespace(lease='lease_b'), active={},
                                      release_resident=Mock())
        self.source.native_lifecycles = lambda resource: iter([(NATIVE, self.native)] if resource == 'gpu' else [])
        self.handoff._natives = lambda: [self.native]

    async def asyncTearDown(self):
        if self.handoff.task is not None:
            await self.handoff.task
        self.journal.close()
        self.tmp.cleanup()

    def view(self, resource='gpu'):
        return view([dict(r) for r in self.rows], [queued('lease_lane', 1)], available=8192)

    def request(self, **body):
        return {'status_code': 202, 'lease_id': 'lease_lane', 'status': 'queued'}

    def call(self, owner, model, key):
        grant = self.journal.submit(owner, f'{owner}/{key}', 'gpu', model)
        return grant, self.journal.enqueue(grant['id'], owner, key, {'operation': 'chat'})

    def refresh(self):
        self.source.registry_views = {'gpu': self.view()}
        self.source.publish_registry_head('gpu')
        return self.source.release_resident_for_registry_head('gpu')

    def assert_untouched(self):
        self.manager.unload.assert_not_called()
        self.client.release_lease.assert_not_called()
        self.native.release_resident.assert_not_called()
        self.assertIn(MANAGED, self.models)

    def test_freeing_both_residents_is_what_lets_the_lane_in(self):
        self.assertEqual(head(self.view(), {LANE: self.initial.snapshot(LANE)},
                              frozenset({'lease_m', 'lease_b'})), LANE)
        self.assertIsNone(head(self.view(), {LANE: self.initial.snapshot(LANE)}, frozenset({'lease_m'})))

    async def test_an_older_native_turn_keeps_both_residents(self):
        _, early = self.call('creative', NATIVE, 'b-1')  # placed before the lane head
        self.call('lane', LANE, 'lane-1')
        self.assertIsNone(self.source.resident_head_release('gpu', self.view()))
        self.assertIs(self.refresh(), False)
        self.assertEqual(self.journal.registry_heads, {'gpu': LANE})  # the fence is up
        self.assertIsNone(self.handoff.task)
        self.assert_untouched()
        self.assertEqual(self.journal.execution(early['id'], 'creative')['state'], 'queued')

    async def test_a_later_native_turn_does_not_keep_the_lane_out(self):
        self.call('lane', LANE, 'lane-1')
        self.call('creative', NATIVE, 'b-1')  # placed after the lane: does not count
        self.assertEqual(self.source.resident_head_release('gpu', self.view()), (LANE, 'lease_lane'))

    async def test_the_handoff_rechecks_native_order_after_quiesce(self):
        self.call('lane', LANE, 'lane-1')

        def older_native_call_appears():
            # Seen only after the drain: a B call placed before the lane head.
            grant = self.journal.submit('creative', 'creative/b-0', 'gpu', NATIVE)
            with self.journal.transaction():
                self.journal.db.execute('UPDATE grants SET queue_order=0 WHERE id=?', (grant['id'],))
            self.journal.enqueue(grant['id'], 'creative', 'b-0', {'operation': 'chat'})
        self.during_quiesce = older_native_call_appears
        self.assertTrue(self.refresh())
        self.assertEqual((await self.handoff.task)['phase'], 'idle')
        self.assert_untouched()
        self.runtime.resume.assert_called_once()


if __name__ == '__main__':
    unittest.main()
