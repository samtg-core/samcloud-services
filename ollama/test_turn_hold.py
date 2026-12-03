"""A turn holds the shared device across calls, tool rounds and dependencies.

Real queue journal, capacity source, reservations, residency store and
resource handoff, with an in-memory registry where another service (Unity)
has a lease queued for the device. No provider process or network is used.
"""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .inference_arbiter import StintPolicy
from .inference_bootstrap import CapacityEvents, QueueRuntime, QueueSettings
from .inference_capacity_source import ManagerCapacitySource
from .inference_reservation import InitialReservations
from .inference_residency import ResidencyStore
from .inference_residency_manager import ManagerResidency, NativeResidencyRenewal
from .inference_residency_worker import ResidencyRollover
from .inference_shared_resource import ResourceHandoff
from .inference_supervisor import Supervisor
from .manager import LEASE_TTL, VLM_MODELS
from .omlx_client import QueuedWorker, ReservedWorkerLifecycle, WorkerBinding
from .test_omlx_client import FakeNativeWorker

QWEN, INKLING, SPLASH = 'qwen', 'inkling-2-mini:26b-a5b', 'splash-offering'
VISION = VLM_MODELS['qwen2.5-vl']['default']


class TurnHold(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows, self.requests, self.unloads = [], [], []
        self.physical = {'memory_available_mb': 200000, 'memory_device_inuse_mb': 0}
        self.client = SimpleNamespace(get_resource=self.view, list_leases=self.list_rows,
                                      request_lease=self.request, release_lease=self.release,
                                      renew_lease=lambda *args: None, rollover_lease=None)
        self.running = []

    async def asyncTearDown(self):
        await self.source.drain()
        if self.runtime.shared_resource.task is not None:
            await self.runtime.shared_resource.task
        for provider in getattr(self.runtime.queue, 'providers', {}).values():
            task = provider.lifecycle.maintenance
            if task is not None and not task.done():
                task.cancel()
        self.runtime.close()
        self.tmp.cleanup()

    def build(self, model, *, exclusive=False, native=False):
        config = self.root / 'queue.json'
        document = dict(journal=str(self.root / 'queue.sqlite'), models={model: 'gpu'},
                        reservation_mb={model: 61440 if exclusive or native else 100},
                        shared_queue_enabled=True, shared_queue_wait_s=3600)
        if exclusive:
            document.update(exclusive_models=[model], cold_load_mb={model: 28672})
        config.write_text(json.dumps(document))
        settings = QueueSettings.from_file(config)
        # Slice: exclusive Inkling leases carry memory_mb null. Obelisk: DFlash2 is 61440 MB shared.
        self.capacity_mb = 61440 if exclusive else 61500 if native else 150
        self.initial = InitialReservations(
            self.root / 'initial.sqlite', self.client, registry_owner='owner',
            service_id='model-service', models={model: 'gpu'}, budgets=dict(settings.reservation_mb),
            wait_s=3600, exclusive_models=settings.exclusive_models, cold_load_mb=settings.cold_load_mb)
        self.manager = SimpleNamespace(
            sc=self.client, models={}, initial_reservations=self.initial,
            ollama=SimpleNamespace(list_running=lambda: self.running,
                                   memory_estimate_mb=lambda _: 100),
            _collect_stats=lambda: dict(self.physical), unload=self.unload)
        runtime = self.runtime = QueueRuntime()
        runtime.manager, runtime.capacity = self.manager, CapacityEvents({'gpu'})
        runtime.settings = settings

        async def execute(*args):
            raise AssertionError('tests drive executions through the journal')
        self.journal_policy = StintPolicy(idle_grace_seconds=300)
        supervisor = Supervisor(settings.journal, execute, runtime.capacity.permitted,
                                stint_policy=self.journal_policy)
        self.journal = supervisor.journal
        runtime.queue = SimpleNamespace(supervisor=supervisor, held_claims={}, providers={})
        runtime.residency_actor = ResidencyRollover(ResidencyStore(
            self.root / 'residency.sqlite', registry_owner='owner', service_id='model-service',
            exclusive_budgets={m: settings.reservation_mb[m] for m in settings.exclusive_models}),
            self.client)
        if native:
            self.worker = FakeNativeWorker(WorkerBinding(15123, 'fixture', 'inventory', 'splash'))
            self.lifecycle = ReservedWorkerLifecycle(
                self.initial, self.worker, model=model, resource='gpu', service_id='model-service',
                memory_mb=61440, ttl_seconds=LEASE_TTL, keep_alive_seconds=300)
            self.initial.bind_provider_absence(model, lambda _: self.worker.confirm_absent('inventory'))
            runtime.queue.providers[model] = QueuedWorker(model, self.journal, self.lifecycle)
        binding = ManagerResidency(self.manager, runtime.residency_actor, {model: 'gpu'},
                                   ttl_seconds=LEASE_TTL)
        self.manager.residency_renewal = binding
        runtime.capacity_source = self.source = ManagerCapacitySource(runtime, binding, work_permitted=True)
        runtime.shared_resource = ResourceHandoff(runtime)
        if native:
            self.lifecycle.renewal = NativeResidencyRenewal(
                runtime.residency_actor, self.client, model=model, resource='gpu', ttl_seconds=LEASE_TTL)

    # -- in-memory registry -------------------------------------------------
    def list_rows(self, **filters):
        return [dict(row) for row in self.rows if all(row.get(k) == v for k, v in filters.items())]

    def view(self, resource):
        active = [r for r in self.rows if r['status'] == 'active']
        used = sum(self.capacity_mb if r.get('exclusive') else (r['memory_mb'] or 0) for r in active)
        return {'id': 'gpu', 'allocation_mode': 'shared', 'expiry_policy': 'hold',
                'available_memory_mb': max(0, self.capacity_mb - used),
                'leases': [dict(r) for r in self.rows if r['status'] in ('active', 'queued')],
                'queue': [], 'unsettled': []}

    def request(self, **body):
        self.requests.append(body)
        exclusive = body.get('exclusive', False)
        if exclusive:
            status = 'queued' if any(r['status'] == 'active' for r in self.rows) else 'active'
        else:
            status = 'active' if self.view('gpu')['available_memory_mb'] >= body['memory_mb'] else 'queued'
        row = {'id': f'own-{len(self.requests)}', 'status': status, 'agent_id': 'owner',
               'service_id': body['service_id'], 'resource_id': body['resource_id'],
               'memory_mb': body.get('memory_mb'), 'exclusive': int(exclusive),
               'max_total_s': body['ttl_seconds'], 'expires_at': '2099-01-01T00:00:00Z'}
        self.rows.append(row)
        return dict(row, lease_id=row['id'], status_code=200)

    def release(self, lease_id):
        row = next(r for r in self.rows if r['id'] == lease_id)
        row['status'] = 'released'
        for queued in self.rows:
            if queued['status'] == 'queued' and self.view('gpu')['available_memory_mb'] >= (
                    self.capacity_mb if queued.get('exclusive') else queued['memory_mb']):
                queued['status'] = 'active'
        return {'status': 'released'}

    def unload(self, model, *, require_confirmed):
        self.assertTrue(require_confirmed)
        mm = self.manager.models.pop(model)
        self.unloads.append(model)
        self.running = []
        self.release(mm.lease_id)
        return {'status': 'unloaded'}

    def unity(self):
        row = {'id': 'unity', 'status': 'queued', 'service_id': 'unity-service', 'resource_id': 'gpu',
               'agent_id': 'unity-owner', 'exclusive': 0, 'memory_mb': 100,
               'expires_at': '2099-01-01T00:00:00Z'}
        self.rows.append(row)
        return row

    # -- a conversation turn ------------------------------------------------
    def lease_of(self, model):
        if model in self.manager.models:
            return self.manager.models[model].lease_id
        if self.lifecycle_of(model) is not None:
            lifecycle = self.lifecycle_of(model)
            if lifecycle.resident is not None:
                return lifecycle.resident.lease
            return next(iter(lifecycle.active.values()))[0]
        return None

    def lifecycle_of(self, model):
        provider = self.runtime.queue.providers.get(model)
        return provider.lifecycle if provider is not None else None

    async def call(self, grant, key, model, *, yield_keys=(), result=None):
        call = self.journal.enqueue(grant['id'], grant['owner'], key, {'operation': 'chat'},
                                    yield_grant_keys=yield_keys)
        item = self.journal.dispatch_next('gpu', permitted_model=lambda *_: True)
        self.assertEqual(item['execution']['id'], call['id'])
        lifecycle = self.lifecycle_of(model)
        if lifecycle is not None:
            binding = await lifecycle.acquire(item['grant'])
        else:
            mm = self.manager.models[model]
            mm.in_flight += 1
        await self.source.refresh(self.physical)  # stats tick mid-call
        self.assertIsNone(self.runtime.shared_resource.task)
        if lifecycle is not None:
            await lifecycle.finish(item['grant'], binding, keep=True)
        else:
            mm.in_flight -= 1
            mm.last_used = time.time()
        self.journal.finish(call['id'], result if result is not None else {'kind': 'json', 'body': {}})
        await self.source.refresh(self.physical)  # completion refresh
        self.assertIsNone(self.runtime.shared_resource.task)

    def gap(self, seconds):
        stamp = self.journal.db.execute("SELECT id, idle_since FROM grants WHERE state='granted'").fetchall()
        for row in stamp:
            if row['idle_since'] is not None:
                self.journal.db.execute('UPDATE grants SET idle_since=? WHERE id=?',
                                        (row['idle_since'] - seconds, row['id']))

    async def turn(self, model, *, resident):
        """inference, 8 s tool gap, inference, compaction dependency, inference, turn end."""
        unity = self.unity()
        grant = self.journal.submit('hermes', 'turn', 'gpu', model)
        await self.call(grant, 'one', model)
        lease = self.lease_of(model)
        self.assertIsNotNone(lease)
        self.gap(8)
        await self.source.refresh(self.physical)
        self.assertIsNone(self.runtime.shared_resource.task)
        await self.call(grant, 'two', model)
        child = self.journal.submit('hermes', 'compact', 'gpu', model, lifetime='execution')
        self.gap(60)
        await self.call(child, 'compact', model, yield_keys=('turn',))
        self.assertEqual(self.journal.get(grant['id'], 'hermes')['handoff_reason'], 'dependency_return')
        await self.call(grant, 'three', model)
        self.assertEqual(self.lease_of(model), lease)
        self.assertEqual(unity['status'], 'queued')
        self.assertEqual(self.unloads, [])
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(resident())
        # Turn over: the queued service gets the device.
        self.journal.request_yield(grant['id'], 'hermes')
        await self.source.refresh(self.physical)
        self.assertIsNotNone(self.runtime.shared_resource.task)
        await self.runtime.shared_resource.task
        self.assertEqual(unity['status'], 'active')
        self.assertEqual(next(r for r in self.rows if r['id'] == lease)['status'], 'released')
        self.assertFalse(resident())
        return lease

    async def resident_ollama(self, model, *, exclusive=False, **extra):
        lease = self.initial.reserve(model, resource='gpu', service_id='model-service',
                                     memory_mb=61440 if exclusive else 100, ttl_seconds=LEASE_TTL)
        self.manager.models[model] = SimpleNamespace(
            name=model, lease_id=lease, memory_mb=40000 if exclusive else 100, in_flight=0,
            last_used=time.time(), **extra)
        self.running = [{'name': model}]
        await self.source.refresh(self.physical)

    async def test_shared_ollama_turn_keeps_its_lease_until_the_turn_ends(self):
        self.build(QWEN)
        await self.resident_ollama(QWEN)
        await self.turn(QWEN, resident=lambda: QWEN in self.manager.models)
        self.assertEqual(self.unloads, [QWEN])

    async def test_exclusive_ollama_turn_keeps_its_lease_until_the_turn_ends(self):
        self.build(INKLING, exclusive=True)
        await self.resident_ollama(INKLING, exclusive=True)
        lease = await self.turn(INKLING, resident=lambda: INKLING in self.manager.models)
        self.assertEqual(self.unloads, [INKLING])
        row = next(r for r in self.rows if r['id'] == lease)
        self.assertEqual((row['exclusive'], row['memory_mb']), (1, None))  # as on Slice

    async def test_vision_turn_keeps_its_lease_until_the_turn_ends(self):
        self.build(VISION)
        await self.resident_ollama(VISION, managed=True, vlm_process=SimpleNamespace(poll=lambda: None))
        with patch('ollama.inference_shared_resource.cold_vision_absent', return_value=True):
            await self.turn(VISION, resident=lambda: VISION in self.manager.models)
        self.assertEqual(self.unloads, [VISION])

    async def test_native_turn_keeps_one_worker_and_lease_until_the_turn_ends(self):
        self.build(SPLASH, native=True)
        pids = set()
        lease = await self.turn(SPLASH, resident=lambda: pids.add(self.worker.process.pid)
                                or self.worker.running(self.worker.execution))
        self.assertEqual(len(pids), 1)
        self.assertEqual([call[0] for call in self.worker.calls if call[0] in ('start', 'stop')],
                         ['start', 'stop'])
        self.assertEqual(self.worker.starts()[0][2], lease)
        self.assertEqual(self.initial.snapshot(SPLASH)['state'], 'retired')
        self.assertEqual(self.runtime.residency_actor.store.snapshot(SPLASH)['state'], 'retired')

    async def test_keep_alive_alone_does_not_hold_the_device_against_a_queued_service(self):
        self.build(QWEN)
        await self.resident_ollama(QWEN)
        unity = self.unity()
        await self.source.refresh(self.physical)  # recently used, but no turn holds it
        await self.runtime.shared_resource.task
        self.assertEqual((unity['status'], self.unloads), ('active', [QWEN]))

    async def test_turn_waiting_on_its_own_job_gives_it_the_device_and_keeps_its_place(self):
        # Ticket 1206: Slice inference -> image job. The turn asks for a tool,
        # the tool queues an image lease on the same device and waits on it
        # (sc-queue-wait). The job gets the device; the turn keeps its place.
        self.build(INKLING, exclusive=True)
        await self.resident_ollama(INKLING, exclusive=True)
        grant = self.journal.submit('hermes', 'turn', 'gpu', INKLING)
        await self.call(grant, 'one', INKLING, result={'choices': [{'finish_reason': 'tool_calls'}]})
        other = self.journal.submit('assistant', 'other', 'gpu', INKLING)
        self.journal.enqueue(other['id'], 'assistant', 'x', {'operation': 'chat'})
        image = self.unity()  # the turn's own job, queued on the device
        await self.source.refresh(self.physical)
        self.assertIsNone(self.runtime.shared_resource.task)  # a tool round still holds
        self.journal.yield_by_key('hermes', 'turn', 'one')  # its lifecycle dependency_wait
        self.assertTrue(self.journal.turn_held('gpu'))  # against other conversations
        self.assertFalse(self.journal.turn_held('gpu', for_service=True))
        await self.source.refresh(self.physical)
        self.assertIsNotNone(self.runtime.shared_resource.task)
        await self.runtime.shared_resource.task
        self.assertEqual((image['status'], self.unloads), ('active', [INKLING]))
        self.assertIsNone(self.journal.dispatch_next('gpu', permitted_model=lambda *_: True))
        self.release('unity')  # the job ends
        follow_up = self.journal.enqueue(grant['id'], 'hermes', 'two', {'operation': 'chat'})
        item = self.journal.dispatch_next('gpu', permitted_model=lambda *_: True)
        self.assertEqual(item['execution']['id'], follow_up['id'])
        self.assertEqual(self.journal.get(grant['id'], 'hermes')['handoff_reason'], 'external_return')
        self.assertEqual(self.journal.get(other['id'], 'assistant')['state'], 'queued')

    async def test_idle_native_worker_is_published_resident_without_requeueing_the_turn(self):
        self.build(SPLASH, native=True)
        grant = self.journal.submit('hermes', 'turn', 'gpu', SPLASH)
        other = self.journal.submit('assistant', 'other', 'gpu', SPLASH)
        await self.call(grant, 'one', SPLASH)
        self.journal.enqueue(other['id'], 'assistant', 'x', {'operation': 'chat'})
        self.assertEqual(self.source.last_model['gpu', SPLASH]['reason'], 'native_worker_resident')
        self.assertIs(self.source.permitted_model('gpu', SPLASH), True)
        self.journal.enqueue(grant['id'], 'hermes', 'two', {'operation': 'chat'})
        item = self.journal.dispatch_next('gpu', permitted_model=self.source.permitted_model)
        self.assertEqual(item['grant']['id'], grant['id'])
        self.assertIsNone(self.journal.get(grant['id'], 'hermes')['handoff_reason'])
        await self.lifecycle.acquire(item['grant'])
        self.assertEqual(len(self.worker.starts()), 1)

    def rollover(self, lease_id, *, key, ttl_seconds):
        old = next(r for r in self.rows if r['id'] == lease_id)
        old['status'] = 'released'
        row = dict(old, id=f'rolled-{len(self.rows)}', status='active', expires_at='2099-01-02T00:00:00Z')
        self.rows.append(row)
        return {'lease_id': row['id'], 'replaces_lease_id': lease_id, 'resource_id': 'gpu',
                'memory_mb': row['memory_mb'], 'max_total_s': row['max_total_s'],
                'status': 'active', 'expires_at': row['expires_at']}

    async def test_native_lease_rolls_over_mid_turn_and_both_pointers_settle(self):
        self.client.rollover_lease = self.rollover
        self.build(SPLASH, native=True)
        unity = self.unity()
        grant = self.journal.submit('hermes', 'turn', 'gpu', SPLASH)
        await self.call(grant, 'one', SPLASH)
        first = self.lifecycle.resident.lease
        self.lifecycle.lease_expiry = time.time() + 10  # inside the renewal margin
        await self.lifecycle.tick()
        successor = self.lifecycle.resident.lease
        self.assertNotEqual(successor, first)
        await self.source.refresh(self.physical)
        await self.call(grant, 'two', SPLASH)
        self.assertEqual(len(self.worker.starts()), 1)
        self.assertEqual(self.lifecycle.resident.lease, successor)
        self.journal.request_yield(grant['id'], 'hermes')
        await self.source.refresh(self.physical)
        await self.runtime.shared_resource.task
        self.assertEqual({r['id']: r['status'] for r in self.rows},
                         {first: 'released', successor: 'released', 'unity': 'active'})
        self.assertEqual(self.initial.snapshot(SPLASH)['state'], 'retired')
        self.assertEqual(self.runtime.residency_actor.store.snapshot(SPLASH)['state'], 'retired')
        self.assertEqual(unity['status'], 'active')

    async def test_shutdown_quiesce_retires_an_idle_resident_worker(self):
        self.build(SPLASH, native=True)
        grant = self.journal.submit('hermes', 'turn', 'gpu', SPLASH)
        await self.call(grant, 'one', SPLASH)
        lease = self.lifecycle.resident.lease
        state = await self.runtime.quiesce()
        self.assertTrue(state['drained'])
        self.assertIsNone(self.lifecycle.resident)
        self.assertEqual(len(self.worker.stops()), 1)
        self.assertEqual(next(r for r in self.rows if r['id'] == lease)['status'], 'released')


class BlockedDemandReleasesIdleWorker(unittest.IsolatedAsyncioTestCase):
    async def test_only_capacity_blocked_demand_for_another_model_retires_an_idle_worker(self):
        from unittest.mock import Mock
        journal = SimpleNamespace(pending_models=lambda resource: list(self.pending),
                                  dependency_models=lambda resource: list(self.dependencies),
                                  turn_held=lambda resource: self.held)
        lifecycle = ReservedWorkerLifecycle(
            SimpleNamespace(), FakeNativeWorker(WorkerBinding(15123, 'k', 'inventory', 'splash')),
            model=SPLASH, resource='gpu', service_id='svc', memory_mb=100, ttl_seconds=3600,
            keep_alive_seconds=300)
        lifecycle.resident = SimpleNamespace(execution='done', lease='lease-1')
        lifecycle.request_release = Mock()
        runtime = SimpleNamespace(
            capacity=SimpleNamespace(), manager=SimpleNamespace(models={}),
            settings=SimpleNamespace(models={SPLASH: 'gpu', QWEN: 'gpu'}),
            queue=SimpleNamespace(supervisor=SimpleNamespace(journal=journal), held_claims={},
                                  providers={SPLASH: QueuedWorker(SPLASH, journal, lifecycle)}))
        source = ManagerCapacitySource(runtime, None)
        cases = [  # pending, blocked reason, turn held, dependency, released?
            ([QWEN], 'physical_capacity', False, [], True),
            ([QWEN], 'registry_queued', False, [], True),
            ([QWEN], 'work_mode', False, [], False),
            ([SPLASH], 'physical_capacity', False, [], False),
            ([QWEN], 'physical_capacity', True, [], False),
            ([QWEN], 'physical_capacity', True, [QWEN], True),
        ]
        for pending, reason, held, dependencies, released in cases:
            with self.subTest(pending=pending, reason=reason, held=held, dependencies=dependencies):
                self.pending, self.held, self.dependencies = pending, held, dependencies
                source.last_model.clear()
                for name in pending:
                    source.last_model['gpu', name] = {'state': 'unavailable', 'reason': reason}
                lifecycle.request_release.reset_mock()
                source.release_idle_for_blocked_demand('gpu')
                self.assertEqual(lifecycle.request_release.called, released)


class BlockedNativeDemandUnloadsIdleOllama(unittest.IsolatedAsyncioTestCase):
    """Task 1796: an idle Ollama resident held the memory a native lane waited for."""

    def setUp(self):
        from unittest.mock import Mock
        from .manager import Backend
        self.pending, self.held, self.dependencies, self.active = [SPLASH], [], [], set()
        journal = SimpleNamespace(pending_models=lambda resource: list(self.pending),
                                  dependency_models=lambda resource: list(self.dependencies),
                                  held_models=lambda resource: list(self.held),
                                  has_active_model=lambda resource, model: model in self.active,
                                  turn_held=lambda resource: bool(self.held),
                                  capacity_event=lambda *args: None)
        lifecycle = ReservedWorkerLifecycle(
            SimpleNamespace(), FakeNativeWorker(WorkerBinding(15124, 'k', 'inventory', 'splash')),
            model=SPLASH, resource='gpu', service_id='svc', memory_mb=100, ttl_seconds=3600,
            keep_alive_seconds=300)
        self.mm = SimpleNamespace(name=QWEN, backend=Backend.OLLAMA, managed=True, in_flight=0,
                                  lease_id='qwen-lease')
        self.manager = SimpleNamespace(models={QWEN: self.mm})
        self.unload_result = None
        def unload(model, *, require_confirmed):
            # Nothing may be dispatched on the model while it is unloaded.
            self.during = dict(self.source.last_model['gpu', model])
            self.assertTrue(require_confirmed)
            if self.unload_result is not None:
                raise RuntimeError(self.unload_result)
            del self.manager.models[model]
            return {'status': 'unloaded', 'model': model}
        self.manager.unload = Mock(side_effect=unload)
        runtime = SimpleNamespace(
            capacity=CapacityEvents({'gpu'}), manager=self.manager,
            settings=SimpleNamespace(models={SPLASH: 'gpu', QWEN: 'gpu', INKLING: 'gpu'}),
            queue=SimpleNamespace(supervisor=SimpleNamespace(journal=journal), held_claims={},
                                  providers={SPLASH: QueuedWorker(SPLASH, journal, lifecycle)}))
        self.source = ManagerCapacitySource(runtime, None)

    async def release(self, blocked=SPLASH, reason='registry_queued'):
        self.source.last_model.clear()
        self.source.last_model['gpu', blocked] = {'state': 'unavailable', 'reason': reason}
        await self.source.release_idle_ollama_for_blocked_native('gpu', self.source.epoch)

    async def test_idle_ollama_resident_gives_way_to_a_waiting_native_lane(self):
        for reason in ('registry_queued', 'physical_capacity', 'registry_capacity'):
            with self.subTest(reason=reason):
                self.manager.models[QWEN] = self.mm
                self.manager.unload.reset_mock()
                await self.release(reason=reason)
                self.manager.unload.assert_called_once_with(QWEN, require_confirmed=True)
                self.assertNotIn(QWEN, self.manager.models)
                self.assertEqual(self.during, {'state': 'unavailable',
                    'reason': 'yielding_to_blocked_native', 'revision': self.during['revision']})

    async def test_a_resident_that_any_call_still_holds_does_not_yield(self):
        cases = {
            'in flight': lambda: setattr(self.mm, 'in_flight', 1),
            'held turn owns the model': lambda: self.held.append(QWEN),
            'waiting dependency': lambda: self.dependencies.append(QWEN),
            'active durable execution': lambda: self.active.add(QWEN),
            'its own queued demand': lambda: self.pending.append(QWEN),
            'not ours to stop': lambda: setattr(self.mm, 'managed', False),
        }
        for name, arrange in cases.items():
            with self.subTest(name):
                self.setUp()
                arrange()
                await self.release()
                self.manager.unload.assert_not_called()
                self.assertIn(QWEN, self.manager.models)

    async def test_only_a_capacity_blocked_native_lane_takes_the_memory(self):
        for blocked, reason in ((SPLASH, 'work_mode'), (INKLING, 'registry_queued')):
            with self.subTest(blocked=blocked, reason=reason):
                self.setUp()
                self.pending = [blocked]
                await self.release(blocked, reason)
                self.manager.unload.assert_not_called()

    async def test_an_unconfirmed_unload_keeps_the_model_and_withdraws_it(self):
        self.unload_result = 'Backend unload requires reconciliation'
        await self.release()
        self.assertIn(QWEN, self.manager.models)
        self.assertEqual(self.source.last_model['gpu', QWEN]['reason'],
                         'yielding_to_blocked_native_unconfirmed')
        self.assertEqual(self.source.last_model['gpu', QWEN]['state'], 'unknown')

if __name__ == '__main__':
    unittest.main()
