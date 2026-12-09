"""Rule 3b: a turn lends its own engine to its own tool, per worker (doc 1205 §13).

Obelisk shape: a 131,072 MiB device, two native Splash engines of one offering
(A and B, 61,440 MiB leases each), vision as a managed mlx-vlm model and an
image service on its own registry lease. With both engines resident there is
no room for a tool. When the turn on B waits on its own tool, only B is
retired and lent; A's turn keeps running.

Real queue journal, capacity source, reservations, residency store and
resource handoff, with an in-memory registry. No provider process or network.
"""
from datetime import datetime, timezone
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

A = 'inkling-2-mini:26b-splash-dflash2-128k'
B = 'inkling-2-mini:26b-splash-dflash2-128k-b'
VISION = VLM_MODELS['qwen2.5-vl']['default']
POOL, ENGINE, VLM_MB, IMAGE_MB = 131072, 61440, 8192, 18432
TOOLS = {'choices': [{'finish_reason': 'tool_calls'}]}
FINAL = {'choices': [{'finish_reason': 'stop'}]}
RANK = {'low': 0, 'normal': 1, 'high': 2}


class SettlingWorker(FakeNativeWorker):
    """Forgets its exited process once absence is confirmed, as LocalWorkerProcess.settled does."""

    async def absent(self, execution, binding):
        gone = await super().absent(execution, binding)
        if gone:
            self.execution = None
        return gone

    def confirm_absent(self, model):
        return self.process is None or self.process.returncode is not None


class PerWorkerLend(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows, self.requests, self.unloads = [], [], []
        self.arrivals = 0
        self.os_mb = 0  # host memory outside every lease
        self.client = SimpleNamespace(get_resource=self.view, list_leases=self.list_rows,
                                      request_lease=self.request, release_lease=self.release,
                                      renew_lease=lambda *args: None, rollover_lease=None)
        models = {A: 'gpu', B: 'gpu', VISION: 'gpu'}
        settings = QueueSettings(
            self.root / 'queue.sqlite', models,
            stint_policy=StintPolicy(capacity_parallel=True, worker_groups={A: [A, B]}),
            reservation_mb={A: ENGINE, B: ENGINE, VISION: VLM_MB}, shared_queue_enabled=True)
        self.initial = InitialReservations(
            self.root / 'initial.sqlite', self.client, registry_owner='owner',
            service_id='model-service', models=models, budgets=dict(settings.reservation_mb),
            wait=True)
        self.manager = SimpleNamespace(
            sc=self.client, models={}, initial_reservations=self.initial,
            ollama=SimpleNamespace(list_running=lambda: [], memory_estimate_mb=lambda _: 100),
            _collect_stats=self.physical, unload=self.unload)
        runtime = self.runtime = QueueRuntime()
        runtime.manager, runtime.capacity = self.manager, CapacityEvents({'gpu'})
        runtime.settings = settings

        async def execute(*args):
            raise AssertionError('tests drive executions through the journal')
        supervisor = Supervisor(settings.journal, execute, runtime.capacity.permitted,
                                stint_policy=settings.stint_policy)
        self.journal = supervisor.journal
        runtime.queue = SimpleNamespace(supervisor=supervisor, held_claims={}, providers={})
        runtime.residency_actor = ResidencyRollover(ResidencyStore(
            self.root / 'residency.sqlite', registry_owner='owner', service_id='model-service',
            exclusive_budgets={}), self.client)
        self.workers, self.lifecycles = {}, {}
        for model, port in ((A, 18963), (B, 18964)):
            worker = SettlingWorker(WorkerBinding(port, 'fixture', 'inventory', 'splash'))
            lifecycle = ReservedWorkerLifecycle(
                self.initial, worker, model=model, resource='gpu', service_id='model-service',
                memory_mb=ENGINE, ttl_seconds=LEASE_TTL, keep_alive_seconds=300)
            self.initial.bind_provider_absence(model, lambda _, w=worker: w.confirm_absent('inventory'))
            runtime.queue.providers[model] = QueuedWorker(model, self.journal, lifecycle)
            self.workers[model], self.lifecycles[model] = worker, lifecycle
        binding = ManagerResidency(self.manager, runtime.residency_actor, models, ttl_seconds=LEASE_TTL)
        self.manager.residency_renewal = binding
        runtime.capacity_source = self.source = ManagerCapacitySource(runtime, binding, work_permitted=True)
        runtime.shared_resource = self.handoff = ResourceHandoff(runtime)
        for lifecycle in self.lifecycles.values():
            lifecycle.renewal = NativeResidencyRenewal(
                runtime.residency_actor, self.client, model=lifecycle.model, resource='gpu',
                ttl_seconds=LEASE_TTL)
        vision_absent = patch('ollama.inference_shared_resource.cold_vision_absent', return_value=True)
        vision_absent.start()
        self.addCleanup(vision_absent.stop)

    async def asyncTearDown(self):
        await self.settled()
        await self.source.drain()
        for lifecycle in self.lifecycles.values():
            if lifecycle.maintenance is not None and not lifecycle.maintenance.done():
                lifecycle.maintenance.cancel()
        self.runtime.close()
        self.tmp.cleanup()

    # -- host and registry ------------------------------------------------------
    def physical(self):
        engines = sum(worker.running(worker.execution) for worker in self.workers.values())
        free = POOL - self.os_mb - ENGINE * engines - VLM_MB * (VISION in self.manager.models)
        return {'memory_available_mb': free, 'memory_device_inuse_mb': 0}

    def list_rows(self, **filters):
        return [dict(row) for row in self.rows if all(row.get(k) == v for k, v in filters.items())]

    def available(self):
        return POOL - sum(r['memory_mb'] for r in self.rows if r['status'] == 'active')

    def queue(self):
        waiting = [r for r in self.rows if r['status'] == 'queued']
        return sorted(waiting, key=lambda r: (-RANK[r['priority']], r['arrival']))

    def view(self, resource):
        queue = [{'position': n, 'lease_id': r['id'], 'service_id': r['service_id'],
                  'agent_id': r['agent_id'], 'memory_mb': r['memory_mb'], 'exclusive': False,
                  'queued_at': r['queued_at']} for n, r in enumerate(self.queue(), start=1)]
        return {'id': 'gpu', 'allocation_mode': 'shared', 'expiry_policy': 'hold',
                'available_memory_mb': self.available(),
                'leases': [dict(r) for r in self.rows if r['status'] in ('active', 'queued')],
                'queue': queue, 'unsettled': []}

    def lease(self, id, *, service, agent, memory_mb, priority='normal'):
        self.arrivals += 1
        fits = not self.queue() and self.available() >= memory_mb
        row = {'id': id, 'status': 'active' if fits else 'queued', 'agent_id': agent,
               'service_id': service, 'resource_id': 'gpu', 'memory_mb': memory_mb, 'exclusive': 0,
               'expires_at': '2099-01-01T00:00:00Z', 'priority': priority, 'arrival': self.arrivals,
               'queued_at': datetime.now(timezone.utc).isoformat()}
        self.rows.append(row)
        return row

    def request(self, **body):
        self.requests.append(body)
        row = self.lease(f'own-{len(self.requests)}', service=body['service_id'], agent='owner',
                         memory_mb=body['memory_mb'], priority=body.get('priority', 'normal'))
        row['max_total_s'] = body['ttl_seconds']
        return dict(row, lease_id=row['id'], status_code=200)

    def release(self, lease_id):
        next(r for r in self.rows if r['id'] == lease_id)['status'] = 'released'
        for queued in self.queue():  # first in line first; no skipping past it
            if self.available() < queued['memory_mb']:
                break
            queued['status'] = 'active'
        return {'status': 'released'}

    def unload(self, model, *, require_confirmed):
        self.assertTrue(require_confirmed)
        mm = self.manager.models.pop(model)
        self.assertEqual(mm.in_flight, 0)
        self.unloads.append(model)
        self.release(mm.lease_id)
        return {'status': 'unloaded'}

    def service(self, name, memory_mb):
        """Another service's lease on the device, e.g. the image service."""
        return self.lease(name, service=f'{name}-service', agent=f'{name}-owner', memory_mb=memory_mb)

    def status(self, lease_id):
        return next(r for r in self.rows if r['id'] == lease_id)['status']

    # -- queue driving ----------------------------------------------------------
    async def refresh(self):
        await self.source.refresh(self.physical())

    async def settled(self):
        while True:
            tasks = (self.handoff.task, getattr(self.handoff, 'followup', None))
            pending = [task for task in tasks if task is not None and not task.done()]
            if not pending:
                return
            for task in pending:
                await task

    def dispatch(self, permissive=False):
        if permissive:
            return self.journal.dispatch_next('gpu', permitted_model=lambda *_: True,
                                              permitted_pair=lambda *_: True)
        return self.journal.dispatch_next('gpu', permitted_model=self.source.permitted_model,
                                          permitted_pair=self.source.permitted_pair)

    def turn(self, owner, key, model=A):
        return self.journal.submit(owner, key, 'gpu', model)

    async def start(self, grant, key, *, permissive=False):
        """Enqueue and dispatch one call; a native call holds its worker until finish()."""
        call = self.journal.enqueue(grant['id'], grant['owner'], key, {'operation': 'chat'})
        item = self.dispatch(permissive)
        self.assertIsNotNone(item, f'{key} was not admitted')
        self.assertEqual(item['execution']['id'], call['id'])
        lifecycle = self.lifecycles.get(item['grant']['model'])
        binding = await lifecycle.acquire(item['grant']) if lifecycle is not None else None
        return SimpleNamespace(item=item, binding=binding, lifecycle=lifecycle)

    async def finish(self, running, result=None):
        if running.lifecycle is not None:
            await running.lifecycle.finish(running.item['grant'], running.binding, keep=True)
        self.journal.finish(running.item['execution']['id'], result or {'kind': 'json', 'body': {}})

    async def engines_busy(self):
        """A runs a call for Obelisk's turn; B's turn (Creative) has asked for a tool."""
        self.peer = self.turn('obelisk', 'a-turn')
        self.peer_call = await self.start(self.peer, 'a1', permissive=True)
        self.parent = self.turn('creative', 'b-turn')
        parent_call = await self.start(self.parent, 'b1', permissive=True)
        self.assertEqual((self.peer_call.item['grant']['model'], parent_call.item['grant']['model']), (A, B))
        await self.finish(parent_call, TOOLS)
        await self.refresh()
        self.peer_lease = self.lifecycles[A].active[self.peer_call.item['execution']['id']][0]
        self.parent_lease = self.lifecycles[B].resident.lease
        self.assertEqual(self.available(), POOL - 2 * ENGINE)
        self.assertIsNone(self.handoff.task)

    def assert_peer_untouched(self):
        """A and its turn keep running: same process, same lease, call still running."""
        self.assertEqual(self.workers[A].stops(), [])
        self.assertEqual(len(self.workers[A].starts()), 1)
        self.assertIn(self.peer_call.item['execution']['id'], self.lifecycles[A].active)
        self.assertEqual(self.status(self.peer_lease), 'active')
        self.assertEqual(self.journal.execution(self.peer_call.item['execution']['id'], 'obelisk')['state'],
                         'running')

    def count_quiesces(self):
        """Record whole-device quiescence requests, which a per-worker step never makes."""
        calls, original = [], self.runtime.quiesce
        async def counting(**kw):
            calls.append(kw)
            return await original(**kw)
        self.runtime.quiesce = counting
        return calls

    def assert_lent_b(self):
        self.assertEqual(self.handoff.snapshot()['phase'], 'idle')
        self.assertEqual(len(self.workers[B].stops()), 1)
        self.assertIsNone(self.lifecycles[B].resident)
        self.assertEqual(self.status(self.parent_lease), 'released')
        self.assertEqual(self.initial.snapshot(B)['state'], 'retired')
        self.assertEqual(getattr(self.handoff, 'lent', None), {B: self.parent['id']})

    async def lend_to_image(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')  # the image tool waits on its job
        self.image = self.service('image', IMAGE_MB)
        self.assertEqual(self.image['status'], 'queued')
        await self.refresh()
        self.assertIsNotNone(self.handoff.task)
        await self.settled()
        self.assert_lent_b()
        self.assertEqual(self.image['status'], 'active')
        self.assert_peer_untouched()

    # -- (a) fits: nothing unloads ---------------------------------------------
    async def test_a_service_lease_that_fits_takes_nothing(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')
        image = self.service('image', POOL - 2 * ENGINE)
        self.assertEqual(image['status'], 'active')
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.handoff.task)
        self.assertEqual((self.workers[B].stops(), getattr(self.handoff, 'lent', {})), ([], {}))
        self.assert_peer_untouched()

    async def test_a_vision_child_that_fits_runs_beside_both_engines(self):
        self.os_mb = -20000  # room on the host for vision beside both engines
        await self.engines_busy()
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        self.assertIsNone(self.dispatch())  # parks the parent; vision not yet observed
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.handoff.task)
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], call['id'])
        self.assertEqual(self.workers[B].stops(), [])
        self.assertIsNotNone(self.lifecycles[B].resident)
        self.assert_peer_untouched()

    # -- (b) doesn't fit: only the parked turn's worker is lent ----------------
    async def test_b_image_lease_gets_only_the_parked_turns_worker(self):
        await self.lend_to_image()
        # The peer's next call needs no reload; dispatch is back after one observation.
        await self.finish(self.peer_call)
        await self.refresh()
        follow = await self.start(self.peer, 'a2')
        self.assertEqual(follow.item['grant']['model'], A)
        self.assertEqual(len(self.workers[A].starts()), 1)

    async def test_b_vision_child_gets_only_its_parents_worker(self):
        await self.engines_busy()
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        self.assertIsNone(self.dispatch())  # parks the parent; vision is cold
        await self.refresh()  # vision's own reservation is granted; the host is short
        self.assertEqual(self.initial.snapshot(VISION)['state'], 'reserved')
        self.assertIn('waiting for memory', self.journal.execution(call['id'], 'creative')['wait_reason'])
        self.assertIsNotNone(self.handoff.task)
        await self.settled()
        self.assert_lent_b()
        self.assert_peer_untouched()
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], call['id'])
        self.assert_peer_untouched()

    async def test_b_vision_child_leaves_the_peers_idle_held_worker_resident(self):
        # The peer's turn is between its own tool rounds: A is idle but held.
        # Before, every idle worker went for a blocked dependency, A included.
        await self.engines_busy()
        await self.finish(self.peer_call, TOOLS)
        await self.refresh()
        self.assertIsNotNone(self.lifecycles[A].resident)
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        self.assertIsNone(self.dispatch())
        await self.refresh()
        await self.settled()
        self.assert_lent_b()
        self.assertEqual((self.workers[A].stops(), self.status(self.peer_lease)), ([], 'active'))
        self.assertIsNotNone(self.lifecycles[A].resident)
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        lease = self.initial.reserve(VISION, resource='gpu', service_id='model-service',
                                     memory_mb=VLM_MB, ttl_seconds=LEASE_TTL)  # the VLM loads
        self.manager.models[VISION] = SimpleNamespace(
            name=VISION, lease_id=lease, memory_mb=VLM_MB, in_flight=1, managed=True,
            vlm_process=SimpleNamespace(poll=lambda: None), last_used=time.time())
        await self.refresh()
        follow = await self.start(self.peer, 'a2')  # the peer's turn resumes on its warm worker
        self.assertEqual((follow.item['grant']['model'], len(self.workers[A].starts())), (A, 1))

    async def test_b_an_older_waiter_does_not_get_the_lent_memory(self):
        await self.engines_busy()
        waiter = self.turn('producer', 'q-turn', B)  # waits on B before the tool asks
        waiting = self.journal.enqueue(waiter['id'], 'producer', 'q1', {'operation': 'chat'})
        await self.refresh()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')
        self.image = self.service('image', IMAGE_MB)
        await self.refresh()
        await self.settled()
        self.assert_lent_b()
        self.assertEqual(self.image['status'], 'active')
        staged = len(self.requests)
        for _ in range(2):
            await self.refresh()
            await self.settled()
        self.assertEqual(len(self.requests), staged)  # B is not staged for the waiter
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'lent_to_tool')
        self.assertIsNone(self.dispatch())
        self.assertEqual(self.journal.execution(waiting['id'], 'producer')['state'], 'queued')
        self.assert_peer_untouched()

    async def test_b_falls_back_when_the_parked_worker_does_not_suffice(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')
        big = self.service('render', POOL - ENGINE + 1)  # needs A's engine too
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.handoff.task)
        self.assertEqual((big['status'], self.workers[B].stops(), getattr(self.handoff, 'lent', {})),
                         ('queued', [], {}))
        self.assertIsNotNone(self.lifecycles[B].resident)
        self.assert_peer_untouched()

    # -- (c) the return reloads the worker before any waiter -------------------
    async def test_c_returning_turn_reloads_its_worker_before_a_waiter(self):
        await self.lend_to_image()
        waiter = self.turn('producer', 'q-turn', B)
        waiting = self.journal.enqueue(waiter['id'], 'producer', 'q1', {'operation': 'chat'})
        staged = len(self.requests)
        await self.refresh()
        self.assertIsNone(self.dispatch())  # the image holds B's memory
        self.release('image')  # the job ends; the memory is the parked turn's again
        await self.refresh()
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'lent_to_tool')
        self.assertEqual(len(self.requests), staged)  # nobody stages the lent worker
        self.assertIsNone(self.dispatch())  # the parked turn keeps B
        self.assertEqual(self.journal.execution(waiting['id'], 'producer')['state'], 'queued')
        self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()
        self.assertEqual((self.requests[-1]['model'], self.requests[-1]['priority']), (B, 'high'))
        item = self.dispatch()
        self.assertEqual((item['grant']['id'], item['grant']['model']), (self.parent['id'], B))
        await self.lifecycles[B].acquire(item['grant'])
        self.assertEqual(self.journal.get(self.parent['id'], 'creative')['handoff_reason'], 'external_return')
        self.assertEqual(len(self.workers[B].starts()), 2)
        self.assertEqual(self.journal.execution(waiting['id'], 'producer')['state'], 'queued')
        self.assert_peer_untouched()

    async def test_c_returning_worker_is_not_passed_by_a_later_foreign_waiter(self):
        await self.lend_to_image()
        render = POOL - ENGINE - IMAGE_MB + 1  # too big beside the image; would take B's room
        tsplat = self.service('tsplat', render)  # queued while B is lent
        self.assertEqual(tsplat['status'], 'queued')
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()  # B's reload is staged while the image still runs
        self.assertEqual(self.requests[-1]['priority'], 'high')
        self.release('image')
        self.assertEqual((self.status(self.queue_id(B)), tsplat['status']), ('active', 'queued'))
        await self.refresh()
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))
        self.assert_peer_untouched()

    def queue_id(self, model):
        return self.initial.snapshot(model)['lease_id']

    async def vision_child_ran(self, result, *, failed=False):
        """B is lent to its turn's vision child, the VLM loads, and the call ends."""
        await self.engines_busy()
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        self.dispatch()
        await self.refresh()
        await self.settled()
        self.assert_lent_b()
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        self.vlm_lease = self.initial.reserve(VISION, resource='gpu', service_id='model-service',
                                              memory_mb=VLM_MB, ttl_seconds=LEASE_TTL)
        self.manager.models[VISION] = SimpleNamespace(
            name=VISION, lease_id=self.vlm_lease, memory_mb=VLM_MB, in_flight=0, managed=True,
            vlm_process=SimpleNamespace(poll=lambda: None), last_used=time.time())
        self.journal.finish(call['id'], result, failed=failed)
        self.assertEqual(self.journal.get(self.parent['id'], 'creative')['handoff_reason'], 'dependency_return')

    async def returning_turn_reloads_b(self):
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()  # B's reservation fits the registry; the idle VLM fills the host
        self.assertEqual(self.requests[-1]['priority'], 'high')
        self.assertIsNotNone(self.handoff.task)
        await self.settled()
        self.assertEqual(self.unloads, [VISION])
        self.assertEqual(self.status(self.vlm_lease), 'released')
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))
        self.assert_peer_untouched()

    async def test_c_idle_vision_gives_way_to_the_returning_worker(self):
        await self.vision_child_ran({'answer': 'a hip roof'})
        await self.returning_turn_reloads_b()

    async def test_c_an_in_flight_vision_model_never_gives_way(self):
        await self.lend_to_image()
        self.release('image')
        lease = self.initial.reserve(VISION, resource='gpu', service_id='model-service',
                                     memory_mb=VLM_MB, ttl_seconds=LEASE_TTL)
        self.manager.models[VISION] = SimpleNamespace(
            name=VISION, lease_id=lease, memory_mb=VLM_MB, in_flight=1, managed=True,
            vlm_process=SimpleNamespace(poll=lambda: None), last_used=time.time())
        self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        lend = self.handoff.task
        await self.refresh()
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'physical_capacity')
        self.assertIs(self.handoff.task, lend)  # nothing new began
        self.assertEqual(self.unloads, [])

    # -- (d) the turn ends while its worker is lent -----------------------------
    async def test_d_turn_that_leaves_while_lent_frees_its_place_for_the_next_waiter(self):
        await self.lend_to_image()
        waiter = self.turn('producer', 'q-turn', B)
        waiting = self.journal.enqueue(waiter['id'], 'producer', 'q1', {'operation': 'chat'})
        self.journal.yield_by_keys('creative', ['b-turn'])  # Creative's process ended
        await self.refresh()
        self.assertIsNone(self.dispatch())  # the tool still holds the memory
        self.release('image')
        await self.refresh()
        self.assertEqual(getattr(self.handoff, 'lent', None), {})
        self.assertEqual((self.requests[-1]['model'], self.requests[-1].get('priority')), (B, None))
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (waiting['id'], B))

    # -- (e) the tool dies -------------------------------------------------------
    async def test_e_dead_tool_lease_ends_and_the_turn_reloads_its_worker(self):
        await self.lend_to_image()
        self.release('image')  # the image job exited; its lease ended with it
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))
        self.assert_peer_untouched()

    async def test_e_failed_vision_call_returns_and_the_turn_reloads_its_worker(self):
        await self.vision_child_ran({'kind': 'error', 'status': 500}, failed=True)
        await self.returning_turn_reloads_b()

    async def test_e_dying_vision_process_settles_only_its_own_lease(self):
        await self.vision_child_ran({'kind': 'error', 'status': 502}, failed=True)
        self.manager.models[VISION].vlm_process = SimpleNamespace(poll=lambda: 1)  # mlx-vlm died
        quiesces = self.count_quiesces()
        await self.refresh()
        self.assertIsNotNone(self.handoff.task)
        await self.settled()
        self.assertEqual((self.handoff.snapshot()['phase'], quiesces), ('idle', []))
        self.assertEqual(self.unloads, [VISION])
        self.assertEqual(self.status(self.vlm_lease), 'released')
        self.assert_peer_untouched()
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))
        self.assert_peer_untouched()

    # -- review of PR 249 -------------------------------------------------------
    async def test_r1_a_child_still_blocked_after_the_lend_does_not_stop_the_peer(self):
        await self.engines_busy()
        await self.finish(self.peer_call, TOOLS)  # A idle-resident; its turn holds it
        await self.refresh()
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                             yield_grant_keys=('b-turn',))
        self.dispatch()
        await self.refresh()
        self.assertIsNotNone(self.handoff.task)
        self.os_mb = 65000  # the host is still short for vision once B is gone
        await self.settled()
        for lifecycle in self.lifecycles.values():
            if lifecycle.release_task is not None:
                await lifecycle.release_task
        self.assertEqual(self.handoff.lent, {B: self.parent['id']})
        self.assertEqual(len(self.workers[B].stops()), 1)
        self.assertEqual(self.workers[A].stops(), [])
        self.assertIsNotNone(self.lifecycles[A].resident)

    async def test_r2_a_waiter_during_the_lend_cannot_take_the_returning_turns_place(self):
        await self.lend_to_image()
        tsplat = self.service('tsplat', POOL - ENGINE - IMAGE_MB + 1)
        waiter = self.turn('producer', 'q-turn', B)
        self.journal.enqueue(waiter['id'], 'producer', 'q1', {'operation': 'chat'})
        staged = len(self.requests)
        await self.refresh()
        self.assertEqual(len(self.requests), staged)  # no normal-priority row for B
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()
        self.assertEqual((self.requests[-1]['model'], self.requests[-1]['priority']), (B, 'high'))
        self.release('image')
        self.assertEqual((self.status(self.queue_id(B)), tsplat['status']), ('active', 'queued'))
        await self.refresh()
        item = self.dispatch()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))

    async def test_r3_no_cold_vision_beside_a_cold_loading_engine(self):
        self.os_mb = 1000
        await self.lend_to_image()
        await self.finish(self.peer_call, TOOLS)
        self.release('image')
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        child = self.journal.submit('obelisk', 'vision-q', 'gpu', VISION, lifetime='execution')
        self.journal.enqueue(child['id'], 'obelisk', 'vq', {'operation': 'chat'},
                             yield_grant_keys=('a-turn',))
        await self.refresh()
        await self.settled()
        first = self.dispatch()
        self.assertEqual((first['execution']['id'], first['grant']['model']), (back['id'], B))
        self.assertIsNone(self.dispatch())  # B's cold load is not in the reading vision fit

    async def test_r4_a_turn_that_called_again_does_not_lend(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')
        self.image = self.service('image', IMAGE_MB)
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        self.assertEqual(self.journal.tool_lenders('gpu'), [])
        await self.refresh()
        await self.settled()
        self.assertEqual((self.workers[B].stops(), getattr(self.handoff, 'lent', {})), ([], {}))
        self.assertEqual(self.image['status'], 'queued')
        self.assertEqual(self.journal.execution(back['id'], 'creative')['state'], 'queued')
        self.assertIsNotNone(self.lifecycles[B].resident)

    async def test_r5_a_turn_that_leaves_after_staging_its_return_wedges_nothing(self):
        await self.lend_to_image()
        self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        await self.refresh()
        self.assertEqual((self.requests[-1]['priority'], self.initial.snapshot(B)['state']), ('high', 'queued'))
        self.journal.request_release(self.parent['id'], 'creative')
        quiesces = self.count_quiesces()
        for _ in range(2):
            await self.refresh()
            await self.settled()
        self.assertEqual((self.handoff.snapshot()['phase'], quiesces), ('idle', []))
        self.assertEqual(self.initial.snapshot(B)['state'], 'retired')  # the unused row, exactly
        self.assert_peer_untouched()
        await self.finish(self.peer_call, TOOLS)
        a2 = self.journal.enqueue(self.peer['id'], 'obelisk', 'a2', {'operation': 'chat'})
        self.release('image')
        await self.refresh()
        await self.settled()
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.dispatch()['execution']['id'], a2['id'])

    async def test_r6_an_older_waiter_and_a_vision_child_leave_no_unused_row(self):
        self.os_mb = 1000
        await self.engines_busy()
        waiter = self.turn('producer', 'w-turn')
        waiting = self.journal.enqueue(waiter['id'], 'producer', 'w1', {'operation': 'chat'})
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.dispatch())
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        self.assertIsNone(self.dispatch())
        await self.refresh()
        await self.settled()
        self.assert_lent_b()
        staged = [r['model'] for r in self.requests]
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'lent_to_tool')
        self.assertEqual(self.dispatch()['execution']['id'], call['id'])
        self.assertIsNone(self.dispatch())  # the waiter does not get B's memory
        lease = self.initial.reserve(VISION, resource='gpu', service_id='model-service',
                                     memory_mb=VLM_MB, ttl_seconds=LEASE_TTL)
        self.manager.models[VISION] = SimpleNamespace(
            name=VISION, lease_id=lease, memory_mb=VLM_MB, in_flight=1, managed=True,
            vlm_process=SimpleNamespace(poll=lambda: None), last_used=time.time())
        await self.finish(self.peer_call, TOOLS)
        a2 = self.journal.enqueue(self.peer['id'], 'obelisk', 'a2', {'operation': 'chat'})
        await self.refresh()
        await self.settled()
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.dispatch()['execution']['id'], a2['id'])
        self.manager.models[VISION].in_flight = 0
        self.journal.finish(call['id'], {'answer': 'x'})
        for _ in range(2):
            await self.refresh()
            await self.settled()
        self.assertEqual(self.handoff.snapshot()['phase'], 'idle')
        self.assertEqual([r['model'] for r in self.requests], staged)  # still nothing staged for B
        self.assertEqual(self.journal.execution(waiting['id'], 'producer')['state'], 'queued')
        self.assertEqual(self.workers[A].stops(), [])

    async def test_m1_an_unused_vision_reservation_is_retired_without_stopping_engines(self):
        await self.engines_busy()
        other = self.journal.submit('producer', 'vision-w', 'gpu', VISION, lifetime='execution')
        self.journal.enqueue(other['id'], 'producer', 'w1', {'operation': 'chat'})
        await self.refresh()
        await self.settled()
        self.assertEqual(self.initial.snapshot(VISION)['state'], 'reserved')
        self.journal.request_release(other['id'], 'producer')  # its demand goes away
        await self.finish(self.peer_call, TOOLS)
        a2 = self.journal.enqueue(self.peer['id'], 'obelisk', 'a2', {'operation': 'chat'})
        await self.refresh()
        await self.settled()
        self.assertEqual(self.initial.snapshot(VISION)['state'], 'retired')
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.dispatch()['execution']['id'], a2['id'])
        self.assertEqual((self.workers[A].stops(), self.workers[B].stops()), ([], []))

    # -- re-review of PR 249 ----------------------------------------------------
    async def peer_ends_and_a_cools(self):
        """The peer's turn ends and A idles out: nothing holds or loads engine A."""
        await self.finish(self.peer_call, FINAL)
        self.journal.yield_by_keys('obelisk', ['a-turn'])
        await self.refresh()
        await self.settled()
        await self.lifecycles[A].release_resident('keep_alive_expired')
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.lifecycles[A].resident)

    async def dispatched_within(self, refreshes=4):
        for _ in range(refreshes):
            await self.refresh()
            await self.settled()
            item = self.dispatch() if self.runtime.capacity.permitted('gpu') else None
            if item is not None:
                return item
        return None

    async def a_new_turn_runs_on_a_beside_the_lent_b(self):
        await self.peer_ends_and_a_cools()
        self.assertEqual(self.journal.lent_turn(self.parent['id']), 'away')
        fresh = self.turn('producer', 'n-turn')
        call = self.journal.enqueue(fresh['id'], 'producer', 'n1', {'operation': 'chat'})
        item = await self.dispatched_within()
        self.assertIsNotNone(item, 'a new turn waits on a free engine A while the lent turn is away')
        self.assertEqual((item['execution']['id'], item['grant']['model']), (call['id'], A))
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'lent_to_tool')
        await self.lifecycles[A].acquire(item['grant'])
        # The lent turn kept its place: when it calls again, B is its.
        back = self.journal.enqueue(self.parent['id'], 'creative', 'b2', {'operation': 'chat'})
        item = await self.dispatched_within()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (back['id'], B))

    async def test_n2c_image_lend_a_new_turn_runs_on_the_cold_other_engine(self):
        await self.lend_to_image()
        self.release('image')
        await self.a_new_turn_runs_on_a_beside_the_lent_b()

    async def test_n2c_vision_lend_a_new_turn_runs_on_the_cold_other_engine(self):
        await self.vision_child_ran({'answer': 'a hip roof'})
        await self.a_new_turn_runs_on_a_beside_the_lent_b()

    async def test_n2d_control_without_a_lend_a_new_turn_runs_on_a(self):
        await self.engines_busy()
        self.journal.yield_by_key('creative', 'b-turn', 'b1')  # parked on its tool, nothing lent
        await self.peer_ends_and_a_cools()
        self.assertIsNotNone(self.lifecycles[B].resident)
        fresh = self.turn('producer', 'n-turn')
        call = self.journal.enqueue(fresh['id'], 'producer', 'n1', {'operation': 'chat'})
        item = await self.dispatched_within()
        self.assertEqual((item['execution']['id'], item['grant']['model']), (call['id'], A))

    async def test_n4c_a_dispatched_load_keeps_its_row_without_a_device_handoff(self):
        await self.lend_to_image()
        self.journal.yield_by_keys('creative', ['b-turn'])  # the lent turn ends
        waiter = self.turn('producer', 'q-turn', B)
        waiting = self.journal.enqueue(waiter['id'], 'producer', 'q1', {'operation': 'chat'})
        await self.refresh()
        self.release('image')
        await self.refresh()
        await self.settled()
        self.assertEqual(self.initial.snapshot(B)['state'], 'reserved')
        item = self.dispatch()
        self.assertEqual(item['execution']['id'], waiting['id'])
        quiesces = self.count_quiesces()
        before = self.handoff.task
        await self.refresh()  # lands between dispatch and the worker's load
        self.assertIs(self.handoff.task, before)  # no handoff began
        self.assertEqual(self.source.last_model['gpu', B]['reason'], 'provider_execution_owns_capacity')
        running = SimpleNamespace(item=item, lifecycle=self.lifecycles[B],
                                  binding=await self.lifecycles[B].acquire(item['grant']))
        self.assertEqual(self.initial.snapshot(B)['state'], 'handed_off')
        await self.finish(running, TOOLS)
        await self.finish(self.peer_call, TOOLS)
        await self.refresh()
        await self.settled()
        self.assertEqual((self.handoff.snapshot()['phase'], quiesces), ('idle', []))
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual((self.workers[A].stops(), len(self.workers[B].stops())), ([], 1))

    # -- (f) another owner's or another resource's child lends nothing ----------
    async def test_f_child_of_another_owner_or_resource_lends_nothing(self):
        await self.engines_busy()
        stranger = self.journal.submit('producer', 'vision-x', 'gpu', VISION, lifetime='execution')
        self.journal.enqueue(stranger['id'], 'producer', 'v1', {'operation': 'chat'},
                             yield_grant_keys=('b-turn',))
        remote = self.journal.submit('creative', 'vision-remote', 'other-gpu', VISION, lifetime='execution')
        self.journal.enqueue(remote['id'], 'creative', 'v1', {'operation': 'chat'},
                             yield_grant_keys=('b-turn',))
        self.assertEqual(self.journal.dependency_lenders('gpu'), [])
        self.assertEqual(self.journal.get(self.parent['id'], 'creative')['yield_requested'], 0)
        self.dispatch()
        await self.refresh()
        await self.settled()
        self.assertIsNone(self.handoff.task)
        self.assertEqual((self.workers[B].stops(), getattr(self.handoff, 'lent', {})), ([], {}))
        self.assertIsNotNone(self.lifecycles[B].resident)
        self.assert_peer_untouched()

    # -- Obelisk, 9 Dec 18:56-23:03 UTC (task 1931) --------------------------------
    async def test_vision_call_of_a_turn_that_already_lost_its_worker_still_runs(self):
        """A vision call whose parent turn was handed off just before it was enqueued.

        Replays the journal Obelisk ran from 18:56 to 23:03 UTC on 9 Dec. The
        producer's turn went queued/capacity_changed at 18:56:29.255, 47 ms
        after its vision grant was created and before the vision call was
        enqueued at .526. The call named the turn in yield_grant_keys, but the
        parent was no longer granted, so no dependency_continuations row was
        written. Vision's own 8,192 MiB reservation was granted at 18:56:32.
        The cold vision call then headed the second lane. The cold-vision rule
        only counted calls with a continuation row, so the pair check refused
        it on every pass. A candidate that fails the capacity check is not
        skipped, so the pooled turns queued behind it waited for 4 h, and
        vision's reservation expired unused every hour.
        """
        self.os_mb = -20000  # room on the host for vision beside both engines, as on Obelisk
        await self.engines_busy()
        with self.journal.transaction():
            parent = self.journal._owned(self.parent['id'], 'creative')
            self.journal._handoff(dict(parent), 'capacity_changed', time.time())
        self.assertEqual(self.journal._owned(self.parent['id'], 'creative')['state'], 'queued')
        child = self.journal.submit('creative', 'vision-1', 'gpu', VISION, lifetime='execution')
        call = self.journal.enqueue(child['id'], 'creative', 'v1', {'operation': 'chat'},
                                    yield_grant_keys=('b-turn',))
        behind = self.turn('producer', 'p-turn')
        behind_call = self.journal.enqueue(behind['id'], 'producer', 'p1', {'operation': 'chat'})
        started = set()
        for _ in range(4):
            item = self.dispatch()
            if item is not None:
                started.add(item['execution']['id'])
            await self.refresh()
            await self.settled()
        self.assertIn(call['id'], started, 'the vision call never started')
        self.assertEqual(self.journal.execution(call['id'], 'creative')['state'], 'running')
        self.assert_peer_untouched()
        self.assertIn(self.journal.execution(behind_call['id'], 'producer')['state'], ('queued', 'running'))


if __name__ == '__main__':
    unittest.main()
