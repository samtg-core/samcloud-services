"""Fresh registry/headroom admission; real reservation receipts, no live compute."""
import asyncio
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from .inference_bootstrap import CapacityEvents,QueueSettings
from .inference_capacity_source import ManagerCapacitySource
from .inference_residency import ResidencyStore
from .inference_residency_worker import ResidencyRollover
from .inference_residency_manager import ManagerResidency


class CapacitySource(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.receipt = {'id':'owned','agent_id':'service-owner','service_id':'service',
            'resource_id':'gpu','memory_mb':100,'max_total_s':3600,'exclusive':0,
            'status':'active','expires_at':'2099-01-01T00:00:00+00:00'}
        self.resource = {'id':'gpu','allocation_mode':'shared','available_memory_mb':10000,'leases':[]}
        self.rows = [self.receipt]
        self.client = SimpleNamespace(get_resource=lambda resource:self.resource,
                                     list_leases=lambda **kw:self.rows)
        self.manager = SimpleNamespace(sc=self.client,models={})
        store = ResidencyStore(Path(self.tmp.name)/'residency.sqlite',
                               registry_owner='service-owner',service_id='service')
        self.actor = ResidencyRollover(store,self.client)
        self.binding = ManagerResidency(self.manager,self.actor,{'qwen':'gpu'},ttl_seconds=3600)
        self.runtime = SimpleNamespace(manager=self.manager,
            settings=QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu'},
                                   reservation_mb={'qwen':100}),capacity=CapacityEvents({'gpu'}))
        self.source = ManagerCapacitySource(self.runtime,self.binding,work_permitted=True)
        self.physical = {'memory_available_mb':20000,'memory_device_inuse_mb':80}

    async def asyncTearDown(self):
        await self.source.drain()
        self.actor.close()
        self.tmp.cleanup()

    def resident(self):
        self.manager.models['qwen'] = SimpleNamespace(name='qwen',lease_id='owned',memory_mb=80)
        self.resource.update(available_memory_mb=0,leases=[self.receipt])

    async def test_cold_uses_real_fit_without_assuming_a_fixed_hardware_total(self):
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.resource['available_memory_mb'] = 1
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'registry_capacity')

    async def test_normal_unload_and_reload_reconciles_ended_residency(self):
        self.resident()
        await self.source.refresh(self.physical)
        self.assertTrue(self.binding.ready('qwen'))
        self.manager.models.clear()
        self.manager.ollama=SimpleNamespace(list_running=lambda:[])
        self.rows=[self.receipt|{'status':'released'}]
        self.resource.update(available_memory_mb=10000,leases=[])
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.actor.store.snapshot(self.binding.allocation('qwen'))['state'],'retired')
        self.receipt=self.receipt|{'id':'reload'}
        self.rows=[self.receipt]
        self.resident()
        self.manager.models['qwen'].lease_id='reload'
        await self.source.refresh(self.physical)
        self.assertTrue(self.binding.ready('qwen'))

    async def test_whisper_retirement_needs_whisper_absence_before_readmission(self):
        from unittest.mock import Mock, patch
        model = 'whisper-large-v3-turbo'
        self.binding.models = {model:'gpu'}
        self.runtime.settings = QueueSettings(Path(self.tmp.name)/'queue.sqlite',
            {model:'gpu'},reservation_mb={model:100})
        self.manager.models[model] = SimpleNamespace(name=model,lease_id='owned',memory_mb=80)
        self.resource.update(available_memory_mb=0,leases=[self.receipt])
        await self.source.refresh(self.physical)
        self.assertTrue(self.binding.ready(model))
        self.manager.models.clear()
        self.manager.ollama = SimpleNamespace(list_running=Mock(return_value=[]))
        self.rows = [self.receipt|{'status':'released'}]
        self.resource.update(available_memory_mb=10000,leases=[])
        with patch('ollama.whisper_lifecycle.cold_whisper_absent',return_value=False):
            await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'previous_residency_unconfirmed')
        self.assertEqual(self.actor.store.snapshot(self.binding.allocation(model))['state'],'covered')
        with patch('ollama.whisper_lifecycle.cold_whisper_absent',return_value=True):
            await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.actor.store.snapshot(self.binding.allocation(model))['state'],'retired')
        self.manager.ollama.list_running.assert_not_called()

    async def test_unload_does_not_guess_backend_absence_or_registry_release(self):
        self.resident()
        await self.source.refresh(self.physical)
        self.manager.models.clear()
        for running,rows in (([],[self.receipt]),([{'name':'qwen'}],
                            [self.receipt|{'status':'released'}]),(None,[]),([],[])):
            with self.subTest(running=running,rows=rows):
                self.manager.ollama=SimpleNamespace(list_running=lambda:running)
                self.rows=rows
                await self.source.refresh(self.physical)
                self.assertFalse(self.runtime.capacity.permitted('gpu'))

    async def test_cold_whisper_fit_matches_loader_and_respects_larger_budget(self):
        from unittest.mock import Mock
        from .manager import match_whisper_model

        self.manager.ollama = SimpleNamespace(memory_estimate_mb=Mock(return_value=4000))
        for model in ('whisper-small', 'whisper-large-v3-turbo'):
            catalogue_mb = match_whisper_model(model)[2]
            for override in (None, catalogue_mb - 100, catalogue_mb + 100):
                with self.subTest(model=model, override=override):
                    budgets = {} if override is None else {model: override}
                    self.binding.models = {model: 'gpu'}
                    self.runtime.settings = QueueSettings(
                        Path(self.tmp.name) / 'queue.sqlite', {model: 'gpu'}, reservation_mb=budgets)
                    required = max(catalogue_mb, override or 0)
                    self.resource['available_memory_mb'] = required - 1
                    await self.source.refresh(self.physical)
                    self.assertEqual(self.source.last['gpu']['reason'], 'registry_capacity')
                    self.resource['available_memory_mb'] = required
                    await self.source.refresh(self.physical)
                    self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.manager.ollama.memory_estimate_mb.assert_not_called()

    async def test_cold_embed_fit_matches_loader_and_respects_larger_budget(self):
        # Ticket 1251: the staged size must equal what load_embed_model
        # reserves, or the reservation conflicts and the call goes uncertain.
        from unittest.mock import Mock
        from .manager import EMBED_DEFAULT, match_embed_model

        self.manager.ollama = SimpleNamespace(memory_estimate_mb=Mock(return_value=4000))
        model = EMBED_DEFAULT
        catalogue_mb = match_embed_model(model)[2]
        self.assertNotEqual(catalogue_mb, 4000)
        for override in (None, catalogue_mb - 100, catalogue_mb + 100):
            with self.subTest(override=override):
                budgets = {} if override is None else {model: override}
                self.binding.models = {model: 'gpu'}
                self.runtime.settings = QueueSettings(
                    Path(self.tmp.name) / 'queue.sqlite', {model: 'gpu'}, reservation_mb=budgets)
                required = max(catalogue_mb, override or 0)
                self.resource['available_memory_mb'] = required - 1
                await self.source.refresh(self.physical)
                self.assertEqual(self.source.last['gpu']['reason'], 'registry_capacity')
                self.resource['available_memory_mb'] = required
                await self.source.refresh(self.physical)
                self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.manager.ollama.memory_estimate_mb.assert_not_called()

    async def test_existing_sizing_reads_model_estimate_without_allocating_or_loading(self):
        from unittest.mock import Mock
        self.runtime.settings = QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu'})
        self.manager.ollama = SimpleNamespace(memory_estimate_mb=Mock(return_value=100),load_model=Mock())
        self.client.request_lease = Mock()
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.manager.ollama.memory_estimate_mb.assert_called_once_with('qwen')
        self.manager.ollama.load_model.assert_not_called()
        self.client.request_lease.assert_not_called()
        self.assertEqual(self.manager.models,{})
        self.manager.ollama.memory_estimate_mb.return_value = 30000
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'registry_capacity')

    async def test_queued_group_member_still_triggers_existing_local_residency_handoff(self):
        from unittest.mock import Mock
        self.resident()
        self.source.external['group'] = SimpleNamespace(local_permission=lambda: False)
        handoff = SimpleNamespace(initial=SimpleNamespace(service='service'),
            _foreign=Mock(return_value={'id': 'queued-group-member'}), begin=Mock())
        self.runtime.shared_resource = handoff
        await self.source.refresh(self.physical)
        handoff.begin.assert_called_once_with()
        self.assertIs(self.source.permitted_model('gpu', 'qwen'), False)

    async def test_smaller_vision_can_fit_without_the_large_text_estimate_fitting(self):
        vision='mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        self.runtime.settings=QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu',vision:'gpu'})
        self.binding.models={'qwen':'gpu',vision:'gpu'}
        self.binding.require_size=False
        self.manager.ollama=SimpleNamespace(memory_estimate_mb=lambda model:20000)
        await self.source.refresh({'memory_available_mb':10000,'memory_device_inuse_mb':0})
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertFalse(self.source.permitted_model('gpu','qwen'))
        self.assertTrue(self.source.permitted_model('gpu',vision))
        self.assertEqual(self.manager.models,{})
        from .inference_arbiter import Arbiter
        journal=Arbiter(Path(self.tmp.name)/'dispatch.sqlite')
        try:
            first=journal.submit('text','text','gpu','qwen')
            journal.enqueue(first['id'],'text','call',{})
            second=journal.submit('vision','vision','gpu',vision)
            journal.enqueue(second['id'],'vision','call',{})
            item=journal.dispatch_next('gpu',permitted_model=self.source.permitted_model)
            self.assertEqual(item['grant']['id'],second['id'])
        finally:journal.close()

    async def test_existing_resident_text_and_vision_have_separate_exact_receipts(self):
        vision='mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        self.runtime.settings=QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu',vision:'gpu'})
        self.binding.models={'qwen':'gpu',vision:'gpu'}
        self.binding.require_size=False
        self.resident()
        extra=self.receipt|{'id':'vision-owned','memory_mb':5700}
        self.manager.models[vision]=SimpleNamespace(name=vision,lease_id='vision-owned',memory_mb=5700)
        self.resource['leases'].append(extra)
        self.rows=[self.receipt,extra]
        await self.source.refresh(self.physical)
        self.assertTrue(self.source.permitted_model('gpu','qwen'))
        self.assertTrue(self.source.permitted_model('gpu',vision))
        self.rows=[self.receipt,extra|{'agent_id':'other'}]
        await self.source.refresh(self.physical)
        self.assertTrue(self.source.permitted_model('gpu','qwen'))
        self.assertFalse(self.source.permitted_model('gpu',vision))

    async def test_vision_first_refresh_preserves_text_stint_and_blocks_unknown_dispatch(self):
        from .inference_arbiter import Arbiter, StintPolicy
        from unittest.mock import patch
        vision='mlx-community/Qwen2.5-VL-7B-Instruct-4bit'
        self.runtime.settings=QueueSettings(Path(self.tmp.name)/'queue.sqlite',
                                           {vision:'gpu','qwen':'gpu'})
        self.binding.models={vision:'gpu','qwen':'gpu'}
        self.binding.require_size=False
        self.resident()
        self.resource['available_memory_mb']=10000
        await self.source.refresh(self.physical)
        journal=Arbiter(Path(self.tmp.name)/'stints.sqlite',
                        stint_policy=StintPolicy(idle_grace_seconds=300))
        with patch('ollama.inference_arbiter.time.time',return_value=100):
            try:
                a=journal.submit('a','conversation-a','gpu','qwen')
                first=journal.enqueue(a['id'],'a','first',{})
                journal.dispatch_next('gpu',permitted_model=self.source.permitted_model)
                journal.finish(first['id'],{})
                b=journal.submit('b','conversation-b','gpu','qwen')
                journal.enqueue(b['id'],'b','waiting',{})
                journal.enqueue(a['id'],'a','quick-next-round',{})
                dispatched=[]
                unknown_checks=[]
                def pump(resource):
                    permission=self.source.permitted_model(resource,'qwen')
                    item=journal.dispatch_next(resource,permitted_model=self.source.permitted_model)
                    if permission is None:
                        unknown_checks.append(item)
                        self.assertEqual(journal.get(a['id'],'a')['state'],'granted')
                    if item is not None:dispatched.append(item['grant']['owner'])
                self.runtime.capacity._pump=pump
                await self.source.refresh(self.physical)
                self.assertTrue(unknown_checks)  # real partial publication reached dispatch
                self.assertTrue(all(item is None for item in unknown_checks))
                self.assertEqual(dispatched,['a'])
                self.assertIsNone(journal.get(a['id'],'a')['handoff_reason'])
                self.assertEqual(journal.get(b['id'],'b')['state'],'queued')
            finally:
                self.runtime.capacity._pump=None
                journal.close()

    async def test_unknown_is_distinct_from_affirmative_unavailability(self):
        await self.source.refresh(self.physical)
        self.assertIs(self.source.permitted_model('gpu','qwen'),True)
        self.source.invalidate()
        self.assertIsNone(self.source.permitted_model('gpu','qwen'))
        self.source.publish('gpu','unavailable','host_headroom',model='qwen')
        self.assertIs(self.source.permitted_model('gpu','qwen'),False)
        self.source.pause()
        self.assertIsNone(self.source.permitted_model('gpu','qwen'))

    async def test_unknown_existing_model_estimate_withdraws_dispatch(self):
        self.runtime.settings = QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu'})
        self.manager.ollama = SimpleNamespace(memory_estimate_mb=lambda model:None)
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'observation_unconfirmed')

    async def test_existing_resident_policy_does_not_add_a_new_memory_gate(self):
        self.runtime.settings = QueueSettings(Path(self.tmp.name)/'queue.sqlite',{'qwen':'gpu'})
        self.binding.require_size = False
        self.resident()
        self.manager.models['qwen'].memory_mb = 110  # existing sizing tolerance
        await self.source.refresh({'memory_available_mb':0,'memory_device_inuse_mb':200})
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'resident_existing_policy')
        self.rows = [self.receipt|{'agent_id':'other'}]
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))

    async def test_resident_reuses_exact_owned_reservation_without_charging_it_twice(self):
        self.resident()
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.assertTrue(self.binding.ready('qwen'))
        self.assertEqual(self.source.last['gpu']['reason'],'resident_reserved_with_headroom')

    async def test_device_budget_logs_crossings_without_repeated_polls(self):
        self.resident()
        with self.assertLogs('ollama.inference_capacity_source', level='INFO') as logs:
            for used in (100, 101, 105, 100, 80):
                await self.source.refresh(self.physical | {'memory_device_inuse_mb': used})
                self.assertEqual(self.runtime.capacity.permitted('gpu'), used <= 100)
        events = [r.getMessage() for r in logs.records if 'Resident budget' in r.getMessage()]
        self.assertEqual(len(events), 2)
        self.assertIn('exceeded resource=gpu model=qwen lease=owned', events[0])
        self.assertIn('device_mb=101 budget_mb=100 coverage_mb=100', events[0])
        self.assertIn('within resource=gpu model=qwen lease=owned', events[1])
        self.assertIn('device_mb=100 budget_mb=100', events[1])

    async def test_device_budget_log_failure_preserves_capacity(self):
        from unittest.mock import patch
        self.resident()
        with patch('ollama.inference_capacity_source.log.info', side_effect=OSError('sink failed')):
            await self.source.refresh(self.physical | {'memory_device_inuse_mb':101})
            self.assertEqual(self.source.last['gpu']['reason'], 'device_usage_exceeds_reservation')
            await self.source.refresh(self.physical)
            self.assertTrue(self.runtime.capacity.permitted('gpu'))

    def test_device_budget_no_recovery_on_another_lease(self):
        with self.assertLogs('ollama.inference_capacity_source', level='INFO') as logs:
            self.source._observe_budget('gpu', 'qwen', 'first', 101, 100, 100)
            self.source._observe_budget('gpu', 'qwen', 'second', 99, 100, 100)
            self.source._observe_budget('gpu', 'qwen', 'second', 102, 100, 100)
        self.assertEqual(len(logs.records), 2)
        self.assertTrue(all('exceeded' in row.getMessage() for row in logs.records))

    async def test_device_budget_logs_aggregate_not_just_model_coverage(self):
        from .inference_arbiter import StintPolicy
        self.runtime.settings = QueueSettings(Path(self.tmp.name)/'queue.sqlite', {'qwen':'gpu'},
            reservation_mb={'qwen':100}, shared_queue_enabled=True, stint_policy=StintPolicy(capacity_parallel=True))
        self.resident()
        self.rows.extend([self.receipt | {'id':'peer','memory_mb':50},
                          self.receipt | {'id':'foreign','service_id':'other'}])
        self.resource['leases'] = self.rows
        with self.assertLogs('ollama.inference_capacity_source', level='INFO') as logs:
            await self.source.refresh(self.physical | {'memory_device_inuse_mb':151})
        self.assertEqual(self.source.last['gpu']['reason'], 'device_usage_exceeds_reservation')
        self.assertIn('device_mb=151 budget_mb=150 coverage_mb=100', logs.output[-1])

    async def test_lost_headroom_or_device_excess_withdraws_not_unloads(self):
        self.resident()
        mm = self.manager.models['qwen']
        for physical,reason in ((self.physical|{'memory_available_mb':0},'host_headroom'),
                                (self.physical|{'memory_device_inuse_mb':101},'device_usage_exceeds_reservation')):
            await self.source.refresh(physical)
            self.assertFalse(self.runtime.capacity.permitted('gpu'))
            self.assertEqual(self.source.last['gpu']['reason'],reason)
            self.assertIs(self.manager.models['qwen'],mm)

    async def test_foreign_receipt_and_missing_measurements_never_credit_cached_model_size(self):
        self.resident()
        self.rows = [self.receipt|{'agent_id':'other'}]
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.rows = [self.receipt]
        await self.source.refresh({'memory_available_mb':20000})
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'physical_capacity_unknown')

    async def test_permission_and_pause_are_not_inferred_from_availability(self):
        self.source.permission = None
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.source.permission = True
        await self.source.refresh(self.physical)
        self.source.pause()
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.source.resume()
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))

    async def test_registry_failure_withdraws_old_permission_without_compute_retry(self):
        await self.source.refresh(self.physical)
        self.client.get_resource = lambda resource: (_ for _ in ()).throw(TimeoutError('PRIVATE'))
        await self.source.refresh(self.physical)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'observation_unconfirmed')

    async def test_dispatch_guard_rechecks_residency_change_and_exact_receipt_expiry(self):
        await self.source.refresh(self.physical)
        self.resident()
        self.assertFalse(self.runtime.capacity.permitted('gpu'))  # old cold permission
        await self.source.refresh(self.physical)
        self.assertTrue(self.runtime.capacity.permitted('gpu'))
        self.actor.store.clock = lambda:4102444800  # 2100: receipt expired
        self.assertFalse(self.runtime.capacity.permitted('gpu'))

    async def test_late_observation_cannot_reinstate_earlier_headroom(self):
        entered,release = threading.Event(),threading.Event()
        def blocked(resource):
            entered.set()
            if not release.wait(3):
                raise TimeoutError('synthetic metadata read')
            return self.resource
        self.client.get_resource = blocked
        first = asyncio.create_task(self.source.refresh(self.physical))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait,2))
            latest = asyncio.create_task(self.source.refresh(self.physical|{'memory_available_mb':0}))
            await asyncio.sleep(0)
            self.assertFalse(self.runtime.capacity.permitted('gpu'))
        finally:
            release.set()
        await asyncio.gather(first,latest)
        self.assertFalse(self.runtime.capacity.permitted('gpu'))
        self.assertEqual(self.source.last['gpu']['reason'],'physical_capacity')

    async def test_observer_cancel_does_not_abandon_metadata_worker_or_lift_pause(self):
        entered,release = threading.Event(),threading.Event()
        def blocked(resource):
            entered.set()
            if not release.wait(3):
                raise TimeoutError('synthetic metadata read')
            return self.resource
        self.client.get_resource = blocked
        observer = asyncio.create_task(self.source.refresh(self.physical))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait,2))
            observer.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await observer
            self.assertTrue(self.source.workers)
            self.source.pause()
        finally:
            release.set()
        await self.source.drain()
        self.assertFalse(self.runtime.capacity.permitted('gpu'))


class DeviceStatsPublication(unittest.IsolatedAsyncioTestCase):
    async def test_local_measurement_continues_with_device_owned_telemetry(self):
        from unittest.mock import AsyncMock, Mock, patch
        from .manager import ModelManager

        for queued in (True, False):
            for publish in (True, False):
                with self.subTest(queued=queued, publish=publish):
                    reading = {'memory_available_mb': 20480, 'memory_used_mb': 9000}
                    source = Mock(refresh=AsyncMock()) if queued else None
                    manager = Mock(inference_capacity_source=source)
                    manager._collect_stats.return_value = reading
                    with patch('ollama.manager.config.PUBLISH_RESOURCE_STATS', publish), \
                         patch('ollama.manager.asyncio.sleep', side_effect=asyncio.CancelledError):
                        with self.assertRaises(asyncio.CancelledError):
                            await ModelManager.stats_loop(manager)
                    manager._collect_stats.assert_called_once_with()
                    if queued:
                        source.invalidate.assert_called_once_with()
                        source.refresh.assert_awaited_once_with(reading)
                    self.assertEqual(manager.sc.push_stats.call_count, int(publish))


if __name__ == '__main__':
    unittest.main()


class SizingParity(unittest.TestCase):
    """Ticket 1251: the queue stages every catalogued model at the size its loader reserves.

    `InitialReservations._reserve` refuses changed dimensions between stage and
    load, and on the durable path that refusal fences the resource. So for each
    catalogued model, under no budget, a budget below and above the catalogue,
    and an exclusive budget with a cold-load estimate, the size the staged row
    records must equal the size the loader's reserve() checks it against.
    """
    def test_staged_size_equals_loader_size_for_every_catalogued_model(self):
        from .inference_capacity_source import staged_requirement
        from .inference_reservation import InitialReservations
        from .manager import (EMBED_MODELS, VLM_MODELS, WHISPER_MODELS,
                              match_embed_model, match_vlm_model, match_whisper_model)

        loaders = [(m, match_whisper_model(m)[2]) for m in WHISPER_MODELS]
        loaders += [(m, match_embed_model(m)[2]) for m in EMBED_MODELS]
        loaders += [(info['default'], match_vlm_model(info['default'])[1]) for info in VLM_MODELS.values()]
        self.assertTrue(any(m in EMBED_MODELS for m, _ in loaders))
        with tempfile.TemporaryDirectory() as tmp:
            for n, (model, loader_mb) in enumerate(loaders):
                configs = {
                    'no budget': {},
                    'budget below': {'reservation_mb': {model: loader_mb - 100}},
                    'budget above': {'reservation_mb': {model: loader_mb + 100}},
                    'exclusive cold load': {'reservation_mb': {model: loader_mb + 100},
                                            'exclusive_models': (model,), 'shared_queue_enabled': True,
                                            'cold_load_mb': {model: loader_mb - 50}},
                }
                for name, kw in configs.items():
                    with self.subTest(model=model, config=name):
                        path = Path(tmp) / f'{n}-{name.replace(" ", "-")}'
                        settings = QueueSettings(path / 'queue.sqlite', {model: 'gpu'}, **kw)
                        initial = InitialReservations(path / 'initial.sqlite', None,
                            registry_owner='owner', service_id='service', models={model: 'gpu'},
                            budgets=settings.reservation_mb, exclusive_models=settings.exclusive_models,
                            cold_load_mb=settings.cold_load_mb)
                        estimate = staged_requirement(model, settings)
                        self.assertIsNotNone(estimate, 'a catalogued model never asks Ollama')
                        staged = initial.required_memory(model, initial.load_requirement(model, estimate))
                        loaded = initial.required_memory(model, loader_mb)
                        self.assertEqual(staged, loaded)
